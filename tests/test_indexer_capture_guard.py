# SPDX-License-Identifier: MIT
"""Offline checks for the DeepSeek V4.1 indexer's captured query guard.

The capture condition comes from Lucas Wilkinson and the vLLM project,
https://github.com/vllm-project/vllm/pull/52492, 292187dd8, Apache-2.0.
The interface and fixture follow the vLLM contributors' pinned attention code,
https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/models/deepseek_v4_1/attention.py
under Apache-2.0. These tests never import the engine or run the model.
"""
from __future__ import annotations

import io
import os
import py_compile
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import CodeType, FunctionType, ModuleType, SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "docker/patch"))
import indexer_workspace as workspace  # noqa: E402
import sm120_page  # noqa: E402

MODULE = workspace.GATHER_MODULE


def bind_method(path, code=None):
    """Create a module with a real function but never execute the fixture."""
    if code is None:
        code = compile(path.read_text(), str(path), "exec", dont_inherit=True)
    for name in ("DeepseekV4Indexer", "forward"):
        code, = [item for item in code.co_consts if isinstance(item, CodeType) and item.co_name == name]
    mod = ModuleType(MODULE)
    mod.__file__ = str(path)
    fn = FunctionType(code, vars(mod), "forward", (None,))
    mod.DeepseekV4Indexer = type("DeepseekV4Indexer", (), {"forward": fn, "__module__": MODULE})
    return mod


class IndexerCaptureGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / workspace.GATHER_PATH
        self.path.parent.mkdir(parents=True)
        source = (HERE / "fixtures/dsv41_attention_e13.pin.py").read_text()
        self.prepared = sm120_page.patch_indexer_short_context_source(
            sm120_page.patch_attention_image_width_source(source))
        self.guarded = workspace.patch_gather_source(self.prepared)
        self.path.write_text(self.guarded)

    def test_loaded_code_matches_without_replacing_the_function(self):
        mod = bind_method(self.path)
        original = mod.DeepseekV4Indexer.forward
        workspace._verify_loaded_guard(self.path, mod)
        self.assertIs(mod.DeepseekV4Indexer.forward, original)
        self.assertEqual(self.guarded, self.path.read_text())

    def test_timestamp_cache_can_disagree_with_same_sized_guarded_source(self):
        # Keep the same instruction names, filename, file size and timestamp.
        wrong = self.guarded.replace("and not torch.cuda.is_current_stream_capturing()",
                                     "and     torch.cuda.is_current_stream_capturing()")
        self.assertNotEqual(wrong, self.guarded)
        self.assertEqual(len(wrong.encode()), len(self.guarded.encode()))
        with patch.object(sys, "pycache_prefix", None):
            self.path.write_text(wrong)
            original = self.path.stat()
            py_compile.compile(str(self.path), doraise=True,
                               invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
            self.path.write_text(self.guarded)
            os.utime(self.path, ns=(original.st_atime_ns, original.st_mtime_ns))
            cached = SourceFileLoader(MODULE, str(self.path)).get_code(MODULE)
        stale = bind_method(self.path, cached)
        self.assertNotEqual(stale.DeepseekV4Indexer.forward.__code__,
                            bind_method(self.path).DeepseekV4Indexer.forward.__code__)
        with self.assertRaisesRegex(RuntimeError, "guarded method"):
            workspace._verify_loaded_guard(self.path, stale)

    def test_old_method_wrong_origin_or_rebound_function_is_rejected(self):
        stale = self.guarded.replace(sm120_page.INDEXER_SKIP_NEW, sm120_page.INDEXER_SKIP_UNGUARDED)
        old = bind_method(self.path, compile(stale, str(self.path), "exec", dont_inherit=True))
        with self.assertRaisesRegex(RuntimeError, "guarded method"):
            workspace._verify_loaded_guard(self.path, old)
        mod = bind_method(self.path)
        with patch.object(mod, "__file__", str(self.root / "other.py")), self.assertRaises(RuntimeError):
            workspace._verify_loaded_guard(self.path, mod)
        method = mod.DeepseekV4Indexer.forward
        mod.DeepseekV4Indexer.forward = FunctionType(method.__code__, {}, "forward", (None,))
        with self.assertRaisesRegex(RuntimeError, "binding"):
            workspace._verify_loaded_guard(self.path, mod)
        mod.DeepseekV4Indexer.forward = method
        method.__defaults__ = (False,)
        with self.assertRaisesRegex(RuntimeError, "binding"):
            workspace._verify_loaded_guard(self.path, mod)

    def test_no_success_until_the_required_post_import_check(self):
        self.path.write_text(self.prepared)
        (self.root / "_version.py").write_text(f"__version__ = version = {workspace.GATHER_VERSION!r}\n")
        index = self.root / "v1/attention/backends/mla/indexer.py"
        index.parent.mkdir(parents=True)
        index.write_text(workspace.NEW)
        sparse = self.root / workspace.LOGITS_PATH
        sparse.parent.mkdir(parents=True)
        sparse.write_text((HERE / "fixtures/sparse_attn_indexer_prefill_e23.pin.txt").read_text())
        callbacks = []

        def rewrite(path, transform):
            path.write_text(transform(path.read_text()))
            return "rewritten"

        def register(module, name, fn, required):
            callbacks.append((module, name, fn, required))

        boot = SimpleNamespace(_rewrite=rewrite, _on_import=register)
        with patch.dict(sys.modules, sitecustomize=boot), redirect_stderr(io.StringIO()) as log:
            sys.modules.pop(MODULE, None)
            sys.modules.pop(workspace.LOGITS_MODULE, None)
            workspace.install_gather(self.root, rewrite)
            self.assertNotIn(MODULE, sys.modules)
            self.assertNotIn(workspace.LOG_ENGAGED, log.getvalue())
            self.assertEqual(self.path.read_text(), self.guarded)
            (module, name, verify, required), = callbacks
            self.assertEqual((module, name, required), (MODULE, "indexer_capture_guard", True))
            sys.modules[MODULE] = bind_method(self.path)
            verify()
            self.assertEqual(log.getvalue().count(workspace.LOG_ENGAGED), 1)
            with self.assertRaisesRegex(RuntimeError, "order"):
                workspace._queue_guard(self.root, rewrite, "prior import")
            self.path.write_text(self.guarded.replace(sm120_page.INDEXER_SKIP_NEW,
                                                      sm120_page.INDEXER_SKIP_UNGUARDED))
            with self.assertRaisesRegex(ValueError, "guarded indexer source"):
                verify()
            self.assertIn(workspace.LOG_DISARMED, log.getvalue())
            self.assertEqual(log.getvalue().count(workspace.LOG_ENGAGED), 1)

    def test_unknown_or_duplicate_source_is_rejected_before_registration(self):
        for text in (self.guarded.replace(sm120_page.INDEXER_SKIP_NEW, sm120_page.INDEXER_SKIP_OLD),
                     self.guarded + "\nclass DeepseekV4Indexer: pass\n"):
            self.path.write_text(text)
            with self.assertRaises(ValueError):
                workspace._guarded_source(self.path)


if __name__ == "__main__":
    unittest.main()
