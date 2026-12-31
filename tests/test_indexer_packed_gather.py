# SPDX-License-Identifier: MIT
"""Use the recipe's pinned Apache-2.0 vLLM 179dd0fa9 fixtures on CPU."""

from __future__ import annotations

import ast
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "docker/patch"))
import indexer_workspace as workspace  # noqa: E402
import sm120_page  # noqa: E402

ATTN = (HERE / "fixtures/dsv41_attention_e13.pin.py").read_text()
PREFILL = (HERE / "fixtures/sparse_attn_indexer_prefill_e23.pin.txt").read_text()
INDEX = (HERE / "fixtures/mla_indexer_e15.pin.py").read_text()


def functions():
    """Load only scalar planning functions from the pinned metadata builder."""
    names = {"split_indexer_prefill_chunks", "get_max_prefill_buffer_size"}
    nodes = [node for node in ast.parse(INDEX).body if getattr(node, "name", "") in names]
    assert len(nodes) == 2
    code = compile(ast.Module(body=nodes, type_ignores=[]), "<vllm indexer fixture>", "exec")
    scope = {}
    exec(code, scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


PLAN = functions()


class Scalar(int):
    def item(self):
        return int(self)


def constructor_expression(source):
    cls = next(t for t in ast.parse(source).body if getattr(t, "name", "") == "DeepseekV4Indexer")
    assignments = [t for t in ast.walk(cls) if isinstance(t, ast.Assign)
                   and ast.unparse(t.targets[0]) == "self.max_total_seq_len"]
    (stmt,) = assignments
    return compile(ast.Expression(stmt.value), "<vllm attention fixture>", "eval")


STOCK = constructor_expression(ATTN)
FIXED = constructor_expression(workspace.patch_gather_source(ATTN))


def plan(limit, ratio, query, end, factor=1, offset=0):
    cfg = SimpleNamespace(model_config=SimpleNamespace(max_model_len=limit))
    env = dict(vllm_config=cfg, self=SimpleNamespace(compress_ratio=ratio),
               get_max_prefill_buffer_size=PLAN.get_max_prefill_buffer_size)
    with patch.dict("os.environ", DSV41_INDEXER_PREFILL_FACTOR=str(factor)):
        packed = PLAN.get_max_prefill_buffer_size(cfg)
        old, new = (eval(expr, env) for expr in (STOCK, FIXED))
    lengths = [Scalar(s // ratio) for s in end]
    specs = PLAN.split_indexer_prefill_chunks(
        lengths, list(map(Scalar, query)), packed, 256 << 20, request_offset=offset)
    widths = [sum(lengths[part.start - offset:part.stop - offset]) for part, _ in specs]
    return widths, specs, old, new


class PackedIndexerGather(unittest.TestCase):
    def test_exact_c4_chunk_would_exceed_old_view(self):
        widths, specs, old, new = plan(65536, 2, [500] * 4, [36000] * 4)
        self.assertEqual((widths, old, new), ([36000, 36000], 32768, 65536))
        self.assertEqual(specs, [(slice(0, 2), slice(0, 1000)), (slice(2, 4), slice(0, 1000))])

    def test_packed_ratios_and_query_subchunks(self):
        for limit, query, end in [
            (65536, [248] * 8, [12288] * 8),
            (65536, [262, 262, 17], [63000, 61003, 64991]),
            (500000, [262] * 4, [499488] * 4),
            (500000, [64] * 4, [499488] * 4),
            (500000, [500] * 4, [230000] * 4),
            (1048576, [8192], [1048576]),
            (500001, [7, 64, 260], [499999, 500001, 488881]),
        ]:
            for ratio in (1, 2):
                for factor in (1, 2, 40):
                    widths, specs, old, new = plan(limit, ratio, query, end, factor, offset=1)
                    self.assertLessEqual(max(widths), new)
                    self.assertEqual(new, limit * factor)
                    self.assertEqual(old, new // ratio)
                    self.assertEqual(sum(q.stop - q.start for _, q in specs), sum(query))
                    for width, (_, q) in zip(widths, specs):
                        self.assertLessEqual(width * (q.stop - q.start) * 4, 256 << 20)

    def test_one_step_arrival_skew_can_exceed_the_old_size_in_a_12k_wave(self):
        # Ratio 2 stores one key for each pair of prompt tokens. A single
        # packed chunk can cover multiple documents at different offsets.
        for count, first, crest in ((1, 32860, 48268), (2, 32984, 48392)):
            for rows, leading, expected in ((248, 8432, first), (130, 12284, crest)):
                ends = [leading] * count + [leading - 248] * (8 - count)
                widths, _, old, new = plan(65536, 2, [rows] * 8, ends)
                self.assertEqual(widths, [expected])
                self.assertGreater(expected, old)
                self.assertLessEqual(expected, new)

    def test_500k_with_two_or_more_small_prefills(self):
        widths, _, old, new = plan(500000, 2, [64] * 4, [499488] * 4)
        self.assertEqual((widths, old, new), ([499488, 499488], 250000, 500000))

    def test_preserves_existing_indexer_and_vision_rewrites(self):
        for src in (ATTN, sm120_page.patch_attention_image_width_source(ATTN)):
            src = sm120_page.patch_indexer_short_context_source(src)
            out = workspace.patch_gather_source(src)
            self.assertEqual(out.replace(workspace.GATHER_NEW, workspace.GATHER_OLD), src)
            self.assertEqual(workspace.patch_gather_source(out), out)
            self.assertEqual(out.count(workspace.GATHER_NEW), 1)
            self.assertEqual(out.count("vllm_config.model_config.max_model_len // self.compress_ratio"), 1)

    def test_reject_drift_and_duplicate_anchor(self):
        for src in (ATTN.replace(workspace.GATHER_OLD, ""),
                    ATTN + "\n" + workspace.GATHER_OLD,
                    ATTN.replace("self.topk_tokens = config.index_topk", "self.topk_tokens = 99"),
                    ATTN.replace("class DeepseekV4Indexer(", "class Other(")):
            with self.assertRaises(ValueError):
                workspace.patch_gather_source(src)

    def test_exact_image_and_import_order(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()) as log:
            root = Path(folder)
            version = root / "_version.py"
            rewrite = Mock(return_value="changed")
            version.write_text("__version__ = version = 'different'\n")
            with self.assertRaises(ValueError):
                workspace.install_gather(root, rewrite, {})
            version.write_text(f"__version__ = version = {workspace.GATHER_VERSION!r}\n")
            with self.assertRaises(RuntimeError):
                workspace.install_gather(root, rewrite, {workspace.GATHER_MODULE: object()})
            with self.assertRaisesRegex(RuntimeError, "before logits"):
                workspace.install_gather(root, rewrite, {workspace.LOGITS_MODULE: object()})
            indexer = root / "v1/attention/backends/mla/indexer.py"
            indexer.parent.mkdir(parents=True)
            indexer.write_text(INDEX.replace(workspace.NEW, workspace.OLD))
            with self.assertRaisesRegex(ValueError, "prefill budget"):
                workspace.install_gather(root, rewrite, {})
            self.assertNotIn(workspace.LOG_ENGAGED, log.getvalue())
            self.assertIn(workspace.LOG_DISARMED, log.getvalue())
            rewrite.assert_not_called()
            indexer.write_text(INDEX)
            attn, sparse = root / workspace.GATHER_PATH, root / workspace.LOGITS_PATH
            for path in (attn, sparse):
                path.parent.mkdir(parents=True)
            attn.write_text(ATTN)
            sparse.write_text(PREFILL.replace("clean_logits=False", "clean_logits=True"))
            with self.assertRaisesRegex(ValueError, "prefill differs"):
                workspace.install_gather(root, rewrite, {})
            rewrite.assert_not_called()
            sparse.write_text(PREFILL)
            with self.assertRaisesRegex(ValueError, "did not persist"):
                workspace.install_gather(root, rewrite, {})
            self.assertNotIn(workspace.LOG_ENGAGED, log.getvalue())

            def apply(path, transform):
                path.write_text(transform(path.read_text()))
                return "applied"

            rewrite.reset_mock()
            rewrite.side_effect = apply
            for _ in range(2):
                self.assertEqual(workspace.install_gather(root, rewrite, {}), "gather applied, logits applied")
            self.assertEqual(rewrite.call_args_list, [
                call(attn, workspace.patch_gather_source), call(sparse, workspace.patch_logits_source)
            ] * 2)
            self.assertEqual(log.getvalue().count("dsv41: indexer sources prepared"), 2)
            self.assertNotIn(workspace.LOG_ENGAGED, log.getvalue())


if __name__ == "__main__":
    unittest.main()
