# SPDX-License-Identifier: MIT
"""Exercise compile history and numerical fallback without importing torch."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

PATCH = Path(__file__).resolve().parents[1] / "docker" / "patch"
sys.path.insert(0, str(PATCH))

import mhc_det as mhc  # noqa: E402
import startup_boot_cache as boot  # noqa: E402


VERIFY = (
    "MOE_PREFILL_TC", "MOE_PREP", "SWA_META", "SWA_META_BATCHED", "ATTN_T2R",
    "CANDIDATE_MASK", "INDEXER_WP", "ENGRAM_NATIVE", "ENGRAM_EARLY",
    "ENGRAM_PREFILL_AHEAD", "DSPARK_MXFP4_GEMV",
)
CHECKS = ("gemm", "pre", "post", "wide", "overlap", "post_norm_li")


class BootTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, {boot.ENV_FLAG: "1"}))
        self.enterContext(patch.dict(boot._STATE))

    def lookup(self, name="rank", env=None):
        env = {} if env is None else env
        before = env.copy()
        status = boot.apply_env_overrides(
            image_id="image", model_path="", patch_dir=self.root / "patch",
            cache_dir=self.root / name, env=env,
        )
        self.assertEqual(env, before)
        return status

    def compile_worker(self, *, fail=False):
        class Worker:
            def compile_or_warm_up_model(self, value):
                if fail:
                    raise RuntimeError("fixture compile failure")
                return value

        with patch.dict(sys.modules, {"vllm.v1.worker.gpu_worker": NS(Worker=Worker)}):
            self.assertEqual(boot.install_worker_commit_hook(), "armed")
            self.assertEqual(boot.install_worker_commit_hook(), "already armed")
            token = object()
            self.assertIs(Worker().compile_or_warm_up_model(token), token)

    def prepare_mhc(self, fault):
        # Use the real disarm, range and fusion decisions. Substitute only
        # local device calls, packed storage and measured comparison outcomes.
        state = mhc._State()
        state.dk = object()
        state.ovl = NS(_S=NS(failed=False, armed=True), engage=Mock(), _disarm=Mock())
        state.fuse_post_li_want = True
        fn = NS(shape=(24, 20480), device="fixture")
        layer = NS(hc_attn_fn=fn, hc_ffn_fn=fn)
        packed = NS(numel=lambda: 1)
        checks = {"_selftest_" + key: Mock(return_value="mismatch" if key == fault else None)
                  for key in CHECKS}
        with patch.dict(sys.modules, {"torch": NS(cuda=NS(synchronize=Mock()))}), \
                patch.multiple(mhc, _S=state, _layers=lambda _: [layer], _is_packed=lambda _: False,
                               _pack_one=lambda _: packed, _lookup=lambda _: packed, **checks):
            boot.apply_module_cache_hit("mhc_det", mhc)
            mhc.prepare(object(), "fixture")
        checks["_selftest_" + fault].assert_called()
        if fault in ("gemm", "pre", "post"):
            self.assertTrue(state.failed)
            self.assertFalse(state.on)
        else:
            self.assertTrue(state.on)
            self.assertEqual(state.max_t, mhc.MAX_T if fault == "wide" else mhc.WIDE_T)
            self.assertEqual(state.wide_failed, fault == "wide")
            self.assertEqual(state.ovl._disarm.called, fault == "overlap")
            self.assertEqual(state.ovl.engage.called, fault != "overlap")
            self.assertEqual(state.fuse_post_li_on, fault == "wide")

    def test_compile_success_after_fallback_cannot_approve_the_next_boot(self):
        for fault in CHECKS:
            for prior in (False, True):
                with self.subTest(fault=fault, prior=prior):
                    hit, _, path = self.lookup(fault)
                    self.assertEqual(hit, prior)
                    self.prepare_mhc(fault)
                    self.compile_worker()
                    self.assertTrue(path.is_file())
                    self.assertEqual(boot.is_cache_hit(), prior)
        statuses = re.findall(r"boot self-test cache: (hit|miss)\b", self.log.getvalue())
        self.assertEqual(statuses, ["miss", "hit"] * len(CHECKS))
        self.assertNotIn("pass sentinel", self.log.getvalue())

    def test_missing_or_explicit_verify_settings_are_preserved(self):
        explicit = {"DSV41_" + name + "_VERIFY": str(i) for i, name in enumerate(VERIFY)}
        for settings in ({}, explicit):
            with self.subTest(explicit=bool(settings)):
                hit, sig, path = self.lookup(env=settings)
                self.assertFalse(hit)
                boot.write_sentinel(sig, path)
                self.assertTrue(self.lookup(env=settings)[0])
        self.assertEqual(boot.CACHE_HIT_VERIFY_OVERRIDES, {})
        site = (PATCH / "sitecustomize.py").read_text()
        self.assertNotIn("apply_module_cache_hit", site)
        self.assertNotIn("_make_boot_cache_skip", site)

    def test_legacy_invalid_and_one_sided_receipts_never_grant_a_verdict(self):
        _, sig, path = self.lookup()
        path.parent.mkdir()
        old = path.with_name(f"selftest_ok_{sig[:16]}.json")
        payload = json.dumps({"sig": sig, "pid": 1, "timestamp": 0, "image_id": "image"})
        old.write_text(payload)
        self.assertFalse(self.lookup()[0])
        path.write_text(payload)
        self.assertFalse(self.lookup()[0])
        boot.write_sentinel(sig, path)
        other = path.with_name("other")
        path.rename(other)
        path.symlink_to(other)
        self.assertFalse(self.lookup()[0])
        self.compile_worker()
        self.assertFalse(path.is_symlink())
        self.assertEqual(old.read_text(), payload)
        self.assertEqual(other.read_bytes(), path.read_bytes())

        for rank, prior in (("rank", True), ("peer", False)):
            self.assertEqual(self.lookup(rank)[0], prior)
            draft = NS(_WKV_VERIFIED=False, _MARKOV_VERIFIED=False)
            boot.apply_module_cache_hit("dspark_fast_draft", draft)
            self.assertFalse(draft._WKV_VERIFIED)
            self.assertFalse(draft._MARKOV_VERIFIED)
            self.assertFalse(hasattr(draft, "_dsv41_boot_cached"))

    def test_compile_failure_records_nothing_and_write_error_is_visible(self):
        _, _, path = self.lookup()
        with self.assertRaisesRegex(RuntimeError, "fixture compile failure"):
            self.compile_worker(fail=True)
        self.assertFalse(path.exists())
        with patch.object(boot, "write_sentinel", side_effect=OSError("private detail")):
            self.compile_worker()
        self.assertIn(boot.LOG_DISARMED, self.log.getvalue())
        self.assertNotIn("private detail", self.log.getvalue())
        self.assertFalse(path.exists())

    def test_off_installs_no_commit_hook(self):
        with patch.dict(os.environ, {boot.ENV_FLAG: "0"}):
            self.assertEqual(boot.install_worker_commit_hook(), "off")


if __name__ == "__main__":
    unittest.main()
