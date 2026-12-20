# SPDX-License-Identifier: MIT
"""CPU tests for fused MLA output ownership and the wo_a retry boundary."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import mla_prefill_fused_f8 as mla  # noqa: E402
import prefill_mxfp8_cudnn as proj  # noqa: E402


class Tensor(np.ndarray):
    """Small host arrays with the view operations used by the projection wrapper."""
    device = "cpu"

    def data_ptr(self):
        return self.ctypes.data

    def transpose(self, a, b):
        return self.swapaxes(a, b)

    def contiguous(self):
        return np.ascontiguousarray(self).view(Tensor)

    def flatten(self, start):
        return self.reshape(*self.shape[:start], -1)

    def float(self):
        return self.astype(np.float32, copy=False)

    def abs(self):
        return abs(self)


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(proj.clear_fused_woa)
        proj.clear_fused_woa()
        self.enterContext(patch.dict(proj._STATE, min_m=3))
        self.enterContext(patch.dict(mla._STATE))
        self.captured = False
        self.failures = set()
        self.groups = []
        self.stock_calls = 0
        self.reductions = []
        self.o = np.full((3, 2, 2), np.nan, dtype=np.float32).view(Tensor)
        self.pos = np.arange(3).view(Tensor)
        self.x = np.full((2, 512, 2), -1, dtype=np.int8)
        self.x[:, :3] = np.arange(12).reshape(2, 3, 2)
        self.scales = np.array([2., 3.])
        self.w = NS(weight=NS(dtype=np.int8), _dsv41_woa_cudnn_cache=(
            [np.eye(2), np.eye(2)], [5., 7.]))
        self.expected = np.concatenate((self.x[0, :3] * 10., self.x[1, :3] * 21.), axis=1)
        self.ops = NS(deep_gemm_fp8_o_proj=self.stock)
        torch = NS(
            bfloat16=np.float32, float8_e4m3fn=np.int8, isfinite=np.isfinite, sqrt=np.sqrt,
            cuda=NS(is_current_stream_capturing=lambda: self.captured),
            empty=lambda shape, dtype, device: np.empty(shape, dtype=dtype).view(Tensor),
        )
        self.enterContext(patch.dict(sys.modules, {
            "torch": torch,
            "flashinfer": NS(mm_mxfp8=self.mm),
            "vllm.models.deepseek_v4.nvidia.ops": NS(o_proj=self.ops),
        }))
        proj._install_woa()
        proj._STATE["woa_checked"] = True
        self.quant = self.enterContext(patch.object(
            proj, "fused_inv_rope_mxfp8_swizzled", return_value=(self.x, self.scales)))

    def mm(self, x, w, scale, w_scale, *, out, out_dtype, backend):
        self.groups.append((backend, scale))
        if (backend, scale) in self.failures:
            out.fill(np.nan)
            raise RuntimeError(f"failed {backend}")
        out[:] = (x @ w) * scale * w_scale

    def stock(self, o, positions, cache, wo_a, wo_b, **kw):
        self.stock_calls += 1
        if not np.isfinite(o).all():
            self.fail("read unwritten BF16 buffer")
        return wo_b(o.flatten(1))

    def reduce(self, x):
        self.reductions.append(x.copy())
        return x + 1

    def handoff(self):
        proj.stash_fused_woa(self.o.data_ptr(), self.pos.data_ptr(), 3, 512, 2, 1,
                             self.x, self.scales, wo_a=self.w)

    def consume(self, wo_b=None):
        return self.ops.deep_gemm_fp8_o_proj(
            self.o, self.pos, None, self.w, wo_b or self.reduce,
            n_groups=2, heads_per_group=1, nope_dim=2, rope_dim=0,
            o_lora_rank=2, einsum_recipe=(1, 1, 32), tma_aligned_scales=False,
        )

    def test_producer_respects_both_thresholds(self):
        class Attention:
            def forward_mqa(self, q, kv, positions, output):
                output.fill(17.)

        def unexpected_context():
            raise AssertionError("producer should not prepare a fused launch")

        with patch.dict("os.environ", {proj.ENV_WOA: "1", proj.ENV_MIN_M: "4", mla.ENV_MIN_M: "1"}), \
             patch.dict(sys.modules, {
                "vllm.forward_context": NS(get_forward_context=unexpected_context),
                "vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse": NS(
                    DeepseekV4FlashInferSM120Attention=Attention, compute_global_topk_indices_and_lens=None),
             }):
            mla.install()
            self.handoff()
            Attention().forward_mqa(self.o, None, self.pos, self.o)
        self.assertTrue((self.o == 17).all())
        self.assertIsNone(proj._FUSED_WOA_TLS.pending)

    def test_live_consumer_threshold_survives_rebind(self):
        proj._STATE["min_m"] = 1
        proj._install_woa()
        args = (self.w, 2, 2, (1, 1, 32))
        self.assertFalse(proj.woa_cudnn_ready(*args, m=2))
        self.assertTrue(proj.woa_cudnn_ready(*args, m=3))

    def test_exact_payload_and_unpadded_rows(self):
        self.handoff()
        np.testing.assert_array_equal(self.consume(), self.expected + 1)
        self.assertEqual(self.groups, [("cudnn", 2.), ("cudnn", 3.)])
        self.assertIsNone(proj._FUSED_WOA_TLS.pending)
        self.assertEqual(self.stock_calls, 0)
        self.assertEqual(len(self.reductions), 1)
        self.quant.assert_not_called()

    def test_partial_failure_replays_all_groups_from_fp8(self):
        self.handoff()
        self.failures.add(("cudnn", 3.))
        np.testing.assert_array_equal(self.consume(), self.expected + 1)
        self.assertEqual(self.groups, [("cudnn", 2.), ("cudnn", 3.), ("auto", 2.), ("auto", 3.)])
        self.assertFalse(proj._STATE["woa_armed"])
        self.assertEqual(len(self.reductions), 1)
        self.assertEqual(self.stock_calls, 0)
        self.quant.assert_not_called()
        self.o.fill(11.)
        np.testing.assert_array_equal(self.consume(), np.full((3, 4), 12.))
        self.assertEqual(self.stock_calls, 1)

    def test_failed_retry_cannot_read_raw_output(self):
        self.handoff()
        self.failures.update({("cudnn", 2.), ("auto", 3.)})
        with self.assertRaisesRegex(RuntimeError, "failed auto"):
            self.consume()
        self.assertEqual(self.stock_calls, 0)
        self.assertEqual(self.reductions, [])
        self.assertIsNone(proj._FUSED_WOA_TLS.pending)
        self.quant.assert_not_called()

    def test_eligibility_loss_never_uses_unwritten_output(self):
        for cause in ("capture", "weights", "armed", "checked"):
            with self.subTest(cause=cause), patch.dict(proj._STATE):
                self.handoff()
                self.captured = cause == "capture"
                self.w.weight.dtype = np.float32 if cause == "weights" else np.int8
                if cause in ("armed", "checked"):
                    proj._STATE["woa_" + cause] = False
                with self.assertRaisesRegex(RuntimeError, "Fused MLA handoff"):
                    self.consume()
                self.assertIsNone(proj._FUSED_WOA_TLS.pending)
        self.assertEqual(self.stock_calls, 0)
        self.assertEqual(self.reductions, [])
        self.quant.assert_not_called()

    def test_first_use_and_local_failure_each_reduce_once(self):
        for mode in ("pass", "mismatch", "failure"):
            with self.subTest(mode=mode), patch.dict(proj._STATE, woa_checked=False):
                self.reductions.clear()
                self.stock_calls = 0
                self.o[:] = self.expected.reshape(self.o.shape)
                if mode == "mismatch":
                    self.o += 10
                if mode == "failure":
                    self.failures.add(("cudnn", 3.))
                np.testing.assert_array_equal(self.consume(), self.o.flatten(1) + 1)
                self.assertEqual(proj._STATE["woa_armed"], mode == "pass")
                self.assertEqual(proj._STATE["woa_checked"], mode == "pass")
                self.assertEqual(self.stock_calls, 1)
                self.assertEqual(len(self.reductions), 1)

    def test_collective_error_is_never_retried(self):
        def error(x):
            self.reduce(x)
            raise RuntimeError("collective failure")
        self.handoff()
        with self.assertRaisesRegex(RuntimeError, "collective failure"):
            self.consume(error)
        self.assertEqual(len(self.reductions), 1)
        self.assertEqual(self.stock_calls, 0)
        self.assertTrue(proj._STATE["woa_armed"])


if __name__ == "__main__":
    unittest.main()
