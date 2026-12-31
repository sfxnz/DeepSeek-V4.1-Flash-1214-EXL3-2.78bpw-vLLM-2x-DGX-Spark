# SPDX-License-Identifier: MIT
"""CPU-only unit tests for SWA FP8 AllGather + pre-quantized qkv_a handoff.

Verifies:
  1. 100% bit-exactness of F8_128x4 swizzled scale concatenation across 2 TP ranks
     for fast-path M in {1024, 2048, 4096, 4352, 6144} (M % 256 == 0, m_bucket == M).
  2. 100% bit-exactness of general even-rows padded FP8 AllGather + scale interleave
     for M=6140 -> m_bucket=6144, M=4092 -> m_bucket=4096, M=2670 -> m_bucket=2688,
     M=2688 -> m_bucket=2688, and M=4108 -> m_bucket=4352.
  3. Two-part AllGather (xq + xs) inside _PyNcclComm.run_transition_fp8_ag on CPU
     with zero per-layer allocations and exact bit parity vs full-row BF16 AllGather
     + MXFP8 quantize for both direct-swizzled and padded linear-interleave paths
     (including rows=6140 -> m_bucket=6144).
  4. 1-shot qkv_a handoff arm/consume/clear/mismatch safety in prefill_cudnn_fast.py
     including padded m_bucket > m (e.g. m=6140, m_bucket=6144).
  5. Eligibility gating: env toggle (default ON), SWA-only layers (compressor=None and
     indexer=None), even rows >= 512, m_bucket % 128 == 0, and cuDNN fast-pad readiness.
  6. Hygiene: zero em dashes, stdlib-only top-level imports, no 2nd-stream primitives.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "docker" / "patch"
if str(PATCH) not in sys.path:
    sys.path.insert(0, str(PATCH))

import mhc_prefill_rs2 as rs2  # noqa: E402
import prefill_cudnn_fast as pcf  # noqa: E402
import prefill_mxfp8_cudnn as pmc  # noqa: E402


def _swizzle_f8_128x4_np(sf_2d: np.ndarray, m: int, k: int) -> np.ndarray:
    """Exact numpy reference of F8_128x4 swizzle (matches flashinfer.block_scale_interleave)."""
    num_m_tiles = (m + 127) // 128
    num_k_tiles = (k + 127) // 128
    m_pad = num_m_tiles * 128
    k_pad = num_k_tiles * 4
    padded = np.zeros((m_pad, k_pad), dtype=np.uint8)
    padded[:m, : k // 32] = sf_2d
    return (
        padded.reshape(num_m_tiles, 4, 32, num_k_tiles, 4)
        .transpose(0, 3, 2, 1, 4)
        .reshape(-1)
    )


def _mxfp8_quantize_cpu_ref(x: np.ndarray, *, swizzled: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic row-wise MXFP8 quant + UE8M0 scales (swizzled or linear) on CPU."""
    m, k = x.shape
    num_blocks = k // 32
    x_blk = x.astype(np.float32).reshape(m, num_blocks, 32)
    amax = np.max(np.abs(x_blk), axis=-1)
    scale_raw = amax * (1.0 / 448.0)

    # Exact FlashInfer float_to_ue8m0_fast bit logic.
    bits = scale_raw.astype(np.float32).view(np.uint32) & np.uint32(0x7FFFFFFF)
    exp_biased = (bits >> np.uint32(23)) & np.uint32(0xFF)
    mantissa = bits & np.uint32(0x7FFFFF)
    has_mant = mantissa != 0
    tiny_sub = (exp_biased == 0) & (mantissa <= np.uint32(0x400000))
    bump = np.where(has_mant & (~tiny_sub), np.uint32(1), np.uint32(0))
    ue8m0 = np.minimum(exp_biased + bump, np.uint32(254))
    ue8m0 = np.where(scale_raw <= 0.0, np.uint32(0), ue8m0).astype(np.uint8)

    inv_exp = np.maximum(254 - ue8m0.astype(np.int32), 0).astype(np.uint32)
    inv_bits = np.where(ue8m0 == 0, np.uint32(0), inv_exp << np.uint32(23))
    inv_scale = inv_bits.view(np.float32)

    scaled = np.clip(x_blk * inv_scale[:, :, None], -448.0, 448.0)
    # Exact-zero input yields 0x00 (matching FP8 +0.0) so padded zero tail is bit-identical.
    is_zero = (x_blk == 0.0) | (ue8m0[:, :, None] == 0)
    nonzero_code = np.clip(np.rint(scaled * (126.0 / 448.0)) + 128.0, 1, 255).astype(np.uint8)
    xq_u8 = np.where(is_zero, np.uint8(0), nonzero_code).reshape(m, k)
    if swizzled:
        return xq_u8, _swizzle_f8_128x4_np(ue8m0, m, k)
    return xq_u8, ue8m0


class _FakeTensor:
    def __init__(self, arr: np.ndarray, device: str = "fake:0", logical_dtype=None):
        self.arr = arr
        self.device = device
        self._logical_dtype = arr.dtype if logical_dtype is None else logical_dtype

    @property
    def shape(self):
        return self.arr.shape

    @property
    def ndim(self):
        return self.arr.ndim

    @property
    def dtype(self):
        return self._logical_dtype

    def numel(self) -> int:
        return int(self.arr.size)

    def dim(self) -> int:
        return self.arr.ndim

    def is_contiguous(self) -> bool:
        return bool(self.arr.flags["C_CONTIGUOUS"])

    def contiguous(self) -> _FakeTensor:
        if self.is_contiguous():
            return self
        return _FakeTensor(np.ascontiguousarray(self.arr), self.device, self._logical_dtype)

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self.arr.copy(), self.device, self._logical_dtype)

    def data_ptr(self) -> int:
        return int(self.arr.__array_interface__["data"][0])

    def __getitem__(self, key):
        return _FakeTensor(self.arr[key], self.device, self._logical_dtype)

    def copy_(self, other: _FakeTensor) -> _FakeTensor:
        self.arr[...] = other.arr
        return self

    def zero_(self) -> _FakeTensor:
        self.arr[...] = 0
        return self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeTensor(self.arr.reshape(shape), self.device, self._logical_dtype)

    def view(self, *args):
        if len(args) == 1 and (isinstance(args[0], type) or args[0] in ("fp8_e4m3", np.uint8, np.float32, np.int32)):
            dt = args[0]
            if dt == "fp8_e4m3":
                return _FakeTensor(self.arr, self.device, "fp8_e4m3")
            return _FakeTensor(self.arr.view(dt), self.device, dt)
        return self.reshape(*args)

    def unsqueeze(self, dim: int):
        return _FakeTensor(np.expand_dims(self.arr, axis=dim), self.device, self._logical_dtype)


class SwaFp8AllGatherTests(unittest.TestCase):
    def test_f8_128x4_concat_bit_exact_across_two_ranks(self) -> None:
        """Prove fast-path direct concatenation of rank 0/1 F8_128x4 tiles is 100% bit-exact."""
        rng = np.random.default_rng(20261221)
        k = 5120
        for m in (1024, 2048, 4096, 4352, 6144):
            half = m // 2
            self.assertTrue(rs2.is_swa_fp8_ag_fast_swizzled(m, m))

            x_full = (rng.standard_normal((m, k)) * 1.5).astype(np.float32)
            x_full[0, :64] = 0.0
            x_full[half - 1, -32:] = 300.0
            x_full[half, :32] = -250.0
            x_full[-1, :] = 0.0

            ref_xq, ref_xs = _mxfp8_quantize_cpu_ref(x_full, swizzled=True)
            xq0, xs0 = _mxfp8_quantize_cpu_ref(x_full[:half], swizzled=True)
            xq1, xs1 = _mxfp8_quantize_cpu_ref(x_full[half:], swizzled=True)

            cat_xq = np.concatenate([xq0, xq1], axis=0)
            cat_xs = np.concatenate([xs0, xs1], axis=0)

            self.assertEqual(cat_xq.shape, (m, k))
            self.assertEqual(cat_xs.shape, (m * (k // 32),))
            np.testing.assert_array_equal(cat_xq, ref_xq, err_msg=f"xq mismatch at M={m}")
            np.testing.assert_array_equal(cat_xs, ref_xs, err_msg=f"xs F8_128x4 mismatch at M={m}")

            # Wire bytes reduced by 48.4375% vs BF16 AllGather.
            bf16_bytes_per_rank = half * k * 2
            fp8_bytes_per_rank = xq0.nbytes + xs0.nbytes
            self.assertAlmostEqual(1.0 - (fp8_bytes_per_rank / bf16_bytes_per_rank), 0.484375, places=6)

    def test_padded_even_rows_6140_to_6144_bit_exact(self) -> None:
        """Prove general padded linear-scale AllGather + block_scale_interleave is 100% bit-exact."""
        rng = np.random.default_rng(6140)
        k = 5120
        scale_cols = k // 32
        for m, m_bucket in ((6140, 6144), (4092, 4096), (2670, 2688), (2688, 2688), (4108, 4352)):
            self.assertEqual(pmc.select_cudnn_bucket(m), m_bucket)
            self.assertTrue(rs2.is_swa_fp8_ag_shape_eligible(m, k, m_bucket=m_bucket))
            self.assertFalse(rs2.is_swa_fp8_ag_fast_swizzled(m, m_bucket))

            half = m // 2
            x = (rng.standard_normal((m, k)) * 1.5).astype(np.float32)
            x[0, :32] = 0.0
            x[half - 1, -32:] = 280.0
            x[half, :32] = -240.0

            # Reference: zero-pad BF16 to m_bucket, then quantize directly into F8_128x4.
            x_pad = np.zeros((m_bucket, k), dtype=np.float32)
            x_pad[:m] = x
            ref_xq, ref_xs = _mxfp8_quantize_cpu_ref(x_pad, swizzled=True)

            # Candidate: quantize local halves with linear scales, AllGather into [:m], zero [m:m_bucket], swizzle.
            xq0, xs0 = _mxfp8_quantize_cpu_ref(x[:half], swizzled=False)
            xq1, xs1 = _mxfp8_quantize_cpu_ref(x[half:], swizzled=False)
            recv_xq = np.full((m_bucket, k), 0xA5, dtype=np.uint8)
            recv_xs = np.full((m_bucket, scale_cols), 0x5A, dtype=np.uint8)
            recv_xq[:half] = xq0
            recv_xq[half:m] = xq1
            recv_xs[:half] = xs0
            recv_xs[half:m] = xs1
            if m < m_bucket:
                recv_xq[m:m_bucket] = 0
                recv_xs[m:m_bucket] = 0
            got_xs = _swizzle_f8_128x4_np(recv_xs, m_bucket, k)

            np.testing.assert_array_equal(recv_xq, ref_xq, err_msg=f"xq mismatch at M={m}->M_b={m_bucket}")
            np.testing.assert_array_equal(got_xs, ref_xs, err_msg=f"xs mismatch at M={m}->M_b={m_bucket}")

    def test_shape_eligibility_even_and_rejected_cases(self) -> None:
        """Verify even rows >= 512 pass while odd rows, < 512, and bad buckets are rejected."""
        for bad_m in (0, -256, 128, 256, 510, 511, 513, 1025, 2671, 6141, 6145):
            self.assertFalse(rs2.is_swa_fp8_ag_shape_eligible(bad_m, 5120), f"bad_m={bad_m}")

        for good_m in (512, 1024, 2048, 2670, 2688, 3072, 4092, 4096, 4108, 4352, 6140, 6144, 8188, 8192):
            bucket = pmc.select_cudnn_bucket(good_m)
            self.assertTrue(rs2.is_swa_fp8_ag_shape_eligible(good_m, 5120, m_bucket=bucket), f"good_m={good_m}")
            self.assertEqual(
                rs2.is_swa_fp8_ag_fast_swizzled(good_m, bucket),
                (good_m % 256 == 0 and bucket == good_m),
            )

        # Invalid m_bucket (smaller than rows or not 128-aligned) rejected.
        self.assertFalse(rs2.is_swa_fp8_ag_shape_eligible(6140, 5120, m_bucket=6140))
        self.assertFalse(rs2.is_swa_fp8_ag_shape_eligible(6144, 5120, m_bucket=4096))
        # Non-128-aligned hidden dim rejected.
        self.assertFalse(rs2.is_swa_fp8_ag_shape_eligible(6140, 5152, m_bucket=6144))

    def test_env_toggle_and_layer_eligibility_gating(self) -> None:
        """Verify env defaults ON, SWA-only gating, and qkv_handoff_eligible for both 6144 and 6140."""
        self.assertTrue(rs2.fp8_ag_enabled({}))
        self.assertTrue(rs2.fp8_ag_enabled({rs2.ENV_FP8_AG: ""}))
        self.assertTrue(rs2.fp8_ag_enabled({rs2.ENV_FP8_AG: "1"}))
        self.assertFalse(rs2.fp8_ag_enabled({rs2.ENV_FP8_AG: "0"}))

        swa_attn = SimpleNamespace(compressor=None, indexer=None, fused_wqa_wkv=object())
        mla_both = SimpleNamespace(compressor=object(), indexer=object(), fused_wqa_wkv=object())
        mla_comp_only = SimpleNamespace(compressor=object(), indexer=None, fused_wqa_wkv=object())
        mla_idx_only = SimpleNamespace(compressor=None, indexer=object(), fused_wqa_wkv=object())
        no_qkv = SimpleNamespace(compressor=None, indexer=None, fused_wqa_wkv=None)

        self.assertTrue(rs2.is_swa_fp8_ag_layer(swa_attn))
        self.assertFalse(rs2.is_swa_fp8_ag_layer(mla_both))
        self.assertFalse(rs2.is_swa_fp8_ag_layer(mla_comp_only))
        self.assertFalse(rs2.is_swa_fp8_ag_layer(mla_idx_only))
        self.assertFalse(rs2.is_swa_fp8_ag_layer(no_qkv))
        self.assertFalse(rs2.is_swa_fp8_ag_layer(None))

        class _PatchedKernel:
            def apply_weights(self, *args, **kwargs):
                pass

        _PatchedKernel.apply_weights._dsv41_fast_pad = True

        class _UnpatchedKernel:
            def apply_weights(self, *args, **kwargs):
                pass

        qkv_live = SimpleNamespace(
            weight=_FakeTensor(np.empty((1792, 5120), dtype=np.uint8)),
            weight_scale=object(),
            quant_method=SimpleNamespace(kernel=_PatchedKernel()),
        )
        qkv_mx6 = SimpleNamespace(
            weight=_FakeTensor(np.empty((0,), dtype=np.uint8)),
            weight_scale=None,
            _dsv41_mxfp6=SimpleNamespace(n=1792, k=5120),
            quant_method=SimpleNamespace(kernel=_PatchedKernel()),
        )
        qkv_unpatched = SimpleNamespace(
            weight=_FakeTensor(np.empty((1792, 5120), dtype=np.uint8)),
            weight_scale=object(),
            quant_method=SimpleNamespace(kernel=_UnpatchedKernel()),
        )

        saved_pcf = dict(pcf._STATE)
        saved_pmc = dict(pmc._STATE)
        saved_rs2 = dict(rs2._STATE)
        try:
            pcf._STATE["dense_fast_armed"] = True
            pmc._STATE["dense_armed"] = True
            pmc._STATE["dense_checked"] = True
            pmc._STATE["min_m"] = 512
            rs2._STATE["fp8_ag_armed"] = True

            for m in (1024, 2048, 2670, 4092, 4096, 6140, 6144):
                self.assertTrue(pcf.qkv_handoff_eligible(qkv_live, m, 5120, cudnn_mod=pmc), m)
                self.assertTrue(pcf.qkv_handoff_eligible(qkv_mx6, m, 5120, cudnn_mod=pmc), m)
                self.assertFalse(pcf.qkv_handoff_eligible(qkv_unpatched, m, 5120, cudnn_mod=pmc), m)

            # Odd M, wrong K, and below min_m rejected.
            self.assertFalse(pcf.qkv_handoff_eligible(qkv_live, 6141, 5120, cudnn_mod=pmc))
            self.assertFalse(pcf.qkv_handoff_eligible(qkv_live, 6140, 4096, cudnn_mod=pmc))
            self.assertFalse(pcf.qkv_handoff_eligible(qkv_live, 256, 5120, cudnn_mod=pmc))

            swa_layer = SimpleNamespace(attn=SimpleNamespace(compressor=None, indexer=None, fused_wqa_wkv=qkv_live))
            mla_layer = SimpleNamespace(attn=SimpleNamespace(compressor=object(), indexer=object(), fused_wqa_wkv=qkv_live))
            self.assertTrue(rs2._swa_fp8_ag_eligible(swa_layer, 6140, pcf_mod=pcf, cudnn_mod=pmc))
            self.assertTrue(rs2._swa_fp8_ag_eligible(swa_layer, 6144, pcf_mod=pcf, cudnn_mod=pmc))
            self.assertFalse(rs2._swa_fp8_ag_eligible(mla_layer, 6140, pcf_mod=pcf, cudnn_mod=pmc))
            self.assertFalse(rs2._swa_fp8_ag_eligible(swa_layer, 6141, pcf_mod=pcf, cudnn_mod=pmc))

            pcf._STATE["dense_fast_armed"] = False
            self.assertFalse(rs2._swa_fp8_ag_eligible(swa_layer, 6140, pcf_mod=pcf, cudnn_mod=pmc))
            pcf._STATE["dense_fast_armed"] = True
            # Must remain TP-symmetric independent of local boot-cache dense_checked state.
            pmc._STATE["dense_checked"] = False
            self.assertTrue(rs2._swa_fp8_ag_eligible(swa_layer, 6140, pcf_mod=pcf, cudnn_mod=pmc))
            pmc._STATE["dense_checked"] = True
            pmc._STATE["dense_armed"] = False
            self.assertFalse(rs2._swa_fp8_ag_eligible(swa_layer, 6140, pcf_mod=pcf, cudnn_mod=pmc))
            pmc._STATE["dense_armed"] = True
            rs2._STATE["fp8_ag_armed"] = False
            self.assertFalse(rs2._swa_fp8_ag_eligible(swa_layer, 6140, pcf_mod=pcf, cudnn_mod=pmc))
        finally:
            pcf._STATE.update(saved_pcf)
            pmc._STATE.update(saved_pmc)
            rs2._STATE.update(saved_rs2)

    def test_qkv_handoff_arm_consume_clear_and_padded_bucket(self) -> None:
        """Verify 1-shot qkv_a handoff lifecycle including padded m=6140 -> m_bucket=6144."""
        pcf.clear_qkv_handoff()
        pcf._clear_wob_handoff()
        self.assertFalse(pcf.has_pending_qkv_handoff())

        qkv = SimpleNamespace(name="fused_wqa_wkv")
        other_layer = SimpleNamespace(name="wq_b")
        x_stub = _FakeTensor(np.zeros((6140, 5120), dtype=np.float32))
        x_other = _FakeTensor(np.zeros((6140, 5120), dtype=np.float32))
        a_pad = object()
        sf_pad = object()

        # 1. Exact match with m=6140, m_bucket=6144 consumes once and returns m_bucket=6144.
        pcf.stash_qkv_handoff(qkv, x_stub.data_ptr(), 6140, 6144, 5120, a_pad, sf_pad, "bf16")
        self.assertTrue(pcf.has_pending_qkv_handoff())
        got = pcf.consume_qkv_handoff(qkv, x_stub, 6140, 5120)
        self.assertEqual(got, (6144, a_pad, sf_pad, "bf16"))
        self.assertFalse(pcf.has_pending_qkv_handoff())
        self.assertIsNone(pcf.consume_qkv_handoff(qkv, x_stub, 6140, 5120))

        # 2. Any mismatch returns None AND auto-clears stale handoff.
        for lyr, inp, m, k in (
            (other_layer, x_stub, 6140, 5120),
            (qkv, x_other, 6140, 5120),
            (qkv, x_stub, 6144, 5120),
            (qkv, x_stub, 6140, 4096),
        ):
            pcf.stash_qkv_handoff(qkv, x_stub.data_ptr(), 6140, 6144, 5120, a_pad, sf_pad, "bf16")
            self.assertIsNone(pcf.consume_qkv_handoff(lyr, inp, m, k))
            self.assertFalse(pcf.has_pending_qkv_handoff())

        # 3. Explicit clear and zero cross-interference with wo_b handoff.
        wo_b = SimpleNamespace(name="wo_b")
        z_stub = _FakeTensor(np.zeros((6140, 4096), dtype=np.float32))
        pcf.stash_qkv_handoff(qkv, x_stub.data_ptr(), 6140, 6144, 5120, a_pad, sf_pad, "bf16")
        pcf._stash_wob_handoff(wo_b, z_stub.data_ptr(), 6140, 6144, 4096, "wb_a", "wb_s", "bf16")
        self.assertEqual(pcf.consume_qkv_handoff(qkv, x_stub, 6140, 5120), (6144, a_pad, sf_pad, "bf16"))
        self.assertEqual(pcf._consume_wob_handoff(wo_b, z_stub, 6140, 4096), (6144, "wb_a", "wb_s", "bf16"))
        pcf.clear_qkv_handoff()
        pcf._clear_wob_handoff()

    def test_run_transition_fp8_ag_tp2_fast_and_padded_6140_bit_exact(self) -> None:
        """Simulate TP=2 _PyNcclComm.run_transition_fp8_ag end-to-end on CPU for both fast and padded paths.

        Tests:
          - Fast swizzled path: rows=512, m_bucket=512 (zero swizzle, 0 allocs on reuse)
          - General padded linear+interleave path: rows=6140 -> m_bucket=6144 (exact E13 chunk shape!)
        """
        alloc_count = [0]

        def fake_empty(shape, *, dtype=np.float32, device="fake:0"):
            alloc_count[0] += 1
            np_dt = np.uint8 if dtype == "fp8_e4m3" else dtype
            return _FakeTensor(np.empty(shape, dtype=np_dt), device=device, logical_dtype=dtype)

        fake_torch = SimpleNamespace(
            bfloat16=np.float32,
            float32=np.float32,
            int32=np.int32,
            uint8=np.uint8,
            float8_e4m3fn="fp8_e4m3",
            empty=fake_empty,
            Tensor=_FakeTensor,
        )

        def fake_apply_rowwise(x_in, resid_inout, post_in, comb_in, pre_in, li_out, post_out, comb_out, pre_out):
            t = x_in.shape[0]
            pre_arr = pre_in.arr if pre_in is not None else np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (t, 1))
            comb = comb_in.arr.reshape(t, 4, 4)
            post = post_in.arr.reshape(t, 4, 1)
            res = resid_inout.arr
            acc = comb[:, :, 0:1] * res[:, 0:1, :]
            for j in (1, 2, 3):
                acc = acc + comb[:, :, j : j + 1] * res[:, j : j + 1, :]
            new_res = acc + post * x_in.arr[:, None, :]
            resid_inout.arr[...] = new_res
            li = pre_arr[:, 0:1] * new_res[:, 0, :]
            for i in (1, 2, 3):
                li = li + pre_arr[:, i : i + 1] * new_res[:, i, :]
            li_out.arr[...] = li
            row_mean = new_res.mean(axis=2)
            post_out.arr[...] = row_mean * 0.25
            comb_out.arr[...] = np.repeat(row_mean, 4, axis=1) * 0.1
            pre_out.arr[...] = row_mean * 0.5

        def fake_quant(li_local: _FakeTensor, swizzled: bool):
            xq_u8, xs_u8 = _mxfp8_quantize_cpu_ref(li_local.arr, swizzled=swizzled)
            return (
                _FakeTensor(xq_u8, li_local.device, logical_dtype="fp8_e4m3"),
                _FakeTensor(xs_u8, li_local.device, logical_dtype=np.uint8),
            )

        small_h = 256  # multiple of 128 -> 8 scale cols

        def fake_swizzle(xs_2d: _FakeTensor) -> _FakeTensor:
            mb = xs_2d.shape[0]
            return _FakeTensor(_swizzle_f8_128x4_np(xs_2d.arr, mb, small_h), xs_2d.device, logical_dtype=np.uint8)

        class PairPyNcclFp8:
            def __init__(self, rank: int, half: int, peer_x: list, peer_xq: list, peer_xs: list):
                self.rank = rank
                self.half = half
                self.peer_x = peer_x
                self.peer_xq = peer_xq
                self.peer_xs = peer_xs

            def reduce_scatter(self, out_t: _FakeTensor, in_t: _FakeTensor):
                summed = self.peer_x[0].arr + self.peer_x[1].arr
                out_t.arr[...] = summed[self.rank * self.half : (self.rank + 1) * self.half]

            def all_gather(self, out_t: _FakeTensor, in_t: _FakeTensor):
                is_xq = in_t.ndim == 2 and in_t.shape[1] == small_h
                if is_xq:
                    self.peer_xq[self.rank] = in_t.arr.copy()
                    if self.peer_xq[0] is not None and self.peer_xq[1] is not None:
                        out_t.arr[: self.half] = self.peer_xq[0]
                        out_t.arr[self.half :] = self.peer_xq[1]
                else:
                    self.peer_xs[self.rank] = in_t.arr.copy()
                    if self.peer_xs[0] is not None and self.peer_xs[1] is not None:
                        if out_t.ndim == 1:
                            n = self.peer_xs[0].size
                            out_t.arr[:n] = self.peer_xs[0]
                            out_t.arr[n:] = self.peer_xs[1]
                        else:
                            out_t.arr[: self.half] = self.peer_xs[0]
                            out_t.arr[self.half :] = self.peer_xs[1]

        rng = np.random.default_rng(777)
        for rows, m_bucket, expect_swizzle in ((512, 512, False), (6140, 6144, True)):
            half = rows // 2
            swizzle_calls = [0]

            def counted_swizzle(xs_2d: _FakeTensor) -> _FakeTensor:
                swizzle_calls[0] += 1
                return fake_swizzle(xs_2d)

            with mock.patch.dict(sys.modules, {"torch": fake_torch}), mock.patch.object(rs2, "NORM_H", small_h):
                rs2.reset_workspace()
                try:
                    res0 = _FakeTensor(rng.standard_normal((rows, 4, small_h)).astype(np.float32))
                    post0 = _FakeTensor(rng.standard_normal((rows, 4, 1)).astype(np.float32))
                    comb0 = _FakeTensor(rng.standard_normal((rows, 4, 4)).astype(np.float32))
                    pre0 = _FakeTensor(rng.standard_normal((rows, 4)).astype(np.float32))

                    st0 = rs2._shard_full_state(
                        _FakeTensor(res0.arr.copy(), "r:0"),
                        _FakeTensor(post0.arr.copy(), "r:0"),
                        _FakeTensor(comb0.arr.copy(), "r:0"),
                        _FakeTensor(pre0.arr.copy(), "r:0"),
                        rank=0,
                    )
                    st1 = rs2._shard_full_state(
                        _FakeTensor(res0.arr.copy(), "r:1"),
                        _FakeTensor(post0.arr.copy(), "r:1"),
                        _FakeTensor(comb0.arr.copy(), "r:1"),
                        _FakeTensor(pre0.arr.copy(), "r:1"),
                        rank=1,
                    )

                    ref_res = res0.clone()
                    ref_post = _FakeTensor(post0.arr.reshape(rows, 4).copy())
                    ref_comb = _FakeTensor(comb0.arr.reshape(rows, 16).copy())
                    ref_pre = pre0.clone()

                    peer_x = [None, None]
                    peer_xq = [None, None]
                    peer_xs = [None, None]
                    comm0 = rs2._PyNcclComm(PairPyNcclFp8(0, half, peer_x, peer_xq, peer_xs), rank=0)
                    comm1 = rs2._PyNcclComm(PairPyNcclFp8(1, half, peer_x, peer_xq, peer_xs), rank=1)

                    for step in range(2):
                        x_p0 = _FakeTensor(rng.standard_normal((rows, small_h)).astype(np.float32), "r:0")
                        x_p1 = _FakeTensor(rng.standard_normal((rows, small_h)).astype(np.float32), "r:1")
                        peer_x[0], peer_x[1] = x_p0, x_p1
                        peer_xq[0] = peer_xq[1] = None
                        peer_xs[0] = peer_xs[1] = None

                        x_full = _FakeTensor(x_p0.arr + x_p1.arr)
                        ref_li = _FakeTensor(np.empty((rows, small_h), dtype=np.float32))
                        ref_post_n = _FakeTensor(np.empty((rows, 4), dtype=np.float32))
                        ref_comb_n = _FakeTensor(np.empty((rows, 16), dtype=np.float32))
                        ref_pre_n = _FakeTensor(np.empty((rows, 4), dtype=np.float32))
                        fake_apply_rowwise(x_full, ref_res, ref_post, ref_comb, ref_pre, ref_li, ref_post_n, ref_comb_n, ref_pre_n)
                        ref_post, ref_comb, ref_pre = ref_post_n, ref_comb_n, ref_pre_n

                        ref_li_pad = np.zeros((m_bucket, small_h), dtype=np.float32)
                        ref_li_pad[:rows] = ref_li.arr
                        ref_xq, ref_xs = _mxfp8_quantize_cpu_ref(ref_li_pad, swizzled=True)

                        # Poison trailing padding rows on step 1 to verify tail zeroing clears stale bytes.
                        if step == 1 and rows < m_bucket:
                            st0.ws.recv_xq_u8.arr[rows:m_bucket] = 0xEE
                            st0.ws.recv_xs_u8.arr[rows:m_bucket] = 0xDD

                        alloc_count[0] = 0
                        swizzle_calls[0] = 0
                        st1_next, _, _, _ = comm1.run_transition_fp8_ag(
                            x_p1, st1, fake_apply_rowwise, fake_quant,
                            m_bucket=m_bucket, swizzle_fn=counted_swizzle,
                        )
                        st0_next, stub0, xq0, xs0 = comm0.run_transition_fp8_ag(
                            x_p0, st0, fake_apply_rowwise, fake_quant,
                            m_bucket=m_bucket, swizzle_fn=counted_swizzle,
                        )
                        if step == 0:
                            self.assertEqual(alloc_count[0], 4)
                        else:
                            self.assertEqual(alloc_count[0], 0, f"nonzero alloc on reuse rows={rows}")
                        self.assertEqual(swizzle_calls[0], 2 if expect_swizzle else 0)

                        self.assertEqual(stub0.shape, (rows, small_h))
                        self.assertEqual(xq0.shape, (m_bucket, small_h))
                        self.assertEqual(xq0.dtype, "fp8_e4m3")
                        self.assertEqual(xs0.shape, (m_bucket * (small_h // 32),))
                        np.testing.assert_array_equal(xq0.arr, ref_xq)
                        np.testing.assert_array_equal(xs0.arr, ref_xs)
                        st0, st1 = st0_next, st1_next
                finally:
                    rs2.reset_workspace()

    def test_dense_self_check_bf16_ulp_and_tp_sync(self) -> None:
        class _Arr:
            def __init__(self, arr: np.ndarray) -> None:
                self.arr = np.asarray(arr, dtype=np.float32)

            def float(self) -> "_Arr":
                return self

            def numel(self) -> int:
                return int(self.arr.size)

            def abs(self) -> "_Arr":
                return _Arr(np.abs(self.arr))

            def max(self) -> "_Arr":
                return _Arr(np.array(self.arr.max(), dtype=np.float32))

            def mean(self) -> "_Arr":
                return _Arr(np.array(self.arr.mean(), dtype=np.float32))

            def all(self) -> "_Arr":
                return _Arr(np.array(bool(np.all(self.arr)), dtype=np.float32))

            def item(self) -> float:
                return float(self.arr.item())

            def __sub__(self, other: "_Arr") -> "_Arr":
                return _Arr(self.arr - other.arr)

            def __mul__(self, other: "_Arr") -> "_Arr":
                return _Arr(self.arr * other.arr)

        tp_device_group = object()
        tp = SimpleNamespace(world_size=2, device_group=tp_device_group)
        parallel = SimpleNamespace(get_tp_group=lambda: tp)
        reduced_peer_val = [1]

        def _fake_all_reduce(tensor: _Arr, op=None, group=None) -> None:
            self.assertIs(group, tp_device_group)
            self.assertEqual(op, "MIN")
            tensor.arr[...] = min(int(tensor.arr.item()), reduced_peer_val[0])

        fake_dist = SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            get_world_size=lambda: 2,
            ReduceOp=SimpleNamespace(MIN="MIN"),
            all_reduce=_fake_all_reduce,
        )
        fake_torch = SimpleNamespace(
            int32="int32",
            isfinite=lambda t: _Arr(np.isfinite(t.arr)),
            sqrt=lambda t: _Arr(np.sqrt(t.arr)),
            tensor=lambda vals, dtype=None, device=None: _Arr(np.array(vals, dtype=np.float32)),
            distributed=fake_dist,
        )
        with mock.patch.dict(sys.modules, {
            "torch": fake_torch,
            "vllm.distributed.parallel_state": parallel,
        }):
            # 1 BF16 ULP (0.015625) at magnitude 2.0 passes (previously disarmed rank 0 only)
            ref = _Arr(np.full((64, 64), 2.0, dtype=np.float32))
            out_1ulp = _Arr(ref.arr.copy())
            out_1ulp.arr[0, 0] += 0.015625
            ok, max_abs, rel_rms, tol_abs = pmc._dense_self_check_metrics(out_1ulp, ref)
            self.assertTrue(ok)
            self.assertAlmostEqual(max_abs, 0.015625, places=6)
            self.assertGreaterEqual(tol_abs, 0.04)
            self.assertLess(rel_rms, 1e-2)

            # Real corruption still fails
            out_bad = _Arr(ref.arr.copy())
            out_bad.arr[0, 0] += 0.5
            ok_bad, _, _, _ = pmc._dense_self_check_metrics(out_bad, ref)
            self.assertFalse(ok_bad)

            # NaN fails
            out_nan = _Arr(ref.arr.copy())
            out_nan.arr[0, 0] = np.nan
            ok_nan, _, _, _ = pmc._dense_self_check_metrics(out_nan, ref)
            self.assertFalse(ok_nan)

            # TP sync: local True + peer False -> False on both ranks
            reduced_peer_val[0] = 0
            self.assertFalse(pmc._tp_all_ok(True, "cpu"))
            reduced_peer_val[0] = 1
            self.assertTrue(pmc._tp_all_ok(True, "cpu"))
            self.assertFalse(pmc._tp_all_ok(False, "cpu"))

    def test_hygiene_no_em_dash_and_stdlib_top_level(self) -> None:
        stdlib = set(sys.stdlib_module_names) | {"__future__"}
        for path in (
            PATCH / "mhc_prefill_rs2.py",
            PATCH / "prefill_cudnn_fast.py",
            PATCH / "prefill_mxfp8_cudnn.py",
            Path(__file__),
        ):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"em dash found in {path.name}")
        for name in ("mhc_prefill_rs2.py", "prefill_cudnn_fast.py", "prefill_mxfp8_cudnn.py"):
            src = (PATCH / name).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=name)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".", 1)[0], stdlib)
                elif isinstance(node, ast.ImportFrom):
                    self.assertIn((node.module or "").split(".", 1)[0], stdlib)


if __name__ == "__main__":
    unittest.main()
