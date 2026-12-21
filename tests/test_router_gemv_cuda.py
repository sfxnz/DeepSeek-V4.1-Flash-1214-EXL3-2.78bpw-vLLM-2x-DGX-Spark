"""CPU unit tests for the CUDA BF16->FP32 router GEMV fast path in router_gemv.py / router_gemv_cuda.cu."""

from __future__ import annotations

import ast
import sys
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "docker" / "patch"
sys.path.insert(0, str(PATCH))
import router_gemv as rg  # noqa: E402


class FakeTensor:
    """Minimal CPU numpy-backed tensor implementing the subset used by router_gemv."""

    def __init__(self, arr: np.ndarray, dtype="bf16", cuda=True, contiguous=True, ptr=1 << 20, device="cuda:0"):
        self._arr = np.asarray(arr, dtype=np.float32)
        self.dtype = dtype
        self.is_cuda = cuda
        self._contiguous = contiguous
        self._ptr = ptr
        self.device = device

    @property
    def shape(self):
        return self._arr.shape

    def dim(self):
        return self._arr.ndim

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr

    def numel(self):
        return self._arr.size

    def float(self):
        return FakeTensor(self._arr.astype(np.float32), dtype="fp32", cuda=self.is_cuda, device=self.device)

    def to(self, dtype):
        return FakeTensor(self._arr.copy(), dtype=dtype, cuda=self.is_cuda, device=self.device)

    def abs(self):
        return FakeTensor(np.abs(self._arr), dtype=self.dtype, cuda=self.is_cuda, device=self.device)

    def max(self):
        return FakeTensor(np.array(self._arr.max(), dtype=np.float32), dtype="fp32")

    def pow(self, p):
        return FakeTensor(np.power(self._arr, p), dtype="fp32")

    def mean(self):
        return FakeTensor(np.array(self._arr.mean(), dtype=np.float32), dtype="fp32")

    def sqrt(self):
        return FakeTensor(np.sqrt(self._arr), dtype="fp32")

    def isfinite(self):
        return FakeTensor(np.isfinite(self._arr).astype(np.float32), dtype="bool")

    def all(self):
        return FakeTensor(np.array(bool(np.all(self._arr != 0)), dtype=np.float32), dtype="bool")

    def item(self):
        if self.dtype == "bool":
            return bool(self._arr.item() != 0)
        return float(self._arr.item())

    def __sub__(self, other):
        return FakeTensor(self._arr - other._arr, dtype="fp32")

    def __mul__(self, scalar):
        return FakeTensor(self._arr * float(scalar), dtype=self.dtype)

    @property
    def T(self):
        return FakeTensor(self._arr.T, dtype=self.dtype, cuda=self.is_cuda, contiguous=False, device=self.device)


def _make_fake_torch(capturing=False):
    rng = np.random.default_rng(0)

    class _Gen:
        def __init__(self, device=None):
            self._rng = np.random.default_rng(0)

        def manual_seed(self, seed):
            self._rng = np.random.default_rng(seed)
            return self

    def randn(*shape, device="cuda:0", generator=None):
        g = generator._rng if generator is not None else rng
        return FakeTensor(g.standard_normal(shape).astype(np.float32), dtype="fp32", device=device)

    def empty(shape, dtype="fp32", device="cuda:0"):
        return FakeTensor(np.zeros(shape, dtype=np.float32), dtype=dtype, device=device)

    def mm(a, b, out_dtype=None):
        res = (a._arr.astype(np.float64) @ b._arr.astype(np.float64)).astype(np.float32)
        return FakeTensor(res, dtype=out_dtype or "fp32", device=a.device)

    cap = {"flag": capturing}
    fake_cuda = types.SimpleNamespace(
        is_current_stream_capturing=lambda: cap["flag"],
        is_available=lambda: False,
        _cap=cap,
    )
    return types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        int32="i32",
        Generator=_Gen,
        randn=randn,
        empty=empty,
        mm=mm,
        cuda=fake_cuda,
    )


def _to_bf16_f32(arr: np.ndarray) -> np.ndarray:
    u = arr.astype(np.float32).view(np.uint32)
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u.view(np.float32)


def _simulate_cuda_warp_gemv(x_f32: np.ndarray, w_f32: np.ndarray, warps_per_row: int) -> np.ndarray:
    """Pure-numpy mirror of router_gemv_cuda.cu lane mapping, dual-acc, and warp/smem reductions."""
    m, k = x_f32.shape
    n = w_f32.shape[0]
    assert k % 8 == 0
    k_vecs = k // 8
    tile_vecs = 128 if warps_per_row == 4 else 64
    num_tiles = (k_vecs + tile_vecs - 1) // tile_vecs
    pad_vecs = num_tiles * tile_vecs - k_vecs
    x_pad = np.pad(x_f32, ((0, 0), (0, pad_vecs * 8))).reshape(m, num_tiles, tile_vecs, 8)
    w_pad = np.pad(w_f32, ((0, 0), (0, pad_vecs * 8))).reshape(n, num_tiles, tile_vecs, 8)

    # Accumulate per (m, n, sub_warp, lane)
    steps_per_tile = tile_vecs // (warps_per_row * 32)
    acc = np.zeros((m, n, warps_per_row, 32), dtype=np.float32)
    dual = m <= 4
    acc1 = np.zeros_like(acc) if dual else None
    for t in range(num_tiles):
        for sw in range(warps_per_row):
            for s in range(steps_per_tile):
                v0 = (s * 32) if warps_per_row == 1 else (sw * 32)
                xt = x_pad[:, t, v0 : v0 + 32, :]  # (M, 32, 8)
                wt = w_pad[:, t, v0 : v0 + 32, :]  # (N, 32, 8)
                for i in range(8):
                    prod = xt[:, None, :, i] * wt[None, :, :, i]
                    if dual and (i & 1):
                        acc1[:, :, sw, :] = (acc1[:, :, sw, :] + prod).astype(np.float32)
                    else:
                        acc[:, :, sw, :] = (acc[:, :, sw, :] + prod).astype(np.float32)
    if dual:
        acc = (acc + acc1).astype(np.float32)
    # Warp butterfly XOR reduction (16, 8, 4, 2, 1)
    for stride in (16, 8, 4, 2, 1):
        acc = (acc[:, :, :, :stride] + acc[:, :, :, stride:]).astype(np.float32)
    warp_sums = acc[:, :, :, 0]  # (M, N, warps_per_row)
    out = warp_sums[:, :, 0].copy()
    for sw in range(1, warps_per_row):
        out = (out + warp_sums[:, :, sw]).astype(np.float32)
    return out


class CudaConfigAndSourceTests(unittest.TestCase):
    def test_cuda_env_defaults_on_and_disables_on_zero(self):
        self.assertTrue(rg.cuda_enabled({}))
        self.assertTrue(rg.cuda_enabled({"DSV41_ROUTER_GEMV_CUDA": ""}))
        self.assertTrue(rg.cuda_enabled({"DSV41_ROUTER_GEMV_CUDA": "1"}))
        self.assertFalse(rg.cuda_enabled({"DSV41_ROUTER_GEMV_CUDA": "0"}))
        self.assertFalse(rg.cuda_enabled({"DSV41_ROUTER_GEMV_CUDA": " 0 "}))

    def test_cuda_m_buckets(self):
        for m in range(1, rg.MAX_M + 1):
            b = rg.cuda_m_bucket(m)
            self.assertIn(b, rg.CUDA_M_BUCKETS)
            self.assertGreaterEqual(b, m)
        self.assertEqual(rg.cuda_m_bucket(1), 1)
        self.assertEqual(rg.cuda_m_bucket(3), 4)
        self.assertEqual(rg.cuda_m_bucket(5), 6)
        self.assertEqual(rg.cuda_m_bucket(6), 6)
        self.assertEqual(rg.cuda_m_bucket(17), 24)
        with self.assertRaises(ValueError):
            rg.cuda_m_bucket(0)
        with self.assertRaises(ValueError):
            rg.cuda_m_bucket(25)

    def test_select_cuda_config_gb10_grid_balance(self):
        # Draft router N=128: R1_W4 (128 CTAs) for M<=8, R2_W2 (64 CTAs) for M>8.
        for m in (1, 4, 6, 8):
            self.assertEqual(rg.select_cuda_config(m, 128), rg.CUDA_CFG_R1_W4)
        for m in (9, 16, 24):
            self.assertEqual(rg.select_cuda_config(m, 128), rg.CUDA_CFG_R2_W2)
        # Target router N=384 (96 CTAs = 2.00 CTAs/SM on 48 SMs) and compressor N=512 (128 CTAs).
        for n in (384, 512):
            for m in (1, 6, 16, 24):
                self.assertEqual(rg.select_cuda_config(m, n), rg.CUDA_CFG_R4_W1)
        # Compressor N=1024 (128 CTAs with 8 warps/CTA).
        for m in (1, 6, 16, 24):
            self.assertEqual(rg.select_cuda_config(m, 1024), rg.CUDA_CFG_R8_W1)

    def test_static_shared_memory_fits_48kib_for_every_valid_config(self):
        for cfg in (rg.CUDA_CFG_R4_W1, rg.CUDA_CFG_R8_W1, rg.CUDA_CFG_R2_W2, rg.CUDA_CFG_R1_W4):
            max_m = 8 if cfg == rg.CUDA_CFG_R1_W4 else rg.MAX_M
            for m in range(1, max_m + 1):
                smem = rg.cuda_smem_bytes(m, cfg)
                self.assertLessEqual(smem, 49152, (m, cfg, smem))
        with self.assertRaises(ValueError):
            rg.cuda_smem_bytes(9, rg.CUDA_CFG_R1_W4)

    def test_cuda_build_dir_policy(self):
        d1 = rg.cuda_build_dir("abc123456789", {"DSV41_JIT_CACHE_DIR": "/cache/jit/dsv41"})
        self.assertEqual(d1, Path("/cache/jit/dsv41/dsv41-router-cuda-abc123456789"))
        d2 = rg.cuda_build_dir("abc123456789", {"DSV41_JIT_CACHE_DIR": ""})
        self.assertIn(d2.parent, (Path("/cache/jit"), Path("/tmp")))
        self.assertEqual(d2.name, "dsv41-router-cuda-abc123456789")

    def test_cuda_source_contract_and_hygiene(self):
        cu_path = rg.cuda_source_path()
        self.assertTrue(cu_path.is_file())
        self.assertEqual(len(rg.cuda_source_tag()), 12)
        cu_src = cu_path.read_text()
        self.assertIn("router_gemv_bf16_f32", cu_src)
        self.assertIn('m.attr("ABI") = 1;', cu_src)
        self.assertIn("static_assert(sizeof(Smem) <= 49152", cu_src)
        # Zero global split-K scratch or atomics.
        self.assertNotIn("atomicAdd", cu_src)
        self.assertNotIn("cudaMalloc", cu_src)
        # No em dashes anywhere in our owned files.
        for path in (cu_path, PATCH / "router_gemv.py", Path(__file__)):
            self.assertNotIn("\u2014", path.read_text(), str(path))

    def test_engagement_audit_marker_matches_both_backends(self):
        tree = ast.parse((PATCH / "router_gemv.py").read_text())
        markers = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                name = getattr(node.targets[0], "id", "")
                if name in ("LOG_ENGAGED", "LOG_DISARMED"):
                    markers[name] = ast.literal_eval(node.value)
        self.assertEqual(markers["LOG_ENGAGED"], rg.LOG_ENGAGED)
        self.assertIn(rg.LOG_ENGAGED, f"{rg.LOG_ENGAGED} cuda ok (n=384 k=5120)")
        self.assertIn(rg.LOG_ENGAGED, "dsv41: router gemv self-check bit-exact (n=384 k=5120)")


class NumericalToleranceTests(unittest.TestCase):
    def test_warp_reduction_parity_across_k_and_warps_per_row(self):
        rng = np.random.default_rng(7)
        for m, n, k, wpr in (
            (1, 32, 5120, 1),
            (6, 32, 5120, 1),
            (8, 32, 5120, 4),
            (16, 32, 5120, 2),
            (24, 32, 5120, 1),
            (5, 17, 320, 1),  # partial tail K and odd N
        ):
            x = _to_bf16_f32(rng.standard_normal((m, k)))
            for w_scale in (0.03, 1.0):
                w = _to_bf16_f32(rng.standard_normal((n, k)) * w_scale)
                ref = FakeTensor((x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32), dtype="fp32")
                got = FakeTensor(_simulate_cuda_warp_gemv(x, w, wpr), dtype="fp32")
                max_abs, rel_rms, _, ok = rg.cuda_error_metrics(got, ref)
                self.assertTrue(ok, (m, n, k, wpr, w_scale, max_abs, rel_rms))
                self.assertLess(rel_rms, 1e-6)

    def test_cuda_error_metrics_catches_corruption_and_nan(self):
        ref = FakeTensor(np.ones((6, 384), dtype=np.float32) * 2.0, dtype="fp32")
        bad = FakeTensor(ref._arr.copy(), dtype="fp32")
        bad._arr[0, 0] += 1e-2
        _, _, _, ok = rg.cuda_error_metrics(bad, ref)
        self.assertFalse(ok)

        nan_t = FakeTensor(ref._arr.copy(), dtype="fp32")
        nan_t._arr[1, 2] = np.nan
        _, _, _, ok_nan = rg.cuda_error_metrics(nan_t, ref)
        self.assertFalse(ok_nan)

        zero_ref = FakeTensor(np.zeros((4, 16), dtype=np.float32), dtype="fp32")
        zero_got = FakeTensor(np.full((4, 16), 1e-8, dtype=np.float32), dtype="fp32")
        _, _, _, ok_zero = rg.cuda_error_metrics(zero_got, zero_ref)
        self.assertTrue(ok_zero)


class RuntimeRoutingTests(unittest.TestCase):
    def setUp(self):
        self._saved = dict(rg._STATE)
        rg._STATE.update(
            armed=True,
            verify_left=2,
            tables={},
            kernel=None,
            mods=None,
            torch=None,
            shapes=None,
            cuda_enabled=True,
            cuda_checked={},
            cuda_ext=None,
            cuda_err=None,
            cuda_lock=None,
        )

    def tearDown(self):
        rg._STATE.clear()
        rg._STATE.update(self._saved)

    def _make_ext(self, corrupt_after: int | None = None):
        calls = {"n": 0}

        def run(x, w, y, cfg=0):
            calls["n"] += 1
            res = (x._arr.astype(np.float64) @ w._arr.astype(np.float64).T).astype(np.float32)
            if corrupt_after is not None and calls["n"] > corrupt_after:
                res[0, 0] += 0.5
            y._arr[:] = res

        return types.SimpleNamespace(ABI=1, router_gemv_bf16_f32=run), calls

    def test_cuda_fast_path_engages_for_m1_to_24_and_skips_triton(self):
        fake_torch = _make_fake_torch()
        ext, calls = self._make_ext()
        rg._STATE["torch"] = fake_torch
        w = FakeTensor(np.random.default_rng(1).standard_normal((384, 64)) * 0.03)
        x1 = FakeTensor(np.random.default_rng(2).standard_normal((1, 64)))
        x6 = FakeTensor(np.random.default_rng(3).standard_normal((6, 64)))

        with mock.patch.object(rg, "load_cuda_ext", side_effect=lambda: rg._STATE.__setitem__("cuda_ext", ext) or ext), \
             mock.patch.object(rg, "_mods", side_effect=AssertionError("Triton path must not run")), \
             redirect_stdout(StringIO()) as out:
            o1 = rg.mm_f32(x1, w)
            o6 = rg.mm_f32(x6, w)
            # During CUDA graph capture, verify_left does not decrement and no self-test reruns.
            fake_torch.cuda._cap["flag"] = True
            rg._STATE["verify_left"] = 1
            o6_cg = rg.mm_f32(x6, w)

        self.assertIn(rg.LOG_ENGAGED + " cuda ok", out.getvalue())
        self.assertNotIn(rg.LOG_DISARMED, out.getvalue())
        self.assertEqual(rg._STATE["verify_left"], 1)  # untouched during capture
        self.assertTrue(rg.cuda_error_metrics(o1, fake_torch.mm(x1, w.T, out_dtype="fp32"))[3])
        self.assertTrue(rg.cuda_error_metrics(o6, fake_torch.mm(x6, w.T, out_dtype="fp32"))[3])
        self.assertTrue(rg.cuda_error_metrics(o6_cg, fake_torch.mm(x6, w.T, out_dtype="fp32"))[3])
        # 24 * 2 selftest calls + 3 serving calls
        self.assertEqual(calls["n"], rg.MAX_M * 2 + 3)

    def test_runtime_verify_mismatch_disarms_and_returns_stock(self):
        fake_torch = _make_fake_torch()
        ext, _ = self._make_ext(corrupt_after=rg.MAX_M * 2)  # passes selftest, fails on first live call
        rg._STATE["torch"] = fake_torch
        w = FakeTensor(np.random.default_rng(4).standard_normal((128, 64)) * 0.03)
        x = FakeTensor(np.random.default_rng(5).standard_normal((4, 64)))
        ref = fake_torch.mm(x, w.T, out_dtype="fp32")

        with mock.patch.object(rg, "load_cuda_ext", side_effect=lambda: rg._STATE.__setitem__("cuda_ext", ext) or ext), \
             redirect_stdout(StringIO()) as out:
            got = rg.mm_f32(x, w)

        self.assertFalse(rg._STATE["armed"])
        self.assertIn(rg.LOG_DISARMED, out.getvalue())
        self.assertTrue(np.array_equal(got._arr, ref._arr))

    def test_cuda_disabled_or_build_failure_falls_back_to_triton(self):
        fake_torch = _make_fake_torch()
        rg._STATE["torch"] = fake_torch
        w = FakeTensor(np.ones((384, 64), dtype=np.float32))
        x = FakeTensor(np.ones((4, 64), dtype=np.float32))

        # 1. Explicit DSV41_ROUTER_GEMV_CUDA=0 -> Triton path directly.
        rg._STATE["cuda_enabled"] = False
        with mock.patch.object(rg, "load_cuda_ext", side_effect=AssertionError("CUDA must not load")), \
             mock.patch.object(rg, "_mods", return_value=(fake_torch, None, None)) as m_mods, \
             mock.patch.object(rg, "_table", return_value={}):
            rg.mm_f32(x, w)
        m_mods.assert_called_once()

        # 2. CUDA enabled, but build raises -> falls back to Triton without LOG_DISARMED.
        rg._STATE["cuda_enabled"] = True
        rg._STATE["cuda_checked"] = {}
        with mock.patch.object(rg, "load_cuda_ext", side_effect=RuntimeError("nvcc missing")), \
             mock.patch.object(rg, "_mods", return_value=(fake_torch, None, None)) as m_mods2, \
             mock.patch.object(rg, "_table", return_value={}), \
             redirect_stdout(StringIO()) as out:
            rg.mm_f32(x, w)
        m_mods2.assert_called_once()
        self.assertIn("falling back to Triton", out.getvalue())
        self.assertNotIn(rg.LOG_DISARMED, out.getvalue())

    def test_shape_filter_and_capture_before_selftest_stay_on_cublas(self):
        fake_torch = _make_fake_torch()
        rg._STATE["torch"] = fake_torch
        w = FakeTensor(np.ones((384, 64), dtype=np.float32))
        x = FakeTensor(np.ones((4, 64), dtype=np.float32))

        # Shape excluded by DSV41_ROUTER_GEMV_N -> cuBLAS directly, no Triton fallback.
        rg._STATE["shapes"] = frozenset({128})
        with mock.patch.object(rg, "load_cuda_ext", side_effect=AssertionError("excluded shape must not compile")), \
             mock.patch.object(rg, "_mods", side_effect=AssertionError("excluded shape must not hit Triton")), \
             redirect_stdout(StringIO()) as out:
            rg.mm_f32(x, w)
        self.assertIn("left to cuBLAS", out.getvalue())
        self.assertNotIn(rg.LOG_DISARMED, out.getvalue())

        # Capturing before first eager call -> cuBLAS directly, no compile/selftest inside capture.
        rg._STATE["shapes"] = None
        rg._STATE["cuda_checked"] = {}
        fake_torch.cuda._cap["flag"] = True
        with mock.patch.object(rg, "load_cuda_ext", side_effect=AssertionError("no JIT inside capture")), \
             mock.patch.object(rg, "_mods", side_effect=AssertionError("no Triton inside capture")):
            rg.mm_f32(x, w)


if __name__ == "__main__":
    unittest.main()
