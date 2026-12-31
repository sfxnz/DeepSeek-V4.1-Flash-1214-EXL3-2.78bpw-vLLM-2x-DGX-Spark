# SPDX-License-Identifier: MIT
"""CPU-only unit tests for docker/patch/dense_gemv_mxfp6.py and dense_gemv_mxfp6.cu.

Verifies:
- stdlib-only top-level imports, zero syntax errors, and CUDA brace balance;
- E2M3 (6-bit) and E2M1 (4-bit) RN ties-to-even encode/decode exactness and
  lossless E2M3/E2M1 -> E4M3FN conversion;
- single contiguous w_tile lane-aligned kblock-major pack/unpack round-trip
  AND bit-exact simulation of CUDA LDS.32 lane reads, unpack_e2m3_4_word /
  unpack_e2m1_4_word register reconstruction, and fused E4M3FN unpack;
- F8_128x4 swizzle index agreement with prefill_mxfp8_cudnn;
- shape/stride alignment, compiled (W,S) in {(2,2),(2,3),(3,2),(3,3),(4,2)}
  kTableMx6/kTableMx4 coverage, zero-padding stage smem, and 2-CTA/SM fit on
  GB10 (101,376 B optin smem);
- engagement_audit.py LOG_ENGAGED / LOG_DISARMED marker extraction;
- no em dashes (U+2014) in any file.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import os
import random
import re
import struct
import sys
import unittest
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "docker/patch/dense_gemv_mxfp6.py"
CU_PATH = ROOT / "docker/patch/dense_gemv_mxfp6.cu"
AUDIT_PATH = ROOT / "tools/engagement_audit.py"
CUDNN_PATH = ROOT / "docker/patch/prefill_mxfp8_cudnn.py"

GB10_OPTIN_SMEM = 101_376


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _cuda_unpack_e2m3_4_word_sim(lo32: int, hi8: int, use_hi16: bool) -> int:
    """Exact Python simulation of CUDA unpack_e2m3_4_word<USE_HI16>(lo32, hi8)."""
    if use_hi16:
        b0 = (lo32 >> 16) & 0xFF
        b1 = (lo32 >> 24) & 0xFF
    else:
        b0 = lo32 & 0xFF
        b1 = (lo32 >> 8) & 0xFF
    lo_dup = b0 | (b0 << 8) | (b1 << 16) | (b1 << 24)
    lo = (lo_dup & 0x000F000F) | ((lo_dup >> 4) & 0x0F000F00)
    hi = (((hi8 & 0x33) * 0x00010010) & 0x00300030) | (((hi8 & 0xCC) * 0x00400400) & 0x30003000)
    return (lo | hi) & 0xFFFFFFFF


def _cuda_unpack_e2m1_4_word_sim(fp4_32: int, use_hi16: bool) -> int:
    """Exact Python simulation of CUDA unpack_e2m1_4_word<USE_HI16>(fp4_32)."""
    if use_hi16:
        b0 = (fp4_32 >> 16) & 0xFF
        b1 = (fp4_32 >> 24) & 0xFF
    else:
        b0 = fp4_32 & 0xFF
        b1 = (fp4_32 >> 8) & 0xFF
    dup = b0 | (b0 << 8) | (b1 << 16) | (b1 << 24)
    return (((dup << 2) & 0x003C003C) | ((dup >> 2) & 0x3C003C00)) & 0xFFFFFFFF


class ImportAndHygieneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load(MOD_PATH, "dense_gemv_mxfp6")

    def test_top_level_imports_are_stdlib_only(self) -> None:
        tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"))
        forbidden = {"torch", "triton", "flashinfer", "vllm", "numpy", "cupy", "dense_gemv"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_spdx_no_em_dashes_and_cuda_brace_balance(self) -> None:
        for path in (MOD_PATH, CU_PATH, Path(__file__)):
            text = path.read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: MIT", text, str(path))
            self.assertNotIn("\u2014", text, f"em dash found in {path}")

        # Strip comments and string literals before checking CUDA brace/paren balance.
        src = CU_PATH.read_text(encoding="utf-8")
        cleaned = re.sub(r"//[^\n]*", "", src)
        cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.S)
        cleaned = re.sub(r'"(?:\\.|[^"\\])*"', '""', cleaned)
        self.assertEqual(cleaned.count("{"), cleaned.count("}"), "unbalanced {} in dense_gemv_mxfp6.cu")
        self.assertEqual(cleaned.count("("), cleaned.count(")"), "unbalanced () in dense_gemv_mxfp6.cu")

    def test_engagement_audit_markers(self) -> None:
        audit = _load(AUDIT_PATH, "engagement_audit")
        m = audit.markers(MOD_PATH)
        self.assertIn("LOG_ENGAGED", m)
        self.assertIn("LOG_DISARMED", m)
        self.assertEqual(m["LOG_ENGAGED"], (self.mod.LOG_ENGAGED,))
        self.assertEqual(m["LOG_DISARMED"], self.mod.LOG_DISARMED)


class EnvAndInertHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load(MOD_PATH, "dense_gemv_mxfp6")

    def test_defaults_off(self) -> None:
        self.assertFalse(self.mod.enabled_from_env({}))
        self.assertFalse(self.mod.enabled_from_env({"DSV41_DENSE_MXFP6": "0"}))
        self.assertTrue(self.mod.enabled_from_env({"DSV41_DENSE_MXFP6": "1"}))
        self.assertFalse(self.mod.draft_mxfp4_from_env({}))
        self.assertTrue(self.mod.draft_mxfp4_from_env({"DSV41_DRAFT_MXFP4": "1"}))
        self.assertFalse(self.mod.free_fp8_from_env({}))
        self.assertTrue(self.mod.free_fp8_from_env({"DSV41_DENSE_MXFP6_FREE_FP8": "1"}))

    def test_shapes_from_env(self) -> None:
        all_shapes = self.mod.shapes_from_env({})
        expected = (frozenset(self.mod.CONFIGS) - {(6144, 12800), (6144, 25600)}) | {"wo_a"}
        self.assertEqual(all_shapes, expected)
        subset = self.mod.shapes_from_env({"DSV41_DENSE_MXFP6_SHAPES": "5120x1792, 1280X4096, wo_a"})
        self.assertEqual(subset, {(5120, 1792), (1280, 4096), "wo_a"})
        for bad in ("5120", "5120x", "axb", "123x456", "5120*1792"):
            with self.assertRaises(ValueError, msg=bad):
                self.mod.shapes_from_env({"DSV41_DENSE_MXFP6_SHAPES": bad})

    def test_inert_hooks_without_torch(self) -> None:
        class DummyLayer:
            pass

        class DummyX:
            shape = (4, 4, 4096)

        self.assertIsNone(self.mod.maybe_apply(DummyLayer(), object(), None))
        old_mx6 = os.environ.pop("DSV41_DENSE_MXFP6", None)
        old_mx4 = os.environ.pop("DSV41_DRAFT_MXFP4", None)
        try:
            self.assertEqual(self.mod.install(), "disabled")
            self.assertFalse(self.mod.woa_apply(DummyLayer(), DummyX(), None, None, None, (1, 1, 32)))
        finally:
            if old_mx6 is not None:
                os.environ["DSV41_DENSE_MXFP6"] = old_mx6
            if old_mx4 is not None:
                os.environ["DSV41_DRAFT_MXFP4"] = old_mx4


class DraftHeadScratchTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load(MOD_PATH, "dense_gemv_mxfp6")
        self.tile = SimpleNamespace(device="cuda:0")
        self.head = self.mod._ArmedMx6(
            (5120, 64640), "lm_head", 64640, 5120, 512, False, self.tile, [], []
        )
        self.model = SimpleNamespace(lm_head=SimpleNamespace(_dsv41_mxfp6=self.head))
        self.cuda = SimpleNamespace(is_current_stream_capturing=lambda: False)
        torch_stub = patch.dict(sys.modules, torch=SimpleNamespace(cuda=self.cuda))
        torch_stub.start()
        self.addCleanup(torch_stub.stop)

    def test_draft_conversion_releases_linear_buffers_and_caches_only_packed_head(self):
        class Scratch:
            pass

        m = self.mod
        refs = []
        packed = object()

        def unpack(tile, *, swizzle_128x4):
            self.assertIs(tile, self.tile)
            self.assertFalse(swizzle_128x4)
            weight, scales = Scratch(), Scratch()
            refs.extend((weakref.ref(weight), weakref.ref(scales)))
            return weight, scales

        def pack(weight, scales):
            self.assertIs(weight, refs[0]())
            self.assertIs(scales, refs[1]())
            return packed, dict(n=64640, k=5120, kc=512)

        ext = SimpleNamespace(plan_grid_mxfp4=lambda *args: 1)
        with patch.object(m, "unpack_to_mxfp8", unpack), patch.object(m, "pack_mxfp4", pack), \
                patch.object(m, "_ext", return_value=ext), patch.object(m, "_log"):
            state = m._ensure_draft_lmhead_mx4(self.model)
            self.assertIs(state.w_tile, packed)
            self.assertTrue(state.is_mx4)
            self.assertIs(m._ensure_draft_lmhead_mx4(self.model), state)
            self.assertEqual([ref() for ref in refs], [None, None])
            self.assertEqual(m._UNPACK_WS._w_bufs, {})
            self.assertEqual(m._UNPACK_WS._sc_bufs, {})

    def test_packed_mx4_source_preserves_its_unpack_format(self):
        m = self.mod
        self.head.is_mx4 = True
        with patch.object(m, "unpack_mxfp4_to_mxfp8", return_value=("w", "s")) as unpack, \
                patch.object(m, "pack_mxfp4") as pack:
            m._pack_draft_lmhead_mx4(self.head)
            unpack.assert_called_once_with(self.tile, swizzle_128x4=False)
            pack.assert_called_once_with("w", "s")

    def test_capture_skips_conversion_and_preserves_shared_fallback_views(self):
        m = self.mod
        self.cuda.is_current_stream_capturing = lambda: True
        views = (object(), object())
        with patch.dict(os.environ, {"DSV41_DRAFT_MXFP4": "1"}), \
                patch.object(m, "_pack_draft_lmhead_mx4") as convert, \
                patch.object(m._UNPACK_WS, "get_views", return_value=views) as get_views, \
                patch.object(m, "unpack_to_mxfp8", return_value=views) as unpack:
            self.assertIsNone(m.apply_draft_lmhead_local(self.model, object()))
            self.assertFalse(hasattr(self.model, "_dsv41_draft_lmhead_mx4"))
            convert.assert_not_called()
            self.assertIs(self.head.materialize_mxfp8(), views)
            get_views.assert_called_once_with("cuda:0", 64640, 5120, swizzle_128x4=True)
            unpack.assert_called_once_with(self.tile, out_w=views[0], out_sc=views[1], swizzle_128x4=True)


class TransientLmUnpackTests(unittest.TestCase):
    class Buffer:
        """A metadata-only CUDA buffer with its own object identity."""

        def __init__(self, shape, *, dtype, device):
            self.shape, self.dtype, self.device = shape, dtype, device

        def numel(self):
            return math.prod(self.shape)

        def view(self, *args):
            return self

        def __getitem__(self, key):
            return self

        def t(self):
            return self

    def setUp(self):
        m = self.mod = _load(MOD_PATH, "dense_gemv_mxfp6")
        self.capturing = False
        self.current_device = "cuda:1"

        @contextmanager
        def device(value):
            previous = self.current_device
            self.current_device = value
            try:
                yield
            finally:
                self.current_device = previous

        def is_capturing():
            self.assertEqual(self.current_device, self.tile.device)
            return self.capturing

        cuda = SimpleNamespace(is_current_stream_capturing=is_capturing, device=device)
        self.torch = SimpleNamespace(cuda=cuda, empty=self.Buffer, uint8="u8", float8_e4m3fn="f8")
        torch_stub = patch.dict(sys.modules, torch=self.torch)
        torch_stub.start()
        self.addCleanup(torch_stub.stop)
        log = patch.object(m, "_log")
        self.log = log.start()
        self.addCleanup(log.stop)
        self.tile = SimpleNamespace(device="cuda:0", shape=(4040, 10, 6400), is_cuda=True,
                                    is_contiguous=lambda: True, dtype="u8", contiguous=lambda: self.tile)
        self.head = m._ArmedMx6((5120, 64640), "lm_head", 64640, 5120, 512, False,
                               self.tile, [], [], freed_fp8=True)
        self.layer = SimpleNamespace(weight=SimpleNamespace(device="cuda:0"),
                                     tp_rank=0, tp_size=2, num_embeddings_per_partition=64640)
        m._shape_state[self.head.key] = "ok"

    def arm(self, flag="1"):
        m = self.mod
        with patch.dict(os.environ, {m.ENV_TRANSIENT_LM_UNPACK: flag, m.ENV_FLAG: "1"}), \
                patch.object(m, "_arm_layer", return_value=self.head):
            self.assertTrue(m.prepare_lmhead_from_dg(None, self.layer, None))
        return self.head.transient_lm

    def test_opt_in_requires_verified_tp2_target_and_live_mx6_format(self):
        self.assertIsNone(self.arm("0"))
        self.assertIsNone(self.arm("yes"))
        for target, attrs in (
            (self.head, dict(key=(5120, 1792), name="draft_lm_head", is_mx4=True,
                             freed_fp8=False, k=4096, n=64624, kc=256)),
            (self.layer, dict(tp_size=1, tp_rank=2, num_embeddings_per_partition=129280,
                              _dsv41_is_draft_layer=True)),
            (self.tile, dict(shape=(4040, 10, 4352), dtype="f8", device="cuda:1",
                             is_cuda=False, is_contiguous=lambda: False)),
        ):
            for key, val in attrs.items():
                with self.subTest(key=key), patch.object(target, key, val, create=not hasattr(target, key)):
                    self.assertIsNone(self.arm())
        with patch.dict(self.mod._shape_state, {}, clear=True):
            self.assertIsNone(self.arm())
        self.layer.tp_rank = 1
        self.assertIsNotNone(self.arm())
        self.log.assert_called_with(self.mod.LOG_TRANSIENT_LM_ARMED)

    def test_eager_mm_consumes_swizzled_views_then_releases_both(self):
        m = self.mod
        state = self.arm()
        refs = []
        q, s = SimpleNamespace(shape=(495, 5120)), object()
        output = self.Buffer((495, 64640), dtype="bf16", device="cuda:0")

        def unpack(tile, w, sc, swizzle):
            self.assertIs(tile, self.tile)
            self.assertTrue(swizzle)
            self.assertEqual((w.shape, sc.shape), ((64640, 5120), (64640 * 160,)))
            refs.extend([weakref.ref(w), weakref.ref(sc)])

        def gemm(a, b, sf_a, sf_b, *, out_dtype, backend):
            self.assertEqual((a, b, sf_a, sf_b), (q, refs[-2](), s, refs[-1]()))
            self.assertEqual((out_dtype, backend), ("bf16", "auto"))
            return output

        modules = {
            "flashinfer": SimpleNamespace(mm_mxfp8=gemm),
            "vllm.model_executor.layers.quantization.utils.mxfp8_utils": SimpleNamespace(
                mxfp8_e4m3_quantize=lambda x, is_sf_swizzled_layout: (q, s)),
            "prefill_mxfp8_cudnn": SimpleNamespace(_STATE={}, DEFAULT_MIN_M=512,
                                                   select_mm_backend=lambda *a, **kw: "auto"),
        }
        ext = SimpleNamespace(unpack_mxfp6_to_mxfp8=unpack)
        with patch.dict(sys.modules, modules), patch.object(m, "_ext", return_value=ext):
            for inputs in (dict(x2d=object()), dict(q=q, s=s)):
                out = m._fallback_unpacked_mm(self.head, orig_shape=(495, 5120),
                                              out_dtype="bf16", bias=None, **inputs)
                self.assertIs(out, output)
                self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(len(refs), 4)
        self.assertIsNone(state.capture_views)
        self.assertEqual((m._UNPACK_WS._w_bufs, m._UNPACK_WS._sc_bufs), ({}, {}))
        self.assertEqual([c.args[0] for c in self.log.call_args_list],
                         [m.LOG_TRANSIENT_LM_ARMED, m.LOG_TRANSIENT_LM_USED])

    def test_capture_after_eager_keeps_smaller_graph_pointers_and_owns_stable_views(self):
        m = self.mod
        state = self.arm()
        ws = m._UNPACK_WS
        prev = ws.get_views("cuda:0", 16384, 1280)
        ext = SimpleNamespace(unpack_mxfp6_to_mxfp8=lambda *args: None)
        with patch.object(m, "_ext", return_value=ext):
            state.unpack(self.head)
            self.assertIsNone(state.capture_views)
            self.capturing = True
            retained = state.unpack(self.head)
            self.assertEqual(self.current_device, "cuda:1")
            self.assertEqual(retained, state.capture_views)
            with patch.object(self.torch, "empty", side_effect=AssertionError("unexpected growth")):
                for self.capturing in (False, True):
                    self.assertEqual(state.unpack(self.head), retained)
                    self.assertEqual(ws.get_views("cuda:0", 16384, 1280), prev)

    def test_full_warm_workspace_is_reused_during_eager_and_capture(self):
        m = self.mod
        state = self.arm()
        warm = m._UNPACK_WS.get_views("cuda:0", self.head.n, self.head.k)
        ext = SimpleNamespace(unpack_mxfp6_to_mxfp8=lambda *args: None)
        with patch.object(m, "_ext", return_value=ext), \
                patch.object(self.torch, "empty", side_effect=AssertionError("duplicate allocation")):
            for self.capturing in (False, True, False):
                self.assertEqual(state.unpack(self.head), warm)
        self.assertIsNone(state.capture_views)
        self.log.assert_called_once_with(m.LOG_TRANSIENT_LM_ARMED)


class FormatCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load(MOD_PATH, "dense_gemv_mxfp6")

    def test_e2m3_all_64_codes_round_trip_and_lossless_e4m3(self) -> None:
        m = self.mod
        seen_pos = []
        for code in range(64):
            val = m.e2m3_decode_scalar(code)
            re_code = m.e2m3_encode_scalar(val)
            self.assertEqual(re_code, code, f"E2M3 code {code} (val={val}) re-encoded to {re_code}")
            f8 = m.e2m3_to_e4m3fn_byte(code)
            f8_val = m.e4m3fn_decode_scalar(f8)
            self.assertEqual(f8_val, val, f"E2M3 code {code}: e4m3 byte 0x{f8:02x} decoded to {f8_val} != {val}")
            if code < 32:
                seen_pos.append(val)
        self.assertEqual(seen_pos[0], 0.0)
        self.assertEqual(seen_pos[-1], 7.5)
        self.assertEqual(seen_pos, sorted(seen_pos))
        self.assertEqual(len(set(seen_pos)), 32)

    def test_e2m3_ties_to_even_and_saturation(self) -> None:
        m = self.mod
        cases = [
            (0.0625, 0.0),
            (0.1875, 0.25),
            (0.9375, 1.0),
            (1.0625, 1.0),
            (1.9375, 2.0),
            (2.125, 2.0),
            (3.875, 4.0),
            (4.25, 4.0),
            (7.25, 7.0),
            (99.0, 7.5),
            (-99.0, -7.5),
            (-1.9375, -2.0),
            (-0.0625, -0.0),
        ]
        for x, expected in cases:
            got = m.e2m3_decode_scalar(m.e2m3_encode_scalar(x))
            self.assertEqual(got, expected, f"E2M3 RN({x}) = {got}, want {expected}")
        self.assertEqual(m.e2m3_encode_scalar(float("nan")), 0)

    def test_e2m1_all_16_codes_round_trip_and_lossless_e4m3(self) -> None:
        m = self.mod
        for code in range(16):
            val = m.e2m1_decode_scalar(code)
            re_code = m.e2m1_encode_scalar(val)
            self.assertEqual(re_code, code, f"E2M1 code {code} (val={val}) re-encoded to {re_code}")
            f8 = m.e2m1_to_e4m3fn_byte(code)
            f8_val = m.e4m3fn_decode_scalar(f8)
            self.assertEqual(f8_val, val, f"E2M1 code {code}: e4m3 byte 0x{f8:02x} decoded to {f8_val} != {val}")

    def test_e2m1_ties_to_even_and_saturation(self) -> None:
        m = self.mod
        cases = [
            (0.25, 0.0),
            (0.75, 1.0),
            (1.25, 1.0),
            (1.75, 2.0),
            (2.5, 2.0),
            (3.5, 4.0),
            (5.0, 4.0),
            (5.001, 6.0),
            (100.0, 6.0),
            (-3.5, -4.0),
            (-5.0, -4.0),
            (-100.0, -6.0),
        ]
        for x, expected in cases:
            got = m.e2m1_decode_scalar(m.e2m1_encode_scalar(x))
            self.assertEqual(got, expected, f"E2M1 RN({x}) = {got}, want {expected}")
        self.assertEqual(m.e2m1_encode_scalar(float("nan")), 0)

    def test_float_to_ue8m0_edges(self) -> None:
        m = self.mod
        self.assertEqual(m.float_to_ue8m0_scalar(0.0), 0)
        self.assertEqual(m.float_to_ue8m0_scalar(-1.0), 0)
        self.assertEqual(m.float_to_ue8m0_scalar(1.0), 127)
        self.assertEqual(m.float_to_ue8m0_scalar(1.0001), 128)
        self.assertEqual(m.float_to_ue8m0_scalar(2.0), 128)
        self.assertEqual(m.float_to_ue8m0_scalar(0.5), 126)
        self.assertEqual(m.float_to_ue8m0_scalar(float("inf")), 254)

    def test_mxfp6_g32_sqnr_vs_fp32_and_vs_mxfp8(self) -> None:
        m = self.mod
        rng = random.Random(20261221)
        e4m3_pos = sorted({m.e4m3fn_decode_scalar(b) for b in range(127)})

        def quant_e4m3(v: float) -> float:
            s = -1.0 if v < 0.0 else 1.0
            a = min(abs(v), 448.0)
            best = min(e4m3_pos, key=lambda x: (abs(x - a), x))
            return s * best

        sig_fp32 = err_fp32 = sig_fp8 = err_fp8 = 0.0
        for _ in range(256):
            blk = [rng.gauss(0.0, 0.05) for _ in range(32)]
            amax = max(abs(v) for v in blk)
            ue6 = m.float_to_ue8m0_scalar(amax / 7.5)
            sc6 = math.ldexp(1.0, ue6 - 127)
            inv6 = math.ldexp(1.0, 127 - ue6)
            for v in blk:
                q6 = m.e2m3_decode_scalar(m.e2m3_encode_scalar(v * inv6)) * sc6
                sig_fp32 += v * v
                err_fp32 += (v - q6) ** 2

            ue8 = m.float_to_ue8m0_scalar(amax / 448.0)
            sc8 = math.ldexp(1.0, ue8 - 127)
            inv8 = math.ldexp(1.0, 127 - ue8)
            blk_f8 = [quant_e4m3(v * inv8) * sc8 for v in blk]
            amax8 = max(abs(v) for v in blk_f8)
            ue6_from_8 = m.float_to_ue8m0_scalar(amax8 / 7.5)
            sc6_8 = math.ldexp(1.0, ue6_from_8 - 127)
            inv6_8 = math.ldexp(1.0, 127 - ue6_from_8)
            for v8 in blk_f8:
                q6 = m.e2m3_decode_scalar(m.e2m3_encode_scalar(v8 * inv6_8)) * sc6_8
                sig_fp8 += v8 * v8
                err_fp8 += (v8 - q6) ** 2

        sqnr_vs_fp32 = 10.0 * math.log10(sig_fp32 / err_fp32)
        sqnr_vs_fp8 = 10.0 * math.log10(sig_fp8 / err_fp8)
        self.assertGreaterEqual(sqnr_vs_fp32, 30.0)
        self.assertGreaterEqual(sqnr_vs_fp8, 38.0)


class TilePackedLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load(MOD_PATH, "dense_gemv_mxfp6")

    def test_mxfp6_w_tile_round_trip_and_cuda_mma_lane_exact(self) -> None:
        m = self.mod
        rng = random.Random(121406)
        for n, k, kc in ((32, 512, 512), (48, 1280, 640), (32, 1152, 384)):
            codes = [[rng.randrange(64) for _ in range(k)] for _ in range(n)]
            # Ensure all 64 E2M3 codes appear in row 0..1
            for c in range(64):
                codes[c // 32][c % 32] = c
            scales = [[rng.randrange(1, 254) for _ in range(k // 32)] for _ in range(n)]

            w_tile = m.pack_mxfp6_tile_py(codes, scales, n, k)
            nspan = k // kc
            tbytes = m.tile_bytes_mx6(kc)
            self.assertEqual(len(w_tile), (n // 16) * nspan * tbytes)
            self.assertEqual(tbytes % 64, 0, f"MXFP6 TILE_BYTES={tbytes} for KC={kc} must be 64B aligned")
            self.assertEqual(m.decode_w_tile_shape((n // 16, nspan, tbytes), m.KB_BYTES_MX6), (n, k, kc))

            dec_codes, dec_scales = m.unpack_mxfp6_tile_py(w_tile, n, k)
            self.assertEqual(dec_codes, codes)
            self.assertEqual(dec_scales, scales)

            # Simulate CUDA kernel inner loop: linear cp.async16 of tile-span -> 3 LDS.32 + 1 LDS.U8
            kbs = kc // 32
            for tile in range(n // 16):
                for span in range(nspan):
                    stage_off = (tile * nspan + span) * tbytes
                    stage = w_tile[stage_off : stage_off + tbytes]
                    for j in range(kbs):
                        kb = span * kbs + j
                        kb_off = j * m.KB_BYTES_MX6
                        for lane in range(32):
                            r = lane >> 2
                            q = lane & 3
                            sfa_row = r + 8 * (lane & 1)
                            lo0 = struct.unpack_from("<I", stage, kb_off + lane * 4)[0]
                            lo8 = struct.unpack_from("<I", stage, kb_off + 128 + lane * 4)[0]
                            hi4 = struct.unpack_from("<I", stage, kb_off + 256 + lane * 4)[0]
                            a0 = _cuda_unpack_e2m3_4_word_sim(lo0, hi4 & 0xFF, False)
                            a1 = _cuda_unpack_e2m3_4_word_sim(lo8, (hi4 >> 8) & 0xFF, False)
                            a2 = _cuda_unpack_e2m3_4_word_sim(lo0, (hi4 >> 16) & 0xFF, True)
                            a3 = _cuda_unpack_e2m3_4_word_sim(lo8, (hi4 >> 24) & 0xFF, True)
                            sfa = stage[kb_off + 384 + sfa_row]

                            row0 = tile * 16 + r
                            row8 = row0 + 8
                            k0 = kb * 32 + 4 * q
                            k16 = k0 + 16
                            self.assertEqual([(a0 >> (8 * i)) & 0xFF for i in range(4)], codes[row0][k0 : k0 + 4])
                            self.assertEqual([(a1 >> (8 * i)) & 0xFF for i in range(4)], codes[row8][k0 : k0 + 4])
                            self.assertEqual([(a2 >> (8 * i)) & 0xFF for i in range(4)], codes[row0][k16 : k16 + 4])
                            self.assertEqual([(a3 >> (8 * i)) & 0xFF for i in range(4)], codes[row8][k16 : k16 + 4])
                            self.assertEqual(sfa, scales[tile * 16 + sfa_row][kb])
                            # Verify fused E4M3FN unpack value equivalence on a0..a3
                            for reg, r_idx, k_start in ((a0, row0, k0), (a1, row8, k0), (a2, row0, k16), (a3, row8, k16)):
                                for i in range(4):
                                    c = (reg >> (8 * i)) & 0xFF
                                    self.assertEqual(c & 0xC0, 0)
                                    self.assertEqual(
                                        m.e4m3fn_decode_scalar(m.e2m3_to_e4m3fn_byte(c)),
                                        m.e2m3_decode_scalar(codes[r_idx][k_start + i]),
                                    )

    def test_mxfp4_w_tile_round_trip_and_cuda_mma_lane_exact(self) -> None:
        m = self.mod
        rng = random.Random(121404)
        for n, k, kc in ((32, 512, 512), (48, 1280, 640), (32, 1152, 384)):
            codes = [[rng.randrange(16) for _ in range(k)] for _ in range(n)]
            for c in range(16):
                codes[0][c] = c
            scales = [[rng.randrange(1, 254) for _ in range(k // 32)] for _ in range(n)]

            w_tile = m.pack_mxfp4_tile_py(codes, scales, n, k)
            nspan = k // kc
            tbytes = m.tile_bytes_mx4(kc)
            self.assertEqual(len(w_tile), (n // 16) * nspan * tbytes)
            self.assertEqual(tbytes % 64, 0, f"MXFP4 TILE_BYTES={tbytes} for KC={kc} must be 64B aligned")
            self.assertEqual(m.decode_w_tile_shape((n // 16, nspan, tbytes), m.KB_BYTES_MX4), (n, k, kc))

            dec_codes, dec_scales = m.unpack_mxfp4_tile_py(w_tile, n, k)
            self.assertEqual(dec_codes, codes)
            self.assertEqual(dec_scales, scales)

            kbs = kc // 32
            for tile in range(n // 16):
                for span in range(nspan):
                    stage_off = (tile * nspan + span) * tbytes
                    stage = w_tile[stage_off : stage_off + tbytes]
                    for j in range(kbs):
                        kb = span * kbs + j
                        kb_off = j * m.KB_BYTES_MX4
                        for lane in range(32):
                            r = lane >> 2
                            q = lane & 3
                            sfa_row = r + 8 * (lane & 1)
                            fp4_0 = struct.unpack_from("<I", stage, kb_off + lane * 4)[0]
                            fp4_8 = struct.unpack_from("<I", stage, kb_off + 128 + lane * 4)[0]
                            a0 = _cuda_unpack_e2m1_4_word_sim(fp4_0, False)
                            a1 = _cuda_unpack_e2m1_4_word_sim(fp4_8, False)
                            a2 = _cuda_unpack_e2m1_4_word_sim(fp4_0, True)
                            a3 = _cuda_unpack_e2m1_4_word_sim(fp4_8, True)
                            sfa = stage[kb_off + 256 + sfa_row]

                            row0 = tile * 16 + r
                            row8 = row0 + 8
                            k0 = kb * 32 + 4 * q
                            k16 = k0 + 16
                            for reg, r_idx, k_start in ((a0, row0, k0), (a1, row8, k0), (a2, row0, k16), (a3, row8, k16)):
                                for i in range(4):
                                    byte = (reg >> (8 * i)) & 0xFF
                                    self.assertEqual(byte & 0xC3, 0, "E2M1 container padding bits must be zero")
                                    self.assertEqual(byte >> 2, codes[r_idx][k_start + i])
                            self.assertEqual(sfa, scales[tile * 16 + sfa_row][kb])

    def test_swz_offset_matches_prefill_cudnn_f8_128x4(self) -> None:
        m = self.mod
        cudnn = _load(CUDNN_PATH, "prefill_mxfp8_cudnn")
        k = 5120
        kb_total = k // 32
        nkt = (kb_total + 3) // 4
        seen = set()
        for row in range(256):
            for kb in range(kb_total):
                off = m.swz_offset_py(row, kb, nkt)
                self.assertNotIn(off, seen)
                seen.add(off)
                i32_idx = cudnn.f8_128x4_int32_offset(row, kb >> 2, nkt)
                self.assertEqual(off, i32_idx * 4 + (kb & 3))


class ShapeAndKernelTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load(MOD_PATH, "dense_gemv_mxfp6")
        cls.cu_src = CU_PATH.read_text(encoding="utf-8")

        def parse_table(table_name: str, macro: str):
            block = cls.cu_src.split(f"{table_name}[] = {{", 1)[1].split("};", 1)[0]
            out = set()
            for w, s, kc, mr, sa in re.findall(
                rf"{macro}\((\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(true|false)\)", block
            ):
                out.add((int(w), int(s), int(kc), int(mr), sa == "true"))
            return out

        cls.compiled_mx6 = parse_table("kTableMx6", "DSV41_MX6_BOTH")
        cls.compiled_mx4 = parse_table("kTableMx4", "DSV41_MX4_BOTH")

    @staticmethod
    def _smem_mx6(w: int, s: int, kc: int, mr: int, k: int, stream_act: bool) -> int:
        kbs = kc // 32
        stage = (kbs * 400 + 127) & ~127
        if stream_act:
            act_slot = (mr * kc + ((mr * kbs + 15) & ~15) + 127) & ~127
            return w * s * stage + 2 * act_slot
        return w * s * stage + mr * k + ((mr * (k // 32) + 15) & ~15)

    @staticmethod
    def _smem_mx4(w: int, s: int, kc: int, mr: int, k: int, stream_act: bool) -> int:
        kbs = kc // 32
        stage = (kbs * 272 + 127) & ~127
        if stream_act:
            act_slot = (mr * kc + ((mr * kbs + 15) & ~15) + 127) & ~127
            return w * s * stage + 2 * act_slot
        return w * s * stage + mr * k + ((mr * (k // 32) + 15) & ~15)

    def test_ws_tuning_variants_compiled_and_2cta_sm_fits(self) -> None:
        # All 5 (W, S) variants must be compiled for KC=512 MR=8 in both MXFP6 and MXFP4.
        for ws in ((2, 2), (2, 3), (3, 2), (3, 3), (4, 2)):
            w, s = ws
            self.assertTrue(
                any((cw, cs, ckc, cmr) == (w, s, 512, 8) for (cw, cs, ckc, cmr, _) in self.compiled_mx6),
                f"MXFP6 KC=512 MR=8 missing (W={w}, S={s})",
            )
            self.assertTrue(
                any((cw, cs, ckc, cmr) == (w, s, 512, 8) for (cw, cs, ckc, cmr, _) in self.compiled_mx4),
                f"MXFP4 KC=512 MR=8 missing (W={w}, S={s})",
            )

        # Verify zero-padding stage sizes enable 2 CTAs/SM (<= 50,688 B/CTA) on GB10:
        for w, s in ((2, 2), (2, 3), (3, 2)):
            sm6 = self._smem_mx6(w, s, 512, 8, 5120, True)
            self.assertLessEqual(2 * (sm6 + 256), GB10_OPTIN_SMEM, f"MXFP6 W={w} S={s} SA=true must fit 2 CTAs/SM")
        for w, s in ((2, 2), (2, 3), (3, 2), (3, 3), (4, 2)):
            sm4 = self._smem_mx4(w, s, 512, 8, 5120, True)
            self.assertLessEqual(2 * (sm4 + 256), GB10_OPTIN_SMEM, f"MXFP4 W={w} S={s} SA=true must fit 2 CTAs/SM")

    def test_all_1214_dense_shapes_present_aligned_and_compiled(self) -> None:
        required = {
            (5120, 1792),   # qkv_a
            (1280, 16384),  # wq_b
            (4096, 5120),   # wo_b
            (5120, 2304),   # shared_gu
            (1152, 5120),   # shared_dn
            (6144, 12800),  # engram_wkv_tp
            (5120, 64640),  # lm_head
            (1280, 4096),   # indexer.wq_b
            (15360, 5120),  # main_proj
        }
        self.assertTrue(required.issubset(self.mod.CONFIGS.keys()))

        for (k, n), (name, kc, buckets) in self.mod.CONFIGS.items():
            self.mod.validate_shape_alignment(n, k, kc)
            self.assertEqual(self.mod.tile_bytes_mx6(kc) % 64, 0, f"{name} TILE_BYTES_MX6 alignment")
            self.assertEqual([b[0] for b in buckets], [8, 16, 24], f"{name} MR buckets")

            for max_m, w, s, mr in buckets:
                self.assertEqual(max_m, mr)
                matches = [sa for (cw, cs, ckc, cmr, sa) in self.compiled_mx6 if (cw, cs, ckc, cmr) == (w, s, kc, mr)]
                self.assertTrue(matches, f"{name} M<={max_m} (W={w},S={s},KC={kc},MR={mr}) missing from kTableMx6")
                fits = any(self._smem_mx6(w, s, kc, mr, k, sa) + 256 <= GB10_OPTIN_SMEM for sa in matches)
                self.assertTrue(fits, f"{name} M<={max_m} exceeds GB10 optin smem {GB10_OPTIN_SMEM}")

    def test_woa_grouped_shape_aligned_and_compiled(self) -> None:
        g, d, k = self.mod.WOA_GROUPS, self.mod.WOA_D, self.mod.WOA_K
        name, kc, buckets = self.mod.WOA_CONFIG
        self.mod.validate_shape_alignment(g * d, k, kc, groups=g)
        self.assertEqual(g * d, 4096)
        self.assertEqual(k, 4096)
        for max_m, w, s, mr in buckets:
            matches = [sa for (cw, cs, ckc, cmr, sa) in self.compiled_mx6 if (cw, cs, ckc, cmr) == (w, s, kc, mr)]
            self.assertTrue(matches, f"{name} M<={max_m} missing from kTableMx6")
            fits = any(self._smem_mx6(w, s, kc, mr, k, sa) + 256 <= GB10_OPTIN_SMEM for sa in matches)
            self.assertTrue(fits, f"{name} M<={max_m} exceeds GB10 optin smem")

    def test_draft_mxfp4_shapes_aligned_and_compiled(self) -> None:
        required_draft = {
            (5120, 64640),  # draft lm_head
            (15360, 5120),  # main_proj
            (5120, 1792),   # draft qkv_a
            (1280, 16384),  # draft wq_b
            (4096, 5120),   # draft wo_b
            (5120, 2304),   # draft shared_gu
            (1152, 5120),   # draft shared_dn
        }
        self.assertTrue(required_draft.issubset(self.mod.DRAFT_MXFP4_CONFIGS.keys()))
        for (k, n), (name, kc, buckets) in self.mod.DRAFT_MXFP4_CONFIGS.items():
            self.mod.validate_shape_alignment(n, k, kc)
            self.assertEqual(self.mod.tile_bytes_mx4(kc) % 64, 0, f"{name} TILE_BYTES_MX4 alignment")
            for max_m, w, s, mr in buckets:
                matches = [sa for (cw, cs, ckc, cmr, sa) in self.compiled_mx4 if (cw, cs, ckc, cmr) == (w, s, kc, mr)]
                self.assertTrue(matches, f"{name} M<={max_m} missing from kTableMx4")
                fits = any(self._smem_mx4(w, s, kc, mr, k, sa) + 256 <= GB10_OPTIN_SMEM for sa in matches)
                self.assertTrue(fits, f"{name} M<={max_m} exceeds GB10 optin smem")

    def test_single_stream_ptx_and_smem_hwm(self) -> None:
        self.assertIn(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e4m3.f32.ue8m0",
            self.cu_src,
        )
        self.assertIn(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0",
            self.cu_src,
        )
        # Single contiguous w_tile pointer in ParamsTile (no split w_lo/w_hi/wscale buffers)
        self.assertIn("const uint8_t* w_tile;", self.cu_src)
        self.assertNotIn("const uint8_t* w_lo;", self.cu_src)
        self.assertNotIn("const uint8_t* w_hi;", self.cu_src)
        self.assertIn("ensure_smem_attr_mx6", self.cu_src)
        self.assertIn("ensure_smem_attr_mx4", self.cu_src)
        self.assertEqual(self.cu_src.count("cudaFuncSetAttribute("), 2)


if __name__ == "__main__":
    unittest.main()
