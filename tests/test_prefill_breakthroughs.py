# SPDX-License-Identifier: MIT
"""CPU-only unit tests for prefill breakthrough modules:
  1. moe_prefill_tc.cuh / moe_prefill_tc.cu (rotate16 rv17b + empty K-bucket skip)
  2. mhc_prefill_rs2.py (TP2 sharded prefill mHC + AllReduce schedule)
  3. prefill_cudnn_fast.py (padded MXFP8 quant, fused wo_a->wo_b, MLA scratch pool)
  4. indexer_grouped_splits.py (vLLM 179dd0fa9 grouped prefill indexer metadata)
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "docker" / "patch"
if str(PATCH) not in sys.path:
    sys.path.insert(0, str(PATCH))

import indexer_grouped_splits as igs  # noqa: E402
import mhc_prefill_rs2 as rs2  # noqa: E402
import prefill_cudnn_fast as pcf  # noqa: E402
import prefill_mxfp8_cudnn as pmc  # noqa: E402


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Remove C/C++ comments and string/char literals for exact delimiter balance checks."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif c in ('"', "'"):
            quote = c
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\":
                    i += 2
                else:
                    i += 1
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _check_balanced_delimiters(src: str) -> tuple[bool, str]:
    clean = _strip_cpp_comments_and_strings(src)
    stack: list[str] = []
    pairs = {"}": "{", ")": "(", "]": "["}
    for pos, ch in enumerate(clean):
        if ch in "{([":
            stack.append(ch)
        elif ch in "})]":
            if not stack or stack[-1] != pairs[ch]:
                return False, f"mismatched {ch!r} at stripped offset {pos}"
            stack.pop()
    if stack:
        return False, f"unclosed delimiters remaining: {stack[-5:]}"
    return True, "ok"


class HygieneAndImportTests(unittest.TestCase):
    NEW_PY_FILES = (
        "mhc_prefill_rs2.py",
        "prefill_cudnn_fast.py",
        "indexer_grouped_splits.py",
    )
    ALL_TOUCHED_FILES = (
        "moe_prefill_tc.cuh",
        "moe_prefill_tc.cu",
        "mhc_prefill_rs2.py",
        "prefill_cudnn_fast.py",
        "prefill_mxfp8_cudnn.py",
        "indexer_grouped_splits.py",
    )

    def test_no_em_dashes_anywhere(self) -> None:
        for name in self.ALL_TOUCHED_FILES:
            text = (PATCH / name).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"em dash found in {name}")

    def test_spdx_header_and_stdlib_top_level_imports(self) -> None:
        stdlib = set(sys.stdlib_module_names) | {"__future__"}
        for name in self.NEW_PY_FILES:
            src = (PATCH / name).read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: MIT", src, name)
            tree = ast.parse(src, filename=name)
            compile(tree, name, "exec")
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertIn(top, stdlib, f"non-stdlib top-level import {top!r} in {name}")
                elif isinstance(node, ast.ImportFrom):
                    top = (node.module or "").split(".", 1)[0]
                    self.assertIn(top, stdlib, f"non-stdlib top-level import {top!r} in {name}")


class MoePrefillTcKernelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cuh = (PATCH / "moe_prefill_tc.cuh").read_text(encoding="utf-8")
        self.cu = (PATCH / "moe_prefill_tc.cu").read_text(encoding="utf-8")

    def test_cuh_rv17b_symbols_and_balance(self) -> None:
        ok, msg = _check_balanced_delimiters(self.cuh)
        self.assertTrue(ok, f"moe_prefill_tc.cuh delimiter check failed: {msg}")
        for sym in (
            "uint32_t gu_pack_register(",
            "void gu_rotate_register(",
            "void gu_rotate_legacy(",
            "template <int KG, bool BF16, bool A2_FP8>",
            "int use_rv17",
            "if (use_rv17 && hidden == 5120)",
            "gu_rotate_register<8, BF16>(",
            "gu_rotate_legacy<BF16>(",
        ):
            self.assertIn(sym, self.cuh, f"missing {sym!r} in moe_prefill_tc.cuh")
        # Preserve existing dq_dispatch counts checked by test_moe_prefill_tc.py.
        self.assertEqual(self.cuh.count("dq_dispatch<KG, kCbMcg>("), 6)
        self.assertEqual(self.cuh.count("dq_dispatch<KD, kCbMcg>("), 3)

    def test_cu_rv17_toggle_and_empty_bucket_skip_without_d2h_sync(self) -> None:
        ok, msg = _check_balanced_delimiters(self.cu)
        self.assertTrue(ok, f"moe_prefill_tc.cu delimiter check failed: {msg}")
        for sym in (
            "DSV41_MOE_PREFILL_RV17",
            "DSV41_MOE_PREFILL_RV17_DEFAULT",
            "bool rv17_enabled()",
            "gu_kernel_fp8<KG, BF16, A2_FP8>",
            "resolve_rmix_k_masks(",
            "register_rmix_k_mask(",
            "register_rmix_k_mask_from_host(",
            "clear_rmix_k_masks(",
            "if (masks.gu_mask & 1u)",
            "if (masks.gu_mask & 2u)",
            "if (masks.gu_mask & 4u)",
            "if (masks.dn_mask & 1u)",
            "if (masks.dn_mask & 2u)",
            "if (masks.dn_mask & 4u)",
        ):
            self.assertIn(sym, self.cu, f"missing {sym!r} in moe_prefill_tc.cu")

        # Zero D2H sync inside moe_prefill_tc.cu forward paths.
        for forbidden in (
            "cudaMemcpyDeviceToHost",
            "cudaStreamSynchronize",
            "cudaDeviceSynchronize",
            ".cpu()",
            ".item<",
            ".item()",
        ):
            self.assertNotIn(forbidden, self.cu, f"forbidden D2H/sync {forbidden!r} in moe_prefill_tc.cu")

        # Exact 25-arg moe_prefill_tc_rmix_split ABI preserved for test_rmix_split_source.py.
        args = self.cu.split("void moe_prefill_tc_rmix_split(", 1)[1].split(")\n{", 1)[0]
        self.assertEqual(len(args.split(",")), 25)


class MhcPrefillRs2Tests(unittest.TestCase):
    def test_env_and_log_markers(self) -> None:
        self.assertFalse(rs2.enabled({}))
        self.assertFalse(rs2.enabled({"DSV41_PREFILL_RS2": "0"}))
        self.assertTrue(rs2.enabled({"DSV41_PREFILL_RS2": "1"}))
        self.assertEqual(rs2.min_rows({}), 1024)
        self.assertEqual(rs2.min_rows({"DSV41_PREFILL_RS2_MIN_ROWS": "2048"}), 2048)
        with self.assertRaises(ValueError):
            rs2.min_rows({"DSV41_PREFILL_RS2_MIN_ROWS": "3"})
        self.assertIn("rs2", rs2.LOG_ENGAGED)
        self.assertIn("DISABLED", rs2.LOG_DISARMED)

    def test_1214_transition_eligibility_table_layers_0_to_39(self) -> None:
        plan = rs2.build_transition_plan(
            num_layers=40,
            engram_layers=(1, 14),
            ced_layer=20,
            aux_layers=(37, 38, 39),
        )
        self.assertEqual(len(plan), 40)
        summary = rs2.summarize_plan(plan)

        # Matches round47/ppnext/README.md: 25 + 11 = 36 early, 33 late = 69 total.
        self.assertEqual(summary["segment_lengths"], [25, 11, 33])
        self.assertEqual(summary["eligible_transitions"], 69)
        self.assertEqual(summary["restore_layers"], [13, 19, 36])

        # Every RS2 transition must have exactly one matching suppressed AR producer.
        self.assertEqual(
            summary["suppressed_attn_ars"] + summary["suppressed_ffn_ars"],
            summary["eligible_transitions"],
        )

        # L0: completely excluded (embedding init + single-step before Engram L1).
        self.assertFalse(plan[0].attn_rs2)
        self.assertFalse(plan[0].ffn_rs2)
        self.assertFalse(plan[0].suppress_attn_ar)
        self.assertFalse(plan[0].suppress_ffn_ar)
        self.assertFalse(plan[0].restore_after_ffn)

        # Engram layers L1, L14 and CED layer L20: attn is boundary, ffn enters sharded segment.
        for b in (1, 14, 20):
            self.assertFalse(plan[b].attn_rs2, f"layer {b} attn must be boundary")
            self.assertTrue(plan[b].ffn_rs2, f"layer {b} ffn must enter RS2")
            self.assertTrue(plan[b].enters_sharded_at_ffn, f"layer {b} must enter sharded at ffn")
            self.assertTrue(plan[b].suppress_attn_ar)
            self.assertTrue(plan[b].suppress_ffn_ar)
            self.assertFalse(plan[b].restore_after_ffn)

        # Interior segment layers: both attn and ffn RS2, both ARs suppressed, no restore.
        interior = list(range(2, 13)) + list(range(15, 19)) + list(range(21, 36))
        for i in interior:
            self.assertTrue(plan[i].attn_rs2, i)
            self.assertTrue(plan[i].ffn_rs2, i)
            self.assertTrue(plan[i].suppress_attn_ar, i)
            self.assertTrue(plan[i].suppress_ffn_ar, i)
            self.assertFalse(plan[i].restore_after_ffn, i)
            self.assertFalse(plan[i].enters_sharded_at_ffn, i)

        # Segment exit layers L13 (before Engram L14), L19 (before CED L20), L36 (before aux L37).
        for end_idx in (13, 19, 36):
            self.assertTrue(plan[end_idx].attn_rs2, end_idx)
            self.assertTrue(plan[end_idx].ffn_rs2, end_idx)
            self.assertTrue(plan[end_idx].suppress_attn_ar, end_idx)
            self.assertFalse(plan[end_idx].suppress_ffn_ar, end_idx)
            self.assertTrue(plan[end_idx].restore_after_ffn, end_idx)

        # Auxiliary tap layers L37..39: completely excluded.
        for aux_idx in (37, 38, 39):
            self.assertFalse(plan[aux_idx].attn_rs2, aux_idx)
            self.assertFalse(plan[aux_idx].ffn_rs2, aux_idx)
            self.assertFalse(plan[aux_idx].suppress_attn_ar, aux_idx)
            self.assertFalse(plan[aux_idx].suppress_ffn_ar, aux_idx)
            self.assertFalse(plan[aux_idx].restore_after_ffn, aux_idx)

    def test_wavefront_ced_layers_restore_before_every_stage_cut(self) -> None:
        plan = rs2.build_transition_plan(
            num_layers=40,
            engram_layers=(1, 14),
            ced_layers=(20, 24, 28, 32, 36),
            aux_layers=(37, 38, 39),
        )
        summary = rs2.summarize_plan(plan)
        self.assertEqual(summary["restore_layers"], [13, 19, 23, 27, 31, 35])
        for cut in (20, 24, 28, 32):
            self.assertFalse(plan[cut].attn_rs2, cut)
            self.assertTrue(plan[cut].ffn_rs2, cut)
            self.assertTrue(plan[cut].enters_sharded_at_ffn, cut)
            self.assertTrue(plan[cut - 1].restore_after_ffn, cut - 1)
            self.assertFalse(plan[cut - 1].suppress_ffn_ar, cut - 1)
        # Layer 36 alone before aux L37 has length 1 < min_segment_len=2, so excluded.
        self.assertFalse(plan[36].attn_rs2)
        self.assertFalse(plan[36].ffn_rs2)

    def test_single_stream_no_second_stream_or_async_ops(self) -> None:
        src = (PATCH / "mhc_prefill_rs2.py").read_text(encoding="utf-8")
        for forbidden in (
            "torch.cuda.Stream",
            "torch.cuda.Event",
            "record_stream",
            "wait_event",
            "comm_stream",
            "async_op=True",
        ):
            self.assertNotIn(forbidden, src, f"forbidden 2nd-stream primitive {forbidden!r} in mhc_prefill_rs2.py")

    def test_shard_slices_even_and_odd_row_coverage(self) -> None:
        for rows in (2, 3, 4, 5, 6, 7, 1024, 1025, 2670, 2671, 4108, 6144, 8188, 8189, 8192):
            e0, l0, t0 = rs2.shard_slices(rows, 0)
            e1, l1, t1 = rs2.shard_slices(rows, 1)
            self.assertEqual(e0, e1)
            self.assertEqual(t0, t1)
            self.assertEqual(t0.stop - t0.start, rows % 2)
            half = rows // 2
            self.assertEqual(e0, slice(0, 2 * half))
            self.assertEqual(l0, slice(0, half))
            self.assertEqual(l1, slice(half, 2 * half))
            covered = list(range(l0.start, l0.stop)) + list(range(l1.start, l1.stop)) + list(range(t0.start, t0.stop))
            self.assertEqual(covered, list(range(rows)))

        with self.assertRaises(ValueError):
            rs2.shard_slices(1, 0)
        with self.assertRaises(ValueError):
            rs2.shard_slices(1024, 2)

    def test_workspace_zero_alloc_and_tp2_transition_parity_cpu(self) -> None:
        """Simulate TP=2 ranks on CPU with numpy-backed fake torch tensors.

        Verifies:
          1. _Workspace grows lazily, reuses with 0 allocations for <= max_rows (including CED shrink),
             and frees on reset_workspace().
          2. Single-stream run_transition does 0 torch.empty calls per layer.
          3. Multi-step sharded transitions + restore match full-row AR + apply bit-for-bit
             for both even (16) and odd (17) row counts and pre_mix=None entry.
        """
        alloc_count = [0]

        class FakeTensor:
            def __init__(self, arr: np.ndarray, device: str = "fake:0"):
                self.arr = arr
                self.device = device

            @property
            def shape(self):
                return self.arr.shape

            @property
            def ndim(self):
                return self.arr.ndim

            @property
            def dtype(self):
                return self.arr.dtype

            def is_contiguous(self) -> bool:
                return bool(self.arr.flags["C_CONTIGUOUS"])

            def contiguous(self) -> FakeTensor:
                if self.is_contiguous():
                    return self
                return FakeTensor(np.ascontiguousarray(self.arr), self.device)

            def clone(self) -> FakeTensor:
                return FakeTensor(self.arr.copy(), self.device)

            def data_ptr(self) -> int:
                return int(self.arr.__array_interface__["data"][0])

            def __getitem__(self, key):
                return FakeTensor(self.arr[key], self.device)

            def copy_(self, other: FakeTensor) -> FakeTensor:
                self.arr[...] = other.arr
                return self

            def zero_(self) -> FakeTensor:
                self.arr[...] = 0
                return self

            def reshape(self, *shape):
                if len(shape) == 1 and isinstance(shape[0], tuple):
                    shape = shape[0]
                return FakeTensor(self.arr.reshape(shape), self.device)

            def view(self, *shape):
                return self.reshape(*shape)

            def unsqueeze(self, dim: int):
                return FakeTensor(np.expand_dims(self.arr, axis=dim), self.device)

        def fake_empty(shape, *, dtype=np.float32, device="fake:0"):
            alloc_count[0] += 1
            return FakeTensor(np.empty(shape, dtype=dtype), device=device)

        fake_torch = SimpleNamespace(
            bfloat16=np.float32,
            float32=np.float32,
            int32=np.int32,
            empty=fake_empty,
            Tensor=FakeTensor,
        )

        # Row-independent deterministic transform mirroring mhc_prefill_mega dataflow.
        def fake_apply_rowwise(step_bias: float):
            def _apply(x_in, resid_inout, post_in, comb_in, pre_in, li_out, post_out, comb_out, pre_out):
                t = x_in.shape[0]
                pre_arr = pre_in.arr if pre_in is not None else np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (t, 1))
                comb = comb_in.arr.reshape(t, 4, 4)
                post = post_in.arr.reshape(t, 4, 1)
                # Explicit unrolled 4-channel reduction so every row executes identical FP32 ops regardless of t.
                res = resid_inout.arr
                acc = comb[:, :, 0:1] * res[:, 0:1, :]
                for j in (1, 2, 3):
                    acc = acc + comb[:, :, j : j + 1] * res[:, j : j + 1, :]
                new_res = acc + post * x_in.arr[:, None, :]
                resid_inout.arr[...] = new_res
                li = pre_arr[:, 0:1] * new_res[:, 0, :]
                for i in (1, 2, 3):
                    li = li + pre_arr[:, i : i + 1] * new_res[:, i, :]
                li_out.arr[...] = li + step_bias
                row_mean = new_res.mean(axis=2)
                post_out.arr[...] = row_mean * 0.25 + step_bias
                comb_out.arr[...] = np.repeat(row_mean, 4, axis=1) * 0.1 + step_bias
                pre_out.arr[...] = row_mean * 0.5 + step_bias
            return _apply

        class PairPyNccl:
            """Synchronized 2-rank in-memory NCCL mock for single-stream collectives."""
            def __init__(self, rank: int, peer_x: list, peer_buf: list):
                self.rank = rank
                self.peer_x = peer_x
                self.peer_buf = peer_buf

            def reduce_scatter(self, out_t: FakeTensor, in_t: FakeTensor):
                half = out_t.shape[0]
                summed = self.peer_x[0].arr[: 2 * half] + self.peer_x[1].arr[: 2 * half]
                out_t.arr[...] = summed[self.rank * half : (self.rank + 1) * half]

            def all_reduce(self, in_t: FakeTensor, out_t: FakeTensor = None):
                tail_slice = slice(self.peer_x[0].shape[0] - 1, self.peer_x[0].shape[0])
                summed = self.peer_x[0].arr[tail_slice] + self.peer_x[1].arr[tail_slice]
                if out_t is None:
                    return FakeTensor(summed.copy(), in_t.device)
                out_t.arr[...] = summed
                return out_t

            def all_gather(self, out_t: FakeTensor, in_t: FakeTensor):
                # peer_buf holds [rank0_tensor, rank1_tensor] populated before gather.
                half = in_t.shape[0]
                out_t.arr[:half] = self.peer_buf[0].arr
                out_t.arr[half : 2 * half] = self.peer_buf[1].arr

        rng = np.random.default_rng(1214)
        small_h = 16
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), mock.patch.object(rs2, "NORM_H", small_h):
            rs2.reset_workspace()
            try:
                # 1. Lazy workspace growth & zero-alloc reuse across CED row shrink.
                alloc_count[0] = 0
                ws = rs2.get_workspace("fake:0", 16, dtype=np.float32)
                first_allocs = alloc_count[0]
                self.assertGreater(first_allocs, 0)
                self.assertEqual(ws.max_rows, 16)

                # Same or smaller (CED shrink 16 -> 10 -> 8) must allocate ZERO tensors.
                alloc_count[0] = 0
                self.assertIs(rs2.get_workspace("fake:0", 16, dtype=np.float32), ws)
                self.assertIs(rs2.get_workspace("fake:0", 10, dtype=np.float32), ws)
                self.assertIs(rs2.get_workspace("fake:0", 8, dtype=np.float32), ws)
                self.assertEqual(alloc_count[0], 0)

                # Larger (24 > 16) grows once.
                ws2 = rs2.get_workspace("fake:0", 24, dtype=np.float32)
                self.assertIs(ws2, ws)
                self.assertEqual(ws.max_rows, 24)
                self.assertEqual(alloc_count[0], first_allocs)

                rs2.reset_workspace()
                self.assertEqual(len(rs2._WORKSPACES), 0)

                # 2. Bit-exact TP=2 parity + 0 allocs inside run_transition for even (16) and odd (17) rows.
                for rows, init_pre_none in ((16, False), (17, False), (16, True)):
                    rs2.reset_workspace()
                    res0 = FakeTensor(rng.standard_normal((rows, 4, small_h)).astype(np.float32))
                    post0 = FakeTensor(rng.standard_normal((rows, 4, 1)).astype(np.float32))
                    comb0 = FakeTensor(rng.standard_normal((rows, 4, 4)).astype(np.float32))
                    pre0 = None if init_pre_none else FakeTensor(rng.standard_normal((rows, 4)).astype(np.float32))

                    # Pre-allocate rank 0 & rank 1 workspaces on distinct fake devices.
                    r0_res, r1_res = FakeTensor(res0.arr.copy(), "r:0"), FakeTensor(res0.arr.copy(), "r:1")
                    r0_post, r1_post = FakeTensor(post0.arr.copy(), "r:0"), FakeTensor(post0.arr.copy(), "r:1")
                    r0_comb, r1_comb = FakeTensor(comb0.arr.copy(), "r:0"), FakeTensor(comb0.arr.copy(), "r:1")
                    r0_pre = None if pre0 is None else FakeTensor(pre0.arr.copy(), "r:0")
                    r1_pre = None if pre0 is None else FakeTensor(pre0.arr.copy(), "r:1")

                    st0 = rs2._shard_full_state(r0_res, r0_post, r0_comb, r0_pre, rank=0)
                    st1 = rs2._shard_full_state(r1_res, r1_post, r1_comb, r1_pre, rank=1)

                    ref_res = res0.clone()
                    ref_post = FakeTensor(post0.arr.reshape(rows, 4).copy())
                    ref_comb = FakeTensor(comb0.arr.reshape(rows, 16).copy())
                    ref_pre = None if pre0 is None else pre0.clone()

                    peer_x: list[FakeTensor] = [None, None]
                    peer_gather: list[FakeTensor] = [None, None]
                    comm0 = rs2._PyNcclComm(PairPyNccl(0, peer_x, peer_gather), rank=0)
                    comm1 = rs2._PyNcclComm(PairPyNccl(1, peer_x, peer_gather), rank=1)

                    for step in range(3):
                        bias = 0.05 * (step + 1)
                        apply_fn = fake_apply_rowwise(bias)
                        x_p0 = FakeTensor(rng.standard_normal((rows, small_h)).astype(np.float32), "r:0")
                        x_p1 = FakeTensor(rng.standard_normal((rows, small_h)).astype(np.float32), "r:1")
                        peer_x[0], peer_x[1] = x_p0, x_p1

                        # Reference full-row AR + apply.
                        x_full = FakeTensor(x_p0.arr + x_p1.arr)
                        ref_li = FakeTensor(np.empty((rows, small_h), dtype=np.float32))
                        ref_post_next = FakeTensor(np.empty((rows, 4), dtype=np.float32))
                        ref_comb_next = FakeTensor(np.empty((rows, 16), dtype=np.float32))
                        ref_pre_next = FakeTensor(np.empty((rows, 4), dtype=np.float32))
                        apply_fn(x_full, ref_res, ref_post, ref_comb, ref_pre, ref_li, ref_post_next, ref_comb_next, ref_pre_next)
                        ref_post, ref_comb, ref_pre = ref_post_next, ref_comb_next, ref_pre_next

                        # Candidate: run both ranks' local halves before AllGather reads both li_local buffers.
                        half = rows // 2
                        peer_gather[0] = st0.ws.li_local[:half]
                        peer_gather[1] = st1.ws.li_local[:half]

                        alloc_count[0] = 0
                        # Execute rank 1 local compute first by staging rank 1's RS+apply, then rank 0+1 AG.
                        # Since PairPyNccl.all_gather reads peer_gather[0] and [1], run local half on rank 1
                        # via a pre-pass of its apply, then verify zero allocs across both run_transition calls.
                        st1_next, _ = comm1.run_transition(x_p1, st1, apply_fn)
                        # Note: st1.ws.li_local[:half] is now filled; restore st1's res_shard & slot only?
                        # No: st0 writes st0.ws.li_local[:half] and gathers [st0, st1] cleanly; then refresh y1.
                        st0_next, y0 = comm0.run_transition(x_p0, st0, apply_fn)
                        # Refresh rank 1's y_full from both completed li_local buffers (mirrors synchronous AG).
                        comm1.pynccl.all_gather(st1_next.ws.y_full[: 2 * half], st1_next.ws.li_local[:half])
                        y1 = st1_next.ws.y_full[:rows]
                        self.assertEqual(alloc_count[0], 0, f"run_transition allocated memory at rows={rows} step={step}")

                        st0, st1 = st0_next, st1_next
                        self.assertTrue(np.array_equal(y0.arr, ref_li.arr), f"y0 mismatch rows={rows} step={step}")
                        self.assertTrue(np.array_equal(y1.arr, ref_li.arr), f"y1 mismatch rows={rows} step={step}")

                    # Restore full-row state and check bit-exactness across all 4 state tensors.
                    half = rows // 2
                    peer_gather[0] = st0.ws.res_shard[:half]
                    peer_gather[1] = st1.ws.res_shard[:half]
                    # Prepare both ranks' packed coefs before restore gathers coef_full.
                    pk0 = rs2._pack_local_coefs_into(st0.ws, st0)
                    pk1 = rs2._pack_local_coefs_into(st1.ws, st1)

                    def _dual_all_gather(out_t: FakeTensor, in_t: FakeTensor):
                        if in_t.ndim == 3:
                            out_t.arr[:half] = st0.ws.res_shard[:half].arr
                            out_t.arr[half : 2 * half] = st1.ws.res_shard[:half].arr
                        else:
                            out_t.arr[:half] = pk0.arr
                            out_t.arr[half : 2 * half] = pk1.arr

                    comm0.pynccl.all_gather = _dual_all_gather
                    comm1.pynccl.all_gather = _dual_all_gather
                    got_r0, got_p0, got_c0, got_pr0 = comm0.restore(st0)
                    got_r1, got_p1, got_c1, got_pr1 = comm1.restore(st1)

                    for got_r, got_p, got_c, got_pr in (
                        (got_r0, got_p0, got_c0, got_pr0),
                        (got_r1, got_p1, got_c1, got_pr1),
                    ):
                        self.assertTrue(np.array_equal(got_r.arr, ref_res.arr))
                        self.assertTrue(np.array_equal(got_p.arr, ref_post.arr.reshape(rows, 4, 1)))
                        self.assertTrue(np.array_equal(got_c.arr, ref_comb.arr.reshape(rows, 4, 4)))
                        self.assertTrue(np.array_equal(got_pr.arr, ref_pre.arr))
            finally:
                rs2.reset_workspace()


class PrefillMxfp8CudnnEngramAndPrewarmTests(unittest.TestCase):
    def test_engram_wkv_routes_to_cudnn_at_large_m_and_b12x_at_small_m(self) -> None:
        self.assertNotIn((6144, 12800), pmc.KEEP_B12X_SHAPES)
        self.assertNotIn((6144, 25600), pmc.KEEP_B12X_SHAPES)
        for k, n in ((6144, 12800), (6144, 25600)):
            # Prefill M >= min_m (512) routes to cuDNN.
            for m in (512, 2670, 4108, 6144, 8188):
                self.assertEqual(pmc.select_mm_backend(m, k, n), "cudnn", (m, k, n))
            # Decode and engram_wkv_tp self-check probes (M=1,4,8,64) stay on b12x/auto.
            for m in (1, 4, 8, 64, 256, 511):
                self.assertEqual(pmc.select_mm_backend(m, k, n), "auto", (m, k, n))
            self.assertEqual(pmc.select_mm_backend(6144, k, n, is_capturing=True), "auto")
            self.assertEqual(pmc.select_mm_backend(6144, k, n, armed=False), "auto")

    def test_collect_prewarm_shapes_includes_engram_and_mxfp6_freed_layers(self) -> None:
        class FakeWeight:
            def __init__(self, shape, dtype):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = dtype

        fake_fp8 = object()
        fake_bf16 = object()
        fake_torch = SimpleNamespace(Tensor=FakeWeight, float8_e4m3fn=fake_fp8)

        mods = [
            # Live FP8 engram_wkv_tp (not converted to MXFP6) + replicated engram_wkv.
            SimpleNamespace(weight=FakeWeight((12800, 6144), fake_fp8), weight_scale=object()),
            SimpleNamespace(weight=FakeWeight((25600, 6144), fake_fp8), weight_scale=object()),
            # MXFP6-freed dense layers (weight replaced by empty (0,) before capture_model).
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(5120, 1792), name="qkv_a", k=5120, n=1792, is_mx4=False),
            ),
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(1280, 16384), name="wq_b", k=1280, n=16384, is_mx4=False),
            ),
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(4096, 5120), name="wo_b", k=4096, n=5120, is_mx4=False),
            ),
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(5120, 2304), name="shared_gu", k=5120, n=2304, is_mx4=False),
            ),
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(1152, 5120), name="shared_dn", k=1152, n=5120, is_mx4=False),
            ),
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(1280, 4096), name="indexer.wq_b", k=1280, n=4096, is_mx4=False),
            ),
            # MXFP6-freed grouped wo_a (4 groups x 1024 x 4096 -> per-group (4096, 1024)).
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=("wo_a",), name="wo_a", k=4096, n=4096, is_mx4=False),
            ),
            # Rejected wo_a (_dsv41_mxfp6=False) falls back to live 3D weight.
            SimpleNamespace(weight=FakeWeight((4, 1024, 4096), fake_bf16), _dsv41_mxfp6=False),
            # Out-of-scope shapes that must be skipped: lm_head (N > 32768), main_proj (K > 8192), draft MXFP4.
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(5120, 64640), name="lm_head", k=5120, n=64640, is_mx4=False),
            ),
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(15360, 5120), name="main_proj", k=15360, n=5120, is_mx4=False),
            ),
            SimpleNamespace(
                weight=FakeWeight((0,), fake_fp8),
                _dsv41_mxfp6=SimpleNamespace(key=(5120, 512), name="draft_only", k=5120, n=512, is_mx4=True),
            ),
        ]
        model = SimpleNamespace(modules=lambda: mods)

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            shapes_all = pmc.collect_prewarm_shapes(model, include_woa=True)
            shapes_no_woa = pmc.collect_prewarm_shapes(model, include_woa=False)

        expected_no_woa = sorted([
            (1152, 5120),
            (1280, 4096),
            (1280, 16384),
            (4096, 5120),
            (5120, 1792),
            (5120, 2304),
            (6144, 12800),
            (6144, 25600),
        ])
        expected_all = sorted(expected_no_woa + [(4096, 1024)])
        self.assertEqual(shapes_no_woa, expected_no_woa)
        self.assertEqual(shapes_all, expected_all)

    def test_b6144_prewarm_buckets_cover_tail_chunk_4108(self) -> None:
        runner = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=6144))
        with mock.patch.dict(pmc.os.environ, {pmc.ENV_MIN_M: "512"}):
            buckets = pmc.prewarm_buckets(runner)
        self.assertEqual(buckets, (512, 1024, 2048, 2688, 4096, 4352, 6144))
        self.assertIn(pmc.select_cudnn_bucket(4108), buckets)
        self.assertIn(pmc.select_cudnn_bucket(6144), buckets)


class PrefillCudnnFastTests(unittest.TestCase):
    def test_env_and_log_markers(self) -> None:
        self.assertFalse(pcf.enabled({}))
        self.assertFalse(pcf.enabled({"DSV41_PREFILL_FAST_PAD": "0"}))
        self.assertTrue(pcf.enabled({"DSV41_PREFILL_FAST_PAD": "1"}))
        self.assertIn("self-check ok", pcf.LOG_ENGAGED)
        self.assertIn("DISABLED", pcf.LOG_DISARMED)

    def test_f8_128x4_int32_offset_bijective_and_matches_swizzle(self) -> None:
        for m_bucket, k in ((128, 128), (256, 512), (512, 4096), (256, 5120)):
            num_m_tiles = m_bucket // 128
            num_k_tiles = pcf.num_k_tiles_for(k)
            total_i32 = m_bucket * num_k_tiles
            seen: set[int] = set()
            for r in range(m_bucket):
                m_tile = r // 128
                m_quad = (r % 128) // 32
                m_lane = r % 32
                for kt in range(num_k_tiles):
                    off = pcf.f8_128x4_int32_offset(r, kt, num_k_tiles)
                    # Reference: [num_m_tiles, num_k_tiles, 32 (m_lane), 4 (m_quad)]
                    ref = (((m_tile * num_k_tiles) + kt) * 32 + m_lane) * 4 + m_quad
                    self.assertEqual(off, ref)
                    seen.add(off)
            self.assertEqual(len(seen), total_i32)
            self.assertEqual(min(seen), 0)
            self.assertEqual(max(seen), total_i32 - 1)

    def test_woa_group_k_tile_bijection(self) -> None:
        tiles = [pcf.woa_group_k_tile(g, lkt, 1024) for g in range(4) for lkt in range(8)]
        self.assertEqual(tiles, list(range(32)))
        with self.assertRaises(ValueError):
            pcf.woa_group_k_tile(0, 0, 96)
        with self.assertRaises(ValueError):
            pcf.woa_group_k_tile(0, 8, 1024)

    def test_mla_tail_zero_bounds_and_scratch_shapes(self) -> None:
        cases = [
            (8188, 8192, (8188, 8192), (63 * 4096, 64 * 4096)),
            (8192, 8192, (8192, 8192), (64 * 4096, 64 * 4096)),
            (4057, 4096, (4057, 4096), (31 * 4096, 32 * 4096)),
            (2670, 2688, (2670, 2688), (20 * 4096, 21 * 4096)),
            (7715, 8192, (7715, 8192), (60 * 4096, 64 * 4096)),
        ]
        for m, mb, exp_rows, exp_sf in cases:
            got_rows, got_sf = pcf.mla_tail_zero_bounds(m, mb, num_k_tiles=32)
            self.assertEqual(got_rows, exp_rows)
            self.assertEqual(got_sf, exp_sf)
            # Every padding row [m, mb) must land inside the zeroed scale_i32 range.
            for r in range(m, mb):
                for kt in (0, 31):
                    off = pcf.f8_128x4_int32_offset(r, kt, 32)
                    self.assertGreaterEqual(off, got_sf[0])
                    self.assertLess(off, got_sf[1])
            # Every row in full_m_tiles is strictly valid (< m) and overwritten by the MLA kernel.
            full_rows = (m // 128) * 128
            self.assertLessEqual(full_rows, m)

        f8_sh, sf_sh = pcf.mla_scratch_shapes(8192)
        self.assertEqual(f8_sh, (4, 8192, 4096))
        self.assertEqual(sf_sh, (4, 64 * 32 * 128))
        self.assertEqual(pcf.dense_scratch_bytes(8192, 5120), (8192 * 5120, 8192 * 160))

    def test_flashinfer_ue8m0_cpu_reference(self) -> None:
        self.assertEqual(pcf.float_to_ue8m0_cpu(0.0), 0)
        self.assertEqual(pcf.float_to_ue8m0_cpu(-1.0), 0)
        self.assertEqual(pcf.ue8m0_to_inv_scale_cpu(0), 0.0)

        # Exact power of 2: 1.0 -> ue8m0=127, inv_scale=1.0
        self.assertEqual(pcf.float_to_ue8m0_cpu(1.0), 127)
        self.assertEqual(pcf.ue8m0_to_inv_scale_cpu(127), 1.0)

        # Slightly above 1.0: rounds up to 2.0 (ue8m0=128, inv_scale=0.5)
        self.assertEqual(pcf.float_to_ue8m0_cpu(1.001), 128)
        self.assertEqual(pcf.ue8m0_to_inv_scale_cpu(128), 0.5)

        # Exact 0.25 -> 2^-2 -> ue8m0=125, inv_scale=4.0
        self.assertEqual(pcf.float_to_ue8m0_cpu(0.25), 125)
        self.assertEqual(pcf.ue8m0_to_inv_scale_cpu(125), 4.0)

        # Overflow clamps to 254.
        self.assertEqual(pcf.float_to_ue8m0_cpu(1e38), 254)
        self.assertTrue(math.isfinite(pcf.ue8m0_to_inv_scale_cpu(254)))


class IndexerGroupedSplitsTests(unittest.TestCase):
    def test_env_and_stale_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / igs.REL
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# clean\n")

            self.assertFalse(igs.requested(root, {}))
            self.assertFalse(igs.requested(root, {igs.ENV: "0"}))
            self.assertTrue(igs.requested(root, {igs.ENV: "1"}))
            with self.assertRaises(ValueError):
                igs.requested(root, {igs.ENV: "2"})

            target.write_text("# _dsv41_group_end\n")
            with self.assertRaisesRegex(RuntimeError, "stale"):
                igs.requested(root, {igs.ENV: "0"})

    def test_patch_source_on_pinned_fixture_and_idempotence(self) -> None:
        fixture = ROOT / "tests" / "fixtures" / "mla_indexer_e15.pin.py"
        src = fixture.read_text(encoding="utf-8")
        patched = igs.patch_source(src)
        self.assertIn("_dsv41_group_end", patched)
        self.assertIn("skip_kv_gather=_part.start > 0", patched)
        compile(patched, "mla_indexer_patched.py", "exec")
        # Idempotent on repeat application.
        self.assertEqual(igs.patch_source(patched), patched)
        # Rejects modified producer.
        with self.assertRaises(ValueError):
            igs.patch_source(src.replace("class DeepseekV32IndexerPrefillChunkMetadata:", "class Renamed:"))

    def test_install_version_and_import_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "_version.py").write_text("__version__ = version = '0.0.0'\n")
            with self.assertRaisesRegex(ValueError, "unexpected vLLM version"):
                igs.install(root, lambda p, fn: "ok", modules={})

            (root / "_version.py").write_text(f"__version__ = version = {igs.VERSION!r}\n")
            with self.assertRaisesRegex(RuntimeError, "imported before"):
                igs.install(root, lambda p, fn: "ok", modules={igs.MODULE: object()})

            seen = []
            res = igs.install(root, lambda p, fn: seen.append((p, fn)) or "rewritten", modules={})
            self.assertEqual(res, "rewritten")
            self.assertEqual(seen, [(root / igs.REL, igs.patch_source)])


if __name__ == "__main__":
    unittest.main()
