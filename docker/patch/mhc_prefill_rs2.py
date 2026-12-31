# SPDX-License-Identifier: MIT
"""TP2 single-stream zero-allocation row-sharded prefill mHC (DSV41_PREFILL_RS2=1).

Replaces full-row AllReduce(x [T, 5120]) + full-row mhc_prefill_mega([T, 4, 5120])
on eligible eager prefill sublayers with single-stream row-sharded TP2 execution
backed by one static per-device reusable workspace:

  1. Suppress the row-parallel AllReduce at the end of an eligible attention (wo_b)
     or FFN (MoE) sublayer via a strictly scoped thread-local context.
  2. Partition the even prefix [0, 2 * half) into one contiguous half per TP rank
     (rank 0 owns [0, half), rank 1 owns [half, 2 * half)), replicating only an
     optional trailing odd row (if T % 2).
  3. On the current (default) CUDA stream with zero per-layer allocations and no
     second CUDA stream:
       a) ReduceScatter(x_partial [2*half, 5120] -> x_local [half, 5120])
          (plus a 1-row AllReduce only if T is odd).
       b) Run mhc_prefill_mega directly on the local half rows in-place on
          ws.res_shard[:half], writing ws.li_local[:half] and ping-pong coef slots
          (half the rows = half the mHC runtime, zero torch.empty per layer).
       c) AllGather(ws.li_local[:half] -> ws.y_full[:2*half])
          (plus 1-row copy only if T is odd).
  4. Keep the 4-channel residual [half, 4, 5120] and 24 FP32 mHC coefficients
     sharded across consecutive eligible transitions, and reconstruct full-row state
     cleanly at Engram (L14), CED / wavefront cut boundaries (L20+), and auxiliary
     tap (L37) boundaries.

Total NCCL wire bytes for ReduceScatter(T) + AllGather(T) on TP=2 equals one
AllReduce(T), with zero 2nd-stream CUDACachingAllocator pool bloat, zero per-layer
allocations, lower peak residual VRAM, and 100% bit-exact parity.

Safety invariants:
  - Default OFF (DSV41_PREFILL_RS2=0) until A/B validated.
  - Never engages during CUDA graph capture, decode, mixed decode+prefill,
    sequence-parallel mode, TP != 2, or T < DSV41_PREFILL_RS2_MIN_ROWS.
  - Bit-exact self-check on first eligible transition across both TP ranks (verdict
    all-reduced so both ranks agree deterministically). Only a paired verdict
    can disarm a live collective path. Unexpected local failures must propagate.
  - Top-level imports are stdlib only.

Attribution:
  - Sharded RS2 schedule and parity verification adapted from round47/ppnext/bench.py
    and sfxnz's MIT mhc_prefill.py lineage.
  - Upstream model/comm interfaces: vLLM (Apache-2.0).
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import os
import threading
from typing import Any, Iterable

ENV = "DSV41_PREFILL_RS2"
ENV_MIN_ROWS = "DSV41_PREFILL_RS2_MIN_ROWS"
ENV_FP8_AG = "DSV41_PREFILL_RS2_FP8_AG"
DEFAULT_MIN_ROWS = 1024

NORM_H = 5120
HC_MULT = 4
COEF_COLS = 24  # 4 (post) + 16 (comb) + 4 (pre)
FP8_QUANT_BLOCK = 32
FP8_M_TILE = 128

LOG_ENGAGED = "dsv41: mhc prefill rs2 self-check bit-exact"
LOG_DISARMED = "dsv41: mhc prefill rs2 DISABLED ->"
LOG_FP8_AG_ENGAGED = "dsv41: mhc prefill rs2 fp8 allgather engaged"
LOG_FP8_AG_DISARMED = "dsv41: mhc prefill rs2 fp8 allgather DISABLED ->"

_TLS = threading.local()
_LOCK = threading.Lock()
_WORKSPACES: dict[Any, _Workspace] = {}
_STATE: dict[str, Any] = {
    "armed": False,
    "checked": False,
    "min_rows": DEFAULT_MIN_ROWS,
    "transitions": 0,
    "restores": 0,
    "fp8_ag_armed": False,
    "fp8_ag_checked": False,
    "fp8_ag_logged": False,
    "fp8_ag_hits": 0,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def fp8_ag_enabled(env=None) -> bool:
    """Default ON: use bit-exact FP8 AllGather + pre-quantized qkv_a handoff on SWA RS2 layers."""
    env = os.environ if env is None else env
    raw = env.get(ENV_FP8_AG, "")
    if raw == "":
        return True
    return raw == "1"


def min_rows(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get(ENV_MIN_ROWS, "") or "").strip()
    val = int(raw) if raw else DEFAULT_MIN_ROWS
    if val < 4:
        raise ValueError(f"{ENV_MIN_ROWS}={val} must be >= 4")
    return val


def is_swa_fp8_ag_layer(attn) -> bool:
    """True iff attention module is a pure SWA layer whose only hidden_states consumer is fused_wqa_wkv."""
    if attn is None:
        return False
    if getattr(attn, "compressor", None) is not None:
        return False
    if getattr(attn, "indexer", None) is not None:
        return False
    return getattr(attn, "fused_wqa_wkv", None) is not None


def is_swa_fp8_ag_shape_eligible(
    rows: int,
    hidden: int = NORM_H,
    *,
    m_bucket: int | None = None,
) -> bool:
    """True iff TP2 row-sharded FP8 AllGather is supported for (rows, hidden, m_bucket).

    Supports:
      - Fast path (zero scale swizzle): rows % 256 == 0 and m_bucket == rows.
      - General padded path: any even rows >= 512 with m_bucket >= rows and
        m_bucket % 128 == 0 (e.g. M=6140 -> m_bucket=6144, M=4092 -> m_bucket=4096),
        gathering linear scales into [:rows], zeroing [rows:m_bucket], and swizzling
        via flashinfer.block_scale_interleave.
    """
    if rows < 512 or rows % 2 != 0:
        return False
    if hidden <= 0 or hidden % FP8_M_TILE != 0:
        return False
    if m_bucket is not None and (m_bucket < rows or m_bucket % FP8_M_TILE != 0):
        return False
    return True


def is_swa_fp8_ag_fast_swizzled(rows: int, m_bucket: int) -> bool:
    """True when rank 0/1 F8_128x4 macro-tiles concatenate directly with zero scale swizzle."""
    return rows > 0 and rows % (2 * FP8_M_TILE) == 0 and m_bucket == rows


def shard_slices(rows: int, rank: int) -> tuple[slice, slice, slice]:
    """Partition [0, rows) for single-stream TP2 row-sharded mHC.

    Returns (even_slice, local_slice, tail_slice):
      - even_slice covers [0, 2 * half) (input to reduce_scatter / output of all_gather).
      - local_slice covers the `half` contiguous rows owned by `rank` inside even_slice.
      - tail_slice covers the single trailing row [2 * half, rows) if rows is odd, else empty.
    """
    if rank not in (0, 1):
        raise ValueError(f"TP2 rank must be 0 or 1, got {rank}")
    if rows < 2:
        raise ValueError(f"need at least 2 rows for TP2 row-sharded mHC, got {rows}")
    half = rows // 2
    even_slice = slice(0, 2 * half)
    local_slice = slice(rank * half, (rank + 1) * half)
    tail_slice = slice(2 * half, rows)
    return even_slice, local_slice, tail_slice


@dataclass(frozen=True)
class LayerPlan:
    """Per-layer RS2 transition schedule for DeepseekV4DecoderLayer."""

    layer_idx: int
    attn_rs2: bool
    suppress_attn_ar: bool
    ffn_rs2: bool
    suppress_ffn_ar: bool
    restore_after_ffn: bool
    enters_sharded_at_ffn: bool


def build_transition_plan(
    num_layers: int = 40,
    engram_layers: Iterable[int] = (1, 14),
    ced_layer: int | None = 20,
    aux_layers: Iterable[int] = (37, 38, 39),
    start_layer: int = 0,
    end_layer: int | None = None,
    min_segment_len: int = 2,
    ced_layers: Iterable[int] | None = None,
) -> dict[int, LayerPlan]:
    """Compute the exact eligible sublayer transition plan for layers [start_layer, end_layer).

    Every eligible maximal contiguous segment of length >= min_segment_len stays sharded
    across its transitions and restores full-row state at the final layer of the segment.
    Boundaries excluded:
      - (start_layer, "attn"): embedding broadcast (residual is None, no prior AR).
      - (L, "attn") for L in engram_layers: Engram reads/writes full [T, 4, H] residual.
      - (L, "attn") for L in ced_layers (or ced_layer): CED / wavefront cut boundaries.
      - (L, "attn") and (L, "ffn") for L in aux_layers: auxiliary tap layers (L37..L39).
      - Any transition where the immediately following step is a boundary and the segment
        length would be < min_segment_len (e.g. (0, "ffn") right before Engram L1).
    """
    end = num_layers if end_layer is None else end_layer
    engram_set = frozenset(int(i) for i in engram_layers)
    aux_set = frozenset(int(i) for i in aux_layers)
    if ced_layers is not None:
        ced_set = frozenset(int(i) for i in ced_layers)
    elif ced_layer is not None:
        ced_set = frozenset((int(ced_layer),))
    else:
        ced_set = frozenset()

    # Enumerate every sublayer transition in execution order: (layer_idx, kind).
    seq: list[tuple[int, str]] = []
    for idx in range(start_layer, end):
        seq.append((idx, "attn"))
        seq.append((idx, "ffn"))

    def _raw_eligible(layer_idx: int, kind: str) -> bool:
        if layer_idx in aux_set:
            return False
        if kind == "attn":
            if layer_idx == start_layer:
                return False
            if layer_idx in engram_set:
                return False
            if layer_idx in ced_set:
                return False
            return True
        return True

    # Partition into maximal contiguous raw-eligible runs; drop segments shorter than min_segment_len.
    eligible_set: set[tuple[int, str]] = set()
    run: list[tuple[int, str]] = []
    for item in seq:
        if _raw_eligible(*item):
            run.append(item)
        else:
            if len(run) >= min_segment_len:
                eligible_set.update(run)
            run = []
    if len(run) >= min_segment_len:
        eligible_set.update(run)

    plan: dict[int, LayerPlan] = {}
    for idx in range(start_layer, end):
        attn_rs2 = (idx, "attn") in eligible_set
        ffn_rs2 = (idx, "ffn") in eligible_set
        next_attn_rs2 = (idx + 1, "attn") in eligible_set
        plan[idx] = LayerPlan(
            layer_idx=idx,
            attn_rs2=attn_rs2,
            suppress_attn_ar=ffn_rs2,
            ffn_rs2=ffn_rs2,
            suppress_ffn_ar=ffn_rs2 and next_attn_rs2,
            restore_after_ffn=ffn_rs2 and not next_attn_rs2,
            enters_sharded_at_ffn=ffn_rs2 and not attn_rs2,
        )
    return plan


def summarize_plan(plan: dict[int, LayerPlan]) -> dict[str, Any]:
    """Return summary counts and segment boundaries for diagnostics and tests."""
    eligible_transitions = 0
    suppressed_attn_ars = 0
    suppressed_ffn_ars = 0
    restore_layers: list[int] = []
    segments: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    for idx in sorted(plan):
        lp = plan[idx]
        for kind, flag in (("attn", lp.attn_rs2), ("ffn", lp.ffn_rs2)):
            if flag:
                eligible_transitions += 1
                cur.append((idx, kind))
            elif cur:
                segments.append(cur)
                cur = []
        if lp.suppress_attn_ar:
            suppressed_attn_ars += 1
        if lp.suppress_ffn_ar:
            suppressed_ffn_ars += 1
        if lp.restore_after_ffn:
            restore_layers.append(idx)
    if cur:
        segments.append(cur)
    return {
        "eligible_transitions": eligible_transitions,
        "suppressed_attn_ars": suppressed_attn_ars,
        "suppressed_ffn_ars": suppressed_ffn_ars,
        "restore_layers": restore_layers,
        "segment_lengths": [len(s) for s in segments],
        "segments": segments,
    }


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        print(f"{LOG_DISARMED} {reason}", flush=True)
    _STATE["armed"] = False


def _disarm_fp8_ag(reason: str) -> None:
    if _STATE["fp8_ag_armed"]:
        print(f"{LOG_FP8_AG_DISARMED} {reason}", flush=True)
    _STATE["fp8_ag_armed"] = False


class _Workspace:
    """Single-stream per-device reusable workspace for TP2 row-sharded mHC.

    Grows lazily to the largest seen `rows` and is reused across all layers and
    chunks with zero per-layer allocations. Release via `reset_workspace()`.

    Memory aliasing (single default stream, strict sequential order):
      1. ReduceScatter writes x_local = y_full[:half] (y_full is dead here).
      2. mhc_prefill_mega reads x_local and res_shard[:half] (in-place), writing
         li_local[:half] and ping-pong coef slot `1 - slot`.
      3. AllGather reads li_local[:half] and writes y_full[:2 * half] (x_local is dead).
    """

    def __init__(self, device) -> None:
        self.device = device
        self.max_rows: int = 0
        self.max_half: int = 0
        self.dtype: Any = None
        self.y_full: Any = None
        self.li_local: Any = None
        self.res_shard: Any = None
        self.post_buf: Any = None
        self.comb_buf: Any = None
        self.pre_buf: Any = None
        self.coef_pack_local: Any = None
        self.tail_x: Any = None
        self.tail_li: Any = None
        self.tail_res: Any = None
        self.tail_post: Any = None
        self.tail_comb: Any = None
        self.tail_pre: Any = None
        self.fp8_ag_max_rows: int = 0
        self.recv_xq_u8: Any = None
        self.recv_xs_u8: Any = None

    def clear(self) -> None:
        self.max_rows = 0
        self.max_half = 0
        self.dtype = None
        self.y_full = None
        self.li_local = None
        self.res_shard = None
        self.post_buf = None
        self.comb_buf = None
        self.pre_buf = None
        self.coef_pack_local = None
        self.tail_x = None
        self.tail_li = None
        self.tail_res = None
        self.tail_post = None
        self.tail_comb = None
        self.tail_pre = None
        self.fp8_ag_max_rows = 0
        self.recv_xq_u8 = None
        self.recv_xs_u8 = None

    def ensure(self, rows: int, *, dtype=None) -> _Workspace:
        import torch

        if rows < 2:
            raise ValueError(f"need at least 2 rows for TP2 row-sharded mHC, got {rows}")
        if dtype is None:
            dtype = torch.bfloat16
        if rows <= self.max_rows and self.y_full is not None and self.dtype == dtype:
            return self
        # Drop old buffers before allocating larger ones so old and new never coexist.
        self.clear()
        half = rows // 2
        dev = self.device
        self.y_full = torch.empty((rows, NORM_H), dtype=dtype, device=dev)
        self.li_local = torch.empty((half, NORM_H), dtype=dtype, device=dev)
        self.res_shard = torch.empty((half, HC_MULT, NORM_H), dtype=dtype, device=dev)
        self.post_buf = torch.empty((2, half, HC_MULT), dtype=torch.float32, device=dev)
        self.comb_buf = torch.empty((2, half, HC_MULT * HC_MULT), dtype=torch.float32, device=dev)
        self.pre_buf = torch.empty((2, half, HC_MULT), dtype=torch.float32, device=dev)
        self.coef_pack_local = torch.empty((half, COEF_COLS), dtype=torch.float32, device=dev)
        self.tail_x = torch.empty((1, NORM_H), dtype=dtype, device=dev)
        self.tail_li = torch.empty((1, NORM_H), dtype=dtype, device=dev)
        self.tail_res = torch.empty((1, HC_MULT, NORM_H), dtype=dtype, device=dev)
        self.tail_post = torch.empty((2, 1, HC_MULT), dtype=torch.float32, device=dev)
        self.tail_comb = torch.empty((2, 1, HC_MULT * HC_MULT), dtype=torch.float32, device=dev)
        self.tail_pre = torch.empty((2, 1, HC_MULT), dtype=torch.float32, device=dev)
        self.max_rows = rows
        self.max_half = half
        self.dtype = dtype
        return self

    def x_local_view(self, half: int):
        return self.y_full[:half]

    def ensure_fp8_ag(self, m_bucket: int):
        """Lazily grow per-device reusable uint8 receive buffers for SWA FP8 AllGather.

        Returns (recv_xq_u8 [m_bucket, NORM_H], recv_xs_u8 [m_bucket, NORM_H // 32]).
        Zero per-layer allocations once grown to max seen m_bucket.
        """
        import torch

        if m_bucket <= 0 or m_bucket % FP8_M_TILE != 0:
            raise ValueError(f"FP8 AllGather requires m_bucket > 0 and m_bucket % 128 == 0, got m_bucket={m_bucket}")
        scale_cols = NORM_H // FP8_QUANT_BLOCK
        if m_bucket > self.fp8_ag_max_rows or self.recv_xq_u8 is None or self.recv_xs_u8 is None:
            self.recv_xq_u8 = None
            self.recv_xs_u8 = None
            self.recv_xq_u8 = torch.empty((m_bucket, NORM_H), dtype=torch.uint8, device=self.device)
            self.recv_xs_u8 = torch.empty((m_bucket, scale_cols), dtype=torch.uint8, device=self.device)
            self.fp8_ag_max_rows = m_bucket
        return self.recv_xq_u8[:m_bucket], self.recv_xs_u8[:m_bucket]


def get_workspace(device, rows: int, *, dtype=None) -> _Workspace:
    """Return the per-device reusable _Workspace grown lazily to cover `rows`."""
    with _LOCK:
        ws = _WORKSPACES.get(device)
        if ws is None:
            ws = _Workspace(device)
            _WORKSPACES[device] = ws
    return ws.ensure(rows, dtype=dtype)


def reset_workspace() -> None:
    """Release all cached per-device workspaces."""
    with _LOCK:
        for ws in _WORKSPACES.values():
            ws.clear()
        _WORKSPACES.clear()


@dataclass
class _ShardedState:
    rows: int
    half: int
    rank: int
    even_slice: slice
    local_slice: slice
    tail_slice: slice
    has_tail: bool
    has_pre: bool
    slot: int
    ws: _Workspace
    expected_x_ptr: int = 0
    expected_layer: int = -1

    @property
    def residual_view(self):
        return self.ws.res_shard[: self.half]

    @property
    def post_view(self):
        return self.ws.post_buf[self.slot, : self.half].unsqueeze(-1)

    @property
    def comb_view(self):
        return self.ws.comb_buf[self.slot, : self.half].view(self.half, HC_MULT, HC_MULT)

    @property
    def pre_view(self):
        if not self.has_pre:
            return None
        return self.ws.pre_buf[self.slot, : self.half]


@dataclass
class _SuppressContext:
    tp_group: Any
    rows: int
    hidden: int
    captured: bool = False
    multiple: bool = False
    tensor_ptr: int = 0


@dataclass
class _RunContext:
    active: bool
    rows: int
    rank: int
    tp_group: Any
    comm: Any
    plan: dict[int, LayerPlan]
    swa_fp8_layers: int = 0
    sharded: _ShardedState | None = None


def _unpack_coefs(coef_24):
    rows = int(coef_24.shape[0])
    post_mix = coef_24[:, :HC_MULT].contiguous().unsqueeze(-1)
    res_mix = coef_24[:, HC_MULT : HC_MULT + HC_MULT * HC_MULT].contiguous().view(rows, HC_MULT, HC_MULT)
    pre_mix = coef_24[:, HC_MULT + HC_MULT * HC_MULT :].contiguous()
    return post_mix, res_mix, pre_mix


def _pack_local_coefs_into(ws: _Workspace, sharded: _ShardedState):
    half = sharded.half
    slot = sharded.slot
    pk = ws.coef_pack_local[:half]
    pk[:, :HC_MULT].copy_(ws.post_buf[slot, :half])
    pk[:, HC_MULT : HC_MULT + HC_MULT * HC_MULT].copy_(ws.comb_buf[slot, :half])
    if sharded.has_pre:
        pk[:, HC_MULT + HC_MULT * HC_MULT :].copy_(ws.pre_buf[slot, :half])
    else:
        pk[:, HC_MULT + HC_MULT * HC_MULT :].zero_()
    return pk


def _copy_tail_into_full(ws: _Workspace, sharded: _ShardedState, res_full, coef_full) -> None:
    if not sharded.has_tail:
        return
    slot = sharded.slot
    tail = sharded.tail_slice
    res_full[tail].copy_(ws.tail_res)
    coef_full[tail, :HC_MULT].copy_(ws.tail_post[slot])
    coef_full[tail, HC_MULT : HC_MULT + HC_MULT * HC_MULT].copy_(ws.tail_comb[slot])
    if sharded.has_pre:
        coef_full[tail, HC_MULT + HC_MULT * HC_MULT :].copy_(ws.tail_pre[slot])
    else:
        coef_full[tail, HC_MULT + HC_MULT * HC_MULT :].zero_()


def _contiguous_input(x_partial, ws: _Workspace):
    x_c = x_partial if x_partial.is_contiguous() else x_partial.contiguous()
    # Defensive guard: never alias x_partial with ws.y_full (cannot happen with real wo_b/MoE).
    if int(x_c.data_ptr()) == int(ws.y_full.data_ptr()):
        x_c = x_c.clone()
    return x_c


class _PyNcclComm:
    """Single-stream zero-alloc TP2 RS/AG/AR backend on vLLM's PyNcclCommunicator."""

    def __init__(self, pynccl, rank: int):
        self.pynccl = pynccl
        self.rank = rank

    def run_transition(
        self,
        x_partial,
        sharded: _ShardedState,
        apply_shard,
    ) -> tuple[_ShardedState, Any]:
        ws = sharded.ws
        half = sharded.half
        dst_slot = 1 - sharded.slot

        x_c = _contiguous_input(x_partial, ws)
        x_local = ws.x_local_view(half)
        li_local = ws.li_local[:half]
        y_even = ws.y_full[: 2 * half]

        # 1. Single ReduceScatter on current (default) stream.
        self.pynccl.reduce_scatter(x_local, x_c[: 2 * half])
        if sharded.has_tail:
            self.pynccl.all_reduce(x_c[sharded.tail_slice], ws.tail_x)

        # 2. Single mhc_prefill_mega launch on local half rows (zero allocations).
        apply_shard(
            x_local,
            ws.res_shard[:half],
            ws.post_buf[sharded.slot, :half],
            ws.comb_buf[sharded.slot, :half],
            ws.pre_buf[sharded.slot, :half] if sharded.has_pre else None,
            li_local,
            ws.post_buf[dst_slot, :half],
            ws.comb_buf[dst_slot, :half],
            ws.pre_buf[dst_slot, :half],
        )
        if sharded.has_tail:
            apply_shard(
                ws.tail_x,
                ws.tail_res,
                ws.tail_post[sharded.slot],
                ws.tail_comb[sharded.slot],
                ws.tail_pre[sharded.slot] if sharded.has_pre else None,
                ws.tail_li,
                ws.tail_post[dst_slot],
                ws.tail_comb[dst_slot],
                ws.tail_pre[dst_slot],
            )

        # 3. Single AllGather on current (default) stream.
        self.pynccl.all_gather(y_even, li_local)
        if sharded.has_tail:
            ws.y_full[sharded.tail_slice].copy_(ws.tail_li)

        next_state = _ShardedState(
            rows=sharded.rows,
            half=half,
            rank=sharded.rank,
            even_slice=sharded.even_slice,
            local_slice=sharded.local_slice,
            tail_slice=sharded.tail_slice,
            has_tail=sharded.has_tail,
            has_pre=True,
            slot=dst_slot,
            ws=ws,
        )
        return next_state, ws.y_full[: sharded.rows]

    def run_transition_fp8_ag(
        self,
        x_partial,
        sharded: _ShardedState,
        apply_shard,
        quant_fn,
        *,
        m_bucket: int | None = None,
        swizzle_fn=None,
    ) -> tuple[_ShardedState, Any, Any, Any]:
        """Single-stream RS -> local mHC -> local MXFP8 quant -> two-part FP8+scale AllGather."""
        import torch

        ws = sharded.ws
        half = sharded.half
        rows = sharded.rows
        mb = rows if m_bucket is None else int(m_bucket)
        if sharded.has_tail or not is_swa_fp8_ag_shape_eligible(rows, NORM_H, m_bucket=mb):
            raise ValueError(f"FP8 AllGather requires even rows >= 512 and m_bucket % 128 == 0, got rows={rows} mb={mb}")
        dst_slot = 1 - sharded.slot
        scale_cols = NORM_H // FP8_QUANT_BLOCK
        fast_swiz = is_swa_fp8_ag_fast_swizzled(rows, mb)

        x_c = _contiguous_input(x_partial, ws)
        x_local = ws.x_local_view(half)
        li_local = ws.li_local[:half]
        recv_xq_pad, recv_xs_pad = ws.ensure_fp8_ag(mb)

        # 1. Single ReduceScatter on current (default) stream.
        self.pynccl.reduce_scatter(x_local, x_c)

        # 2. Single mhc_prefill_mega launch on local half rows (zero allocations).
        apply_shard(
            x_local,
            ws.res_shard[:half],
            ws.post_buf[sharded.slot, :half],
            ws.comb_buf[sharded.slot, :half],
            ws.pre_buf[sharded.slot, :half] if sharded.has_pre else None,
            li_local,
            ws.post_buf[dst_slot, :half],
            ws.comb_buf[dst_slot, :half],
            ws.pre_buf[dst_slot, :half],
        )

        # 3-4. Quantize local half rows and run two-part contiguous AllGather (xq + xs).
        expected_sf_bytes = half * scale_cols
        if fast_swiz:
            xq_local, xs_local = quant_fn(li_local, True)
            xq_local_u8 = xq_local.contiguous().view(torch.uint8)
            xs_local_u8 = xs_local.contiguous().view(torch.uint8).reshape(-1)
            if int(xs_local_u8.numel()) != expected_sf_bytes:
                raise RuntimeError(
                    f"unexpected local scale size {int(xs_local_u8.numel())} != {expected_sf_bytes}"
                )
            recv_xs_flat = recv_xs_pad.reshape(-1)
            self.pynccl.all_gather(recv_xq_pad, xq_local_u8)
            self.pynccl.all_gather(recv_xs_flat, xs_local_u8)
            xs_full = recv_xs_flat
        else:
            xq_local, xs_local = quant_fn(li_local, False)
            xq_local_u8 = xq_local.contiguous().view(torch.uint8)
            xs_local_u8 = xs_local.contiguous().view(torch.uint8)
            if int(xs_local_u8.numel()) != expected_sf_bytes:
                raise RuntimeError(
                    f"unexpected local linear scale size {int(xs_local_u8.numel())} != {expected_sf_bytes}"
                )
            xs_local_2d = xs_local_u8.reshape(half, scale_cols)
            self.pynccl.all_gather(recv_xq_pad[:rows], xq_local_u8)
            self.pynccl.all_gather(recv_xs_pad[:rows], xs_local_2d)
            if rows < mb:
                recv_xq_pad[rows:mb].zero_()
                recv_xs_pad[rows:mb].zero_()
            if swizzle_fn is None:
                import flashinfer

                swizzle_fn = flashinfer.block_scale_interleave
            xs_full = swizzle_fn(recv_xs_pad).contiguous().view(torch.uint8).reshape(-1)

        xq_full = recv_xq_pad.view(torch.float8_e4m3fn)

        next_state = _ShardedState(
            rows=rows,
            half=half,
            rank=sharded.rank,
            even_slice=sharded.even_slice,
            local_slice=sharded.local_slice,
            tail_slice=sharded.tail_slice,
            has_tail=False,
            has_pre=True,
            slot=dst_slot,
            ws=ws,
        )
        return next_state, ws.y_full[:rows], xq_full, xs_full

    def all_gather_bf16(self, out_full, in_local) -> None:
        self.pynccl.all_gather(out_full, in_local)

    def restore(self, sharded: _ShardedState):
        import torch

        ws = sharded.ws
        half = sharded.half
        rows = sharded.rows
        dev = ws.device
        dtype = ws.res_shard.dtype

        res_full = torch.empty((rows, HC_MULT, NORM_H), dtype=dtype, device=dev)
        coef_full = torch.empty((rows, COEF_COLS), dtype=torch.float32, device=dev)
        pk = _pack_local_coefs_into(ws, sharded)

        self.pynccl.all_gather(res_full[: 2 * half], ws.res_shard[:half])
        self.pynccl.all_gather(coef_full[: 2 * half], pk)
        _copy_tail_into_full(ws, sharded, res_full, coef_full)

        post_mix, res_mix, pre_mix = _unpack_coefs(coef_full)
        if not sharded.has_pre:
            pre_mix = None
        return res_full, post_mix, res_mix, pre_mix

    def all_reduce_flag(self, ok: bool, device) -> bool:
        import torch

        t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
        out = self.pynccl.all_reduce(t)
        return int(out.item()) == 2


class _DistComm:
    """Single-stream zero-alloc TP2 RS/AG/AR backend on torch.distributed."""

    def __init__(self, group, rank: int):
        self.group = group
        self.rank = rank

    def run_transition(
        self,
        x_partial,
        sharded: _ShardedState,
        apply_shard,
    ) -> tuple[_ShardedState, Any]:
        import torch.distributed as dist

        ws = sharded.ws
        half = sharded.half
        dst_slot = 1 - sharded.slot

        x_c = _contiguous_input(x_partial, ws)
        x_local = ws.x_local_view(half)
        li_local = ws.li_local[:half]
        y_even = ws.y_full[: 2 * half]

        # 1. Single synchronous ReduceScatter on current stream.
        dist.reduce_scatter_tensor(x_local, x_c[: 2 * half], group=self.group)
        if sharded.has_tail:
            ws.tail_x.copy_(x_c[sharded.tail_slice])
            dist.all_reduce(ws.tail_x, group=self.group)

        # 2. Single mhc_prefill_mega launch on local half rows (zero allocations).
        apply_shard(
            x_local,
            ws.res_shard[:half],
            ws.post_buf[sharded.slot, :half],
            ws.comb_buf[sharded.slot, :half],
            ws.pre_buf[sharded.slot, :half] if sharded.has_pre else None,
            li_local,
            ws.post_buf[dst_slot, :half],
            ws.comb_buf[dst_slot, :half],
            ws.pre_buf[dst_slot, :half],
        )
        if sharded.has_tail:
            apply_shard(
                ws.tail_x,
                ws.tail_res,
                ws.tail_post[sharded.slot],
                ws.tail_comb[sharded.slot],
                ws.tail_pre[sharded.slot] if sharded.has_pre else None,
                ws.tail_li,
                ws.tail_post[dst_slot],
                ws.tail_comb[dst_slot],
                ws.tail_pre[dst_slot],
            )

        # 3. Single synchronous AllGather on current stream.
        dist.all_gather_into_tensor(y_even, li_local, group=self.group)
        if sharded.has_tail:
            ws.y_full[sharded.tail_slice].copy_(ws.tail_li)

        next_state = _ShardedState(
            rows=sharded.rows,
            half=half,
            rank=sharded.rank,
            even_slice=sharded.even_slice,
            local_slice=sharded.local_slice,
            tail_slice=sharded.tail_slice,
            has_tail=sharded.has_tail,
            has_pre=True,
            slot=dst_slot,
            ws=ws,
        )
        return next_state, ws.y_full[: sharded.rows]

    def run_transition_fp8_ag(
        self,
        x_partial,
        sharded: _ShardedState,
        apply_shard,
        quant_fn,
        *,
        m_bucket: int | None = None,
        swizzle_fn=None,
    ) -> tuple[_ShardedState, Any, Any, Any]:
        """Single-stream RS -> local mHC -> local MXFP8 quant -> two-part FP8+scale AllGather."""
        import torch
        import torch.distributed as dist

        ws = sharded.ws
        half = sharded.half
        rows = sharded.rows
        mb = rows if m_bucket is None else int(m_bucket)
        if sharded.has_tail or not is_swa_fp8_ag_shape_eligible(rows, NORM_H, m_bucket=mb):
            raise ValueError(f"FP8 AllGather requires even rows >= 512 and m_bucket % 128 == 0, got rows={rows} mb={mb}")
        dst_slot = 1 - sharded.slot
        scale_cols = NORM_H // FP8_QUANT_BLOCK
        fast_swiz = is_swa_fp8_ag_fast_swizzled(rows, mb)

        x_c = _contiguous_input(x_partial, ws)
        x_local = ws.x_local_view(half)
        li_local = ws.li_local[:half]
        recv_xq_pad, recv_xs_pad = ws.ensure_fp8_ag(mb)

        # 1. Single synchronous ReduceScatter on current stream.
        dist.reduce_scatter_tensor(x_local, x_c, group=self.group)

        # 2. Single mhc_prefill_mega launch on local half rows (zero allocations).
        apply_shard(
            x_local,
            ws.res_shard[:half],
            ws.post_buf[sharded.slot, :half],
            ws.comb_buf[sharded.slot, :half],
            ws.pre_buf[sharded.slot, :half] if sharded.has_pre else None,
            li_local,
            ws.post_buf[dst_slot, :half],
            ws.comb_buf[dst_slot, :half],
            ws.pre_buf[dst_slot, :half],
        )

        # 3-4. Quantize local half rows and run two-part contiguous AllGather (xq + xs).
        expected_sf_bytes = half * scale_cols
        if fast_swiz:
            xq_local, xs_local = quant_fn(li_local, True)
            xq_local_u8 = xq_local.contiguous().view(torch.uint8)
            xs_local_u8 = xs_local.contiguous().view(torch.uint8).reshape(-1)
            if int(xs_local_u8.numel()) != expected_sf_bytes:
                raise RuntimeError(
                    f"unexpected local scale size {int(xs_local_u8.numel())} != {expected_sf_bytes}"
                )
            recv_xs_flat = recv_xs_pad.reshape(-1)
            dist.all_gather_into_tensor(recv_xq_pad, xq_local_u8, group=self.group)
            dist.all_gather_into_tensor(recv_xs_flat, xs_local_u8, group=self.group)
            xs_full = recv_xs_flat
        else:
            xq_local, xs_local = quant_fn(li_local, False)
            xq_local_u8 = xq_local.contiguous().view(torch.uint8)
            xs_local_u8 = xs_local.contiguous().view(torch.uint8)
            if int(xs_local_u8.numel()) != expected_sf_bytes:
                raise RuntimeError(
                    f"unexpected local linear scale size {int(xs_local_u8.numel())} != {expected_sf_bytes}"
                )
            xs_local_2d = xs_local_u8.reshape(half, scale_cols)
            dist.all_gather_into_tensor(recv_xq_pad[:rows], xq_local_u8, group=self.group)
            dist.all_gather_into_tensor(recv_xs_pad[:rows], xs_local_2d, group=self.group)
            if rows < mb:
                recv_xq_pad[rows:mb].zero_()
                recv_xs_pad[rows:mb].zero_()
            if swizzle_fn is None:
                import flashinfer

                swizzle_fn = flashinfer.block_scale_interleave
            xs_full = swizzle_fn(recv_xs_pad).contiguous().view(torch.uint8).reshape(-1)

        xq_full = recv_xq_pad.view(torch.float8_e4m3fn)

        next_state = _ShardedState(
            rows=rows,
            half=half,
            rank=sharded.rank,
            even_slice=sharded.even_slice,
            local_slice=sharded.local_slice,
            tail_slice=sharded.tail_slice,
            has_tail=False,
            has_pre=True,
            slot=dst_slot,
            ws=ws,
        )
        return next_state, ws.y_full[:rows], xq_full, xs_full

    def all_gather_bf16(self, out_full, in_local) -> None:
        import torch.distributed as dist

        dist.all_gather_into_tensor(out_full, in_local, group=self.group)

    def restore(self, sharded: _ShardedState):
        import torch
        import torch.distributed as dist

        ws = sharded.ws
        half = sharded.half
        rows = sharded.rows
        dev = ws.device
        dtype = ws.res_shard.dtype

        res_full = torch.empty((rows, HC_MULT, NORM_H), dtype=dtype, device=dev)
        coef_full = torch.empty((rows, COEF_COLS), dtype=torch.float32, device=dev)
        pk = _pack_local_coefs_into(ws, sharded)

        dist.all_gather_into_tensor(res_full[: 2 * half], ws.res_shard[:half], group=self.group)
        dist.all_gather_into_tensor(coef_full[: 2 * half], pk, group=self.group)
        _copy_tail_into_full(ws, sharded, res_full, coef_full)

        post_mix, res_mix, pre_mix = _unpack_coefs(coef_full)
        if not sharded.has_pre:
            pre_mix = None
        return res_full, post_mix, res_mix, pre_mix

    def all_reduce_flag(self, ok: bool, device) -> bool:
        import torch
        import torch.distributed as dist

        t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
        dist.all_reduce(t, group=self.group)
        return int(t.item()) == 2


def _shard_full_state(residual, post_mix, res_mix, pre_mix, rank: int) -> _ShardedState:
    rows = int(residual.shape[0])
    even_slice, local_slice, tail_slice = shard_slices(rows, rank)
    half = rows // 2
    has_tail = tail_slice.start != tail_slice.stop
    has_pre = pre_mix is not None

    ws = get_workspace(residual.device, rows, dtype=residual.dtype)
    ws.res_shard[:half].copy_(residual[local_slice])
    ws.post_buf[0, :half].copy_(post_mix[local_slice].reshape(half, HC_MULT))
    ws.comb_buf[0, :half].copy_(res_mix[local_slice].reshape(half, HC_MULT * HC_MULT))
    if has_pre:
        ws.pre_buf[0, :half].copy_(pre_mix[local_slice])
    if has_tail:
        ws.tail_res.copy_(residual[tail_slice])
        ws.tail_post[0].copy_(post_mix[tail_slice].reshape(1, HC_MULT))
        ws.tail_comb[0].copy_(res_mix[tail_slice].reshape(1, HC_MULT * HC_MULT))
        if has_pre:
            ws.tail_pre[0].copy_(pre_mix[tail_slice])

    return _ShardedState(
        rows=rows,
        half=half,
        rank=rank,
        even_slice=even_slice,
        local_slice=local_slice,
        tail_slice=tail_slice,
        has_tail=has_tail,
        has_pre=has_pre,
        slot=0,
        ws=ws,
    )


def _make_apply_shard(
    mhc_mod,
    fnp,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_alpha,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
):
    """Build a zero-allocation in-place mhc_prefill_mega launcher for pre-allocated workspace buffers."""
    _, _, _, _, fn_mega, _ = mhc_mod._load_kernels()
    nw_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
    scale_c = hc_scale if hc_scale.is_contiguous() else hc_scale.contiguous()
    base_c = hc_base if hc_base.is_contiguous() else hc_base.contiguous()
    nw_ptr = nw_c.data_ptr()
    fnp_ptr = fnp.data_ptr()
    scale_ptr = scale_c.data_ptr()
    base_ptr = base_c.data_ptr()
    f_norm_eps = float(norm_eps)
    f_rms_eps = float(rms_eps)
    f_pre_eps = float(hc_pre_eps)
    f_sk_eps = float(hc_sinkhorn_eps)
    f_post_alpha = float(hc_post_alpha)
    i_sk_iters = int(sinkhorn_iters)

    def _apply(
        x_in,
        resid_inout,
        post_in,
        comb_in,
        pre_in,
        li_out,
        post_out,
        comb_out,
        pre_out,
    ) -> None:
        t = int(resid_inout.shape[0])
        fn_mega.launch(
            ((t + 15) // 16,),
            (256,),
            0,
            [
                (comb_in.data_ptr(), ctypes.c_void_p),
                (post_in.data_ptr(), ctypes.c_void_p),
                (resid_inout.data_ptr(), ctypes.c_void_p),
                (x_in.data_ptr(), ctypes.c_void_p),
                (pre_in.data_ptr() if pre_in is not None else 0, ctypes.c_void_p),
                (nw_ptr, ctypes.c_void_p),
                (fnp_ptr, ctypes.c_void_p),
                (scale_ptr, ctypes.c_void_p),
                (base_ptr, ctypes.c_void_p),
                (resid_inout.data_ptr(), ctypes.c_void_p),
                (li_out.data_ptr(), ctypes.c_void_p),
                (post_out.data_ptr(), ctypes.c_void_p),
                (comb_out.data_ptr(), ctypes.c_void_p),
                (pre_out.data_ptr(), ctypes.c_void_p),
                (t, ctypes.c_int),
                (f_norm_eps, ctypes.c_float),
                (f_rms_eps, ctypes.c_float),
                (f_pre_eps, ctypes.c_float),
                (f_sk_eps, ctypes.c_float),
                (f_post_alpha, ctypes.c_float),
                (i_sk_iters, ctypes.c_int),
            ],
            pdl=False,
        )

    return _apply


def _bits_equal(torch, a, b) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = torch.int16 if a.element_size() == 2 else torch.int32
    return bool(torch.equal(a.contiguous().view(view), b.contiguous().view(view)))


def _self_check_transition(
    comm,
    mhc_mod,
    x_partial,
    sharded: _ShardedState,
    fnp,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_alpha,
    sinkhorn_iters,
    norm_weight,
    norm_eps,
) -> tuple[bool, _ShardedState | None, Any]:
    """Verify bit-exactness of one RS2 transition against full-row AR + mhc_prefill_mega."""
    import torch

    # Restore full input state before running RS2 in-place so reference uses identical inputs.
    res_ref_in, post_ref_in, comb_ref_in, pre_ref_in = comm.restore(sharded)
    x_ref = x_partial.contiguous().clone()
    if isinstance(comm, _PyNcclComm):
        x_ref = comm.pynccl.all_reduce(x_ref)
    else:
        import torch.distributed as dist

        dist.all_reduce(x_ref, group=comm.group)

    r_ref, p_ref, c_ref, li_ref, np_ref = mhc_mod._run_mega(
        x_ref,
        res_ref_in,
        post_ref_in,
        comb_ref_in,
        pre_ref_in,
        fnp,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_alpha,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
        inplace=False,
    )

    apply_shard = _make_apply_shard(
        mhc_mod, fnp, hc_scale, hc_base, rms_eps, hc_pre_eps,
        hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters, norm_weight, norm_eps,
    )
    next_sharded, y_rs2 = comm.run_transition(x_partial, sharded, apply_shard)
    r_got, p_got, c_got, np_got = comm.restore(next_sharded)

    checks = [
        _bits_equal(torch, r_got, r_ref),
        _bits_equal(torch, p_got, p_ref),
        _bits_equal(torch, c_got, c_ref),
        _bits_equal(torch, li_ref, y_rs2),
        _bits_equal(torch, np_got, np_ref),
    ]
    finite = all(bool(torch.isfinite(t).all()) for t in (r_got, p_got, c_got, y_rs2, np_got))
    ok = comm.all_reduce_flag(all(checks) and finite, x_partial.device)
    if not ok:
        _disarm(f"self-check mismatch rows={sharded.rows} checks(res,post,comb,li,pre)={checks} finite={finite}")
        return False, None, (r_ref, p_ref, c_ref, li_ref, np_ref)
    print(f"{LOG_ENGAGED} (rows={sharded.rows}, rank={sharded.rank}, single-stream zero-alloc)", flush=True)
    return True, next_sharded, y_rs2


@contextmanager
def _suppress_tp_all_reduce(tp_group, rows: int, hidden: int = NORM_H):
    ctx = _SuppressContext(tp_group=tp_group, rows=rows, hidden=hidden)
    prev = getattr(_TLS, "suppress", None)
    _TLS.suppress = ctx
    try:
        yield ctx
    finally:
        _TLS.suppress = prev


def _resolve_tp_comm():
    """Return (tp_group, rank, comm_backend) for TP=2, or (None, -1, None)."""
    from vllm.distributed.parallel_state import get_tp_group

    tp_group = get_tp_group()
    if int(getattr(tp_group, "world_size", 1)) != 2:
        return None, -1, None
    rank = int(getattr(tp_group, "rank_in_group", -1))
    if rank not in (0, 1):
        raise RuntimeError("invalid TP2 rank for RS2 prefill")
    dev_comm = getattr(tp_group, "device_communicator", None)
    pynccl = getattr(dev_comm, "pynccl_comm", None) if dev_comm is not None else None
    if pynccl is not None and not getattr(pynccl, "disabled", False):
        return tp_group, rank, _PyNcclComm(pynccl, rank)
    device_group = getattr(tp_group, "device_group", None)
    if device_group is not None:
        return tp_group, rank, _DistComm(device_group, rank)
    raise RuntimeError("no TP2 communicator for RS2 prefill")


def _active_ced_layers(model, end: int) -> tuple[int, ...]:
    """Return all CED / wavefront cut layers active for this forward pass."""
    replay = getattr(model, "_dsv41_replay", None)
    batch = getattr(replay, "batch", None) if replay is not None else None
    stages = getattr(batch, "stages", None) if batch is not None else None
    if stages:
        cuts = tuple(sorted({int(first) for first, _ in stages if 0 < int(first) < end}))
        if cuts:
            return cuts
    return (20,) if end > 20 else ()


def _build_model_plan(model, ced_layers: tuple[int, ...] | None = None) -> dict[int, LayerPlan]:
    layers = list(model.layers)
    start = int(getattr(model, "start_layer", 0))
    end = int(getattr(model, "end_layer", len(layers)))
    if ced_layers is None:
        ced_layers = _active_ced_layers(model, end)

    cache = getattr(model, "_dsv41_rs2_plans", None)
    if cache is None:
        cache = {}
        model._dsv41_rs2_plans = cache
    cached = cache.get(ced_layers)
    if cached is not None:
        return cached

    engram_layers = [
        i for i in range(start, end)
        if getattr(layers[i], "engram", None) is not None
    ]
    aux_layers = tuple(int(i) for i in (getattr(model, "aux_hidden_state_layers", ()) or ()))
    plan = build_transition_plan(
        num_layers=len(layers),
        engram_layers=engram_layers,
        ced_layers=ced_layers,
        aux_layers=aux_layers,
        start_layer=start,
        end_layer=end,
    )
    for i in range(start, end):
        layers[i]._dsv41_rs2_layer_idx = i
    cache[ced_layers] = plan
    return plan


def _count_swa_fp8_layers(model, plan: dict[int, LayerPlan]) -> int:
    layers = list(model.layers)
    return sum(
        1
        for idx, lp in plan.items()
        if lp.attn_rs2 and 0 <= idx < len(layers) and is_swa_fp8_ag_layer(getattr(layers[idx], "attn", None))
    )


def _swa_fp8_ag_eligible(layer, rows: int, *, pcf_mod=None, cudnn_mod=None) -> bool:
    if not _STATE["fp8_ag_armed"]:
        return False
    if not is_swa_fp8_ag_shape_eligible(rows, NORM_H):
        return False
    attn = getattr(layer, "attn", None)
    if not is_swa_fp8_ag_layer(attn):
        return False
    if pcf_mod is None:
        try:
            import prefill_cudnn_fast as pcf_mod
        except Exception:  # noqa: BLE001
            return False
    return bool(pcf_mod.qkv_handoff_eligible(attn.fused_wqa_wkv, rows, NORM_H, cudnn_mod=cudnn_mod))


def _require_fp8_path(layer, rows, bucket, fast, dense) -> bool:
    """Only shared shape, settings or a paired decision select BF16."""
    if (layer.attn.compressor is not None or layer.attn.indexer is not None
            or rows < _STATE["fp8_min_rows"]
            or dense._STATE.get("dense_declined")):
        return False
    if (not is_swa_fp8_ag_shape_eligible(rows, NORM_H, m_bucket=bucket)
            or not _swa_fp8_ag_eligible(layer, rows, pcf_mod=fast, cudnn_mod=dense)):
        raise RuntimeError("TP2 SWA FP8 AllGather lost its cuDNN consumer")
    return True


def _is_pure_prefill_step(model, rows: int, inputs_embeds) -> bool:
    if rows < _STATE["min_rows"]:
        return False
    if getattr(model, "use_sequence_parallel", False):
        return False
    try:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if not is_forward_context_available():
            return False
        fc = get_forward_context()
        if fc.cudagraph_runtime_mode != CUDAGraphMode.NONE:
            return False
        attn_meta = getattr(fc, "attn_metadata", None)
        if isinstance(attn_meta, dict):
            swa_prefix = getattr(model, "engram_swa_prefix", None)
            swa_meta = attn_meta.get(swa_prefix) if swa_prefix is not None else None
            if swa_meta is None:
                for v in attn_meta.values():
                    if hasattr(v, "num_decode_tokens") and hasattr(v, "num_prefill_tokens"):
                        swa_meta = v
                        break
            if swa_meta is not None:
                if (
                    int(getattr(swa_meta, "num_decode_tokens", 0)) != 0
                    or int(getattr(swa_meta, "num_decodes", 0)) != 0
                    or int(getattr(swa_meta, "num_prefills", 0)) <= 0
                    or int(getattr(swa_meta, "num_prefill_tokens", -1)) != rows
                ):
                    return False
    except Exception as exc:
        raise RuntimeError("cannot verify TP2 prefill metadata") from exc
    return True


def install() -> str:
    """Install TP2 single-stream zero-alloc RS2 prefill mHC hooks (idempotent)."""
    import torch
    from vllm.distributed.parallel_state import GroupCoordinator
    import vllm.models.deepseek_v4_1.nvidia.model as mdl
    import mhc_prefill

    cls_layer = mdl.DeepseekV4DecoderLayer
    cls_model = mdl.DeepseekV4Model
    if getattr(cls_layer.forward, "_dsv41_mhc_prefill_rs2", False):
        return "already installed"

    if not mhc_prefill.enabled():
        return "not armed (requires DSV41_MHC_PREFILL_FUSED=1)"
    fused = cls_layer.forward
    while not getattr(fused, "_dsv41_mhc_prefill_fused", False) and hasattr(fused, "__wrapped__"):
        fused = fused.__wrapped__
    if not getattr(fused, "_dsv41_mhc_prefill_fused", False):
        raise RuntimeError("RS2 missing its fused mHC decoder wrapper")

    _STATE["min_rows"] = min_rows()
    _STATE["armed"] = True
    _STATE["checked"] = False
    # Commit only configured paths. The scheduler and model determine
    # the shapes on both ranks. A process-local disarm is not a vote.
    import prefill_cudnn_fast as fast
    import prefill_mxfp8_cudnn as dense

    _STATE["fp8_ag_armed"] = fp8_ag_enabled() and fast.enabled() and dense.enabled()
    _STATE["fp8_min_rows"] = dense.min_m() if _STATE["fp8_ag_armed"] else 0
    _STATE["fp8_ag_checked"] = False
    _STATE["fp8_ag_logged"] = False

    # 1. Hook GroupCoordinator.all_reduce for strictly scoped sublayer AR suppression.
    if not getattr(GroupCoordinator.all_reduce, "_dsv41_mhc_rs2", False):
        orig_ar = GroupCoordinator.all_reduce

        def _rs2_all_reduce(self, input_, *args, **kwargs):
            ctx: _SuppressContext | None = getattr(_TLS, "suppress", None)
            if ctx is not None and self is ctx.tp_group:
                if (
                    not ctx.captured
                    and isinstance(input_, torch.Tensor)
                    and input_.is_cuda
                    and input_.ndim == 2
                    and int(input_.shape[0]) == ctx.rows
                    and int(input_.shape[1]) == ctx.hidden
                    and input_.dtype == torch.bfloat16
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    ctx.captured = True
                    ctx.tensor_ptr = int(input_.data_ptr())
                    return input_
                if ctx.captured:
                    raise RuntimeError("unexpected second tensor-parallel reduction")
            return orig_ar(self, input_, *args, **kwargs)

        _rs2_all_reduce.__wrapped__ = orig_ar
        _rs2_all_reduce._dsv41_mhc_rs2 = True
        GroupCoordinator.all_reduce = _rs2_all_reduce

    # 2. Wrap DeepseekV4Model.forward to set up and tear down per-step RS2 context.
    orig_model_fwd = cls_model.forward

    def _rs2_model_forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        prev_ctx = getattr(_TLS, "run_ctx", None)
        run_ctx = None
        if _STATE["armed"] and not (
            mhc_prefill._STATE.get("armed", False) and mhc_prefill._STATE.get("mega_ok", False)
        ):
            raise RuntimeError("RS2 lost the fused mHC implementation")
        if (
            _STATE["armed"]
            and intermediate_tensors is None
            and positions is not None
            and positions.ndim == 1
            and not torch.cuda.is_current_stream_capturing()
        ):
            rows = int(positions.shape[0])
            if _is_pure_prefill_step(self, rows, inputs_embeds):
                tp_group, rank, comm = _resolve_tp_comm()
                if comm is not None:
                    plan = _build_model_plan(self)
                    swa_cache = getattr(self, "_dsv41_rs2_swa_counts", None)
                    if swa_cache is None:
                        swa_cache = {}
                        self._dsv41_rs2_swa_counts = swa_cache
                    plan_key = id(plan)
                    swa_cnt = swa_cache.get(plan_key)
                    if swa_cnt is None:
                        swa_cnt = _count_swa_fp8_layers(self, plan)
                        swa_cache[plan_key] = swa_cnt
                    run_ctx = _RunContext(
                        active=True,
                        rows=rows,
                        rank=rank,
                        tp_group=tp_group,
                        comm=comm,
                        plan=plan,
                        swa_fp8_layers=swa_cnt,
                    )
        _TLS.run_ctx = run_ctx
        try:
            return orig_model_fwd(
                self,
                input_ids,
                positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )
        finally:
            _TLS.run_ctx = prev_ctx

    _rs2_model_forward.__wrapped__ = orig_model_fwd
    _rs2_model_forward._dsv41_mhc_prefill_rs2 = True
    cls_model.forward = _rs2_model_forward

    # 3. Wrap DeepseekV4DecoderLayer.forward for RS2-eligible layers.
    orig_layer_fwd = cls_layer.forward
    orig_post_tl = mdl.mhc_post_tilelang
    orig_pre_tl = mdl.mhc_pre_delayed_tilelang

    def _run_stock_mhc(self, x, residual, post_mix, res_mix, pre_mix, fn, scale, base, norm):
        return mhc_prefill._fused_or_stock(
            x, residual, post_mix, res_mix, pre_mix,
            fn, scale, base, self.rms_norm_eps, self.hc_eps, self.hc_eps,
            self.hc_post_alpha, self.hc_sinkhorn_iters,
            norm.weight, norm.variance_epsilon,
            orig_post_tl, orig_pre_tl,
        )

    def _rs2_layer_forward(
        self,
        x,
        positions,
        input_ids,
        pre_mix=None,
        post_mix=None,
        res_mix=None,
        residual=None,
        engram_hashes=None,
        engram_mask=None,
    ):
        ctx: _RunContext | None = getattr(_TLS, "run_ctx", None)
        layer_idx = getattr(self, "_dsv41_rs2_layer_idx", -1)
        lp: LayerPlan | None = ctx.plan.get(layer_idx) if (ctx is not None and ctx.active) else None

        if (
            lp is None
            or not _STATE["armed"]
            or not (lp.attn_rs2 or lp.ffn_rs2)
            or self.use_sequence_parallel
            or torch.cuda.is_current_stream_capturing()
        ):
            # Defensive restore if a previous layer left sharded state active.
            if ctx is not None and ctx.sharded is not None:
                residual, post_mix, res_mix, pre_mix = ctx.comm.restore(ctx.sharded)
                ctx.sharded = None
                _STATE["restores"] += 1
            return orig_layer_fwd(
                self, x, positions, input_ids, pre_mix, post_mix, res_mix,
                residual, engram_hashes, engram_mask,
            )

        cur_rows = int(positions.shape[0])
        if ctx.sharded is None:
            if cur_rows < _STATE["min_rows"]:
                return orig_layer_fwd(
                    self, x, positions, input_ids, pre_mix, post_mix, res_mix,
                    residual, engram_hashes, engram_mask,
                )
            ctx.rows = cur_rows
        rows = ctx.rows

        # ---- Phase 1: Attention mHC transition ----
        qkv_handoff_armed = False
        qkv_just_checked = False
        fp8_m_bucket = rows
        pcf_mod = None
        xq_full = None
        xs_full = None
        if lp.attn_rs2:
            sharded = ctx.sharded
            fnp_attn = mhc_prefill._packed_fn(self.hc_attn_fn)
            if (
                sharded is None
                or sharded.expected_layer != layer_idx
                or sharded.expected_x_ptr != int(x.data_ptr())
                or fnp_attn is None
                or x.ndim != 2
                or tuple(x.shape) != (rows, NORM_H)
                or x.dtype != torch.bfloat16
            ):
                raise RuntimeError(f"TP2 sharded attention state mismatch at layer {layer_idx}")
            apply_attn = _make_apply_shard(
                mhc_prefill, fnp_attn, self.hc_attn_scale, self.hc_attn_base,
                self.rms_norm_eps, self.hc_eps, self.hc_eps, self.hc_post_alpha,
                self.hc_sinkhorn_iters, self.attn_norm.weight, self.attn_norm.variance_epsilon,
            )
            use_fp8_ag = False
            if _STATE["fp8_ag_armed"] and is_swa_fp8_ag_shape_eligible(rows, NORM_H):
                mb = dense.select_cudnn_bucket(rows)
                if _require_fp8_path(self, rows, mb, fast, dense):
                    pcf_mod = fast
                    fp8_m_bucket = mb
                    use_fp8_ag = True

            if use_fp8_ag:
                from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                    mxfp8_e4m3_quantize,
                )

                def _quant_mxfp8(t, swizzled: bool):
                    return mxfp8_e4m3_quantize(t, is_sf_swizzled_layout=swizzled)

                ctx.sharded, x, xq_full, xs_full = ctx.comm.run_transition_fp8_ag(
                    x, sharded, apply_attn, _quant_mxfp8, m_bucket=fp8_m_bucket
                )
                if not _STATE["fp8_ag_checked"]:
                    _STATE["fp8_ag_checked"] = True
                    qkv_just_checked = True
                    ws = ctx.sharded.ws
                    half = ctx.sharded.half
                    ctx.comm.all_gather_bf16(ws.y_full[:rows], ws.li_local[:half])
                    if rows == fp8_m_bucket:
                        ref_xq, ref_xs = _quant_mxfp8(ws.y_full[:rows], True)
                    else:
                        x_ref_pad = torch.zeros(
                            (fp8_m_bucket, NORM_H), dtype=ws.y_full.dtype, device=ws.device
                        )
                        x_ref_pad[:rows].copy_(ws.y_full[:rows])
                        ref_xq, ref_xs = _quant_mxfp8(x_ref_pad, True)
                    xq_ok = bool(
                        torch.equal(xq_full.view(torch.uint8), ref_xq.contiguous().view(torch.uint8))
                    )
                    xs_ok = bool(
                        torch.equal(xs_full.reshape(-1), ref_xs.contiguous().view(torch.uint8).reshape(-1))
                    )
                    ok = ctx.comm.all_reduce_flag(xq_ok and xs_ok, xq_full.device)
                    if ok:
                        qkv_handoff_armed = True
                    else:
                        _disarm_fp8_ag(
                            f"self-check mismatch M={rows} M_b={fp8_m_bucket} local={half} "
                            f"xq_ok={xq_ok} xs_ok={xs_ok}"
                        )
                        qkv_handoff_armed = False
                        qkv_just_checked = False
                else:
                    qkv_handoff_armed = True
            else:
                ctx.sharded, x = ctx.comm.run_transition(x, sharded, apply_attn)
            _STATE["transitions"] += 1
            attn_pre = None
        else:
            if ctx.sharded is not None:
                residual, post_mix, res_mix, pre_mix = ctx.comm.restore(ctx.sharded)
                ctx.sharded = None
                _STATE["restores"] += 1
            if residual is None:
                return orig_layer_fwd(
                    self, x, positions, input_ids, pre_mix, post_mix, res_mix,
                    residual, engram_hashes, engram_mask,
                )
            if self.engram is not None and engram_hashes is not None:
                residual = mdl.mhc_post_tilelang(x, residual, post_mix, res_mix)
                residual = self.engram(
                    residual, engram_hashes[:, self.engram.layer_hash_index], engram_mask
                )
                post_mix, res_mix, x, attn_pre = mdl.mhc_pre_delayed_tilelang(
                    residual, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
                    self.rms_norm_eps, self.hc_eps, self.hc_eps, self.hc_post_alpha,
                    self.hc_sinkhorn_iters, pre_mix=pre_mix,
                    norm_weight=self.attn_norm.weight, norm_eps=self.attn_norm.variance_epsilon,
                )
            else:
                residual, post_mix, res_mix, x, attn_pre = _run_stock_mhc(
                    self, x, residual, post_mix, res_mix, pre_mix,
                    self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.attn_norm,
                )

        # ---- Phase 2: Attention forward (suppress wo_b AR when ffn_rs2) ----
        fnp_ffn = mhc_prefill._packed_fn(self.hc_ffn_fn) if lp.ffn_rs2 else None
        if lp.ffn_rs2 and fnp_ffn is None:
            raise RuntimeError(f"missing TP2 FFN mHC coefficients at layer {layer_idx}")
        want_ffn_rs2 = bool(lp.ffn_rs2 and fnp_ffn is not None and _STATE["armed"] and ctx.active)
        if qkv_handoff_armed:
            pcf_mod.stash_qkv_handoff(
                self.attn.fused_wqa_wkv,
                int(x.data_ptr()),
                rows,
                fp8_m_bucket,
                NORM_H,
                xq_full,
                xs_full,
                x.dtype,
            )
        try:
            if want_ffn_rs2:
                with _suppress_tp_all_reduce(ctx.tp_group, rows, NORM_H) as sup_attn:
                    x = self.attn(positions, x, None)
                attn_suppressed = (
                    sup_attn.captured
                    and not sup_attn.multiple
                    and isinstance(x, torch.Tensor)
                    and int(x.data_ptr()) == sup_attn.tensor_ptr
                )
            else:
                x = self.attn(positions, x, None)
                attn_suppressed = False

            if qkv_handoff_armed:
                consumed = pcf_mod.qkv_handoff_completed()
                if qkv_just_checked:
                    consumed = ctx.comm.all_reduce_flag(consumed, x.device)
                if not consumed:
                    raise RuntimeError(f"missing TP2 qkv handoff at layer {layer_idx}")
                else:
                    _STATE["fp8_ag_hits"] += 1
                    if not _STATE["fp8_ag_logged"]:
                        _STATE["fp8_ag_logged"] = True
                        mode = "direct-swiz" if is_swa_fp8_ag_fast_swizzled(rows, fp8_m_bucket) else "lin-interleave"
                        print(
                            f"{LOG_FP8_AG_ENGAGED} (M={rows}, M_b={fp8_m_bucket}, local={rows // 2}, "
                            f"mode={mode}, SWA layers={ctx.swa_fp8_layers}, rank={ctx.rank})",
                            flush=True,
                        )
        finally:
            if qkv_handoff_armed:
                pcf_mod.clear_qkv_handoff()

        # ---- Phase 3: FFN mHC transition ----
        ffn_sharded_ok = False
        if want_ffn_rs2 and attn_suppressed:
            sharded_in = ctx.sharded
            if sharded_in is None:
                sharded_in = _shard_full_state(residual, post_mix, res_mix, attn_pre, ctx.rank)
                residual = post_mix = res_mix = attn_pre = None

            if not _STATE["checked"]:
                _STATE["checked"] = True
                ok, next_sharded, res_or_y = _self_check_transition(
                    ctx.comm, mhc_prefill, x, sharded_in,
                    fnp_ffn, self.hc_ffn_scale, self.hc_ffn_base,
                    self.rms_norm_eps, self.hc_eps, self.hc_eps, self.hc_post_alpha,
                    self.hc_sinkhorn_iters, self.ffn_norm.weight, self.ffn_norm.variance_epsilon,
                )
                if ok:
                    ctx.sharded = next_sharded
                    x = res_or_y
                    ffn_sharded_ok = True
                    _STATE["transitions"] += 1
                else:
                    ctx.sharded = None
                    ctx.active = False
                    residual, post_mix, res_mix, x, ffn_pre = res_or_y
            else:
                apply_ffn = _make_apply_shard(
                    mhc_prefill, fnp_ffn, self.hc_ffn_scale, self.hc_ffn_base,
                    self.rms_norm_eps, self.hc_eps, self.hc_eps, self.hc_post_alpha,
                    self.hc_sinkhorn_iters, self.ffn_norm.weight, self.ffn_norm.variance_epsilon,
                )
                ctx.sharded, x = ctx.comm.run_transition(x, sharded_in, apply_ffn)
                ffn_sharded_ok = True
                _STATE["transitions"] += 1
        else:
            if want_ffn_rs2 and not attn_suppressed:
                raise RuntimeError(f"wo_b reduction was not suppressed at layer {layer_idx}")
            if ctx.sharded is not None:
                residual, post_mix, res_mix, attn_pre = ctx.comm.restore(ctx.sharded)
                ctx.sharded = None
                _STATE["restores"] += 1
            residual, post_mix, res_mix, x, ffn_pre = _run_stock_mhc(
                self, x, residual, post_mix, res_mix, attn_pre,
                self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.ffn_norm,
            )

        # ---- Phase 4: FFN forward (suppress MoE AR if next layer attn is RS2) ----
        if ffn_sharded_ok and lp.suppress_ffn_ar and _STATE["armed"] and ctx.active:
            with _suppress_tp_all_reduce(ctx.tp_group, rows, NORM_H) as sup_ffn:
                x = self.ffn(x, input_ids)
            ffn_suppressed = (
                sup_ffn.captured
                and not sup_ffn.multiple
                and isinstance(x, torch.Tensor)
                and int(x.data_ptr()) == sup_ffn.tensor_ptr
            )
            if ffn_suppressed:
                ctx.sharded.expected_x_ptr = int(x.data_ptr())
                ctx.sharded.expected_layer = layer_idx + 1
                return (
                    x,
                    ctx.sharded.residual_view,
                    ctx.sharded.post_view,
                    ctx.sharded.comb_view,
                    ctx.sharded.pre_view,
                )
            raise RuntimeError(f"FFN reduction was not suppressed at layer {layer_idx}")

        x = self.ffn(x, input_ids)
        if ctx.sharded is not None:
            residual, post_mix, res_mix, ffn_pre = ctx.comm.restore(ctx.sharded)
            ctx.sharded = None
            _STATE["restores"] += 1
        return x, residual, post_mix, res_mix, ffn_pre

    _rs2_layer_forward.__wrapped__ = orig_layer_fwd
    _rs2_layer_forward._dsv41_mhc_prefill_rs2 = True
    cls_layer.forward = _rs2_layer_forward
    mhc_prefill._STATE["rs2_bound"] = True
    if _STATE["fp8_ag_armed"]:
        fast._STATE["rs2_bound"] = True
        dense._STATE["rs2_bound"] = True
    return f"mhc prefill rs2 armed (min_rows={_STATE['min_rows']}, single-stream zero-alloc)"


def self_test_rs2_parity(
    rows_list: tuple[int, ...] = (1024, 2670, 2671, 6144, 8188),
    steps: int = 3,
    group=None,
) -> dict[str, Any]:
    """Standalone GPU TP2 bit-exactness test for parent verification inside Docker.

    Runs `steps` consecutive single-stream zero-alloc sharded RS2 transitions
    followed by full-state restore against full-row AllReduce + mhc_prefill._run_mega
    on every row count in `rows_list` (including odd row count 2671). Raises
    RuntimeError on any bit mismatch.
    """
    import torch
    import torch.distributed as dist
    import mhc_det
    import mhc_prefill

    if not dist.is_initialized():
        raise RuntimeError("self_test_rs2_parity requires an initialized TP2 torch.distributed group")
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    if world != 2 or rank not in (0, 1):
        raise RuntimeError(f"self_test_rs2_parity requires world_size=2, got world={world} rank={rank}")

    mhc_prefill._load_kernels()
    comm = _DistComm(group, rank)
    dev = torch.device("cuda", torch.cuda.current_device())
    report: dict[str, Any] = {"rank": rank, "steps": steps, "cases": []}

    with torch.no_grad():
        for rows in rows_list:
            torch.manual_seed(1214 + rows)
            res0 = torch.randn((rows, HC_MULT, NORM_H), dtype=torch.bfloat16, device=dev)
            post0 = torch.sigmoid(torch.randn((rows, HC_MULT, 1), dtype=torch.float32, device=dev))
            comb0 = torch.randn((rows, HC_MULT, HC_MULT), dtype=torch.float32, device=dev).softmax(-1)
            pre0 = torch.sigmoid(torch.randn((rows, HC_MULT), dtype=torch.float32, device=dev))

            step_weights = []
            for s in range(steps):
                torch.manual_seed(2026 + rows * 17 + s)
                fnp = mhc_det.pack_fn(torch.randn((COEF_COLS, HC_MULT * NORM_H), dtype=torch.float32, device=dev) * 0.005)
                hc_scale = torch.full((3,), 0.25, dtype=torch.float32, device=dev)
                hc_base = torch.randn((COEF_COLS,), dtype=torch.float32, device=dev) * 0.1
                norm_w = (torch.randn((NORM_H,), dtype=torch.bfloat16, device=dev) * 0.02 + 1.0).contiguous()
                # Distinct partial outputs per rank to verify real TP2 sum reduction.
                torch.manual_seed(65537 + 1024 * rank + rows * 31 + s)
                x_part = torch.randn((rows, NORM_H), dtype=torch.bfloat16, device=dev)
                step_weights.append((fnp, hc_scale, hc_base, norm_w, x_part))

            # Reference: full-row AllReduce + mhc_prefill._run_mega.
            r_ref, p_ref, c_ref, pr_ref = res0.clone(), post0.clone(), comb0.clone(), pre0.clone()
            ref_lis = []
            for fnp, hc_scale, hc_base, norm_w, x_part in step_weights:
                x_full = x_part.clone()
                dist.all_reduce(x_full, group=group)
                r_ref, p_ref, c_ref, li_ref, pr_ref = mhc_prefill._run_mega(
                    x_full, r_ref, p_ref, c_ref, pr_ref,
                    fnp, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20, norm_w, 1e-6,
                    inplace=True,
                )
                ref_lis.append(li_ref)

            # Candidate: sharded RS2 across all `steps` consecutive transitions, then single restore.
            sharded = _shard_full_state(res0.clone(), post0.clone(), comb0.clone(), pre0.clone(), rank)
            rs2_lis = []
            for fnp, hc_scale, hc_base, norm_w, x_part in step_weights:
                apply_shard = _make_apply_shard(
                    mhc_prefill, fnp, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20, norm_w, 1e-6,
                )
                sharded, li_rs2 = comm.run_transition(x_part, sharded, apply_shard)
                rs2_lis.append(li_rs2.clone())
            r_got, p_got, c_got, pr_got = comm.restore(sharded)

            li_ok = all(_bits_equal(torch, a, b) for a, b in zip(rs2_lis, ref_lis))
            state_ok = all(
                _bits_equal(torch, a, b)
                for a, b in ((r_got, r_ref), (p_got, p_ref), (c_got, c_ref), (pr_got, pr_ref))
            )
            ok = comm.all_reduce_flag(li_ok and state_ok, dev)
            if not ok:
                raise RuntimeError(
                    f"self_test_rs2_parity mismatch at rows={rows}: li_ok={li_ok} state_ok={state_ok}"
                )
            report["cases"].append({"rows": rows, "steps": steps, "bit_exact": True})
    reset_workspace()
    return report
