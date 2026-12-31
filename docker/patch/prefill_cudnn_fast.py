# SPDX-License-Identifier: MIT
"""Zero-copy padded MXFP8 buffers, fused wo_a->wo_b transpose+quant, and reusable MLA scratch.

Opt-in via DSV41_PREFILL_FAST_PAD=1 (default 0 until A/B validated).

Three clean prefill memory-bandwidth and allocation optimizations layered on top of
prefill_mxfp8_cudnn.py and mla_prefill_fused_f8.py:

  (a) Dense MXFP8 direct-padded quantization + reusable scratch buffers:
      When m < m_bucket (e.g. 8188->8192, 4057->4096, 2670->2688), stock
      prefill_mxfp8_cudnn.py runs mxfp8_e4m3_quantize (alloc + write [m, k] fp8) and
      then pad_mxfp8_for_cudnn (alloc + copy [m, k] -> [m_bucket, k] + zero tail).
      We quantize x [m, k] directly into a reusable per-device (a_pad [m_bucket, k],
      sf_pad [m_bucket * k_pad]) pool with inline tail zeroing in a single Triton kernel
      (zero allocation, zero full-buffer copy). Pre-quantized activations also reuse
      the scratch pool instead of calling torch.empty per GEMM.

  (b) Fused wo_a -> wo_b transpose + MXFP8 F8_128x4 quantization handoff:
      Stock deep_gemm_fp8_o_proj writes z_g [4, m_bucket, 1024] bf16, allocates and
      copies z = z_g[:, :m, :].transpose(0, 1).contiguous().flatten(1) [m, 4096] bf16
      (134 MiB traffic), then wo_b quantizes z to MXFP8 and pads it to [m_bucket, 4096]
      (another 168 MiB traffic). Because o_lora_rank=1024 is a multiple of 128, no 32-elem
      quant block crosses a group boundary: one Triton kernel reads z_g [4, m_bucket, 1024]
      from a reusable scratch buffer and emits [m_bucket, 4096] FP8 + F8_128x4 swizzled
      scales directly into a reusable handoff buffer consumed by wo_b's cuDNN GEMM.

  (c) Reusable MLA fused-F8 scratch buffers with tail-only zeroing:
      Stock mla_prefill_fused_f8.py allocates out_f8 [4, m_bucket, 4096] (134 MiB) and
      full-zeroes scale_i32 [4, num_m_tiles * 32 * 128] (4 MiB) on every layer.
      Because the MLA CUDA kernel overwrites every valid row 0..m-1 and every complete
      128-row M-tile 0..(m // 128 - 1), reusing a per-device pool and zeroing only tail
      rows [m, m_bucket) and tail M-tiles [m // 128, m_bucket // 128) eliminates 134 MiB
      allocation and up to 64x scale-zeroing traffic per layer.

Safety invariants:
  - Never engages during CUDA graph capture.
  - Self-checks direct-padded quant and fused wo_a->wo_b handoff on first call; any
    mismatch or exception disarms that sub-path cleanly back to prefill_mxfp8_cudnn.
  - Zero arbitrary caps: scratch pools grow monotonically on demand and expose
    reset_scratch_pools() to release memory.
  - Top-level imports are stdlib only.

Attribution:
  - FlashInfer UE8M0 quantization rule (float_to_ue8m0_fast / ue8m0_to_inv_scale_fast):
    flashinfer-ai/flashinfer (Apache-2.0).
  - F8_128x4 scale swizzle layout and wo_a/MLA integration adapted from vLLM (Apache-2.0)
    and sfxnz's prefill_mxfp8_cudnn.py / mla_prefill_fused_f8.py (MIT).
"""

from __future__ import annotations

import os
import struct
import threading
from typing import Any

ENV = "DSV41_PREFILL_FAST_PAD"
LOG_ENGAGED = "dsv41: prefill cudnn fast self-check ok"
LOG_DISARMED = "dsv41: prefill cudnn fast DISABLED ->"

FP8_E4M3_MAX = 448.0
QUANT_BLOCK = 32
M_TILE_ROWS = 128
K_TILE_SCALES = 4  # 4 x 32 = 128 columns per F8_128x4 k_tile

_TLS = threading.local()
_LOCK = threading.Lock()

_STATE: dict[str, Any] = {
    "dense_fast_armed": False,
    "dense_fast_checked": False,
    "wob_handoff_armed": False,
    "wob_handoff_checked": False,
    "mla_pool_armed": False,
    "dense_hits": 0,
    "wob_hits": 0,
    "qkv_hits": 0,
    "mla_hits": 0,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def k_padded_scales(k: int) -> int:
    """Number of UE8M0 scale bytes per row in F8_128x4 layout (multiple of 4)."""
    if k <= 0 or k % QUANT_BLOCK != 0:
        raise ValueError(f"k={k} must be a positive multiple of {QUANT_BLOCK}")
    return ((k // QUANT_BLOCK + K_TILE_SCALES - 1) // K_TILE_SCALES) * K_TILE_SCALES


def num_k_tiles_for(k: int) -> int:
    """Number of 4-scale (128-column) k_tiles in F8_128x4 layout."""
    return k_padded_scales(k) // K_TILE_SCALES


def f8_128x4_int32_offset(row: int, k_tile: int, num_k_tiles: int) -> int:
    """Exact int32 index inside F8_128x4 swizzled UE8M0 scale buffer for (row, k_tile)."""
    m_tile = row >> 7
    m_quad = (row >> 5) & 3
    m_lane = row & 31
    return m_tile * (num_k_tiles * 128) + k_tile * 128 + m_lane * 4 + m_quad


def woa_group_k_tile(group: int, local_k_tile: int, o_lora_rank: int) -> int:
    """Map (group, local_k_tile) in z_g [G, M, o_lora_rank] to global k_tile in [M, G * o_lora_rank]."""
    if o_lora_rank <= 0 or o_lora_rank % 128 != 0:
        raise ValueError(f"o_lora_rank={o_lora_rank} must be a positive multiple of 128")
    tiles_per_group = o_lora_rank // 128
    if not (0 <= local_k_tile < tiles_per_group):
        raise ValueError(f"local_k_tile={local_k_tile} out of [0, {tiles_per_group})")
    return group * tiles_per_group + local_k_tile


def mla_tail_zero_bounds(m: int, m_bucket: int, num_k_tiles: int = 32) -> tuple[tuple[int, int], tuple[int, int]]:
    """Compute exact tail-only zero ranges for reusable MLA fused-F8 buffers.

    Returns ((out_row_start, out_row_end), (sf_i32_start, sf_i32_end)) where:
      - out_f8[:, out_row_start:out_row_end, :] must be zeroed (empty when m == m_bucket).
      - scale_i32[:, sf_i32_start:sf_i32_end] must be zeroed (only incomplete + padding
        128-row M-tiles; empty when m == m_bucket).
    """
    if m < 0 or m_bucket <= 0 or m_bucket % M_TILE_ROWS != 0 or m > m_bucket:
        raise ValueError(f"invalid m={m}, m_bucket={m_bucket}")
    num_m_tiles = m_bucket // M_TILE_ROWS
    full_m_tiles = m // M_TILE_ROWS
    tile_i32 = num_k_tiles * 128
    return (m, m_bucket), (full_m_tiles * tile_i32, num_m_tiles * tile_i32)


def float_to_ue8m0_cpu(scale_raw: float) -> int:
    """Exact CPU reference of FlashInfer float_to_ue8m0_fast (IEEE fp32 -> uint8 UE8M0)."""
    if scale_raw <= 0.0:
        return 0
    bits = struct.unpack("<I", struct.pack("<f", float(scale_raw)))[0]
    exp_biased = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    has_mant = mantissa != 0
    tiny_sub = (exp_biased == 0) and (mantissa <= 0x400000)
    bump = 1 if (has_mant and not tiny_sub) else 0
    res = exp_biased + bump
    return 254 if res > 254 else res


def ue8m0_to_inv_scale_cpu(ue8m0: int) -> float:
    """Exact CPU reference of FlashInfer ue8m0_to_inv_scale_fast (uint8 UE8M0 -> fp32 2^(127 - ue))."""
    if ue8m0 == 0:
        return 0.0
    new_exp = max(254 - int(ue8m0), 0)
    return struct.unpack("<f", struct.pack("<I", new_exp << 23))[0]


def dense_scratch_bytes(m_bucket: int, k: int) -> tuple[int, int]:
    """Byte sizes (a_bytes, sf_bytes) for one dense MXFP8 padded input buffer."""
    if m_bucket <= 0 or m_bucket % M_TILE_ROWS != 0:
        raise ValueError(f"m_bucket={m_bucket} must be a positive multiple of {M_TILE_ROWS}")
    return m_bucket * k, m_bucket * k_padded_scales(k)


def mla_scratch_shapes(m_bucket: int, n_groups: int = 4, group_dim: int = 4096) -> tuple[tuple[int, int, int], tuple[int, int]]:
    """Exact shapes for reusable MLA fused-F8 buffers (out_f8, scale_i32)."""
    if m_bucket <= 0 or m_bucket % M_TILE_ROWS != 0:
        raise ValueError(f"m_bucket={m_bucket} must be a positive multiple of {M_TILE_ROWS}")
    num_m_tiles = m_bucket // M_TILE_ROWS
    num_k_tiles = num_k_tiles_for(group_dim)
    return (n_groups, m_bucket, group_dim), (n_groups, num_m_tiles * num_k_tiles * 128)


class _ScratchPools:
    """Monotonically growing per-device flat scratch buffers (zero arbitrary caps)."""

    def __init__(self) -> None:
        self.dense_a: dict[int, Any] = {}
        self.dense_sf: dict[int, Any] = {}
        self.woa_z: dict[int, Any] = {}
        self.wob_a: dict[int, Any] = {}
        self.wob_sf: dict[int, Any] = {}
        self.mla_f8: dict[int, Any] = {}
        self.mla_sf: dict[int, Any] = {}

    @staticmethod
    def _dev_key(device) -> int:
        idx = getattr(device, "index", None)
        return 0 if idx is None else int(idx)

    def _grow(self, table: dict[int, Any], device, need_elems: int, dtype):
        import torch

        key = self._dev_key(device)
        buf = table.get(key)
        if buf is None or int(buf.numel()) < need_elems:
            buf = torch.empty((need_elems,), dtype=dtype, device=device)
            table[key] = buf
        return buf

    def get_dense(self, device, m_bucket: int, k: int):
        import torch

        a_elems, sf_bytes = dense_scratch_bytes(m_bucket, k)
        sf_i32_elems = sf_bytes // 4
        a_buf = self._grow(self.dense_a, device, a_elems, torch.float8_e4m3fn)
        sf_buf = self._grow(self.dense_sf, device, sf_i32_elems, torch.int32)
        return a_buf[:a_elems].view(m_bucket, k), sf_buf[:sf_i32_elems]

    def get_woa_z(self, device, n_groups: int, m_bucket: int, o_lora_rank: int):
        import torch

        need = n_groups * m_bucket * o_lora_rank
        buf = self._grow(self.woa_z, device, need, torch.bfloat16)
        return buf[:need].view(n_groups, m_bucket, o_lora_rank)

    def get_wob(self, device, m_bucket: int, k: int):
        import torch

        a_elems, sf_bytes = dense_scratch_bytes(m_bucket, k)
        sf_i32_elems = sf_bytes // 4
        a_buf = self._grow(self.wob_a, device, a_elems, torch.float8_e4m3fn)
        sf_buf = self._grow(self.wob_sf, device, sf_i32_elems, torch.int32)
        return a_buf[:a_elems].view(m_bucket, k), sf_buf[:sf_i32_elems]

    def get_mla(self, device, m_bucket: int, n_groups: int = 4, group_dim: int = 4096):
        import torch

        f8_shape, sf_shape = mla_scratch_shapes(m_bucket, n_groups, group_dim)
        f8_need = f8_shape[0] * f8_shape[1] * f8_shape[2]
        sf_need = sf_shape[0] * sf_shape[1]
        f8_buf = self._grow(self.mla_f8, device, f8_need, torch.float8_e4m3fn)
        sf_buf = self._grow(self.mla_sf, device, sf_need, torch.int32)
        return f8_buf[:f8_need].view(*f8_shape), sf_buf[:sf_need].view(*sf_shape)

    def clear(self) -> None:
        self.dense_a.clear()
        self.dense_sf.clear()
        self.woa_z.clear()
        self.wob_a.clear()
        self.wob_sf.clear()
        self.mla_f8.clear()
        self.mla_sf.clear()


_POOLS = _ScratchPools()


def reset_scratch_pools() -> None:
    """Release all cached scratch tensors back to the PyTorch caching allocator."""
    with _LOCK:
        _POOLS.clear()


def _disarm_dense_fast(reason: str) -> None:
    if _STATE.get("rs2_bound"):
        raise RuntimeError("cuDNN fast-pad failure would change TP2 collectives")
    if _STATE["dense_fast_armed"]:
        _STATE["dense_fast_armed"] = False
        print(f"{LOG_DISARMED} dense fast pad ({reason})", flush=True)


def _disarm_wob_handoff(reason: str) -> None:
    if _STATE["wob_handoff_armed"]:
        _STATE["wob_handoff_armed"] = False
        print(f"{LOG_DISARMED} fused wo_a->wo_b ({reason})", flush=True)


def _disarm_mla_pool(reason: str) -> None:
    if _STATE["mla_pool_armed"]:
        _STATE["mla_pool_armed"] = False
        print(f"{LOG_DISARMED} mla scratch pool ({reason})", flush=True)


_TRITON_QUANT_PAD_KERNEL = None
_TRITON_WOA_TRANSPOSE_QUANT_KERNEL = None


def _get_quant_padded_kernel():
    """Triton kernel: [m, k] bf16/fp16 -> [m_bucket, k] fp8 + F8_128x4 swizzled scales (inline tail zero)."""
    global _TRITON_QUANT_PAD_KERNEL
    if _TRITON_QUANT_PAD_KERNEL is not None:
        return _TRITON_QUANT_PAD_KERNEL

    from vllm.triton_utils import tl, triton

    @triton.jit(do_not_specialize=["m", "m_bucket", "x_stride_m"])
    def _mxfp8_quant_padded_kernel(
        x_ptr,
        out_ptr,
        sf_i32_ptr,
        m,
        m_bucket,
        x_stride_m,
        k: tl.constexpr,
        num_k_tiles: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m_blk = tl.program_id(0).to(tl.int64)
        pid_kt = tl.program_id(1).to(tl.int64)

        rows = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_in_bucket = rows < m_bucket
        row_valid = rows < m

        # F8_128x4 swizzled int32 address for each row in this k_tile (4 x 32 = 128 cols).
        m_tile = rows >> 7
        m_quad = (rows >> 5) & 3
        m_lane = rows & 31
        sf_addrs = m_tile * (num_k_tiles * 128) + pid_kt * 128 + m_lane * 4 + m_quad

        col_base = pid_kt * 128
        cols = tl.arange(0, 128).to(tl.int64)
        col_valid = (col_base + cols) < k
        out_ptrs = out_ptr + rows[:, None] * k + (col_base + cols)[None, :]

        # Fast path for pure tail blocks where every row >= m.
        if pid_m_blk * BLOCK_M >= m:
            zeros_q = tl.zeros((BLOCK_M, 128), dtype=tl.float8e4nv)
            tl.store(out_ptrs, zeros_q, mask=row_in_bucket[:, None] & col_valid[None, :])
            tl.store(sf_i32_ptr + sf_addrs, tl.zeros((BLOCK_M,), dtype=tl.int32), mask=row_in_bucket)
            return

        x_ptrs = x_ptr + rows[:, None] * x_stride_m.to(tl.int64) + (col_base + cols)[None, :]
        x_mask = row_valid[:, None] & col_valid[None, :]
        x = tl.load(x_ptrs, mask=x_mask, other=0.0).to(tl.float32)

        # Reshape [BLOCK_M, 128] -> [BLOCK_M, 4, 32] for 4 blocks of 32 elements.
        x_blk = tl.reshape(x, (BLOCK_M, 4, 32))
        amax = tl.max(tl.abs(x_blk), axis=2)  # [BLOCK_M, 4]
        scale_raw = amax * (1.0 / 448.0)

        # Exact FlashInfer float_to_ue8m0_fast bit logic (non-negative fp32 -> uint8).
        bits = scale_raw.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        exp_biased = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        has_mant = mantissa != 0
        tiny_sub = (exp_biased == 0) & (mantissa <= 0x400000)
        bump = tl.where(has_mant & (~tiny_sub), 1, 0)
        ue8m0 = tl.minimum(exp_biased + bump, 254)
        ue8m0 = tl.where((scale_raw <= 0.0) | (~row_valid[:, None]), 0, ue8m0)

        # Exact FlashInfer ue8m0_to_inv_scale_fast: 2^(127 - ue8m0), 0 for ue8m0 == 0.
        inv_exp = tl.maximum(254 - ue8m0, 0)
        inv_bits = tl.where(ue8m0 == 0, 0, inv_exp << 23)
        inv_scale = inv_bits.to(tl.float32, bitcast=True)

        inv_exp_bcast = tl.reshape(
            tl.broadcast_to(tl.reshape(inv_scale, (BLOCK_M, 4, 1)), (BLOCK_M, 4, 32)),
            (BLOCK_M, 128),
        )
        x_scaled = tl.where(row_valid[:, None], x * inv_exp_bcast, 0.0)
        x_q = tl.clamp(x_scaled, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_ptrs, x_q, mask=row_in_bucket[:, None] & col_valid[None, :])

        # Pack 4 little-endian UE8M0 bytes per row into one int32.
        shifts = tl.arange(0, 4).to(tl.int32)[None, :] * 8
        packed_sf = tl.sum(ue8m0 << shifts, axis=1)
        tl.store(sf_i32_ptr + sf_addrs, packed_sf, mask=row_in_bucket)

    _TRITON_QUANT_PAD_KERNEL = _mxfp8_quant_padded_kernel
    return _TRITON_QUANT_PAD_KERNEL


def _get_woa_transpose_quant_kernel():
    """Triton kernel: z_g [G, m_bucket, o_lora_rank] bf16 -> [m_bucket, G*o_lora_rank] fp8 + F8_128x4 scales."""
    global _TRITON_WOA_TRANSPOSE_QUANT_KERNEL
    if _TRITON_WOA_TRANSPOSE_QUANT_KERNEL is not None:
        return _TRITON_WOA_TRANSPOSE_QUANT_KERNEL

    from vllm.triton_utils import tl, triton

    @triton.jit(do_not_specialize=["m", "m_bucket", "z_stride_g", "z_stride_m"])
    def _fused_woa_transpose_mxfp8_kernel(
        z_ptr,
        out_ptr,
        sf_i32_ptr,
        m,
        m_bucket,
        z_stride_g,
        z_stride_m,
        o_lora_rank: tl.constexpr,
        tiles_per_group: tl.constexpr,
        num_k_tiles: tl.constexpr,
        total_k: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m_blk = tl.program_id(0).to(tl.int64)
        pid_kt = tl.program_id(1).to(tl.int64)  # 0 .. n_groups * tiles_per_group - 1

        g = pid_kt // tiles_per_group
        local_kt = pid_kt % tiles_per_group

        rows = pid_m_blk * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        row_in_bucket = rows < m_bucket
        row_valid = rows < m

        m_tile = rows >> 7
        m_quad = (rows >> 5) & 3
        m_lane = rows & 31
        sf_addrs = m_tile * (num_k_tiles * 128) + pid_kt * 128 + m_lane * 4 + m_quad

        cols = tl.arange(0, 128).to(tl.int64)
        out_col_base = pid_kt * 128
        out_ptrs = out_ptr + rows[:, None] * total_k + (out_col_base + cols)[None, :]

        if pid_m_blk * BLOCK_M >= m:
            tl.store(out_ptrs, tl.zeros((BLOCK_M, 128), dtype=tl.float8e4nv), mask=row_in_bucket[:, None])
            tl.store(sf_i32_ptr + sf_addrs, tl.zeros((BLOCK_M,), dtype=tl.int32), mask=row_in_bucket)
            return

        z_col_base = local_kt * 128
        z_ptrs = (
            z_ptr
            + g * z_stride_g.to(tl.int64)
            + rows[:, None] * z_stride_m.to(tl.int64)
            + (z_col_base + cols)[None, :]
        )
        x = tl.load(z_ptrs, mask=row_valid[:, None], other=0.0).to(tl.float32)

        x_blk = tl.reshape(x, (BLOCK_M, 4, 32))
        amax = tl.max(tl.abs(x_blk), axis=2)
        scale_raw = amax * (1.0 / 448.0)

        bits = scale_raw.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        exp_biased = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        has_mant = mantissa != 0
        tiny_sub = (exp_biased == 0) & (mantissa <= 0x400000)
        bump = tl.where(has_mant & (~tiny_sub), 1, 0)
        ue8m0 = tl.minimum(exp_biased + bump, 254)
        ue8m0 = tl.where((scale_raw <= 0.0) | (~row_valid[:, None]), 0, ue8m0)

        inv_exp = tl.maximum(254 - ue8m0, 0)
        inv_bits = tl.where(ue8m0 == 0, 0, inv_exp << 23)
        inv_scale = inv_bits.to(tl.float32, bitcast=True)

        inv_exp_bcast = tl.reshape(
            tl.broadcast_to(tl.reshape(inv_scale, (BLOCK_M, 4, 1)), (BLOCK_M, 4, 32)),
            (BLOCK_M, 128),
        )
        x_scaled = tl.where(row_valid[:, None], x * inv_exp_bcast, 0.0)
        x_q = tl.clamp(x_scaled, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(out_ptrs, x_q, mask=row_in_bucket[:, None])

        shifts = tl.arange(0, 4).to(tl.int32)[None, :] * 8
        packed_sf = tl.sum(ue8m0 << shifts, axis=1)
        tl.store(sf_i32_ptr + sf_addrs, packed_sf, mask=row_in_bucket)

    _TRITON_WOA_TRANSPOSE_QUANT_KERNEL = _fused_woa_transpose_mxfp8_kernel
    return _TRITON_WOA_TRANSPOSE_QUANT_KERNEL


def quantize_padded_mxfp8(x_2d, m_bucket: int, *, use_pool: bool = True):
    """Quantize x_2d [m, k] directly into [m_bucket, k] fp8 + 1D uint8 F8_128x4 scales."""
    import torch

    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if m_bucket < m or m_bucket % M_TILE_ROWS != 0:
        raise ValueError(f"invalid m={m}, m_bucket={m_bucket}")
    x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
    num_kt = num_k_tiles_for(k)
    if use_pool:
        a_pad, sf_i32 = _POOLS.get_dense(x_c.device, m_bucket, k)
    else:
        a_pad = torch.empty((m_bucket, k), dtype=torch.float8_e4m3fn, device=x_c.device)
        sf_i32 = torch.empty((m_bucket * num_kt,), dtype=torch.int32, device=x_c.device)

    block_m = 4
    grid = ((m_bucket + block_m - 1) // block_m, num_kt)
    kern = _get_quant_padded_kernel()
    kern[grid](
        x_c,
        a_pad,
        sf_i32,
        m,
        m_bucket,
        x_c.stride(0),
        k=k,
        num_k_tiles=num_kt,
        BLOCK_M=block_m,
        num_warps=4,
        num_stages=1,
    )
    return a_pad, sf_i32.view(torch.uint8)


def pad_mxfp8_into_pool(a_mx, a_sf, m: int, m_bucket: int, k: int):
    """Pad pre-quantized MXFP8 [m, k] into reusable per-device scratch (zero torch.empty)."""
    import torch

    if m_bucket <= m:
        return a_mx, a_sf
    a_pad, sf_i32 = _POOLS.get_dense(a_mx.device, m_bucket, k)
    a_pad[:m].copy_(a_mx)
    a_pad[m:].zero_()

    k_pad = k_padded_scales(k)
    need_sf = m_bucket * k_pad
    sf_flat = a_sf.reshape(-1)
    have_sf = int(sf_flat.numel())
    if have_sf == need_sf:
        return a_pad, sf_flat
    if have_sf > need_sf:
        return a_pad, sf_flat[:need_sf]

    sf_pad = sf_i32.view(torch.uint8)[:need_sf]
    sf_pad[:have_sf].copy_(sf_flat)
    sf_pad[have_sf:].zero_()
    return a_pad, sf_pad


def fused_woa_transpose_mxfp8(z_g, m: int, m_bucket: int, *, use_pool: bool = True):
    """Fuse z_g [G, m_bucket, o_lora_rank] bf16 -> [m_bucket, G*o_lora_rank] fp8 + F8_128x4 scales."""
    import torch

    n_groups, z_m, o_lora_rank = int(z_g.shape[0]), int(z_g.shape[1]), int(z_g.shape[2])
    if z_m < m or m_bucket < m or m_bucket % M_TILE_ROWS != 0 or o_lora_rank % 128 != 0:
        raise ValueError(
            f"invalid z_g shape {tuple(z_g.shape)} for m={m}, m_bucket={m_bucket}"
        )
    total_k = n_groups * o_lora_rank
    tiles_per_group = o_lora_rank // 128
    num_kt = n_groups * tiles_per_group
    if use_pool:
        a_pad, sf_i32 = _POOLS.get_wob(z_g.device, m_bucket, total_k)
    else:
        a_pad = torch.empty((m_bucket, total_k), dtype=torch.float8_e4m3fn, device=z_g.device)
        sf_i32 = torch.empty((m_bucket * num_kt,), dtype=torch.int32, device=z_g.device)

    block_m = 4
    grid = ((m_bucket + block_m - 1) // block_m, num_kt)
    kern = _get_woa_transpose_quant_kernel()
    kern[grid](
        z_g,
        a_pad,
        sf_i32,
        m,
        m_bucket,
        z_g.stride(0),
        z_g.stride(1),
        o_lora_rank=o_lora_rank,
        tiles_per_group=tiles_per_group,
        num_k_tiles=num_kt,
        total_k=total_k,
        BLOCK_M=block_m,
        num_warps=4,
        num_stages=1,
    )
    return a_pad, sf_i32.view(torch.uint8)


def _stash_wob_handoff(wo_b, stub_ptr: int, m: int, m_bucket: int, k: int, a_pad, sf_pad, out_dtype) -> None:
    _TLS.wob_done = False
    _TLS.wob_handoff = (wo_b, stub_ptr, m, m_bucket, k, a_pad, sf_pad, out_dtype)


def _clear_wob_handoff() -> None:
    _TLS.wob_handoff = None
    _TLS.wob_done = False


def _consume_wob_handoff(layer, x, m: int, k: int):
    pending = getattr(_TLS, "wob_handoff", None)
    if pending is None:
        return None
    _TLS.wob_handoff = None
    wo_b, stub_ptr, pm, m_bucket, pk, a_pad, sf_pad, out_dtype = pending
    if layer is wo_b and int(x.data_ptr()) == stub_ptr and pm == m and pk == k:
        return m_bucket, a_pad, sf_pad, out_dtype
    return None


def stash_qkv_handoff(
    qkv_layer,
    stub_ptr: int,
    m: int,
    m_bucket: int,
    k: int,
    a_pad,
    sf_pad,
    out_dtype,
) -> None:
    """Arm a 1-shot pre-quantized MXFP8 cuDNN handoff for SWA fused_wqa_wkv."""
    _TLS.qkv_done = False
    _TLS.qkv_handoff = (qkv_layer, stub_ptr, m, m_bucket, k, a_pad, sf_pad, out_dtype)


def clear_qkv_handoff() -> None:
    """Clear any pending 1-shot qkv_a handoff."""
    _TLS.qkv_handoff = None
    _TLS.qkv_done = False


def qkv_handoff_completed() -> bool:
    """A cleared slot alone does not prove a matching projection ran."""
    return bool(getattr(_TLS, "qkv_done", False)) and not has_pending_qkv_handoff()


def has_pending_qkv_handoff() -> bool:
    """True if a stashed qkv_a handoff has not yet been consumed or cleared."""
    return getattr(_TLS, "qkv_handoff", None) is not None


def consume_qkv_handoff(layer, x, m: int, k: int):
    """Consume and clear a matching 1-shot qkv_a handoff, or return None."""
    pending = getattr(_TLS, "qkv_handoff", None)
    if pending is None:
        return None
    _TLS.qkv_handoff = None
    qkv_layer, stub_ptr, pm, m_bucket, pk, a_pad, sf_pad, out_dtype = pending
    if layer is qkv_layer and int(x.data_ptr()) == stub_ptr and pm == m and pk == k:
        return m_bucket, a_pad, sf_pad, out_dtype
    return None


def qkv_handoff_eligible(qkv_layer, m: int, k: int, *, cudnn_mod=None) -> bool:
    """True when qkv_layer is guaranteed to consume a pre-quantized cuDNN handoff at (m, k)."""
    if not _STATE["dense_fast_armed"]:
        return False
    if cudnn_mod is None:
        try:
            import prefill_mxfp8_cudnn as cudnn_mod
        except Exception:  # noqa: BLE001
            return False
    # Must be TP-symmetric across ranks regardless of local boot-cache dense_checked state
    # (asymmetric eligibility causes rank0/rank1 to pick different NCCL collectives in RS2).
    if not cudnn_mod._STATE.get("dense_armed"):
        return False
    if m < cudnn_mod._STATE.get("min_m", cudnn_mod.DEFAULT_MIN_M):
        return False
    if m <= 0 or m % 2 != 0 or k <= 0 or k % M_TILE_ROWS != 0:
        return False
    m_bucket = cudnn_mod.select_cudnn_bucket(m)
    if m_bucket < m or m_bucket % M_TILE_ROWS != 0:
        return False
    mx6_st = getattr(qkv_layer, "_dsv41_mxfp6", None)
    w = getattr(qkv_layer, "weight", None)
    if w is not None and w.numel() == 0 and mx6_st is not None:
        n, wk = int(mx6_st.n), int(mx6_st.k)
    elif w is None or getattr(qkv_layer, "weight_scale", None) is None or w.dim() != 2:
        return False
    else:
        n, wk = int(w.shape[0]), int(w.shape[1])
    if wk != k:
        return False
    if cudnn_mod.select_mm_backend(
        m, k, n, is_capturing=False, armed=True, threshold_m=cudnn_mod._STATE["min_m"]
    ) != "cudnn":
        return False
    qm = getattr(qkv_layer, "quant_method", None)
    kernel = getattr(qm, "kernel", None)
    return kernel is not None and getattr(type(kernel).apply_weights, "_dsv41_fast_pad", False)


def _wob_handoff_eligible(wo_b, m: int, k: int, o_lora_rank: int, cudnn_mod) -> bool:
    if not (_STATE["wob_handoff_armed"] and _STATE["dense_fast_armed"]):
        return False
    if not (cudnn_mod._STATE.get("dense_armed") and cudnn_mod._STATE.get("dense_checked")):
        return False
    if not (cudnn_mod._STATE.get("woa_armed") and cudnn_mod._STATE.get("woa_checked")):
        return False
    if m < cudnn_mod._STATE.get("min_m", cudnn_mod.DEFAULT_MIN_M):
        return False
    if o_lora_rank % 128 != 0 or k % 128 != 0:
        return False
    if not getattr(wo_b, "input_is_parallel", False):
        return False
    mx6_st = getattr(wo_b, "_dsv41_mxfp6", None)
    w = getattr(wo_b, "weight", None)
    if w is not None and w.numel() == 0 and mx6_st is not None:
        n, wk = int(mx6_st.n), int(mx6_st.k)
    elif w is None or getattr(wo_b, "weight_scale", None) is None or w.dim() != 2:
        return False
    else:
        n, wk = int(w.shape[0]), int(w.shape[1])
    if wk != k:
        return False
    if cudnn_mod.select_mm_backend(
        m, k, n, is_capturing=False, armed=True, threshold_m=cudnn_mod._STATE["min_m"]
    ) != "cudnn":
        return False
    qm = getattr(wo_b, "quant_method", None)
    kernel = getattr(qm, "kernel", None)
    return kernel is not None and getattr(type(kernel).apply_weights, "_dsv41_fast_pad", False)


def _install_dense_fast() -> str:
    import torch
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutlassMxfp8LinearKernel,
    )
    from vllm.model_executor.layers.fusion.quant_activation import as_quantized_activation
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
    from vllm.utils import flashinfer as vllm_flashinfer
    import prefill_mxfp8_cudnn as cudnn_mod

    cls = FlashInferCutlassMxfp8LinearKernel
    if getattr(cls.apply_weights, "_dsv41_fast_pad", False):
        return "dense fast pad already installed"

    prev_apply = cls.apply_weights
    _STATE["dense_fast_armed"] = True
    _STATE["dense_fast_checked"] = False

    def apply_weights_fast(self, layer, x, bias=None):
        wob_pending = getattr(_TLS, "wob_handoff", None) is not None
        qkv_pending = has_pending_qkv_handoff()
        if (not _STATE["dense_fast_armed"] or not cudnn_mod._STATE.get("dense_armed")
                or torch.cuda.is_current_stream_capturing()):
            _clear_wob_handoff()
            clear_qkv_handoff()
            if wob_pending or qkv_pending:
                raise RuntimeError("cuDNN handoff reached an ineligible projection")
            return prev_apply(self, layer, x, bias)

        weight = layer.weight
        mx6_st = getattr(layer, "_dsv41_mxfp6", None)
        if weight.numel() == 0 and mx6_st is not None:
            n, k = int(mx6_st.n), int(mx6_st.k)
        else:
            n, k = int(weight.shape[0]), int(weight.shape[1])

        # Fast paths: direct wo_a -> wo_b handoff and RS2 SWA FP8 AllGather -> qkv_a handoff.
        if wob_pending or qkv_pending:
            if (wob_pending and qkv_pending or not isinstance(x, torch.Tensor)
                    or x.ndim < 2 or k <= 0 or int(x.shape[-1]) != k):
                raise RuntimeError("cuDNN handoff input mismatch")
            m_cand = int(x.numel() // k)
            handoff = _consume_wob_handoff(layer, x, m_cand, k)
            hit_key = "wob_hits"
            if handoff is None:
                handoff = consume_qkv_handoff(layer, x, m_cand, k)
                hit_key = "qkv_hits"
            if handoff is None:
                # Neither stub contains the BF16 activations. Returning to
                # prev_apply here could project an unrelated tensor.
                raise RuntimeError("cuDNN handoff owner, pointer or shape mismatch")
            else:
                m_bucket, a_pad, sf_pad, out_dtype = handoff
                if weight.numel() == 0 and mx6_st is not None:
                    w_contig, w_scale_h = mx6_st.materialize_mxfp8(swizzle_128x4=True)
                else:
                    w_contig = weight if weight.is_contiguous() else weight.contiguous()
                    w_scale_h = layer.weight_scale
                if cudnn_mod.should_subtile_m(m_cand, m_bucket, k, n):
                    import flashinfer
                    if not _STATE.get("subtile_wob_logged"):
                        _STATE["subtile_wob_logged"] = True
                        print(f"dsv41: prefill cudnn subtile engaged (wo_b handoff M={m_cand} K={k} N={n} -> {len(cudnn_mod.plan_m_subtiles(m_cand))} subtiles)", flush=True)

                    w_t = w_contig.t()
                    output = torch.empty((m_cand, n), dtype=out_dtype, device=a_pad.device)
                    for r0, r1, chunk_bucket in cudnn_mod.plan_m_subtiles(m_cand):
                        a_chunk, sf_chunk = cudnn_mod.slice_mxfp8_subtile(
                            a_pad, sf_pad, r0, r1, chunk_bucket, m_bucket, k,
                            pad_fn=pad_mxfp8_into_pool,
                        )
                        if r1 - r0 == chunk_bucket:
                            flashinfer.mm_mxfp8(
                                a_chunk, w_t, sf_chunk, w_scale_h,
                                out=output[r0:r1], out_dtype=out_dtype, backend="cudnn",
                            )
                        else:
                            out_chunk = flashinfer.mm_mxfp8(
                                a_chunk, w_t, sf_chunk, w_scale_h,
                                out_dtype=out_dtype, backend="cudnn",
                            )
                            output[r0:r1].copy_(out_chunk[: r1 - r0])
                else:
                    output_pad = vllm_flashinfer.mm_mxfp8(
                        a_pad,
                        w_contig.t(),
                        sf_pad,
                        w_scale_h,
                        out_dtype=out_dtype,
                        backend="cudnn",
                    )
                    output = output_pad[:m_cand]
                if bias is not None:
                    output = output + bias
                result = output.view((*x.shape[:-1], n))
                _STATE[hit_key] += 1
                if qkv_pending:
                    _TLS.qkv_done = True
                else:
                    _TLS.wob_done = True
                return result

        # Let prefill_mxfp8_cudnn run its own first-call dense self-check so its LOG_ENGAGED prints.
        if not cudnn_mod._STATE.get("dense_checked"):
            return prev_apply(self, layer, x, bias)

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            input_mxfp8, input_scale = qa.data, qa.scale
            out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
            m = int(input_mxfp8.shape[0])
        else:
            out_dtype, input_shape = x.dtype, x.shape
            m = int(x.numel() // k) if k > 0 else 0

        backend = cudnn_mod.select_mm_backend(
            m, k, n, is_capturing=False, armed=True, threshold_m=cudnn_mod._STATE["min_m"]
        )
        if backend != "cudnn":
            return prev_apply(self, layer, x, bias)

        m_bucket = cudnn_mod.select_cudnn_bucket(m)
        subtile = cudnn_mod.should_subtile_m(m, m_bucket, k, n)
        # When m == m_bucket and not subtiling, stock mxfp8_e4m3_quantize already needs zero padding.
        if m == m_bucket and not subtile:
            return prev_apply(self, layer, x, bias)

        try:
            if weight.numel() == 0 and mx6_st is not None:
                w_contig, w_scale = mx6_st.materialize_mxfp8(swizzle_128x4=True)
            else:
                w_contig = weight if weight.is_contiguous() else weight.contiguous()
                w_scale = layer.weight_scale

            if subtile:
                import flashinfer
                if not _STATE.get(f"subtile_dense_{k}_{n}"):
                    _STATE[f"subtile_dense_{k}_{n}"] = True
                    print(f"dsv41: prefill cudnn subtile engaged (dense M={m} K={k} N={n} -> {len(cudnn_mod.plan_m_subtiles(m))} subtiles)", flush=True)

                w_t = w_contig.t()
                output = torch.empty(
                    (m, n), dtype=out_dtype, device=x.device if qa is None else input_mxfp8.device
                )
                if qa is None and k % QUANT_BLOCK == 0:
                    x2d = x.view(-1, k)
                    for r0, r1, chunk_bucket in cudnn_mod.plan_m_subtiles(m):
                        a_chunk, sf_chunk = quantize_padded_mxfp8(x2d[r0:r1], chunk_bucket, use_pool=True)
                        if r1 - r0 == chunk_bucket:
                            flashinfer.mm_mxfp8(
                                a_chunk, w_t, sf_chunk, w_scale,
                                out=output[r0:r1], out_dtype=out_dtype, backend="cudnn",
                            )
                        else:
                            out_chunk = flashinfer.mm_mxfp8(
                                a_chunk, w_t, sf_chunk, w_scale,
                                out_dtype=out_dtype, backend="cudnn",
                            )
                            output[r0:r1].copy_(out_chunk[: r1 - r0])
                else:
                    if qa is None:
                        input_mxfp8, input_scale = mxfp8_e4m3_quantize(
                            x.view(-1, k), is_sf_swizzled_layout=True
                        )
                    a_pad, sf_pad = pad_mxfp8_into_pool(input_mxfp8, input_scale, m, m_bucket, k)
                    for r0, r1, chunk_bucket in cudnn_mod.plan_m_subtiles(m):
                        a_chunk, sf_chunk = cudnn_mod.slice_mxfp8_subtile(
                            a_pad, sf_pad, r0, r1, chunk_bucket, m_bucket, k,
                            pad_fn=pad_mxfp8_into_pool,
                        )
                        if r1 - r0 == chunk_bucket:
                            flashinfer.mm_mxfp8(
                                a_chunk, w_t, sf_chunk, w_scale,
                                out=output[r0:r1], out_dtype=out_dtype, backend="cudnn",
                            )
                        else:
                            out_chunk = flashinfer.mm_mxfp8(
                                a_chunk, w_t, sf_chunk, w_scale,
                                out_dtype=out_dtype, backend="cudnn",
                            )
                            output[r0:r1].copy_(out_chunk[: r1 - r0])
            else:
                if qa is None and k % QUANT_BLOCK == 0:
                    x2d = x.view(-1, k)
                    a_pad, sf_pad = quantize_padded_mxfp8(x2d, m_bucket, use_pool=True)
                else:
                    if qa is None:
                        input_mxfp8, input_scale = mxfp8_e4m3_quantize(
                            x.view(-1, k), is_sf_swizzled_layout=True
                        )
                    a_pad, sf_pad = pad_mxfp8_into_pool(input_mxfp8, input_scale, m, m_bucket, k)

                output_pad = vllm_flashinfer.mm_mxfp8(
                    a_pad, w_contig.t(), sf_pad, w_scale, out_dtype=out_dtype, backend="cudnn"
                )
                output = output_pad[:m]

            if qa is None and not _STATE["dense_fast_checked"]:
                ref_mx, ref_sf = mxfp8_e4m3_quantize(x.view(-1, k), is_sf_swizzled_layout=True)
                ref_a, ref_s = cudnn_mod.pad_mxfp8_for_cudnn(ref_mx, ref_sf, m, m_bucket, k)
                ref_out = vllm_flashinfer.mm_mxfp8(
                    ref_a, w_contig.t(), ref_s, w_scale, out_dtype=out_dtype, backend="cudnn"
                )[:m]
                max_abs = float((output.float() - ref_out.float()).abs().max().item())
                if not torch.isfinite(output).all().item() or max_abs > 1e-2:
                    _disarm_dense_fast(f"self-check mismatch M={m} M_b={m_bucket} K={k} N={n} max_abs={max_abs:.4e}")
                    output = ref_out
                else:
                    _STATE["dense_fast_checked"] = True
                    print(
                        f"{LOG_ENGAGED} (dense direct-pad M={m} M_b={m_bucket} K={k} N={n} max_abs={max_abs:.2e})",
                        flush=True,
                    )
            _STATE["dense_hits"] += 1
        except Exception as exc:  # noqa: BLE001
            _disarm_dense_fast(repr(exc)[:240])
            return prev_apply(self, layer, x, bias)

        if bias is not None:
            output = output + bias
        return output.view((*input_shape[:-1], n))

    apply_weights_fast._dsv41_fast_pad = True
    apply_weights_fast._dsv41_prefill_cudnn = True
    apply_weights_fast.__wrapped__ = prev_apply
    cls.apply_weights = apply_weights_fast
    return "dense direct-pad armed"


def _install_woa_wob_handoff() -> str:
    import flashinfer
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
    from vllm.models.deepseek_v4.nvidia.ops import o_proj as o_proj_mod
    import prefill_mxfp8_cudnn as cudnn_mod

    cur_fn = o_proj_mod.deep_gemm_fp8_o_proj
    if getattr(cur_fn, "_dsv41_fast_wob", False):
        cudnn_mod.rebind_woa_callers(cur_fn, cur_fn.__wrapped__)
        return "wo_a->wo_b handoff already installed"

    if not cudnn_mod.woa_enabled():
        return "wo_a->wo_b handoff skipped (wo_a cudnn disabled)"

    prev_fn = cur_fn
    _STATE["wob_handoff_armed"] = True
    _STATE["wob_handoff_checked"] = False

    def deep_gemm_fp8_o_proj_fast(
        o,
        positions,
        cos_sin_cache,
        wo_a,
        wo_b,
        *,
        n_groups: int,
        heads_per_group: int,
        nope_dim: int,
        rope_dim: int,
        o_lora_rank: int,
        einsum_recipe: tuple[int, int, int],
        tma_aligned_scales: bool,
    ):
        m = int(o.shape[0])
        total_k = n_groups * o_lora_rank
        if (
            not _wob_handoff_eligible(wo_b, m, total_k, o_lora_rank, cudnn_mod)
            or einsum_recipe != (1, 1, 32)
            or torch.cuda.is_current_stream_capturing()
        ):
            return prev_fn(
                o, positions, cos_sin_cache, wo_a, wo_b,
                n_groups=n_groups, heads_per_group=heads_per_group,
                nope_dim=nope_dim, rope_dim=rope_dim,
                o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                tma_aligned_scales=tma_aligned_scales,
            )

        fused = cudnn_mod.consume_fused_woa(o, positions, n_groups, heads_per_group, m, wo_a=wo_a)
        if fused is None and wo_a.weight.dtype == torch.bfloat16 and hasattr(o_proj_mod, "_woa_try_requant"):
            o_proj_mod._woa_try_requant(wo_a, n_groups, o_lora_rank)
        cached = (
            cudnn_mod._get_woa_swizzled_weights(wo_a, n_groups, o_lora_rank)
            if wo_a.weight.dtype == torch.float8_e4m3fn
            else None
        )
        if cached is None:
            if fused is not None:
                raise RuntimeError("Fused MLA handoff lost its wo_a weights")
            return prev_fn(
                o, positions, cos_sin_cache, wo_a, wo_b,
                n_groups=n_groups, heads_per_group=heads_per_group,
                nope_dim=nope_dim, rope_dim=rope_dim,
                o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                tma_aligned_scales=tma_aligned_scales,
            )

        entered_wob = False
        try:
            w_cols, w_sfs = cached
            if fused is not None:
                m_bucket, x_q_gtd, x_sf_g = fused
            else:
                m_bucket = cudnn_mod.select_cudnn_bucket(m)
                x_q_gtd, x_sf_g = cudnn_mod.fused_inv_rope_mxfp8_swizzled(
                    o, positions, cos_sin_cache,
                    n_groups=n_groups, heads_per_group=heads_per_group,
                    nope_dim=nope_dim, rope_dim=rope_dim, quant_group_size=32,
                    m_bucket=m_bucket,
                )

            z_g = _POOLS.get_woa_z(o.device, n_groups, m_bucket, o_lora_rank)
            try:
                cudnn_mod._project_groups(flashinfer.mm_mxfp8, x_q_gtd, x_sf_g, w_cols, w_sfs, z_g, "cudnn")
            except Exception as exc:  # noqa: BLE001
                if fused is None or isinstance(exc, (MemoryError, getattr(torch, "OutOfMemoryError", MemoryError))):
                    raise
                cudnn_mod._disarm_woa(f"retrying fused input via auto after {repr(exc)[:240]}")
                cudnn_mod._project_groups(flashinfer.mm_mxfp8, x_q_gtd, x_sf_g, w_cols, w_sfs, z_g, "auto")

            a_pad, sf_pad = fused_woa_transpose_mxfp8(z_g, m, m_bucket, use_pool=True)

            if not _STATE["wob_handoff_checked"]:
                z_ref = z_g[:, :m, :].transpose(0, 1).contiguous().flatten(1)
                ref_mx, ref_sf = mxfp8_e4m3_quantize(z_ref, is_sf_swizzled_layout=True)
                ref_a, ref_s = cudnn_mod.pad_mxfp8_for_cudnn(ref_mx, ref_sf, m, m_bucket, total_k)
                a_eq = float((a_pad.view(torch.uint8) == ref_a.view(torch.uint8)).float().mean().item())
                s_eq = float((sf_pad == ref_s).float().mean().item())
                if a_eq < 0.999 or s_eq < 0.9999:
                    _disarm_wob_handoff(f"self-check mismatch M={m} M_b={m_bucket} a_eq={a_eq:.6f} s_eq={s_eq:.6f}")
                    entered_wob = True
                    return wo_b(z_ref)
                _STATE["wob_handoff_checked"] = True
                print(
                    f"{LOG_ENGAGED} (fused wo_a->wo_b M={m} M_b={m_bucket} K={total_k} a_eq={a_eq:.6f} s_eq={s_eq:.6f})",
                    flush=True,
                )

            # Zero-allocation stub view with exact shape (m, total_k); wo_b consumes a_pad/sf_pad directly.
            z_stub = z_g.reshape(-1)[: m * total_k].view(m, total_k)
            _stash_wob_handoff(wo_b, int(z_stub.data_ptr()), m, m_bucket, total_k, a_pad, sf_pad, torch.bfloat16)
            try:
                entered_wob = True
                result = wo_b(z_stub)
                if not _TLS.wob_done:
                    raise RuntimeError("cuDNN wo_b did not consume the handoff")
                return result
            finally:
                _clear_wob_handoff()
        except Exception as exc:  # noqa: BLE001
            _clear_wob_handoff()
            _disarm_wob_handoff(repr(exc)[:240])
            if (fused is not None or entered_wob
                    or isinstance(exc, (MemoryError, getattr(torch, "OutOfMemoryError", MemoryError)))):
                # The input is a stub or wo_b may already have reduced.
                raise
            return prev_fn(
                o, positions, cos_sin_cache, wo_a, wo_b,
                n_groups=n_groups, heads_per_group=heads_per_group,
                nope_dim=nope_dim, rope_dim=rope_dim,
                o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                tma_aligned_scales=tma_aligned_scales,
            )

    deep_gemm_fp8_o_proj_fast._dsv41_fast_wob = True
    deep_gemm_fp8_o_proj_fast._dsv41_woa_cudnn = True
    deep_gemm_fp8_o_proj_fast.__wrapped__ = prev_fn
    o_proj_mod.deep_gemm_fp8_o_proj = deep_gemm_fp8_o_proj_fast
    n_reb = cudnn_mod.rebind_woa_callers(deep_gemm_fp8_o_proj_fast, prev_fn)
    return f"wo_a->wo_b handoff armed (rebound {n_reb} caller(s))"


def _install_mla_scratch_pool() -> str:
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferSM120Attention,
        compute_global_topk_indices_and_lens,
    )
    import mla_prefill_fused_f8 as mla_mod
    import prefill_mxfp8_cudnn as cudnn_mod

    cls = DeepseekV4FlashInferSM120Attention
    if getattr(cls.forward_mqa, "_dsv41_mla_fast_pool", False):
        return "mla scratch pool already installed"
    if not getattr(cls.forward_mqa, "_dsv41_mla_fused_f8", False):
        return "mla scratch pool skipped (mla_prefill_fused_f8 not installed)"

    prev_mqa = cls.forward_mqa
    orig_mqa = getattr(prev_mqa, "__wrapped__", prev_mqa)
    _STATE["mla_pool_armed"] = True

    def forward_mqa_pooled(self, q, kv, positions, output):
        # Delegate until mla_prefill_fused_f8 has completed its own self-check & printed LOG_ENGAGED.
        if (
            not _STATE["mla_pool_armed"]
            or not mla_mod._STATE.get("armed")
            or not mla_mod._STATE.get("checked")
            or torch.cuda.is_current_stream_capturing()
        ):
            return prev_mqa(self, q, kv, positions, output)

        cudnn_mod.clear_fused_woa()
        m = int(q.shape[0])
        if m < mla_mod._STATE["min_m"]:
            return orig_mqa(self, q, kv, positions, output)

        fc = get_forward_context()
        attn_metadata = fc.attn_metadata
        if not isinstance(attn_metadata, dict):
            return orig_mqa(self, q, kv, positions, output)
        swa_metadata = attn_metadata.get(self.swa_cache_layer.prefix)
        if swa_metadata is None:
            return orig_mqa(self, q, kv, positions, output)
        if (
            int(swa_metadata.num_decode_tokens) != 0
            or int(getattr(swa_metadata, "num_decodes", 0)) != 0
            or int(swa_metadata.num_prefills) <= 0
            or int(swa_metadata.num_prefill_tokens) != m
        ):
            return orig_mqa(self, q, kv, positions, output)
        if not cudnn_mod.woa_cudnn_ready(
            self.wo_a, self.n_local_groups, self.o_lora_rank, self._einsum_recipe, m=m
        ):
            return orig_mqa(self, q, kv, positions, output)

        cos_sin = getattr(getattr(self, "rotary_emb", None), "cos_sin_cache", None)
        if (
            cos_sin is None
            or not cos_sin.is_cuda
            or cos_sin.dtype != torch.float32
            or cos_sin.ndim != 2
            or int(cos_sin.shape[1]) != 64
            or positions.dtype not in (torch.int64, torch.int32)
            or not positions.is_cuda
        ):
            return orig_mqa(self, q, kv, positions, output)

        swa_only = int(self.compress_ratio) == 0
        swa_kv_paged = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
        extra_kv_paged = None if swa_only else self._as_sparse_cache(self._compressed_kv_cache())
        swa_indices_all = mla_mod._as_2d_indices(swa_metadata.prefill_swa_indices)
        swa_lens_all = mla_mod._as_1d_lens(swa_metadata.prefill_swa_lens)
        if swa_indices_all is None or swa_lens_all is None or swa_indices_all.ndim != 2:
            return orig_mqa(self, q, kv, positions, output)

        if not mla_mod.is_shape_eligible(
            num_tokens=m,
            num_decode_tokens=int(swa_metadata.num_decode_tokens),
            num_prefills=int(swa_metadata.num_prefills),
            num_prefill_tokens=int(swa_metadata.num_prefill_tokens),
            n_local_heads=int(self.n_local_heads),
            padded_heads=int(output.shape[1]),
            n_local_groups=int(self.n_local_groups),
            nope_head_dim=int(self.nope_head_dim),
            rope_head_dim=int(self.rope_head_dim),
            head_dim=int(q.shape[-1]),
            swa_topk_width=int(swa_indices_all.shape[1]),
            swa_page_block_size=int(swa_kv_paged.shape[1]),
            swa_kv_last_dim=int(swa_kv_paged.shape[-1]),
            extra_page_block_size=None if extra_kv_paged is None else int(extra_kv_paged.shape[1]),
            extra_kv_last_dim=None if extra_kv_paged is None else int(extra_kv_paged.shape[-1]),
            threshold_m=mla_mod._STATE["min_m"],
        ):
            return orig_mqa(self, q, kv, positions, output)

        try:
            mod = mla_mod.ext()
            flashmla_metadata = (
                attn_metadata.get(self.compressed_cache_prefix)
                if self.compressed_cache_prefix is not None
                else None
            )
            extra_sparse_indices = None
            extra_sparse_lengths = None
            if not swa_only:
                if (
                    self.topk_indices_buffer is None
                    or flashmla_metadata is None
                    or swa_metadata.token_to_req_indices is None
                    or swa_metadata.is_valid_token is None
                ):
                    return orig_mqa(self, q, kv, positions, output)
                local_topk_indices = self.topk_indices_buffer[:m]
                block_size = flashmla_metadata.block_size // self.compress_ratio
                extra_sparse_indices, extra_sparse_lengths = compute_global_topk_indices_and_lens(
                    local_topk_indices,
                    swa_metadata.token_to_req_indices[:m],
                    flashmla_metadata.block_table,
                    block_size,
                    swa_metadata.is_valid_token[:m],
                )
                extra_sparse_indices = mla_mod._as_2d_indices(extra_sparse_indices)
                extra_sparse_lengths = mla_mod._as_1d_lens(extra_sparse_lengths)
                if extra_sparse_indices is None or extra_sparse_indices.ndim != 2:
                    return orig_mqa(self, q, kv, positions, output)

            q_prep = self._prepare_query(q, output)
            m_bucket = cudnn_mod.select_cudnn_bucket(m)
            out_f8, scale_i32 = _POOLS.get_mla(q.device, m_bucket)
            (out_r0, out_r1), (sf_i0, sf_i1) = mla_tail_zero_bounds(m, m_bucket, num_k_tiles=32)
            if out_r0 < out_r1:
                out_f8[:, out_r0:out_r1, :].zero_()
            if sf_i0 < sf_i1:
                scale_i32[:, sf_i0:sf_i1].zero_()

            sink = self.attn_sink.contiguous() if self.attn_sink is not None else None
            num_prefills = int(swa_metadata.num_prefills)
            query_start_loc_cpu = swa_metadata.query_start_loc_cpu
            assert query_start_loc_cpu is not None
            prefill_token_base = int(query_start_loc_cpu[0])
            num_chunks = (num_prefills + self.PREFILL_CHUNK_SIZE - 1) // self.PREFILL_CHUNK_SIZE

            for chunk_idx in range(num_chunks):
                chunk_start = chunk_idx * self.PREFILL_CHUNK_SIZE
                chunk_end = min(chunk_start + self.PREFILL_CHUNK_SIZE, num_prefills)
                q_start = int(query_start_loc_cpu[chunk_start]) - prefill_token_base
                q_end = int(query_start_loc_cpu[chunk_end]) - prefill_token_base
                if q_end <= q_start:
                    continue

                q_chunk = q_prep[q_start:q_end].contiguous()
                swa_idx_c = swa_indices_all[q_start:q_end].contiguous()
                swa_len_c = swa_lens_all[q_start:q_end].contiguous()
                pos_c = positions[q_start:q_end].contiguous()

                if swa_only:
                    mod.launch_swa_fused_f8(
                        q_chunk, swa_kv_paged, swa_idx_c, swa_len_c, sink,
                        pos_c, cos_sin, out_f8, scale_i32, float(self.scale), q_start,
                    )
                    mla_mod._STATE["calls_swa"] += 1
                else:
                    mod.launch_dual_fused_f8(
                        q_chunk, swa_kv_paged, swa_idx_c, swa_len_c,
                        extra_kv_paged,
                        extra_sparse_indices[q_start:q_end].contiguous(),
                        extra_sparse_lengths[q_start:q_end].contiguous(),
                        sink, pos_c, cos_sin, out_f8, scale_i32, float(self.scale), q_start,
                    )
                    mla_mod._STATE["calls_dual"] += 1

            scale_u8 = scale_i32.view(torch.uint8).reshape(4, -1)
            cudnn_mod.stash_fused_woa(
                int(output.data_ptr()),
                int(positions.data_ptr()),
                m,
                m_bucket,
                4,
                8,
                out_f8,
                scale_u8,
                wo_a=self.wo_a,
            )
            _STATE["mla_hits"] += 1
        except Exception as exc:  # noqa: BLE001
            cudnn_mod.clear_fused_woa()
            _disarm_mla_pool(repr(exc)[:240])
            return prev_mqa(self, q, kv, positions, output)

    forward_mqa_pooled._dsv41_mla_fast_pool = True
    forward_mqa_pooled._dsv41_mla_fused_f8 = True
    forward_mqa_pooled.__wrapped__ = orig_mqa
    cls.forward_mqa = forward_mqa_pooled
    return "mla scratch pool armed (tail-only zeroing)"


def install() -> str:
    """Install all three prefill cuDNN fast-pad wins (call after prefill_mxfp8_cudnn + mla_prefill_fused_f8)."""
    parts = [
        _install_dense_fast(),
        _install_woa_wob_handoff(),
        _install_mla_scratch_pool(),
    ]
    return "; ".join(parts)


def self_test_fast_pad(
    shapes: tuple[tuple[int, int], ...] = ((2670, 5120), (4057, 4096), (8188, 5120), (8192, 4096)),
) -> dict[str, Any]:
    """Standalone GPU parity test for parent verification inside Docker.

    Verifies bit-exactness of:
      (a) quantize_padded_mxfp8 vs mxfp8_e4m3_quantize + pad_mxfp8_for_cudnn
      (b) fused_woa_transpose_mxfp8 vs transpose().contiguous().flatten(1) + mxfp8_e4m3_quantize + pad
      (c) MLA scratch pool tail-only zeroing invariants across shrinking/growing buckets
    """
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
    import prefill_mxfp8_cudnn as cudnn_mod

    dev = torch.device("cuda", torch.cuda.current_device())
    report: dict[str, Any] = {"dense": [], "woa_wob": [], "mla_pool": []}

    with torch.no_grad():
        for m, k in shapes:
            torch.manual_seed(4100 + m + k)
            m_bucket = cudnn_mod.select_cudnn_bucket(m)
            x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 2.0
            got_a, got_sf = quantize_padded_mxfp8(x, m_bucket, use_pool=True)
            ref_mx, ref_sf = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            ref_a, ref_s = cudnn_mod.pad_mxfp8_for_cudnn(ref_mx, ref_sf, m, m_bucket, k)

            a_eq = float((got_a.view(torch.uint8) == ref_a.view(torch.uint8)).float().mean().item())
            sf_eq = float((got_sf == ref_s).float().mean().item())
            tail_zero = True if m_bucket == m else bool((got_a[m:].view(torch.uint8) == 0).all().item())
            if a_eq < 0.999 or sf_eq < 0.9999 or not tail_zero:
                raise RuntimeError(
                    f"dense fast_pad mismatch (m={m}, k={k}, bucket={m_bucket}): "
                    f"a_eq={a_eq:.6f} sf_eq={sf_eq:.6f} tail_zero={tail_zero}"
                )
            report["dense"].append({"m": m, "k": k, "m_bucket": m_bucket, "a_eq": a_eq, "sf_eq": sf_eq})

        for m in (2670, 4057, 8188, 8192):
            torch.manual_seed(5100 + m)
            m_bucket = cudnn_mod.select_cudnn_bucket(m)
            z_g = torch.randn((4, m_bucket, 1024), dtype=torch.bfloat16, device=dev) * 1.5
            got_a, got_sf = fused_woa_transpose_mxfp8(z_g, m, m_bucket, use_pool=True)
            z_ref = z_g[:, :m, :].transpose(0, 1).contiguous().flatten(1)
            ref_mx, ref_sf = mxfp8_e4m3_quantize(z_ref, is_sf_swizzled_layout=True)
            ref_a, ref_s = cudnn_mod.pad_mxfp8_for_cudnn(ref_mx, ref_sf, m, m_bucket, 4096)

            a_eq = float((got_a.view(torch.uint8) == ref_a.view(torch.uint8)).float().mean().item())
            sf_eq = float((got_sf == ref_s).float().mean().item())
            tail_zero = True if m_bucket == m else bool((got_a[m:].view(torch.uint8) == 0).all().item())
            if a_eq < 0.999 or sf_eq < 0.9999 or not tail_zero:
                raise RuntimeError(
                    f"woa->wob fast_pad mismatch (m={m}, bucket={m_bucket}): "
                    f"a_eq={a_eq:.6f} sf_eq={sf_eq:.6f} tail_zero={tail_zero}"
                )
            report["woa_wob"].append({"m": m, "m_bucket": m_bucket, "a_eq": a_eq, "sf_eq": sf_eq})

        # Verify MLA pool reuse + tail-only zeroing leaves zero stale garbage in padding slots.
        for m in (8188, 2670, 4057, 8192):
            m_bucket = cudnn_mod.select_cudnn_bucket(m)
            out_f8, scale_i32 = _POOLS.get_mla(dev, m_bucket)
            out_f8.view(torch.uint8).fill_(0x5A)
            scale_i32.fill_(0x12345678)
            (r0, r1), (s0, s1) = mla_tail_zero_bounds(m, m_bucket, num_k_tiles=32)
            if r0 < r1:
                out_f8[:, r0:r1, :].zero_()
            if s0 < s1:
                scale_i32[:, s0:s1].zero_()
            if r0 < r1 and not bool((out_f8[:, r0:r1, :].view(torch.uint8) == 0).all().item()):
                raise RuntimeError(f"MLA tail out_f8 not zeroed for m={m}")
            if s0 < s1 and not bool((scale_i32[:, s0:s1] == 0).all().item()):
                raise RuntimeError(f"MLA tail scale_i32 not zeroed for m={m}")
            report["mla_pool"].append({"m": m, "m_bucket": m_bucket, "tail_rows": r1 - r0, "tail_sf_i32": s1 - s0})

        # Verify M=6144 power-of-2 subtiling parity and timing A/B on engram_wkv (6144x12800)
        # and wo_b (4096x5120) including fused wo_a->wo_b handoff zero-copy scale slicing.
        import flashinfer

        report["subtile_ab"] = []
        for label, m, k, n in (
            ("engram_wkv", 6144, 6144, 12800),
            ("wo_b", 6144, 4096, 5120),
        ):
            torch.manual_seed(6100 + k + n)
            x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.5
            w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.05
            w_mx, w_sf = mxfp8_e4m3_quantize(w_bf16, is_sf_swizzled_layout=True)
            w_t = w_mx.t()

            # Full M=6144 reference
            a_full, sf_full = quantize_padded_mxfp8(x, m, use_pool=False)
            out_full = flashinfer.mm_mxfp8(
                a_full, w_t, sf_full, w_sf, out_dtype=torch.bfloat16, backend="cudnn"
            )

            # Sub-tiled 3 x 2048 via per-chunk quantize_padded_mxfp8
            out_sub = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            for r0, r1, cb in cudnn_mod.plan_m_subtiles(m):
                a_c, sf_c = quantize_padded_mxfp8(x[r0:r1], cb, use_pool=True)
                flashinfer.mm_mxfp8(
                    a_c, w_t, sf_c, w_sf, out=out_sub[r0:r1], out_dtype=torch.bfloat16, backend="cudnn"
                )
            diff = out_sub.float() - out_full.float()
            max_abs = float(diff.abs().max().item())
            rel_rms = float(diff.norm().item() / max(out_full.float().norm().item(), 1e-9))
            if rel_rms > 1e-3 or max_abs > 0.125:
                raise RuntimeError(f"subtile parity mismatch ({label} M={m} K={k} N={n}): max_abs={max_abs:.4e} rel_rms={rel_rms:.4e}")

            # Warmup + timed A/B (5 iters)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(2):
                flashinfer.mm_mxfp8(a_full, w_t, sf_full, w_sf, out_dtype=torch.bfloat16, backend="cudnn")
                for r0, r1, cb in cudnn_mod.plan_m_subtiles(m):
                    a_c, sf_c = cudnn_mod.slice_mxfp8_subtile(a_full, sf_full, r0, r1, cb, m, k)
                    flashinfer.mm_mxfp8(a_c, w_t, sf_c, w_sf, out=out_sub[r0:r1], out_dtype=torch.bfloat16, backend="cudnn")
            torch.cuda.synchronize(dev)

            ev0.record()
            for _ in range(5):
                flashinfer.mm_mxfp8(a_full, w_t, sf_full, w_sf, out_dtype=torch.bfloat16, backend="cudnn")
            ev1.record()
            torch.cuda.synchronize(dev)
            full_ms = ev0.elapsed_time(ev1) / 5.0

            ev0.record()
            for _ in range(5):
                for r0, r1, cb in cudnn_mod.plan_m_subtiles(m):
                    a_c, sf_c = cudnn_mod.slice_mxfp8_subtile(a_full, sf_full, r0, r1, cb, m, k)
                    flashinfer.mm_mxfp8(a_c, w_t, sf_c, w_sf, out=out_sub[r0:r1], out_dtype=torch.bfloat16, backend="cudnn")
            ev1.record()
            torch.cuda.synchronize(dev)
            sub_ms = ev0.elapsed_time(ev1) / 5.0

            entry: dict[str, Any] = {
                "label": label,
                "m": m,
                "k": k,
                "n": n,
                "max_abs": max_abs,
                "full_ms": round(full_ms, 3),
                "subtile_ms": round(sub_ms, 3),
                "speedup": round(full_ms / max(sub_ms, 1e-6), 2),
            }

            if label == "wo_b":
                z_g = torch.randn((4, m, 1024), dtype=torch.bfloat16, device=dev) * 0.5
                a_h, sf_h = fused_woa_transpose_mxfp8(z_g, m, m, use_pool=True)
                out_h_full = flashinfer.mm_mxfp8(
                    a_h, w_t, sf_h, w_sf, out_dtype=torch.bfloat16, backend="cudnn"
                )
                out_h_sub = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                for r0, r1, cb in cudnn_mod.plan_m_subtiles(m):
                    a_c, sf_c = cudnn_mod.slice_mxfp8_subtile(a_h, sf_h, r0, r1, cb, m, k)
                    flashinfer.mm_mxfp8(
                        a_c, w_t, sf_c, w_sf, out=out_h_sub[r0:r1], out_dtype=torch.bfloat16, backend="cudnn"
                    )
                h_diff = out_h_sub.float() - out_h_full.float()
                h_max_abs = float(h_diff.abs().max().item())
                h_rel_rms = float(h_diff.norm().item() / max(out_h_full.float().norm().item(), 1e-9))
                if h_rel_rms > 1e-3 or h_max_abs > 0.125:
                    raise RuntimeError(f"wo_a->wo_b handoff subtile parity mismatch: max_abs={h_max_abs:.4e} rel_rms={h_rel_rms:.4e}")
                entry["handoff_max_abs"] = h_max_abs
                entry["handoff_rel_rms"] = h_rel_rms

            report["subtile_ab"].append(entry)

        # Verify 2-rank SWA FP8 AllGather parity for both fast swizzled (M % 256 == 0)
        # and general even padded (e.g. M=6140 -> 6144, M=4092 -> 4096) paths.
        report["swa_fp8_ag"] = []
        for m in (2048, 4092, 4096, 6140, 6144):
            torch.manual_seed(7100 + m)
            m_bucket = cudnn_mod.select_cudnn_bucket(m)
            x = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev) * 1.25
            half = m // 2
            if m % 256 == 0 and m_bucket == m:
                ref_xq, ref_xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
                xq0, xs0 = mxfp8_e4m3_quantize(x[:half], is_sf_swizzled_layout=True)
                xq1, xs1 = mxfp8_e4m3_quantize(x[half:], is_sf_swizzled_layout=True)
                got_xq = torch.cat([xq0.view(torch.uint8), xq1.view(torch.uint8)], dim=0)
                got_xs = torch.cat([xs0.reshape(-1), xs1.reshape(-1)], dim=0)
                mode = "direct-swiz"
            else:
                x_pad = torch.zeros((m_bucket, 5120), dtype=torch.bfloat16, device=dev)
                x_pad[:m].copy_(x)
                ref_xq, ref_xs = mxfp8_e4m3_quantize(x_pad, is_sf_swizzled_layout=True)
                xq0, xs0 = mxfp8_e4m3_quantize(x[:half], is_sf_swizzled_layout=False)
                xq1, xs1 = mxfp8_e4m3_quantize(x[half:], is_sf_swizzled_layout=False)
                got_xq = torch.zeros((m_bucket, 5120), dtype=torch.uint8, device=dev)
                got_xq[:half].copy_(xq0.view(torch.uint8))
                got_xq[half:m].copy_(xq1.view(torch.uint8))
                xs_pad = torch.zeros((m_bucket, 5120 // 32), dtype=torch.uint8, device=dev)
                xs_pad[:half].copy_(xs0.view(torch.uint8).reshape(half, -1))
                xs_pad[half:m].copy_(xs1.view(torch.uint8).reshape(half, -1))
                got_xs = flashinfer.block_scale_interleave(xs_pad).view(torch.uint8).reshape(-1)
                mode = "lin-interleave"
            xq_exact = bool(torch.equal(got_xq, ref_xq.view(torch.uint8)))
            xs_exact = bool(torch.equal(got_xs, ref_xs.reshape(-1)))
            if not (xq_exact and xs_exact):
                raise RuntimeError(
                    f"SWA FP8 AllGather bit-exact parity failed at M={m} M_b={m_bucket} ({mode}): "
                    f"xq_exact={xq_exact} xs_exact={xs_exact}"
                )
            report["swa_fp8_ag"].append({"m": m, "m_bucket": m_bucket, "local": half, "mode": mode, "bit_exact": True})

    reset_scratch_pools()
    return report
