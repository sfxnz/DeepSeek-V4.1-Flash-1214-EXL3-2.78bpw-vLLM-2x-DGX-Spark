#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Blackwell sm_121a dense MXFP6 (E2M3) and draft MXFP4 (E2M1) decode GEMV.

Credits and attributions:
- Architecture, prebuild/JIT extension lifecycle, and hook conventions adapted
  from this repository's docker/patch/dense_gemv.py, lmhead_mxfp8.py, and
  prefill_mxfp8_cudnn.py (MIT).
- FlashInfer mm_mxfp8 and mxfp8_e4m3_quantize / F8_128x4 scale swizzle from
  flashinfer-ai/flashinfer (Apache-2.0) and vLLM (Apache-2.0).

Overview:
- Packs row-major MXFP8 (or BF16) dense weights into a single contiguous
  lane-aligned kblock-major tile buffer w_tile:
  - MXFP6 E2M3 (6.25 bpw = 0.758x MXFP8 DRAM bytes, 400 B per 16x32 kblock):
    [N/16, K/KC, (KC/32)*400] uint8, streamed via one sequential cp.async16
    loop per tile-span and read via 3 conflict-free LDS.32 + 1 LDS.U8 into
    sm_121a hardware block-scaled MMA (e2m3 x e4m3, ue8m0).
  - MXFP4 E2M1 (4.25 bpw = 0.515x MXFP8 DRAM bytes, 272 B per 16x32 kblock):
    [N/16, K/KC, (KC/32)*272] uint8, read via 2 conflict-free LDS.32 + 1 LDS.U8
    into sm_121a hardware block-scaled MMA (e2m1 x e4m3, ue8m0).
- Provides a fused GPU lossless unpack kernel back into a shared pre-allocated
  MXFP8 (+ optional F8_128x4 swizzled scale) workspace for large-M cuDNN
  prefill / b12x fallback, enabling DSV41_DENSE_MXFP6_FREE_FP8=1 to free the
  original MXFP8 weight buffers after load (~0.95 GiB/rank UMA savings).

Top-level imports are stdlib only so CPU unit tests and engagement_audit.py
can inspect this module without PyTorch or CUDA.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import math
import os
import struct
import sys
import threading
from pathlib import Path

ENV_FLAG = "DSV41_DENSE_MXFP6"
ENV_SHAPES = "DSV41_DENSE_MXFP6_SHAPES"
ENV_DRAFT_MXFP4 = "DSV41_DRAFT_MXFP4"
ENV_FREE_FP8 = "DSV41_DENSE_MXFP6_FREE_FP8"
ENV_TRANSIENT_LM_UNPACK = "DSV41_TRANSIENT_LM_UNPACK"
ENV_COMPACT_UMA = "DSV41_COMPACT_UMA"
COMPACT_ALLOCATOR = "expandable_segments:True,large_segment_size_mb:12"

PREBUILT_ROOT = Path("/opt/dsv41-dense-gemv-mxfp6")
MODULE_PREFIX = "dsv41_dense_gemv_mxfp6_"
MAX_M = 24
PDL = True

KB_BYTES_MX6 = 400  # 128B lo_r0 + 128B lo_r8 + 128B hi4 + 16B sc
KB_BYTES_MX4 = 272  # 128B fp4_r0 + 128B fp4_r8 + 16B sc

# Boot-log markers for tools/engagement_audit.py.
LOG_ENGAGED = "dense MXFP6 GEMV armed"
LOG_DISARMED = ("; MXFP6 fallback stays", "dense MXFP6 GEMV disarmed")
LOG_ENGAGED_DRAFT_MXFP4 = "draft MXFP4 GEMV armed"
LOG_TRANSIENT_LM_ARMED = "transient MXFP6 lm_head unpack armed"
LOG_TRANSIENT_LM_USED = "transient MXFP6 lm_head unpack used"
LOG_WOA_STREAM = "WO_A packing stream "

# (K, N) per rank at TP=2 -> (name, KC, ((max_m, W, S, MR), ...)).
# Every (W, S, KC, MR) tuple matches a compiled entry in dense_gemv_mxfp6.cu kTableMx6.
CONFIGS: dict[tuple[int, int], tuple[str, int, tuple[tuple[int, int, int, int], ...]]] = {
    (5120, 1792): ("qkv_a", 512, ((8, 2, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24))),
    (1280, 16384): ("wq_b", 640, ((8, 2, 2, 8), (16, 2, 2, 16), (24, 2, 2, 24))),
    (4096, 5120): ("wo_b", 512, ((8, 2, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24))),
    (5120, 2304): ("shared_gu", 512, ((8, 3, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24))),
    (1152, 5120): ("shared_dn", 384, ((8, 4, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24))),
    (6144, 12800): ("engram_wkv_tp", 512, ((8, 3, 2, 8), (16, 3, 3, 16), (24, 4, 2, 24))),
    (6144, 25600): ("engram_wkv", 512, ((8, 3, 2, 8), (16, 3, 3, 16), (24, 4, 2, 24))),
    (5120, 64640): ("lm_head", 512, ((8, 4, 2, 8), (16, 3, 3, 16), (24, 4, 2, 24))),
    (1280, 4096): ("indexer.wq_b", 640, ((8, 2, 2, 8), (16, 2, 2, 16), (24, 2, 2, 24))),
    (15360, 5120): ("main_proj", 512, ((8, 3, 2, 8), (16, 3, 3, 16), (24, 4, 2, 24))),
}

# Every (W, S, KC, MR) tuple matches a compiled entry in dense_gemv_mxfp6.cu kTableMx4.
DRAFT_MXFP4_CONFIGS: dict[tuple[int, int], tuple[str, int, tuple[tuple[int, int, int, int], ...]]] = {
    (5120, 1792): ("draft_qkv_a", 512, ((8, 3, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24))),
    (1280, 16384): ("draft_wq_b", 640, ((8, 2, 2, 8), (16, 2, 2, 16), (24, 2, 2, 24))),
    (4096, 5120): ("draft_wo_b", 512, ((8, 3, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24))),
    (5120, 2304): ("draft_shared_gu", 512, ((8, 3, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24))),
    (1152, 5120): ("draft_shared_dn", 384, ((8, 4, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24))),
    (5120, 64640): ("draft_lm_head", 512, ((8, 4, 2, 8), (16, 3, 2, 16), (24, 4, 2, 24))),
    (1280, 4096): ("draft_indexer.wq_b", 640, ((8, 2, 2, 8), (16, 2, 2, 16), (24, 2, 2, 24))),
    (15360, 5120): ("draft_main_proj", 512, ((8, 3, 2, 8), (16, 3, 2, 16), (24, 4, 2, 24))),
}

# Exclude engram_wkv (6144x12800 / 6144x25600) by default so engram_wkv_tp's bitwise
# column-parallel self-check stays engaged (only 2 layers out of 40; saves 150 MiB/rank).
DEFAULT_SHAPES = ",".join(
    f"{k}x{n}" for k, n in CONFIGS if (k, n) not in ((6144, 12800), (6144, 25600))
)
WOA_GROUPS, WOA_D, WOA_K = 4, 1024, 4096
WOA_CONFIG = ("wo_a", 512, ((8, 3, 2, 8), (16, 4, 2, 16), (24, 4, 2, 24)))
WOA_MAX_M = max(b[0] for b in WOA_CONFIG[2])


# ---------------------------------------------------------------------------
# Env parsing & alignment helpers (stdlib only; CPU unit-tested)
# ---------------------------------------------------------------------------

def enabled_from_env(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0").strip() == "1"


def draft_mxfp4_from_env(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_DRAFT_MXFP4, "0") or "0").strip() == "1"


def dense_mxfp4_shapes_from_env(env=None) -> frozenset[tuple[int, int]]:
    """Optional comma-separated KxN shapes (e.g. '5120x2304,1152x5120') to quantize as target MXFP4."""
    env = os.environ if env is None else env
    raw = (env.get("DSV41_DENSE_MXFP4_SHAPES", "") or "").strip()
    if not raw:
        return frozenset()
    out: set[tuple[int, int]] = set()
    for tok in raw.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        k_s, n_s = tok.split("x", 1)
        out.add((int(k_s), int(n_s)))
    return frozenset(out)


def free_fp8_from_env(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FREE_FP8, "0") or "0").strip() == "1"


def shapes_from_env(env=None) -> frozenset:
    """Parse DSV41_DENSE_MXFP6_SHAPES ('KxN,...,wo_a') into {(K, N), 'wo_a'}."""
    env = os.environ if env is None else env
    raw = (env.get(ENV_SHAPES, "") or "").strip() or (DEFAULT_SHAPES + "," + WOA_CONFIG[0])
    out = set()
    for tok in raw.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok == WOA_CONFIG[0]:
            out.add(tok)
            continue
        k, sep, n = tok.partition("x")
        if not sep or not k.isdigit() or not n.isdigit():
            raise ValueError(f"{ENV_SHAPES}: bad entry {tok!r} (want KxN or wo_a)")
        key = (int(k), int(n))
        if key not in CONFIGS:
            raise ValueError(f"{ENV_SHAPES}: {tok} has no tuned config (known: {DEFAULT_SHAPES},wo_a)")
        out.add(key)
    return frozenset(out)


def pick(buckets, m: int):
    """Return (W, S, MR) of the first bucket with max_m >= m, else None."""
    for max_m, w, s, mr in buckets:
        if m <= max_m:
            return w, s, mr
    return None


def tile_bytes_mx6(kc: int) -> int:
    if kc <= 0 or kc % 32 != 0:
        raise ValueError(f"KC={kc} must be a positive multiple of 32")
    return (kc // 32) * KB_BYTES_MX6


def tile_bytes_mx4(kc: int) -> int:
    if kc <= 0 or kc % 32 != 0:
        raise ValueError(f"KC={kc} must be a positive multiple of 32")
    return (kc // 32) * KB_BYTES_MX4


def default_kc_for_shape(n: int, k: int) -> int:
    """Select KC for (N, K): uses CONFIGS when present, else largest compatible KC in {512, 640, 384}."""
    cfg = CONFIGS.get((k, n))
    if cfg is not None:
        return cfg[1]
    for kc in (512, 640, 384):
        if k % kc == 0:
            return kc
    raise ValueError(f"K={k} is not divisible by any supported KC (512, 640, 384)")


def validate_shape_alignment(n: int, k: int, kc: int, groups: int = 1) -> None:
    """Verify all cp.async16 and tile-packed alignment invariants for MXFP6/MXFP4."""
    if groups < 1:
        raise ValueError(f"groups={groups} must be >= 1")
    if n <= 0 or n % (16 * groups) != 0:
        raise ValueError(f"N={n} must be a positive multiple of {16 * groups}")
    if k <= 0 or k % 32 != 0:
        raise ValueError(f"K={k} must be a positive multiple of 32")
    if kc <= 0 or kc % 32 != 0 or k % kc != 0:
        raise ValueError(f"KC={kc} must divide K={k} and be a multiple of 32")


def decode_w_tile_shape(shape: tuple[int, ...], kb_bytes: int) -> tuple[int, int, int]:
    """Decode (N, K, KC_from_shape) from w_tile shape [N/16, nspan, (KC/32)*kb_bytes]."""
    if len(shape) != 3:
        raise ValueError(f"w_tile must be 3D [N/16, nspan, TILE_BYTES], got shape {shape}")
    ntiles, nspan, tbytes = int(shape[0]), int(shape[1]), int(shape[2])
    if ntiles < 1 or nspan < 1 or tbytes < kb_bytes or (tbytes % kb_bytes) != 0:
        raise ValueError(f"invalid w_tile shape {shape} for kb_bytes={kb_bytes}")
    kbs = tbytes // kb_bytes
    return ntiles * 16, nspan * kbs * 32, kbs * 32


# ---------------------------------------------------------------------------
# Pure-Python scalar & tile-packed reference codecs (stdlib only; bit-exact with CUDA)
# ---------------------------------------------------------------------------

_E2M3_TO_E4M3_LUT: tuple[int, ...] = (
    0x00, 0x20, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36,
    0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, 0x3F,
    0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
    0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F,
)

_E2M1_TO_E4M3_LUT: tuple[int, ...] = (
    0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
)

_E2M1_MAGS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _round_ties_to_even(x: float) -> int:
    return int(round(x))


def e2m3_decode_scalar(code: int) -> float:
    """Decode 6-bit E2M3 (s[5] e[4:3] m[2:0], bias=1) to float."""
    c = code & 0x3F
    s = (c >> 5) & 1
    e = (c >> 3) & 3
    m = c & 7
    if e == 0:
        val = m * 0.125
    else:
        val = (1.0 + m * 0.125) * (2.0 ** (e - 1))
    return -val if s else val


def e2m3_encode_scalar(val: float) -> int:
    """Encode float to 6-bit E2M3 with RN ties-to-even (matches CUDA f32_to_e2m3_rn)."""
    if math.isnan(val):
        return 0
    f32_bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    sign = (f32_bits >> 26) & 0x20
    a = min(abs(struct.unpack("<f", struct.pack("<I", f32_bits))[0]), 7.5)
    if a < 1.0:
        code = _round_ties_to_even(a * 8.0)
    elif a < 2.0:
        code = 8 + _round_ties_to_even((a - 1.0) * 8.0)
    elif a < 4.0:
        code = 16 + _round_ties_to_even((a - 2.0) * 4.0)
    else:
        code = 24 + _round_ties_to_even((a - 4.0) * 2.0)
    return sign | (code & 0x1F)


def e2m1_decode_scalar(code: int) -> float:
    """Decode 4-bit E2M1 (s[3] e[2:1] m[0], bias=1) to float."""
    c = code & 0xF
    val = _E2M1_MAGS[c & 7]
    return -val if (c & 8) else val


def e2m1_encode_scalar(val: float) -> int:
    """Encode float to 4-bit E2M1 with RN ties-to-even (matches CUDA f32_to_e2m1_rn)."""
    if math.isnan(val):
        return 0
    f32_bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    sign = (f32_bits >> 28) & 0x8
    a = abs(struct.unpack("<f", struct.pack("<I", f32_bits))[0])
    if a <= 0.25:
        code = 0
    elif a < 0.75:
        code = 1
    elif a <= 1.25:
        code = 2
    elif a < 1.75:
        code = 3
    elif a <= 2.5:
        code = 4
    elif a < 3.5:
        code = 5
    elif a <= 5.0:
        code = 6
    else:
        code = 7
    return sign | code


def e4m3fn_decode_scalar(byte: int) -> float:
    """Decode 8-bit IEEE FP8 E4M3FN byte to float (0x7F/0xFF -> 0.0)."""
    b = byte & 0xFF
    s = (b >> 7) & 1
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 15 and m == 7:
        return 0.0
    if e == 0:
        val = m * (2.0 ** -9)
    else:
        val = (1.0 + m * 0.125) * (2.0 ** (e - 7))
    return -val if s else val


def e2m3_to_e4m3fn_byte(code: int) -> int:
    """Lossless map from 6-bit E2M3 code to 8-bit E4M3FN byte."""
    c = code & 0x3F
    return ((c & 0x20) << 2) | _E2M3_TO_E4M3_LUT[c & 0x1F]


def e2m1_to_e4m3fn_byte(code: int) -> int:
    """Lossless map from 4-bit E2M1 code to 8-bit E4M3FN byte."""
    c = code & 0xF
    return ((c & 0x8) << 4) | _E2M1_TO_E4M3_LUT[c & 0x7]


def float_to_ue8m0_scalar(val: float) -> int:
    """Match FlashInfer float_to_ue8m0_fast PTX rule exactly."""
    if val <= 0.0 or math.isnan(val):
        return 0
    if math.isinf(val):
        return 254
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    exp_biased = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    bump = 1 if mantissa != 0 else 0
    if exp_biased == 0 and mantissa <= 0x400000:
        bump = 0
    return min(254, exp_biased + bump)


def pack_mxfp6_tile_py(codes_2d: list[list[int]], sc_2d: list[list[int]], n: int, k: int) -> bytes:
    """Pack [N][K] 6-bit E2M3 codes + [N][K//32] UE8M0 scales into lane-aligned w_tile bytes."""
    if n <= 0 or n % 16 != 0 or k <= 0 or k % 32 != 0:
        raise ValueError(f"bad shape N={n}, K={k}")
    kb_total = k // 32
    ntiles = n // 16
    buf = bytearray(ntiles * kb_total * KB_BYTES_MX6)
    for tile in range(ntiles):
        for kb in range(kb_total):
            base = (tile * kb_total + kb) * KB_BYTES_MX6
            k0 = kb * 32
            for tid in range(32):
                r = tid >> 2
                q = tid & 3
                row0 = tile * 16 + r
                row8 = row0 + 8
                c0 = codes_2d[row0]
                c8 = codes_2d[row8]

                def pack_lo16(row_codes, off: int) -> int:
                    b0 = (row_codes[off + 0] & 0xF) | ((row_codes[off + 1] & 0xF) << 4)
                    b1 = (row_codes[off + 2] & 0xF) | ((row_codes[off + 3] & 0xF) << 4)
                    return b0 | (b1 << 8)

                def pack_hi8(row_codes, off: int) -> int:
                    return (
                        ((row_codes[off + 0] >> 4) & 3)
                        | (((row_codes[off + 1] >> 4) & 3) << 2)
                        | (((row_codes[off + 2] >> 4) & 3) << 4)
                        | (((row_codes[off + 3] >> 4) & 3) << 6)
                    )

                lo0 = pack_lo16(c0, k0 + 4 * q) | (pack_lo16(c0, k0 + 16 + 4 * q) << 16)
                lo8 = pack_lo16(c8, k0 + 4 * q) | (pack_lo16(c8, k0 + 16 + 4 * q) << 16)
                hi4 = (
                    pack_hi8(c0, k0 + 4 * q)
                    | (pack_hi8(c8, k0 + 4 * q) << 8)
                    | (pack_hi8(c0, k0 + 16 + 4 * q) << 16)
                    | (pack_hi8(c8, k0 + 16 + 4 * q) << 24)
                )
                struct.pack_into("<I", buf, base + tid * 4, lo0)
                struct.pack_into("<I", buf, base + 128 + tid * 4, lo8)
                struct.pack_into("<I", buf, base + 256 + tid * 4, hi4)
            for row_in_tile in range(16):
                buf[base + 384 + row_in_tile] = sc_2d[tile * 16 + row_in_tile][kb] & 0xFF
    return bytes(buf)


def unpack_mxfp6_tile_py(w_tile: bytes, n: int, k: int) -> tuple[list[list[int]], list[list[int]]]:
    """Unpack lane-aligned MXFP6 w_tile bytes back to ([N][K] E2M3 codes, [N][K//32] UE8M0 scales)."""
    kb_total = k // 32
    ntiles = n // 16
    if len(w_tile) != ntiles * kb_total * KB_BYTES_MX6:
        raise ValueError(f"w_tile len {len(w_tile)} != {ntiles * kb_total * KB_BYTES_MX6}")
    codes_2d = [[0] * k for _ in range(n)]
    sc_2d = [[0] * kb_total for _ in range(n)]
    for tile in range(ntiles):
        for kb in range(kb_total):
            base = (tile * kb_total + kb) * KB_BYTES_MX6
            k0 = kb * 32
            for tid in range(32):
                r = tid >> 2
                q = tid & 3
                row0 = tile * 16 + r
                row8 = row0 + 8
                lo0 = struct.unpack_from("<I", w_tile, base + tid * 4)[0]
                lo8 = struct.unpack_from("<I", w_tile, base + 128 + tid * 4)[0]
                hi4 = struct.unpack_from("<I", w_tile, base + 256 + tid * 4)[0]

                def dec4(lo16: int, hi8: int) -> tuple[int, int, int, int]:
                    return (
                        (lo16 & 0xF) | ((hi8 & 3) << 4),
                        ((lo16 >> 4) & 0xF) | (((hi8 >> 2) & 3) << 4),
                        ((lo16 >> 8) & 0xF) | (((hi8 >> 4) & 3) << 4),
                        ((lo16 >> 12) & 0xF) | (((hi8 >> 6) & 3) << 4),
                    )

                codes_2d[row0][k0 + 4 * q : k0 + 4 * q + 4] = list(dec4(lo0 & 0xFFFF, hi4 & 0xFF))
                codes_2d[row0][k0 + 16 + 4 * q : k0 + 16 + 4 * q + 4] = list(dec4(lo0 >> 16, (hi4 >> 16) & 0xFF))
                codes_2d[row8][k0 + 4 * q : k0 + 4 * q + 4] = list(dec4(lo8 & 0xFFFF, (hi4 >> 8) & 0xFF))
                codes_2d[row8][k0 + 16 + 4 * q : k0 + 16 + 4 * q + 4] = list(dec4(lo8 >> 16, hi4 >> 24))
            for row_in_tile in range(16):
                sc_2d[tile * 16 + row_in_tile][kb] = w_tile[base + 384 + row_in_tile]
    return codes_2d, sc_2d


def pack_mxfp4_tile_py(codes_2d: list[list[int]], sc_2d: list[list[int]], n: int, k: int) -> bytes:
    """Pack [N][K] 4-bit E2M1 codes + [N][K//32] UE8M0 scales into lane-aligned w_tile bytes."""
    if n <= 0 or n % 16 != 0 or k <= 0 or k % 32 != 0:
        raise ValueError(f"bad shape N={n}, K={k}")
    kb_total = k // 32
    ntiles = n // 16
    buf = bytearray(ntiles * kb_total * KB_BYTES_MX4)
    for tile in range(ntiles):
        for kb in range(kb_total):
            base = (tile * kb_total + kb) * KB_BYTES_MX4
            k0 = kb * 32
            for tid in range(32):
                r = tid >> 2
                q = tid & 3
                row0 = tile * 16 + r
                row8 = row0 + 8
                c0 = codes_2d[row0]
                c8 = codes_2d[row8]

                def pack_fp4_16(row_codes, off: int) -> int:
                    b0 = (row_codes[off + 0] & 0xF) | ((row_codes[off + 1] & 0xF) << 4)
                    b1 = (row_codes[off + 2] & 0xF) | ((row_codes[off + 3] & 0xF) << 4)
                    return b0 | (b1 << 8)

                w0 = pack_fp4_16(c0, k0 + 4 * q) | (pack_fp4_16(c0, k0 + 16 + 4 * q) << 16)
                w8 = pack_fp4_16(c8, k0 + 4 * q) | (pack_fp4_16(c8, k0 + 16 + 4 * q) << 16)
                struct.pack_into("<I", buf, base + tid * 4, w0)
                struct.pack_into("<I", buf, base + 128 + tid * 4, w8)
            for row_in_tile in range(16):
                buf[base + 256 + row_in_tile] = sc_2d[tile * 16 + row_in_tile][kb] & 0xFF
    return bytes(buf)


def unpack_mxfp4_tile_py(w_tile: bytes, n: int, k: int) -> tuple[list[list[int]], list[list[int]]]:
    """Unpack lane-aligned MXFP4 w_tile bytes back to ([N][K] E2M1 codes, [N][K//32] UE8M0 scales)."""
    kb_total = k // 32
    ntiles = n // 16
    if len(w_tile) != ntiles * kb_total * KB_BYTES_MX4:
        raise ValueError(f"w_tile len {len(w_tile)} != {ntiles * kb_total * KB_BYTES_MX4}")
    codes_2d = [[0] * k for _ in range(n)]
    sc_2d = [[0] * kb_total for _ in range(n)]
    for tile in range(ntiles):
        for kb in range(kb_total):
            base = (tile * kb_total + kb) * KB_BYTES_MX4
            k0 = kb * 32
            for tid in range(32):
                r = tid >> 2
                q = tid & 3
                row0 = tile * 16 + r
                row8 = row0 + 8
                w0 = struct.unpack_from("<I", w_tile, base + tid * 4)[0]
                w8 = struct.unpack_from("<I", w_tile, base + 128 + tid * 4)[0]

                def dec4(v16: int) -> list[int]:
                    return [v16 & 0xF, (v16 >> 4) & 0xF, (v16 >> 8) & 0xF, (v16 >> 12) & 0xF]

                codes_2d[row0][k0 + 4 * q : k0 + 4 * q + 4] = dec4(w0 & 0xFFFF)
                codes_2d[row0][k0 + 16 + 4 * q : k0 + 16 + 4 * q + 4] = dec4(w0 >> 16)
                codes_2d[row8][k0 + 4 * q : k0 + 4 * q + 4] = dec4(w8 & 0xFFFF)
                codes_2d[row8][k0 + 16 + 4 * q : k0 + 16 + 4 * q + 4] = dec4(w8 >> 16)
            for row_in_tile in range(16):
                sc_2d[tile * 16 + row_in_tile][kb] = w_tile[base + 256 + row_in_tile]
    return codes_2d, sc_2d


def swz_offset_py(row: int, kb: int, nkt: int) -> int:
    """Exact 128x4-swizzled UE8M0 scale byte offset (matches CUDA swz_offset)."""
    return ((row >> 7) * nkt + (kb >> 2)) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (kb & 3)


# ---------------------------------------------------------------------------
# CUDA extension build / load (matches dense_gemv.py convention)
# ---------------------------------------------------------------------------

_KERNEL_SRC = Path(__file__).resolve().with_name("dense_gemv_mxfp6.cu")
_ext_lock = threading.Lock()
_ext_mod = None
_ext_err: str | None = None
_shape_state: dict[tuple[int, int], str] = {}


def _rank() -> str:
    try:
        import torch.distributed as dist

        return str(dist.get_rank()) if dist.is_initialized() else "?"
    except Exception:  # noqa: BLE001
        return "?"


def _log(msg: str) -> None:
    print(f"[dense-gemv-mxfp6] rank{_rank()} {msg}", flush=True)


def source_tag() -> str:
    return hashlib.sha1(_KERNEL_SRC.read_bytes()).hexdigest()[:12]


def _load_prebuilt(tag: str, prebuilt_root: Path = PREBUILT_ROOT):
    name = MODULE_PREFIX + tag
    for so in sorted((prebuilt_root / tag).glob(f"{name}*.so")):
        loader = importlib.machinery.ExtensionFileLoader(name, str(so))
        spec = importlib.util.spec_from_file_location(name, str(so), loader=loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    return None


def build(build_dir: Path, name: str, arch: str = "121a", verbose: bool = False):
    """Compile dense_gemv_mxfp6.cu into build_dir (torch.utils.cpp_extension)."""
    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(_KERNEL_SRC)],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        verbose=verbose,
    )


def _ext():
    """Load prebuilt extension or JIT-compile once per process; raises on failure."""
    global _ext_mod, _ext_err
    with _ext_lock:
        if _ext_mod is not None:
            return _ext_mod
        if _ext_err is not None:
            raise RuntimeError(_ext_err)
        try:
            import torch  # noqa: F401

            tag = source_tag()
            mod = _load_prebuilt(tag)
            if mod is not None:
                _ext_mod = mod
                return _ext_mod
            jit_root = os.environ.get("DSV41_JIT_CACHE_DIR", "").strip()
            base = (
                Path(jit_root) / f"dense-gemv-mxfp6-{tag}"
                if jit_root
                else Path(f"/tmp/dsv41-dense-gemv-mxfp6-{tag}")
            )
            _ext_mod = build(base, MODULE_PREFIX + tag)
            return _ext_mod
        except Exception as exc:  # noqa: BLE001
            _ext_err = f"kernel build failed: {exc!r}"[:400]
            raise RuntimeError(_ext_err) from exc


# ---------------------------------------------------------------------------
# Standalone GPU Pack / Unpack / GEMV API (single contiguous w_tile tensor)
# ---------------------------------------------------------------------------

def _normalize_scale_u8(w_sc, n: int, k: int) -> tuple:
    """Convert uint8 / float8_e8m0fnu / power-of-two fp32 scales -> (uint8 2D, sc_is_2d_block)."""
    import torch

    kb = k // 32
    fp8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if w_sc.dtype == torch.uint8:
        sc_u8 = w_sc.contiguous()
    elif fp8_e8m0 is not None and w_sc.dtype == fp8_e8m0:
        sc_u8 = w_sc.contiguous().view(torch.uint8)
    elif w_sc.dtype == torch.float32:
        bits = w_sc.contiguous().view(torch.int32)
        sc_u8 = ((bits >> 23) & 0xFF).to(torch.uint8)
    else:
        raise TypeError(f"unsupported w_sc dtype {w_sc.dtype} (want uint8, float8_e8m0fnu, or fp32)")

    if sc_u8.dim() != 2 or int(sc_u8.shape[1]) != kb:
        raise ValueError(f"w_sc shape {tuple(sc_u8.shape)} incompatible with N={n}, K={k}")
    if int(sc_u8.shape[0]) == n:
        return sc_u8, False
    if n % 32 == 0 and int(sc_u8.shape[0]) == n // 32:
        return sc_u8, True
    raise ValueError(f"w_sc rows {sc_u8.shape[0]} must be N={n} or N//32={n // 32}")


def pack_mxfp6(w_f8, w_sc, kc: int | None = None):
    """Pack MXFP8 (w_f8 [N, K], w_sc) -> (w_tile [N/16, K/KC, TILE_BYTES_MX6], meta)."""
    import torch

    w_u8 = w_f8.contiguous().view(torch.uint8)
    n, k = int(w_u8.shape[0]), int(w_u8.shape[1])
    kc = default_kc_for_shape(n, k) if kc is None else int(kc)
    validate_shape_alignment(n, k, kc)
    sc_u8, sc_is_2d = _normalize_scale_u8(w_sc, n, k)

    tbytes = tile_bytes_mx6(kc)
    w_tile = torch.empty((n // 16, k // kc, tbytes), dtype=torch.uint8, device=w_u8.device)
    _ext().pack_mxfp6_from_mxfp8(w_u8, sc_u8, sc_is_2d, w_tile)
    meta = {"n": n, "k": k, "kc": kc, "format": "mxfp6", "kb_bytes": KB_BYTES_MX6, "tile_bytes": tbytes}
    return w_tile, meta


def pack_mxfp6_from_bf16(w_bf16, kc: int | None = None):
    """Pack BF16 [N, K] directly into single contiguous MXFP6 w_tile -> (w_tile, meta)."""
    import torch

    w_c = w_bf16.contiguous()
    if w_c.dtype != torch.bfloat16:
        raise TypeError(f"pack_mxfp6_from_bf16 requires bfloat16, got {w_c.dtype}")
    n, k = int(w_c.shape[0]), int(w_c.shape[1])
    kc = default_kc_for_shape(n, k) if kc is None else int(kc)
    validate_shape_alignment(n, k, kc)

    tbytes = tile_bytes_mx6(kc)
    w_tile = torch.empty((n // 16, k // kc, tbytes), dtype=torch.uint8, device=w_c.device)
    _ext().pack_mxfp6_from_bf16(w_c, w_tile)
    meta = {"n": n, "k": k, "kc": kc, "format": "mxfp6", "kb_bytes": KB_BYTES_MX6, "tile_bytes": tbytes}
    return w_tile, meta


def unpack_to_mxfp8(
    w_tile,
    *,
    out_w=None,
    out_sc=None,
    swizzle_128x4: bool = True,
):
    """Fused lossless GPU unpack MXFP6 w_tile -> (w_f8 [N, K], w_sc linear or F8_128x4)."""
    import torch

    n, k, _ = decode_w_tile_shape(tuple(w_tile.shape), KB_BYTES_MX6)
    kb = k // 32
    dev = w_tile.device

    if out_w is None:
        out_w = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=dev)
    w_f8_view = out_w.view(torch.float8_e4m3fn)

    if swizzle_128x4:
        need_sc = ((n + 127) // 128) * 128 * (((kb + 3) // 4) * 4)
        if out_sc is None:
            out_sc = torch.empty((need_sc,), dtype=torch.uint8, device=dev)
        sc_view = out_sc.view(-1)[:need_sc]
    else:
        if out_sc is None:
            out_sc = torch.empty((n, kb), dtype=torch.uint8, device=dev)
        sc_view = out_sc.view(n, kb)

    _ext().unpack_mxfp6_to_mxfp8(
        w_tile.contiguous(),
        w_f8_view.view(torch.uint8),
        sc_view.view(torch.uint8),
        bool(swizzle_128x4),
    )
    return w_f8_view, sc_view


def pack_mxfp4(w_f8, w_sc, kc: int | None = None):
    """Pack MXFP8 (w_f8 [N, K], w_sc) -> (w_tile [N/16, K/KC, TILE_BYTES_MX4], meta)."""
    import torch

    w_u8 = w_f8.contiguous().view(torch.uint8)
    n, k = int(w_u8.shape[0]), int(w_u8.shape[1])
    kc = default_kc_for_shape(n, k) if kc is None else int(kc)
    validate_shape_alignment(n, k, kc)
    sc_u8, sc_is_2d = _normalize_scale_u8(w_sc, n, k)

    tbytes = tile_bytes_mx4(kc)
    w_tile = torch.empty((n // 16, k // kc, tbytes), dtype=torch.uint8, device=w_u8.device)
    _ext().pack_mxfp4_from_mxfp8(w_u8, sc_u8, sc_is_2d, w_tile)
    meta = {"n": n, "k": k, "kc": kc, "format": "mxfp4", "kb_bytes": KB_BYTES_MX4, "tile_bytes": tbytes}
    return w_tile, meta


def pack_mxfp4_from_bf16(w_bf16, kc: int | None = None):
    """Pack BF16 [N, K] directly into single contiguous MXFP4 w_tile -> (w_tile, meta)."""
    import torch

    w_c = w_bf16.contiguous()
    if w_c.dtype != torch.bfloat16:
        raise TypeError(f"pack_mxfp4_from_bf16 requires bfloat16, got {w_c.dtype}")
    n, k = int(w_c.shape[0]), int(w_c.shape[1])
    kc = default_kc_for_shape(n, k) if kc is None else int(kc)
    validate_shape_alignment(n, k, kc)

    tbytes = tile_bytes_mx4(kc)
    w_tile = torch.empty((n // 16, k // kc, tbytes), dtype=torch.uint8, device=w_c.device)
    _ext().pack_mxfp4_from_bf16(w_c, w_tile)
    meta = {"n": n, "k": k, "kc": kc, "format": "mxfp4", "kb_bytes": KB_BYTES_MX4, "tile_bytes": tbytes}
    return w_tile, meta


def unpack_mxfp4_to_mxfp8(
    w_tile,
    *,
    out_w=None,
    out_sc=None,
    swizzle_128x4: bool = True,
):
    """Fused lossless GPU unpack MXFP4 w_tile -> (w_f8 [N, K], w_sc linear or F8_128x4)."""
    import torch

    n, k, _ = decode_w_tile_shape(tuple(w_tile.shape), KB_BYTES_MX4)
    kb = k // 32
    dev = w_tile.device

    if out_w is None:
        out_w = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=dev)
    w_f8_view = out_w.view(torch.float8_e4m3fn)

    if swizzle_128x4:
        need_sc = ((n + 127) // 128) * 128 * (((kb + 3) // 4) * 4)
        if out_sc is None:
            out_sc = torch.empty((need_sc,), dtype=torch.uint8, device=dev)
        sc_view = out_sc.view(-1)[:need_sc]
    else:
        if out_sc is None:
            out_sc = torch.empty((n, kb), dtype=torch.uint8, device=dev)
        sc_view = out_sc.view(n, kb)

    _ext().unpack_mxfp4_to_mxfp8(
        w_tile.contiguous(),
        w_f8_view.view(torch.uint8),
        sc_view.view(torch.uint8),
        bool(swizzle_128x4),
    )
    return w_f8_view, sc_view


def _default_bucket_for_call(n: int, k: int, m: int, *, is_mx4: bool, kc: int | None):
    table = DRAFT_MXFP4_CONFIGS if is_mx4 else CONFIGS
    cfg = table.get((k, n))
    if cfg is not None:
        use_kc = cfg[1] if kc is None else int(kc)
        picked = pick(cfg[2], m)
        if picked is not None and use_kc == cfg[1]:
            return use_kc, picked
    use_kc = default_kc_for_shape(n, k) if kc is None else int(kc)
    mr = 8 if m <= 8 else (16 if m <= 16 else 24)
    if use_kc == 384:
        return use_kc, (4, 2, mr)
    if use_kc == 640:
        return use_kc, (2, 3 if mr <= 16 and not is_mx4 else 2, mr)
    if mr == 8:
        return use_kc, (3, 2 if k == 6144 else 3, 8)
    return use_kc, (4, 2, mr)


def _unpack_plan(plan):
    if len(plan) == 5:
        return int(plan[0]), int(plan[1]), int(plan[2]), int(plan[3]), int(plan[4])
    if len(plan) == 4:
        return int(plan[0]), int(plan[1]), int(plan[2]), int(plan[3]), -1
    raise ValueError(f"plan must be (W, S, MR, grid) or (W, S, MR, grid, sa_mode), got {plan!r}")


def gemv_mxfp6(
    w_tile,
    *,
    x=None,
    xq=None,
    xs=None,
    kc: int | None = None,
    out=None,
    plan=None,
    pdl: bool = PDL,
    groups: int = 1,
):
    """Run Blackwell sm_121a MXFP6 GEMV on single contiguous w_tile (plain G=1 or grouped G>1)."""
    import torch

    n, k, kc_tile = decode_w_tile_shape(tuple(w_tile.shape), KB_BYTES_MX6)
    if kc is None:
        kc = kc_tile if kc_tile in (384, 512, 640) else default_kc_for_shape(n, k)
    if groups > 1:
        if xq is None or xs is None:
            raise ValueError("gemv_mxfp6 grouped mode requires (xq, xs)")
        m = int(xq.shape[0])
    else:
        if x is not None:
            m = int(x.shape[0])
        elif xq is not None and xs is not None:
            m = int(xq.shape[0])
        else:
            raise ValueError("gemv_mxfp6 requires x or (xq, xs)")

    ext = _ext()
    if plan is not None:
        w_warps, stages, mr, grid, sa_mode = _unpack_plan(plan)
        use_kc = int(kc)
    else:
        use_kc, (w_warps, stages, mr) = _default_bucket_for_call(n, k, m, is_mx4=False, kc=kc)
        sa_mode = -1
        in_mode = 0 if (x is not None and groups == 1) else 1
        grid = int(ext.plan_grid_mxfp6(w_warps, stages, use_kc, mr, in_mode, n, k, groups, sa_mode))
        if grid < groups:
            raise RuntimeError(f"gemv_mxfp6: unsupported config W={w_warps} S={stages} KC={use_kc} MR={mr}")

    y = torch.empty((m, n), dtype=torch.bfloat16, device=w_tile.device) if out is None else out
    if groups > 1:
        ext.gemv_mxfp6_grouped(
            xq.view(torch.uint8), xs, w_tile, y.view(m, n),
            w_warps, stages, use_kc, mr, grid, bool(pdl), int(groups), sa_mode,
        )
    else:
        ext.gemv_mxfp6(
            x,
            None if xq is None else xq.view(torch.uint8),
            None if xs is None else xs.view(torch.uint8),
            w_tile, y,
            w_warps, stages, use_kc, mr, grid, bool(pdl), sa_mode,
        )
    return y


def gemv_mxfp4(
    w_tile,
    *,
    x=None,
    xq=None,
    xs=None,
    kc: int | None = None,
    out=None,
    plan=None,
    pdl: bool = PDL,
    groups: int = 1,
):
    """Run Blackwell sm_121a MXFP4 GEMV on single contiguous w_tile (plain G=1 or grouped G>1)."""
    import torch

    n, k, kc_tile = decode_w_tile_shape(tuple(w_tile.shape), KB_BYTES_MX4)
    if kc is None:
        kc = kc_tile if kc_tile in (384, 512, 640) else default_kc_for_shape(n, k)
    if groups > 1:
        if xq is None or xs is None:
            raise ValueError("gemv_mxfp4 grouped mode requires (xq, xs)")
        m = int(xq.shape[0])
    else:
        if x is not None:
            m = int(x.shape[0])
        elif xq is not None and xs is not None:
            m = int(xq.shape[0])
        else:
            raise ValueError("gemv_mxfp4 requires x or (xq, xs)")

    ext = _ext()
    if plan is not None:
        w_warps, stages, mr, grid, sa_mode = _unpack_plan(plan)
        use_kc = int(kc)
    else:
        use_kc, (w_warps, stages, mr) = _default_bucket_for_call(n, k, m, is_mx4=True, kc=kc)
        sa_mode = -1
        in_mode = 0 if (x is not None and groups == 1) else 1
        grid = int(ext.plan_grid_mxfp4(w_warps, stages, use_kc, mr, in_mode, n, k, groups, sa_mode))
        if grid < groups:
            raise RuntimeError(f"gemv_mxfp4: unsupported config W={w_warps} S={stages} KC={use_kc} MR={mr}")

    y = torch.empty((m, n), dtype=torch.bfloat16, device=w_tile.device) if out is None else out
    if groups > 1:
        ext.gemv_mxfp4_grouped(
            xq.view(torch.uint8), xs, w_tile, y.view(m, n),
            w_warps, stages, use_kc, mr, grid, bool(pdl), int(groups), sa_mode,
        )
    else:
        ext.gemv_mxfp4(
            x,
            None if xq is None else xq.view(torch.uint8),
            None if xs is None else xs.view(torch.uint8),
            w_tile, y,
            w_warps, stages, use_kc, mr, grid, bool(pdl), sa_mode,
        )
    return y


# ---------------------------------------------------------------------------
# Shared unpack workspace & armed layer state (for vLLM integration)
# ---------------------------------------------------------------------------

class _UnpackWorkspace:
    """Per-device reusable MXFP8 unpack scratch for large-M cuDNN / b12x fallback."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._w_bufs: dict = {}
        self._sc_bufs: dict = {}

    @staticmethod
    def _sizes(n, k, swizzle_128x4):
        kb = k // 32
        need_sc = (((n + 127) // 128) * 128 * (((kb + 3) // 4) * 4)) if swizzle_128x4 else (n * kb)
        return n * k, need_sc

    def has_swizzled_views(self, device, n, k):
        need_w, need_sc = self._sizes(n, k, True)
        with self._lock:
            w = self._w_bufs.get(device)
            sc = self._sc_bufs.get(device)
            return w is not None and sc is not None and w.numel() >= need_w and sc.numel() >= need_sc

    def get_views(self, device, n: int, k: int, *, swizzle_128x4: bool = True):
        import torch

        kb = k // 32
        need_w, need_sc = self._sizes(n, k, swizzle_128x4)
        with self._lock:
            w_buf = self._w_bufs.get(device)
            if w_buf is None or int(w_buf.numel()) < need_w:
                w_buf = torch.empty((need_w,), dtype=torch.uint8, device=device)
                self._w_bufs[device] = w_buf
            sc_buf = self._sc_bufs.get(device)
            if sc_buf is None or int(sc_buf.numel()) < need_sc:
                sc_buf = torch.empty((need_sc,), dtype=torch.uint8, device=device)
                self._sc_bufs[device] = sc_buf
        w_view = w_buf[:need_w].view(n, k).view(torch.float8_e4m3fn)
        sc_view = sc_buf[:need_sc] if swizzle_128x4 else sc_buf[:need_sc].view(n, kb)
        return w_view, sc_view


_UNPACK_WS = _UnpackWorkspace()


class _ArmedMx6:
    __slots__ = (
        "key",
        "name",
        "n",
        "k",
        "kc",
        "is_mx4",
        "w_tile",
        "plans_bf16",
        "plans_quant",
        "freed_fp8",
        "transient_lm",
    )

    def __init__(
        self,
        key,
        name: str,
        n: int,
        k: int,
        kc: int,
        is_mx4: bool,
        w_tile,
        plans_bf16: list,
        plans_quant: list,
        freed_fp8: bool = False,
    ):
        self.key = key
        self.name = name
        self.n = n
        self.k = k
        self.kc = kc
        self.is_mx4 = is_mx4
        self.w_tile = w_tile
        self.plans_bf16 = plans_bf16
        self.plans_quant = plans_quant
        self.freed_fp8 = freed_fp8
        self.transient_lm = None

    def plan(self, m: int, *, is_quant: bool):
        plans = self.plans_quant if is_quant else self.plans_bf16
        for max_m, w, s, mr, grid in plans:
            if m <= max_m:
                return w, s, mr, grid
        return None

    def materialize_mxfp8(self, *, swizzle_128x4: bool = True):
        """Unpack into the shared per-device MXFP8 workspace for prefill/fallback."""
        w_view, sc_view = _UNPACK_WS.get_views(self.w_tile.device, self.n, self.k, swizzle_128x4=swizzle_128x4)
        if self.is_mx4:
            return unpack_mxfp4_to_mxfp8(
                self.w_tile, out_w=w_view, out_sc=sc_view, swizzle_128x4=swizzle_128x4
            )
        return unpack_to_mxfp8(
            self.w_tile, out_w=w_view, out_sc=sc_view, swizzle_128x4=swizzle_128x4
        )


def _compute_sqnr_db(ref, got) -> float:
    r = ref.float()
    g = got.float()
    sig = float((r * r).sum().item())
    err = float(((r - g) ** 2).sum().item())
    if err <= 0.0:
        return 99.0
    if sig <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig / err)


def _arm_layer(layer, scale_2d, *, is_mx4: bool = False, ref_bf16=None) -> _ArmedMx6 | None:
    """Pack a dense MXFP8 layer into MXFP6 (or MXFP4 for draft), self-check, and attach state."""
    import torch

    layer._dsv41_mxfp6 = None
    weight = getattr(layer, "weight", None)
    if weight is None or weight.dim() != 2:
        return None
    n, k = int(weight.shape[0]), int(weight.shape[1])
    key = (k, n)
    table = DRAFT_MXFP4_CONFIGS if is_mx4 else CONFIGS
    if key not in table:
        return None
    if not is_mx4 and key not in shapes_from_env():
        return None
    if not is_mx4 and _shape_state.get(key, "ok") != "ok":
        return None

    name, kc, buckets = table[key]
    ext = _ext()
    plan_fn = ext.plan_grid_mxfp4 if is_mx4 else ext.plan_grid_mxfp6
    plans_bf16 = []
    plans_quant = []
    for max_m, w, s, mr in buckets:
        g0 = int(plan_fn(w, s, kc, mr, 0, n, k, 1, -1))
        g1 = int(plan_fn(w, s, kc, mr, 1, n, k, 1, -1))
        if g0 < 1 or g1 < 1:
            raise RuntimeError(f"config W{w} S{s} KC{kc} MR{mr} cannot run on this GPU")
        plans_bf16.append((max_m, w, s, mr, g0))
        plans_quant.append((max_m, w, s, mr, g1))

    if weight.dtype == torch.bfloat16:
        w_tile, _ = pack_mxfp4_from_bf16(weight.data, kc=kc) if is_mx4 else pack_mxfp6_from_bf16(weight.data, kc=kc)
    else:
        w_tile, _ = pack_mxfp4(weight.data, scale_2d, kc=kc) if is_mx4 else pack_mxfp6(weight.data, scale_2d, kc=kc)

    armed = _ArmedMx6(key, name, n, k, kc, is_mx4, w_tile, plans_bf16, plans_quant, freed_fp8=False)

    first = (key not in _shape_state) if not is_mx4 else True
    if first and ref_bf16 is not None:
        dev = w_tile.device
        gen = torch.Generator(device=dev).manual_seed(20261221 + n + k)
        x = torch.randn(4, k, generator=gen, device=dev).to(torch.bfloat16)
        ref = ref_bf16(x).reshape(4, n)
        pl = armed.plan(4, is_quant=False)
        got = gemv_mxfp4(w_tile, x=x, kc=kc, plan=pl) if is_mx4 else gemv_mxfp6(w_tile, x=x, kc=kc, plan=pl)
        sqnr = _compute_sqnr_db(ref, got)
        min_sqnr = 15.0 if is_mx4 else 32.0
        if not torch.isfinite(got).all().item() or sqnr < min_sqnr:
            raise RuntimeError(f"load self-check SQNR={sqnr:.2f} dB < {min_sqnr:.1f} dB")
        if not is_mx4:
            _shape_state[key] = "ok"
            cfg_str = ", ".join(f"M<={p[0]} W{p[1]} S{p[2]} MR{p[3]} g{p[4]}" for p in plans_bf16)
            _log(f"K{k}xN{n} ({name}) {LOG_ENGAGED}: KC{kc} {cfg_str}; SQNR={sqnr:.2f} dB")
        else:
            _log(f"K{k}xN{n} ({name}) {LOG_ENGAGED_DRAFT_MXFP4}: KC{kc}; SQNR={sqnr:.2f} dB")

    layer._dsv41_mxfp6 = armed
    if free_fp8_from_env() and key != (6144, 12800):
        from torch.nn.parameter import Parameter

        layer.weight = Parameter(torch.empty((0,), dtype=torch.float8_e4m3fn, device=w_tile.device), requires_grad=False)
        if hasattr(layer, "weight_scale"):
            layer.weight_scale = Parameter(torch.empty((0,), dtype=torch.uint8, device=w_tile.device), requires_grad=False)
        armed.freed_fp8 = True
    return armed


def maybe_apply(layer, x, bias=None):
    """Run armed MXFP6/MXFP4 GEMV when M <= MAX_M, or materialize fallback when FP8 was freed."""
    armed: _ArmedMx6 | None = getattr(layer, "_dsv41_mxfp6", None)
    if armed is None:
        return None
    import torch

    n, k = armed.n, armed.k
    if isinstance(x, torch.Tensor):
        if x.dtype != torch.bfloat16 or x.shape[-1] != k:
            return None
        x2d = x.reshape(-1, k)
        m = int(x2d.shape[0])
        if 0 < m <= MAX_M and x2d.stride(1) == 1 and (x2d.stride(0) % 8 == 0) and (x2d.data_ptr() % 16 == 0):
            pl = armed.plan(m, is_quant=False)
            if pl is not None:
                if armed.is_mx4:
                    y = gemv_mxfp4(armed.w_tile, x=x2d, kc=armed.kc, plan=pl)
                else:
                    y = gemv_mxfp6(armed.w_tile, x=x2d, kc=armed.kc, plan=pl)
                if bias is not None:
                    y = y + bias
                return y.view(*x.shape[:-1], n)
        if armed.freed_fp8:
            return _fallback_unpacked_mm(armed, x2d=x2d, orig_shape=x.shape, out_dtype=x.dtype, bias=bias)
        return None

    data = getattr(x, "data", None)
    scale = getattr(x, "scale", None)
    if data is None or scale is None or getattr(x, "orig_dtype", None) != torch.bfloat16:
        return None
    if data.dim() != 2 or int(data.shape[1]) != k or data.stride(1) != 1:
        return None
    m = int(data.shape[0])
    if 0 < m <= MAX_M and (data.stride(0) % 8 == 0) and (data.data_ptr() % 8 == 0):
        pl = armed.plan(m, is_quant=True)
        if pl is not None:
            if armed.is_mx4:
                y = gemv_mxfp4(armed.w_tile, xq=data, xs=scale, kc=armed.kc, plan=pl)
            else:
                y = gemv_mxfp6(armed.w_tile, xq=data, xs=scale, kc=armed.kc, plan=pl)
            if bias is not None:
                y = y + bias
            return y.view(*x.orig_shape[:-1], n)
    if armed.freed_fp8:
        return _fallback_unpacked_mm(
            armed, q=data, s=scale, orig_shape=x.orig_shape, out_dtype=x.orig_dtype, bias=bias
        )
    return None


class _TransientLmUnpack:
    """Keep eager prompt scoring from permanently enlarging the shared scratch."""

    def __init__(self):
        self.capture_views = None
        self.logged = False

    def unpack(self, armed):
        import torch

        tile = armed.w_tile
        if self.capture_views is None:
            if _UNPACK_WS.has_swizzled_views(tile.device, armed.n, armed.k):
                # Reuse a fully warmed buffer, including any graph references.
                return armed.materialize_mxfp8(swizzle_128x4=True)
            with torch.cuda.device(tile.device):
                capturing = torch.cuda.is_current_stream_capturing()
            if not capturing:
                # Both the unpack kernel and the consuming GEMM use this stream.
                views = unpack_to_mxfp8(tile, swizzle_128x4=True)
                if not self.logged:
                    _log(LOG_TRANSIENT_LM_USED)
                    self.logged = True
                return views
            # A capture after eager warmup must keep stable addresses. Growing
            # the shared scratch could invalidate earlier graphs of other layers.
            self.capture_views = _UnpackWorkspace().get_views(tile.device, armed.n, armed.k)
        w, sc = self.capture_views
        return unpack_to_mxfp8(tile, out_w=w, out_sc=sc, swizzle_128x4=True)


def _arm_transient_lm_unpack(layer, armed):
    """Only the 1214 TP2 output head prepared by the LM hook is eligible."""
    if os.environ.get(ENV_TRANSIENT_LM_UNPACK) != "1":
        return
    import torch

    tile = armed.w_tile
    key = (5120, 64640)
    if (armed.name == "lm_head" and armed.key == key and _shape_state.get(key) == "ok"
            and (armed.k, armed.n, armed.kc) == (*key, 512)
            and armed.is_mx4 is False and armed.freed_fp8 is True
            and not getattr(layer, "_dsv41_is_draft_layer", False)
            and getattr(layer, "tp_size", None) == 2 and getattr(layer, "tp_rank", None) in (0, 1)
            and getattr(layer, "num_embeddings_per_partition", None) == armed.n
            and tile.shape == (armed.n // 16, armed.k // armed.kc, tile_bytes_mx6(armed.kc))
            and tile.is_cuda and tile.device == layer.weight.device
            and tile.dtype == torch.uint8 and tile.is_contiguous()):
        armed.transient_lm = _TransientLmUnpack()
        _log(LOG_TRANSIENT_LM_ARMED)
    else:
        _log("transient MXFP6 lm_head unpack skipped (unsupported head)")


def _fallback_unpacked_mm(armed: _ArmedMx6, *, x2d=None, q=None, s=None, orig_shape, out_dtype, bias):
    """Unpack MXFP6/MXFP4 -> MXFP8 workspace and dispatch to cuDNN (>=512) or FlashInfer auto."""
    import flashinfer
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    if q is None:
        q, s = mxfp8_e4m3_quantize(x2d, is_sf_swizzled_layout=True)
    m = int(q.shape[0])
    if armed.transient_lm is not None:
        w_f8, w_sf = armed.transient_lm.unpack(armed)
    else:
        w_f8, w_sf = armed.materialize_mxfp8(swizzle_128x4=True)

    backend = "auto"
    a_in, sf_in = q, s
    try:
        import prefill_mxfp8_cudnn as p_cudnn

        backend = p_cudnn.select_mm_backend(
            m,
            armed.k,
            armed.n,
            is_capturing=torch.cuda.is_current_stream_capturing(),
            armed=p_cudnn._STATE.get("dense_armed", False),
            threshold_m=p_cudnn._STATE.get("min_m", p_cudnn.DEFAULT_MIN_M),
        )
        if backend == "cudnn":
            m_bucket = p_cudnn.select_cudnn_bucket(m)
            a_in, sf_in = p_cudnn.pad_mxfp8_for_cudnn(q, s, m, m_bucket, armed.k)
    except Exception:  # noqa: BLE001
        backend = "auto"

    out = flashinfer.mm_mxfp8(a_in, w_f8.t(), sf_in, w_sf, out_dtype=out_dtype, backend=backend)
    out = out[:m]
    if bias is not None:
        out = out + bias
    return out.view(*orig_shape[:-1], armed.n)


class _WoaPackingStream:
    """Keep permanent WO_A tiles on the stream of the first eager pack.

    The paired worker boot packs the three draft layers on the load stream.
    The target then packs on its execution stream. Never cache a weight or a
    tensor view here. Both streams must belong to the same worker and device.
    """

    def __init__(self):
        self.stream = None
        self.thread = None
        self.lock = threading.Lock()

    def pack(self, torch, weight, scale, kc):
        cuda = torch.cuda
        if cuda.is_current_stream_capturing():
            raise RuntimeError("cannot pack WO_A while capturing a graph")
        if (not free_fp8_from_env() or kc != 512 or tuple(weight.shape) != (4096, 4096)
                or tuple(scale.shape) != (4096, 128) or weight.dtype != torch.float8_e4m3fn
                or scale.dtype != torch.float32 or not weight.is_contiguous() or not scale.is_contiguous()
                or weight.device != scale.device or weight.device.type != "cuda"
                or weight.device.index != cuda.current_device()):
            raise RuntimeError("unexpected WO_A loader layout")
        current = cuda.current_stream()
        thread = threading.get_ident()
        with self.lock:
            if self.stream is None:
                if (os.environ.get("DSV41_IMAGE_ID") != "484fd1cf7bd7"
                        or str(torch.__version__) != "2.13.0+cu130"
                        or cuda.get_device_capability() != (12, 1)
                        or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != COMPACT_ALLOCATOR
                        or os.environ.get("PYTORCH_ALLOC_CONF", COMPACT_ALLOCATOR) != COMPACT_ALLOCATOR):
                    raise RuntimeError("compact WO_A needs e23, SM121 and expandable 12 MiB large segments")
                self.stream, self.thread = current, thread
            owner = self.stream
            if thread != self.thread or owner.device != current.device or current.device != weight.device:
                raise RuntimeError("WO_A bootstrap thread or device changed")
        if owner == current:
            tile, _ = pack_mxfp6(weight, scale, kc=kc)
            return tile, "local"

        # All earlier consumer work must finish before the load stream packs.
        # Keep both sources alive until packing finishes and the tile alive
        # across any later consumer reads. No host synchronization is needed.
        with cuda.stream(owner):
            if cuda.is_current_stream_capturing() or cuda.current_stream() != owner:
                raise RuntimeError("WO_A packing stream unavailable")
            owner.wait_stream(current)
            weight.record_stream(owner)
            scale.record_stream(owner)
            tile, _ = pack_mxfp6(weight, scale, kc=kc)
            tile.record_stream(current)
        if cuda.current_stream() != current:
            raise RuntimeError("WO_A consumer stream was not restored")
        current.wait_stream(owner)
        return tile, "handoff"


_woa_packing_stream = _WoaPackingStream()


def woa_apply(wo_a, x8, xs, weight_scale, z, recipe) -> bool:
    """Hook before o_proj's fp8_einsum for MXFP6 grouped wo_a GEMV."""
    st = getattr(wo_a, "_dsv41_mxfp6", None)
    if st is False:
        return False
    m = int(x8.shape[0])
    if m <= 0:
        return False
    if m > WOA_MAX_M:
        if st is None or not st.freed_fp8:
            return False
        # Handle 25 <= m < 512 (below cuDNN min_m) when wo_a FP8 weight was freed.
        for start in range(0, m, WOA_MAX_M):
            end = min(start + WOA_MAX_M, m)
            pl = st.plan(end - start, is_quant=True)
            if pl is None:
                return False
            gemv_mxfp6(
                st.w_tile,
                xq=x8[start:end],
                xs=xs[start:end],
                kc=st.kc,
                out=z[start:end].view(end - start, st.n),
                plan=pl,
                groups=WOA_GROUPS,
            )
        return True
    if st is None:
        if not enabled_from_env() or WOA_CONFIG[0] not in shapes_from_env():
            wo_a._dsv41_mxfp6 = False
            return False
        import torch

        if torch.cuda.is_current_stream_capturing():
            return False
        compact = os.environ.get(ENV_COMPACT_UMA, "0") == "1"
        try:
            g, d, k = WOA_GROUPS, WOA_D, WOA_K
            w = wo_a.weight
            if tuple(recipe) != (1, 1, 32) or w.dtype != torch.float8_e4m3fn or tuple(w.shape) != (g, d, k):
                raise RuntimeError(f"unsupported wo_a weight/recipe {w.dtype} {tuple(w.shape)} {recipe}")
            s_raw = wo_a.weight_scale if hasattr(wo_a, "weight_scale") else wo_a.weight_scale_inv
            name, kc, buckets = WOA_CONFIG
            if compact:
                w_tile, placement = _woa_packing_stream.pack(
                    torch, w.view(g * d, k), s_raw.view(g * d, k // 32), kc)
            else:
                w_tile, _ = pack_mxfp6(w.view(g * d, k), s_raw.view(g * d, k // 32), kc=kc)
            ext = _ext()
            plans = []
            for max_m, wr, stages, mr in buckets:
                grid = int(ext.plan_grid_mxfp6(wr, stages, kc, mr, 1, g * d, k, g, -1))
                if grid < g:
                    raise RuntimeError(f"wo_a MXFP6 config W{wr} S{stages} KC{kc} MR{mr} cannot run")
                plans.append((max_m, wr, stages, mr, grid))
            st = _ArmedMx6(("wo_a",), name, g * d, k, kc, False, w_tile, [], plans)
            wo_a._dsv41_mxfp6 = st
            if free_fp8_from_env():
                from torch.nn.parameter import Parameter

                wo_a.weight = Parameter(
                    torch.empty((0,), dtype=torch.float8_e4m3fn, device=w_tile.device),
                    requires_grad=False,
                )
                for sc_attr in ("weight_scale", "weight_scale_inv"):
                    if hasattr(wo_a, sc_attr):
                        setattr(
                            wo_a,
                            sc_attr,
                            Parameter(
                                torch.empty((0,), dtype=torch.uint8, device=w_tile.device),
                                requires_grad=False,
                            ),
                        )
                if hasattr(wo_a, "_dsv41_woa_cudnn_cache"):
                    delattr(wo_a, "_dsv41_woa_cudnn_cache")
                st.freed_fp8 = True
            _log(f"wo_a ({g}x{d}x{k}) {LOG_ENGAGED}: KC{kc}")
            if compact:
                _log(LOG_WOA_STREAM + placement)
        except Exception as exc:  # noqa: BLE001
            if compact:
                # A stream handoff can fail after a kernel has been enqueued.
                # The FP8 tensors can also have been replaced by this point.
                raise RuntimeError("compact WO_A packing failed") from exc
            wo_a._dsv41_mxfp6 = False
            _log(f"wo_a rejected ({exc!r}); MXFP6 fallback stays")
            return False

    pl = st.plan(m, is_quant=True)
    if pl is None:
        return False
    gemv_mxfp6(st.w_tile, xq=x8, xs=xs, kc=st.kc, out=z.view(m, st.n), plan=pl, groups=WOA_GROUPS)
    return True


def _pack_draft_lmhead_mx4(armed: _ArmedMx6):
    """Convert once outside capture without growing the shared unpack workspace."""
    # Both kernels use the current stream. Only the packed result survives this
    # call, so post-capture trim can reclaim the 325 MiB linear MXFP8 staging.
    unpack = unpack_mxfp4_to_mxfp8 if armed.is_mx4 else unpack_to_mxfp8
    return pack_mxfp4(*unpack(armed.w_tile, swizzle_128x4=False))


def _ensure_draft_lmhead_mx4(model):
    import torch

    lm_head = getattr(model, "lm_head", None)
    st = getattr(model, "_dsv41_draft_lmhead_mx4", None)
    if st is not None or lm_head is None or torch.cuda.is_current_stream_capturing():
        return st
    try:
        mx6_st = getattr(lm_head, "_dsv41_mxfp6", None)
        if mx6_st is not None:
            w_tile4, meta4 = _pack_draft_lmhead_mx4(mx6_st)
            n_lh, k_lh, kc = meta4["n"], meta4["k"], meta4["kc"]
        elif lm_head.weight.dtype == torch.bfloat16:
            w_tile4, meta4 = pack_mxfp4_from_bf16(lm_head.weight.data)
            n_lh, k_lh, kc = meta4["n"], meta4["k"], meta4["kc"]
        elif lm_head.weight.dtype == torch.float8_e4m3fn and hasattr(lm_head, "weight_scale"):
            n_lh, k_lh = (int(d) for d in lm_head.weight.shape)
            n_tiles = (n_lh + 127) // 128
            k_tiles = (k_lh // 32 + 3) // 4
            sc_swz = lm_head.weight_scale.data.view(torch.uint8).reshape(
                n_tiles, k_tiles, 32, 4, 4
            )
            sc_lin = sc_swz.transpose(1, 3).contiguous().view(n_tiles * 128, k_tiles * 4)
            w_tile4, meta4 = pack_mxfp4(
                lm_head.weight.data, sc_lin[:n_lh, : k_lh // 32].contiguous()
            )
            kc = meta4["kc"]
        else:
            raise RuntimeError(f"unsupported lm_head weight dtype {lm_head.weight.dtype}")
        cfg = DRAFT_MXFP4_CONFIGS.get((k_lh, n_lh))
        if cfg is None:
            raise RuntimeError(f"no draft MXFP4 config for lm_head K={k_lh} N={n_lh}")
        ext = _ext()
        plans_b = [
            (mm, wr, sg, mr, int(ext.plan_grid_mxfp4(wr, sg, kc, mr, 0, n_lh, k_lh, 1, -1)))
            for mm, wr, sg, mr in cfg[2]
        ]
        st = _ArmedMx6((k_lh, n_lh), cfg[0], n_lh, k_lh, kc, True, w_tile4, plans_b, [])
        model._dsv41_draft_lmhead_mx4 = st
        _log(f"draft lm_head K{k_lh}xN{n_lh} {LOG_ENGAGED_DRAFT_MXFP4}: KC{kc}")
        return st
    except Exception as exc:  # noqa: BLE001
        model._dsv41_draft_lmhead_mx4 = False
        _log(f"draft lm_head MXFP4 skipped ({exc!r}); MXFP6 fallback stays")
        return False


def apply_draft_lmhead_local(model, hidden_states):
    """Run local-shard MXFP4 draft lm_head GEMV when DSV41_DRAFT_MXFP4=1; else None."""
    if not draft_mxfp4_from_env():
        return None
    import torch

    st = _ensure_draft_lmhead_mx4(model)
    if not isinstance(st, _ArmedMx6) or not isinstance(hidden_states, torch.Tensor):
        return None
    if hidden_states.dtype != torch.bfloat16 or int(hidden_states.shape[-1]) != st.k:
        return None
    x2d = hidden_states.reshape(-1, st.k)
    m = int(x2d.shape[0])
    pl = st.plan(m, is_quant=False) if 0 < m <= MAX_M else None
    if pl is None or x2d.stride(1) != 1 or (x2d.stride(0) % 8 != 0) or (x2d.data_ptr() % 16 != 0):
        return None
    return gemv_mxfp4(st.w_tile, x=x2d, kc=st.kc, plan=pl)


def prepare_from_dg(kernel, layer, scale_2d) -> bool:
    """Called from dense_gemv.prepare when DSV41_DENSE_MXFP6=1 or DSV41_DRAFT_MXFP4=1."""
    is_draft = bool(getattr(layer, "_dsv41_is_draft_layer", False))
    w = getattr(layer, "weight", None)
    kn = (int(w.shape[1]), int(w.shape[0])) if (w is not None and w.dim() == 2) else None
    arm_mx4 = (is_draft and draft_mxfp4_from_env()) or (
        (not is_draft) and enabled_from_env() and kn in dense_mxfp4_shapes_from_env()
    )
    arm_mx6 = (not arm_mx4) and enabled_from_env()
    if not (arm_mx4 or arm_mx6):
        return False
    try:
        armed = _arm_layer(
            layer, scale_2d, is_mx4=arm_mx4, ref_bf16=lambda x: kernel.apply_weights(layer, x)
        )
        if armed is not None:
            layer._dsv41_gemv = None
            return True
    except Exception as exc:  # noqa: BLE001
        n, k = (int(d) for d in layer.weight.shape)
        if not arm_mx4:
            _shape_state[(k, n)] = repr(exc)
        _log(f"K{k}xN{n} rejected ({exc!r}); MXFP6 fallback stays")
    return False


def prepare_lmhead_from_dg(method, layer, scale_2d) -> bool:
    """Called from dense_gemv.prepare_lmhead when DSV41_DENSE_MXFP6=1."""
    if not enabled_from_env():
        return False
    try:
        armed = _arm_layer(
            layer, scale_2d, is_mx4=False, ref_bf16=lambda x: method.apply(layer, x)
        )
        if armed is not None:
            _arm_transient_lm_unpack(layer, armed)
            layer._dsv41_gemv = None
            return True
    except Exception as exc:  # noqa: BLE001
        n, k = (int(d) for d in layer.weight.shape)
        _shape_state[(k, n)] = repr(exc)
        _log(f"lm_head K{k}xN{n} rejected ({exc!r}); MXFP6 fallback stays")
    return False


def install() -> str:
    """Wrap dense_gemv, lmhead_mxfp8, and prefill_mxfp8_cudnn hooks when enabled."""
    use_mx6 = enabled_from_env()
    use_mx4 = draft_mxfp4_from_env()
    if not use_mx6 and not use_mx4:
        return "disabled"

    parts: list[str] = []

    try:
        import dense_gemv as dg

        if not getattr(dg.prepare, "_dsv41_mxfp6_wrapped", False):
            orig_prepare = dg.prepare
            orig_prepare_lmhead = dg.prepare_lmhead
            orig_maybe_apply = dg.maybe_apply
            orig_woa_apply = dg.woa_apply

            def _prepare_mx6(kernel, layer, scale_2d):
                is_draft = bool(getattr(layer, "_dsv41_is_draft_layer", False))
                w = getattr(layer, "weight", None)
                kn = (int(w.shape[1]), int(w.shape[0])) if (w is not None and w.dim() == 2) else None
                arm_mx4 = (is_draft and draft_mxfp4_from_env()) or (
                    (not is_draft) and enabled_from_env() and kn in dense_mxfp4_shapes_from_env()
                )
                arm_mx6 = (not arm_mx4) and enabled_from_env()
                if arm_mx4 or arm_mx6:
                    try:
                        armed = _arm_layer(
                            layer, scale_2d, is_mx4=arm_mx4, ref_bf16=lambda x: kernel.apply_weights(layer, x)
                        )
                        if armed is not None:
                            layer._dsv41_gemv = None
                            return
                    except Exception as exc:  # noqa: BLE001
                        n, k = (int(d) for d in layer.weight.shape)
                        if not arm_mx4:
                            _shape_state[(k, n)] = repr(exc)
                        _log(f"K{k}xN{n} rejected ({exc!r}); MXFP6 fallback stays")
                orig_prepare(kernel, layer, scale_2d)

            def _prepare_lmhead_mx6(method, layer, scale_2d):
                if enabled_from_env():
                    try:
                        armed = _arm_layer(
                            layer, scale_2d, is_mx4=False, ref_bf16=lambda x: method.apply(layer, x)
                        )
                        if armed is not None:
                            _arm_transient_lm_unpack(layer, armed)
                            layer._dsv41_gemv = None
                            return
                    except Exception as exc:  # noqa: BLE001
                        n, k = (int(d) for d in layer.weight.shape)
                        _shape_state[(k, n)] = repr(exc)
                        _log(f"lm_head K{k}xN{n} rejected ({exc!r}); MXFP6 fallback stays")
                orig_prepare_lmhead(method, layer, scale_2d)

            def _maybe_apply_mx6(layer, x, bias):
                out = maybe_apply(layer, x, bias)
                if out is not None:
                    return out
                return orig_maybe_apply(layer, x, bias)

            def _woa_apply_mx6(wo_a, x8, xs, weight_scale, z, recipe):
                if enabled_from_env() and woa_apply(wo_a, x8, xs, weight_scale, z, recipe):
                    return True
                return orig_woa_apply(wo_a, x8, xs, weight_scale, z, recipe)

            _prepare_mx6._dsv41_mxfp6_wrapped = True
            dg.prepare = _prepare_mx6
            dg.prepare_lmhead = _prepare_lmhead_mx6
            dg.maybe_apply = _maybe_apply_mx6
            dg.woa_apply = _woa_apply_mx6
            parts.append(
                f"dense_gemv wrapped (mx6={int(use_mx6)}, draft_mx4={int(use_mx4)}, free_fp8={int(free_fp8_from_env())})"
            )
    except Exception as exc:  # noqa: BLE001
        _log(f"{LOG_DISARMED[1]} ({exc!r})")
        parts.append(f"dense_gemv wrap skipped: {exc!r}")

    if use_mx6 and free_fp8_from_env():
        try:
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import FlashInferCutlassMxfp8LinearKernel

            cls = FlashInferCutlassMxfp8LinearKernel
            if not getattr(cls.apply_weights, "_dsv41_mxfp6_fallback", False):
                orig_apply = cls.apply_weights

                def _apply_weights_mx6(self, layer, x, bias=None):
                    out = maybe_apply(layer, x, bias)
                    if out is not None:
                        return out
                    return orig_apply(self, layer, x, bias)

                _apply_weights_mx6._dsv41_mxfp6_fallback = True
                _apply_weights_mx6.__wrapped__ = orig_apply
                cls.apply_weights = _apply_weights_mx6
                parts.append("FlashInferCutlassMxfp8LinearKernel unpack fallback armed")
        except Exception as exc:  # noqa: BLE001
            parts.append(f"cutlass fallback hook skipped: {exc!r}")

    if use_mx4:
        try:
            from vllm.models.deepseek_v4_1.nvidia import dspark as dspark_mod

            cls = dspark_mod.DSparkDeepseekV4Model
            if not getattr(cls.__init__, "_dsv41_draft_mxfp4", False):
                orig_init = cls.__init__

                def _init_draft_mxfp4(self, *args, **kwargs):
                    orig_init(self, *args, **kwargs)
                    lm_head = getattr(self, "lm_head", None)
                    for mod in self.modules():
                        if mod is lm_head:
                            continue
                        if hasattr(mod, "weight") and hasattr(mod, "quant_method"):
                            mod._dsv41_is_draft_layer = True
                    self._dsv41_draft_lmhead_mx4 = None

                _init_draft_mxfp4._dsv41_draft_mxfp4 = True
                cls.__init__ = _init_draft_mxfp4

                if hasattr(cls, "compute_logits") and not getattr(cls.compute_logits, "_dsv41_draft_mxfp4", False):
                    orig_compute_logits = cls.compute_logits

                    def _compute_logits_draft_mx4(self, hidden_states, *args, **kwargs):
                        import torch

                        lm_head = getattr(self, "lm_head", None)
                        st = getattr(self, "_dsv41_draft_lmhead_mx4", None)
                        if st is None and lm_head is not None and not torch.cuda.is_current_stream_capturing():
                            try:
                                mx6_st = getattr(lm_head, "_dsv41_mxfp6", None)
                                if mx6_st is not None:
                                    w_tile4, meta4 = _pack_draft_lmhead_mx4(mx6_st)
                                    n_lh, k_lh, kc = meta4["n"], meta4["k"], meta4["kc"]
                                elif lm_head.weight.dtype == torch.bfloat16:
                                    w_tile4, meta4 = pack_mxfp4_from_bf16(lm_head.weight.data)
                                    n_lh, k_lh, kc = meta4["n"], meta4["k"], meta4["kc"]
                                elif lm_head.weight.dtype == torch.float8_e4m3fn and hasattr(lm_head, "weight_scale"):
                                    n_lh, k_lh = (int(d) for d in lm_head.weight.shape)
                                    n_tiles = (n_lh + 127) // 128
                                    k_tiles = (k_lh // 32 + 3) // 4
                                    sc_swz = lm_head.weight_scale.data.view(torch.uint8).reshape(
                                        n_tiles, k_tiles, 32, 4, 4
                                    )
                                    sc_lin = sc_swz.transpose(1, 3).contiguous().view(n_tiles * 128, k_tiles * 4)
                                    w_tile4, meta4 = pack_mxfp4(
                                        lm_head.weight.data, sc_lin[:n_lh, : k_lh // 32].contiguous()
                                    )
                                    kc = meta4["kc"]
                                else:
                                    raise RuntimeError(f"unsupported lm_head weight dtype {lm_head.weight.dtype}")
                                cfg = DRAFT_MXFP4_CONFIGS.get((k_lh, n_lh))
                                if cfg is None:
                                    raise RuntimeError(f"no draft MXFP4 config for lm_head K={k_lh} N={n_lh}")
                                ext = _ext()
                                plans_b = [
                                    (mm, wr, sg, mr, int(ext.plan_grid_mxfp4(wr, sg, kc, mr, 0, n_lh, k_lh, 1, -1)))
                                    for mm, wr, sg, mr in cfg[2]
                                ]
                                st = _ArmedMx6(
                                    (k_lh, n_lh), cfg[0], n_lh, k_lh, kc, True, w_tile4, plans_b, []
                                )
                                self._dsv41_draft_lmhead_mx4 = st
                                _log(f"draft lm_head K{k_lh}xN{n_lh} {LOG_ENGAGED_DRAFT_MXFP4}: KC{kc}")
                            except Exception as exc:  # noqa: BLE001
                                self._dsv41_draft_lmhead_mx4 = False
                                _log(f"draft lm_head MXFP4 skipped ({exc!r}); MXFP6 fallback stays")
                                st = False

                        local_logits = apply_draft_lmhead_local(self, hidden_states)
                        if local_logits is not None:
                            lp = getattr(self, "logits_processor", None)
                            if lp is not None and hasattr(lp, "_gather_logits"):
                                return lp._gather_logits(local_logits)
                        return orig_compute_logits(self, hidden_states, *args, **kwargs)

                    _compute_logits_draft_mx4._dsv41_draft_mxfp4 = True
                    cls.compute_logits = _compute_logits_draft_mx4
                parts.append("dspark draft MXFP4 hooks armed")
        except Exception as exc:  # noqa: BLE001
            parts.append(f"dspark draft MXFP4 hook skipped: {exc!r}")

    return "; ".join(parts) if parts else "noop"


# ---------------------------------------------------------------------------
# Standalone GPU self-test, cold-DRAM microbenchmark & (W, S, sa) auto-tuner
# ---------------------------------------------------------------------------

def _ref_mxfp8_quant_act(x_bf16):
    """Pure-PyTorch reference matching FlashInfer mxfp8_e4m3_quantize."""
    import torch

    m, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    x_f32 = x_bf16.float().view(m, k // 32, 32)
    amax = x_f32.abs().amax(dim=-1)
    scaled = amax * float(1.0 / 448.0)
    bits = scaled.view(torch.int32)
    exp_b = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    bump = (mant != 0).to(torch.int32)
    bump = torch.where((exp_b == 0) & (mant <= 0x400000), torch.zeros_like(bump), bump)
    ue = torch.where(scaled <= 0.0, torch.zeros_like(exp_b), (exp_b + bump).clamp(max=254))
    inv = torch.where(ue == 0, torch.zeros_like(scaled), torch.exp2(127.0 - ue.float()))
    xq = (x_f32 * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(m, k)
    return xq, ue.to(torch.uint8)


def _dequant_mxfp8_fp32(w_f8, sc_u8):
    """Dequantize [R, K] float8_e4m3fn + [R, K//32] uint8 UE8M0 to FP32."""
    import torch

    r, k = int(w_f8.shape[0]), int(w_f8.shape[1])
    scale = torch.exp2(sc_u8.float() - 127.0)
    return (w_f8.float().view(r, k // 32, 32) * scale.unsqueeze(-1)).view(r, k)


def _swizzle_128x4_torch(sc_2d, rows: int, k: int):
    import torch

    num_m_tiles = (rows + 127) // 128
    num_k_tiles = (k // 32 + 3) // 4
    padded = torch.zeros((num_m_tiles * 128, num_k_tiles * 4), dtype=torch.uint8, device=sc_2d.device)
    padded[:rows, : k // 32] = sc_2d
    return padded.view(num_m_tiles, 4, 32, num_k_tiles, 4).transpose(1, 3).contiguous().view(-1)


def _bench_cold_us(fn, l2_flush, iters: int = 12, warmup: int = 3) -> float:
    """Measure median latency (us) with a 64 MiB L2 flush between every timed call."""
    import torch

    for _ in range(warmup):
        l2_flush.zero_()
        fn()
    torch.cuda.synchronize()
    ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        l2_flush.zero_()
        ev0[i].record()
        fn()
        ev1[i].record()
    torch.cuda.synchronize()
    times = sorted(e0.elapsed_time(e1) * 1000.0 for e0, e1 in zip(ev0, ev1))
    return times[len(times) // 2]


def _tune_shape_cold(w_tile, x, y, n: int, k: int, kc: int, *, is_mx4: bool, l2_flush, iters: int = 10) -> dict:
    """Sweep compiled (W, S, sa_mode) variants on cold DRAM for MR=8 and return best + table."""
    ext = _ext()
    m = int(x.shape[0])
    mr = 8 if m <= 8 else (16 if m <= 16 else 24)
    plan_fn = ext.plan_grid_mxfp4 if is_mx4 else ext.plan_grid_mxfp6
    gemv_fn = gemv_mxfp4 if is_mx4 else gemv_mxfp6
    bytes_w = int(w_tile.numel())
    total_bytes = bytes_w + m * k * 2 + m * n * 2

    candidates = (
        (2, 2, 0), (2, 2, 1),
        (2, 3, 0), (2, 3, 1),
        (3, 2, 0), (3, 2, 1),
        (3, 3, 0), (3, 3, 1),
        (4, 2, 0), (4, 2, 1),
    )
    tried = []
    best = None
    for w_warps, stages, sa_mode in candidates:
        grid = int(plan_fn(w_warps, stages, kc, mr, 0, n, k, 1, sa_mode))
        if grid < 1:
            continue
        pl = (w_warps, stages, mr, grid, sa_mode)
        us = _bench_cold_us(lambda pl=pl: gemv_fn(w_tile, x=x, kc=kc, out=y, plan=pl), l2_flush, iters=iters)
        gbps = total_bytes / (us * 1e3)
        rec = {
            "W": w_warps,
            "S": stages,
            "sa": sa_mode,
            "grid": grid,
            "us": round(us, 2),
            "gbps": round(gbps, 1),
        }
        tried.append(rec)
        if best is None or us < best["us"]:
            best = rec
    return {"best": best, "all": tried}


def self_test_gpu(run_bench: bool = True, run_tune: bool = False) -> dict:
    """Comprehensive GPU parity, SQNR, unpack, CUDA-graph, and cold-DRAM microbenchmark suite."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("self_test_gpu requires CUDA")

    dev = torch.device("cuda")
    torch.manual_seed(20261221)
    report: dict = {"parity": {}, "sqnr_db": {}, "unpack": {}, "graph": {}, "bench": {}}
    if run_tune:
        report["tune"] = {}

    # 1. Exact parity + SQNR + unpack + CUDA graph across representative KC values (512, 640, 384)
    test_shapes = [
        ("qkv_a", 1792, 5120, 512),
        ("wq_b", 2048, 1280, 640),
        ("shared_dn", 1024, 1152, 384),
        ("main_proj", 1024, 15360, 512),
    ]

    for name, n, k, kc in test_shapes:
        w_fp32 = torch.randn((n, k), device=dev, dtype=torch.float32) * 0.05
        w_f8, w_sc_lin = _ref_mxfp8_quant_act(w_fp32.to(torch.bfloat16))
        w_f8_ref_fp32 = _dequant_mxfp8_fp32(w_f8, w_sc_lin)

        # Pack MXFP6 -> single contiguous w_tile + fused lossless unpack check.
        w_tile, _ = pack_mxfp6(w_f8, w_sc_lin, kc=kc)
        w_unp_f8, w_unp_sc_lin = unpack_to_mxfp8(w_tile, swizzle_128x4=False)
        w_unp_f8_s, w_unp_sc_swz = unpack_to_mxfp8(w_tile, swizzle_128x4=True)
        ref_swz = _swizzle_128x4_torch(w_unp_sc_lin, n, k)
        if not torch.equal(w_unp_f8.view(torch.uint8), w_unp_f8_s.view(torch.uint8)):
            raise AssertionError(f"{name}: unpack weight mismatch between linear and swizzled modes")
        if not torch.equal(w_unp_sc_swz, ref_swz):
            raise AssertionError(f"{name}: unpack F8_128x4 swizzled scale mismatch")

        w_mx6_exact_fp32 = _dequant_mxfp8_fp32(w_unp_f8, w_unp_sc_lin)
        w_sqnr = _compute_sqnr_db(w_f8_ref_fp32, w_mx6_exact_fp32)
        report["unpack"][name] = {"weight_sqnr_db": round(w_sqnr, 3), "swz_exact": True}
        if w_sqnr < 38.0:
            raise AssertionError(f"{name}: MXFP6 weight SQNR {w_sqnr:.2f} dB < 38.0 dB")

        for m in (1, 6, 8, 10, 16, 24):
            x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
            xq, xs_lin = _ref_mxfp8_quant_act(x)
            xs_swz = _swizzle_128x4_torch(xs_lin, m, k)
            x_exact_fp32 = _dequant_mxfp8_fp32(xq, xs_lin)

            y_exact_ref = (x_exact_fp32 @ w_mx6_exact_fp32.t()).to(torch.bfloat16)
            y_mxfp8_ref = (x_exact_fp32 @ w_f8_ref_fp32.t()).to(torch.bfloat16)

            y_bf16 = gemv_mxfp6(w_tile, x=x, kc=kc)
            y_quant = gemv_mxfp6(w_tile, xq=xq, xs=xs_swz, kc=kc)

            if not torch.equal(y_bf16.view(torch.int16), y_quant.view(torch.int16)):
                max_diff_bq = float((y_bf16.float() - y_quant.float()).abs().max().item())
                raise AssertionError(f"{name} M={m}: IN_BF16 != IN_QUANT (max_diff={max_diff_bq:.4e})")

            rel_err = float(
                (y_bf16.float() - y_exact_ref.float()).norm().item()
                / (y_exact_ref.float().norm().item() + 1e-12)
            )
            sqnr_out = _compute_sqnr_db(y_mxfp8_ref, y_bf16)
            report["parity"][f"{name}_M{m}"] = {"rel_L2_vs_exact_e2m3": rel_err, "sqnr_vs_mxfp8_db": round(sqnr_out, 2)}
            if rel_err > 5e-3:
                raise AssertionError(f"{name} M={m}: MXFP6 rel_L2 vs exact E2M3 ref = {rel_err:.4e}")
            if sqnr_out < 37.5:
                raise AssertionError(f"{name} M={m}: MXFP6 output SQNR vs MXFP8 = {sqnr_out:.2f} dB < 37.5 dB")

        # BF16->MXFP6 + MXFP4 pack/unpack/GEMV exact parity
        w_tile_b, _ = pack_mxfp6_from_bf16(w_fp32.to(torch.bfloat16), kc=kc)
        wu_b, su_b = unpack_to_mxfp8(w_tile_b, swizzle_128x4=False)
        x6 = torch.randn((6, k), device=dev, dtype=torch.bfloat16)
        xq6, xs6 = _ref_mxfp8_quant_act(x6)
        y6_got = gemv_mxfp6(w_tile_b, x=x6, kc=kc)
        y6_ref = (_dequant_mxfp8_fp32(xq6, xs6) @ _dequant_mxfp8_fp32(wu_b, su_b).t()).to(torch.bfloat16)
        rel_b = float((y6_got.float() - y6_ref.float()).norm().item() / (y6_ref.float().norm().item() + 1e-12))
        if rel_b > 5e-3:
            raise AssertionError(f"{name} BF16->MXFP6 rel_L2 = {rel_b:.4e}")

        w_tile4, _ = pack_mxfp4(w_f8, w_sc_lin, kc=kc)
        wu4, su4 = unpack_mxfp4_to_mxfp8(w_tile4, swizzle_128x4=False)
        y4_got = gemv_mxfp4(w_tile4, x=x6, kc=kc)
        y4_ref = (_dequant_mxfp8_fp32(xq6, xs6) @ _dequant_mxfp8_fp32(wu4, su4).t()).to(torch.bfloat16)
        rel_4 = float((y4_got.float() - y4_ref.float()).norm().item() / (y4_ref.float().norm().item() + 1e-12))
        report["parity"][f"{name}_mxfp4_M6"] = {"rel_L2_vs_exact_e2m1": rel_4}
        if rel_4 > 5e-3:
            raise AssertionError(f"{name} MXFP4 rel_L2 vs exact E2M1 ref = {rel_4:.4e}")

    # 2. Grouped XS_DG_PACKED parity (wo_a: G=4, D=1024, K=4096)
    g, d, k = WOA_GROUPS, WOA_D, WOA_K
    w_woa_f8, w_woa_sc = _ref_mxfp8_quant_act((torch.randn((g * d, k), device=dev) * 0.05).to(torch.bfloat16))
    w_tile, _ = pack_mxfp6(w_woa_f8, w_woa_sc, kc=512)
    wu, su = unpack_to_mxfp8(w_tile, swizzle_128x4=False)
    wu_fp32 = _dequant_mxfp8_fp32(wu, su).view(g, d, k)
    for m in (1, 6, 16, 24):
        x_g = torch.randn((m, g, k), device=dev, dtype=torch.bfloat16)
        xq_g = torch.empty((m, g, k), device=dev, dtype=torch.float8_e4m3fn)
        xs_lin_g = torch.empty((m, g, k // 32), device=dev, dtype=torch.uint8)
        for gi in range(g):
            xq_g[:, gi, :], xs_lin_g[:, gi, :] = _ref_mxfp8_quant_act(x_g[:, gi, :])
        xs_u8_pack = xs_lin_g.view(m, g, k // 128, 4)
        xs_i32 = (
            xs_u8_pack[..., 0].to(torch.int32)
            | (xs_u8_pack[..., 1].to(torch.int32) << 8)
            | (xs_u8_pack[..., 2].to(torch.int32) << 16)
            | (xs_u8_pack[..., 3].to(torch.int32) << 24)
        )
        xs_mn = xs_i32.permute(1, 2, 0).contiguous().permute(2, 0, 1)
        y_got = gemv_mxfp6(w_tile, xq=xq_g, xs=xs_mn, kc=512, groups=g).view(m, g, d)
        y_ref = torch.empty_like(y_got)
        for gi in range(g):
            x_d = _dequant_mxfp8_fp32(xq_g[:, gi, :], xs_lin_g[:, gi, :])
            y_ref[:, gi, :] = (x_d @ wu_fp32[gi].t()).to(torch.bfloat16)
        rel_g = float((y_got.float() - y_ref.float()).norm().item() / (y_ref.float().norm().item() + 1e-12))
        report["parity"][f"wo_a_M{m}"] = {"rel_L2_vs_exact_e2m3": rel_g}
        if rel_g > 5e-3:
            raise AssertionError(f"wo_a M={m}: grouped MXFP6 rel_L2 = {rel_g:.4e}")

    # 3. CUDA graph capture & replay parity
    n_g, k_g, kc_g = 1792, 5120, 512
    w_f8, w_sc = _ref_mxfp8_quant_act((torch.randn((n_g, k_g), device=dev) * 0.05).to(torch.bfloat16))
    w_tile, _ = pack_mxfp6(w_f8, w_sc, kc=kc_g)
    x_cg = torch.randn((6, k_g), device=dev, dtype=torch.bfloat16)
    eager = gemv_mxfp6(w_tile, x=x_cg, kc=kc_g)
    torch.cuda.synchronize()
    y_cg = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            gemv_mxfp6(w_tile, x=x_cg, kc=kc_g, out=y_cg)
    graph.replay()
    torch.cuda.synchronize()
    if not torch.equal(y_cg.view(torch.int16), eager.view(torch.int16)):
        raise AssertionError("CUDA graph replay != eager for gemv_mxfp6")
    report["graph"]["mx6_M6"] = "bitwise_ok"

    # 4. Isolated GB10 TRUE COLD-DRAM microbenchmark (64 MiB L2 flush between every iteration)
    if run_bench or run_tune:
        try:
            import dense_gemv as dg_fp8
        except Exception:  # noqa: BLE001
            dg_fp8 = None

        # 64 MiB L2 flush buffer (> 2.6x GB10's 24 MiB L2)
        l2_flush = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=dev)
        core_bench_keys = [
            (5120, 1792),   # qkv_a
            (1280, 16384),  # wq_b
            (4096, 5120),   # wo_b
            (5120, 2304),   # shared_gu
            (1152, 5120),   # shared_dn
            (6144, 12800),  # engram_wkv_tp
            (5120, 64640),  # lm_head
            (15360, 5120),  # main_proj
        ]
        bench_shapes = [(k, n, CONFIGS[(k, n)][0], CONFIGS[(k, n)][1]) for k, n in core_bench_keys]

        for k, n, name, kc in bench_shapes:
            w_f8 = torch.randint(0, 120, (n, k), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            w_sc = torch.full((n, k // 32), 127, dtype=torch.uint8, device=dev)
            w_tile6, _ = pack_mxfp6(w_f8, w_sc, kc=kc)
            w_tile4, _ = pack_mxfp4(w_f8, w_sc, kc=kc)
            bytes_mx6 = int(w_tile6.numel())  # exact 6.25 bits/weight
            bytes_mx4 = int(w_tile4.numel())  # exact 4.25 bits/weight
            bytes_fp8 = n * k * 1.03125       # exact 8.25 bits/weight
            shape_res = {}

            dg_cfg = dg_fp8.CONFIGS.get((k, n)) if dg_fp8 is not None else None
            dg_sc = None
            dg_ext = None
            if dg_cfg is not None:
                try:
                    dg_ext = dg_fp8._ext()
                    dg_sc = dg_fp8.build_scales(w_sc, n, k, dg_cfg[1], dg_cfg[2])
                except Exception:  # noqa: BLE001
                    dg_ext = None

            if run_tune:
                x6 = torch.randn((6, k), device=dev, dtype=torch.bfloat16)
                y6 = torch.empty((6, n), device=dev, dtype=torch.bfloat16)
                tune_iters = 10 if n * k <= 100_000_000 else 7
                t_res = {"mx6_M6": _tune_shape_cold(w_tile6, x6, y6, n, k, kc, is_mx4=False, l2_flush=l2_flush, iters=tune_iters)}
                if (k, n) in DRAFT_MXFP4_CONFIGS:
                    t_res["mx4_M6"] = _tune_shape_cold(w_tile4, x6, y6, n, k, kc, is_mx4=True, l2_flush=l2_flush, iters=tune_iters)
                report["tune"][name] = t_res

            if run_bench:
                best_mx6_pl = None
                best_mx4_pl = None
                if run_tune and name in report["tune"]:
                    bm6 = report["tune"][name]["mx6_M6"]["best"]
                    if bm6 is not None:
                        best_mx6_pl = (bm6["W"], bm6["S"], 8, bm6["grid"], bm6["sa"])
                    bm4 = report["tune"][name].get("mx4_M6", {}).get("best")
                    if bm4 is not None:
                        best_mx4_pl = (bm4["W"], bm4["S"], 8, bm4["grid"], bm4["sa"])

                for m in (1, 6, 16, 24):
                    x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
                    y = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
                    iters = 15 if n * k <= 64_000_000 else 9
                    pl6 = best_mx6_pl if (m <= 8 and best_mx6_pl is not None) else None
                    us_mx6 = _bench_cold_us(
                        lambda pl=pl6: gemv_mxfp6(w_tile6, x=x, kc=kc, out=y, plan=pl), l2_flush, iters=iters
                    )
                    gbps_mx6 = (bytes_mx6 + m * k * 2 + m * n * 2) / (us_mx6 * 1e3)
                    entry = {"mx6_us": round(us_mx6, 2), "mx6_gbps": round(gbps_mx6, 1)}

                    if dg_ext is not None and dg_cfg is not None:
                        dg_pick = dg_fp8.pick(dg_cfg[3], m)
                        if dg_pick is not None:
                            dw, ds, dmr = dg_pick
                            dgrid = int(dg_ext.plan_grid(dw, ds, dg_cfg[1], dmr, dg_cfg[2], 0, n, k))
                            if dgrid >= 1:
                                us_fp8 = _bench_cold_us(
                                    lambda: dg_ext.gemv(
                                        x, None, None, w_f8.view(torch.uint8), dg_sc, dg_cfg[2], y,
                                        dw, ds, dg_cfg[1], dmr, dgrid, dg_fp8.PDL,
                                    ),
                                    l2_flush,
                                    iters=iters,
                                )
                                entry["fp8_us"] = round(us_fp8, 2)
                                entry["fp8_gbps"] = round((bytes_fp8 + m * k * 2 + m * n * 2) / (us_fp8 * 1e3), 1)
                                entry["speedup_vs_fp8"] = round(us_fp8 / us_mx6, 3)

                    if (k, n) in DRAFT_MXFP4_CONFIGS:
                        pl4 = best_mx4_pl if (m <= 8 and best_mx4_pl is not None) else None
                        us_mx4 = _bench_cold_us(
                            lambda pl=pl4: gemv_mxfp4(w_tile4, x=x, kc=kc, out=y, plan=pl), l2_flush, iters=iters
                        )
                        entry["mx4_us"] = round(us_mx4, 2)
                        entry["mx4_gbps"] = round((bytes_mx4 + m * k * 2 + m * n * 2) / (us_mx4 * 1e3), 1)
                        if "fp8_us" in entry:
                            entry["mx4_speedup_vs_fp8"] = round(entry["fp8_us"] / us_mx4, 3)
                    shape_res[f"M{m}"] = entry

                w_out, sc_out = _UNPACK_WS.get_views(dev, n, k, swizzle_128x4=True)
                us_unp = _bench_cold_us(
                    lambda: unpack_to_mxfp8(w_tile6, out_w=w_out, out_sc=sc_out, swizzle_128x4=True),
                    l2_flush,
                    iters=9,
                )
                shape_res["unpack_us"] = round(us_unp, 2)
                report["bench"][name] = shape_res
            del w_f8, w_sc, w_tile6, w_tile4, dg_sc

    print(f"[dense-gemv-mxfp6] self_test_gpu PASSED ({len(report['parity'])} parity checks)", flush=True)
    return report


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "--prebuild":
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("--prebuild", type=Path, required=True)
        ap.add_argument("--arch", default="121a")
        args = ap.parse_args(argv[1:])
        tag = source_tag()
        build(args.prebuild / tag, MODULE_PREFIX + tag, arch=args.arch, verbose=True)
        print(f"dense_gemv_mxfp6 prebuilt {args.prebuild / tag}")
        return 0
    if len(argv) >= 2 and argv[1] in ("--selftest", "--tune"):
        import json

        is_tune_only = argv[1] == "--tune"
        no_bench = ("--no-bench" in argv[2:]) or is_tune_only
        do_tune = is_tune_only or ("--tune" in argv[2:])
        res = self_test_gpu(run_bench=not no_bench, run_tune=do_tune)
        print(json.dumps(res, indent=2))
        return 0
    print(
        "usage: dense_gemv_mxfp6.py --prebuild DIR [--arch 121a] | --selftest [--no-bench] [--tune] | --tune",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
