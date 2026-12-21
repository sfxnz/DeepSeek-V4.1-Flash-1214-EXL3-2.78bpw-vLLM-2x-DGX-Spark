// SPDX-License-Identifier: MIT
//
// Blackwell sm_121a (GB10) dense MXFP6 (E2M3) and MXFP4 (E2M1) decode GEMV
// kernels, plus GPU pack (MXFP8/BF16 -> single contiguous w_tile) and fused
// lossless unpack (w_tile -> MXFP8 + linear or F8_128x4 swizzled scales).
//
// Credits and attributions:
// - Streaming S-stage cp.async ring, SW=2 activation staging warps, swap-AB
//   block-scaled MMA dispatch, and XS_SWZ128X4 / XS_DG_PACKED activation modes
//   adapted from this repository's docker/patch/dense_gemv_kernel.cu (MIT).
// - FlashInfer activation quantization PTX helpers (float_to_ue8m0,
//   ue8m0_to_inv_scale, bf16x2_to_e4m3x2) and F8_128x4 swizzle indexing from
//   flashinfer-ai/flashinfer (Apache-2.0) and vLLM (Apache-2.0).
// - Blackwell sm_120a/sm_121a kind::mxf8f6f4 E2M3/E2M1 register container rules
//   verified against PTX ISA 8.7+ and hardware probes (E2M3 in bits [5:0],
//   E2M1 in central bits [5:2] with zeroed bits [1:0] and [7:6]).
//
// Single-buffer contiguous tile-packed weight layouts (lane-aligned kblock-major):
//   A 16-row tile (rows tile*16 .. tile*16+15) is stored sequentially in
//   kblock order (kb = 0 .. K/32 - 1), which is algebraically identical to
//   [N/16, K/KC, KBS * KB_BYTES] for EVERY KC multiple of 32 (span*KBS + j = kb).
//   Each CTA warp streams ONE contiguous 128B-coalesced DRAM burst per tile-span
//   via a single linear cp.async16 loop with zero row striding and zero bank
//   conflicts on LDS.32:
//
//   MXFP6 (6.25 bpw, 0.758x MXFP8 bytes): KB_BYTES = 400 B (= 25 x 16 B)
//     w_tile [N/16, K/KC, KBS * 400] uint8 (6400 B for KC=512, 8000 B for KC=640,
//                                           4800 B for KC=384; all % 64 == 0):
//     Per kblock (32 K-elements x 16 rows, tid = r*4 + q in 0..31, r=0..7, q=0..3):
//       [0..127]   lo_r0[tid] (uint32): low 16b = lo(r, 4q..4q+3),
//                                       high 16b = lo(r, 16+4q..16+4q+3)
//       [128..255] lo_r8[tid] (uint32): low 16b = lo(r+8, 4q..4q+3),
//                                       high 16b = lo(r+8, 16+4q..16+4q+3)
//       [256..383] hi4[tid]   (uint32): 4 bytes [hi(r,q), hi(r+8,q),
//                                                hi(r,q+4), hi(r+8,q+4)]
//       [384..399] sc[0..15]  (uint8):  UE8M0 scale for rows 0..15 of tile
//
//   MXFP4 (4.25 bpw, 0.515x MXFP8 bytes): KB_BYTES = 272 B (= 17 x 16 B)
//     w_tile [N/16, K/KC, KBS * 272] uint8 (4352 B for KC=512, 5440 B for KC=640,
//                                           3264 B for KC=384; all % 64 == 0):
//     Per kblock (32 K-elements x 16 rows, tid = r*4 + q in 0..31):
//       [0..127]   fp4_r0[tid] (uint32): low 16b = fp4(r, 4q..4q+3),
//                                        high 16b = fp4(r, 16+4q..16+4q+3)
//       [128..255] fp4_r8[tid] (uint32): low 16b = fp4(r+8, 4q..4q+3),
//                                        high 16b = fp4(r+8, 16+4q..16+4q+3)
//       [256..271] sc[0..15]   (uint8):  UE8M0 scale for rows 0..15 of tile

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace dsv41_gemv_mx6 {

enum InMode : int { IN_BF16 = 0, IN_QUANT = 1 };
enum XsMode : int { XS_SWZ128X4 = 0, XS_DG_PACKED = 1 };

constexpr int kKbBytesMx6 = 400;  // 128B lo_r0 + 128B lo_r8 + 128B hi4 + 16B sc
constexpr int kKbBytesMx4 = 272;  // 128B fp4_r0 + 128B fp4_r8 + 16B sc

struct ParamsTile {
  const uint8_t* w_tile;   // Single contiguous tile-packed weight+scale buffer
  const __nv_bfloat16* x;  // IN_BF16: [M, K], row stride ldx elements
  const uint8_t* xq;       // IN_QUANT: e4m3 [M, K] per group, row stride ldxq bytes
  const uint8_t* xs;       // IN_QUANT: scales (XS_SWZ128X4 or XS_DG_PACKED)
  __nv_bfloat16* y;        // [M, N], row stride ldy elements
  int M, N, K;
  int ldx, ldxq, ldy;
  int G;
  long long xq_gstride;
  int xs_mode, xs_tal;
  long long xs_gstride;
};

// ---------------------------------------------------------------------------
// Low-level PTX primitives (sm_121a / Blackwell)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

// Hardware Blackwell sm_121a block-scaled MMA: E2M3 (A, bits [5:0]/byte) x E4M3 (B).
__device__ __forceinline__ void mma_mxf6_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                              uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0),
        "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// Hardware Blackwell sm_121a block-scaled MMA: E2M1 (A, bits [5:2]/byte, [1:0]=0) x E4M3 (B).
__device__ __forceinline__ void mma_mxf4_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                              uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0),
        "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// Reconstruct 4 E2M3 weights (each in bits [5:0] of a byte, bits [7:6] = 0)
// from the low 16b (USE_HI16=false) or high 16b (USE_HI16=true) of a 32-bit
// lane-aligned lo word plus its 8-bit hi quad byte.
template <bool USE_HI16>
__device__ __forceinline__ uint32_t unpack_e2m3_4_word(uint32_t lo32, uint32_t hi8) {
  const uint32_t lo_dup = __byte_perm(lo32, 0u, USE_HI16 ? 0x3322u : 0x1100u);
  const uint32_t lo = (lo_dup & 0x000F000Fu) | ((lo_dup >> 4) & 0x0F000F00u);
  const uint32_t hi =
      (((hi8 & 0x33u) * 0x00010010u) & 0x00300030u) | (((hi8 & 0xCCu) * 0x00400400u) & 0x30003000u);
  return lo | hi;
}

// Reconstruct 4 E2M1 weights in central bits [5:2] of each byte (bits [1:0]=0, [7:6]=0)
// from the low 16b (USE_HI16=false) or high 16b (USE_HI16=true) of a 32-bit fp4 word.
template <bool USE_HI16>
__device__ __forceinline__ uint32_t unpack_e2m1_4_word(uint32_t fp4_32) {
  const uint32_t dup = __byte_perm(fp4_32, 0u, USE_HI16 ? 0x3322u : 0x1100u);
  return ((dup << 2) & 0x003C003Cu) | ((dup >> 2) & 0x3C003C00u);
}

// FlashInfer quantization_cute_dsl_utils.float_to_ue8m0_fast.
__device__ __forceinline__ uint32_t float_to_ue8m0(float v) {
  uint32_t r;
  asm("{\n"
      ".reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf;\n"
      ".reg .u32 bits, exp_biased, mantissa, bump, result;\n"
      "setp.le.f32 p_zero, %1, 0f00000000;\n"
      "mov.b32 bits, %1;\n"
      "shr.b32 exp_biased, bits, 23;\n"
      "and.b32 exp_biased, exp_biased, 255;\n"
      "and.b32 mantissa, bits, 0x7FFFFF;\n"
      "setp.ne.u32 p_has_mant, mantissa, 0;\n"
      "selp.u32 bump, 1, 0, p_has_mant;\n"
      "setp.eq.u32 p_exp_zero, exp_biased, 0;\n"
      "setp.le.u32 p_tiny_sub, mantissa, 0x400000;\n"
      "and.pred p_tiny_sub, p_exp_zero, p_tiny_sub;\n"
      "@p_tiny_sub mov.u32 bump, 0;\n"
      "add.u32 result, exp_biased, bump;\n"
      "setp.gt.u32 p_ovf, result, 254;\n"
      "selp.u32 result, 254, result, p_ovf;\n"
      "selp.u32 %0, 0, result, p_zero;\n"
      "}\n"
      : "=r"(r)
      : "f"(v));
  return r;
}

// FlashInfer ue8m0_to_inv_scale_fast: 2^(127 - ue8m0), 0 for ue8m0 == 0.
__device__ __forceinline__ float ue8m0_to_inv_scale(uint32_t ue) {
  float r;
  asm("{\n"
      ".reg .s32 new_exp;\n"
      ".reg .b32 float_bits;\n"
      ".reg .pred p_zero;\n"
      "setp.eq.u32 p_zero, %1, 0;\n"
      "sub.s32 new_exp, 254, %1;\n"
      "max.s32 new_exp, new_exp, 0;\n"
      "shl.b32 float_bits, new_exp, 23;\n"
      "mov.b32 %0, float_bits;\n"
      "@p_zero mov.b32 %0, 0;\n"
      "}\n"
      : "=f"(r)
      : "r"(ue));
  return r;
}

// FlashInfer bfloat2_to_fp8x2_scaled: two bf16 -> two e4m3 (low byte = low bf16).
__device__ __forceinline__ uint32_t bf16x2_to_e4m3x2(uint32_t bf2, float inv) {
  uint32_t r;
  asm("{\n"
      ".reg .b32 lo, hi;\n"
      ".reg .f32 f0, f1;\n"
      ".reg .b16 fp8_pair;\n"
      "and.b32 lo, %1, 0xFFFF;\n"
      "shr.b32 hi, %1, 16;\n"
      "shl.b32 lo, lo, 16;\n"
      "shl.b32 hi, hi, 16;\n"
      "mov.b32 f0, lo;\n"
      "mov.b32 f1, hi;\n"
      "mul.f32 f0, f0, %2;\n"
      "mul.f32 f1, f1, %2;\n"
      "min.f32 f0, f0, 0f43E00000;\n"
      "max.f32 f0, f0, 0fC3E00000;\n"
      "min.f32 f1, f1, 0f43E00000;\n"
      "max.f32 f1, f1, 0fC3E00000;\n"
      "cvt.rn.satfinite.e4m3x2.f32 fp8_pair, f1, f0;\n"
      "cvt.u32.u16 %0, fp8_pair;\n"
      "}\n"
      : "=r"(r)
      : "r"(bf2), "f"(inv));
  return r;
}

__device__ __forceinline__ float bf16x2_absmax(uint32_t v) {
  float lo = __uint_as_float((v & 0x7FFFu) << 16);
  float hi = __uint_as_float(v & 0x7FFF0000u);
  return fmaxf(lo, hi);
}

// 128x4-swizzled scale offset (vLLM swizzle_mxfp8_scale / FlashInfer layout_128x4).
__device__ __forceinline__ int swz_offset(int row, int kb, int nkt) {
  return ((row >> 7) * nkt + (kb >> 2)) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (kb & 3);
}

// ---------------------------------------------------------------------------
// Scalar format conversion helpers (exact RN ties-to-even) for pack & unpack
// ---------------------------------------------------------------------------

// Decode IEEE FP8 E4M3FN byte to FP32 (bias=7, no inf, 0x7F/0xFF -> 0.0f).
__device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
  const uint32_t s = (b >> 7) & 1u;
  const uint32_t e = (b >> 3) & 0xFu;
  const uint32_t m = b & 0x7u;
  if (e == 15u && m == 7u) return 0.0f;
  float val;
  if (e == 0u) {
    val = static_cast<float>(m) * (1.0f / 512.0f);  // m * 2^-9
  } else {
    const uint32_t bits = ((e + 120u) << 23) | (m << 20);
    val = __uint_as_float(bits);
  }
  return s ? -val : val;
}

__device__ __constant__ uint8_t kE2M3ToE4M3Lut[32] = {
    0x00, 0x20, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36,  // e=0: 0, 0.125 .. 0.875
    0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D, 0x3E, 0x3F,  // e=1: 1.0 .. 1.875
    0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,  // e=2: 2.0 .. 3.75
    0x48, 0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F,  // e=3: 4.0 .. 7.5
};

__device__ __constant__ uint8_t kE2M1ToE4M3Lut[8] = {
    0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,  // 0, 0.5, 1, 1.5, 2, 3, 4, 6
};

// Exact RN ties-to-even FP32 -> 6-bit E2M3 (s[5] e[4:3] m[2:0], bias=1, max=7.5).
__device__ __forceinline__ uint32_t f32_to_e2m3_rn(float v) {
  const uint32_t bits = __float_as_uint(v);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN -> 0
  const uint32_t sign = (bits >> 26) & 0x20u;
  float a = fabsf(v);
  if (a > 7.5f) a = 7.5f;
  uint32_t code;
  if (a < 1.0f) {
    code = static_cast<uint32_t>(__float2int_rn(a * 8.0f));
  } else if (a < 2.0f) {
    code = 8u + static_cast<uint32_t>(__float2int_rn((a - 1.0f) * 8.0f));
  } else if (a < 4.0f) {
    code = 16u + static_cast<uint32_t>(__float2int_rn((a - 2.0f) * 4.0f));
  } else {
    code = 24u + static_cast<uint32_t>(__float2int_rn((a - 4.0f) * 2.0f));
  }
  return sign | (code & 0x1Fu);
}

// Exact RN ties-to-even FP32 -> 4-bit E2M1 (s[3] e[2:1] m[0], bias=1, max=6.0).
// All 7 rounding midpoints (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0) are exact in FP32.
__device__ __forceinline__ uint32_t f32_to_e2m1_rn(float v) {
  const uint32_t bits = __float_as_uint(v);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN -> 0
  const uint32_t sign = (bits >> 28) & 0x8u;
  const float a = fabsf(v);
  uint32_t code;
  if (a <= 0.25f) {
    code = 0u;
  } else if (a < 0.75f) {
    code = 1u;
  } else if (a <= 1.25f) {
    code = 2u;
  } else if (a < 1.75f) {
    code = 3u;
  } else if (a <= 2.5f) {
    code = 4u;
  } else if (a < 3.5f) {
    code = 5u;
  } else if (a <= 5.0f) {
    code = 6u;
  } else {
    code = 7u;
  }
  return sign | code;
}

// Lossless E2M3 (6-bit) -> E4M3FN (8-bit): every E2M3 value is an exact E4M3FN value.
__device__ __forceinline__ uint8_t e2m3_to_e4m3fn(uint32_t c) {
  const uint8_t s = static_cast<uint8_t>((c & 0x20u) << 2);
  return static_cast<uint8_t>(s | kE2M3ToE4M3Lut[c & 0x1Fu]);
}

// Lossless E2M1 (4-bit) -> E4M3FN (8-bit): every E2M1 value is an exact E4M3FN value.
__device__ __forceinline__ uint8_t e2m1_to_e4m3fn(uint32_t c) {
  const uint8_t s = static_cast<uint8_t>((c & 0x8u) << 4);
  return static_cast<uint8_t>(s | kE2M1ToE4M3Lut[c & 0x7u]);
}

__device__ __forceinline__ uint32_t e2m3_to_e4m3fn_smem(uint32_t c, const uint32_t* __restrict__ s_lut) {
  return ((c & 0x20u) << 2) | s_lut[c & 0x1Fu];
}

__device__ __forceinline__ uint32_t pack4_e2m3_to_e4m3_smem(
    uint32_t lo16, uint32_t hi8, const uint32_t* __restrict__ s_lut) {
  const uint32_t c0 = (lo16 & 0xFu) | ((hi8 & 0x3u) << 4);
  const uint32_t c1 = ((lo16 >> 4) & 0xFu) | (((hi8 >> 2) & 0x3u) << 4);
  const uint32_t c2 = ((lo16 >> 8) & 0xFu) | (((hi8 >> 4) & 0x3u) << 4);
  const uint32_t c3 = ((lo16 >> 12) & 0xFu) | (((hi8 >> 6) & 0x3u) << 4);
  return e2m3_to_e4m3fn_smem(c0, s_lut) | (e2m3_to_e4m3fn_smem(c1, s_lut) << 8) |
         (e2m3_to_e4m3fn_smem(c2, s_lut) << 16) | (e2m3_to_e4m3fn_smem(c3, s_lut) << 24);
}

__device__ __forceinline__ uint32_t pack4_e2m3_to_e4m3(uint32_t lo16, uint32_t hi8) {
  const uint32_t c0 = (lo16 & 0xFu) | ((hi8 & 0x3u) << 4);
  const uint32_t c1 = ((lo16 >> 4) & 0xFu) | (((hi8 >> 2) & 0x3u) << 4);
  const uint32_t c2 = ((lo16 >> 8) & 0xFu) | (((hi8 >> 4) & 0x3u) << 4);
  const uint32_t c3 = ((lo16 >> 12) & 0xFu) | (((hi8 >> 6) & 0x3u) << 4);
  return static_cast<uint32_t>(e2m3_to_e4m3fn(c0)) | (static_cast<uint32_t>(e2m3_to_e4m3fn(c1)) << 8) |
         (static_cast<uint32_t>(e2m3_to_e4m3fn(c2)) << 16) | (static_cast<uint32_t>(e2m3_to_e4m3fn(c3)) << 24);
}

__device__ __forceinline__ uint32_t pack4_e2m1_to_e4m3(uint32_t fp4_16) {
  return static_cast<uint32_t>(e2m1_to_e4m3fn(fp4_16 & 0xFu)) |
         (static_cast<uint32_t>(e2m1_to_e4m3fn((fp4_16 >> 4) & 0xFu)) << 8) |
         (static_cast<uint32_t>(e2m1_to_e4m3fn((fp4_16 >> 8) & 0xFu)) << 16) |
         (static_cast<uint32_t>(e2m1_to_e4m3fn((fp4_16 >> 12) & 0xFu)) << 24);
}

// ---------------------------------------------------------------------------
// Pack kernels: MXFP8 / BF16 -> single contiguous lane-aligned w_tile
// ---------------------------------------------------------------------------

// One warp processes one 32-element row group (row n, k-block kb), scheduled in
// (tile, kb, row_in_tile) order so 16 consecutive warps write the same 400B block.
// SRC_BF16=false: w_src is uint8 e4m3 [N, K], w_sc is uint8 UE8M0 ([N, KB] or [N/32, KB]).
// SRC_BF16=true:  w_src is __nv_bfloat16 [N, K], w_sc unused.
template <bool SRC_BF16>
__global__ void mxfp8_to_mxfp6_pack_kernel(
    const void* __restrict__ w_src,
    const uint8_t* __restrict__ w_sc,
    uint8_t* __restrict__ w_tile,
    int N,
    int K,
    int sc_is_2d_block) {
  const int KB = K >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t total_warps = static_cast<int64_t>(N) * KB;
  const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;

  for (int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; wid < total_warps;
       wid += warp_stride) {
    const int row_in_tile = static_cast<int>(wid & 15);
    const int64_t tkb = wid >> 4;
    const int tile = static_cast<int>(tkb / KB);
    const int kb = static_cast<int>(tkb - static_cast<int64_t>(tile) * KB);
    const int n = (tile << 4) + row_in_tile;
    const int k = (kb << 5) + lane;

    float v_raw;
    int src_ue = 127;
    if constexpr (SRC_BF16) {
      const auto* ptr = reinterpret_cast<const __nv_bfloat16*>(w_src);
      v_raw = __bfloat162float(ptr[static_cast<int64_t>(n) * K + k]);
    } else {
      const auto* ptr = reinterpret_cast<const uint8_t*>(w_src);
      v_raw = e4m3fn_to_f32(ptr[static_cast<int64_t>(n) * K + k]);
      const int sc_row = sc_is_2d_block ? (n >> 5) : n;
      src_ue = static_cast<int>(w_sc[static_cast<int64_t>(sc_row) * KB + kb]);
    }

    float amax = fabsf(v_raw);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    int dst_ue;
    float v_scaled;
    if (amax <= 0.0f) {
      dst_ue = 0;
      v_scaled = 0.0f;
    } else if constexpr (SRC_BF16) {
      dst_ue = static_cast<int>(float_to_ue8m0(__fdiv_rn(amax, 7.5f)));
      // Exact 2^(127 - dst_ue) for all dst_ue in [0, 254] via ldexpf (no subnormal flush).
      v_scaled = ldexpf(v_raw, 127 - dst_ue);
    } else {
      // Combine exponents before scaling to avoid FP32 overflow at large src_ue.
      const int delta_ue = static_cast<int>(float_to_ue8m0(__fdiv_rn(amax, 7.5f))) - 127;
      dst_ue = src_ue + delta_ue;
      if (dst_ue < 0) dst_ue = 0;
      if (dst_ue > 254) dst_ue = 254;
      v_scaled = ldexpf(v_raw, src_ue - dst_ue);
    }

    const uint32_t code = f32_to_e2m3_rn(v_scaled);
    const uint32_t lo_nib = code & 0xFu;
    const uint32_t hi_bits = (code >> 4) & 0x3u;

    // Combine low 4-bit nibbles into lane-aligned 32-bit words:
    // low 16b = k[4q..4q+3], high 16b = k[16+4q..16+4q+3] for lanes 0, 4, 8, 12 (q = lane >> 2).
    const uint32_t lo_odd = __shfl_down_sync(0xFFFFFFFFu, lo_nib, 1);
    const uint32_t lo_byte = lo_nib | (lo_odd << 4);
    const uint32_t lo_next = __shfl_down_sync(0xFFFFFFFFu, lo_byte, 2);
    const uint32_t lo16 = lo_byte | (lo_next << 8);
    const uint32_t lo16_hi = __shfl_down_sync(0xFFFFFFFFu, lo16, 16);
    const uint32_t lo32 = lo16 | (lo16_hi << 16);

    // Combine high 2-bit pairs into quad bytes for k[4q..4q+3] and k[16+4q..16+4q+3].
    const uint32_t h1 = __shfl_down_sync(0xFFFFFFFFu, hi_bits, 1);
    const uint32_t h2 = __shfl_down_sync(0xFFFFFFFFu, hi_bits, 2);
    const uint32_t h3 = __shfl_down_sync(0xFFFFFFFFu, hi_bits, 3);
    const uint32_t hi_byte = hi_bits | (h1 << 2) | (h2 << 4) | (h3 << 6);
    const uint32_t hi_byte_hi = __shfl_down_sync(0xFFFFFFFFu, hi_byte, 16);

    uint8_t* dst = w_tile + (static_cast<int64_t>(tile) * KB + kb) * kKbBytesMx6;
    if (lane < 16 && (lane & 3) == 0) {
      const int r = row_in_tile & 7;
      const int is_upper = row_in_tile >> 3;
      const int q = lane >> 2;
      const int tid_mma = (r << 2) | q;
      *reinterpret_cast<uint32_t*>(dst + (is_upper ? 128 : 0) + (tid_mma << 2)) = lo32;
      dst[256 + (tid_mma << 2) + is_upper] = static_cast<uint8_t>(hi_byte);
      dst[256 + (tid_mma << 2) + 2 + is_upper] = static_cast<uint8_t>(hi_byte_hi);
    }
    if (lane == 0) {
      dst[384 + row_in_tile] = static_cast<uint8_t>(dst_ue);
    }
  }
}

template <bool SRC_BF16>
__global__ void mxfp8_to_mxfp4_pack_kernel(
    const void* __restrict__ w_src,
    const uint8_t* __restrict__ w_sc,
    uint8_t* __restrict__ w_tile,
    int N,
    int K,
    int sc_is_2d_block) {
  const int KB = K >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t total_warps = static_cast<int64_t>(N) * KB;
  const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;

  for (int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; wid < total_warps;
       wid += warp_stride) {
    const int row_in_tile = static_cast<int>(wid & 15);
    const int64_t tkb = wid >> 4;
    const int tile = static_cast<int>(tkb / KB);
    const int kb = static_cast<int>(tkb - static_cast<int64_t>(tile) * KB);
    const int n = (tile << 4) + row_in_tile;
    const int k = (kb << 5) + lane;

    float v_raw;
    int src_ue = 127;
    if constexpr (SRC_BF16) {
      const auto* ptr = reinterpret_cast<const __nv_bfloat16*>(w_src);
      v_raw = __bfloat162float(ptr[static_cast<int64_t>(n) * K + k]);
    } else {
      const auto* ptr = reinterpret_cast<const uint8_t*>(w_src);
      v_raw = e4m3fn_to_f32(ptr[static_cast<int64_t>(n) * K + k]);
      const int sc_row = sc_is_2d_block ? (n >> 5) : n;
      src_ue = static_cast<int>(w_sc[static_cast<int64_t>(sc_row) * KB + kb]);
    }

    float amax = fabsf(v_raw);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    int dst_ue;
    float v_scaled;
    if (amax <= 0.0f) {
      dst_ue = 0;
      v_scaled = 0.0f;
    } else if constexpr (SRC_BF16) {
      dst_ue = static_cast<int>(float_to_ue8m0(__fdiv_rn(amax, 6.0f)));
      v_scaled = ldexpf(v_raw, 127 - dst_ue);
    } else {
      const int delta_ue = static_cast<int>(float_to_ue8m0(__fdiv_rn(amax, 6.0f))) - 127;
      dst_ue = src_ue + delta_ue;
      if (dst_ue < 0) dst_ue = 0;
      if (dst_ue > 254) dst_ue = 254;
      v_scaled = ldexpf(v_raw, src_ue - dst_ue);
    }

    const uint32_t code = f32_to_e2m1_rn(v_scaled);
    const uint32_t odd = __shfl_down_sync(0xFFFFFFFFu, code, 1);
    const uint32_t fp4_byte = code | (odd << 4);
    const uint32_t fp4_next = __shfl_down_sync(0xFFFFFFFFu, fp4_byte, 2);
    const uint32_t fp4_16 = fp4_byte | (fp4_next << 8);
    const uint32_t fp4_16_hi = __shfl_down_sync(0xFFFFFFFFu, fp4_16, 16);
    const uint32_t fp4_32 = fp4_16 | (fp4_16_hi << 16);

    uint8_t* dst = w_tile + (static_cast<int64_t>(tile) * KB + kb) * kKbBytesMx4;
    if (lane < 16 && (lane & 3) == 0) {
      const int r = row_in_tile & 7;
      const int is_upper = row_in_tile >> 3;
      const int q = lane >> 2;
      const int tid_mma = (r << 2) | q;
      *reinterpret_cast<uint32_t*>(dst + (is_upper ? 128 : 0) + (tid_mma << 2)) = fp4_32;
    }
    if (lane == 0) {
      dst[256 + row_in_tile] = static_cast<uint8_t>(dst_ue);
    }
  }
}

// ---------------------------------------------------------------------------
// Fused unpack kernels: w_tile -> MXFP8 (lossless E4M3FN + linear/F8_128x4 scales)
// ---------------------------------------------------------------------------

// Fast path (KB % 4 == 0, 16B-aligned w_f8_out, 4B-aligned w_sc_out):
// One warp unpacks 4 consecutive kblocks (16 rows x 128 cols = 2 KiB FP8 + 16x4B scales)
// through a bank-conflict-free XOR-swizzled smem staging tile and emits full 128B cache-line
// uint4 stores plus packed 4-byte uint32 scale stores.
template <bool SWIZZLE_128X4, int kWarpsPerBlock>
__global__ void mxfp6_to_mxfp8_unpack_vec4_kernel(
    const uint8_t* __restrict__ w_tile,
    uint8_t* __restrict__ w_f8_out,
    uint8_t* __restrict__ w_sc_out,
    int N,
    int K) {
  __shared__ uint32_t s_lut[32];
  __shared__ alignas(16) uint32_t smem_out[kWarpsPerBlock][16][32];

  if (threadIdx.x < 32) {
    s_lut[threadIdx.x] = kE2M3ToE4M3Lut[threadIdx.x];
  }
  __syncthreads();

  const int KB = K >> 5;
  const int nkt = KB >> 2;
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int row_off = lane >> 3;
  const int col_u4 = lane & 7;
  const int64_t total_quads = static_cast<int64_t>(N >> 4) * nkt;
  const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;

  for (int64_t qid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; qid < total_quads;
       qid += warp_stride) {
    const int tile = static_cast<int>(qid / nkt);
    const int kb_quad = static_cast<int>(qid - static_cast<int64_t>(tile) * nkt);
    const int64_t base_kb = static_cast<int64_t>(tile) * KB + (kb_quad << 2);
    const uint8_t* src_base = w_tile + base_kb * kKbBytesMx6;

    uint32_t sc_pack = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint8_t* src = src_base + j * kKbBytesMx6;
      const uint32_t lo0 = *reinterpret_cast<const uint32_t*>(src + (lane << 2));
      const uint32_t lo8 = *reinterpret_cast<const uint32_t*>(src + 128 + (lane << 2));
      const uint32_t hi4 = *reinterpret_cast<const uint32_t*>(src + 256 + (lane << 2));

      const uint32_t u0 = pack4_e2m3_to_e4m3_smem(lo0 & 0xFFFFu, hi4 & 0xFFu, s_lut);
      const uint32_t u1 = pack4_e2m3_to_e4m3_smem(lo0 >> 16, (hi4 >> 16) & 0xFFu, s_lut);
      const uint32_t u2 = pack4_e2m3_to_e4m3_smem(lo8 & 0xFFFFu, (hi4 >> 8) & 0xFFu, s_lut);
      const uint32_t u3 = pack4_e2m3_to_e4m3_smem(lo8 >> 16, hi4 >> 24, s_lut);

      // XOR-swizzle 16B chunk index by (row & 7) for conflict-free STS.32 and LDS.128.
      const int c0 = ((j << 1) ^ r) << 2;
      const int c1 = (((j << 1) | 1) ^ r) << 2;
      smem_out[warp_id][r][c0 + q] = u0;
      smem_out[warp_id][r][c1 + q] = u1;
      smem_out[warp_id][r + 8][c0 + q] = u2;
      smem_out[warp_id][r + 8][c1 + q] = u3;

      if (lane < 16) {
        sc_pack |= static_cast<uint32_t>(src[384 + lane]) << (j << 3);
      }
    }
    __syncwarp();

    const int row_base = tile << 4;
    const int col_base = kb_quad << 7;
#pragma unroll
    for (int row_chunk = 0; row_chunk < 4; ++row_chunk) {
      const int row_in_tile = (row_chunk << 2) + row_off;
      const int swz_u4 = col_u4 ^ (row_in_tile & 7);
      const uint4 v = reinterpret_cast<const uint4*>(smem_out[warp_id][row_in_tile])[swz_u4];
      reinterpret_cast<uint4*>(
          w_f8_out + static_cast<int64_t>(row_base + row_in_tile) * K + col_base)[col_u4] = v;
    }
    __syncwarp();

    if (lane < 16) {
      const int row = row_base + lane;
      if constexpr (SWIZZLE_128X4) {
        *reinterpret_cast<uint32_t*>(w_sc_out + swz_offset(row, kb_quad << 2, nkt)) = sc_pack;
      } else {
        *reinterpret_cast<uint32_t*>(w_sc_out + static_cast<int64_t>(row) * KB + (kb_quad << 2)) = sc_pack;
      }
    }
  }
}

// Generic fallback (arbitrary K % 32 == 0 or unaligned outputs):
// One warp unpacks one (tile, kb) 400B MXFP6 block into 16x32 E4M3FN bytes + 16 scales.
template <bool SWIZZLE_128X4>
__global__ void mxfp6_to_mxfp8_unpack_kernel(
    const uint8_t* __restrict__ w_tile,
    uint8_t* __restrict__ w_f8_out,
    uint8_t* __restrict__ w_sc_out,
    int N,
    int K) {
  __shared__ uint32_t s_lut[32];
  if (threadIdx.x < 32) {
    s_lut[threadIdx.x] = kE2M3ToE4M3Lut[threadIdx.x];
  }
  __syncthreads();

  const int KB = K >> 5;
  const int nkt = (KB + 3) >> 2;
  const int K4 = K >> 2;
  const int lane = threadIdx.x & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int64_t total_warps = static_cast<int64_t>(N >> 4) * KB;
  const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  auto* out_u32 = reinterpret_cast<uint32_t*>(w_f8_out);

  for (int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; wid < total_warps;
       wid += warp_stride) {
    const int tile = static_cast<int>(wid / KB);
    const int kb = static_cast<int>(wid - static_cast<int64_t>(tile) * KB);
    const uint8_t* src = w_tile + wid * kKbBytesMx6;

    const uint32_t lo0 = *reinterpret_cast<const uint32_t*>(src + (lane << 2));
    const uint32_t lo8 = *reinterpret_cast<const uint32_t*>(src + 128 + (lane << 2));
    const uint32_t hi4 = *reinterpret_cast<const uint32_t*>(src + 256 + (lane << 2));

    const int n0 = (tile << 4) + r;
    const int n8 = n0 + 8;
    const int k4 = (kb << 3) + q;
    out_u32[static_cast<int64_t>(n0) * K4 + k4] = pack4_e2m3_to_e4m3_smem(lo0 & 0xFFFFu, hi4 & 0xFFu, s_lut);
    out_u32[static_cast<int64_t>(n0) * K4 + k4 + 4] = pack4_e2m3_to_e4m3_smem(lo0 >> 16, (hi4 >> 16) & 0xFFu, s_lut);
    out_u32[static_cast<int64_t>(n8) * K4 + k4] = pack4_e2m3_to_e4m3_smem(lo8 & 0xFFFFu, (hi4 >> 8) & 0xFFu, s_lut);
    out_u32[static_cast<int64_t>(n8) * K4 + k4 + 4] = pack4_e2m3_to_e4m3_smem(lo8 >> 16, hi4 >> 24, s_lut);

    if (lane < 16) {
      const uint8_t sc = src[384 + lane];
      const int row = (tile << 4) + lane;
      if constexpr (SWIZZLE_128X4) {
        w_sc_out[swz_offset(row, kb, nkt)] = sc;
      } else {
        w_sc_out[static_cast<int64_t>(row) * KB + kb] = sc;
      }
    }
  }
}

// One warp unpacks one (tile, kb) 272B MXFP4 block into 16x32 E4M3FN bytes + 16 scales.
template <bool SWIZZLE_128X4>
__global__ void mxfp4_to_mxfp8_unpack_kernel(
    const uint8_t* __restrict__ w_tile,
    uint8_t* __restrict__ w_f8_out,
    uint8_t* __restrict__ w_sc_out,
    int N,
    int K) {
  const int KB = K >> 5;
  const int nkt = (KB + 3) >> 2;
  const int K4 = K >> 2;
  const int lane = threadIdx.x & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int64_t total_warps = static_cast<int64_t>(N >> 4) * KB;
  const int64_t warp_stride = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
  auto* out_u32 = reinterpret_cast<uint32_t*>(w_f8_out);

  for (int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; wid < total_warps;
       wid += warp_stride) {
    const int tile = static_cast<int>(wid / KB);
    const int kb = static_cast<int>(wid - static_cast<int64_t>(tile) * KB);
    const uint8_t* src = w_tile + wid * kKbBytesMx4;

    const uint32_t fp4_0 = *reinterpret_cast<const uint32_t*>(src + (lane << 2));
    const uint32_t fp4_8 = *reinterpret_cast<const uint32_t*>(src + 128 + (lane << 2));

    const int n0 = (tile << 4) + r;
    const int n8 = n0 + 8;
    const int k4 = (kb << 3) + q;
    out_u32[static_cast<int64_t>(n0) * K4 + k4] = pack4_e2m1_to_e4m3(fp4_0 & 0xFFFFu);
    out_u32[static_cast<int64_t>(n0) * K4 + k4 + 4] = pack4_e2m1_to_e4m3(fp4_0 >> 16);
    out_u32[static_cast<int64_t>(n8) * K4 + k4] = pack4_e2m1_to_e4m3(fp4_8 & 0xFFFFu);
    out_u32[static_cast<int64_t>(n8) * K4 + k4 + 4] = pack4_e2m1_to_e4m3(fp4_8 >> 16);

    if (lane < 16) {
      const uint8_t sc = src[256 + lane];
      const int row = (tile << 4) + lane;
      if constexpr (SWIZZLE_128X4) {
        w_sc_out[swz_offset(row, kb, nkt)] = sc;
      } else {
        w_sc_out[static_cast<int64_t>(row) * KB + kb] = sc;
      }
    }
  }
}

// Zero F8_128x4 swizzled tail padding cells (only launched when N % 128 != 0 or KB % 4 != 0).
__global__ void zero_swz_tail_kernel(uint8_t* __restrict__ w_sc_out, int N, int KB) {
  const int n_pad = ((N + 127) >> 7) << 7;
  const int nkt = (KB + 3) >> 2;
  const int kb_pad = nkt << 2;
  const int64_t total = static_cast<int64_t>(n_pad) * kb_pad;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int n = static_cast<int>(idx / kb_pad);
    const int kb = static_cast<int>(idx - static_cast<int64_t>(n) * kb_pad);
    if (n >= N || kb >= KB) {
      w_sc_out[swz_offset(n, kb, nkt)] = 0;
    }
  }
}

// ---------------------------------------------------------------------------
// Activation staging helpers (identical ABI to dense_gemv_kernel.cu)
// ---------------------------------------------------------------------------

template <int NBS>
struct ActRegs {
  uint4 v[NBS];
  uint32_t ue[NBS];
};

template <int IN_MODE, int NBS, int KBS>
__device__ __forceinline__ void act_load(const ParamsTile& p, ActRegs<NBS>& ar, int span, int tid, int nthr, int g) {
  const int subs = p.M * KBS * 4;
  const int KB = p.K >> 5;
#pragma unroll
  for (int j = 0; j < NBS; ++j) {
    const int i = tid + j * nthr;
    ar.v[j] = make_uint4(0, 0, 0, 0);
    ar.ue[j] = 127;
    if (i < subs) {
      const int m = i / (KBS * 4), rem = i - m * (KBS * 4);
      const int kb = span * KBS + (rem >> 2), t = rem & 3;
      if constexpr (IN_MODE == IN_BF16) {
        ar.v[j] = *reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(m) * p.ldx + kb * 32 + t * 8);
      } else {
        const uint2 u = *reinterpret_cast<const uint2*>(p.xq + g * p.xq_gstride + static_cast<size_t>(m) * p.ldxq +
                                                        kb * 32 + t * 8);
        ar.v[j].x = u.x;
        ar.v[j].y = u.y;
        if (t == 0) {
          if (p.xs_mode == XS_SWZ128X4) {
            ar.ue[j] = p.xs[swz_offset(m, kb, (KB + 3) >> 2)];
          } else {
            const uint32_t w = reinterpret_cast<const uint32_t*>(p.xs)[g * p.xs_gstride + m + (kb >> 2) * p.xs_tal];
            ar.ue[j] = (w >> (8 * (kb & 3))) & 0xFFu;
          }
        }
      }
    }
  }
}

template <int IN_MODE, int NBS, int KBS, int MR>
__device__ __forceinline__ void act_store(const ParamsTile& p, const ActRegs<NBS>& ar, int span, uint8_t* s_xf,
                                          uint8_t* s_xs, int tid, int nthr) {
  const int subs = p.M * KBS * 4;
#pragma unroll
  for (int j = 0; j < NBS; ++j) {
    const int i = tid + j * nthr;
    uint32_t w0 = ar.v[j].x, w1 = ar.v[j].y, ue = ar.ue[j];
    if constexpr (IN_MODE == IN_BF16) {
      float a = fmaxf(fmaxf(bf16x2_absmax(ar.v[j].x), bf16x2_absmax(ar.v[j].y)),
                      fmaxf(bf16x2_absmax(ar.v[j].z), bf16x2_absmax(ar.v[j].w)));
      a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
      a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
      const float kInv448 = static_cast<float>(1.0 / 448.0);
      ue = float_to_ue8m0(__fmul_rn(a, kInv448));
      const float inv = ue8m0_to_inv_scale(ue);
      w0 = bf16x2_to_e4m3x2(ar.v[j].x, inv) | (bf16x2_to_e4m3x2(ar.v[j].y, inv) << 16);
      w1 = bf16x2_to_e4m3x2(ar.v[j].z, inv) | (bf16x2_to_e4m3x2(ar.v[j].w, inv) << 16);
    }
    if (i < subs) {
      const int m = i / (KBS * 4), rem = i - m * (KBS * 4);
      const int kb = span * KBS + (rem >> 2), t = rem & 3;
      uint32_t* dst =
          reinterpret_cast<uint32_t*>(s_xf + kb * (MR * 32) + (4 * m + 2 * (t & 1)) * 8 + (t >> 1) * 4);
      dst[0] = w0;
      dst[2] = w1;
      if (t == 0) s_xs[kb * MR + m] = static_cast<uint8_t>(ue);
    }
  }
}

template <int IN_MODE, int KBS, int MR, bool LOCAL_SPAN>
__device__ __forceinline__ void act_stage_chunked(const ParamsTile& p, int span, uint8_t* s_xf, uint8_t* s_xs, int tid,
                                                  int nthr, int g) {
  constexpr int ROW_CHUNK = 8;
  constexpr int NBS_CHUNK = (ROW_CHUNK * KBS * 4 + 64 - 1) / 64;
  const int KB = p.K >> 5;
  for (int row0 = 0; row0 < p.M; row0 += ROW_CHUNK) {
    const int rows_here = min(ROW_CHUNK, p.M - row0);
    const int subs = rows_here * KBS * 4;
    ActRegs<NBS_CHUNK> ar;
#pragma unroll
    for (int j = 0; j < NBS_CHUNK; ++j) {
      const int i = tid + j * nthr;
      ar.v[j] = make_uint4(0, 0, 0, 0);
      ar.ue[j] = 127;
      if (i < subs) {
        const int lm = i / (KBS * 4), rem = i - lm * (KBS * 4);
        const int m = row0 + lm;
        const int kb = span * KBS + (rem >> 2), t = rem & 3;
        if constexpr (IN_MODE == IN_BF16) {
          ar.v[j] = *reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(m) * p.ldx + kb * 32 + t * 8);
        } else {
          const uint2 u = *reinterpret_cast<const uint2*>(p.xq + g * p.xq_gstride + static_cast<size_t>(m) * p.ldxq +
                                                          kb * 32 + t * 8);
          ar.v[j].x = u.x;
          ar.v[j].y = u.y;
          if (t == 0) {
            if (p.xs_mode == XS_SWZ128X4) {
              ar.ue[j] = p.xs[swz_offset(m, kb, (KB + 3) >> 2)];
            } else {
              const uint32_t w = reinterpret_cast<const uint32_t*>(p.xs)[g * p.xs_gstride + m + (kb >> 2) * p.xs_tal];
              ar.ue[j] = (w >> (8 * (kb & 3))) & 0xFFu;
            }
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NBS_CHUNK; ++j) {
      const int i = tid + j * nthr;
      uint32_t w0 = ar.v[j].x, w1 = ar.v[j].y, ue = ar.ue[j];
      if constexpr (IN_MODE == IN_BF16) {
        float a = fmaxf(fmaxf(bf16x2_absmax(ar.v[j].x), bf16x2_absmax(ar.v[j].y)),
                        fmaxf(bf16x2_absmax(ar.v[j].z), bf16x2_absmax(ar.v[j].w)));
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
        const float kInv448 = static_cast<float>(1.0 / 448.0);
        ue = float_to_ue8m0(__fmul_rn(a, kInv448));
        const float inv = ue8m0_to_inv_scale(ue);
        w0 = bf16x2_to_e4m3x2(ar.v[j].x, inv) | (bf16x2_to_e4m3x2(ar.v[j].y, inv) << 16);
        w1 = bf16x2_to_e4m3x2(ar.v[j].z, inv) | (bf16x2_to_e4m3x2(ar.v[j].w, inv) << 16);
      }
      if (i < subs) {
        const int lm = i / (KBS * 4), rem = i - lm * (KBS * 4);
        const int m = row0 + lm;
        const int j_kb = LOCAL_SPAN ? (rem >> 2) : (span * KBS + (rem >> 2));
        const int t = rem & 3;
        uint32_t* dst =
            reinterpret_cast<uint32_t*>(s_xf + j_kb * (MR * 32) + (4 * m + 2 * (t & 1)) * 8 + (t >> 1) * 4);
        dst[0] = w0;
        dst[2] = w1;
        if (t == 0) s_xs[j_kb * MR + m] = static_cast<uint8_t>(ue);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Shared-memory geometry (zero row padding; 128-B aligned stages; linear cp.async16)
// ---------------------------------------------------------------------------

constexpr int SW = 2;  // staging warps per CTA

template <int KC>
struct GeomMx6 {
  static_assert(KC % 32 == 0, "KC must be a multiple of 32");
  static constexpr int KBS = KC / 32;
  static constexpr int KB_BYTES = kKbBytesMx6;       // 400 B (exact 25 x 16 B)
  static constexpr int TILE_BYTES = KBS * KB_BYTES;  // 6400 (512), 8000 (640), 4800 (384)
  static constexpr int TILE_CHUNKS = TILE_BYTES / 16;
  static constexpr int FULL_ITERS = TILE_CHUNKS / 32;
  static constexpr int TAIL_CHUNKS = TILE_CHUNKS % 32;
  static constexpr int STAGE_BYTES = (TILE_BYTES + 127) & ~127;  // 6400 (512), 8064 (640), 4864 (384)
};

template <int KC>
struct GeomMx4 {
  static_assert(KC % 32 == 0, "KC must be a multiple of 32");
  static constexpr int KBS = KC / 32;
  static constexpr int KB_BYTES = kKbBytesMx4;       // 272 B (exact 17 x 16 B)
  static constexpr int TILE_BYTES = KBS * KB_BYTES;  // 4352 (512), 5440 (640), 3264 (384)
  static constexpr int TILE_CHUNKS = TILE_BYTES / 16;
  static constexpr int FULL_ITERS = TILE_CHUNKS / 32;
  static constexpr int TAIL_CHUNKS = TILE_CHUNKS % 32;
  static constexpr int STAGE_BYTES = (TILE_BYTES + 127) & ~127;  // 4352 (512), 5504 (640), 3328 (384)
};

template <int KC, int MR>
constexpr int act_slot_bytes() {
  constexpr int KBS = KC / 32;
  return (MR * KC + ((MR * KBS + 15) & ~15) + 127) & ~127;
}

template <int W, int S, int KC, int MR, bool STREAM_ACT>
constexpr int smem_bytes_mx6(int K) {
  if constexpr (STREAM_ACT) {
    return W * S * GeomMx6<KC>::STAGE_BYTES + 2 * act_slot_bytes<KC, MR>();
  } else {
    return W * S * GeomMx6<KC>::STAGE_BYTES + MR * K + ((MR * (K >> 5) + 15) & ~15);
  }
}

template <int W, int S, int KC, int MR, bool STREAM_ACT>
constexpr int smem_bytes_mx4(int K) {
  if constexpr (STREAM_ACT) {
    return W * S * GeomMx4<KC>::STAGE_BYTES + 2 * act_slot_bytes<KC, MR>();
  } else {
    return W * S * GeomMx4<KC>::STAGE_BYTES + MR * K + ((MR * (K >> 5) + 15) & ~15);
  }
}

// ---------------------------------------------------------------------------
// MXFP6 GEMV kernel (Blackwell sm_121a hardware E2M3 x E4M3 block-scaled MMA)
// ---------------------------------------------------------------------------

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
__global__ void __launch_bounds__((W + SW) * 32) dense_gemv_mxfp6_kernel(const ParamsTile p) {
  using GM = GeomMx6<KC>;
  constexpr int KBS = GM::KBS;
  constexpr int STAGE_BYTES = GM::STAGE_BYTES;
  constexpr int ACT_SLOT_BYTES = act_slot_bytes<KC, MR>();
  constexpr int NBS = (MR * KBS * 4 + SW * 32 - 1) / (SW * 32);

  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_ready[SW];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int grp = blockIdx.x % p.G;
  const int K = p.K, nspan = K / KC;
  const int Tg = (p.N / p.G) >> 4;
  const int GW = (gridDim.x / p.G) * W;

  const int r = lane >> 2, q = lane & 3;
  const int sfa_row = r + 8 * (lane & 1);
  constexpr int MB = (MR + 7) / 8;

  if constexpr (STREAM_ACT) {
    const int gw0 = (blockIdx.x / p.G) * W;
    const int cta_ntile = gw0 < Tg ? (Tg - 1 - gw0) / GW + 1 : 0;
    const int cta_nsteps = cta_ntile * nspan;
    uint8_t* act_base = smem + W * S * STAGE_BYTES;

    const bool is_prod = (warp >= W);
    const int tid = threadIdx.x - W * 32;
    const int nthr = SW * 32;

    const int gw = gw0 + (is_prod ? 0 : warp);
    const int ntile = (!is_prod && gw < Tg) ? (Tg - 1 - gw) / GW + 1 : 0;
    const int nsteps = ntile * nspan;
    const int tile0 = grp * Tg;
    uint8_t* ring = is_prod ? nullptr : (smem + warp * S * STAGE_BYTES);
    const uint32_t ring_u32 = is_prod ? 0u : smem_u32(ring);

    auto issue = [&](int s) {
      if (s < nsteps) {
        const int ti = s / nspan, span = s - ti * nspan;
        const int tile = tile0 + gw + ti * GW;
        const uint8_t* src = p.w_tile + (static_cast<size_t>(tile) * nspan + span) * GM::TILE_BYTES;
        const uint32_t st = ring_u32 + (s % S) * STAGE_BYTES;
#pragma unroll
        for (int i = 0; i < GM::FULL_ITERS; ++i) {
          const int c = lane + 32 * i;
          cp_async16(st + (c << 4), src + (c << 4));
        }
        if constexpr (GM::TAIL_CHUNKS > 0) {
          if (lane < GM::TAIL_CHUNKS) {
            const int c = GM::FULL_ITERS * 32 + lane;
            cp_async16(st + (c << 4), src + (c << 4));
          }
        }
      }
      cp_async_commit();
    };

    if (is_prod) {
      pdl_wait();
      if (cta_nsteps > 0) {
        act_stage_chunked<IN_MODE, KBS, MR, true>(p, 0, act_base, act_base + MR * KC, tid, nthr, grp);
      }
    } else {
#pragma unroll
      for (int s = 0; s < S; ++s) issue(s);
      pdl_wait();
    }
    __syncthreads();

    float acc[MB][4];
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) acc[mb][0] = acc[mb][1] = acc[mb][2] = acc[mb][3] = 0.f;

    bool col_live[MB];
    int xf_off[MB];
    int xs_off[MB];
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int rm = mb * 8 + r;
      col_live[mb] = rm < p.M;
      xf_off[mb] = (col_live[mb] ? (mb * 32 + lane) : 0) * 8;
      xs_off[mb] = col_live[mb] ? rm : 0;
    }

    for (int s = 0; s < cta_nsteps; ++s) {
      if (is_prod) {
        if (s + 1 < cta_nsteps) {
          const int next_slot = (s + 1) & 1;
          const int next_span = (s + 1) % nspan;
          uint8_t* dst_xf = act_base + next_slot * ACT_SLOT_BYTES;
          act_stage_chunked<IN_MODE, KBS, MR, true>(p, next_span, dst_xf, dst_xf + MR * KC, tid, nthr, grp);
        }
      } else {
        cp_async_wait<S - 1>();
        __syncwarp();
        if (s < nsteps) {
          const int ti = s / nspan, span = s - ti * nspan;
          const int slot = s & 1;
          const uint8_t* stp = ring + (s % S) * STAGE_BYTES;
          const uint8_t* kb_lane = stp + (lane << 2);
          const uint8_t* kb_sc = stp + 384 + sfa_row;
          const uint8_t* s_xf_slot = act_base + slot * ACT_SLOT_BYTES;
          const uint8_t* s_xs_slot = s_xf_slot + MR * KC;
#pragma unroll
          for (int j = 0; j < KBS; ++j) {
            const int kb_off = j * GM::KB_BYTES;
            const uint32_t lo0 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off);
            const uint32_t lo8 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off + 128);
            const uint32_t hi4 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off + 256);
            uint32_t a[4];
            a[0] = unpack_e2m3_4_word<false>(lo0, hi4 & 0xFFu);
            a[1] = unpack_e2m3_4_word<false>(lo8, (hi4 >> 8) & 0xFFu);
            a[2] = unpack_e2m3_4_word<true>(lo0, (hi4 >> 16) & 0xFFu);
            a[3] = unpack_e2m3_4_word<true>(lo8, hi4 >> 24);
            const uint32_t sfa = kb_sc[kb_off];
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
              uint2 b = *reinterpret_cast<const uint2*>(s_xf_slot + j * (MR * 32) + xf_off[mb]);
              uint32_t sfb = s_xs_slot[j * MR + xs_off[mb]];
              if (!col_live[mb]) {
                b = make_uint2(0, 0);
                sfb = 127;
              }
              mma_mxf6_e4m3(acc[mb], a, b.x, b.y, sfa, sfb);
            }
          }
          __syncwarp();
          issue(s + S);
          if (span == nspan - 1) {
            const int n0 = (tile0 + gw + ti * GW) * 16;
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
              const int m0 = mb * 8 + 2 * q, m1 = m0 + 1;
              if (m0 < p.M) {
                p.y[static_cast<size_t>(m0) * p.ldy + n0 + r] = __float2bfloat16_rn(acc[mb][0]);
                p.y[static_cast<size_t>(m0) * p.ldy + n0 + r + 8] = __float2bfloat16_rn(acc[mb][2]);
              }
              if (m1 < p.M) {
                p.y[static_cast<size_t>(m1) * p.ldy + n0 + r] = __float2bfloat16_rn(acc[mb][1]);
                p.y[static_cast<size_t>(m1) * p.ldy + n0 + r + 8] = __float2bfloat16_rn(acc[mb][3]);
              }
              acc[mb][0] = acc[mb][1] = acc[mb][2] = acc[mb][3] = 0.f;
            }
          }
        } else {
          issue(s + S);
        }
      }
      __syncthreads();
    }
    if (!is_prod) {
      cp_async_wait<0>();
      pdl_launch();
    }
    return;
  }

  // Non-streaming (full-K activation in smem): zero CTA barriers in the inner loop.
  if (threadIdx.x < SW) s_ready[threadIdx.x] = 0;
  __syncthreads();
  if (warp >= W) {
    uint8_t* s_xf = smem + W * S * STAGE_BYTES;
    uint8_t* s_xs = s_xf + MR * p.K;
    const int tid = threadIdx.x - W * 32, nthr = SW * 32;
    pdl_wait();
    if constexpr (NBS > 16) {
      for (int span = 0; span < nspan; ++span) {
        act_stage_chunked<IN_MODE, KBS, MR, false>(p, span, s_xf, s_xs, tid, nthr, grp);
        __threadfence_block();
        __syncwarp();
        if (lane == 0) atomicAdd(&s_ready[warp - W], 1);
      }
    } else {
      ActRegs<NBS> cur, nxt;
      act_load<IN_MODE, NBS, KBS>(p, cur, 0, tid, nthr, grp);
      for (int span = 0; span < nspan; ++span) {
        if (span + 1 < nspan) act_load<IN_MODE, NBS, KBS>(p, nxt, span + 1, tid, nthr, grp);
        act_store<IN_MODE, NBS, KBS, MR>(p, cur, span, s_xf, s_xs, tid, nthr);
        __threadfence_block();
        __syncwarp();
        if (lane == 0) atomicAdd(&s_ready[warp - W], 1);
        cur = nxt;
      }
    }
    return;
  }

  const int gw = (blockIdx.x / p.G) * W + warp;
  const int ntile = gw < Tg ? (Tg - 1 - gw) / GW + 1 : 0;
  const int nsteps = ntile * nspan;
  const int tile0 = grp * Tg;

  uint8_t* ring = smem + warp * S * STAGE_BYTES;
  uint8_t* s_xf = smem + W * S * STAGE_BYTES;
  uint8_t* s_xs = s_xf + MR * K;
  const uint32_t ring_u32 = smem_u32(ring);

  auto issue = [&](int s) {
    if (s < nsteps) {
      const int ti = s / nspan, span = s - ti * nspan;
      const int tile = tile0 + gw + ti * GW;
      const uint8_t* src = p.w_tile + (static_cast<size_t>(tile) * nspan + span) * GM::TILE_BYTES;
      const uint32_t st = ring_u32 + (s % S) * STAGE_BYTES;
#pragma unroll
      for (int i = 0; i < GM::FULL_ITERS; ++i) {
        const int c = lane + 32 * i;
        cp_async16(st + (c << 4), src + (c << 4));
      }
      if constexpr (GM::TAIL_CHUNKS > 0) {
        if (lane < GM::TAIL_CHUNKS) {
          const int c = GM::FULL_ITERS * 32 + lane;
          cp_async16(st + (c << 4), src + (c << 4));
        }
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < S; ++s) issue(s);

  pdl_wait();

  float acc[MB][4];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) acc[mb][0] = acc[mb][1] = acc[mb][2] = acc[mb][3] = 0.f;

  bool col_live[MB];
  const uint8_t* xf[MB];
  const uint8_t* xsr[MB];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int rm = mb * 8 + r;
    col_live[mb] = rm < p.M;
    xf[mb] = s_xf + (col_live[mb] ? (mb * 32 + lane) : 0) * 8;
    xsr[mb] = s_xs + (col_live[mb] ? rm : 0);
  }

  for (int s = 0; s < nsteps; ++s) {
    if (s < nspan) {
#pragma unroll
      for (int w = 0; w < SW; ++w)
        while (*reinterpret_cast<volatile int*>(&s_ready[w]) < s + 1) __nanosleep(20);
      __threadfence_block();
    }
    cp_async_wait<S - 1>();
    __syncwarp();
    const int ti = s / nspan, span = s - ti * nspan;
    const uint8_t* stp = ring + (s % S) * STAGE_BYTES;
    const uint8_t* kb_lane = stp + (lane << 2);
    const uint8_t* kb_sc = stp + 384 + sfa_row;
#pragma unroll
    for (int j = 0; j < KBS; ++j) {
      const int kb = span * KBS + j;
      const int kb_off = j * GM::KB_BYTES;
      const uint32_t lo0 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off);
      const uint32_t lo8 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off + 128);
      const uint32_t hi4 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off + 256);
      uint32_t a[4];
      a[0] = unpack_e2m3_4_word<false>(lo0, hi4 & 0xFFu);
      a[1] = unpack_e2m3_4_word<false>(lo8, (hi4 >> 8) & 0xFFu);
      a[2] = unpack_e2m3_4_word<true>(lo0, (hi4 >> 16) & 0xFFu);
      a[3] = unpack_e2m3_4_word<true>(lo8, hi4 >> 24);
      const uint32_t sfa = kb_sc[kb_off];
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint2 b = *reinterpret_cast<const uint2*>(xf[mb] + kb * (MR * 32));
        uint32_t sfb = xsr[mb][kb * MR];
        if (!col_live[mb]) {
          b = make_uint2(0, 0);
          sfb = 127;
        }
        mma_mxf6_e4m3(acc[mb], a, b.x, b.y, sfa, sfb);
      }
    }
    __syncwarp();
    issue(s + S);
    if (span == nspan - 1) {
      const int n0 = (tile0 + gw + ti * GW) * 16;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int m0 = mb * 8 + 2 * q, m1 = m0 + 1;
        if (m0 < p.M) {
          p.y[static_cast<size_t>(m0) * p.ldy + n0 + r] = __float2bfloat16_rn(acc[mb][0]);
          p.y[static_cast<size_t>(m0) * p.ldy + n0 + r + 8] = __float2bfloat16_rn(acc[mb][2]);
        }
        if (m1 < p.M) {
          p.y[static_cast<size_t>(m1) * p.ldy + n0 + r] = __float2bfloat16_rn(acc[mb][1]);
          p.y[static_cast<size_t>(m1) * p.ldy + n0 + r + 8] = __float2bfloat16_rn(acc[mb][3]);
        }
        acc[mb][0] = acc[mb][1] = acc[mb][2] = acc[mb][3] = 0.f;
      }
    }
  }
  cp_async_wait<0>();
  pdl_launch();
}

// ---------------------------------------------------------------------------
// MXFP4 GEMV kernel (Blackwell sm_121a hardware E2M1 x E4M3 block-scaled MMA)
// ---------------------------------------------------------------------------

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
__global__ void __launch_bounds__((W + SW) * 32) dense_gemv_mxfp4_kernel(const ParamsTile p) {
  using GM = GeomMx4<KC>;
  constexpr int KBS = GM::KBS;
  constexpr int STAGE_BYTES = GM::STAGE_BYTES;
  constexpr int ACT_SLOT_BYTES = act_slot_bytes<KC, MR>();
  constexpr int NBS = (MR * KBS * 4 + SW * 32 - 1) / (SW * 32);

  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_ready[SW];

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int grp = blockIdx.x % p.G;
  const int K = p.K, nspan = K / KC;
  const int Tg = (p.N / p.G) >> 4;
  const int GW = (gridDim.x / p.G) * W;

  const int r = lane >> 2, q = lane & 3;
  const int sfa_row = r + 8 * (lane & 1);
  constexpr int MB = (MR + 7) / 8;

  if constexpr (STREAM_ACT) {
    const int gw0 = (blockIdx.x / p.G) * W;
    const int cta_ntile = gw0 < Tg ? (Tg - 1 - gw0) / GW + 1 : 0;
    const int cta_nsteps = cta_ntile * nspan;
    uint8_t* act_base = smem + W * S * STAGE_BYTES;

    const bool is_prod = (warp >= W);
    const int tid = threadIdx.x - W * 32;
    const int nthr = SW * 32;

    const int gw = gw0 + (is_prod ? 0 : warp);
    const int ntile = (!is_prod && gw < Tg) ? (Tg - 1 - gw) / GW + 1 : 0;
    const int nsteps = ntile * nspan;
    const int tile0 = grp * Tg;
    uint8_t* ring = is_prod ? nullptr : (smem + warp * S * STAGE_BYTES);
    const uint32_t ring_u32 = is_prod ? 0u : smem_u32(ring);

    auto issue = [&](int s) {
      if (s < nsteps) {
        const int ti = s / nspan, span = s - ti * nspan;
        const int tile = tile0 + gw + ti * GW;
        const uint8_t* src = p.w_tile + (static_cast<size_t>(tile) * nspan + span) * GM::TILE_BYTES;
        const uint32_t st = ring_u32 + (s % S) * STAGE_BYTES;
#pragma unroll
        for (int i = 0; i < GM::FULL_ITERS; ++i) {
          const int c = lane + 32 * i;
          cp_async16(st + (c << 4), src + (c << 4));
        }
        if constexpr (GM::TAIL_CHUNKS > 0) {
          if (lane < GM::TAIL_CHUNKS) {
            const int c = GM::FULL_ITERS * 32 + lane;
            cp_async16(st + (c << 4), src + (c << 4));
          }
        }
      }
      cp_async_commit();
    };

    if (is_prod) {
      pdl_wait();
      if (cta_nsteps > 0) {
        act_stage_chunked<IN_MODE, KBS, MR, true>(p, 0, act_base, act_base + MR * KC, tid, nthr, grp);
      }
    } else {
#pragma unroll
      for (int s = 0; s < S; ++s) issue(s);
      pdl_wait();
    }
    __syncthreads();

    float acc[MB][4];
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) acc[mb][0] = acc[mb][1] = acc[mb][2] = acc[mb][3] = 0.f;

    bool col_live[MB];
    int xf_off[MB];
    int xs_off[MB];
#pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
      const int rm = mb * 8 + r;
      col_live[mb] = rm < p.M;
      xf_off[mb] = (col_live[mb] ? (mb * 32 + lane) : 0) * 8;
      xs_off[mb] = col_live[mb] ? rm : 0;
    }

    for (int s = 0; s < cta_nsteps; ++s) {
      if (is_prod) {
        if (s + 1 < cta_nsteps) {
          const int next_slot = (s + 1) & 1;
          const int next_span = (s + 1) % nspan;
          uint8_t* dst_xf = act_base + next_slot * ACT_SLOT_BYTES;
          act_stage_chunked<IN_MODE, KBS, MR, true>(p, next_span, dst_xf, dst_xf + MR * KC, tid, nthr, grp);
        }
      } else {
        cp_async_wait<S - 1>();
        __syncwarp();
        if (s < nsteps) {
          const int ti = s / nspan, span = s - ti * nspan;
          const int slot = s & 1;
          const uint8_t* stp = ring + (s % S) * STAGE_BYTES;
          const uint8_t* kb_lane = stp + (lane << 2);
          const uint8_t* kb_sc = stp + 256 + sfa_row;
          const uint8_t* s_xf_slot = act_base + slot * ACT_SLOT_BYTES;
          const uint8_t* s_xs_slot = s_xf_slot + MR * KC;
#pragma unroll
          for (int j = 0; j < KBS; ++j) {
            const int kb_off = j * GM::KB_BYTES;
            const uint32_t fp4_0 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off);
            const uint32_t fp4_8 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off + 128);
            uint32_t a[4];
            a[0] = unpack_e2m1_4_word<false>(fp4_0);
            a[1] = unpack_e2m1_4_word<false>(fp4_8);
            a[2] = unpack_e2m1_4_word<true>(fp4_0);
            a[3] = unpack_e2m1_4_word<true>(fp4_8);
            const uint32_t sfa = kb_sc[kb_off];
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
              uint2 b = *reinterpret_cast<const uint2*>(s_xf_slot + j * (MR * 32) + xf_off[mb]);
              uint32_t sfb = s_xs_slot[j * MR + xs_off[mb]];
              if (!col_live[mb]) {
                b = make_uint2(0, 0);
                sfb = 127;
              }
              mma_mxf4_e4m3(acc[mb], a, b.x, b.y, sfa, sfb);
            }
          }
          __syncwarp();
          issue(s + S);
          if (span == nspan - 1) {
            const int n0 = (tile0 + gw + ti * GW) * 16;
#pragma unroll
            for (int mb = 0; mb < MB; ++mb) {
              const int m0 = mb * 8 + 2 * q, m1 = m0 + 1;
              if (m0 < p.M) {
                p.y[static_cast<size_t>(m0) * p.ldy + n0 + r] = __float2bfloat16_rn(acc[mb][0]);
                p.y[static_cast<size_t>(m0) * p.ldy + n0 + r + 8] = __float2bfloat16_rn(acc[mb][2]);
              }
              if (m1 < p.M) {
                p.y[static_cast<size_t>(m1) * p.ldy + n0 + r] = __float2bfloat16_rn(acc[mb][1]);
                p.y[static_cast<size_t>(m1) * p.ldy + n0 + r + 8] = __float2bfloat16_rn(acc[mb][3]);
              }
              acc[mb][0] = acc[mb][1] = acc[mb][2] = acc[mb][3] = 0.f;
            }
          }
        } else {
          issue(s + S);
        }
      }
      __syncthreads();
    }
    if (!is_prod) {
      cp_async_wait<0>();
      pdl_launch();
    }
    return;
  }

  if (threadIdx.x < SW) s_ready[threadIdx.x] = 0;
  __syncthreads();
  if (warp >= W) {
    uint8_t* s_xf = smem + W * S * STAGE_BYTES;
    uint8_t* s_xs = s_xf + MR * p.K;
    const int tid = threadIdx.x - W * 32, nthr = SW * 32;
    pdl_wait();
    if constexpr (NBS > 16) {
      for (int span = 0; span < nspan; ++span) {
        act_stage_chunked<IN_MODE, KBS, MR, false>(p, span, s_xf, s_xs, tid, nthr, grp);
        __threadfence_block();
        __syncwarp();
        if (lane == 0) atomicAdd(&s_ready[warp - W], 1);
      }
    } else {
      ActRegs<NBS> cur, nxt;
      act_load<IN_MODE, NBS, KBS>(p, cur, 0, tid, nthr, grp);
      for (int span = 0; span < nspan; ++span) {
        if (span + 1 < nspan) act_load<IN_MODE, NBS, KBS>(p, nxt, span + 1, tid, nthr, grp);
        act_store<IN_MODE, NBS, KBS, MR>(p, cur, span, s_xf, s_xs, tid, nthr);
        __threadfence_block();
        __syncwarp();
        if (lane == 0) atomicAdd(&s_ready[warp - W], 1);
        cur = nxt;
      }
    }
    return;
  }

  const int gw = (blockIdx.x / p.G) * W + warp;
  const int ntile = gw < Tg ? (Tg - 1 - gw) / GW + 1 : 0;
  const int nsteps = ntile * nspan;
  const int tile0 = grp * Tg;

  uint8_t* ring = smem + warp * S * STAGE_BYTES;
  uint8_t* s_xf = smem + W * S * STAGE_BYTES;
  uint8_t* s_xs = s_xf + MR * K;
  const uint32_t ring_u32 = smem_u32(ring);

  auto issue = [&](int s) {
    if (s < nsteps) {
      const int ti = s / nspan, span = s - ti * nspan;
      const int tile = tile0 + gw + ti * GW;
      const uint8_t* src = p.w_tile + (static_cast<size_t>(tile) * nspan + span) * GM::TILE_BYTES;
      const uint32_t st = ring_u32 + (s % S) * STAGE_BYTES;
#pragma unroll
      for (int i = 0; i < GM::FULL_ITERS; ++i) {
        const int c = lane + 32 * i;
        cp_async16(st + (c << 4), src + (c << 4));
      }
      if constexpr (GM::TAIL_CHUNKS > 0) {
        if (lane < GM::TAIL_CHUNKS) {
          const int c = GM::FULL_ITERS * 32 + lane;
          cp_async16(st + (c << 4), src + (c << 4));
        }
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < S; ++s) issue(s);

  pdl_wait();

  float acc[MB][4];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) acc[mb][0] = acc[mb][1] = acc[mb][2] = acc[mb][3] = 0.f;

  bool col_live[MB];
  const uint8_t* xf[MB];
  const uint8_t* xsr[MB];
#pragma unroll
  for (int mb = 0; mb < MB; ++mb) {
    const int rm = mb * 8 + r;
    col_live[mb] = rm < p.M;
    xf[mb] = s_xf + (col_live[mb] ? (mb * 32 + lane) : 0) * 8;
    xsr[mb] = s_xs + (col_live[mb] ? rm : 0);
  }

  for (int s = 0; s < nsteps; ++s) {
    if (s < nspan) {
#pragma unroll
      for (int w = 0; w < SW; ++w)
        while (*reinterpret_cast<volatile int*>(&s_ready[w]) < s + 1) __nanosleep(20);
      __threadfence_block();
    }
    cp_async_wait<S - 1>();
    __syncwarp();
    const int ti = s / nspan, span = s - ti * nspan;
    const uint8_t* stp = ring + (s % S) * STAGE_BYTES;
    const uint8_t* kb_lane = stp + (lane << 2);
    const uint8_t* kb_sc = stp + 256 + sfa_row;
#pragma unroll
    for (int j = 0; j < KBS; ++j) {
      const int kb = span * KBS + j;
      const int kb_off = j * GM::KB_BYTES;
      const uint32_t fp4_0 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off);
      const uint32_t fp4_8 = *reinterpret_cast<const uint32_t*>(kb_lane + kb_off + 128);
      uint32_t a[4];
      a[0] = unpack_e2m1_4_word<false>(fp4_0);
      a[1] = unpack_e2m1_4_word<false>(fp4_8);
      a[2] = unpack_e2m1_4_word<true>(fp4_0);
      a[3] = unpack_e2m1_4_word<true>(fp4_8);
      const uint32_t sfa = kb_sc[kb_off];
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        uint2 b = *reinterpret_cast<const uint2*>(xf[mb] + kb * (MR * 32));
        uint32_t sfb = xsr[mb][kb * MR];
        if (!col_live[mb]) {
          b = make_uint2(0, 0);
          sfb = 127;
        }
        mma_mxf4_e4m3(acc[mb], a, b.x, b.y, sfa, sfb);
      }
    }
    __syncwarp();
    issue(s + S);
    if (span == nspan - 1) {
      const int n0 = (tile0 + gw + ti * GW) * 16;
#pragma unroll
      for (int mb = 0; mb < MB; ++mb) {
        const int m0 = mb * 8 + 2 * q, m1 = m0 + 1;
        if (m0 < p.M) {
          p.y[static_cast<size_t>(m0) * p.ldy + n0 + r] = __float2bfloat16_rn(acc[mb][0]);
          p.y[static_cast<size_t>(m0) * p.ldy + n0 + r + 8] = __float2bfloat16_rn(acc[mb][2]);
        }
        if (m1 < p.M) {
          p.y[static_cast<size_t>(m1) * p.ldy + n0 + r] = __float2bfloat16_rn(acc[mb][1]);
          p.y[static_cast<size_t>(m1) * p.ldy + n0 + r + 8] = __float2bfloat16_rn(acc[mb][3]);
        }
        acc[mb][0] = acc[mb][1] = acc[mb][2] = acc[mb][3] = 0.f;
      }
    }
  }
  cp_async_wait<0>();
  pdl_launch();
}

// ---------------------------------------------------------------------------
// Dispatch tables & high-water-mark smem attribute management
// ---------------------------------------------------------------------------

struct Cfg {
  int W, S, KC, MR, in_mode;
  bool stream_act;
};

struct Entry {
  Cfg c;
  void (*launch)(const ParamsTile&, int grid, bool pdl);
  int (*occ)(int);
  int (*smem)(int);
};

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
bool ensure_smem_attr_mx6(int smem) {
  static int hwm = 0;
  if (smem <= hwm) return true;
  if (cudaFuncSetAttribute(dense_gemv_mxfp6_kernel<W, S, KC, IN_MODE, MR, STREAM_ACT>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  hwm = smem;
  return true;
}

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
void launch_mx6(const ParamsTile& p, int grid, bool pdl) {
  auto kern = dense_gemv_mxfp6_kernel<W, S, KC, IN_MODE, MR, STREAM_ACT>;
  const int smem = smem_bytes_mx6<W, S, KC, MR, STREAM_ACT>(p.K);
  TORCH_CHECK((ensure_smem_attr_mx6<W, S, KC, IN_MODE, MR, STREAM_ACT>(smem)),
              "dense_gemv_mxfp6: cannot set ", smem, " B of dynamic smem");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3((W + SW) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);
  if (err != cudaSuccess) (void)cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "dense_gemv_mxfp6: launch failed: ", cudaGetErrorString(err));
}

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
int occupancy_mx6(int K) {
  auto kern = dense_gemv_mxfp6_kernel<W, S, KC, IN_MODE, MR, STREAM_ACT>;
  const int smem = smem_bytes_mx6<W, S, KC, MR, STREAM_ACT>(K);
  if (!ensure_smem_attr_mx6<W, S, KC, IN_MODE, MR, STREAM_ACT>(smem)) return 0;
  int n = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, (W + SW) * 32, smem) != cudaSuccess) return 0;
  return n;
}

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
constexpr Entry entry_mx6() {
  return Entry{{W, S, KC, MR, IN_MODE, STREAM_ACT},
               launch_mx6<W, S, KC, IN_MODE, MR, STREAM_ACT>,
               occupancy_mx6<W, S, KC, IN_MODE, MR, STREAM_ACT>,
               smem_bytes_mx6<W, S, KC, MR, STREAM_ACT>};
}

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
bool ensure_smem_attr_mx4(int smem) {
  static int hwm = 0;
  if (smem <= hwm) return true;
  if (cudaFuncSetAttribute(dense_gemv_mxfp4_kernel<W, S, KC, IN_MODE, MR, STREAM_ACT>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  hwm = smem;
  return true;
}

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
void launch_mx4(const ParamsTile& p, int grid, bool pdl) {
  auto kern = dense_gemv_mxfp4_kernel<W, S, KC, IN_MODE, MR, STREAM_ACT>;
  const int smem = smem_bytes_mx4<W, S, KC, MR, STREAM_ACT>(p.K);
  TORCH_CHECK((ensure_smem_attr_mx4<W, S, KC, IN_MODE, MR, STREAM_ACT>(smem)),
              "dense_gemv_mxfp4: cannot set ", smem, " B of dynamic smem");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3((W + SW) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p);
  if (err != cudaSuccess) (void)cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "dense_gemv_mxfp4: launch failed: ", cudaGetErrorString(err));
}

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
int occupancy_mx4(int K) {
  auto kern = dense_gemv_mxfp4_kernel<W, S, KC, IN_MODE, MR, STREAM_ACT>;
  const int smem = smem_bytes_mx4<W, S, KC, MR, STREAM_ACT>(K);
  if (!ensure_smem_attr_mx4<W, S, KC, IN_MODE, MR, STREAM_ACT>(smem)) return 0;
  int n = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, (W + SW) * 32, smem) != cudaSuccess) return 0;
  return n;
}

template <int W, int S, int KC, int IN_MODE, int MR, bool STREAM_ACT>
constexpr Entry entry_mx4() {
  return Entry{{W, S, KC, MR, IN_MODE, STREAM_ACT},
               launch_mx4<W, S, KC, IN_MODE, MR, STREAM_ACT>,
               occupancy_mx4<W, S, KC, IN_MODE, MR, STREAM_ACT>,
               smem_bytes_mx4<W, S, KC, MR, STREAM_ACT>};
}

// Compiled MXFP6 configs covering (W, S) in {(2,2), (2,3), (3,2), (3,3), (4,2)}
// across MR in {8, 16, 24} and all 1214 dense shapes (KC in {384, 512, 640}).
#define DSV41_MX6_BOTH(W, S, KC, MR, SA) \
  entry_mx6<W, S, KC, IN_BF16, MR, SA>(), entry_mx6<W, S, KC, IN_QUANT, MR, SA>()
static const Entry kTableMx6[] = {
    // KC=512 MR=8: full-K (zero barrier) + stream-act (2 CTAs/SM for W=2..3, plus K=15360):
    DSV41_MX6_BOTH(2, 3, 512, 8, false),
    DSV41_MX6_BOTH(3, 2, 512, 8, false),
    DSV41_MX6_BOTH(3, 3, 512, 8, false),
    DSV41_MX6_BOTH(4, 2, 512, 8, false),
    DSV41_MX6_BOTH(2, 2, 512, 8, true),
    DSV41_MX6_BOTH(2, 3, 512, 8, true),
    DSV41_MX6_BOTH(3, 2, 512, 8, true),
    DSV41_MX6_BOTH(3, 3, 512, 8, true),
    DSV41_MX6_BOTH(4, 2, 512, 8, true),
    // KC=512 MR=16 & MR=24:
    DSV41_MX6_BOTH(2, 2, 512, 16, false),
    DSV41_MX6_BOTH(3, 2, 512, 16, true),
    DSV41_MX6_BOTH(3, 3, 512, 16, true),
    DSV41_MX6_BOTH(4, 2, 512, 16, true),
    DSV41_MX6_BOTH(3, 2, 512, 24, true),
    DSV41_MX6_BOTH(4, 2, 512, 24, true),
    // KC=640 full-K activation (K=1280: wq_b, indexer.wq_b):
    DSV41_MX6_BOTH(2, 2, 640, 8, false),
    DSV41_MX6_BOTH(2, 3, 640, 8, false),
    DSV41_MX6_BOTH(3, 2, 640, 8, false),
    DSV41_MX6_BOTH(3, 3, 640, 8, false),
    DSV41_MX6_BOTH(2, 2, 640, 16, false),
    DSV41_MX6_BOTH(2, 3, 640, 16, false),
    DSV41_MX6_BOTH(2, 2, 640, 24, false),
    // KC=384 full-K activation (K=1152: shared_down):
    DSV41_MX6_BOTH(2, 3, 384, 8, false),
    DSV41_MX6_BOTH(3, 2, 384, 8, false),
    DSV41_MX6_BOTH(3, 3, 384, 8, false),
    DSV41_MX6_BOTH(4, 2, 384, 8, false),
    DSV41_MX6_BOTH(4, 2, 384, 16, false),
    DSV41_MX6_BOTH(4, 2, 384, 24, false),
};
#undef DSV41_MX6_BOTH

// Compiled MXFP4 configs covering (W, S) in {(2,2), (2,3), (3,2), (3,3), (4,2)}
// across DSpark draft lm_head, 3 draft dense layers, and main_proj.
#define DSV41_MX4_BOTH(W, S, KC, MR, SA) \
  entry_mx4<W, S, KC, IN_BF16, MR, SA>(), entry_mx4<W, S, KC, IN_QUANT, MR, SA>()
static const Entry kTableMx4[] = {
    // KC=512 MR=8: full-K (zero barrier) + stream-act (2-3 CTAs/SM for W=2..4):
    DSV41_MX4_BOTH(2, 3, 512, 8, false),
    DSV41_MX4_BOTH(3, 2, 512, 8, false),
    DSV41_MX4_BOTH(3, 3, 512, 8, false),
    DSV41_MX4_BOTH(4, 2, 512, 8, false),
    DSV41_MX4_BOTH(2, 2, 512, 8, true),
    DSV41_MX4_BOTH(2, 3, 512, 8, true),
    DSV41_MX4_BOTH(3, 2, 512, 8, true),
    DSV41_MX4_BOTH(3, 3, 512, 8, true),
    DSV41_MX4_BOTH(4, 2, 512, 8, true),
    // KC=512 MR=16 & MR=24:
    DSV41_MX4_BOTH(3, 2, 512, 16, true),
    DSV41_MX4_BOTH(3, 3, 512, 16, true),
    DSV41_MX4_BOTH(4, 2, 512, 16, true),
    DSV41_MX4_BOTH(3, 2, 512, 24, true),
    DSV41_MX4_BOTH(4, 2, 512, 24, true),
    // KC=640 full-K activation (K=1280):
    DSV41_MX4_BOTH(2, 2, 640, 8, false),
    DSV41_MX4_BOTH(2, 3, 640, 8, false),
    DSV41_MX4_BOTH(3, 2, 640, 8, false),
    DSV41_MX4_BOTH(3, 3, 640, 8, false),
    DSV41_MX4_BOTH(2, 2, 640, 16, false),
    DSV41_MX4_BOTH(2, 2, 640, 24, false),
    // KC=384 full-K activation (K=1152):
    DSV41_MX4_BOTH(2, 3, 384, 8, false),
    DSV41_MX4_BOTH(3, 2, 384, 8, false),
    DSV41_MX4_BOTH(3, 3, 384, 8, false),
    DSV41_MX4_BOTH(4, 2, 384, 8, false),
    DSV41_MX4_BOTH(4, 2, 384, 16, false),
    DSV41_MX4_BOTH(4, 2, 384, 24, false),
};
#undef DSV41_MX4_BOTH

// sa_mode: -1 = auto (prefer full-K when it fits optin smem, else stream_act),
//           0 = require full-K (stream_act=false),
//           1 = require stream_act=true (e.g. to achieve 2 CTAs/SM).
template <size_t N>
const Entry* select_entry(const Entry (&table)[N], int W, int S, int KC, int MR, int in_mode, int K, int optin,
                          int sa_mode) {
  const Entry* full_e = nullptr;
  const Entry* stream_e = nullptr;
  for (const Entry& e : table) {
    if (e.c.W == W && e.c.S == S && e.c.KC == KC && e.c.MR == MR && e.c.in_mode == in_mode) {
      if (e.c.stream_act) stream_e = &e;
      else full_e = &e;
    }
  }
  if (sa_mode == 0) return full_e;
  if (sa_mode == 1) return stream_e;
  // Reserve 256 B for static __shared__ s_ready[SW] alignment overhead.
  if (full_e != nullptr && full_e->smem(K) + 256 <= optin) return full_e;
  if (stream_e != nullptr && stream_e->smem(K) + 256 <= optin) return stream_e;
  return full_e != nullptr ? full_e : stream_e;
}

int get_optin_smem() {
  static int cached[16] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev >= 0 && dev < 16 && cached[dev] > 0) return cached[dev];
  int optin = 0;
  cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (dev >= 0 && dev < 16) cached[dev] = optin;
  return optin;
}

}  // namespace dsv41_gemv_mx6

// ---------------------------------------------------------------------------
// Python / PyTorch extension entrypoints
// ---------------------------------------------------------------------------

namespace {

using namespace dsv41_gemv_mx6;

// Extract (N, K) from w_tile shaped either [N/16, K/32, KB_BYTES] or [N/16, K/KC, (KC/32)*KB_BYTES].
inline void decode_w_tile_nk(const torch::Tensor& w_tile, int kb_bytes, int& N, int& K, const char* tag) {
  TORCH_CHECK(w_tile.dim() == 3 && w_tile.is_contiguous() && w_tile.element_size() == 1,
              tag, ": w_tile must be contiguous 3D uint8 [N/16, nspan, TILE_BYTES]");
  const int64_t n_tiles = w_tile.size(0);
  const int64_t d1 = w_tile.size(1);
  const int64_t d2 = w_tile.size(2);
  TORCH_CHECK(n_tiles >= 1 && d1 >= 1 && d2 >= kb_bytes && (d2 % kb_bytes) == 0,
              tag, ": w_tile dim2 must be a positive multiple of ", kb_bytes);
  N = static_cast<int>(n_tiles * 16);
  K = static_cast<int>(d1 * (d2 / kb_bytes) * 32);
}

void pack_mxfp6_from_mxfp8(torch::Tensor w_f8, torch::Tensor w_sc, bool sc_is_2d_block, torch::Tensor w_tile) {
  TORCH_CHECK(w_f8.dim() == 2 && w_f8.is_contiguous() && w_f8.element_size() == 1,
              "pack_mxfp6_from_mxfp8: w_f8 must be contiguous [N, K] 1-byte");
  TORCH_CHECK(w_sc.dim() == 2 && w_sc.is_contiguous() && w_sc.element_size() == 1,
              "pack_mxfp6_from_mxfp8: w_sc must be contiguous 2D 1-byte UE8M0");
  const int N = static_cast<int>(w_f8.size(0));
  const int K = static_cast<int>(w_f8.size(1));
  const int KB = K / 32;
  TORCH_CHECK(N > 0 && N % 16 == 0 && K > 0 && K % 32 == 0, "pack_mxfp6_from_mxfp8: bad N/K");
  if (sc_is_2d_block) {
    TORCH_CHECK(N % 32 == 0 && w_sc.size(0) == N / 32 && w_sc.size(1) == KB,
                "pack_mxfp6_from_mxfp8: 2D w_sc shape mismatch");
  } else {
    TORCH_CHECK(w_sc.size(0) == N && w_sc.size(1) == KB, "pack_mxfp6_from_mxfp8: row-wise w_sc shape mismatch");
  }
  TORCH_CHECK(w_tile.is_contiguous() && w_tile.element_size() == 1 &&
                  w_tile.numel() == static_cast<int64_t>(N / 16) * KB * kKbBytesMx6,
              "pack_mxfp6_from_mxfp8: w_tile size mismatch");

  c10::cuda::CUDAGuard guard(w_f8.device());
  const int64_t total_warps = static_cast<int64_t>(N) * KB;
  constexpr int kWarpsPerBlock = 8;
  const int grid = static_cast<int>(std::min<int64_t>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535));
  mxfp8_to_mxfp6_pack_kernel<false><<<grid, kWarpsPerBlock * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      w_f8.data_ptr(), reinterpret_cast<const uint8_t*>(w_sc.data_ptr()),
      reinterpret_cast<uint8_t*>(w_tile.data_ptr()), N, K, sc_is_2d_block ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pack_mxfp6_from_bf16(torch::Tensor w_bf16, torch::Tensor w_tile) {
  TORCH_CHECK(w_bf16.dim() == 2 && w_bf16.is_contiguous() && w_bf16.scalar_type() == at::kBFloat16,
              "pack_mxfp6_from_bf16: w_bf16 must be contiguous bf16 [N, K]");
  const int N = static_cast<int>(w_bf16.size(0));
  const int K = static_cast<int>(w_bf16.size(1));
  const int KB = K / 32;
  TORCH_CHECK(N > 0 && N % 16 == 0 && K > 0 && K % 32 == 0, "pack_mxfp6_from_bf16: bad N/K");
  TORCH_CHECK(w_tile.is_contiguous() && w_tile.element_size() == 1 &&
                  w_tile.numel() == static_cast<int64_t>(N / 16) * KB * kKbBytesMx6,
              "pack_mxfp6_from_bf16: w_tile size mismatch");

  c10::cuda::CUDAGuard guard(w_bf16.device());
  const int64_t total_warps = static_cast<int64_t>(N) * KB;
  constexpr int kWarpsPerBlock = 8;
  const int grid = static_cast<int>(std::min<int64_t>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535));
  mxfp8_to_mxfp6_pack_kernel<true><<<grid, kWarpsPerBlock * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      w_bf16.data_ptr(), nullptr, reinterpret_cast<uint8_t*>(w_tile.data_ptr()), N, K, 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_mxfp6_to_mxfp8(torch::Tensor w_tile, torch::Tensor w_f8_out, torch::Tensor w_sc_out, bool swizzle_128x4) {
  int N = 0, K = 0;
  decode_w_tile_nk(w_tile, kKbBytesMx6, N, K, "unpack_mxfp6_to_mxfp8");
  const int KB = K / 32;
  TORCH_CHECK(w_f8_out.dim() == 2 && w_f8_out.is_contiguous() && w_f8_out.element_size() == 1 &&
                  w_f8_out.size(0) == N && w_f8_out.size(1) == K,
              "unpack_mxfp6_to_mxfp8: w_f8_out must be contiguous [N, K] 1-byte");
  const int64_t need_sc = swizzle_128x4
                              ? static_cast<int64_t>(((N + 127) / 128) * 128) * (((KB + 3) / 4) * 4)
                              : static_cast<int64_t>(N) * KB;
  TORCH_CHECK(w_sc_out.is_contiguous() && w_sc_out.element_size() == 1 && w_sc_out.numel() >= need_sc,
              "unpack_mxfp6_to_mxfp8: w_sc_out too small");

  c10::cuda::CUDAGuard guard(w_tile.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto* w_tile_ptr = reinterpret_cast<const uint8_t*>(w_tile.data_ptr());
  auto* w_f8_ptr = reinterpret_cast<uint8_t*>(w_f8_out.data_ptr());
  auto* w_sc_ptr = reinterpret_cast<uint8_t*>(w_sc_out.data_ptr());
  constexpr int kWarpsPerBlock = 8;
  const bool can_vec4 = ((KB & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(w_f8_ptr) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(w_sc_ptr) & 3u) == 0u);
  const int64_t total_warps = can_vec4 ? (static_cast<int64_t>(N / 16) * (KB / 4))
                                       : (static_cast<int64_t>(N / 16) * KB);
  const int grid = static_cast<int>(std::min<int64_t>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535));
  if (swizzle_128x4) {
    if (can_vec4) {
      mxfp6_to_mxfp8_unpack_vec4_kernel<true, kWarpsPerBlock><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
          w_tile_ptr, w_f8_ptr, w_sc_ptr, N, K);
    } else {
      mxfp6_to_mxfp8_unpack_kernel<true><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
          w_tile_ptr, w_f8_ptr, w_sc_ptr, N, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if ((N & 127) != 0 || (KB & 3) != 0) {
      const int grid_t = static_cast<int>(std::min<int64_t>((need_sc + 255) / 256, 65535));
      zero_swz_tail_kernel<<<grid_t, 256, 0, stream>>>(w_sc_ptr, N, KB);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  } else {
    if (can_vec4) {
      mxfp6_to_mxfp8_unpack_vec4_kernel<false, kWarpsPerBlock><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
          w_tile_ptr, w_f8_ptr, w_sc_ptr, N, K);
    } else {
      mxfp6_to_mxfp8_unpack_kernel<false><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
          w_tile_ptr, w_f8_ptr, w_sc_ptr, N, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void pack_mxfp4_from_mxfp8(torch::Tensor w_f8, torch::Tensor w_sc, bool sc_is_2d_block, torch::Tensor w_tile) {
  TORCH_CHECK(w_f8.dim() == 2 && w_f8.is_contiguous() && w_f8.element_size() == 1,
              "pack_mxfp4_from_mxfp8: w_f8 must be contiguous [N, K] 1-byte");
  TORCH_CHECK(w_sc.dim() == 2 && w_sc.is_contiguous() && w_sc.element_size() == 1,
              "pack_mxfp4_from_mxfp8: w_sc must be contiguous 2D 1-byte UE8M0");
  const int N = static_cast<int>(w_f8.size(0));
  const int K = static_cast<int>(w_f8.size(1));
  const int KB = K / 32;
  TORCH_CHECK(N > 0 && N % 16 == 0 && K > 0 && K % 32 == 0, "pack_mxfp4_from_mxfp8: bad N/K");
  if (sc_is_2d_block) {
    TORCH_CHECK(N % 32 == 0 && w_sc.size(0) == N / 32 && w_sc.size(1) == KB,
                "pack_mxfp4_from_mxfp8: 2D w_sc shape mismatch");
  } else {
    TORCH_CHECK(w_sc.size(0) == N && w_sc.size(1) == KB, "pack_mxfp4_from_mxfp8: row-wise w_sc shape mismatch");
  }
  TORCH_CHECK(w_tile.is_contiguous() && w_tile.element_size() == 1 &&
                  w_tile.numel() == static_cast<int64_t>(N / 16) * KB * kKbBytesMx4,
              "pack_mxfp4_from_mxfp8: w_tile size mismatch");

  c10::cuda::CUDAGuard guard(w_f8.device());
  const int64_t total_warps = static_cast<int64_t>(N) * KB;
  constexpr int kWarpsPerBlock = 8;
  const int grid = static_cast<int>(std::min<int64_t>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535));
  mxfp8_to_mxfp4_pack_kernel<false><<<grid, kWarpsPerBlock * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      w_f8.data_ptr(), reinterpret_cast<const uint8_t*>(w_sc.data_ptr()),
      reinterpret_cast<uint8_t*>(w_tile.data_ptr()), N, K, sc_is_2d_block ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pack_mxfp4_from_bf16(torch::Tensor w_bf16, torch::Tensor w_tile) {
  TORCH_CHECK(w_bf16.dim() == 2 && w_bf16.is_contiguous() && w_bf16.scalar_type() == at::kBFloat16,
              "pack_mxfp4_from_bf16: w_bf16 must be contiguous bf16 [N, K]");
  const int N = static_cast<int>(w_bf16.size(0));
  const int K = static_cast<int>(w_bf16.size(1));
  const int KB = K / 32;
  TORCH_CHECK(N > 0 && N % 16 == 0 && K > 0 && K % 32 == 0, "pack_mxfp4_from_bf16: bad N/K");
  TORCH_CHECK(w_tile.is_contiguous() && w_tile.element_size() == 1 &&
                  w_tile.numel() == static_cast<int64_t>(N / 16) * KB * kKbBytesMx4,
              "pack_mxfp4_from_bf16: w_tile size mismatch");

  c10::cuda::CUDAGuard guard(w_bf16.device());
  const int64_t total_warps = static_cast<int64_t>(N) * KB;
  constexpr int kWarpsPerBlock = 8;
  const int grid = static_cast<int>(std::min<int64_t>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535));
  mxfp8_to_mxfp4_pack_kernel<true><<<grid, kWarpsPerBlock * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      w_bf16.data_ptr(), nullptr, reinterpret_cast<uint8_t*>(w_tile.data_ptr()), N, K, 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_mxfp4_to_mxfp8(torch::Tensor w_tile, torch::Tensor w_f8_out, torch::Tensor w_sc_out, bool swizzle_128x4) {
  int N = 0, K = 0;
  decode_w_tile_nk(w_tile, kKbBytesMx4, N, K, "unpack_mxfp4_to_mxfp8");
  const int KB = K / 32;
  TORCH_CHECK(w_f8_out.dim() == 2 && w_f8_out.is_contiguous() && w_f8_out.element_size() == 1 &&
                  w_f8_out.size(0) == N && w_f8_out.size(1) == K,
              "unpack_mxfp4_to_mxfp8: w_f8_out must be contiguous [N, K] 1-byte");
  const int64_t need_sc = swizzle_128x4
                              ? static_cast<int64_t>(((N + 127) / 128) * 128) * (((KB + 3) / 4) * 4)
                              : static_cast<int64_t>(N) * KB;
  TORCH_CHECK(w_sc_out.is_contiguous() && w_sc_out.element_size() == 1 && w_sc_out.numel() >= need_sc,
              "unpack_mxfp4_to_mxfp8: w_sc_out too small");

  c10::cuda::CUDAGuard guard(w_tile.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t total_warps = static_cast<int64_t>(N / 16) * KB;
  constexpr int kWarpsPerBlock = 8;
  const int grid = static_cast<int>(std::min<int64_t>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock, 65535));
  if (swizzle_128x4) {
    mxfp4_to_mxfp8_unpack_kernel<true><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_tile.data_ptr()), reinterpret_cast<uint8_t*>(w_f8_out.data_ptr()),
        reinterpret_cast<uint8_t*>(w_sc_out.data_ptr()), N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if ((N & 127) != 0 || (KB & 3) != 0) {
      const int grid_t = static_cast<int>(std::min<int64_t>((need_sc + 255) / 256, 65535));
      zero_swz_tail_kernel<<<grid_t, 256, 0, stream>>>(reinterpret_cast<uint8_t*>(w_sc_out.data_ptr()), N, KB);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  } else {
    mxfp4_to_mxfp8_unpack_kernel<false><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_tile.data_ptr()), reinterpret_cast<uint8_t*>(w_f8_out.data_ptr()),
        reinterpret_cast<uint8_t*>(w_sc_out.data_ptr()), N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

template <size_t NTAB>
int64_t plan_grid_impl(const Entry (&table)[NTAB], const char* tag, int64_t W, int64_t S, int64_t KC, int64_t MR,
                       int64_t in_mode, int64_t N, int64_t K, int64_t G, int64_t sa_mode) {
  int dev = 0, sms = 0, optin = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  const Entry* e = select_entry(table, W, S, KC, MR, in_mode, K, optin, static_cast<int>(sa_mode));
  if (e == nullptr) return 0;
  if (G < 1 || K % KC || N % (16 * G) || e->smem(K) + 256 > optin) return 0;
  const int occ = e->occ(K);
  if (occ < 1 || static_cast<int64_t>(sms) * occ < G) return 0;
  const int64_t tiles_g = N / G / 16;
  return G * std::min<int64_t>((tiles_g + W - 1) / W, static_cast<int64_t>(sms) * occ / G);
}

template <size_t NTAB>
void gemv_impl(const Entry (&table)[NTAB], int kb_bytes, const char* tag, c10::optional<torch::Tensor> x,
               c10::optional<torch::Tensor> xq, c10::optional<torch::Tensor> xs, torch::Tensor w_tile,
               torch::Tensor y, int64_t W, int64_t S, int64_t KC, int64_t MR, int64_t grid, bool pdl,
               int64_t sa_mode) {
  ParamsTile p = {};
  p.G = 1;
  p.xs_mode = XS_SWZ128X4;
  decode_w_tile_nk(w_tile, kb_bytes, p.N, p.K, tag);
  p.w_tile = reinterpret_cast<const uint8_t*>(w_tile.data_ptr());
  TORCH_CHECK(y.scalar_type() == at::kBFloat16 && y.stride(1) == 1 && y.size(1) == p.N, tag, ": y layout");
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.ldy = static_cast<int>(y.stride(0));

  int in_mode;
  if (x.has_value()) {
    in_mode = IN_BF16;
    TORCH_CHECK(x->scalar_type() == at::kBFloat16 && x->dim() == 2 && x->size(1) == p.K && x->stride(1) == 1, tag,
                ": x must be bf16 [M, K]");
    p.x = reinterpret_cast<const __nv_bfloat16*>(x->data_ptr());
    p.M = static_cast<int>(x->size(0));
    p.ldx = static_cast<int>(x->stride(0));
    TORCH_CHECK((p.ldx % 8) == 0 && (reinterpret_cast<uintptr_t>(p.x) % 16) == 0, tag,
                ": x rows must be 16-B aligned");
  } else {
    in_mode = IN_QUANT;
    TORCH_CHECK(xq.has_value() && xs.has_value(), tag, ": need x or (xq, xs)");
    TORCH_CHECK(xq->dim() == 2 && xq->size(1) == p.K && xq->stride(1) == 1 && xq->element_size() == 1, tag,
                ": xq must be e4m3 [M, K]");
    p.xq = reinterpret_cast<const uint8_t*>(xq->data_ptr());
    p.xs = reinterpret_cast<const uint8_t*>(xs->data_ptr());
    p.M = static_cast<int>(xq->size(0));
    p.ldxq = static_cast<int>(xq->stride(0));
    TORCH_CHECK((p.ldxq % 8) == 0 && (reinterpret_cast<uintptr_t>(p.xq) % 8) == 0, tag,
                ": xq rows must be 8-B aligned");
    const int64_t need = ((p.M + 127) / 128) * 128 * (((p.K / 32) + 3) / 4) * 4;
    TORCH_CHECK(xs->numel() * xs->element_size() >= need, tag, ": xs is not a 128x4-swizzled scale");
  }
  TORCH_CHECK(p.M >= 1 && p.M <= MR && y.size(0) == p.M, tag, ": M must be 1..MR");
  TORCH_CHECK(p.K % KC == 0 && p.N % 16 == 0, tag, ": shape");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(p.w_tile) % 16) == 0, tag, ": w_tile alignment");
  TORCH_CHECK(grid >= 1, tag, ": grid");
  const Entry* e = select_entry(table, W, S, KC, MR, in_mode, p.K, get_optin_smem(), static_cast<int>(sa_mode));
  TORCH_CHECK(e != nullptr, tag, ": config W=", W, " S=", S, " KC=", KC, " MR=", MR, " sa=", sa_mode,
              " not compiled");
  e->launch(p, static_cast<int>(grid), pdl);
}

template <size_t NTAB>
void gemv_grouped_impl(const Entry (&table)[NTAB], int kb_bytes, const char* tag, torch::Tensor xq, torch::Tensor xs,
                       torch::Tensor w_tile, torch::Tensor y, int64_t W, int64_t S, int64_t KC, int64_t MR,
                       int64_t grid, bool pdl, int64_t G, int64_t sa_mode) {
  ParamsTile p = {};
  decode_w_tile_nk(w_tile, kb_bytes, p.N, p.K, tag);
  TORCH_CHECK(xq.dim() == 3 && xq.element_size() == 1 && xq.size(1) == G && xq.size(2) == p.K && xq.stride(2) == 1,
              tag, ": xq must be e4m3 [M, G, K]");
  TORCH_CHECK(xs.dim() == 3 && xs.scalar_type() == at::kInt && xs.size(0) == xq.size(0) && xs.size(1) == G &&
                  xs.size(2) * 128 == p.K && (xs.stride(0) == 1 || xs.size(0) == 1),
              tag, ": xs must be MN-major int32-packed ue8m0 [M, G, K/128]");
  TORCH_CHECK(y.scalar_type() == at::kBFloat16 && y.dim() == 2 && y.stride(1) == 1 && y.size(1) == p.N, tag,
              ": y must be bf16 [M, G*D]");
  p.G = static_cast<int>(G);
  p.w_tile = reinterpret_cast<const uint8_t*>(w_tile.data_ptr());
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.ldy = static_cast<int>(y.stride(0));
  p.xq = reinterpret_cast<const uint8_t*>(xq.data_ptr());
  p.ldxq = static_cast<int>(xq.stride(0));
  p.xq_gstride = xq.stride(1);
  p.xs = reinterpret_cast<const uint8_t*>(xs.data_ptr());
  p.xs_mode = XS_DG_PACKED;
  p.xs_tal = static_cast<int>(xs.stride(2));
  p.xs_gstride = xs.stride(1);
  p.M = static_cast<int>(xq.size(0));
  TORCH_CHECK((p.ldxq % 8) == 0 && (p.xq_gstride % 8) == 0 && (reinterpret_cast<uintptr_t>(p.xq) % 8) == 0, tag,
              ": xq rows must be 8-B aligned");
  TORCH_CHECK(p.M >= 1 && p.M <= MR && y.size(0) == p.M && p.xs_tal >= p.M, tag, ": M must be 1..MR");
  TORCH_CHECK(p.K % KC == 0 && p.N % (16 * G) == 0, tag, ": shape");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(p.w_tile) % 16) == 0, tag, ": w_tile alignment");
  TORCH_CHECK(grid >= G && grid % G == 0, tag, ": grid must be a multiple of G");
  const Entry* e = select_entry(table, W, S, KC, MR, IN_QUANT, p.K, get_optin_smem(), static_cast<int>(sa_mode));
  TORCH_CHECK(e != nullptr, tag, ": config not compiled");
  e->launch(p, static_cast<int>(grid), pdl);
}

int64_t plan_grid_mxfp6(int64_t W, int64_t S, int64_t KC, int64_t MR, int64_t in_mode, int64_t N, int64_t K,
                        int64_t G, int64_t sa_mode) {
  return plan_grid_impl(kTableMx6, "dense_gemv_mxfp6", W, S, KC, MR, in_mode, N, K, G, sa_mode);
}

void gemv_mxfp6(c10::optional<torch::Tensor> x, c10::optional<torch::Tensor> xq, c10::optional<torch::Tensor> xs,
                torch::Tensor w_tile, torch::Tensor y, int64_t W, int64_t S, int64_t KC, int64_t MR, int64_t grid,
                bool pdl, int64_t sa_mode) {
  gemv_impl(kTableMx6, kKbBytesMx6, "dense_gemv_mxfp6", x, xq, xs, w_tile, y, W, S, KC, MR, grid, pdl, sa_mode);
}

void gemv_mxfp6_grouped(torch::Tensor xq, torch::Tensor xs, torch::Tensor w_tile, torch::Tensor y, int64_t W,
                        int64_t S, int64_t KC, int64_t MR, int64_t grid, bool pdl, int64_t G, int64_t sa_mode) {
  gemv_grouped_impl(kTableMx6, kKbBytesMx6, "dense_gemv_mxfp6", xq, xs, w_tile, y, W, S, KC, MR, grid, pdl, G,
                    sa_mode);
}

int64_t plan_grid_mxfp4(int64_t W, int64_t S, int64_t KC, int64_t MR, int64_t in_mode, int64_t N, int64_t K,
                        int64_t G, int64_t sa_mode) {
  return plan_grid_impl(kTableMx4, "dense_gemv_mxfp4", W, S, KC, MR, in_mode, N, K, G, sa_mode);
}

void gemv_mxfp4(c10::optional<torch::Tensor> x, c10::optional<torch::Tensor> xq, c10::optional<torch::Tensor> xs,
                torch::Tensor w_tile, torch::Tensor y, int64_t W, int64_t S, int64_t KC, int64_t MR, int64_t grid,
                bool pdl, int64_t sa_mode) {
  gemv_impl(kTableMx4, kKbBytesMx4, "dense_gemv_mxfp4", x, xq, xs, w_tile, y, W, S, KC, MR, grid, pdl, sa_mode);
}

void gemv_mxfp4_grouped(torch::Tensor xq, torch::Tensor xs, torch::Tensor w_tile, torch::Tensor y, int64_t W,
                        int64_t S, int64_t KC, int64_t MR, int64_t grid, bool pdl, int64_t G, int64_t sa_mode) {
  gemv_grouped_impl(kTableMx4, kKbBytesMx4, "dense_gemv_mxfp4", xq, xs, w_tile, y, W, S, KC, MR, grid, pdl, G,
                    sa_mode);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_mxfp6_from_mxfp8", &pack_mxfp6_from_mxfp8, "Pack MXFP8 -> single contiguous lane-aligned MXFP6 w_tile");
  m.def("pack_mxfp6_from_bf16", &pack_mxfp6_from_bf16, "Pack BF16 -> single contiguous lane-aligned MXFP6 w_tile");
  m.def("unpack_mxfp6_to_mxfp8", &unpack_mxfp6_to_mxfp8,
        "Fused lossless unpack MXFP6 w_tile -> MXFP8 + linear/F8_128x4 scales");
  m.def("pack_mxfp4_from_mxfp8", &pack_mxfp4_from_mxfp8, "Pack MXFP8 -> single contiguous lane-aligned MXFP4 w_tile");
  m.def("pack_mxfp4_from_bf16", &pack_mxfp4_from_bf16, "Pack BF16 -> single contiguous lane-aligned MXFP4 w_tile");
  m.def("unpack_mxfp4_to_mxfp8", &unpack_mxfp4_to_mxfp8,
        "Fused lossless unpack MXFP4 w_tile -> MXFP8 + linear/F8_128x4 scales");
  m.def("gemv_mxfp6", &gemv_mxfp6, "Blackwell sm_121a MXFP6 (E2M3 x E4M3) dense GEMV", py::arg("x"), py::arg("xq"),
        py::arg("xs"), py::arg("w_tile"), py::arg("y"), py::arg("W"), py::arg("S"), py::arg("KC"), py::arg("MR"),
        py::arg("grid"), py::arg("pdl"), py::arg("sa_mode") = -1);
  m.def("gemv_mxfp6_grouped", &gemv_mxfp6_grouped, "Blackwell sm_121a MXFP6 grouped GEMV (o_proj wo_a)",
        py::arg("xq"), py::arg("xs"), py::arg("w_tile"), py::arg("y"), py::arg("W"), py::arg("S"), py::arg("KC"),
        py::arg("MR"), py::arg("grid"), py::arg("pdl"), py::arg("G"), py::arg("sa_mode") = -1);
  m.def("plan_grid_mxfp6", &plan_grid_mxfp6, "Persistent grid for MXFP6 GEMV, 0 if unsupported", py::arg("W"),
        py::arg("S"), py::arg("KC"), py::arg("MR"), py::arg("in_mode"), py::arg("N"), py::arg("K"), py::arg("G") = 1,
        py::arg("sa_mode") = -1);
  m.def("gemv_mxfp4", &gemv_mxfp4, "Blackwell sm_121a MXFP4 (E2M1 x E4M3) dense GEMV", py::arg("x"), py::arg("xq"),
        py::arg("xs"), py::arg("w_tile"), py::arg("y"), py::arg("W"), py::arg("S"), py::arg("KC"), py::arg("MR"),
        py::arg("grid"), py::arg("pdl"), py::arg("sa_mode") = -1);
  m.def("gemv_mxfp4_grouped", &gemv_mxfp4_grouped, "Blackwell sm_121a MXFP4 grouped GEMV (o_proj wo_a)",
        py::arg("xq"), py::arg("xs"), py::arg("w_tile"), py::arg("y"), py::arg("W"), py::arg("S"), py::arg("KC"),
        py::arg("MR"), py::arg("grid"), py::arg("pdl"), py::arg("G"), py::arg("sa_mode") = -1);
  m.def("plan_grid_mxfp4", &plan_grid_mxfp4, "Persistent grid for MXFP4 GEMV, 0 if unsupported", py::arg("W"),
        py::arg("S"), py::arg("KC"), py::arg("MR"), py::arg("in_mode"), py::arg("N"), py::arg("K"), py::arg("G") = 1,
        py::arg("sa_mode") = -1);
}
