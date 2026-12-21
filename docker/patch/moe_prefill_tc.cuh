// dsv41 moe_prefill_tc: routed-expert MoE prefill on tensor cores, EXL3 MCG trellis decoded once per
// (expert, row chunk, column tile) and reused for every routed row of the chunk (DSV41_MOE_PREFILL_TC=1).
//
// Replaces, for prefill-sized calls, vllm_exl3's apply_exl3_fused_moe: exllamav3 exl3_moe (decodes every
// 16x16 trellis tile once per 16 routed rows) plus the fat path (reconstructs fat experts to fp16, cuBLAS).
//
// Two persistent kernels after a one-block work-list kernel, no host sync:
//   gu_kernel<KG>  unit = (expert, <= 64 sorted rows, 256 or 128 intermediate columns of gate AND up)
//                  K loop over the hidden dim in 128-blocks. The input rotation of block kb + 1
//                  (fp16(x) * suh, 128-point Hadamard in fp32, / sqrt(128), fp16) for gate and up is
//                  computed by the warps between the MMAs of block kb into the other A buffer, so the
//                  rotation work hides under the tensor work. Each warp decodes its 16x16 gate and up
//                  tiles once per k16 step (ExLlamaV3's dq_dispatch: the same fp16 weights as every
//                  other EXL3 path) and feeds them to all row blocks of the chunk (mma.sync m16n8k16,
//                  fp32 accumulate). Epilogue per 128-column block: output Hadamard (fp32) * svh,
//                  swiglu clamp, silu(g) * u in fp32 (the fat path's math), fp16, * down suh,
//                  Hadamard -> A2 [sorted row, intermediate] fp16.
//   dn_kernel<KD>  unit = (expert, <= 64 sorted rows, 128 hidden columns), 2 CTAs per SM (<= 128 registers:
//                  the second CTA's MMAs cover one CTA's prologue, barriers and epilogue); K = intermediate;
//                  epilogue: output Hadamard (fp32) * svh * routing weight, fp32 atomic add into out.
// Per output element the K sum runs in ascending k16 order inside one CTA (no split-K).
//
// Device code only (no torch): kernel_study/moe_prefill/host_compile.sh compiles it standalone on the
// host for ptxas resource checks. Build against ExLlamaV3's extension headers (MIT, Turboderp):
// include dirs <exllamav3>/exllamav3_ext and <exllamav3>/exllamav3_ext/quant.
#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>

#include "util.cuh"            // half4, half2_uint32, half_uint16
#include "ptx.cuh"             // FragA/B/C, ptx_mma_m16n8k16, ldsm4, cp_async*
#include "exl3_dq.cuh"         // dq_dispatch<K, cb>: ExLlamaV3's trellis decode in MMA B-fragment layout

namespace dsv41_tc {

constexpr int kThreads = 256;          // 8 warps
constexpr int kMt1 = 64;               // gate/up rows per unit (2 CTAs per SM)
constexpr int kMt2 = 64;               // down rows per unit (2 CTAs per SM)
constexpr int kSlabItems = 16;         // items rotated per L2-resident slab (16 x 1.28 MiB = 20 MiB)
constexpr int kRowsW2 = kMt2 / 8;      // down epilogue rows per warp
constexpr int kKb = 128;               // k-block: one Hadamard block of the input dim
constexpr int kCpitch = 136;           // fp32 epilogue tile row pitch (floats; conflict-free float2 stores)
constexpr int kCbMcg = 1;              // exl3_dq codebook index for MCG
constexpr float kRScale = 0.088388347648f;  // 1 / sqrt(128), ExLlamaV3's constant

// ctrl[]: written by worklist_kernel, read by the two persistent kernels.
constexpr int kCtrlItems1 = 0;
constexpr int kCtrlItems2 = 1;
constexpr int kCtrlTicket1 = 2;
constexpr int kCtrlTicket2 = 3;
constexpr int kCtrlInts = 4;

// Shared memory (bytes).
// gu (2 CTAs/SM, NB=1 = 128 cols): A [2 stages][2 proj][64 rows][64 halves = 128 B] = 32 KiB
// + B [2 stages][2 mat][4 k16][8 tiles][32 K] + s_unit.
// Epilogue reuses smem in two 32-row halves: 2 * 32 * 136 * 4 = 34,816 B <= kGuA + 2 * gu_stage_bytes(2).
// dn (2 CTAs/SM): A2 [2 stages][64 rows][256 B] + B [2 stages][8 k16][8 tiles][32 K] + s_tok + s_w + s_unit.
constexpr int kGuA = 2 * 2 * kMt1 * 128;
constexpr int kDnA = 2 * kMt2 * 256;
__host__ __device__ constexpr int gu_stage_bytes(int kg) { return 2 * 4 * 8 * 32 * kg; }
__host__ __device__ constexpr int dn_stage_bytes(int kd) { return 8 * 8 * 32 * kd; }
__host__ __device__ constexpr int gu_smem_bytes(int kg) { return kGuA + 2 * gu_stage_bytes(kg) + 16; }
__host__ __device__ constexpr int dn_smem_bytes(int kd) { return kDnA + 2 * dn_stage_bytes(kd) + kMt2 * 4 + kMt2 * 2 + 16; }
static_assert(2 * (kMt1 / 2) * kCpitch * 4 <= kGuA + 2 * gu_stage_bytes(2), "gu half-epilogue tile must fit below s_unit");
static_assert(kMt2 * kCpitch * 4 <= kDnA + 2 * dn_stage_bytes(2), "dn epilogue tile must fit below s_tok");
static_assert(gu_smem_bytes(4) <= 50176 && dn_smem_bytes(4) <= 50176, "sm_12x: 2 CTAs/SM smem budget (<= 49 KiB/CTA)");

// Per-expert pointer tables (vllm_exl3's layer._exl3_ptrs, int64 data_ptr per local expert).
struct Tables {
    const uint16_t* const* gate_trellis;
    const half* const* gate_suh;
    const half* const* gate_svh;
    const uint16_t* const* up_trellis;
    const half* const* up_suh;
    const half* const* up_svh;
    const uint16_t* const* down_trellis;
    const half* const* down_suh;
    const half* const* down_svh;
};

// Row-major [rows][128 halves] tile, 16-byte chunks XOR-swizzled by row so ldmatrix is conflict-free.
__device__ __forceinline__ int a_off(int r, int chunk) { return r * 256 + ((chunk ^ (r & 7)) << 4); }
// Row-major [rows][64 halves] half-k-block tile, 16-byte chunks XOR-swizzled by row for conflict-free ldmatrix.
__device__ __forceinline__ int a_off_hk(int r, int chunk) { return r * 128 + ((chunk ^ (r & 7)) << 4); }

// The 5 cross-lane butterfly stages of ExLlamaV3's shuffle_had_f4x32 / shuffle_had_f2x32 (lane l holds
// elements 4l..4l+3). There a lane whose stage bit is set flips the sign bit of its own value and adds
// the partner's: round(-v + p). fmaf(-1, v, p) is that same single rounding (the product is exact), so
// one FFMA replaces the LOP3 + FADD pair and the results are bit-identical, NaN and signed zero included.
__device__ __forceinline__ void had_x32(float& h0, float& h1, float& h2, float& h3, int lane)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, h0, i);
        const float p1 = __shfl_xor_sync(0xffffffffu, h1, i);
        const float p2 = __shfl_xor_sync(0xffffffffu, h2, i);
        const float p3 = __shfl_xor_sync(0xffffffffu, h3, i);
        const float sg = (lane & i) ? -1.0f : 1.0f;
        h0 = fmaf(sg, h0, p0);
        h1 = fmaf(sg, h1, p1);
        h2 = fmaf(sg, h2, p2);
        h3 = fmaf(sg, h3, p3);
    }
}

// fp16 in -> * scale (fp16) -> 128-point Hadamard (fp32) -> / sqrt(128) -> fp16: ExLlamaV3's
// had_hf_r_128_inner<pre_scale = true, post_scale = false>, op for op (had_x32 above). Lane l holds
// elements 4l..4l+3.
__device__ __forceinline__ uint2 had_hf_pre(half2 x01, half2 x23, half4 s, int lane)
{
    half2 p0 = __hmul2(x01, s.x);
    half2 p1 = __hmul2(x23, s.y);
    float v0 = __low2float(p0);
    float v1 = __high2float(p0);
    float v2 = __low2float(p1);
    float v3 = __high2float(p1);
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    had_x32(h0, h1, h2, h3, lane);
    half2_uint32 o0(__floats2half2_rn(h0 * kRScale, h1 * kRScale));
    half2_uint32 o1(__floats2half2_rn(h2 * kRScale, h3 * kRScale));
    return make_uint2(o0.as_uint32, o1.as_uint32);
}

// fp32 in -> 128-point Hadamard -> / sqrt(128) -> * scale (fp16 -> fp32): ExLlamaV3's
// had_ff_r_128_inner<pre_scale = false, post_scale = true> (the fat path's output rotation), op for op.
__device__ __forceinline__ float4 had_ff_post(float4 v, const half* __restrict__ scale4, int lane)
{
    float s0 = v.x + v.y;
    float d0 = v.x - v.y;
    float s1 = v.z + v.w;
    float d1 = v.z - v.w;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;
    had_x32(v.x, v.y, v.z, v.w, lane);
    v.x *= kRScale;
    v.y *= kRScale;
    v.z *= kRScale;
    v.w *= kRScale;
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(scale4));
    half2_uint32 sa(raw.x), sb(raw.y);
    v.x *= __low2float(sa.as_half2);
    v.y *= __high2float(sa.as_half2);
    v.z *= __low2float(sb.as_half2);
    v.w *= __high2float(sb.as_half2);
    return v;
}

__device__ __forceinline__ half4 ld_half4(const half* __restrict__ p)
{
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    half2_uint32 a(raw.x), b(raw.y);
    return half4(a.as_half2, b.as_half2);
}

// torch.clamp semantics (NaN propagates), as the fat path's clamp_ calls.
__device__ __forceinline__ float clamp_hi(float v, float hi) { return isnan(v) ? v : fminf(v, hi); }
__device__ __forceinline__ float clamp_lohi(float v, float lo, float hi) { return isnan(v) ? v : fminf(fmaxf(v, lo), hi); }

// The fat path: act = sigmoid(g) * g * u in fp32 (torch.sigmoid = 1 / (1 + exp(-g))), act.half().
__device__ __forceinline__ float silu_mul(float g, float u, float limit)
{
    if (limit > 0.0f) {
        g = clamp_hi(g, limit);
        u = clamp_lohi(u, -limit, limit);
    }
    float sg = 1.0f / (1.0f + expf(-g));
    float a = sg * g;
    return a * u;
}

// A route has a unique destination in split mode. Match one FP32
// global atomic addition to +0, including signed-zero and denormal inputs.
// The explicit add also preserves the rounding after weighting.
__device__ __forceinline__ float slot_value(float x)
{
    float result;
    asm("add.rn.ftz.f32 %0, %1, 0f00000000;" : "=f"(result) : "f"(x));
    return result;
}

__device__ __forceinline__ void store_slot4(float* p, float4 v)
{
    *reinterpret_cast<float4*>(p) = make_float4(slot_value(v.x), slot_value(v.y),
                                               slot_value(v.z), slot_value(v.w));
}

__device__ __forceinline__ void atomic_add4(float* p, float4 v)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    atomicAdd(reinterpret_cast<float4*>(p), v);
#else
    atomicAdd(p + 0, v.x);
    atomicAdd(p + 1, v.y);
    atomicAdd(p + 2, v.z);
    atomicAdd(p + 3, v.w);
#endif
}

__device__ __forceinline__ void atomic_add4_bf16(__nv_bfloat16* p, float4 v)
{
    __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t u01 = *reinterpret_cast<uint32_t*>(&b01);
    uint32_t u23 = *reinterpret_cast<uint32_t*>(&b23);
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(p), "r"(u01) : "memory");
    asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(p + 2), "r"(u23) : "memory");
#else
    atomicAdd(reinterpret_cast<__nv_bfloat162*>(p), b01);
    atomicAdd(reinterpret_cast<__nv_bfloat162*>(p + 2), b23);
#endif
}

template <bool BF16>
__device__ __forceinline__ void to_half(uint2 raw, half2& x01, half2& x23)
{
    if constexpr (BF16) {
        // torch's bf16 -> fp16 (x.half()): exact widen to fp32, round to nearest fp16.
        __nv_bfloat162 b01 = *reinterpret_cast<__nv_bfloat162*>(&raw.x);
        __nv_bfloat162 b23 = *reinterpret_cast<__nv_bfloat162*>(&raw.y);
        float2 f01 = __bfloat1622float2(b01);
        float2 f23 = __bfloat1622float2(b23);
        x01 = __floats2half2_rn(f01.x, f01.y);
        x23 = __floats2half2_rn(f23.x, f23.y);
    } else {
        half2_uint32 a(raw.x), b(raw.y);
        x01 = a.as_half2;
        x23 = b.as_half2;
    }
}

// ----------------------------------------------------------------------------------------------- work list
// One block of 1024 threads, n_exp <= 1024. counts[e] = routed rows of local expert e (counts[n_exp] = the
// invalid-id sentinel, excluded). Rows of expert e sit at sorted positions [off_e, off_e + n_e) (stable
// argsort of the local ids). Writes items (expert, first sorted row, rows, 0): kMt1-row chunks for the
// gate/up kernel, kMt2-row chunks for the down kernel, the item counts and zeroed tickets.
__global__ void __launch_bounds__(1024) worklist_kernel(const int64_t* __restrict__ counts, int n_exp,
                                                        int4* __restrict__ items1, int4* __restrict__ items2,
                                                        int* __restrict__ ctrl)
{
    __shared__ int s_warp[3][32];
    const int e = threadIdx.x;
    const int lane = e & 31;
    const int warp = e >> 5;
    const int n = e < n_exp ? (int) counts[e] : 0;
    int v[3] = {n, (n + kMt1 - 1) / kMt1, (n + kMt2 - 1) / kMt2};
    int inc[3] = {v[0], v[1], v[2]};
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int o = __shfl_up_sync(0xffffffffu, inc[j], d);
            if (lane >= d) inc[j] += o;
        }
    }
    if (lane == 31) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) s_warp[j][warp] = inc[j];
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int t = lane < nw ? s_warp[j][lane] : 0;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int o = __shfl_up_sync(0xffffffffu, t, d);
                if (lane >= d) t += o;
            }
            s_warp[j][lane] = t;  // inclusive scan of warp totals
        }
    }
    __syncthreads();
    int ex[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) ex[j] = inc[j] - v[j] + (warp ? s_warp[j][warp - 1] : 0);
    for (int c = 0; c < v[1]; ++c) items1[ex[1] + c] = make_int4(e, ex[0] + c * kMt1, min(kMt1, n - c * kMt1), 0);
    for (int c = 0; c < v[2]; ++c) items2[ex[2] + c] = make_int4(e, ex[0] + c * kMt2, min(kMt2, n - c * kMt2), 0);
    if (e == blockDim.x - 1) {
        ctrl[kCtrlItems1] = ex[1] + v[1];
        ctrl[kCtrlItems2] = ex[2] + v[2];
        ctrl[kCtrlTicket1] = 0;
        ctrl[kCtrlTicket2] = 0;
    }
}

template <int MT1, int MT2>
__global__ void __launch_bounds__(1024) worklist_kernel_t(const int64_t* __restrict__ counts, int n_exp,
                                                          int4* __restrict__ items1, int4* __restrict__ items2,
                                                          int* __restrict__ ctrl)
{
    __shared__ int s_warp[3][32];
    const int e = threadIdx.x;
    const int lane = e & 31;
    const int warp = e >> 5;
    const int n = e < n_exp ? (int) counts[e] : 0;
    int v[3] = {n, (n + MT1 - 1) / MT1, (n + MT2 - 1) / MT2};
    int inc[3] = {v[0], v[1], v[2]};
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int o = __shfl_up_sync(0xffffffffu, inc[j], d);
            if (lane >= d) inc[j] += o;
        }
    }
    if (lane == 31) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) s_warp[j][warp] = inc[j];
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int t = lane < nw ? s_warp[j][lane] : 0;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int o = __shfl_up_sync(0xffffffffu, t, d);
                if (lane >= d) t += o;
            }
            s_warp[j][lane] = t;
        }
    }
    __syncthreads();
    int ex[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) ex[j] = inc[j] - v[j] + (warp ? s_warp[j][warp - 1] : 0);
    for (int c = 0; c < v[1]; ++c) items1[ex[1] + c] = make_int4(e, ex[0] + c * MT1, min(MT1, n - c * MT1), 0);
    for (int c = 0; c < v[2]; ++c) items2[ex[2] + c] = make_int4(e, ex[0] + c * MT2, min(MT2, n - c * MT2), 0);
    if (e == blockDim.x - 1) {
        ctrl[kCtrlItems1] = ex[1] + v[1];
        ctrl[kCtrlItems2] = ex[2] + v[2];
        ctrl[kCtrlTicket1] = 0;
        ctrl[kCtrlTicket2] = 0;
    }
}

// ----------------------------------------------------------------------------------------------- gate/up
// Cooperative 2-CTAs/SM gate/up kernel: processes items in L2-resident slabs of kSlabItems (16 items = 20 MiB).
// Phase A rotates each slab item's x once (instead of 5x across column units) into x_rot [slot][2][64][hidden].
// Phase B runs NB=1 (128-col) double-buffered half-k-block units at 2 CTAs/SM (<= 128 regs, <= 49 KiB smem).
template <int KG>
__device__ __forceinline__ void gu_unit_nb1(const half* __restrict__ x_rot_slot, int hidden, int inter,
                                            const Tables& tb, half* __restrict__ a2, float limit, char* smem,
                                            int e, int row0, int nrows, int col0)
{
    constexpr int kTileB = 32 * KG;              // bytes of one 16x16 trellis tile
    constexpr int kRowB = 8 * kTileB;            // smem bytes per (matrix, k16) row of 8 tiles (128 cols)
    constexpr int kStageB = 8 * kRowB;           // 2 matrices x 4 k16 rows
    constexpr int kChunksRow = kRowB / 16;       // 16-byte chunks per (matrix, k16) row
    constexpr int kChunksB = 8 * kChunksRow;
    constexpr int kStageA = 2 * kMt1 * 128;      // 2 proj x 64 rows x 64 halves (16 KiB)
    static_assert(kStageB == gu_stage_bytes(KG), "stage layout");

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hkblocks = hidden >> 6;            // 64-element half-k-blocks (hidden / 64)
    const int n16 = inter >> 4;
    const int mblocks = __shfl_sync(0xffffffffu, (nrows + 15) >> 4, 0);
    const uint16_t* __restrict__ wg = tb.gate_trellis[e];
    const uint16_t* __restrict__ wu = tb.up_trellis[e];
    char* sA = smem;
    char* sB = smem + kGuA;

    auto load_ab = [&](int hk, int st) {
        char* a_dst = sA + st * kStageA;
        #pragma unroll
        for (int q = threadIdx.x; q < 2 * kMt1 * 8; q += kThreads) {
            const int proj = q >> 9;
            const int r = (q >> 3) & 63;
            const int c = q & 7;
            if (r < nrows) cp_async(a_dst + proj * (kMt1 * 128) + a_off_hk(r, c),
                                    x_rot_slot + (((size_t) proj * kMt1 + r) * hidden + hk * 64 + c * 8));
        }
        char* b_dst = sB + st * kStageB;
        for (int q = threadIdx.x; q < kChunksB; q += kThreads) {
            const int mk = q / kChunksRow;
            const int j = q - mk * kChunksRow;
            const uint16_t* w = (mk >> 2) ? wu : wg;
            const uint16_t* src = w + ((size_t) (hk * 4 + (mk & 3)) * n16 + (col0 >> 4)) * (16 * KG) + j * 8;
            cp_async(b_dst + mk * kRowB + j * 16, src);
        }
    };

    FragC cg[4][2];
    FragC cu[4][2];
    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        cg[mb][0] = {};
        cg[mb][1] = {};
        cu[mb][0] = {};
        cu[mb][1] = {};
    }

    load_ab(0, 0);
    cp_async_fence();
    if (hkblocks > 1) load_ab(1, 1);
    cp_async_fence();

    for (int hk = 0; hk < hkblocks; ++hk) {
        const int st = hk & 1;
        cp_async_wait<1>();
        __syncthreads();
        const char* ag = sA + st * kStageA;
        const char* au = ag + kMt1 * 128;
        const char* bst = sB + st * kStageB;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            FragB bg0, bg1, bu0, bu1;
            dq_dispatch<KG, kCbMcg>(reinterpret_cast<const uint32_t*>(bst + kk * kRowB + warp * kTileB),
                                    lane << 3, bg0, bg1);
            dq_dispatch<KG, kCbMcg>(reinterpret_cast<const uint32_t*>(bst + (4 + kk) * kRowB + warp * kTileB),
                                    lane << 3, bu0, bu1);
            #pragma unroll
            for (int mb = 0; mb < 4; ++mb) {
                if (mb < mblocks) {
                    const int off = a_off_hk(mb * 16 + (lane & 15), 2 * kk + (lane >> 4));
                    FragA fa, fu;
                    ldsm4(fa, ag + off);
                    ldsm4(fu, au + off);
                    ptx_mma_m16n8k16(fa, bg0, cg[mb][0]);
                    ptx_mma_m16n8k16(fa, bg1, cg[mb][1]);
                    ptx_mma_m16n8k16(fu, bu0, cu[mb][0]);
                    ptx_mma_m16n8k16(fu, bu1, cu[mb][1]);
                }
            }
        }
        __syncthreads();
        if (hk + 2 < hkblocks) load_ab(hk + 2, st);
        cp_async_fence();
    }
    cp_async_wait<0>();

    // Epilogue: 128-column Hadamard block processed in two 32-row halves so 2 * 32 * 136 * 4 = 34.8 KiB fits smem.
    constexpr int kHalfRows = kMt1 / 2;
    float* Cg = reinterpret_cast<float*>(smem);
    float* Cu = Cg + kHalfRows * kCpitch;
    const half* __restrict__ svh_g = tb.gate_svh[e];
    const half* __restrict__ svh_u = tb.up_svh[e];
    const half* __restrict__ suh_d = tb.down_suh[e];
    const int cb = col0 + 4 * lane;
    const half4 sd = ld_half4(suh_d + cb);

    #pragma unroll
    for (int hm = 0; hm < 2; ++hm) {
        if (hm) __syncthreads();
        #pragma unroll
        for (int dm = 0; dm < 2; ++dm) {
            const int mb = hm * 2 + dm;
            if (mb < mblocks) {
                const int r0 = dm * 16 + (lane >> 2);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c = warp * 16 + n * 8 + (lane & 3) * 2;
                    *reinterpret_cast<float2*>(Cg + r0 * kCpitch + c) = make_float2(cg[mb][n][0], cg[mb][n][1]);
                    *reinterpret_cast<float2*>(Cg + (r0 + 8) * kCpitch + c) = make_float2(cg[mb][n][2], cg[mb][n][3]);
                    *reinterpret_cast<float2*>(Cu + r0 * kCpitch + c) = make_float2(cu[mb][n][0], cu[mb][n][1]);
                    *reinterpret_cast<float2*>(Cu + (r0 + 8) * kCpitch + c) = make_float2(cu[mb][n][2], cu[mb][n][3]);
                }
            }
        }
        __syncthreads();
        const int rbase = hm * 32 + 4 * warp;
        const int wr = __any_sync(0xffffffffu, rbase < nrows) ? 4 : 0;
        #pragma unroll 2
        for (int i = 0; i < wr; ++i) {
            const int rl = 4 * warp + i;
            const int r = hm * 32 + rl;
            float4 g = had_ff_post(*reinterpret_cast<const float4*>(Cg + rl * kCpitch + 4 * lane), svh_g + cb, lane);
            float4 u = had_ff_post(*reinterpret_cast<const float4*>(Cu + rl * kCpitch + 4 * lane), svh_u + cb, lane);
            half2 a01 = __floats2half2_rn(silu_mul(g.x, u.x, limit), silu_mul(g.y, u.y, limit));
            half2 a23 = __floats2half2_rn(silu_mul(g.z, u.z, limit), silu_mul(g.w, u.w, limit));
            const uint2 o = had_hf_pre(a01, a23, sd, lane);
            if (r < nrows) *reinterpret_cast<uint2*>(a2 + (size_t) (row0 + r) * inter + cb) = o;
        }
    }
    __syncthreads();
}

template <int KG, bool BF16>
__global__ void __launch_bounds__(kThreads, 2)
gu_kernel(const void* __restrict__ x, int hidden, int inter, Tables tb, const int* __restrict__ token_sorted,
          const int4* __restrict__ items, int* __restrict__ ctrl, half* __restrict__ a2, float limit,
          half* __restrict__ x_rot)
{
    const int n_items = ctrl[kCtrlItems1];
    if (n_items <= 0) return;
    extern __shared__ __align__(16) char smem[];
    int* s_unit = reinterpret_cast<int*>(smem + kGuA + 2 * gu_stage_bytes(KG));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kblocks = hidden / kKb;
    const int nt = inter >> 7;
    auto grid = cooperative_groups::this_grid();

    for (int base = 0; base < n_items; base += kSlabItems) {
        const int n_slab = min(kSlabItems, n_items - base);
        const int rot_tasks = n_slab * kblocks;
        // Phase A: cooperatively rotate slab items once into L2-resident x_rot [slot][2][64][hidden].
        for (int t = blockIdx.x; t < rot_tasks; t += gridDim.x) {
            const int slot = t / kblocks;
            const int kb = t - slot * kblocks;
            const int4 it = items[base + slot];
            const int e = it.x;
            const int row0 = it.y;
            const int nrows = it.z;
            const int wr_rot = __any_sync(0xffffffffu, 8 * warp < nrows) ? 8 : 0;
            const half4 sg = ld_half4(tb.gate_suh[e] + kb * kKb + 4 * lane);
            const half4 su = ld_half4(tb.up_suh[e] + kb * kKb + 4 * lane);
            half* dst_g = x_rot + ((size_t) (slot * 2 + 0) * kMt1 * hidden + kb * kKb + 4 * lane);
            half* dst_u = x_rot + ((size_t) (slot * 2 + 1) * kMt1 * hidden + kb * kKb + 4 * lane);
            #pragma unroll 2
            for (int i = 0; i < wr_rot; ++i) {
                const int r = 8 * warp + i;
                const int tok_id = r < nrows ? token_sorted[row0 + r] : 0;
                const char* xp = reinterpret_cast<const char*>(x) + ((size_t) tok_id * hidden + kb * kKb + 4 * lane) * 2;
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xp));
                half2 x01, x23;
                to_half<BF16>(raw, x01, x23);
                const uint2 og = had_hf_pre(x01, x23, sg, lane);
                const uint2 ou = had_hf_pre(x01, x23, su, lane);
                if (r < nrows) *reinterpret_cast<uint2*>(dst_g + (size_t) r * hidden) = og;
                if (r < nrows) *reinterpret_cast<uint2*>(dst_u + (size_t) r * hidden) = ou;
            }
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) ctrl[kCtrlTicket1] = 0;
        grid.sync();

        // Phase B: compute all n_slab * nt 128-column units at 2 CTAs/SM reading rotated x_rot from L2.
        const int slab_units = n_slab * nt;
        while (true) {
            if (threadIdx.x == 0) *s_unit = atomicAdd(&ctrl[kCtrlTicket1], 1);
            __syncthreads();
            const int u = __shfl_sync(0xffffffffu, *s_unit, 0);
            if (u >= slab_units) break;
            const int slot = u / nt;
            const int j = u - slot * nt;
            const int4 it = items[base + slot];
            const half* x_slot = x_rot + (size_t) slot * 2 * kMt1 * hidden;
            gu_unit_nb1<KG>(x_slot, hidden, inter, tb, a2, limit, smem, it.x, it.y, it.z, j * 128);
        }
        if (base + kSlabItems < n_items) grid.sync();
    }
}

// ----------------------------------------------------------------------------------------------- down
template <int KD, bool BF16_OUT = false, bool SLOT = false>
__global__ void __launch_bounds__(kThreads, 2)
dn_kernel(int hidden, int inter, Tables tb, const int* __restrict__ token_sorted,
          const half* __restrict__ weight_sorted, const int4* __restrict__ items, int* __restrict__ ctrl,
          const half* __restrict__ a2, void* __restrict__ out, int first, int columns)
{
    constexpr int kTileB = 32 * KD;
    constexpr int kRowB = 8 * kTileB;              // 8 tiles = 128 hidden columns
    constexpr int kStageB = 8 * kRowB;             // 8 k16 rows = one 128-block of the intermediate dim
    constexpr int kChunksRow = kRowB / 16;
    static_assert(kStageB == dn_stage_bytes(KD), "stage layout");

    extern __shared__ __align__(16) char smem[];
    char* sA = smem;
    char* sB = smem + kDnA;
    int* s_tok = reinterpret_cast<int*>(smem + kDnA + 2 * kStageB);
    half* s_w = reinterpret_cast<half*>(s_tok + kMt2);
    int* s_unit = reinterpret_cast<int*>(s_w + kMt2);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nt = (SLOT ? columns : hidden) >> 7;
    const int n_items = ctrl[kCtrlItems2];
    if (n_items <= 0) return;
    const int kblocks = inter / kKb;
    const int n16 = hidden >> 4;
    const int units = n_items * nt;

    while (true) {
        if (threadIdx.x == 0) *s_unit = atomicAdd(&ctrl[kCtrlTicket2], 1);
        __syncthreads();
        const int u = *s_unit;
        if (u >= units) break;
        const int item = u / nt;
        const int local_col = (u - item * nt) * 128;
        const int col0 = local_col + (SLOT ? first : 0);
        const int4 it = items[item];
        const int e = it.x;
        const int row0 = it.y;
        const int nrows = it.z;
        const int mblocks = (nrows + 15) >> 4;
        if (threadIdx.x < kMt2) {
            const bool ok = threadIdx.x < nrows;
            s_tok[threadIdx.x] = ok ? token_sorted[row0 + threadIdx.x] : 0;
            s_w[threadIdx.x] = ok ? weight_sorted[row0 + threadIdx.x] : __float2half(0.0f);
        }
        const uint16_t* __restrict__ wd = tb.down_trellis[e];

        auto load = [&](int kb, int stage) {
            char* a_dst = sA + stage * (kMt2 * 256);
            for (int q = threadIdx.x; q < kMt2 * 16; q += kThreads) {
                const int r = q >> 4;
                const int c = q & 15;
                if (r < nrows) cp_async(a_dst + a_off(r, c), a2 + (size_t) (row0 + r) * inter + kb * kKb + c * 8);
            }
            char* b_dst = sB + stage * kStageB;
            for (int q = threadIdx.x; q < 8 * kChunksRow; q += kThreads) {
                const int kk = q / kChunksRow;
                const int j = q - kk * kChunksRow;
                cp_async(b_dst + kk * kRowB + j * 16, wd + ((size_t) (kb * 8 + kk) * n16 + (col0 >> 4)) * (16 * KD) + j * 8);
            }
        };

        FragC acc[kMt2 / 16][2];
        #pragma unroll
        for (int mb = 0; mb < kMt2 / 16; ++mb) {
            acc[mb][0] = {};
            acc[mb][1] = {};
        }
        load(0, 0);
        cp_async_fence();
        if (kblocks > 1) load(1, 1);
        cp_async_fence();
        for (int kb = 0; kb < kblocks; ++kb) {
            const int st = kb & 1;
            cp_async_wait<1>();
            __syncthreads();
            const char* a = sA + st * (kMt2 * 256);
            const char* b = sB + st * kStageB;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                FragB fb0;
                FragB fb1;
                dq_dispatch<KD, kCbMcg>(reinterpret_cast<const uint32_t*>(b + kk * kRowB + warp * kTileB), lane << 3, fb0, fb1);
                #pragma unroll
                for (int mb = 0; mb < kMt2 / 16; ++mb) {
                    if (mb < mblocks) {
                        FragA fa;
                        ldsm4(fa, a + a_off(mb * 16 + (lane & 15), 2 * kk + (lane >> 4)));
                        ptx_mma_m16n8k16(fa, fb0, acc[mb][0]);
                        ptx_mma_m16n8k16(fa, fb1, acc[mb][1]);
                    }
                }
            }
            __syncthreads();
            if (kb + 2 < kblocks) load(kb + 2, st);
            cp_async_fence();
        }
        cp_async_wait<0>();

        // Epilogue: [rows][128] fp32 tile, then per row: Hadamard * svh * routing weight -> atomic add.
        float* C = reinterpret_cast<float*>(smem);
        #pragma unroll
        for (int mb = 0; mb < kMt2 / 16; ++mb) {
            if (mb < mblocks) {
                const int r0 = mb * 16 + (lane >> 2);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c = warp * 16 + n * 8 + (lane & 3) * 2;
                    *reinterpret_cast<float2*>(C + r0 * kCpitch + c) = make_float2(acc[mb][n][0], acc[mb][n][1]);
                    *reinterpret_cast<float2*>(C + (r0 + 8) * kCpitch + c) = make_float2(acc[mb][n][2], acc[mb][n][3]);
                }
            }
        }
        __syncthreads();
        // Warp w: rows kRowsW2 w .. + kRowsW2 - 1, skipped as a whole past nrows (warp-uniform); inside the
        // last partial warp rows past nrows are transformed from stale values and not added.
        const half* __restrict__ svh = tb.down_svh[e] + col0 + 4 * lane;
        const int wr = __any_sync(0xffffffffu, kRowsW2 * warp < nrows) ? kRowsW2 : 0;  // vote: warp-uniform
        #pragma unroll 2
        for (int i = 0; i < wr; ++i) {
            const int r = kRowsW2 * warp + i;
            float4 v = had_ff_post(*reinterpret_cast<const float4*>(C + r * kCpitch + 4 * lane), svh, lane);
            const float w = __half2float(s_w[r]);
            v.x *= w;
            v.y *= w;
            v.z *= w;
            v.w *= w;
            if (r < nrows) {
                if constexpr (BF16_OUT) {
                    atomic_add4_bf16(reinterpret_cast<__nv_bfloat16*>(out) + (size_t) s_tok[r] * hidden + col0 + 4 * lane, v);
                } else if constexpr (SLOT) {
                    store_slot4(reinterpret_cast<float*>(out) + (size_t) s_tok[r] * columns + local_col + 4 * lane, v);
                } else {
                    atomic_add4(reinterpret_cast<float*>(out) + (size_t) s_tok[r] * hidden + col0 + 4 * lane, v);
                }
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------------------------- fp8 e4m3 path (sm_121a m16n8k32)
// Opt-in EXL3 -> FP8 E4M3 prefill kernels (DSV41_MOE_PREFILL_FP8=1 full gu+dn, 2 gu-only):
// Raw EXL3 MCG trellis weights stay within [-3.95, +3.95] (zero weight scaling needed: direct
// cvt.rn.satfinite.e4m3x2.f16x2 on dq_dispatch outputs). Input rotations are quantized to FP8 E4M3
// and permuted once (perm_a_16) so the inner m16n8k32 MMA loop needs zero B-fragment warp shuffles.
//   - gu_kernel_fp8 (v4): fused gate+up in one pass, kMt1Fp8=64, 3-stage k64 cp.async pipeline,
//     per-row Cauchy-Schwarz L2 upper-bound scale (zero per-kb rescaling, zero synchronous LDG in
//     K-loop, 20 MiB L2-resident x_rot slab with 32x9 = 3.0 waves of 96 CTAs, 2 CTAs/SM for all K).
//   - dn_kernel_fp8 (v4): kMt2Fp8=128, 3-stage k64 cp.async pipeline, preloaded per-k128 scales and
//     precomputed in-place ratios overlapped with initial cp.async (zero synchronous LDG or fdividef
//     in K-loop, 2 CTAs/SM for all K in {2, 3, 4}).

constexpr int kMt1Fp8 = 64;                           // legacy fused gate+up rows/unit, 2 CTAs/SM for all KG in {2, 3, 4}
constexpr int kMt1Fp8_128 = 128;                      // split gate/up rows/unit, 2 CTAs/SM for all KG in {2, 3, 4}
constexpr int kMt2Fp8 = 128;                          // down rows/unit, 2 CTAs/SM for all KD in {2, 3, 4}
constexpr int kSlabItemsFp8 = 32;                     // 32 x 2 x 64 x 5120 = 20 MiB (< 24 MiB L2), 32 x 9 = 288 = 3 waves
constexpr int kSlabItemsFp8_128 = 16;                 // max default 128-row items/slab: 16 x 2 x 128 x 5120 = 20 MiB
constexpr int kGuFp8Stages = 3;
constexpr int kGuFp8StageA = 2 * kMt1Fp8 * 64;        // 2 proj x 64 rows x 64 e4m3 B = 8 KiB
constexpr int kGuFp8A = kGuFp8Stages * kGuFp8StageA;  // 24 KiB
constexpr int kGuFp8_128StageA = kMt1Fp8_128 * 64;    // 1 proj x 128 rows x 64 e4m3 B = 8 KiB
constexpr int kGuFp8_128A = kGuFp8Stages * kGuFp8_128StageA;  // 24 KiB
constexpr int kDnFp8Stages = 3;
constexpr int kDnFp8StageA = kMt2Fp8 * 64;            // 128 rows x 64 e4m3 B = 8 KiB
constexpr int kDnFp8A = kDnFp8Stages * kDnFp8StageA;  // 24 KiB

__host__ __device__ constexpr int gu_fp8_stage_b(int kg) { return 2 * 4 * 8 * 32 * kg; }
__host__ __device__ constexpr int gu_fp8_smem_bytes(int kg) { return kGuFp8A + kGuFp8Stages * gu_fp8_stage_b(kg) + 16; }
__host__ __device__ constexpr int gu_fp8_128_stage_b(int kg) { return 4 * 8 * 32 * kg; }
__host__ __device__ constexpr int gu_fp8_128_meta_off(int kg)
{
    const int data_b = kGuFp8_128A + kGuFp8Stages * gu_fp8_128_stage_b(kg);
    const int epi_b = 64 * kCpitch * 4;
    return data_b > epi_b ? data_b : epi_b;
}
__host__ __device__ constexpr int gu_fp8_128_smem_bytes(int kg) { return gu_fp8_128_meta_off(kg) + 16; }
__host__ __device__ constexpr int dn_fp8_stage_b(int kd) { return 4 * 8 * 32 * kd; }
__host__ __device__ constexpr int dn_fp8_meta_off(int kd)
{
    const int data_b = kDnFp8A + kDnFp8Stages * dn_fp8_stage_b(kd);
    const int epi_b = 64 * kCpitch * 4;
    return data_b > epi_b ? data_b : epi_b;
}
// Metadata above dn_fp8_meta_off: s_tok (512 B) + s_w (256 B) + s_last (512 B) + s_unit (16 B) + sS (kblocks * 512 B).
constexpr int kDnFp8MetaFixed = kMt2Fp8 * 4 + kMt2Fp8 * 2 + kMt2Fp8 * 4 + 16;
__host__ __device__ constexpr int dn_fp8_smem_bytes(int kd, int kblocks)
{
    return dn_fp8_meta_off(kd) + kDnFp8MetaFixed + kblocks * kMt2Fp8 * 4;
}
static_assert(2 * (kMt1Fp8 / 2) * kCpitch * 4 <= kGuFp8A + kGuFp8Stages * gu_fp8_stage_b(2),
              "fp8 gu half-epilogue must fit below s_unit");
static_assert(gu_fp8_smem_bytes(4) <= 50176, "sm_12x: 2 CTAs/SM fp8 gu smem budget");
static_assert(gu_fp8_128_smem_bytes(4) <= 50176, "sm_12x: 2 CTAs/SM fp8 gu128 smem budget");
static_assert(dn_fp8_smem_bytes(4, 9) <= 50176, "sm_12x: 2 CTAs/SM fp8 dn smem budget (inter=1152)");

// Hybrid per-item worklist (uniform-K): splits each expert's gate/up rows cleanly into
//   - items1_128: chunks with 65..128 rows -> gu_kernel_fp8_128 (2x trellis/weight reuse)
//   - items1_64:  chunks with 1..64 rows (small experts + <=64 tail chunks) -> gu_kernel_fp8 (single-pass fused)
//   - items2:     MT2-row chunks -> dn_kernel(_fp8)
// Guarantees c128 = (n + 63) >> 7 (<= ceil(n/128)) and c64 in {0, 1} per expert (total items1_64 <= n_exp).
template <int MT2>
__global__ void __launch_bounds__(1024) worklist_kernel_hybrid(
    const int64_t* __restrict__ counts, int n_exp,
    int4* __restrict__ items1_128, int4* __restrict__ items1_64, int4* __restrict__ items2,
    int* __restrict__ ctrl128, int* __restrict__ ctrl64)
{
    __shared__ int s_warp[4][32];
    const int e = threadIdx.x;
    const int lane = e & 31;
    const int warp = e >> 5;
    const int n = e < n_exp ? (int) counts[e] : 0;
    const int rem = n & 127;
    const int c128 = (n + 63) >> 7;
    const int c64 = (rem > 0 && rem <= 64) ? 1 : 0;
    const int c2 = (n + MT2 - 1) / MT2;
    int v[4] = {n, c128, c64, c2};
    int inc[4] = {v[0], v[1], v[2], v[3]};
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int o = __shfl_up_sync(0xffffffffu, inc[j], d);
            if (lane >= d) inc[j] += o;
        }
    }
    if (lane == 31) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_warp[j][warp] = inc[j];
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int t = lane < nw ? s_warp[j][lane] : 0;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int o = __shfl_up_sync(0xffffffffu, t, d);
                if (lane >= d) t += o;
            }
            s_warp[j][lane] = t;
        }
    }
    __syncthreads();
    int ex[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) ex[j] = inc[j] - v[j] + (warp ? s_warp[j][warp - 1] : 0);
    for (int c = 0; c < c128; ++c) {
        const int r_off = c * kMt1Fp8_128;
        items1_128[ex[1] + c] = make_int4(e, ex[0] + r_off, min(kMt1Fp8_128, n - r_off), 0);
    }
    if (c64) {
        const int r_off = c128 * kMt1Fp8_128;
        items1_64[ex[2]] = make_int4(e, ex[0] + r_off, n - r_off, 0);
    }
    for (int c = 0; c < c2; ++c) {
        items2[ex[3] + c] = make_int4(e, ex[0] + c * MT2, min(MT2, n - c * MT2), 0);
    }
    if (e == blockDim.x - 1) {
        ctrl128[kCtrlItems1] = ex[1] + c128;
        ctrl128[kCtrlItems2] = ex[3] + c2;
        ctrl128[kCtrlTicket1] = 0;
        ctrl128[kCtrlTicket2] = 0;
        ctrl64[kCtrlItems1] = ex[2] + c64;
        ctrl64[kCtrlItems2] = 0;
        ctrl64[kCtrlTicket1] = 0;
        ctrl64[kCtrlTicket2] = 0;
    }
}

// Hybrid per-item 3-bucket worklist (mixed-K, K in {2, 3, 4}): emits separate 128-row (65..128) and
// 64-row (1..64) gate/up worklists per K bucket plus DN_ROWS down worklists in one 1024-thread block.
template <int DN_ROWS>
__global__ void __launch_bounds__(1024) worklist_kernel_rmix_hybrid(
    const int64_t* __restrict__ counts,
    const uint8_t* __restrict__ k_gu,
    const uint8_t* __restrict__ k_d,
    int n_exp,
    int4* __restrict__ items128_2,
    int4* __restrict__ items128_3,
    int4* __restrict__ items128_4,
    int4* __restrict__ items64_2,
    int4* __restrict__ items64_3,
    int4* __restrict__ items64_4,
    int4* __restrict__ items2_2,
    int4* __restrict__ items2_3,
    int4* __restrict__ items2_4,
    int* __restrict__ ctrl128_all,  // [3][4] ints: {n_items128_b, n_items2_b, 0, 0}
    int* __restrict__ ctrl64_all)   // [3][4] ints: {n_items64_b,  0,          0, 0}
{
    __shared__ int s_warp[10][32];  // [0]=row_off, [1..3]=gu128_b0..2, [4..6]=gu64_b0..2, [7..9]=dn_b0..2
    const int e = threadIdx.x;
    const int lane = e & 31;
    const int warp = e >> 5;
    const int n = e < n_exp ? (int) counts[e] : 0;
    const int bg = (e < n_exp) ? ((int) k_gu[e] - 2) : -1;
    const int bd = (e < n_exp) ? ((int) k_d[e] - 2) : -1;
    const int rem = n & 127;
    const int c128 = (n + 63) >> 7;
    const int c64 = (rem > 0 && rem <= 64) ? 1 : 0;
    const int c2 = (n + DN_ROWS - 1) / DN_ROWS;

    int v[10] = {
        n,
        (bg == 0) ? c128 : 0,
        (bg == 1) ? c128 : 0,
        (bg == 2) ? c128 : 0,
        (bg == 0) ? c64 : 0,
        (bg == 1) ? c64 : 0,
        (bg == 2) ? c64 : 0,
        (bd == 0) ? c2 : 0,
        (bd == 1) ? c2 : 0,
        (bd == 2) ? c2 : 0,
    };
    int inc[10];
    #pragma unroll
    for (int j = 0; j < 10; ++j) inc[j] = v[j];

    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        #pragma unroll
        for (int j = 0; j < 10; ++j) {
            int o = __shfl_up_sync(0xffffffffu, inc[j], d);
            if (lane >= d) inc[j] += o;
        }
    }
    if (lane == 31) {
        #pragma unroll
        for (int j = 0; j < 10; ++j) s_warp[j][warp] = inc[j];
    }
    __syncthreads();

    if (warp == 0) {
        int wt[10];
        #pragma unroll
        for (int j = 0; j < 10; ++j) wt[j] = s_warp[j][lane];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            #pragma unroll
            for (int j = 0; j < 10; ++j) {
                int o = __shfl_up_sync(0xffffffffu, wt[j], d);
                if (lane >= d) wt[j] += o;
            }
        }
        #pragma unroll
        for (int j = 0; j < 10; ++j) s_warp[j][lane] = wt[j];
    }
    __syncthreads();

    int exc[10];
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        int base = warp > 0 ? s_warp[j][warp - 1] : 0;
        exc[j] = base + inc[j] - v[j];
    }

    if (e < n_exp && n > 0) {
        const int row0 = exc[0];
        if (bg >= 0 && bg < 3) {
            int4* dst128 = (bg == 0) ? items128_2 : ((bg == 1) ? items128_3 : items128_4);
            int p128 = exc[1 + bg];
            for (int c = 0; c < c128; ++c) {
                const int r_off = c * kMt1Fp8_128;
                dst128[p128++] = make_int4(e, row0 + r_off, min(kMt1Fp8_128, n - r_off), 0);
            }
            if (c64) {
                int4* dst64 = (bg == 0) ? items64_2 : ((bg == 1) ? items64_3 : items64_4);
                const int r_off = c128 * kMt1Fp8_128;
                dst64[exc[4 + bg]] = make_int4(e, row0 + r_off, n - r_off, 0);
            }
        }
        if (bd >= 0 && bd < 3) {
            int4* dst2 = (bd == 0) ? items2_2 : ((bd == 1) ? items2_3 : items2_4);
            int p2 = exc[7 + bd];
            for (int r = 0; r < n; r += DN_ROWS) {
                dst2[p2++] = make_int4(e, row0 + r, min(DN_ROWS, n - r), 0);
            }
        }
    }

    if (e < 3) {
        ctrl128_all[e * 4 + 0] = s_warp[1 + e][31];
        ctrl128_all[e * 4 + 1] = s_warp[7 + e][31];
        ctrl128_all[e * 4 + 2] = 0;
        ctrl128_all[e * 4 + 3] = 0;
        ctrl64_all[e * 4 + 0] = s_warp[4 + e][31];
        ctrl64_all[e * 4 + 1] = 0;
        ctrl64_all[e * 4 + 2] = 0;
        ctrl64_all[e * 4 + 3] = 0;
    }
}

// 64-byte FP8 half-k-block row tile (4 x 16B chunks), XOR-swizzled by (r >> 1) & 3 for conflict-free ldmatrix.
__device__ __forceinline__ int a_off_fp8_hk(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ uint16_t cvt_f16x2_e4m3x2(half2 h)
{
    uint32_t s = *reinterpret_cast<const uint32_t*>(&h);
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(s));
    return d;
}

__device__ __forceinline__ uint32_t pack_fragb_e4m3(const FragB& f)
{
    uint16_t lo = cvt_f16x2_e4m3x2(f.elems[0]);
    uint16_t hi = cvt_f16x2_e4m3x2(f.elems[1]);
    return (static_cast<uint32_t>(hi) << 16) | static_cast<uint32_t>(lo);
}

__device__ __forceinline__ void ldsm4_u32(uint32_t (&a)[4], const void* smem_ptr)
{
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem));
}

__device__ __forceinline__ void ptx_mma_m16n8k32_e4m3(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, FragC& c)
{
    float* cp = reinterpret_cast<float*>(&c);
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(cp[0]), "=f"(cp[1]), "=f"(cp[2]), "=f"(cp[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(cp[0]), "f"(cp[1]), "f"(cp[2]), "f"(cp[3])
    );
}

// Permute 16 e4m3 elements across 4 lanes (q = lane & 3, 4 bytes/lane) from linear {0..15} into
// m16n8k16-matched B-fragment k-order so m16n8k32 needs zero B-fragment warp shuffles:
//   q=0: {0,1,8,9}, q=1: {2,3,10,11}, q=2: {4,5,12,13}, q=3: {6,7,14,15}.
__device__ __forceinline__ uint32_t perm_a_16(uint32_t v, int lane)
{
    const int base = lane & ~3;
    const int q = lane & 3;
    const int src_lo = base + (q >> 1);
    const int src_hi = base + (q >> 1) + 2;
    const uint32_t vlo = __shfl_sync(0xffffffffu, v, src_lo);
    const uint32_t vhi = __shfl_sync(0xffffffffu, v, src_hi);
    const uint32_t lo16 = (q & 1) ? (vlo >> 16) : (vlo & 0xffffu);
    const uint32_t hi16 = (q & 1) ? (vhi >> 16) : (vhi & 0xffffu);
    return lo16 | (hi16 << 16);
}

// fp16 in -> * suh -> 128-pt Hadamard -> / sqrt(128) -> per-k128 e4m3 quant + perm_a_16 (used for a2).
__device__ __forceinline__ uint32_t had_hf_pre_fp8(half2 x01, half2 x23, half4 s, int lane, float& out_scale)
{
    half2 p0 = __hmul2(x01, s.x);
    half2 p1 = __hmul2(x23, s.y);
    float v0 = __low2float(p0);
    float v1 = __high2float(p0);
    float v2 = __low2float(p1);
    float v3 = __high2float(p1);
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    had_x32(h0, h1, h2, h3, lane);
    h0 *= kRScale;
    h1 *= kRScale;
    h2 *= kRScale;
    h3 *= kRScale;
    float am = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
    const float sc = fmaxf(am * (1.0f / 448.0f), 1e-7f);
    out_scale = sc;
    const float inv = 1.0f / sc;
    const uint16_t q0 = cvt_f16x2_e4m3x2(__floats2half2_rn(h0 * inv, h1 * inv));
    const uint16_t q1 = cvt_f16x2_e4m3x2(__floats2half2_rn(h2 * inv, h3 * inv));
    const uint32_t v = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
    return perm_a_16(v, lane);
}

// fp16 in -> * suh -> 128-pt Hadamard -> * inv_r_scale (= kRScale / row_scale) -> e4m3 quant + perm_a_16.
__device__ __forceinline__ uint32_t had_hf_pre_fp8_fixed(half2 x01, half2 x23, half4 s, float inv_r_scale, int lane)
{
    half2 p0 = __hmul2(x01, s.x);
    half2 p1 = __hmul2(x23, s.y);
    float v0 = __low2float(p0);
    float v1 = __high2float(p0);
    float v2 = __low2float(p1);
    float v3 = __high2float(p1);
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    had_x32(h0, h1, h2, h3, lane);
    const uint16_t q0 = cvt_f16x2_e4m3x2(__floats2half2_rn(h0 * inv_r_scale, h1 * inv_r_scale));
    const uint16_t q1 = cvt_f16x2_e4m3x2(__floats2half2_rn(h2 * inv_r_scale, h3 * inv_r_scale));
    const uint32_t v = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
    return perm_a_16(v, lane);
}

// Fused gate+up 3-stage k64 FP8 unit (64 rows x 128 cols, zero per-kb rescale, 2 CTAs/SM for all KG in {2,3,4}).
template <int KG, bool A2_FP8>
__device__ __forceinline__ void gu_unit_fp8(const uint8_t* __restrict__ x_rot_slot,
                                            const float* __restrict__ x_scale_slot, int hidden, int inter, int slots,
                                            const Tables& tb, void* __restrict__ a2, float* __restrict__ a2_scale,
                                            float limit, char* smem, int e, int row0, int nrows, int col0)
{
    constexpr int kTileB = 32 * KG;
    constexpr int kRowB = 8 * kTileB;
    constexpr int kStageB = 8 * kRowB;            // 2 matrices x 4 k16 rows
    constexpr int kChunksRow = kRowB / 16;
    constexpr int kChunksB = 8 * kChunksRow;
    static_assert(kStageB == gu_fp8_stage_b(KG), "stage layout");

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hkblocks = hidden >> 6;
    const int n16 = inter >> 4;
    const int mblocks = __shfl_sync(0xffffffffu, (nrows + 15) >> 4, 0);
    const uint16_t* __restrict__ wg = tb.gate_trellis[e];
    const uint16_t* __restrict__ wu = tb.up_trellis[e];
    char* sA = smem;
    char* sB = smem + kGuFp8A;

    auto load_ab = [&](int hk, int st) {
        char* a_dst = sA + st * kGuFp8StageA;
        #pragma unroll
        for (int q = threadIdx.x; q < 2 * kMt1Fp8 * 4; q += kThreads) {
            const int proj = q >> 8;
            const int r = (q >> 2) & 63;
            const int c = q & 3;
            if (r < nrows) cp_async(a_dst + proj * (kMt1Fp8 * 64) + a_off_fp8_hk(r, c),
                                    x_rot_slot + ((size_t) proj * kMt1Fp8 + r) * hidden + hk * 64 + c * 16);
        }
        char* b_dst = sB + st * kStageB;
        for (int q = threadIdx.x; q < kChunksB; q += kThreads) {
            const int mk = q / kChunksRow;
            const int j = q - mk * kChunksRow;
            const uint16_t* w = (mk >> 2) ? wu : wg;
            const uint16_t* src = w + ((size_t) (hk * 4 + (mk & 3)) * n16 + (col0 >> 4)) * (16 * KG) + j * 8;
            cp_async(b_dst + mk * kRowB + j * 16, src);
        }
    };

    FragC cg[4][2];
    FragC cu[4][2];
    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        cg[mb][0] = {};
        cg[mb][1] = {};
        cu[mb][0] = {};
        cu[mb][1] = {};
    }

    load_ab(0, 0);
    cp_async_fence();
    if (hkblocks > 1) load_ab(1, 1);
    cp_async_fence();

    for (int hk = 0; hk < hkblocks; ++hk) {
        if (hk + 2 < hkblocks) load_ab(hk + 2, (hk + 2) % 3);
        cp_async_fence();
        cp_async_wait<2>();
        __syncthreads();
        const int st = hk % 3;
        const char* ag = sA + st * kGuFp8StageA;
        const char* au = ag + kMt1Fp8 * 64;
        const char* bst = sB + st * kStageB;
        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            FragB bg0_lo, bg1_lo, bg0_hi, bg1_hi;
            dq_dispatch<KG, kCbMcg>(reinterpret_cast<const uint32_t*>(bst + (2 * k32 + 0) * kRowB + warp * kTileB),
                                    lane << 3, bg0_lo, bg1_lo);
            const uint32_t dg0_0 = pack_fragb_e4m3(bg0_lo);
            const uint32_t dg1_0 = pack_fragb_e4m3(bg1_lo);
            dq_dispatch<KG, kCbMcg>(reinterpret_cast<const uint32_t*>(bst + (2 * k32 + 1) * kRowB + warp * kTileB),
                                    lane << 3, bg0_hi, bg1_hi);
            const uint32_t dg0_1 = pack_fragb_e4m3(bg0_hi);
            const uint32_t dg1_1 = pack_fragb_e4m3(bg1_hi);

            FragB bu0_lo, bu1_lo, bu0_hi, bu1_hi;
            dq_dispatch<KG, kCbMcg>(reinterpret_cast<const uint32_t*>(bst + (4 + 2 * k32 + 0) * kRowB + warp * kTileB),
                                    lane << 3, bu0_lo, bu1_lo);
            const uint32_t du0_0 = pack_fragb_e4m3(bu0_lo);
            const uint32_t du1_0 = pack_fragb_e4m3(bu1_lo);
            dq_dispatch<KG, kCbMcg>(reinterpret_cast<const uint32_t*>(bst + (4 + 2 * k32 + 1) * kRowB + warp * kTileB),
                                    lane << 3, bu0_hi, bu1_hi);
            const uint32_t du0_1 = pack_fragb_e4m3(bu0_hi);
            const uint32_t du1_1 = pack_fragb_e4m3(bu1_hi);

            #pragma unroll
            for (int mb = 0; mb < 4; ++mb) {
                if (mb < mblocks) {
                    const int off = a_off_fp8_hk(mb * 16 + (lane & 15), 2 * k32 + (lane >> 4));
                    uint32_t fg[4], fu[4];
                    ldsm4_u32(fg, ag + off);
                    ldsm4_u32(fu, au + off);
                    ptx_mma_m16n8k32_e4m3(fg, dg0_0, dg0_1, cg[mb][0]);
                    ptx_mma_m16n8k32_e4m3(fg, dg1_0, dg1_1, cg[mb][1]);
                    ptx_mma_m16n8k32_e4m3(fu, du0_0, du0_1, cu[mb][0]);
                    ptx_mma_m16n8k32_e4m3(fu, du1_0, du1_1, cu[mb][1]);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    // Epilogue: 2 x 32-row halves reusing 34.8 KiB smem; apply per-row x_scale once.
    constexpr int kHalfRows = kMt1Fp8 / 2;
    float* Cg = reinterpret_cast<float*>(smem);
    float* Cu = Cg + kHalfRows * kCpitch;
    const float* __restrict__ sc_g_ptr = x_scale_slot;
    const float* __restrict__ sc_u_ptr = x_scale_slot + kMt1Fp8;
    const half* __restrict__ svh_g = tb.gate_svh[e];
    const half* __restrict__ svh_u = tb.up_svh[e];
    const half* __restrict__ suh_d = tb.down_suh[e];
    const int cb = col0 + 4 * lane;
    const half4 sd = ld_half4(suh_d + cb);

    #pragma unroll
    for (int hm = 0; hm < 2; ++hm) {
        if (hm) __syncthreads();
        #pragma unroll
        for (int dm = 0; dm < 2; ++dm) {
            const int mb = hm * 2 + dm;
            if (mb < mblocks) {
                const int r_abs = mb * 16 + (lane >> 2);
                const int r0 = dm * 16 + (lane >> 2);
                const float sg0 = __ldg(sc_g_ptr + r_abs);
                const float sg1 = __ldg(sc_g_ptr + r_abs + 8);
                const float su0 = __ldg(sc_u_ptr + r_abs);
                const float su1 = __ldg(sc_u_ptr + r_abs + 8);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int c = warp * 16 + n * 8 + (lane & 3) * 2;
                    *reinterpret_cast<float2*>(Cg + r0 * kCpitch + c) = make_float2(cg[mb][n][0] * sg0, cg[mb][n][1] * sg0);
                    *reinterpret_cast<float2*>(Cg + (r0 + 8) * kCpitch + c) = make_float2(cg[mb][n][2] * sg1, cg[mb][n][3] * sg1);
                    *reinterpret_cast<float2*>(Cu + r0 * kCpitch + c) = make_float2(cu[mb][n][0] * su0, cu[mb][n][1] * su0);
                    *reinterpret_cast<float2*>(Cu + (r0 + 8) * kCpitch + c) = make_float2(cu[mb][n][2] * su1, cu[mb][n][3] * su1);
                }
            }
        }
        __syncthreads();
        const int rbase = hm * 32 + 4 * warp;
        const int wr = __any_sync(0xffffffffu, rbase < nrows) ? 4 : 0;
        #pragma unroll 2
        for (int i = 0; i < wr; ++i) {
            const int rl = 4 * warp + i;
            const int r = hm * 32 + rl;
            float4 g = had_ff_post(*reinterpret_cast<const float4*>(Cg + rl * kCpitch + 4 * lane), svh_g + cb, lane);
            float4 u = had_ff_post(*reinterpret_cast<const float4*>(Cu + rl * kCpitch + 4 * lane), svh_u + cb, lane);
            half2 a01 = __floats2half2_rn(silu_mul(g.x, u.x, limit), silu_mul(g.y, u.y, limit));
            half2 a23 = __floats2half2_rn(silu_mul(g.z, u.z, limit), silu_mul(g.w, u.w, limit));
            if constexpr (A2_FP8) {
                float sc_a2;
                const uint32_t vp = had_hf_pre_fp8(a01, a23, sd, lane, sc_a2);
                if (r < nrows) *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(a2) + (size_t) (row0 + r) * inter + cb) = vp;
                if (r < nrows && lane == 0) a2_scale[(size_t) (col0 >> 7) * slots + (row0 + r)] = sc_a2;
            } else {
                const uint2 o = had_hf_pre(a01, a23, sd, lane);
                if (r < nrows) *reinterpret_cast<uint2*>(reinterpret_cast<half*>(a2) + (size_t) (row0 + r) * inter + cb) = o;
            }
        }
    }
    __syncthreads();
}

// rotate16 rv17b: single-read register-buffered Phase A rotation for hidden=5120.
// Bit-identical to the two-read legacy path (same rounded half products, Hadamard order, and FP8 packing).
__device__ __forceinline__ uint32_t gu_pack_register(half2 p0, half2 p1, float inv_r_scale, int lane)
{
    float v0 = __low2float(p0);
    float v1 = __high2float(p0);
    float v2 = __low2float(p1);
    float v3 = __high2float(p1);
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    had_x32(h0, h1, h2, h3, lane);
    const uint16_t q0 = cvt_f16x2_e4m3x2(__floats2half2_rn(h0 * inv_r_scale, h1 * inv_r_scale));
    const uint16_t q1 = cvt_f16x2_e4m3x2(__floats2half2_rn(h2 * inv_r_scale, h3 * inv_r_scale));
    const uint32_t v = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
    return perm_a_16(v, lane);
}

// Cooperate on a row across multiple warps. This specialization covers H=5120.
// Each warp keeps the exact rounded half products until the row maxima are
// known. Hadamard inputs and the FP8 conversion match the two-read version.
template <int NW, bool BF16, int MT1 = kMt1Fp8>
__device__ __forceinline__ void gu_rotate_register(
    const void* x, Tables tb, const int* token_sorted, const int4* items,
    int n_slab, uint8_t* x_rot, float* x_scale, char* smem)
{
    constexpr int H = 5120;
    constexpr int Groups = kThreads / (NW * 32);
    constexpr int Steps = H / (NW * kKb);
    static_assert(kThreads == 256 && kKb == 128 && (MT1 == 64 || MT1 == 128));
    static_assert(NW == 8 && Groups == 1);
    static_assert(H == Steps * NW * kKb && MT1 % Groups == 0);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int w = warp % NW;
    const int group = warp / NW;
    // This storage is recycled by gu_unit_fp8(_128) after the inter-phase grid sync.
    float2* partial = reinterpret_cast<float2*>(smem);
    int bank = 0;
    for (int unit = blockIdx.x; unit < n_slab * (MT1 / Groups); unit += gridDim.x) {
        const int row = unit * Groups + group;
        const int slot = row / MT1;
        const int r = row % MT1;
        const int4 it = items[slot];
        const int g = 2 * slot * MT1 + r;
        const int u = g + MT1;
        // The entire CTA owns one row. Skipped rows never rotate banks.
        if (r >= it.z) {
            if (threadIdx.x == 0) {
                x_scale[g] = 1.0f;
                x_scale[u] = 1.0f;
            }
            continue;
        }
        half2 pg0[Steps], pg1[Steps], pu0[Steps], pu1[Steps];
        float peak_g = 0.0f, peak_u = 0.0f;
        {
            const int tok = token_sorted[it.y + r];
            const char* src = static_cast<const char*>(x) + (size_t)tok * H * 2;
            const half* gate = tb.gate_suh[it.x];
            const half* up = tb.up_suh[it.x];
            #pragma unroll
            for (int j = 0; j < Steps; ++j) {
                const int off = (j * NW + w) * kKb + 4 * lane;
                const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src + off * 2));
                half2 a, b;
                to_half<BF16>(raw, a, b);
                const half4 sg = ld_half4(gate + off);
                const half4 su = ld_half4(up + off);
                pg0[j] = __hmul2(a, sg.x);
                pg1[j] = __hmul2(b, sg.y);
                pu0[j] = __hmul2(a, su.x);
                pu1[j] = __hmul2(b, su.y);
                const float g0 = __low2float(pg0[j]), g1 = __high2float(pg0[j]);
                const float g2 = __low2float(pg1[j]), g3 = __high2float(pg1[j]);
                const float u0 = __low2float(pu0[j]), u1 = __high2float(pu0[j]);
                const float u2 = __low2float(pu1[j]), u3 = __high2float(pu1[j]);
                float sqg = fmaf(g0, g0, fmaf(g1, g1, fmaf(g2, g2, g3 * g3)));
                float squ = fmaf(u0, u0, fmaf(u1, u1, fmaf(u2, u2, u3 * u3)));
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    sqg += __shfl_xor_sync(0xffffffffu, sqg, d);
                    squ += __shfl_xor_sync(0xffffffffu, squ, d);
                }
                peak_g = fmaxf(peak_g, sqg);
                peak_u = fmaxf(peak_u, squ);
            }
        }
        // The intervening valid row's barrier precedes reuse of this bank.
        if (lane == 0) partial[bank + warp] = make_float2(peak_g, peak_u);
        __syncthreads();
        {
            const float2 v = partial[bank + (lane % NW)];
            peak_g = v.x;
            peak_u = v.y;
            #pragma unroll
            for (int d = NW / 2; d > 0; d >>= 1) {
                peak_g = fmaxf(peak_g, __shfl_xor_sync(0xffffffffu, peak_g, d));
                peak_u = fmaxf(peak_u, __shfl_xor_sync(0xffffffffu, peak_u, d));
            }
            const float sc_g = fmaxf(sqrtf(peak_g) * (1.0f / 448.0f), 1e-7f);
            const float sc_u = fmaxf(sqrtf(peak_u) * (1.0f / 448.0f), 1e-7f);
            if (w == 0 && lane == 0) {
                x_scale[g] = sc_g;
                x_scale[u] = sc_u;
            }
            const float inv_g = kRScale / sc_g;
            const float inv_u = kRScale / sc_u;
            #pragma unroll
            for (int j = 0; j < Steps; ++j) {
                const int off = (j * NW + w) * kKb + 4 * lane;
                *reinterpret_cast<uint32_t*>(x_rot + (size_t)g * H + off) =
                    gu_pack_register(pg0[j], pg1[j], inv_g, lane);
                *reinterpret_cast<uint32_t*>(x_rot + (size_t)u * H + off) =
                    gu_pack_register(pu0[j], pu1[j], inv_u, lane);
            }
        }
        bank ^= NW;
    }
}

// Legacy two-read Phase A: 1 warp per (slot, row), supports any hidden multiple of 128.
template <bool BF16, int MT1 = kMt1Fp8>
__device__ __forceinline__ void gu_rotate_legacy(
    const void* x, int hidden, int kblocks, Tables tb, const int* token_sorted,
    const int4* items, int n_slab, uint8_t* x_rot, float* x_scale, int lane, int warp)
{
    const int total_warps = n_slab * MT1;
    const int warp_gid = blockIdx.x * 8 + warp;
    const int warp_stride = gridDim.x * 8;
    for (int w = warp_gid; w < total_warps; w += warp_stride) {
        const int slot = w / MT1;
        const int r = w - slot * MT1;
        const int4 it = items[slot];
        const int e = it.x;
        const int row0 = it.y;
        const int nrows = it.z;
        float* sc_dst_g = x_scale + (slot * 2 + 0) * MT1;
        float* sc_dst_u = x_scale + (slot * 2 + 1) * MT1;
        if (r >= nrows) {
            if (lane == 0) {
                sc_dst_g[r] = 1.0f;
                sc_dst_u[r] = 1.0f;
            }
            continue;
        }
        const int tok_id = token_sorted[row0 + r];
        const char* x_row = reinterpret_cast<const char*>(x) + (size_t) tok_id * hidden * 2;
        const half* suh_g = tb.gate_suh[e];
        const half* suh_u = tb.up_suh[e];
        float max_sqg = 0.0f;
        float max_squ = 0.0f;
        for (int kb = 0; kb < kblocks; ++kb) {
            const int off = kb * kKb + 4 * lane;
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_row + off * 2));
            half2 x01, x23;
            to_half<BF16>(raw, x01, x23);
            const half4 sg = ld_half4(suh_g + off);
            const half4 su = ld_half4(suh_u + off);
            const half2 pg0 = __hmul2(x01, sg.x);
            const half2 pg1 = __hmul2(x23, sg.y);
            const half2 pu0 = __hmul2(x01, su.x);
            const half2 pu1 = __hmul2(x23, su.y);
            const float g0 = __low2float(pg0), g1 = __high2float(pg0);
            const float g2 = __low2float(pg1), g3 = __high2float(pg1);
            const float u0 = __low2float(pu0), u1 = __high2float(pu0);
            const float u2 = __low2float(pu1), u3 = __high2float(pu1);
            float sqg = fmaf(g0, g0, fmaf(g1, g1, fmaf(g2, g2, g3 * g3)));
            float squ = fmaf(u0, u0, fmaf(u1, u1, fmaf(u2, u2, u3 * u3)));
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                sqg += __shfl_xor_sync(0xffffffffu, sqg, d);
                squ += __shfl_xor_sync(0xffffffffu, squ, d);
            }
            max_sqg = fmaxf(max_sqg, sqg);
            max_squ = fmaxf(max_squ, squ);
        }
        const float sc_g = fmaxf(sqrtf(max_sqg) * (1.0f / 448.0f), 1e-7f);
        const float sc_u = fmaxf(sqrtf(max_squ) * (1.0f / 448.0f), 1e-7f);
        const float inv_r_g = kRScale / sc_g;
        const float inv_r_u = kRScale / sc_u;
        if (lane == 0) {
            sc_dst_g[r] = sc_g;
            sc_dst_u[r] = sc_u;
        }
        uint8_t* dst_g = x_rot + ((size_t) (slot * 2 + 0) * MT1 + r) * hidden;
        uint8_t* dst_u = x_rot + ((size_t) (slot * 2 + 1) * MT1 + r) * hidden;
        for (int kb = 0; kb < kblocks; ++kb) {
            const int off = kb * kKb + 4 * lane;
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_row + off * 2));
            half2 x01, x23;
            to_half<BF16>(raw, x01, x23);
            const half4 sg = ld_half4(suh_g + off);
            const half4 su = ld_half4(suh_u + off);
            *reinterpret_cast<uint32_t*>(dst_g + off) = had_hf_pre_fp8_fixed(x01, x23, sg, inv_r_g, lane);
            *reinterpret_cast<uint32_t*>(dst_u + off) = had_hf_pre_fp8_fixed(x01, x23, su, inv_r_u, lane);
        }
    }
}

template <int KG, bool BF16, bool A2_FP8>
__global__ void __launch_bounds__(kThreads, 2)
gu_kernel_fp8(const void* __restrict__ x, int hidden, int inter, int slots, Tables tb,
              const int* __restrict__ token_sorted, const int4* __restrict__ items, int* __restrict__ ctrl,
              void* __restrict__ a2, float* __restrict__ a2_scale, float limit,
              uint8_t* __restrict__ x_rot, float* __restrict__ x_scale, int use_rv17)
{
    const int n_items = ctrl[kCtrlItems1];
    if (n_items <= 0) return;
    extern __shared__ __align__(16) char smem[];
    int* s_unit = reinterpret_cast<int*>(smem + kGuFp8A + kGuFp8Stages * gu_fp8_stage_b(KG));
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kblocks = hidden / kKb;
    const int nt = inter >> 7;
    auto grid = cooperative_groups::this_grid();

    for (int base = 0; base < n_items; base += kSlabItemsFp8) {
        const int n_slab = min(kSlabItemsFp8, n_items - base);
        if (use_rv17 && hidden == 5120) {
            gu_rotate_register<8, BF16>(
                x, tb, token_sorted, items + base, n_slab, x_rot, x_scale, smem);
        } else {
            gu_rotate_legacy<BF16>(
                x, hidden, kblocks, tb, token_sorted, items + base, n_slab, x_rot, x_scale, lane, warp);
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) ctrl[kCtrlTicket1] = 0;
        grid.sync();

        const int slab_units = n_slab * nt;
        while (true) {
            if (threadIdx.x == 0) *s_unit = atomicAdd(&ctrl[kCtrlTicket1], 1);
            __syncthreads();
            const int u = __shfl_sync(0xffffffffu, *s_unit, 0);
            if (u >= slab_units) break;
            const int slot = (n_slab - 1) - (u / nt);  // LIFO order: start with hottest slots just written by Phase A
            const int j = u % nt;
            const int4 it = items[base + slot];
            const uint8_t* x_slot = x_rot + (size_t) slot * 2 * kMt1Fp8 * hidden;
            const float* sc_slot = x_scale + (size_t) slot * 2 * kMt1Fp8;
            gu_unit_fp8<KG, A2_FP8>(x_slot, sc_slot, hidden, inter, slots, tb, a2, a2_scale, limit, smem,
                                    it.x, it.y, it.z, j * 128);
        }
        if (base + kSlabItemsFp8 < n_items) grid.sync();
    }
}

// Single-projection silu(clamp_hi(g, limit)) used by split 128-row gate/up FP8 path.
__device__ __forceinline__ float silu_act(float g, float limit)
{
    if (limit > 0.0f) g = clamp_hi(g, limit);
    float sg = 1.0f / (1.0f + expf(-g));
    return sg * g;
}

// Single-projection 3-stage k64 FP8 K-loop (128 rows x 128 cols, 8 mb blocks per EXL3 trellis decode).
// Identical register footprint (<= 121 regs) and smem footprint (<= 36.9 KiB) to dn_kernel_fp8 -> 2 CTAs/SM.
template <int K>
__device__ __forceinline__ void gu_fp8_128_kloop(
    const uint8_t* __restrict__ x_rot_proj, const uint16_t* __restrict__ w_trellis,
    int hidden, int n16, int nrows, int mblocks, int col0, char* smem, FragC (&acc)[8][2])
{
    constexpr int kTileB = 32 * K;
    constexpr int kRowB = 8 * kTileB;
    constexpr int kStageB = 4 * kRowB;            // 1 matrix x 4 k16 rows = one 64-element half-k-block
    constexpr int kChunksRow = kRowB / 16;
    constexpr int kChunksB = 4 * kChunksRow;
    static_assert(kStageB == gu_fp8_128_stage_b(K), "stage layout");

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hkblocks = hidden >> 6;
    char* sA = smem;
    char* sB = smem + kGuFp8_128A;

    auto load_ab = [&](int hk, int st) {
        char* a_dst = sA + st * kGuFp8_128StageA;
        #pragma unroll
        for (int q = threadIdx.x; q < kMt1Fp8_128 * 4; q += kThreads) {
            const int r = q >> 2;
            const int c = q & 3;
            if (r < nrows) cp_async(a_dst + a_off_fp8_hk(r, c),
                                    x_rot_proj + (size_t) r * hidden + hk * 64 + c * 16);
        }
        char* b_dst = sB + st * kStageB;
        for (int q = threadIdx.x; q < kChunksB; q += kThreads) {
            const int kk = q / kChunksRow;
            const int j = q - kk * kChunksRow;
            const uint16_t* src = w_trellis + ((size_t) (hk * 4 + kk) * n16 + (col0 >> 4)) * (16 * K) + j * 8;
            cp_async(b_dst + kk * kRowB + j * 16, src);
        }
    };

    #pragma unroll
    for (int mb = 0; mb < 8; ++mb) {
        acc[mb][0] = {};
        acc[mb][1] = {};
    }

    load_ab(0, 0);
    cp_async_fence();
    if (hkblocks > 1) load_ab(1, 1);
    cp_async_fence();

    for (int hk = 0; hk < hkblocks; ++hk) {
        if (hk + 2 < hkblocks) load_ab(hk + 2, (hk + 2) % 3);
        cp_async_fence();
        cp_async_wait<2>();
        __syncthreads();
        const int st = hk % 3;
        const char* a = sA + st * kGuFp8_128StageA;
        const char* b = sB + st * kStageB;
        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            FragB fb0_lo, fb1_lo, fb0_hi, fb1_hi;
            dq_dispatch<K, kCbMcg>(reinterpret_cast<const uint32_t*>(b + (2 * k32 + 0) * kRowB + warp * kTileB),
                                   lane << 3, fb0_lo, fb1_lo);
            const uint32_t d0_0 = pack_fragb_e4m3(fb0_lo);
            const uint32_t d1_0 = pack_fragb_e4m3(fb1_lo);
            dq_dispatch<K, kCbMcg>(reinterpret_cast<const uint32_t*>(b + (2 * k32 + 1) * kRowB + warp * kTileB),
                                   lane << 3, fb0_hi, fb1_hi);
            const uint32_t d0_1 = pack_fragb_e4m3(fb0_hi);
            const uint32_t d1_1 = pack_fragb_e4m3(fb1_hi);
            #pragma unroll
            for (int mb = 0; mb < 8; ++mb) {
                if (mb < mblocks) {
                    uint32_t fa[4];
                    ldsm4_u32(fa, a + a_off_fp8_hk(mb * 16 + (lane & 15), 2 * k32 + (lane >> 4)));
                    ptx_mma_m16n8k32_e4m3(fa, d0_0, d0_1, acc[mb][0]);
                    ptx_mma_m16n8k32_e4m3(fa, d1_0, d1_1, acc[mb][1]);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
}

// Split gate/up 3-stage k64 FP8 unit (128 rows x 128 cols, 2 CTAs/SM for all KG in {2, 3, 4}).
// Cuts EXL3 trellis decodes and weight loads by 2.0x vs 64-row gu_unit_fp8 by computing gate and up
// sequentially with one 64-reg acc[8][2] and staging silu(gate) in a per-CTA 32 KiB L2-resident tile.
template <int KG, bool A2_FP8>
__device__ __forceinline__ void gu_unit_fp8_128(
    const uint8_t* __restrict__ x_rot_slot, const float* __restrict__ x_scale_slot,
    int hidden, int inter, int slots, const Tables& tb, void* __restrict__ a2, float* __restrict__ a2_scale,
    float limit, half* __restrict__ gate_tmp_cta, char* smem, int e, int row0, int nrows, int col0)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n16 = inter >> 4;
    const int mblocks = __shfl_sync(0xffffffffu, (nrows + 15) >> 4, 0);
    const int cb = col0 + 4 * lane;
    float* C = reinterpret_cast<float*>(smem);

    FragC acc[8][2];

    // Pass 1: gate projection (128 rows x 128 cols) -> had_ff_post + gate_svh + silu -> gate_tmp_cta (fp16).
    gu_fp8_128_kloop<KG>(x_rot_slot, tb.gate_trellis[e], hidden, n16, nrows, mblocks, col0, smem, acc);
    {
        const float* __restrict__ sc_g_ptr = x_scale_slot;
        const half* __restrict__ svh_g = tb.gate_svh[e] + cb;
        #pragma unroll
        for (int hm = 0; hm < 2; ++hm) {
            if (hm * 4 >= mblocks) break;
            if (hm) __syncthreads();
            #pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                const int mb = hm * 4 + dm;
                if (mb < mblocks) {
                    const int r_abs = mb * 16 + (lane >> 2);
                    const int r0 = dm * 16 + (lane >> 2);
                    const float sg0 = __ldg(sc_g_ptr + r_abs);
                    const float sg1 = __ldg(sc_g_ptr + r_abs + 8);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int c = warp * 16 + n * 8 + (lane & 3) * 2;
                        *reinterpret_cast<float2*>(C + r0 * kCpitch + c) = make_float2(acc[mb][n][0] * sg0, acc[mb][n][1] * sg0);
                        *reinterpret_cast<float2*>(C + (r0 + 8) * kCpitch + c) = make_float2(acc[mb][n][2] * sg1, acc[mb][n][3] * sg1);
                    }
                }
            }
            __syncthreads();
            const int row_base = hm * 64 + 8 * warp;
            const int wr = __shfl_sync(0xffffffffu, (row_base < nrows) ? min(8, nrows - row_base) : 0, 0);
            #pragma unroll 2
            for (int i = 0; i < wr; ++i) {
                const int rl = 8 * warp + i;
                const int r = hm * 64 + rl;
                float4 g = had_ff_post(*reinterpret_cast<const float4*>(C + rl * kCpitch + 4 * lane), svh_g, lane);
                half2_uint32 g01(__floats2half2_rn(silu_act(g.x, limit), silu_act(g.y, limit)));
                half2_uint32 g23(__floats2half2_rn(silu_act(g.z, limit), silu_act(g.w, limit)));
                *reinterpret_cast<uint2*>(gate_tmp_cta + r * 128 + 4 * lane) = make_uint2(g01.as_uint32, g23.as_uint32);
            }
        }
    }
    __syncthreads();

    // Pass 2: up projection (128 rows x 128 cols) -> had_ff_post + up_svh * gate_tmp_cta -> had_hf_pre(_fp8) -> a2.
    gu_fp8_128_kloop<KG>(x_rot_slot + (size_t) kMt1Fp8_128 * hidden, tb.up_trellis[e],
                         hidden, n16, nrows, mblocks, col0, smem, acc);
    {
        const float* __restrict__ sc_u_ptr = x_scale_slot + kMt1Fp8_128;
        const half* __restrict__ svh_u = tb.up_svh[e] + cb;
        const half4 sd = ld_half4(tb.down_suh[e] + cb);
        #pragma unroll
        for (int hm = 0; hm < 2; ++hm) {
            if (hm * 4 >= mblocks) break;
            if (hm) __syncthreads();
            #pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                const int mb = hm * 4 + dm;
                if (mb < mblocks) {
                    const int r_abs = mb * 16 + (lane >> 2);
                    const int r0 = dm * 16 + (lane >> 2);
                    const float su0 = __ldg(sc_u_ptr + r_abs);
                    const float su1 = __ldg(sc_u_ptr + r_abs + 8);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int c = warp * 16 + n * 8 + (lane & 3) * 2;
                        *reinterpret_cast<float2*>(C + r0 * kCpitch + c) = make_float2(acc[mb][n][0] * su0, acc[mb][n][1] * su0);
                        *reinterpret_cast<float2*>(C + (r0 + 8) * kCpitch + c) = make_float2(acc[mb][n][2] * su1, acc[mb][n][3] * su1);
                    }
                }
            }
            __syncthreads();
            const int row_base = hm * 64 + 8 * warp;
            const int wr = __shfl_sync(0xffffffffu, (row_base < nrows) ? min(8, nrows - row_base) : 0, 0);
            #pragma unroll 2
            for (int i = 0; i < wr; ++i) {
                const int rl = 8 * warp + i;
                const int r = hm * 64 + rl;
                float4 u = had_ff_post(*reinterpret_cast<const float4*>(C + rl * kCpitch + 4 * lane), svh_u, lane);
                if (limit > 0.0f) {
                    u.x = clamp_lohi(u.x, -limit, limit);
                    u.y = clamp_lohi(u.y, -limit, limit);
                    u.z = clamp_lohi(u.z, -limit, limit);
                    u.w = clamp_lohi(u.w, -limit, limit);
                }
                const uint2 g_raw = *reinterpret_cast<const uint2*>(gate_tmp_cta + r * 128 + 4 * lane);
                const half2_uint32 g01(g_raw.x), g23(g_raw.y);
                const float2 gf01 = __half22float2(g01.as_half2);
                const float2 gf23 = __half22float2(g23.as_half2);
                const half2 a01 = __floats2half2_rn(gf01.x * u.x, gf01.y * u.y);
                const half2 a23 = __floats2half2_rn(gf23.x * u.z, gf23.y * u.w);
                if constexpr (A2_FP8) {
                    float sc_a2;
                    const uint32_t vp = had_hf_pre_fp8(a01, a23, sd, lane, sc_a2);
                    *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(a2) + (size_t) (row0 + r) * inter + cb) = vp;
                    if (lane == 0) a2_scale[(size_t) (col0 >> 7) * slots + (row0 + r)] = sc_a2;
                } else {
                    const uint2 o = had_hf_pre(a01, a23, sd, lane);
                    *reinterpret_cast<uint2*>(reinterpret_cast<half*>(a2) + (size_t) (row0 + r) * inter + cb) = o;
                }
            }
        }
    }
    __syncthreads();
}

template <int KG, bool BF16, bool A2_FP8>
__global__ void __launch_bounds__(kThreads, 2)
gu_kernel_fp8_128(const void* __restrict__ x, int hidden, int inter, int slots, Tables tb,
                  const int* __restrict__ token_sorted, const int4* __restrict__ items, int* __restrict__ ctrl,
                  void* __restrict__ a2, float* __restrict__ a2_scale, float limit,
                  uint8_t* __restrict__ x_rot, float* __restrict__ x_scale, half* __restrict__ gate_tmp,
                  int use_rv17, int slab_items)
{
    const int n_items = ctrl[kCtrlItems1];
    if (n_items <= 0) return;
    extern __shared__ __align__(16) char smem[];
    int* s_unit = reinterpret_cast<int*>(smem + gu_fp8_128_meta_off(KG));
    half* gate_tmp_cta = gate_tmp + (size_t) blockIdx.x * kMt1Fp8_128 * 128;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kblocks = hidden / kKb;
    const int nt = inter >> 7;
    auto grid = cooperative_groups::this_grid();

    for (int base = 0; base < n_items; base += slab_items) {
        const int n_slab = min(slab_items, n_items - base);
        if (use_rv17 && hidden == 5120) {
            gu_rotate_register<8, BF16, kMt1Fp8_128>(
                x, tb, token_sorted, items + base, n_slab, x_rot, x_scale, smem);
        } else {
            gu_rotate_legacy<BF16, kMt1Fp8_128>(
                x, hidden, kblocks, tb, token_sorted, items + base, n_slab, x_rot, x_scale, lane, warp);
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) ctrl[kCtrlTicket1] = 0;
        grid.sync();

        const int slab_units = n_slab * nt;
        while (true) {
            if (threadIdx.x == 0) *s_unit = atomicAdd(&ctrl[kCtrlTicket1], 1);
            __syncthreads();
            const int u = __shfl_sync(0xffffffffu, *s_unit, 0);
            if (u >= slab_units) break;
            const int slot = (n_slab - 1) - (u / nt);  // LIFO order: start with hottest slots just written by Phase A
            const int j = u % nt;
            const int4 it = items[base + slot];
            const uint8_t* x_slot = x_rot + (size_t) slot * 2 * kMt1Fp8_128 * hidden;
            const float* sc_slot = x_scale + (size_t) slot * 2 * kMt1Fp8_128;
            gu_unit_fp8_128<KG, A2_FP8>(x_slot, sc_slot, hidden, inter, slots, tb, a2, a2_scale, limit,
                                        gate_tmp_cta, smem, it.x, it.y, it.z, j * 128);
        }
        if (base + slab_items < n_items) grid.sync();
    }
}

template <int KD, bool BF16_OUT = false, bool SLOT = false>
__global__ void __launch_bounds__(kThreads, 2)
dn_kernel_fp8(int hidden, int inter, int slots, Tables tb, const int* __restrict__ token_sorted,
              const half* __restrict__ weight_sorted, const int4* __restrict__ items, int* __restrict__ ctrl,
              const uint8_t* __restrict__ a2_fp8, const float* __restrict__ a2_scale, void* __restrict__ out, int first, int columns)
{
    constexpr int kTileB = 32 * KD;
    constexpr int kRowB = 8 * kTileB;
    constexpr int kStageB = 4 * kRowB;            // 4 k16 rows = one 64-element half-k-block
    constexpr int kChunksRow = kRowB / 16;
    constexpr int kMetaOff = dn_fp8_meta_off(KD);
    static_assert(kStageB == dn_fp8_stage_b(KD), "stage layout");

    extern __shared__ __align__(16) char smem[];
    char* sA = smem;
    char* sB = smem + kDnFp8A;
    int* s_tok = reinterpret_cast<int*>(smem + kMetaOff);
    half* s_w = reinterpret_cast<half*>(s_tok + kMt2Fp8);
    float* s_last = reinterpret_cast<float*>(smem + kMetaOff + kMt2Fp8 * 4 + kMt2Fp8 * 2);
    int* s_unit = reinterpret_cast<int*>(s_last + kMt2Fp8);
    float* sS = reinterpret_cast<float*>(smem + kMetaOff + kDnFp8MetaFixed);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nt = (SLOT ? columns : hidden) >> 7;
    const int n_items = ctrl[kCtrlItems2];
    if (n_items <= 0) return;
    const int kblocks = inter / kKb;
    const int hkblocks = inter >> 6;
    const int n16 = hidden >> 4;
    const int units = n_items * nt;

    while (true) {
        if (threadIdx.x == 0) *s_unit = atomicAdd(&ctrl[kCtrlTicket2], 1);
        __syncthreads();
        const int u = *s_unit;
        if (u >= units) break;
        const int item = u / nt;
        const int local_col = (u - item * nt) * 128;
        const int col0 = local_col + (SLOT ? first : 0);
        const int4 it = items[item];
        const int e = it.x;
        const int row0 = it.y;
        const int nrows = it.z;
        const int mblocks = (nrows + 15) >> 4;
        const uint16_t* __restrict__ wd = tb.down_trellis[e];

        auto load = [&](int hk, int stage) {
            char* a_dst = sA + stage * kDnFp8StageA;
            #pragma unroll
            for (int q = threadIdx.x; q < kMt2Fp8 * 4; q += kThreads) {
                const int r = q >> 2;
                const int c = q & 3;
                if (r < nrows) cp_async(a_dst + a_off_fp8_hk(r, c), a2_fp8 + (size_t) (row0 + r) * inter + hk * 64 + c * 16);
            }
            char* b_dst = sB + stage * kStageB;
            for (int q = threadIdx.x; q < 4 * kChunksRow; q += kThreads) {
                const int kk = q / kChunksRow;
                const int j = q - kk * kChunksRow;
                cp_async(b_dst + kk * kRowB + j * 16, wd + ((size_t) (hk * 4 + kk) * n16 + (col0 >> 4)) * (16 * KD) + j * 8);
            }
        };

        FragC acc[kMt2Fp8 / 16][2];
        #pragma unroll
        for (int mb = 0; mb < kMt2Fp8 / 16; ++mb) {
            acc[mb][0] = {};
            acc[mb][1] = {};
        }

        // Start async fetches for hk=0, 1 first so metadata/scale loads overlap with DRAM latency.
        load(0, 0);
        cp_async_fence();
        if (hkblocks > 1) load(1, 1);
        cp_async_fence();

        if (threadIdx.x < kMt2Fp8) {
            const bool ok = threadIdx.x < nrows;
            s_tok[threadIdx.x] = ok ? token_sorted[row0 + threadIdx.x] : 0;
            s_w[threadIdx.x] = ok ? weight_sorted[row0 + threadIdx.x] : __float2half(0.0f);
        }
        const int n_scales = kblocks * kMt2Fp8;
        for (int q = threadIdx.x; q < n_scales; q += kThreads) {
            const int kb = q >> 7;
            const int r = q & 127;
            sS[q] = (r < nrows) ? a2_scale[(size_t) kb * slots + row0 + r] : 1.0f;
        }
        __syncthreads();
        if (threadIdx.x < kMt2Fp8) {
            float cur = sS[(kblocks - 1) * kMt2Fp8 + threadIdx.x];
            s_last[threadIdx.x] = cur;
            for (int kb = kblocks - 1; kb >= 1; --kb) {
                const float prev = sS[(kb - 1) * kMt2Fp8 + threadIdx.x];
                sS[kb * kMt2Fp8 + threadIdx.x] = __fdividef(prev, cur);
                cur = prev;
            }
        }

        for (int hk = 0; hk < hkblocks; ++hk) {
            if (hk + 2 < hkblocks) load(hk + 2, (hk + 2) % 3);
            cp_async_fence();
            cp_async_wait<2>();
            __syncthreads();
            if (hk > 0 && (hk & 1) == 0) {
                const float* sr = sS + (hk >> 1) * kMt2Fp8;
                #pragma unroll
                for (int mb = 0; mb < kMt2Fp8 / 16; ++mb) {
                    if (mb < mblocks) {
                        const int r0 = mb * 16 + (lane >> 2);
                        const float r0_rat = sr[r0];
                        const float r1_rat = sr[r0 + 8];
                        acc[mb][0][0] *= r0_rat;
                        acc[mb][0][1] *= r0_rat;
                        acc[mb][1][0] *= r0_rat;
                        acc[mb][1][1] *= r0_rat;
                        acc[mb][0][2] *= r1_rat;
                        acc[mb][0][3] *= r1_rat;
                        acc[mb][1][2] *= r1_rat;
                        acc[mb][1][3] *= r1_rat;
                    }
                }
            }
            const int st = hk % 3;
            const char* a = sA + st * kDnFp8StageA;
            const char* b = sB + st * kStageB;
            #pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                FragB fb0_lo, fb1_lo, fb0_hi, fb1_hi;
                dq_dispatch<KD, kCbMcg>(reinterpret_cast<const uint32_t*>(b + (2 * k32 + 0) * kRowB + warp * kTileB),
                                        lane << 3, fb0_lo, fb1_lo);
                const uint32_t d0_0 = pack_fragb_e4m3(fb0_lo);
                const uint32_t d1_0 = pack_fragb_e4m3(fb1_lo);
                dq_dispatch<KD, kCbMcg>(reinterpret_cast<const uint32_t*>(b + (2 * k32 + 1) * kRowB + warp * kTileB),
                                        lane << 3, fb0_hi, fb1_hi);
                const uint32_t d0_1 = pack_fragb_e4m3(fb0_hi);
                const uint32_t d1_1 = pack_fragb_e4m3(fb1_hi);
                #pragma unroll
                for (int mb = 0; mb < kMt2Fp8 / 16; ++mb) {
                    if (mb < mblocks) {
                        uint32_t fa[4];
                        ldsm4_u32(fa, a + a_off_fp8_hk(mb * 16 + (lane & 15), 2 * k32 + (lane >> 4)));
                        ptx_mma_m16n8k32_e4m3(fa, d0_0, d0_1, acc[mb][0]);
                        ptx_mma_m16n8k32_e4m3(fa, d1_0, d1_1, acc[mb][1]);
                    }
                }
            }
            __syncthreads();
        }
        cp_async_wait<0>();

        // Epilogue: 2 x 64-row halves reusing 34.8 KiB below kMetaOff.
        float* C = reinterpret_cast<float*>(smem);
        const half* __restrict__ svh = tb.down_svh[e] + col0 + 4 * lane;
        #pragma unroll
        for (int hm = 0; hm < 2; ++hm) {
            if (hm * 4 >= mblocks) break;
            if (hm) __syncthreads();
            #pragma unroll
            for (int dm = 0; dm < 4; ++dm) {
                const int mb = hm * 4 + dm;
                if (mb < mblocks) {
                    const int r_abs = mb * 16 + (lane >> 2);
                    const int r0 = dm * 16 + (lane >> 2);
                    const float s0 = s_last[r_abs];
                    const float s1 = s_last[r_abs + 8];
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int c = warp * 16 + n * 8 + (lane & 3) * 2;
                        *reinterpret_cast<float2*>(C + r0 * kCpitch + c) = make_float2(acc[mb][n][0] * s0, acc[mb][n][1] * s0);
                        *reinterpret_cast<float2*>(C + (r0 + 8) * kCpitch + c) = make_float2(acc[mb][n][2] * s1, acc[mb][n][3] * s1);
                    }
                }
            }
            __syncthreads();
            const int rbase = hm * 64 + kRowsW2 * warp;
            const int wr = __any_sync(0xffffffffu, rbase < nrows) ? kRowsW2 : 0;
            #pragma unroll 2
            for (int i = 0; i < wr; ++i) {
                const int rl = kRowsW2 * warp + i;
                const int r = hm * 64 + rl;
                float4 v = had_ff_post(*reinterpret_cast<const float4*>(C + rl * kCpitch + 4 * lane), svh, lane);
                const float w = __half2float(s_w[r]);
                v.x *= w;
                v.y *= w;
                v.z *= w;
                v.w *= w;
                if (r < nrows) {
                    if constexpr (BF16_OUT) {
                        atomic_add4_bf16(reinterpret_cast<__nv_bfloat16*>(out) + (size_t) s_tok[r] * hidden + col0 + 4 * lane, v);
                    } else if constexpr (SLOT) {
                        store_slot4(reinterpret_cast<float*>(out) + (size_t) s_tok[r] * columns + local_col + 4 * lane, v);
                    } else {
                        atomic_add4(reinterpret_cast<float*>(out) + (size_t) s_tok[r] * hidden + col0 + 4 * lane, v);
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace dsv41_tc
