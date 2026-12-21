// SPDX-License-Identifier: MIT
// Bucketed 3-way worklist + separate-kernel dispatch for per-expert mixed-K moe_prefill_tc_fp8.
// Adapted from sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark (MIT).
//
// Why bucketed separate kernels:
//   - Putting K={2,3,4} inside one persistent loop regressed +11.3%..+16.1% due to 3x I-cache bloat.
//   - Emitting per-K worklists (items1_k, items2_k for K in {2,3,4}) in a single 1024-thread
//     worklist_kernel_rmix and launching stock gu_kernel_fp8<K> / dn_kernel_fp8<K> per non-empty
//     bucket measured -0.47% to -2.83% vs ideal on GB10 (0% overhead, 1x I-cache footprint).
#pragma once

#include <stdint.h>

namespace dsv41_tc_rmix {

constexpr int kMt1Fp8 = 64;
constexpr int kMt1Fp8_128 = 128;
constexpr int kMt2Fp8 = 128;

// One block of 1024 threads, n_exp <= 1024.
// Splits local experts into 3 K buckets (K in {2, 3, 4} -> bucket index b = K - 2):
//   - items1[b][]: (expert, first_sorted_row, nrows, 0) for gu_kernel_fp8(_128)<b+2>
//   - items2[b][]: (expert, first_sorted_row, nrows, 0) for dn_kernel_fp8<b+2>
//   - ctrl[b][4]:  {n_items1_b, n_items2_b, 0, 0}
template <int DN_ROWS, int GU_ROWS = kMt1Fp8>
__global__ void __launch_bounds__(1024) worklist_kernel_rmix(
    const int64_t* __restrict__ counts,
    const uint8_t* __restrict__ k_gu,
    const uint8_t* __restrict__ k_d,
    int n_exp,
    int4* __restrict__ items1_2,
    int4* __restrict__ items1_3,
    int4* __restrict__ items1_4,
    int4* __restrict__ items2_2,
    int4* __restrict__ items2_3,
    int4* __restrict__ items2_4,
    int* __restrict__ ctrl_all)  // [3][4] ints
{
    __shared__ int s_warp[7][32];  // [0]=row_off, [1..3]=gu_b0..2, [4..6]=dn_b0..2
    const int e = threadIdx.x;
    const int lane = e & 31;
    const int warp = e >> 5;
    const int n = e < n_exp ? (int) counts[e] : 0;
    const int bg = (e < n_exp) ? ((int) k_gu[e] - 2) : -1;
    const int bd = (e < n_exp) ? ((int) k_d[e] - 2) : -1;
    const int c1 = (n + GU_ROWS - 1) / GU_ROWS;
    const int c2 = (n + DN_ROWS - 1) / DN_ROWS;

    int v[7] = {
        n,
        (bg == 0) ? c1 : 0,
        (bg == 1) ? c1 : 0,
        (bg == 2) ? c1 : 0,
        (bd == 0) ? c2 : 0,
        (bd == 1) ? c2 : 0,
        (bd == 2) ? c2 : 0,
    };
    int inc[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) inc[j] = v[j];

    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            int o = __shfl_up_sync(0xffffffffu, inc[j], d);
            if (lane >= d) inc[j] += o;
        }
    }
    if (lane == 31) {
        #pragma unroll
        for (int j = 0; j < 7; ++j) s_warp[j][warp] = inc[j];
    }
    __syncthreads();

    if (warp == 0) {
        int wt[7];
        #pragma unroll
        for (int j = 0; j < 7; ++j) wt[j] = s_warp[j][lane];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            #pragma unroll
            for (int j = 0; j < 7; ++j) {
                int o = __shfl_up_sync(0xffffffffu, wt[j], d);
                if (lane >= d) wt[j] += o;
            }
        }
        #pragma unroll
        for (int j = 0; j < 7; ++j) s_warp[j][lane] = wt[j];
    }
    __syncthreads();

    int exc[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        int base = warp > 0 ? s_warp[j][warp - 1] : 0;
        exc[j] = base + inc[j] - v[j];
    }

    if (e < n_exp && n > 0) {
        const int row0 = exc[0];
        if (bg >= 0 && bg < 3) {
            int4* dst1 = (bg == 0) ? items1_2 : ((bg == 1) ? items1_3 : items1_4);
            int p1 = exc[1 + bg];
            for (int r = 0; r < n; r += GU_ROWS) {
                dst1[p1++] = make_int4(e, row0 + r, min(GU_ROWS, n - r), 0);
            }
        }
        if (bd >= 0 && bd < 3) {
            int4* dst2 = (bd == 0) ? items2_2 : ((bd == 1) ? items2_3 : items2_4);
            int p2 = exc[4 + bd];
            for (int r = 0; r < n; r += DN_ROWS) {
                dst2[p2++] = make_int4(e, row0 + r, min(DN_ROWS, n - r), 0);
            }
        }
    }

    if (e < 3) {
        ctrl_all[e * 4 + 0] = s_warp[1 + e][31];  // items1 count for K = e+2
        ctrl_all[e * 4 + 1] = s_warp[4 + e][31];  // items2 count for K = e+2
        ctrl_all[e * 4 + 2] = 0;
        ctrl_all[e * 4 + 3] = 0;
    }
}

}  // namespace dsv41_tc_rmix
