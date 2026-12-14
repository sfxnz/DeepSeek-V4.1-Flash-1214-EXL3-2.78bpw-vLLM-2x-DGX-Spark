# SPDX-License-Identifier: MIT
"""Per-expert mixed-K (K_gu(L,e), K_d(L,e) in {2,3,4}) for p2b_coop_dfw and vllm_exl3.

Draft patch for DeepSeek-V4.1-Flash-1214 (do not apply until coordinated):
1. CUDA side (csrc/p2b_moe.cu):
   - Adds `p2b_coop_df_kernel_rmix<CB>` with `__launch_bounds__(256, 2)` (125 regs, 0 spills
     measured on sm_121a) taking `const uint8_t* k_gu_arr` and `const uint8_t* k_d_arr`.
   - Each tile in the dataflow task loop already operates on a single unique expert `src`,
     so `switch(k_gu_arr[src])` / `switch(k_d_arr[src])` dispatches `p2b_df_tile<2/3/4>`
     with +0.64% to +1.33% overhead vs weighted ideal.
2. Python side (vllm_exl3/exl3.py):
   - Parses `quantization_config.expert_bits_per_expert` (`{"<layer>": {"gu": [...], "d": [...]}}`).
   - Allocates flat 1D `int16` trellis pools (`w13_pool`, `w2_pool`) sized to the exact
     sum of per-expert `K * 16` words (0 bytes padding) and builds `gt_ptrs`, `ut_ptrs`,
     `dt_ptrs`, `k_gu_arr`, `k_d_arr` per layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


CUDA_RMIX_KERNEL = r'''
// --- widen_p2b_rmix: per-expert mixed-K in {2,3,4} (DSV41_P2B_COOP=2) ---
template <int CB>
__global__ __launch_bounds__(256, 2)
void p2b_coop_df_kernel_rmix(
    const half* __restrict__ x,
    const int64_t* __restrict__ gt_ptrs,
    const int64_t* __restrict__ gu_ptrs,
    const int64_t* __restrict__ gv_ptrs,
    const int64_t* __restrict__ ut_ptrs,
    const int64_t* __restrict__ uu_ptrs,
    const int64_t* __restrict__ uv_ptrs,
    const int64_t* __restrict__ dt_ptrs,
    const int64_t* __restrict__ du_ptrs,
    const int64_t* __restrict__ dv_ptrs,
    const uint8_t* __restrict__ k_gu_arr,
    const uint8_t* __restrict__ k_d_arr,
    const int32_t* __restrict__ ids,
    const half* __restrict__ rw,
    half* __restrict__ gate,
    half* __restrict__ up,
    half* __restrict__ down,
    half* __restrict__ out,
    half* __restrict__ had_gate,
    half* __restrict__ had_up,
    half* __restrict__ had_down,
    float* __restrict__ accum,
    int experts,
    int m,
    int hidden,
    int inter,
    float swiglu_limit)
{
    auto grid = cg::this_grid();
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const int ntiles_gate = inter / 16;
    const int kslices_gate = hidden / 16;
    const int ntiles_down = hidden / 16;
    const int kslices_down = inter / 16;
    const int num_groups_down = hidden / 64;
    const int hb_n = inter / 128;
    const int hb_out = hidden / 128;
    int* ctl = reinterpret_cast<int*>(accum);
    const int* coop = p2b_df_chunk_smem_k<3>();
    __shared__ int s_df[2];

    p2b_df_build_k<3>(ids, m * experts);
    if (blockIdx.x == 0)
        for (int j = threadIdx.x; j < p2b_df_ctl_words(inter); j += blockDim.x)
            ctl[j] = 0;

    if (threadIdx.x == 0)
        s_df[0] = blockIdx.x;
    {
        const int units = coop[2 * P2B_SORT_CAP];
        const int gu_tasks = units * hb_n * 4;
        const int task = blockIdx.x;
        if (task < gu_tasks + units * num_groups_down) {
            const bool gu = task < gu_tasks;
            const int u = gu ? task / (hb_n * 4) : (task - gu_tasks) / num_groups_down;
            const int r = task - u * (hb_n * 4);
            const int src = ids[p2b_df_sort_smem_k<3>()[coop[u]]];
            const int64_t base = gu ? ((r & 1) ? ut_ptrs[src] : gt_ptrs[src]) : dt_ptrs[src];
            const int k = gu ? k_gu_arr[src] : k_d_arr[src];
            const int ks = gu ? kslices_gate : kslices_down;
            const int nt = gu ? ntiles_gate : ntiles_down;
            const int grp = gu ? (r >> 2) * 2 + ((r >> 1) & 1) : task - gu_tasks - u * num_groups_down;
            if (k == 2) {
                p2b_df_prefetch_tile<2>(reinterpret_cast<const uint32_t*>(base), ks, nt, grp, warp, lane, 2 + P2B_DF_PFL2);
            } else if (k == 3) {
                p2b_df_prefetch_tile<3>(reinterpret_cast<const uint32_t*>(base), ks, nt, grp, warp, lane, 2 + P2B_DF_PFL2);
            } else {
                p2b_df_prefetch_tile<4>(reinterpret_cast<const uint32_t*>(base), ks, nt, grp, warp, lane, 2 + P2B_DF_PFL2);
            }
        }
    }

    // Input Hadamard for gate and up
    {
        int warps_per_exp = hidden / 128;
        int total_warps = m * experts * warps_per_exp;
        int this_warp = warp + (blockDim.x / 32) * blockIdx.x;
        int grid_warps = gridDim.x * (blockDim.x / 32);

        for (; this_warp < total_warps; this_warp += grid_warps) {
            int row = this_warp / (experts * warps_per_exp);
            int rem = this_warp % (experts * warps_per_exp);
            int e = rem / warps_per_exp;
            int w = rem % warps_per_exp;
            int src = ids[row * experts + e];
            const half* x_row = x + (size_t) row * hidden;
            const half* gu_e = reinterpret_cast<const half*>(gu_ptrs[src]);
            const half* uu_e = reinterpret_cast<const half*>(uu_ptrs[src]);
            half* hg_e = had_gate + ((size_t) e * m + row) * hidden;
            half* hu_e = had_up + ((size_t) e * m + row) * hidden;

            had_hf_r_128_inner<true, false>(x_row + w * 128, hg_e + w * 128, gu_e + (w * 128) % hidden, 0.088388347648f);
            had_hf_r_128_inner<true, false>(x_row + w * 128, hu_e + w * 128, uu_e + (w * 128) % hidden, 0.088388347648f);
        }
        grid.sync();
    }

    for (;;) {
        const int task = *static_cast<volatile int*>(s_df);
        const int gu_tasks = coop[2 * P2B_SORT_CAP] * hb_n * 4;
        if (task >= gu_tasks + coop[2 * P2B_SORT_CAP] * num_groups_down)
            break;
        int nxt = 0;
        if (threadIdx.x == 0)
            nxt = atomicAdd(ctl, 1) + (int) gridDim.x;
        if (task < gu_tasks) {
            {
                const int u = task / (hb_n * 4);
                const int r = task - u * (hb_n * 4);
                const int is_up = r & 1;
                const int* mem = p2b_df_sort_smem_k<3>() + coop[u];
                const int src = ids[mem[0]];
                const uint32_t* B32 = reinterpret_cast<const uint32_t*>(is_up ? ut_ptrs[src] : gt_ptrs[src]);
                half* A = is_up ? had_up : had_gate;
                half* C = is_up ? up : gate;
                const int grp = (r >> 2) * 2 + ((r >> 1) & 1);
                const int len = coop[P2B_SORT_CAP + u];
                const int kg = k_gu_arr[src];
                if (kg == 2) {
                    p2b_df_tile<2>(B32, A, C, kslices_gate, hidden, grp, ntiles_gate, warp, lane, p2b_df_red_k<3>(), mem, len, m, experts);
                } else if (kg == 3) {
                    p2b_df_tile<3>(B32, A, C, kslices_gate, hidden, grp, ntiles_gate, warp, lane, p2b_df_red_k<3>(), mem, len, m, experts);
                } else {
                    p2b_df_tile<4>(B32, A, C, kslices_gate, hidden, grp, ntiles_gate, warp, lane, p2b_df_red_k<3>(), mem, len, m, experts);
                }
            }
            const int t2 = *static_cast<volatile int*>(s_df);
            const int u = t2 / (hb_n * 4);
            const int hb = (t2 - u * (hb_n * 4)) >> 2;
            if (threadIdx.x == 0)
                s_df[1] = p2b_df_atom_add_acq_rel(ctl + P2B_DF_ACT + u * hb_n + hb, 1) == 3;
            __syncthreads();
            if (s_df[1]) {
                const int* mem = p2b_df_sort_smem_k<3>() + coop[u];
                if (warp < coop[P2B_SORT_CAP + u]) {
                    const int src = ids[mem[0]];
                    p2b_df_act(gate, up, had_down, reinterpret_cast<const half*>(gv_ptrs[src]),
                               reinterpret_cast<const half*>(uv_ptrs[src]), reinterpret_cast<const half*>(du_ptrs[src]),
                               p2b_coop_em(mem[warp], m, experts), inter, hb, lane, swiglu_limit);
                }
                __syncthreads();
                if (threadIdx.x == 0)
                    p2b_df_red_release(ctl + P2B_DF_READY + u, 1);
            }
        } else {
            const int u = (task - gu_tasks) / num_groups_down;
            if (threadIdx.x == 0)
                while (p2b_df_ld_acquire(ctl + P2B_DF_READY + u) < hb_n)
                    __nanosleep(64);
            __syncthreads();
            const int* mem = p2b_df_sort_smem_k<3>() + coop[u];
            const int src = ids[mem[0]];
            const uint32_t* B32 = reinterpret_cast<const uint32_t*>(dt_ptrs[src]);
            const int grp = task - gu_tasks - u * num_groups_down;
            const int len = coop[P2B_SORT_CAP + u];
            const int kd = k_d_arr[src];
            if (kd == 2) {
                p2b_df_tile<2>(B32, had_down, down, kslices_down, inter, grp, ntiles_down, warp, lane, p2b_df_red_k<3>(), mem, len, m, experts);
            } else if (kd == 3) {
                p2b_df_tile<3>(B32, had_down, down, kslices_down, inter, grp, ntiles_down, warp, lane, p2b_df_red_k<3>(), mem, len, m, experts);
            } else {
                p2b_df_tile<4>(B32, had_down, down, kslices_down, inter, grp, ntiles_down, warp, lane, p2b_df_red_k<3>(), mem, len, m, experts);
            }
        }
        if (threadIdx.x == 0)
            s_df[0] = nxt;
        __syncthreads();
    }

    for (int t = warp + (blockDim.x / 32) * blockIdx.x; t < m * hb_out; t += gridDim.x * (blockDim.x / 32))
        if (lane < 2 * experts)
            p2b_df_prefetch_l2(reinterpret_cast<const half*>(dv_ptrs[ids[(t / hb_out) * experts + lane / 2]])
                               + (t % hb_out) * 128 + (lane & 1) * 64);
    grid.sync();

    for (int t = warp + (blockDim.x / 32) * blockIdx.x; t < m * hb_out; t += gridDim.x * (blockDim.x / 32)) {
        if (experts == 6)
            p2b_df_out6(down, dv_ptrs, ids, rw, out, t / hb_out, t % hb_out, m, hidden, lane);
        else
            p2b_df_out(down, dv_ptrs, ids, rw, out, t / hb_out, t % hb_out, experts, m, hidden, lane);
    }
}
'''


@dataclass(frozen=True)
class LayerExpertKLayout:
    """Flat 1D pool layout for per-expert mixed-K routed experts in one layer."""
    k_gu: tuple[int, ...]
    k_d: tuple[int, ...]
    w13_gate_word_offsets: tuple[int, ...]
    w13_up_word_offsets: tuple[int, ...]
    w2_word_offsets: tuple[int, ...]
    w13_total_words: int
    w2_total_words: int


def parse_layer_expert_k(
    raw_entry: dict[str, Iterable[int]] | list[list[int]] | None,
    num_local_experts: int,
    default_k_gu: int,
    default_k_d: int,
    tp_rank: int = 0,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Parse per-expert (k_gu, k_d) for a layer's local TP slice."""
    if raw_entry is None:
        return (default_k_gu,) * num_local_experts, (default_k_d,) * num_local_experts

    if isinstance(raw_entry, dict):
        gu_all = [int(v) for v in raw_entry["gu"]]
        d_all = [int(v) for v in raw_entry["d"]]
    else:
        gu_all = [int(pair[0]) for pair in raw_entry]
        d_all = [int(pair[1]) for pair in raw_entry]

    if len(gu_all) != len(d_all):
        raise ValueError(f"Mismatched gu/d expert lengths: {len(gu_all)} vs {len(d_all)}")

    start = tp_rank * num_local_experts
    end = start + num_local_experts
    if len(gu_all) == num_local_experts:
        k_gu = tuple(gu_all)
        k_d = tuple(d_all)
    elif end <= len(gu_all):
        k_gu = tuple(gu_all[start:end])
        k_d = tuple(d_all[start:end])
    else:
        raise ValueError(f"Cannot slice {len(gu_all)} experts for rank={tp_rank}, local={num_local_experts}")

    for k in (*k_gu, *k_d):
        if k not in (2, 3, 4):
            raise ValueError(f"Unsupported per-expert K={k}; expected in {{2, 3, 4}}")
    return k_gu, k_d


def compute_pool_layout(
    k_gu: tuple[int, ...],
    k_d: tuple[int, ...],
    hidden_tiles: int,
    inter_tiles: int,
) -> LayerExpertKLayout:
    """Compute zero-padding 1D int16 pool offsets for gate, up, and down trellises."""
    if len(k_gu) != len(k_d):
        raise ValueError("k_gu and k_d must have equal length")

    w13_gate_offs: list[int] = []
    w13_up_offs: list[int] = []
    w13_cursor = 0
    for k in k_gu:
        expert_words = hidden_tiles * inter_tiles * (k * 16)
        w13_gate_offs.append(w13_cursor)
        w13_cursor += expert_words
        w13_up_offs.append(w13_cursor)
        w13_cursor += expert_words

    w2_offs: list[int] = []
    w2_cursor = 0
    for k in k_d:
        expert_words = inter_tiles * hidden_tiles * (k * 16)
        w2_offs.append(w2_cursor)
        w2_cursor += expert_words

    return LayerExpertKLayout(
        k_gu=k_gu,
        k_d=k_d,
        w13_gate_word_offsets=tuple(w13_gate_offs),
        w13_up_word_offsets=tuple(w13_up_offs),
        w2_word_offsets=tuple(w2_offs),
        w13_total_words=w13_cursor,
        w2_total_words=w2_cursor,
    )
