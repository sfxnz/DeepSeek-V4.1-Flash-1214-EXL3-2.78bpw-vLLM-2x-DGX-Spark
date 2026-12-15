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


# -----------------------------------------------------------------------------
# vllm-exl3 build-time patcher (csrc/p2b_moe.cu, csrc/bindings.cpp, exl3.py)
# -----------------------------------------------------------------------------

MARK_RMIX = "// --- widen_p2b_rmix"

CUDA_RMIX_WIDE_SUBS = (
    ("void p2b_coop_df_kernel_rmix(", "void p2b_coop_dfw_kernel_rmix("),
    ("p2b_df_chunk_smem_k<3>()", "p2b_dfw_chunk_smem<3>()"),
    ("p2b_df_build_k<3>(ids, m * experts)", "p2b_dfw_build<3>(ids, m * experts)"),
    ("p2b_df_sort_smem_k<3>()", "p2b_dfw_sort_smem<3>()"),
    ("p2b_df_red_k<3>()", "p2b_dfw_red<3>()"),
    ("p2b_df_ctl_words(inter)", "p2b_dfw_ctl_words(inter)"),
    ("P2B_DF_ACT", "P2B_DFW_ACT"),
    ("P2B_SORT_CAP", "P2B_WIDE_CAP"),
)

CUDA_RMIX_HOST = r'''
at::Tensor p2b_fused_moe_rmix(
    const at::Tensor& x,
    at::Tensor out,
    const at::Tensor& gt,
    const at::Tensor& gu,
    const at::Tensor& gv,
    const at::Tensor& ut,
    const at::Tensor& uu,
    const at::Tensor& uv,
    const at::Tensor& dt,
    const at::Tensor& du,
    const at::Tensor& dv,
    const at::Tensor& k_gu_arr,
    const at::Tensor& k_d_arr,
    const at::Tensor& ids,
    const at::Tensor& rw,
    int64_t intermediate,
    double clamp_limit)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int m = (int) x.size(0);
    const int hidden = (int) x.size(1);
    const int e = (int) ids.size(1);
    const int inter = (int) intermediate;
    const float swiglu_limit = (float) clamp_limit;
    TORCH_CHECK(p2b_coop_mode() == 2, "p2b_fused_moe_rmix requires DSV41_P2B_COOP=2");
    TORCH_CHECK(m * e <= P2B_WIDE_CAP, "p2b_fused_moe_rmix: m * top_k exceeds P2B_WIDE_CAP");

    auto gate = at::empty({e, m, inter}, x.options());
    auto up = at::empty({e, m, inter}, x.options());
    auto down = at::empty({e, m, hidden}, x.options());
    auto had_gate = at::empty({e, m, hidden}, x.options());
    auto had_up = at::empty({e, m, hidden}, x.options());
    auto had_down = at::empty({e, m, inter}, x.options());
    auto accum = at::empty({m, hidden}, x.options().dtype(at::kFloat));

    const bool use_wide = p2b_dfw_rows_ok(m, e, hidden, inter);
    void* kernel = use_wide ? (void*) p2b_coop_dfw_kernel_rmix<1>
                            : (void*) p2b_coop_df_kernel_rmix<1>;

    int device = 0;
    cudaGetDevice(&device);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    int resident = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, 256, 0);
    const int grid = max(1, resident * sms);

    const void* xp = x.data_ptr();
    const void* gtp = gt.data_ptr();
    const void* gup = gu.data_ptr();
    const void* gvp = gv.data_ptr();
    const void* utp = ut.data_ptr();
    const void* uup = uu.data_ptr();
    const void* uvp = uv.data_ptr();
    const void* dtp = dt.data_ptr();
    const void* dup = du.data_ptr();
    const void* dvp = dv.data_ptr();
    const void* kgu = k_gu_arr.data_ptr();
    const void* kd = k_d_arr.data_ptr();
    const void* idp = ids.data_ptr();
    const void* rwp = rw.data_ptr();
    void* gp = gate.data_ptr();
    void* up_p = up.data_ptr();
    void* dp = down.data_ptr();
    void* op = out.data_ptr();
    void* hgp = had_gate.data_ptr();
    void* hup = had_up.data_ptr();
    void* hdp = had_down.data_ptr();
    void* ap = accum.data_ptr();
    int e_v = e, m_v = m, h_v = hidden, i_v = inter;
    float lim_v = swiglu_limit;

    void* args[] = {
        &xp, &gtp, &gup, &gvp, &utp, &uup, &uvp, &dtp, &dup, &dvp,
        &kgu, &kd, &idp, &rwp, &gp, &up_p, &dp, &op, &hgp, &hup, &hdp, &ap,
        &e_v, &m_v, &h_v, &i_v, &lim_v
    };
    cudaLaunchCooperativeKernel(kernel, dim3(grid), dim3(256), args, 0, stream);
    return out;
}
'''


def _sub1(src: str, old: str, new: str, label: str) -> str:
    if src.count(old) != 1:
        raise SystemExit(f"widen_p2b_rmix: {label}: expected 1 match, found {src.count(old)}")
    return src.replace(old, new, 1)


def patch_cu(src: str) -> str:
    if MARK_RMIX in src:
        return src
    wide_kernel = CUDA_RMIX_KERNEL
    for old, new in CUDA_RMIX_WIDE_SUBS:
        wide_kernel = wide_kernel.replace(old, new)
    return src + "\n" + CUDA_RMIX_KERNEL + "\n" + wide_kernel + "\n" + CUDA_RMIX_HOST


def patch_bindings(src: str) -> str:
    if "p2b_fused_moe_rmix" in src:
        return src
    decl_anchor = '#include "exl3_fat_gemm.cuh"\n'
    decl_add = decl_anchor + """
at::Tensor p2b_fused_moe_rmix(
    const at::Tensor& x, at::Tensor out,
    const at::Tensor& gt, const at::Tensor& gu, const at::Tensor& gv,
    const at::Tensor& ut, const at::Tensor& uu, const at::Tensor& uv,
    const at::Tensor& dt, const at::Tensor& du, const at::Tensor& dv,
    const at::Tensor& k_gu_arr, const at::Tensor& k_d_arr,
    const at::Tensor& ids, const at::Tensor& rw,
    int64_t intermediate, double clamp_limit);
"""
    def_anchor = '    m.attr("P2B_MOE_ABI_VERSION") = 2;\n'
    def_add = def_anchor + '    m.def("p2b_fused_moe_rmix", &p2b_fused_moe_rmix, "Per-expert mixed-K p2b dataflow MoE");\n'
    out = _sub1(src, decl_anchor, decl_add, "bindings decl")
    return _sub1(out, def_anchor, def_add, "bindings def")


def patch_py(src: str) -> str:
    if "expert_bits_per_expert" in src:
        return src
    # 1. Exl3Config.__init__: parse expert_bits_per_expert
    out = _sub1(
        src,
        "        self.expert_bits: dict[int, tuple[int, int]] = {}\n",
        "        self.expert_bits: dict[int, tuple[int, int]] = {}\n"
        "        self.expert_bits_per_expert: dict[int, dict[str, list[int]]] = {\n"
        "            int(k): v for k, v in dict(kwargs.pop('expert_bits_per_expert', None) or {}).items()\n"
        "        }\n",
        "Exl3Config expert_bits_per_expert",
    )
    # 2. Exl3Config helper + get_quant_method
    out = _sub1(
        out,
        "            k_gu, k_d = self.expert_bits_for_prefix(prefix)  # widen_p2b_kbits\n",
        "            _lm_rmix = self._LAYER_RE.search(prefix or '')\n"
        "            _peb = self.expert_bits_per_expert.get(int(_lm_rmix.group(1))) if _lm_rmix else None\n"
        "            if _peb is not None:\n"
        "                return Exl3MoEMethod(layer.moe_config, self, bits=self.bits, per_expert_bits=_peb)\n"
        "            k_gu, k_d = self.expert_bits_for_prefix(prefix)  # widen_p2b_kbits\n",
        "get_quant_method per_expert_bits",
    )
    # 3. Exl3MoEMethod.__init__
    out = _sub1(
        out,
        "        self, moe, quant_config: Exl3Config, bits: int | None = None, bits_d: int | None = None\n",
        "        self, moe, quant_config: Exl3Config, bits: int | None = None, bits_d: int | None = None, per_expert_bits=None\n",
        "Exl3MoEMethod signature",
    )
    out = _sub1(
        out,
        "        self.bits_d = int(bits_d) if bits_d is not None else self.bits\n",
        "        self.bits_d = int(bits_d) if bits_d is not None else self.bits\n"
        "        self.per_expert_bits = per_expert_bits\n",
        "Exl3MoEMethod per_expert_bits attr",
    )
    # 4. create_weights flat 1D pools
    out = _sub1(
        out,
        "        w13_trellis = Parameter(\n"
        "            torch.empty(\n"
        "                num_experts, 2, in_tiles, out_tiles, k_words, dtype=torch.int16\n"
        "            ),\n"
        "            requires_grad=False,\n"
        "        )\n",
        "        _rmix_layout = None\n"
        "        if self.per_expert_bits is not None:\n"
        "            _tp_r = int(getattr(layer, 'ep_rank', 0) or 0)\n"
        "            try:\n"
        "                from vllm.distributed import get_tensor_model_parallel_rank\n"
        "                _tp_r = get_tensor_model_parallel_rank()\n"
        "            except Exception:\n"
        "                pass\n"
        "            _kgu_l, _kd_l = parse_layer_expert_k(self.per_expert_bits, num_experts, self.bits, self.bits_d, tp_rank=_tp_r)\n"
        "            _rmix_layout = compute_pool_layout(_kgu_l, _kd_l, in_tiles, out_tiles)\n"
        "            w13_trellis = Parameter(torch.empty(_rmix_layout.w13_total_words, dtype=torch.int16), requires_grad=False)\n"
        "            w13_trellis._exl3_rmix_offsets = (_rmix_layout.w13_gate_word_offsets, _rmix_layout.w13_up_word_offsets)\n"
        "        else:\n"
        "            w13_trellis = Parameter(\n"
        "                torch.empty(\n"
        "                    num_experts, 2, in_tiles, out_tiles, k_words, dtype=torch.int16\n"
        "                ),\n"
        "                requires_grad=False,\n"
        "            )\n",
        "w13_trellis rmix pool",
    )
    out = _sub1(
        out,
        "        w2_trellis = Parameter(\n"
        "            torch.empty(\n"
        "                num_experts, out_tiles, in_tiles, k_words, dtype=torch.int16\n"
        "            ),\n"
        "            requires_grad=False,\n"
        "        )\n",
        "        if _rmix_layout is not None:\n"
        "            w2_trellis = Parameter(torch.empty(_rmix_layout.w2_total_words, dtype=torch.int16), requires_grad=False)\n"
        "            w2_trellis._exl3_rmix_offsets = (_rmix_layout.w2_word_offsets,)\n"
        "        else:\n"
        "            w2_trellis = Parameter(\n"
        "                torch.empty(\n"
        "                    num_experts, out_tiles, in_tiles, k_words, dtype=torch.int16\n"
        "                ),\n"
        "                requires_grad=False,\n"
        "            )\n",
        "w2_trellis rmix pool",
    )
    out = _sub1(
        out,
        "        layer._exl3_bits_d = self.bits_d\n",
        "        layer._exl3_bits_d = self.bits_d\n"
        "        if _rmix_layout is not None:\n"
        "            layer._exl3_is_rmix = True\n"
        "            layer._exl3_pool_layout = _rmix_layout\n"
        "            layer._exl3_k_gu_list = _rmix_layout.k_gu\n"
        "            layer._exl3_k_d_list = _rmix_layout.k_d\n",
        "layer rmix attrs",
    )
    # 5. _load_exl3 1D pool destination slice
    out = _sub1(
        out,
        "        if shard_id in (\"w1\", \"w3\"):\n"
        "            shard_idx = 0 if shard_id == \"w1\" else 1\n"
        "            sharded = shard_exl3_col(loaded, suffix, tp_rank, tp_size)\n"
        "            dest = param.data[expert_id, shard_idx]\n"
        "        elif shard_id == \"w2\":\n"
        "            sharded = shard_exl3_row(loaded, suffix, tp_rank, tp_size)\n"
        "            dest = param.data[expert_id]\n",
        "        _rmix_offs = getattr(param, '_exl3_rmix_offsets', None)\n"
        "        if shard_id in ('w1', 'w3'):\n"
        "            shard_idx = 0 if shard_id == 'w1' else 1\n"
        "            sharded = shard_exl3_col(loaded, suffix, tp_rank, tp_size)\n"
        "            if _rmix_offs is not None:\n"
        "                _off = _rmix_offs[shard_idx][expert_id]\n"
        "                dest = param.data[_off : _off + sharded.numel()].view(sharded.shape)\n"
        "            else:\n"
        "                dest = param.data[expert_id, shard_idx]\n"
        "        elif shard_id == 'w2':\n"
        "            sharded = shard_exl3_row(loaded, suffix, tp_rank, tp_size)\n"
        "            if _rmix_offs is not None:\n"
        "                _off = _rmix_offs[0][expert_id]\n"
        "                dest = param.data[_off : _off + sharded.numel()].view(sharded.shape)\n"
        "            else:\n"
        "                dest = param.data[expert_id]\n",
        "_load_exl3 rmix dest",
    )
    # 6. _apply_native_moe dispatch to p2b_fused_moe_rmix
    out = _sub1(
        out,
        "    fn = module.p2b_fused_moe\n",
        "    if getattr(layer, '_exl3_is_rmix', False):\n"
        "        return module.p2b_fused_moe_rmix(\n"
        "            xh, native_out,\n"
        "            ptrs['gate_trellis'], ptrs['gate_suh'], ptrs['gate_svh'],\n"
        "            ptrs['up_trellis'], ptrs['up_suh'], ptrs['up_svh'],\n"
        "            ptrs['down_trellis'], ptrs['down_suh'], ptrs['down_svh'],\n"
        "            layer._exl3_k_gu_arr, layer._exl3_k_d_arr,\n"
        "            safe_ids, safe_weights, intermediate, clamp_limit,\n"
        "        ).to(dtype=x2d.dtype)\n"
        "    fn = module.p2b_fused_moe\n",
        "_apply_native_moe rmix",
    )
    # Prepend parse_layer_expert_k / compute_pool_layout imports or helpers
    helpers_code = (
        "from dataclasses import dataclass as _rmix_dc\n"
        "@_rmix_dc(frozen=True)\n"
        "class _RmixLayout:\n"
        "    k_gu: tuple\n    k_d: tuple\n"
        "    w13_gate_word_offsets: tuple\n    w13_up_word_offsets: tuple\n    w2_word_offsets: tuple\n"
        "    w13_total_words: int\n    w2_total_words: int\n"
        "def parse_layer_expert_k(raw_entry, num_local_experts, default_k_gu, default_k_d, tp_rank=0):\n"
        "    gu_all = [int(v) for v in raw_entry['gu']]\n"
        "    d_all = [int(v) for v in raw_entry['d']]\n"
        "    s = tp_rank * num_local_experts\n"
        "    k_gu = tuple(gu_all if len(gu_all) == num_local_experts else gu_all[s : s + num_local_experts])\n"
        "    k_d = tuple(d_all if len(d_all) == num_local_experts else d_all[s : s + num_local_experts])\n"
        "    return k_gu, k_d\n"
        "def compute_pool_layout(k_gu, k_d, hidden_tiles, inter_tiles):\n"
        "    go, uo, wo = [], [], []\n"
        "    c13 = c2 = 0\n"
        "    for k in k_gu:\n"
        "        ew = hidden_tiles * inter_tiles * (k * 16)\n"
        "        go.append(c13); c13 += ew\n"
        "        uo.append(c13); c13 += ew\n"
        "    for k in k_d:\n"
        "        ew = inter_tiles * hidden_tiles * (k * 16)\n"
        "        wo.append(c2); c2 += ew\n"
        "    return _RmixLayout(k_gu, k_d, tuple(go), tuple(uo), tuple(wo), c13, c2)\n"
    )
    return _sub1(out, '@register_quantization_config("exl3")', helpers_code + '\n@register_quantization_config("exl3")', "exl3.py helpers")


def apply(root_path) -> None:
    from pathlib import Path
    root = Path(root_path)
    cu = root / "csrc" / "p2b_moe.cu"
    cu.write_text(patch_cu(cu.read_text()))
    print(f"patched {cu}")
    bd = root / "csrc" / "bindings.cpp"
    bd.write_text(patch_bindings(bd.read_text()))
    print(f"patched {bd}")
    py = root / "src" / "vllm_exl3" / "exl3.py"
    py.write_text(patch_py(py.read_text()))
    print(f"patched {py}")


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    apply(ap.parse_args().root)
