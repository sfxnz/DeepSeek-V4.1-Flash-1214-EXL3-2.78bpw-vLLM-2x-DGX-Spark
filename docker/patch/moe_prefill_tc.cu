// dsv41 moe_prefill_tc: torch binding and launchers for moe_prefill_tc.cuh (see that file and
// moe_prefill_tc.py). Built ahead of time by docker/Dockerfile.e16p, or at first use with
// torch.utils.cpp_extension (moe_prefill_tc.py), against ExLlamaV3's extension headers.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/sum.h>

#include <mutex>
#include <unordered_map>

#include "moe_prefill_tc.cuh"
#include "moe_prefill_tc_rmix_buckets.cuh"

namespace {

using namespace dsv41_tc;

#define TC_CHECK_CUDA(x) TORCH_CHECK((x).is_cuda() && (x).is_contiguous(), #x " must be a contiguous CUDA tensor")

void check_cuda(cudaError_t err, const char* what)
{
    TORCH_CHECK(err == cudaSuccess, "moe_prefill_tc: ", what, ": ", cudaGetErrorString(err));
}

// Persistent grid size per kernel instance: resident CTAs per SM x SMs (opt-in smem set once per max smem).
struct GridEntry {
    int grid;
    int smem;
};

template <typename Kernel>
int persistent_grid(Kernel kernel, int smem, int device)
{
    static std::mutex mtx;
    static std::unordered_map<const void*, GridEntry> cache[64];
    std::lock_guard<std::mutex> lock(mtx);
    auto& c = cache[device & 63];
    auto it = c.find((const void*) kernel);
    if (it != c.end() && it->second.smem >= smem) return it->second.grid;
    check_cuda(cudaFuncSetAttribute((const void*) kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem),
               "cudaFuncSetAttribute");
    int per_sm = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, smem), "occupancy");
    TORCH_CHECK(per_sm >= 1, "moe_prefill_tc: kernel does not fit on an SM (smem ", smem, " B)");
    int sms = 0;
    check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
    const int grid = per_sm * sms;
    c[(const void*) kernel] = GridEntry{grid, smem};
    return grid;
}

// Per-device L2-resident slab buffer for gu_kernel pre-rotated inputs: [kSlabItems, 2, kMt1, hidden] fp16 (~20 MiB).
half* slab_xrot_buf(int device, int hidden)
{
    static std::mutex mtx;
    static std::unordered_map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lock(mtx);
    const int64_t need = (int64_t) kSlabItems * 2 * kMt1 * hidden;
    auto it = cache.find(device);
    if (it == cache.end() || it->second.numel() < need) {
        auto opts = at::TensorOptions().dtype(at::kHalf).device(at::kCUDA, device);
        cache[device] = at::empty({need}, opts);
    }
    return reinterpret_cast<half*>(cache[device].data_ptr());
}

template <int KG, bool BF16>
void launch_gu(int device, cudaStream_t stream, const void* x, int hidden, int inter, const Tables& tb,
               const int* tok, const int4* items, int* ctrl, half* a2, float limit)
{
    auto kernel = gu_kernel<KG, BF16>;
    const int smem = gu_smem_bytes(KG);
    const int grid = persistent_grid(kernel, smem, device);
    half* x_rot = slab_xrot_buf(device, hidden);
    Tables tb_arg = tb;
    void* args[] = {&x, &hidden, &inter, &tb_arg, &tok, &items, &ctrl, &a2, &limit, &x_rot};
    check_cuda(cudaLaunchCooperativeKernel((const void*) kernel, dim3(grid), dim3(kThreads), args, smem, stream),
               "gu_kernel cooperative launch");
}

template <int KD, bool BF16_OUT, bool SLOT = false>
void launch_dn(int device, cudaStream_t stream, int hidden, int inter, const Tables& tb, const int* tok,
               const half* w, const int4* items, int* ctrl, const half* a2, void* out, int first = 0, int columns = 0)
{
    auto kernel = dn_kernel<KD, BF16_OUT, SLOT>;
    const int smem = dn_smem_bytes(KD);
    const int grid = persistent_grid(kernel, smem, device);
    kernel<<<grid, kThreads, smem, stream>>>(hidden, inter, tb, tok, w, items, ctrl, a2, out, first, columns);
}

// Per-device L2-resident FP8 slab buffers for gu_kernel_fp8: 20 MiB x_rot + 16 KiB per-row scales.
uint8_t* slab_xrot_fp8_buf(int device, int hidden)
{
    static std::mutex mtx;
    static std::unordered_map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lock(mtx);
    const int64_t need = (int64_t) kSlabItemsFp8 * 2 * kMt1Fp8 * hidden;
    auto it = cache.find(device);
    if (it == cache.end() || it->second.numel() < need) {
        auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device);
        cache[device] = at::empty({need}, opts);
    }
    return reinterpret_cast<uint8_t*>(cache[device].data_ptr());
}

float* slab_xscale_fp8_buf(int device)
{
    static std::mutex mtx;
    static std::unordered_map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lock(mtx);
    const int64_t need = (int64_t) kSlabItemsFp8 * 2 * kMt1Fp8;
    auto it = cache.find(device);
    if (it == cache.end() || it->second.numel() < need) {
        auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
        cache[device] = at::empty({need}, opts);
    }
    return cache[device].data_ptr<float>();
}

template <int KG, bool BF16, bool A2_FP8>
void launch_gu_fp8(int device, cudaStream_t stream, const void* x, int hidden, int inter, int slots, const Tables& tb,
                   const int* tok, const int4* items, int* ctrl, void* a2, float* a2_scale, float limit)
{
    auto kernel = gu_kernel_fp8<KG, BF16, A2_FP8>;
    const int smem = gu_fp8_smem_bytes(KG);
    const int grid = persistent_grid(kernel, smem, device);
    uint8_t* x_rot = slab_xrot_fp8_buf(device, hidden);
    float* x_scale = slab_xscale_fp8_buf(device);
    Tables tb_arg = tb;
    void* args[] = {&x, &hidden, &inter, &slots, &tb_arg, &tok, &items, &ctrl, &a2, &a2_scale, &limit, &x_rot, &x_scale};
    check_cuda(cudaLaunchCooperativeKernel((const void*) kernel, dim3(grid), dim3(kThreads), args, smem, stream),
               "gu_kernel_fp8 cooperative launch");
}

template <int KD, bool BF16_OUT, bool SLOT = false>
void launch_dn_fp8(int device, cudaStream_t stream, int hidden, int inter, int slots, const Tables& tb,
                   const int* tok, const half* w, const int4* items, int* ctrl, const uint8_t* a2,
                   const float* a2_scale, void* out, int first = 0, int columns = 0)
{
    auto kernel = dn_kernel_fp8<KD, BF16_OUT, SLOT>;
    const int smem = dn_fp8_smem_bytes(KD, inter / kKb);
    TORCH_CHECK(smem <= 50176, "moe_prefill_tc: dn_kernel_fp8 smem (", smem, " B) exceeds 2-CTA/SM budget for inter=", inter);
    const int grid = persistent_grid(kernel, smem, device);
    kernel<<<grid, kThreads, smem, stream>>>(hidden, inter, slots, tb, tok, w, items, ctrl, a2, a2_scale, out, first, columns);
}

template <typename T>
const T* const* ptr_table(const at::Tensor& t)
{
    return reinterpret_cast<const T* const*>(t.data_ptr());
}

}  // namespace

// out[T, hidden] (fp32, zeroed by the caller) += routed experts of x. Rows are pre-sorted by local expert
// (stable): token_sorted / weight_sorted [T * topk], counts [n_exp + 1] (last bin: invalid ids, skipped).
// a2 [T * topk, inter] fp16 scratch; items1 / items2 int32 [cap, 4]; ctrl int32 [4]. Pointer tables are
// vllm_exl3's layer._exl3_ptrs (int64 [n_exp]). MCG codebook only; K_gu and K_d in 2..4.
void moe_prefill_tc(at::Tensor x, at::Tensor out, at::Tensor token_sorted, at::Tensor weight_sorted,
                    at::Tensor counts, at::Tensor gate_t, at::Tensor gate_suh, at::Tensor gate_svh,
                    at::Tensor up_t, at::Tensor up_suh, at::Tensor up_svh, at::Tensor down_t,
                    at::Tensor down_suh, at::Tensor down_svh, at::Tensor a2, at::Tensor items1,
                    at::Tensor items2, at::Tensor ctrl, int64_t k_gu, int64_t k_d, double limit)
{
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    for (const at::Tensor* t : {&x, &out, &token_sorted, &weight_sorted, &counts, &gate_t, &gate_suh, &gate_svh,
                                &up_t, &up_suh, &up_svh, &down_t, &down_suh, &down_svh, &a2, &items1, &items2, &ctrl})
        TC_CHECK_CUDA(*t);
    TORCH_CHECK(x.dim() == 2 && (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16),
                "x must be [T, hidden] fp16 or bf16");
    const int64_t tokens = x.size(0);
    const int hidden = (int) x.size(1);
    const int inter = (int) a2.size(1);
    const int n_exp = (int) counts.size(0) - 1;
    TORCH_CHECK(hidden % 128 == 0 && inter % 128 == 0 && hidden >= 128 && inter >= 128, "hidden and inter must be multiples of 128");
    TORCH_CHECK(n_exp >= 1 && n_exp <= 1024, "1..1024 local experts");
    TORCH_CHECK((out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16) && out.dim() == 2 &&
                out.size(0) == tokens && out.size(1) == hidden, "out must be [T, hidden] fp32 or bf16");
    TORCH_CHECK(counts.scalar_type() == at::kLong, "counts must be int64");
    const int64_t slots = token_sorted.numel();
    TORCH_CHECK(token_sorted.scalar_type() == at::kInt && weight_sorted.scalar_type() == at::kHalf && weight_sorted.numel() == slots,
                "token_sorted int32 / weight_sorted fp16, same length");
    TORCH_CHECK(slots < (int64_t) 1 << 31 && tokens * hidden < ((int64_t) 1 << 40), "too many rows");
    TORCH_CHECK(a2.scalar_type() == at::kHalf && a2.dim() == 2 && a2.size(0) >= slots, "a2 must be [>= T * topk, inter] fp16");
    TORCH_CHECK(items1.scalar_type() == at::kInt && items2.scalar_type() == at::kInt && ctrl.scalar_type() == at::kInt, "int32 work list");
    TORCH_CHECK(items1.numel() >= 4 * ((slots + kMt1 - 1) / kMt1 + n_exp), "items1 too small");
    TORCH_CHECK(items2.numel() >= 4 * ((slots + kMt2 - 1) / kMt2 + n_exp), "items2 too small");
    TORCH_CHECK(ctrl.numel() >= kCtrlInts, "ctrl too small");
    for (const at::Tensor* t : {&gate_t, &gate_suh, &gate_svh, &up_t, &up_suh, &up_svh, &down_t, &down_suh, &down_svh})
        TORCH_CHECK(t->scalar_type() == at::kLong && t->numel() == n_exp, "pointer tables must be int64 [n_exp]");
    TORCH_CHECK(k_gu >= 2 && k_gu <= 4 && k_d >= 2 && k_d <= 4, "K_gu and K_d must be 2..4");

    Tables tb;
    tb.gate_trellis = ptr_table<uint16_t>(gate_t);
    tb.gate_suh = ptr_table<half>(gate_suh);
    tb.gate_svh = ptr_table<half>(gate_svh);
    tb.up_trellis = ptr_table<uint16_t>(up_t);
    tb.up_suh = ptr_table<half>(up_suh);
    tb.up_svh = ptr_table<half>(up_svh);
    tb.down_trellis = ptr_table<uint16_t>(down_t);
    tb.down_suh = ptr_table<half>(down_suh);
    tb.down_svh = ptr_table<half>(down_svh);

    const int device = x.get_device();
    int4* it1 = reinterpret_cast<int4*>(items1.data_ptr());
    int4* it2 = reinterpret_cast<int4*>(items2.data_ptr());
    int* cptr = ctrl.data_ptr<int>();
    const int* tok = token_sorted.data_ptr<int>();
    half* a2p = reinterpret_cast<half*>(a2.data_ptr());
    const float lim = limit > 0.0 ? (float) limit : 0.0f;

    worklist_kernel<<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it2, cptr);
    check_cuda(cudaPeekAtLastError(), "worklist launch");

    const bool bf16 = x.scalar_type() == at::kBFloat16;
    const void* xp = x.data_ptr();
#define GU(K)                                                                                          \
    (bf16 ? launch_gu<K, true>(device, stream, xp, hidden, inter, tb, tok, it1, cptr, a2p, lim)       \
          : launch_gu<K, false>(device, stream, xp, hidden, inter, tb, tok, it1, cptr, a2p, lim))
    switch (k_gu) {
        case 2: GU(2); break;
        case 3: GU(3); break;
        default: GU(4); break;
    }
#undef GU
    check_cuda(cudaPeekAtLastError(), "gate/up launch");

    const half* wp = reinterpret_cast<const half*>(weight_sorted.data_ptr());
    void* op = out.data_ptr();
    const bool bf16_out = out.scalar_type() == at::kBFloat16;
#define DN(K)                                                                                   \
    (bf16_out ? launch_dn<K, true>(device, stream, hidden, inter, tb, tok, wp, it2, cptr, a2p, op) \
              : launch_dn<K, false>(device, stream, hidden, inter, tb, tok, wp, it2, cptr, a2p, op))
    switch (k_d) {
        case 2: DN(2); break;
        case 3: DN(3); break;
        default: DN(4); break;
    }
#undef DN
    check_cuda(cudaPeekAtLastError(), "down launch");
}

// Opt-in FP8 E4M3 prefill path (fp8_mode=1: gu+dn FP8, fp8_mode=2: gu FP8 + BF16/FP16 dn).
void moe_prefill_tc_fp8(at::Tensor x, at::Tensor out, at::Tensor token_sorted, at::Tensor weight_sorted,
                        at::Tensor counts, at::Tensor gate_t, at::Tensor gate_suh, at::Tensor gate_svh,
                        at::Tensor up_t, at::Tensor up_suh, at::Tensor up_svh, at::Tensor down_t,
                        at::Tensor down_suh, at::Tensor down_svh, at::Tensor a2, at::Tensor a2_scale,
                        at::Tensor items1, at::Tensor items2, at::Tensor ctrl, int64_t k_gu, int64_t k_d,
                        double limit, int64_t fp8_mode)
{
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    for (const at::Tensor* t : {&x, &out, &token_sorted, &weight_sorted, &counts, &gate_t, &gate_suh, &gate_svh,
                                &up_t, &up_suh, &up_svh, &down_t, &down_suh, &down_svh, &a2, &a2_scale,
                                &items1, &items2, &ctrl})
        TC_CHECK_CUDA(*t);
    TORCH_CHECK(fp8_mode == 1 || fp8_mode == 2, "fp8_mode must be 1 (gu+dn) or 2 (gu-only)");
    TORCH_CHECK(x.dim() == 2 && (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16),
                "x must be [T, hidden] fp16 or bf16");
    const int64_t tokens = x.size(0);
    const int hidden = (int) x.size(1);
    const int inter = (int) a2.size(1);
    const int n_exp = (int) counts.size(0) - 1;
    TORCH_CHECK(hidden % 128 == 0 && inter % 128 == 0 && hidden >= 128 && inter >= 128, "hidden and inter must be multiples of 128");
    TORCH_CHECK(n_exp >= 1 && n_exp <= 1024, "1..1024 local experts");
    TORCH_CHECK((out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16) && out.dim() == 2 &&
                out.size(0) == tokens && out.size(1) == hidden, "out must be [T, hidden] fp32 or bf16");
    TORCH_CHECK(counts.scalar_type() == at::kLong, "counts must be int64");
    const int64_t slots = token_sorted.numel();
    TORCH_CHECK(token_sorted.scalar_type() == at::kInt && weight_sorted.scalar_type() == at::kHalf && weight_sorted.numel() == slots,
                "token_sorted int32 / weight_sorted fp16, same length");
    TORCH_CHECK(slots < (int64_t) 1 << 31 && tokens * hidden < ((int64_t) 1 << 40), "too many rows");
    if (fp8_mode == 1) {
        TORCH_CHECK(a2.scalar_type() == at::kByte && a2.dim() == 2 && a2.size(0) >= slots,
                    "a2 must be [>= T * topk, inter] uint8 for fp8_mode=1");
        TORCH_CHECK(a2_scale.scalar_type() == at::kFloat && a2_scale.numel() >= (int64_t) (inter / kKb) * slots,
                    "a2_scale must be fp32 [inter/128, >= slots]");
    } else {
        TORCH_CHECK(a2.scalar_type() == at::kHalf && a2.dim() == 2 && a2.size(0) >= slots,
                    "a2 must be [>= T * topk, inter] fp16 for fp8_mode=2");
    }
    TORCH_CHECK(items1.scalar_type() == at::kInt && items2.scalar_type() == at::kInt && ctrl.scalar_type() == at::kInt, "int32 work list");
    TORCH_CHECK(items1.numel() >= 4 * ((slots + kMt1 - 1) / kMt1 + n_exp), "items1 too small");
    TORCH_CHECK(items2.numel() >= 4 * ((slots + kMt2 - 1) / kMt2 + n_exp), "items2 too small");
    TORCH_CHECK(ctrl.numel() >= kCtrlInts, "ctrl too small");
    for (const at::Tensor* t : {&gate_t, &gate_suh, &gate_svh, &up_t, &up_suh, &up_svh, &down_t, &down_suh, &down_svh})
        TORCH_CHECK(t->scalar_type() == at::kLong && t->numel() == n_exp, "pointer tables must be int64 [n_exp]");
    TORCH_CHECK(k_gu >= 2 && k_gu <= 4 && k_d >= 2 && k_d <= 4, "K_gu and K_d must be 2..4");

    Tables tb;
    tb.gate_trellis = ptr_table<uint16_t>(gate_t);
    tb.gate_suh = ptr_table<half>(gate_suh);
    tb.gate_svh = ptr_table<half>(gate_svh);
    tb.up_trellis = ptr_table<uint16_t>(up_t);
    tb.up_suh = ptr_table<half>(up_suh);
    tb.up_svh = ptr_table<half>(up_svh);
    tb.down_trellis = ptr_table<uint16_t>(down_t);
    tb.down_suh = ptr_table<half>(down_suh);
    tb.down_svh = ptr_table<half>(down_svh);

    const int device = x.get_device();
    int4* it1 = reinterpret_cast<int4*>(items1.data_ptr());
    int4* it2 = reinterpret_cast<int4*>(items2.data_ptr());
    int* cptr = ctrl.data_ptr<int>();
    const int* tok = token_sorted.data_ptr<int>();
    void* a2p = a2.data_ptr();
    float* a2s = fp8_mode == 1 ? a2_scale.data_ptr<float>() : nullptr;
    const float lim = limit > 0.0 ? (float) limit : 0.0f;

    if (fp8_mode == 1) {
        worklist_kernel_t<kMt1Fp8, kMt2Fp8><<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it2, cptr);
    } else {
        worklist_kernel_t<kMt1Fp8, kMt2><<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it2, cptr);
    }
    check_cuda(cudaPeekAtLastError(), "worklist launch");

    const bool bf16 = x.scalar_type() == at::kBFloat16;
    const void* xp = x.data_ptr();
    if (fp8_mode == 1) {
#define GU_FP8(K)                                                                                                      \
    (bf16 ? launch_gu_fp8<K, true, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim) \
          : launch_gu_fp8<K, false, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim))
        switch (k_gu) {
            case 2: GU_FP8(2); break;
            case 3: GU_FP8(3); break;
            default: GU_FP8(4); break;
        }
#undef GU_FP8
    } else {
#define GU_FP8_H(K)                                                                                                     \
    (bf16 ? launch_gu_fp8<K, true, false>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim) \
          : launch_gu_fp8<K, false, false>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim))
        switch (k_gu) {
            case 2: GU_FP8_H(2); break;
            case 3: GU_FP8_H(3); break;
            default: GU_FP8_H(4); break;
        }
#undef GU_FP8_H
    }
    check_cuda(cudaPeekAtLastError(), "gate/up fp8 launch");

    const half* wp = reinterpret_cast<const half*>(weight_sorted.data_ptr());
    void* op = out.data_ptr();
    const bool bf16_out = out.scalar_type() == at::kBFloat16;
    if (fp8_mode == 1) {
        const uint8_t* a2u = reinterpret_cast<const uint8_t*>(a2p);
#define DN_FP8(K)                                                                                                      \
    (bf16_out ? launch_dn_fp8<K, true>(device, stream, hidden, inter, (int) slots, tb, tok, wp, it2, cptr, a2u, a2s, op) \
              : launch_dn_fp8<K, false>(device, stream, hidden, inter, (int) slots, tb, tok, wp, it2, cptr, a2u, a2s, op))
        switch (k_d) {
            case 2: DN_FP8(2); break;
            case 3: DN_FP8(3); break;
            default: DN_FP8(4); break;
        }
#undef DN_FP8
    } else {
        const half* a2h = reinterpret_cast<const half*>(a2p);
#define DN_H(K)                                                                                   \
    (bf16_out ? launch_dn<K, true>(device, stream, hidden, inter, tb, tok, wp, it2, cptr, a2h, op) \
              : launch_dn<K, false>(device, stream, hidden, inter, tb, tok, wp, it2, cptr, a2h, op))
        switch (k_d) {
            case 2: DN_H(2); break;
            case 3: DN_H(3); break;
            default: DN_H(4); break;
        }
#undef DN_H
    }
    check_cuda(cudaPeekAtLastError(), "down fp8 launch");
}

// Per-expert mixed-K FP8 prefill path using 3-way worklist_kernel_rmix + stock gu_kernel_fp8<K>/dn_kernel_fp8<K>.
void moe_prefill_tc_fp8_rmix(
    at::Tensor x, at::Tensor out, at::Tensor token_sorted, at::Tensor weight_sorted,
    at::Tensor counts, at::Tensor gate_t, at::Tensor gate_suh, at::Tensor gate_svh,
    at::Tensor up_t, at::Tensor up_suh, at::Tensor up_svh, at::Tensor down_t,
    at::Tensor down_suh, at::Tensor down_svh, at::Tensor k_gu_arr, at::Tensor k_d_arr,
    at::Tensor a2, at::Tensor a2_scale, at::Tensor items1, at::Tensor items2, at::Tensor ctrl,
    double limit, int64_t fp8_mode)
{
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(fp8_mode == 1, "moe_prefill_tc_fp8_rmix: fp8_mode=1 only");
    const int hidden = (int) x.size(1);
    const int inter = (int) a2.size(1);
    const int n_exp = (int) counts.size(0) - 1;
    const int64_t slots = token_sorted.numel();
    const int64_t stride1 = 4 * ((slots + kMt1Fp8 - 1) / kMt1Fp8 + n_exp);
    const int64_t stride2 = 4 * ((slots + kMt2Fp8 - 1) / kMt2Fp8 + n_exp);
    TORCH_CHECK(items1.numel() >= 3 * stride1 && items2.numel() >= 3 * stride2 && ctrl.numel() >= 12,
                "moe_prefill_tc_fp8_rmix: worklist buffers too small");

    Tables tb;
    tb.gate_trellis = ptr_table<uint16_t>(gate_t);
    tb.gate_suh = ptr_table<half>(gate_suh);
    tb.gate_svh = ptr_table<half>(gate_svh);
    tb.up_trellis = ptr_table<uint16_t>(up_t);
    tb.up_suh = ptr_table<half>(up_suh);
    tb.up_svh = ptr_table<half>(up_svh);
    tb.down_trellis = ptr_table<uint16_t>(down_t);
    tb.down_suh = ptr_table<half>(down_suh);
    tb.down_svh = ptr_table<half>(down_svh);

    int4* it1 = reinterpret_cast<int4*>(items1.data_ptr());
    int4* it2 = reinterpret_cast<int4*>(items2.data_ptr());
    int* cptr = ctrl.data_ptr<int>();
    dsv41_tc_rmix::worklist_kernel_rmix<kMt2Fp8><<<1, 1024, 0, stream>>>(
        counts.data_ptr<int64_t>(), k_gu_arr.data_ptr<uint8_t>(), k_d_arr.data_ptr<uint8_t>(), n_exp,
        it1, it1 + (stride1 / 4), it1 + 2 * (stride1 / 4),
        it2, it2 + (stride2 / 4), it2 + 2 * (stride2 / 4), cptr);
    check_cuda(cudaPeekAtLastError(), "worklist_rmix launch");

    const int device = x.get_device();
    const int* tok = token_sorted.data_ptr<int>();
    const half* wp = reinterpret_cast<const half*>(weight_sorted.data_ptr());
    void* a2p = a2.data_ptr();
    float* a2s = a2_scale.data_ptr<float>();
    const uint8_t* a2u = reinterpret_cast<const uint8_t*>(a2p);
    void* op = out.data_ptr();
    const void* xp = x.data_ptr();
    const float lim = limit > 0.0 ? (float) limit : 0.0f;
    const bool bf16 = x.scalar_type() == at::kBFloat16;
    const bool bf16_out = out.scalar_type() == at::kBFloat16;

    auto run_gu = [&](auto k_tag, int b) {
        constexpr int K = decltype(k_tag)::value;
        int4* ib = it1 + b * (stride1 / 4);
        int* cb = cptr + b * 4;
        if (bf16) launch_gu_fp8<K, true, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib, cb, a2p, a2s, lim);
        else launch_gu_fp8<K, false, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib, cb, a2p, a2s, lim);
    };
    run_gu(std::integral_constant<int, 2>{}, 0);
    run_gu(std::integral_constant<int, 3>{}, 1);
    run_gu(std::integral_constant<int, 4>{}, 2);
    check_cuda(cudaPeekAtLastError(), "gu_fp8_rmix launch");

    auto run_dn = [&](auto k_tag, int b) {
        constexpr int K = decltype(k_tag)::value;
        int4* ib = it2 + b * (stride2 / 4);
        int* cb = cptr + b * 4;
        if (bf16_out) launch_dn_fp8<K, true>(device, stream, hidden, inter, (int) slots, tb, tok, wp, ib, cb, a2u, a2s, op);
        else launch_dn_fp8<K, false>(device, stream, hidden, inter, (int) slots, tb, tok, wp, ib, cb, a2u, a2s, op);
    };
    run_dn(std::integral_constant<int, 2>{}, 0);
    run_dn(std::integral_constant<int, 3>{}, 1);
    run_dn(std::integral_constant<int, 4>{}, 2);
    check_cuda(cudaPeekAtLastError(), "dn_fp8_rmix launch");
}

// Stable sorting puts invalid IDs at the end. No readback, mask allocation
// or full-size memset. Each skipped route gets its own zero output row.
namespace {
__global__ void clear_skipped_slots(float4* __restrict__ out, int vectors, int slots,
                                    const int* __restrict__ slot_sorted, const int64_t* dropped)
{
    const int n = static_cast<int>(*dropped);
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int dest = slot_sorted[slots - n + i];
        float4* row = out + (size_t) dest * vectors;
        for (int j = threadIdx.x; j < vectors; j += blockDim.x)
            row[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

// Reset only the three DN dispatch tickets. Sorted row spans, K buckets,
// per-bucket counts and projected activations stay live across both halves.
__global__ void restart_dn(int* ctrl)
{
    ctrl[4 * threadIdx.x + kCtrlTicket2] = 0;
}
}  // namespace

// Split-index ABI. The Python caller derives counts, the row table and
// the destination permutation from one stable device sort. As in the
// original interface, all pointers, K tables and indices are trusted
// model metadata. No token values or routes are transferred to the host.
void moe_prefill_tc_rmix_stripes(
    at::Tensor x, at::Tensor out, at::Tensor token_sorted, at::Tensor slot_sorted,
    at::Tensor weight_sorted, at::Tensor counts, at::Tensor gate_t, at::Tensor gate_suh, at::Tensor gate_svh,
    at::Tensor up_t, at::Tensor up_suh, at::Tensor up_svh, at::Tensor down_t,
    at::Tensor down_suh, at::Tensor down_svh, at::Tensor k_gu_arr, at::Tensor k_d_arr,
    at::Tensor a2, at::Tensor a2_scale, at::Tensor items1, at::Tensor items2, at::Tensor ctrl,
    double limit, int64_t fp8_mode, bool fixed, at::Tensor reduced)
{
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    for (const at::Tensor* t : {&x, &out, &token_sorted, &slot_sorted, &weight_sorted, &counts,
                                &gate_t, &gate_suh, &gate_svh, &up_t, &up_suh, &up_svh,
                                &down_t, &down_suh, &down_svh, &k_gu_arr, &k_d_arr,
                                &a2, &a2_scale, &items1, &items2, &ctrl}) {
        TC_CHECK_CUDA(*t);
        TORCH_CHECK(t->device() == x.device(), "mixed-K operand device mismatch");
    }
    TORCH_CHECK(fp8_mode == 1 || fp8_mode == 2, "expected FP8 GU and FP8 or FP16 DN");
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 &&
                (x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16), "invalid mixed-K input");
    TORCH_CHECK(counts.dim() == 1 && counts.size(0) >= 2 && counts.size(0) <= 1025 &&
                counts.scalar_type() == at::kLong, "expected int64 counts[n_exp+1]");
    const int n_exp = static_cast<int>(counts.size(0)) - 1;
    const int64_t n = token_sorted.numel();
    TORCH_CHECK(n > 0 && n < (int64_t(1) << 31) && n % x.size(0) == 0, "invalid mixed-K route count");
    const int slots = static_cast<int>(n);
    TORCH_CHECK(token_sorted.scalar_type() == at::kInt && slot_sorted.scalar_type() == at::kInt &&
                slot_sorted.numel() == n && weight_sorted.scalar_type() == at::kHalf &&
                weight_sorted.numel() == n, "mixed-K row, slot or weight table mismatch");
    const bool half_dn = fp8_mode == 2;
    TORCH_CHECK(a2.dim() == 2 && a2.size(0) == n && a2.scalar_type() == (half_dn ? at::kHalf : at::kByte),
                "expected one intermediate row per route");
    TORCH_CHECK(x.size(1) > 0 && x.size(1) % kKb == 0 &&
                a2.size(1) > 0 && a2.size(1) % kKb == 0, "invalid mixed-K dimensions");
    const int hidden = static_cast<int>(x.size(1));
    const int inter = static_cast<int>(a2.size(1));
    const bool stripes = reduced.defined();
    const int columns = stripes ? hidden / 2 : hidden;
    if (stripes) {
        TC_CHECK_CUDA(reduced);
        TORCH_CHECK(fixed && columns % kKb == 0 && reduced.device() == x.device() &&
                    reduced.scalar_type() == at::kFloat && reduced.sizes() == x.sizes() &&
                    !reduced.is_alias_of(out), "invalid mixed-K stripe destination");
    }
    TORCH_CHECK(out.dim() == 2 && out.size(0) == (fixed ? n : x.size(0)) &&
                out.size(1) == columns && out.scalar_type() == at::kFloat, "invalid mixed-K FP32 output");
    TORCH_CHECK(a2_scale.scalar_type() == at::kFloat &&
                a2_scale.numel() == (half_dn ? 0 : (inter / kKb) * n), "invalid mixed-K A2 scales");
    for (const at::Tensor* t : {&gate_t, &gate_suh, &gate_svh, &up_t, &up_suh, &up_svh, &down_t, &down_suh, &down_svh})
        TORCH_CHECK(t->scalar_type() == at::kLong && t->numel() == n_exp, "invalid pointer table");
    for (const at::Tensor* t : {&k_gu_arr, &k_d_arr})
        TORCH_CHECK(t->scalar_type() == at::kByte && t->numel() == n_exp, "invalid expert bit table");
    const int dn_rows = half_dn ? kMt2 : kMt2Fp8;
    const int64_t stride1 = (n + kMt1Fp8 - 1) / kMt1Fp8 + n_exp;
    const int64_t stride2 = (n + dn_rows - 1) / dn_rows + n_exp;
    TORCH_CHECK(items1.scalar_type() == at::kInt && items2.scalar_type() == at::kInt &&
                ctrl.scalar_type() == at::kInt && items1.numel() >= 12 * stride1 &&
                items2.numel() >= 12 * stride2 && ctrl.numel() >= 12, "invalid mixed-K worklists");
    TORCH_CHECK(!(reinterpret_cast<uintptr_t>(x.data_ptr()) % 8) &&
                !(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16) &&
                !(reinterpret_cast<uintptr_t>(a2.data_ptr()) % 16) &&
                !(reinterpret_cast<uintptr_t>(items1.data_ptr()) % 16) &&
                !(reinterpret_cast<uintptr_t>(items2.data_ptr()) % 16), "unaligned mixed-K storage");

    Tables tb;
    tb.gate_trellis = ptr_table<uint16_t>(gate_t);
    tb.gate_suh = ptr_table<half>(gate_suh);
    tb.gate_svh = ptr_table<half>(gate_svh);
    tb.up_trellis = ptr_table<uint16_t>(up_t);
    tb.up_suh = ptr_table<half>(up_suh);
    tb.up_svh = ptr_table<half>(up_svh);
    tb.down_trellis = ptr_table<uint16_t>(down_t);
    tb.down_suh = ptr_table<half>(down_suh);
    tb.down_svh = ptr_table<half>(down_svh);
    const int device = x.get_device();
    const int* tok = token_sorted.data_ptr<int>();
    const int* dest = slot_sorted.data_ptr<int>();
    const half* wp = reinterpret_cast<const half*>(weight_sorted.data_ptr());
    const void* xp = x.data_ptr();
    void* op = out.data_ptr();
    void* a2p = a2.data_ptr();
    float* a2s = half_dn ? nullptr : a2_scale.data_ptr<float>();
    int4* it1 = reinterpret_cast<int4*>(items1.data_ptr());
    int4* it2 = reinterpret_cast<int4*>(items2.data_ptr());
    int* cptr = ctrl.data_ptr<int>();
    const int64_t* cnt = counts.data_ptr<int64_t>();
    const float lim = limit > 0.0 ? static_cast<float>(limit) : 0.0f;
    const bool bf16 = x.scalar_type() == at::kBFloat16;

    if (fixed) {
        const int blocks = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        clear_skipped_slots<<<blocks, kThreads, 0, stream>>>(
            reinterpret_cast<float4*>(op), columns / 4, slots, dest, cnt + n_exp);
        check_cuda(cudaPeekAtLastError(), "clear_skipped_slots launch");
    }
    auto schedule = [&](auto rows_tag) {
        constexpr int DN = decltype(rows_tag)::value;
        dsv41_tc_rmix::worklist_kernel_rmix<DN><<<1, 1024, 0, stream>>>(
            cnt, k_gu_arr.data_ptr<uint8_t>(), k_d_arr.data_ptr<uint8_t>(), n_exp,
            it1, it1 + stride1, it1 + 2 * stride1, it2, it2 + stride2, it2 + 2 * stride2, cptr);
    };
    if (half_dn) schedule(std::integral_constant<int, kMt2>{});
    else schedule(std::integral_constant<int, kMt2Fp8>{});
    check_cuda(cudaPeekAtLastError(), "worklist_rmix split launch");

    auto run_gu = [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        int4* ib = it1 + (K - 2) * stride1;
        int* cb = cptr + (K - 2) * 4;
        if (half_dn) {
            if (bf16) launch_gu_fp8<K, true, false>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
            else launch_gu_fp8<K, false, false>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
        } else {
            if (bf16) launch_gu_fp8<K, true, true>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
            else launch_gu_fp8<K, false, true>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
        }
    };
    run_gu(std::integral_constant<int, 2>{});
    run_gu(std::integral_constant<int, 3>{});
    run_gu(std::integral_constant<int, 4>{});
    check_cuda(cudaPeekAtLastError(), "gu_fp8_rmix split launch");

    auto run_dn = [&](auto k_tag, auto slot_tag, int first) {
        constexpr int K = decltype(k_tag)::value;
        constexpr bool SLOT = decltype(slot_tag)::value;
        int4* ib = it2 + (K - 2) * stride2;
        int* cb = cptr + (K - 2) * 4;
        if (half_dn)
            launch_dn<K, false, SLOT>(device, stream, hidden, inter, tb, dest, wp, ib, cb,
                                      reinterpret_cast<const half*>(a2p), op, first, columns);
        else
            launch_dn_fp8<K, false, SLOT>(device, stream, hidden, inter, slots, tb, dest, wp, ib, cb,
                                          reinterpret_cast<const uint8_t*>(a2p), a2s, op, first, columns);
    };
    auto down = [&](auto slot_tag, int first) {
        run_dn(std::integral_constant<int, 2>{}, slot_tag, first);
        run_dn(std::integral_constant<int, 3>{}, slot_tag, first);
        run_dn(std::integral_constant<int, 4>{}, slot_tag, first);
        check_cuda(cudaPeekAtLastError(), "dn_rmix split launch");
    };
    if (!stripes) {
        if (fixed) down(std::true_type{}, 0);
        else down(std::false_type{}, 0);
        return;
    }

    // Every skipped slot was zeroed once. The permutation is unchanged,
    // so the same slots remain zero in the second half. Use the identical
    // ATen FP32 router reduction in the launch stream before slot reuse.
    auto view = out.view({x.size(0), n / x.size(0), columns});
    for (int first : {0, columns}) {
        if (first) {
            restart_dn<<<1, 3, 0, stream>>>(cptr);
            check_cuda(cudaPeekAtLastError(), "restart_dn launch");
        }
        down(std::true_type{}, first);
        auto target = reduced.narrow(1, first, columns);
        at::sum_out(target, view, at::IntArrayRef{1}, false, at::kFloat);
    }
}

void moe_prefill_tc_rmix_split(
    at::Tensor x, at::Tensor out, at::Tensor token_sorted, at::Tensor slot_sorted,
    at::Tensor weight_sorted, at::Tensor counts, at::Tensor gate_t, at::Tensor gate_suh, at::Tensor gate_svh,
    at::Tensor up_t, at::Tensor up_suh, at::Tensor up_svh, at::Tensor down_t,
    at::Tensor down_suh, at::Tensor down_svh, at::Tensor k_gu_arr, at::Tensor k_d_arr,
    at::Tensor a2, at::Tensor a2_scale, at::Tensor items1, at::Tensor items2, at::Tensor ctrl,
    double limit, int64_t fp8_mode, bool fixed)
{
    moe_prefill_tc_rmix_stripes(
        x, out, token_sorted, slot_sorted, weight_sorted, counts,
        gate_t, gate_suh, gate_svh, up_t, up_suh, up_svh,
        down_t, down_suh, down_svh, k_gu_arr, k_d_arr,
        a2, a2_scale, items1, items2, ctrl, limit, fp8_mode, fixed,
        at::Tensor());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("moe_prefill_tc", &moe_prefill_tc,
          "routed-expert MoE prefill, EXL3 MCG decoded once per (expert, row chunk), mma.sync fp32 accumulate");
    m.def("moe_prefill_tc_fp8", &moe_prefill_tc_fp8,
          "routed-expert MoE prefill on sm_121a FP8 E4M3 m16n8k32 tensor cores (fp8_mode=1 gu+dn, 2 gu-only)");
    m.def("moe_prefill_tc_fp8_rmix", &moe_prefill_tc_fp8_rmix,
          "per-expert mixed-K routed-expert MoE prefill on sm_121a FP8 E4M3 tensor cores");
    m.def("moe_prefill_tc_rmix_split", &moe_prefill_tc_rmix_split,
          "three-bucket mixed-K prefill with separate GU input and DN output row indices");
    m.def("moe_prefill_tc_rmix_stripes", &moe_prefill_tc_rmix_stripes,
          "one mixed-K GU pass and two DN output stripes into an FP32 result");
    m.attr("ABI") = 1;
    m.attr("MT1") = kMt1;
    m.attr("MT2") = kMt2;
}
