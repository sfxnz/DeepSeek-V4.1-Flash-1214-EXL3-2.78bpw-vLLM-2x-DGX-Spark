// dsv41 moe_prefill_tc: torch binding and launchers for moe_prefill_tc.cuh (see that file and
// moe_prefill_tc.py). Built ahead of time by docker/Dockerfile.e16p, or at first use with
// torch.utils.cpp_extension (moe_prefill_tc.py), against ExLlamaV3's extension headers.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/sum.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "moe_prefill_tc.cuh"
#include "moe_prefill_tc_rmix_buckets.cuh"

#ifndef DSV41_MOE_PREFILL_RV17_DEFAULT
#define DSV41_MOE_PREFILL_RV17_DEFAULT 1
#endif

#ifndef DSV41_MOE_PREFILL_GU128_DEFAULT
#define DSV41_MOE_PREFILL_GU128_DEFAULT 1
#endif

namespace {

using namespace dsv41_tc;

// Runtime toggle for rotate16 rv17b register-buffered Phase A (DSV41_MOE_PREFILL_RV17=1 default).
bool rv17_enabled()
{
    const char* v = std::getenv("DSV41_MOE_PREFILL_RV17");
    if (!v || !v[0]) return DSV41_MOE_PREFILL_RV17_DEFAULT != 0;
    return std::strcmp(v, "0") != 0;
}

// Runtime mode for gate/up FP8 dispatch (DSV41_MOE_PREFILL_GU128):
//   0 = pure legacy 64-row fused gu_kernel_fp8
//   1 = hybrid per-item dispatch (default): <=64-row chunks -> gu_kernel_fp8, 65..128-row chunks -> gu_kernel_fp8_128
//   2 = pure 128-row split gu_kernel_fp8_128
int gu128_mode()
{
    const char* v = std::getenv("DSV41_MOE_PREFILL_GU128");
    if (!v || !v[0]) return DSV41_MOE_PREFILL_GU128_DEFAULT;
    if (std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "2") == 0) return 2;
    return 1;
}

bool gu128_enabled()
{
    return gu128_mode() != 0;
}

// Optional slab size override for gu_kernel_fp8_128 (0 = auto wave-aligned <= kSlabItemsFp8_128).
int gu128_slab_override()
{
    const char* v = std::getenv("DSV41_MOE_PREFILL_GU128_SLAB");
    if (!v || !v[0]) return 0;
    int val = std::atoi(v);
    if (val <= 0) return 0;
    return std::min(val, 32);
}

// Host-side per-layer K-bucket bitmask cache (bit 0: K=2, bit 1: K=3, bit 2: K=4).
// Populated explicitly at layer setup or passed per call; NEVER performs D2H sync during forward.
struct RmixMaskKey {
    int device;
    uintptr_t gu_ptr;
    uintptr_t dn_ptr;
    int n_exp;
    bool operator==(const RmixMaskKey& o) const
    {
        return device == o.device && gu_ptr == o.gu_ptr && dn_ptr == o.dn_ptr && n_exp == o.n_exp;
    }
};

struct RmixMaskKeyHash {
    size_t operator()(const RmixMaskKey& k) const noexcept
    {
        size_t h = std::hash<uintptr_t>{}(k.gu_ptr);
        h ^= std::hash<uintptr_t>{}(k.dn_ptr) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}((k.device << 16) ^ k.n_exp) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct RmixMasks {
    uint8_t gu_mask;
    uint8_t dn_mask;
};

std::mutex& rmix_mask_mutex()
{
    static std::mutex mtx;
    return mtx;
}

std::unordered_map<RmixMaskKey, RmixMasks, RmixMaskKeyHash>& rmix_mask_cache()
{
    static std::unordered_map<RmixMaskKey, RmixMasks, RmixMaskKeyHash> cache;
    return cache;
}

RmixMaskKey make_rmix_mask_key(const at::Tensor& k_gu_arr, const at::Tensor& k_d_arr)
{
    return RmixMaskKey{
        k_gu_arr.get_device(),
        reinterpret_cast<uintptr_t>(k_gu_arr.data_ptr()),
        reinterpret_cast<uintptr_t>(k_d_arr.data_ptr()),
        static_cast<int>(k_gu_arr.numel()),
    };
}

// Zero-D2H-sync resolution of non-empty K-bucket bitmasks for a mixed-K layer.
// Explicit masks (>= 0) take precedence; otherwise consult the host registry; default 0x7 (all 3 buckets).
RmixMasks resolve_rmix_k_masks(const at::Tensor& k_gu_arr, const at::Tensor& k_d_arr,
                               int64_t k_gu_mask, int64_t k_d_mask)
{
    if (k_gu_mask >= 0) TORCH_CHECK(k_gu_mask <= 7, "k_gu_mask must be in [0, 7]");
    if (k_d_mask >= 0) TORCH_CHECK(k_d_mask <= 7, "k_d_mask must be in [0, 7]");
    if (k_gu_mask >= 0 && k_d_mask >= 0) {
        return RmixMasks{static_cast<uint8_t>(k_gu_mask), static_cast<uint8_t>(k_d_mask)};
    }
    RmixMasks cached{7u, 7u};
    {
        std::lock_guard<std::mutex> lock(rmix_mask_mutex());
        auto& cache = rmix_mask_cache();
        auto it = cache.find(make_rmix_mask_key(k_gu_arr, k_d_arr));
        if (it != cache.end()) cached = it->second;
    }
    return RmixMasks{
        k_gu_mask >= 0 ? static_cast<uint8_t>(k_gu_mask) : cached.gu_mask,
        k_d_mask >= 0 ? static_cast<uint8_t>(k_d_mask) : cached.dn_mask,
    };
}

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

// Per-device L2-resident FP8 slab buffers for gu_kernel_fp8(_128): 20 MiB x_rot + 16 KiB per-row scales.
uint8_t* slab_xrot_fp8_buf(int device, int hidden, int min_rows = kSlabItemsFp8 * kMt1Fp8)
{
    static std::mutex mtx;
    static std::unordered_map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lock(mtx);
    const int64_t need = (int64_t) min_rows * 2 * hidden;
    auto it = cache.find(device);
    if (it == cache.end() || it->second.numel() < need) {
        auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device);
        cache[device] = at::empty({need}, opts);
    }
    return reinterpret_cast<uint8_t*>(cache[device].data_ptr());
}

float* slab_xscale_fp8_buf(int device, int min_rows = kSlabItemsFp8 * kMt1Fp8)
{
    static std::mutex mtx;
    static std::unordered_map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lock(mtx);
    const int64_t need = (int64_t) min_rows * 2;
    auto it = cache.find(device);
    if (it == cache.end() || it->second.numel() < need) {
        auto opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device);
        cache[device] = at::empty({need}, opts);
    }
    return cache[device].data_ptr<float>();
}

// Per-device L2-resident silu(gate) scratch for gu_kernel_fp8_128: [grid, 128, 128] fp16 (3.0 MiB for 96 CTAs).
half* slab_gate_tmp_fp8_buf(int device, int grid)
{
    static std::mutex mtx;
    static std::unordered_map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lock(mtx);
    const int64_t need = (int64_t) grid * kMt1Fp8_128 * 128;
    auto it = cache.find(device);
    if (it == cache.end() || it->second.numel() < need) {
        auto opts = at::TensorOptions().dtype(at::kHalf).device(at::kCUDA, device);
        cache[device] = at::empty({need}, opts);
    }
    return reinterpret_cast<half*>(cache[device].data_ptr());
}

// Per-device worklist scratch for hybrid gu64/gu128 dispatch (<=1 item/expert/bucket -> 3 * 1024 int4s = 48 KiB).
constexpr int kHybridItems64Stride = 1024;

int4* hybrid_items64_buf(int device)
{
    static std::mutex mtx;
    static std::unordered_map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(device);
    if (it == cache.end()) {
        auto opts = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device);
        cache[device] = at::empty({3 * kHybridItems64Stride * 4}, opts);
    }
    return reinterpret_cast<int4*>(cache[device].data_ptr());
}

int* hybrid_ctrl64_buf(int device)
{
    static std::mutex mtx;
    static std::unordered_map<int, at::Tensor> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache.find(device);
    if (it == cache.end()) {
        auto opts = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device);
        cache[device] = at::empty({12}, opts);
    }
    return cache[device].data_ptr<int>();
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
    int use_rv17 = rv17_enabled() ? 1 : 0;
    Tables tb_arg = tb;
    void* args[] = {&x, &hidden, &inter, &slots, &tb_arg, &tok, &items, &ctrl, &a2, &a2_scale, &limit, &x_rot, &x_scale, &use_rv17};
    check_cuda(cudaLaunchCooperativeKernel((const void*) kernel, dim3(grid), dim3(kThreads), args, smem, stream),
               "gu_kernel_fp8 cooperative launch");
}

template <int KG, bool BF16, bool A2_FP8>
void launch_gu_fp8_128(int device, cudaStream_t stream, const void* x, int hidden, int inter, int slots, const Tables& tb,
                       const int* tok, const int4* items, int* ctrl, void* a2, float* a2_scale, float limit)
{
    auto kernel = gu_kernel_fp8_128<KG, BF16, A2_FP8>;
    const int smem = gu_fp8_128_smem_bytes(KG);
    const int grid = persistent_grid(kernel, smem, device);
    int slab_items = gu128_slab_override();
    if (slab_items <= 0) {
        const int nt = std::max(1, inter >> 7);
        const int one_wave = std::max(1, grid / nt);
        slab_items = kSlabItemsFp8_128;  // 16 items = 20 MiB L2-resident x_rot; empirically +5.3% faster than 10 on GB10
    }
    const int min_rows = std::max(kSlabItemsFp8 * kMt1Fp8, slab_items * kMt1Fp8_128);
    uint8_t* x_rot = slab_xrot_fp8_buf(device, hidden, min_rows);
    float* x_scale = slab_xscale_fp8_buf(device, min_rows);
    half* gate_tmp = slab_gate_tmp_fp8_buf(device, grid);
    int use_rv17 = rv17_enabled() ? 1 : 0;
    Tables tb_arg = tb;
    void* args[] = {&x, &hidden, &inter, &slots, &tb_arg, &tok, &items, &ctrl, &a2, &a2_scale, &limit,
                    &x_rot, &x_scale, &gate_tmp, &use_rv17, &slab_items};
    check_cuda(cudaLaunchCooperativeKernel((const void*) kernel, dim3(grid), dim3(kThreads), args, smem, stream),
               "gu_kernel_fp8_128 cooperative launch");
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

    const int gmode = gu128_mode();
    int4* it64 = (gmode == 1) ? hybrid_items64_buf(device) : nullptr;
    int* ctrl64 = (gmode == 1) ? hybrid_ctrl64_buf(device) : nullptr;
    if (fp8_mode == 1) {
        if (gmode == 1)
            worklist_kernel_hybrid<kMt2Fp8><<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it64, it2, cptr, ctrl64);
        else if (gmode == 2)
            worklist_kernel_t<kMt1Fp8_128, kMt2Fp8><<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it2, cptr);
        else
            worklist_kernel_t<kMt1Fp8, kMt2Fp8><<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it2, cptr);
    } else {
        if (gmode == 1)
            worklist_kernel_hybrid<kMt2><<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it64, it2, cptr, ctrl64);
        else if (gmode == 2)
            worklist_kernel_t<kMt1Fp8_128, kMt2><<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it2, cptr);
        else
            worklist_kernel_t<kMt1Fp8, kMt2><<<1, 1024, 0, stream>>>(counts.data_ptr<int64_t>(), n_exp, it1, it2, cptr);
    }
    check_cuda(cudaPeekAtLastError(), "worklist launch");

    const bool bf16 = x.scalar_type() == at::kBFloat16;
    const void* xp = x.data_ptr();
    auto dispatch_gu = [&](auto k_tag, auto a2_fp8_tag) {
        constexpr int K = decltype(k_tag)::value;
        constexpr bool A2_FP8 = decltype(a2_fp8_tag)::value;
        if (gmode == 1) {
            if (bf16) {
                launch_gu_fp8_128<K, true, A2_FP8>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim);
                launch_gu_fp8<K, true, A2_FP8>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it64, ctrl64, a2p, a2s, lim);
            } else {
                launch_gu_fp8_128<K, false, A2_FP8>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim);
                launch_gu_fp8<K, false, A2_FP8>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it64, ctrl64, a2p, a2s, lim);
            }
        } else if (gmode == 2) {
            if (bf16) launch_gu_fp8_128<K, true, A2_FP8>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim);
            else launch_gu_fp8_128<K, false, A2_FP8>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim);
        } else {
            if (bf16) launch_gu_fp8<K, true, A2_FP8>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim);
            else launch_gu_fp8<K, false, A2_FP8>(device, stream, xp, hidden, inter, (int) slots, tb, tok, it1, cptr, a2p, a2s, lim);
        }
    };
    if (fp8_mode == 1) {
        switch (k_gu) {
            case 2: dispatch_gu(std::integral_constant<int, 2>{}, std::true_type{}); break;
            case 3: dispatch_gu(std::integral_constant<int, 3>{}, std::true_type{}); break;
            default: dispatch_gu(std::integral_constant<int, 4>{}, std::true_type{}); break;
        }
    } else {
        switch (k_gu) {
            case 2: dispatch_gu(std::integral_constant<int, 2>{}, std::false_type{}); break;
            case 3: dispatch_gu(std::integral_constant<int, 3>{}, std::false_type{}); break;
            default: dispatch_gu(std::integral_constant<int, 4>{}, std::false_type{}); break;
        }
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

// Register per-layer K-bucket bitmasks from host metadata (zero D2H sync).
void register_rmix_k_mask(at::Tensor k_gu_arr, at::Tensor k_d_arr, int64_t gu_mask, int64_t dn_mask)
{
    TC_CHECK_CUDA(k_gu_arr);
    TC_CHECK_CUDA(k_d_arr);
    TORCH_CHECK(k_gu_arr.device() == k_d_arr.device() && k_gu_arr.numel() == k_d_arr.numel(),
                "register_rmix_k_mask: k_gu_arr and k_d_arr must match device and length");
    TORCH_CHECK(gu_mask >= 0 && gu_mask <= 7 && dn_mask >= 0 && dn_mask <= 7,
                "register_rmix_k_mask: masks must be in [0, 7]");
    std::lock_guard<std::mutex> lock(rmix_mask_mutex());
    rmix_mask_cache()[make_rmix_mask_key(k_gu_arr, k_d_arr)] =
        RmixMasks{static_cast<uint8_t>(gu_mask), static_cast<uint8_t>(dn_mask)};
}

std::pair<int64_t, int64_t> register_rmix_k_mask_from_host(
    at::Tensor k_gu_arr, at::Tensor k_d_arr,
    const std::vector<int64_t>& k_gu_list, const std::vector<int64_t>& k_d_list)
{
    TORCH_CHECK(static_cast<int64_t>(k_gu_list.size()) == k_gu_arr.numel() &&
                static_cast<int64_t>(k_d_list.size()) == k_d_arr.numel(),
                "register_rmix_k_mask_from_host: host list lengths must match device K arrays");
    int64_t gu_mask = 0;
    int64_t dn_mask = 0;
    for (int64_t k : k_gu_list) {
        TORCH_CHECK(k >= 2 && k <= 4, "register_rmix_k_mask_from_host: K_gu must be in 2..4");
        gu_mask |= (1LL << (k - 2));
    }
    for (int64_t k : k_d_list) {
        TORCH_CHECK(k >= 2 && k <= 4, "register_rmix_k_mask_from_host: K_d must be in 2..4");
        dn_mask |= (1LL << (k - 2));
    }
    register_rmix_k_mask(k_gu_arr, k_d_arr, gu_mask, dn_mask);
    return {gu_mask, dn_mask};
}

void clear_rmix_k_masks()
{
    std::lock_guard<std::mutex> lock(rmix_mask_mutex());
    rmix_mask_cache().clear();
}

// Per-expert mixed-K FP8 prefill path using 3-way worklist_kernel_rmix + stock gu_kernel_fp8<K>/dn_kernel_fp8<K>.
void moe_prefill_tc_fp8_rmix(
    at::Tensor x, at::Tensor out, at::Tensor token_sorted, at::Tensor weight_sorted,
    at::Tensor counts, at::Tensor gate_t, at::Tensor gate_suh, at::Tensor gate_svh,
    at::Tensor up_t, at::Tensor up_suh, at::Tensor up_svh, at::Tensor down_t,
    at::Tensor down_suh, at::Tensor down_svh, at::Tensor k_gu_arr, at::Tensor k_d_arr,
    at::Tensor a2, at::Tensor a2_scale, at::Tensor items1, at::Tensor items2, at::Tensor ctrl,
    double limit, int64_t fp8_mode, int64_t k_gu_mask = -1, int64_t k_d_mask = -1)
{
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(fp8_mode == 1, "moe_prefill_tc_fp8_rmix: fp8_mode=1 only");
    const int device = x.get_device();
    const int hidden = (int) x.size(1);
    const int inter = (int) a2.size(1);
    const int n_exp = (int) counts.size(0) - 1;
    const int64_t slots = token_sorted.numel();
    TORCH_CHECK(n_exp >= 1 && n_exp <= 1024, "moe_prefill_tc_fp8_rmix: 1..1024 local experts");
    const int gmode = gu128_mode();
    const int gu_rows = (gmode != 0) ? kMt1Fp8_128 : kMt1Fp8;
    const int64_t stride1 = 4 * ((slots + gu_rows - 1) / gu_rows + n_exp);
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
    int4* it64 = (gmode == 1) ? hybrid_items64_buf(device) : nullptr;
    int* ctrl64 = (gmode == 1) ? hybrid_ctrl64_buf(device) : nullptr;
    if (gmode == 1) {
        worklist_kernel_rmix_hybrid<kMt2Fp8><<<1, 1024, 0, stream>>>(
            counts.data_ptr<int64_t>(), k_gu_arr.data_ptr<uint8_t>(), k_d_arr.data_ptr<uint8_t>(), n_exp,
            it1, it1 + (stride1 / 4), it1 + 2 * (stride1 / 4),
            it64, it64 + kHybridItems64Stride, it64 + 2 * kHybridItems64Stride,
            it2, it2 + (stride2 / 4), it2 + 2 * (stride2 / 4), cptr, ctrl64);
    } else if (gmode == 2) {
        dsv41_tc_rmix::worklist_kernel_rmix<kMt2Fp8, kMt1Fp8_128><<<1, 1024, 0, stream>>>(
            counts.data_ptr<int64_t>(), k_gu_arr.data_ptr<uint8_t>(), k_d_arr.data_ptr<uint8_t>(), n_exp,
            it1, it1 + (stride1 / 4), it1 + 2 * (stride1 / 4),
            it2, it2 + (stride2 / 4), it2 + 2 * (stride2 / 4), cptr);
    } else {
        dsv41_tc_rmix::worklist_kernel_rmix<kMt2Fp8, kMt1Fp8><<<1, 1024, 0, stream>>>(
            counts.data_ptr<int64_t>(), k_gu_arr.data_ptr<uint8_t>(), k_d_arr.data_ptr<uint8_t>(), n_exp,
            it1, it1 + (stride1 / 4), it1 + 2 * (stride1 / 4),
            it2, it2 + (stride2 / 4), it2 + 2 * (stride2 / 4), cptr);
    }
    check_cuda(cudaPeekAtLastError(), "worklist_rmix launch");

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

    const RmixMasks masks = resolve_rmix_k_masks(k_gu_arr, k_d_arr, k_gu_mask, k_d_mask);

    auto run_gu = [&](auto k_tag, int b) {
        constexpr int K = decltype(k_tag)::value;
        int4* ib128 = it1 + b * (stride1 / 4);
        int* cb128 = cptr + b * 4;
        if (gmode == 1) {
            int4* ib64 = it64 + b * kHybridItems64Stride;
            int* cb64 = ctrl64 + b * 4;
            if (bf16) {
                launch_gu_fp8_128<K, true, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib128, cb128, a2p, a2s, lim);
                launch_gu_fp8<K, true, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib64, cb64, a2p, a2s, lim);
            } else {
                launch_gu_fp8_128<K, false, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib128, cb128, a2p, a2s, lim);
                launch_gu_fp8<K, false, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib64, cb64, a2p, a2s, lim);
            }
        } else if (gmode == 2) {
            if (bf16) launch_gu_fp8_128<K, true, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib128, cb128, a2p, a2s, lim);
            else launch_gu_fp8_128<K, false, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib128, cb128, a2p, a2s, lim);
        } else {
            if (bf16) launch_gu_fp8<K, true, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib128, cb128, a2p, a2s, lim);
            else launch_gu_fp8<K, false, true>(device, stream, xp, hidden, inter, (int) slots, tb, tok, ib128, cb128, a2p, a2s, lim);
        }
    };
    if (masks.gu_mask & 1u) run_gu(std::integral_constant<int, 2>{}, 0);
    if (masks.gu_mask & 2u) run_gu(std::integral_constant<int, 3>{}, 1);
    if (masks.gu_mask & 4u) run_gu(std::integral_constant<int, 4>{}, 2);
    check_cuda(cudaPeekAtLastError(), "gu_fp8_rmix launch");

    auto run_dn = [&](auto k_tag, int b) {
        constexpr int K = decltype(k_tag)::value;
        int4* ib = it2 + b * (stride2 / 4);
        int* cb = cptr + b * 4;
        if (bf16_out) launch_dn_fp8<K, true>(device, stream, hidden, inter, (int) slots, tb, tok, wp, ib, cb, a2u, a2s, op);
        else launch_dn_fp8<K, false>(device, stream, hidden, inter, (int) slots, tb, tok, wp, ib, cb, a2u, a2s, op);
    };
    if (masks.dn_mask & 1u) run_dn(std::integral_constant<int, 2>{}, 0);
    if (masks.dn_mask & 2u) run_dn(std::integral_constant<int, 3>{}, 1);
    if (masks.dn_mask & 4u) run_dn(std::integral_constant<int, 4>{}, 2);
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
    double limit, int64_t fp8_mode, bool fixed, at::Tensor reduced,
    int64_t k_gu_mask = -1, int64_t k_d_mask = -1)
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
    const int gmode = gu128_mode();
    const int gu_rows = (gmode != 0) ? kMt1Fp8_128 : kMt1Fp8;
    const int dn_rows = half_dn ? kMt2 : kMt2Fp8;
    const int64_t stride1 = (n + gu_rows - 1) / gu_rows + n_exp;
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
    int4* it64 = (gmode == 1) ? hybrid_items64_buf(device) : nullptr;
    int* ctrl64 = (gmode == 1) ? hybrid_ctrl64_buf(device) : nullptr;
    auto schedule_hybrid = [&](auto dn_tag) {
        constexpr int DN = decltype(dn_tag)::value;
        worklist_kernel_rmix_hybrid<DN><<<1, 1024, 0, stream>>>(
            cnt, k_gu_arr.data_ptr<uint8_t>(), k_d_arr.data_ptr<uint8_t>(), n_exp,
            it1, it1 + stride1, it1 + 2 * stride1,
            it64, it64 + kHybridItems64Stride, it64 + 2 * kHybridItems64Stride,
            it2, it2 + stride2, it2 + 2 * stride2, cptr, ctrl64);
    };
    auto schedule = [&](auto dn_tag, auto gu_tag) {
        constexpr int DN = decltype(dn_tag)::value;
        constexpr int GU = decltype(gu_tag)::value;
        dsv41_tc_rmix::worklist_kernel_rmix<DN, GU><<<1, 1024, 0, stream>>>(
            cnt, k_gu_arr.data_ptr<uint8_t>(), k_d_arr.data_ptr<uint8_t>(), n_exp,
            it1, it1 + stride1, it1 + 2 * stride1, it2, it2 + stride2, it2 + 2 * stride2, cptr);
    };
    if (half_dn) {
        if (gmode == 1) schedule_hybrid(std::integral_constant<int, kMt2>{});
        else if (gmode == 2) schedule(std::integral_constant<int, kMt2>{}, std::integral_constant<int, kMt1Fp8_128>{});
        else schedule(std::integral_constant<int, kMt2>{}, std::integral_constant<int, kMt1Fp8>{});
    } else {
        if (gmode == 1) schedule_hybrid(std::integral_constant<int, kMt2Fp8>{});
        else if (gmode == 2) schedule(std::integral_constant<int, kMt2Fp8>{}, std::integral_constant<int, kMt1Fp8_128>{});
        else schedule(std::integral_constant<int, kMt2Fp8>{}, std::integral_constant<int, kMt1Fp8>{});
    }
    check_cuda(cudaPeekAtLastError(), "worklist_rmix split launch");

    const RmixMasks masks = resolve_rmix_k_masks(k_gu_arr, k_d_arr, k_gu_mask, k_d_mask);

    auto run_gu_64 = [&](auto k_tag, int4* ib, int* cb) {
        constexpr int K = decltype(k_tag)::value;
        if (half_dn) {
            if (bf16) launch_gu_fp8<K, true, false>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
            else launch_gu_fp8<K, false, false>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
        } else {
            if (bf16) launch_gu_fp8<K, true, true>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
            else launch_gu_fp8<K, false, true>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
        }
    };
    auto run_gu_128 = [&](auto k_tag, int4* ib, int* cb) {
        constexpr int K = decltype(k_tag)::value;
        if (half_dn) {
            if (bf16) launch_gu_fp8_128<K, true, false>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
            else launch_gu_fp8_128<K, false, false>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
        } else {
            if (bf16) launch_gu_fp8_128<K, true, true>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
            else launch_gu_fp8_128<K, false, true>(device, stream, xp, hidden, inter, slots, tb, tok, ib, cb, a2p, a2s, lim);
        }
    };
    auto run_gu = [&](auto k_tag) {
        constexpr int K = decltype(k_tag)::value;
        const int b = K - 2;
        if (gmode == 1) {
            run_gu_128(k_tag, it1 + b * stride1, cptr + b * 4);
            run_gu_64(k_tag, it64 + b * kHybridItems64Stride, ctrl64 + b * 4);
        } else if (gmode == 2) {
            run_gu_128(k_tag, it1 + b * stride1, cptr + b * 4);
        } else {
            run_gu_64(k_tag, it1 + b * stride1, cptr + b * 4);
        }
    };
    if (masks.gu_mask & 1u) run_gu(std::integral_constant<int, 2>{});
    if (masks.gu_mask & 2u) run_gu(std::integral_constant<int, 3>{});
    if (masks.gu_mask & 4u) run_gu(std::integral_constant<int, 4>{});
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
        if (masks.dn_mask & 1u) run_dn(std::integral_constant<int, 2>{}, slot_tag, first);
        if (masks.dn_mask & 2u) run_dn(std::integral_constant<int, 3>{}, slot_tag, first);
        if (masks.dn_mask & 4u) run_dn(std::integral_constant<int, 4>{}, slot_tag, first);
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
    namespace py = pybind11;
    m.def("moe_prefill_tc", &moe_prefill_tc,
          "routed-expert MoE prefill, EXL3 MCG decoded once per (expert, row chunk), mma.sync fp32 accumulate");
    m.def("moe_prefill_tc_fp8", &moe_prefill_tc_fp8,
          "routed-expert MoE prefill on sm_121a FP8 E4M3 m16n8k32 tensor cores (fp8_mode=1 gu+dn, 2 gu-only)");
    m.def("moe_prefill_tc_fp8_rmix", &moe_prefill_tc_fp8_rmix,
          "per-expert mixed-K routed-expert MoE prefill on sm_121a FP8 E4M3 tensor cores",
          py::arg("x"), py::arg("out"), py::arg("token_sorted"), py::arg("weight_sorted"),
          py::arg("counts"), py::arg("gate_t"), py::arg("gate_suh"), py::arg("gate_svh"),
          py::arg("up_t"), py::arg("up_suh"), py::arg("up_svh"), py::arg("down_t"),
          py::arg("down_suh"), py::arg("down_svh"), py::arg("k_gu_arr"), py::arg("k_d_arr"),
          py::arg("a2"), py::arg("a2_scale"), py::arg("items1"), py::arg("items2"), py::arg("ctrl"),
          py::arg("limit"), py::arg("fp8_mode"),
          py::arg("k_gu_mask") = -1, py::arg("k_d_mask") = -1);
    m.def("moe_prefill_tc_rmix_split", &moe_prefill_tc_rmix_split,
          "three-bucket mixed-K prefill with separate GU input and DN output row indices");
    m.def("moe_prefill_tc_rmix_stripes", &moe_prefill_tc_rmix_stripes,
          "one mixed-K GU pass and two DN output stripes into an FP32 result",
          py::arg("x"), py::arg("out"), py::arg("token_sorted"), py::arg("slot_sorted"),
          py::arg("weight_sorted"), py::arg("counts"), py::arg("gate_t"), py::arg("gate_suh"), py::arg("gate_svh"),
          py::arg("up_t"), py::arg("up_suh"), py::arg("up_svh"), py::arg("down_t"),
          py::arg("down_suh"), py::arg("down_svh"), py::arg("k_gu_arr"), py::arg("k_d_arr"),
          py::arg("a2"), py::arg("a2_scale"), py::arg("items1"), py::arg("items2"), py::arg("ctrl"),
          py::arg("limit"), py::arg("fp8_mode"), py::arg("fixed"), py::arg("reduced"),
          py::arg("k_gu_mask") = -1, py::arg("k_d_mask") = -1);
    m.def("register_rmix_k_mask", &register_rmix_k_mask,
          "register host K-bucket bitmasks for a mixed-K layer without D2H sync");
    m.def("register_rmix_k_mask_from_host", &register_rmix_k_mask_from_host,
          "compute and register host K-bucket bitmasks from CPU expert K lists without D2H sync");
    m.def("clear_rmix_k_masks", &clear_rmix_k_masks,
          "clear registered mixed-K layer bitmasks");
    m.def("rv17_enabled", &rv17_enabled,
          "return whether DSV41_MOE_PREFILL_RV17 register rotation is active");
    m.def("gu128_enabled", &gu128_enabled,
          "return whether DSV41_MOE_PREFILL_GU128 is non-zero (1=hybrid, 2=pure gu128)");
    m.def("gu128_mode", &gu128_mode,
          "return DSV41_MOE_PREFILL_GU128 mode (0=pure gu64, 1=hybrid gu64+gu128, 2=pure gu128)");
    m.attr("ABI") = 1;
    m.attr("MT1") = kMt1;
    m.attr("MT1_FP8_128") = kMt1Fp8_128;
    m.attr("MT2") = kMt2;
}
