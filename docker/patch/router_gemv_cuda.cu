// SPDX-License-Identifier: MIT
//
// Blackwell sm_121a / Ampere+ BF16 x BF16 -> FP32 small-M router GEMV kernel.
//
// Computes Y[M, N] = X[M, K] @ W[N, K]^T where:
//   X: BF16 [M, K], contiguous, 16-byte aligned, 1 <= M <= 24
//   W: BF16 [N, K], contiguous, 16-byte aligned, N >= 1, K >= 8, K % 8 == 0
//   Y: FP32 [M, N], contiguous
//
// Design:
// - Single launch with zero global split-K scratch buffers and 100% deterministic
//   FP32 accumulation order (CUDA-graph capture safe).
// - 2-stage cp.async.cg ping-pong ring stages X in shared memory (K_TILE = 512
//   or 1024 BF16 elements = 64 or 128 uint4 vectors per row, <= 48 KiB static
//   shared memory per CTA, zero bank conflicts on 16-byte LDS.128).
// - W is streamed via 16-byte coalesced ld.global.cs.v4.u32 (evict-first so W
//   streaming does not thrash X in L2), with 2x W prefetch on 1-warp-per-row
//   configs for full LPDDR5X memory-level parallelism on GB10 (48 SMs).
// - Register accumulators templated on M_MAX in {1, 2, 4, 6, 8, 12, 16, 24}
//   keep all accumulators in registers with zero spills.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace dsv41_router_gemv {

constexpr int kMaxM = 24;

// Kernel layout configs:
//   0: Auto-select by (N, M) for GB10 (48 SMs)
//   1: R4_W1 (4 rows/CTA, 1 warp/row, 4 warps/CTA, TILE_VECS=64)
//   2: R8_W1 (8 rows/CTA, 1 warp/row, 8 warps/CTA, TILE_VECS=64)
//   3: R2_W2 (2 rows/CTA, 2 warps/row, 4 warps/CTA, TILE_VECS=64)
//   4: R1_W4 (1 row/CTA,  4 warps/row, 4 warps/CTA, TILE_VECS=128, M <= 8)
constexpr int kCfgAuto = 0;
constexpr int kCfgR4W1 = 1;
constexpr int kCfgR8W1 = 2;
constexpr int kCfgR2W2 = 3;
constexpr int kCfgR1W4 = 4;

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

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

// Exact IEEE-754 BF16x2 -> FP32x2 conversion: low 16b is elem 0, high 16b is elem 1.
__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t raw) {
  return make_float2(__uint_as_float(raw << 16), __uint_as_float(raw & 0xffff0000u));
}

__device__ __forceinline__ void unpack_bf16x8(const uint4 v, float (&out)[8]) {
  const float2 f0 = bf16x2_to_f32x2(v.x);
  const float2 f1 = bf16x2_to_f32x2(v.y);
  const float2 f2 = bf16x2_to_f32x2(v.z);
  const float2 f3 = bf16x2_to_f32x2(v.w);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
  out[4] = f2.x;
  out[5] = f2.y;
  out[6] = f3.x;
  out[7] = f3.y;
}

template <int M_MAX, int ROWS_PER_CTA, int WARPS_PER_ROW>
__global__ __launch_bounds__(ROWS_PER_CTA* WARPS_PER_ROW * 32, 2) void router_gemv_bf16_f32_kernel(
    const uint4* __restrict__ x_u4, const uint4* __restrict__ w_u4, float* __restrict__ y, int M, int N, int k_vecs) {
  constexpr int kNumWarps = ROWS_PER_CTA * WARPS_PER_ROW;
  constexpr int kNumThreads = kNumWarps * 32;
  constexpr int kTileVecs = (WARPS_PER_ROW == 4) ? 128 : 64;
  constexpr int kStepsPerTile = kTileVecs / (WARPS_PER_ROW * 32);
  constexpr bool kDualAcc = (M_MAX <= 4);

  static_assert(kStepsPerTile == 1 || kStepsPerTile == 2, "unsupported steps per tile");
  static_assert((kTileVecs & (kTileVecs - 1)) == 0, "kTileVecs must be power of two");

  union Smem {
    uint4 x[2][M_MAX][kTileVecs];
    float reduce[ROWS_PER_CTA][WARPS_PER_ROW][M_MAX];
  };
  static_assert(sizeof(Smem) <= 49152, "static shared memory exceeds 48 KiB");
  __shared__ Smem smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row_in_cta = warp_id / WARPS_PER_ROW;
  const int sub_warp = warp_id % WARPS_PER_ROW;
  const int row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + row_in_cta;
  const bool row_valid = (row < N);
  const uint4* w_row = row_valid ? (w_u4 + static_cast<int64_t>(row) * k_vecs) : nullptr;

  float acc0[M_MAX];
  float acc1[kDualAcc ? M_MAX : 1];
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) {
    acc0[m] = 0.0f;
    if constexpr (kDualAcc) {
      acc1[m] = 0.0f;
    }
  }

  auto load_x_tile = [&](int stage, int k_vec_base) {
    const int total_vecs = M * kTileVecs;
    const bool full_tile = (k_vec_base + kTileVecs <= k_vecs);
    if (full_tile) {
      for (int idx = tid; idx < total_vecs; idx += kNumThreads) {
        const int m = idx / kTileVecs;
        const int v = idx & (kTileVecs - 1);
        cp_async16(smem_u32(&smem.x[stage][m][v]), x_u4 + static_cast<int64_t>(m) * k_vecs + (k_vec_base + v));
      }
    } else {
      for (int idx = tid; idx < total_vecs; idx += kNumThreads) {
        const int m = idx / kTileVecs;
        const int v = idx & (kTileVecs - 1);
        const int kv = k_vec_base + v;
        if (kv < k_vecs) {
          cp_async16(smem_u32(&smem.x[stage][m][v]), x_u4 + static_cast<int64_t>(m) * k_vecs + kv);
        } else {
          smem.x[stage][m][v] = make_uint4(0, 0, 0, 0);
        }
      }
    }
  };

  auto fma_step = [&](const uint4 wv, int stage, int vec_idx) {
    float wf[8];
    unpack_bf16x8(wv, wf);
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        const uint4 xv = smem.x[stage][m][vec_idx];
        float xf[8];
        unpack_bf16x8(xv, xf);
        if constexpr (kDualAcc) {
          acc0[m] = fmaf(wf[0], xf[0], acc0[m]);
          acc1[m] = fmaf(wf[1], xf[1], acc1[m]);
          acc0[m] = fmaf(wf[2], xf[2], acc0[m]);
          acc1[m] = fmaf(wf[3], xf[3], acc1[m]);
          acc0[m] = fmaf(wf[4], xf[4], acc0[m]);
          acc1[m] = fmaf(wf[5], xf[5], acc1[m]);
          acc0[m] = fmaf(wf[6], xf[6], acc0[m]);
          acc1[m] = fmaf(wf[7], xf[7], acc1[m]);
        } else {
          acc0[m] = fmaf(wf[0], xf[0], acc0[m]);
          acc0[m] = fmaf(wf[1], xf[1], acc0[m]);
          acc0[m] = fmaf(wf[2], xf[2], acc0[m]);
          acc0[m] = fmaf(wf[3], xf[3], acc0[m]);
          acc0[m] = fmaf(wf[4], xf[4], acc0[m]);
          acc0[m] = fmaf(wf[5], xf[5], acc0[m]);
          acc0[m] = fmaf(wf[6], xf[6], acc0[m]);
          acc0[m] = fmaf(wf[7], xf[7], acc0[m]);
        }
      }
    }
  };

  const int num_tiles = (k_vecs + kTileVecs - 1) / kTileVecs;

  // Prologue: load tile 0 into stage 0.
  load_x_tile(0, 0);
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  for (int t = 0; t < num_tiles; ++t) {
    const int cur_stage = t & 1;
    const int next_stage = cur_stage ^ 1;
    const int cur_k_vec_base = t * kTileVecs;
    const bool has_next = (t + 1 < num_tiles);

    if (has_next) {
      load_x_tile(next_stage, (t + 1) * kTileVecs);
      cp_async_commit();
    }

    if (row_valid) {
      const bool full_tile = (cur_k_vec_base + kTileVecs <= k_vecs);
      if constexpr (kStepsPerTile == 2) {
        if (full_tile) {
          // Issue both 512 B warp loads before FMAs to overlap LPDDR5X latency.
          const uint4 w0 = ld_global_cs_u4(w_row + cur_k_vec_base + lane);
          const uint4 w1 = ld_global_cs_u4(w_row + cur_k_vec_base + 32 + lane);
          fma_step(w0, cur_stage, lane);
          fma_step(w1, cur_stage, 32 + lane);
        } else {
          const int kv0 = cur_k_vec_base + lane;
          const int kv1 = cur_k_vec_base + 32 + lane;
          const uint4 w0 = (kv0 < k_vecs) ? ld_global_cs_u4(w_row + kv0) : make_uint4(0, 0, 0, 0);
          const uint4 w1 = (kv1 < k_vecs) ? ld_global_cs_u4(w_row + kv1) : make_uint4(0, 0, 0, 0);
          fma_step(w0, cur_stage, lane);
          fma_step(w1, cur_stage, 32 + lane);
        }
      } else {
        const int vec_idx = sub_warp * 32 + lane;
        const int kv = cur_k_vec_base + vec_idx;
        const uint4 w0 = (full_tile || kv < k_vecs) ? ld_global_cs_u4(w_row + kv) : make_uint4(0, 0, 0, 0);
        fma_step(w0, cur_stage, vec_idx);
      }
    }

    if (has_next) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Merge dual accumulators and warp-reduce across 32 lanes.
  if (row_valid) {
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        float v = acc0[m];
        if constexpr (kDualAcc) {
          v += acc1[m];
        }
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        acc0[m] = v;
      }
    }
  }

  if constexpr (WARPS_PER_ROW == 1) {
    if (row_valid && lane == 0) {
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
          y[static_cast<int64_t>(m) * N + row] = acc0[m];
        }
      }
    }
  } else {
    // Wait until every warp has finished reading smem.x before reusing the union.
    __syncthreads();
    if (row_valid && lane == 0) {
#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
          smem.reduce[row_in_cta][sub_warp][m] = acc0[m];
        }
      }
    }
    __syncthreads();
    if (row_valid && sub_warp == 0 && lane < M) {
      float sum = smem.reduce[row_in_cta][0][lane];
#pragma unroll
      for (int sw = 1; sw < WARPS_PER_ROW; ++sw) {
        sum += smem.reduce[row_in_cta][sw][lane];
      }
      y[static_cast<int64_t>(lane) * N + row] = sum;
    }
  }
}

template <int ROWS_PER_CTA, int WARPS_PER_ROW>
void launch_for_m(const uint4* x_u4, const uint4* w_u4, float* y, int M, int N, int k_vecs, cudaStream_t stream) {
  constexpr int kThreads = ROWS_PER_CTA * WARPS_PER_ROW * 32;
  const dim3 grid((N + ROWS_PER_CTA - 1) / ROWS_PER_CTA);
  const dim3 block(kThreads);

  if (M == 1) {
    router_gemv_bf16_f32_kernel<1, ROWS_PER_CTA, WARPS_PER_ROW><<<grid, block, 0, stream>>>(x_u4, w_u4, y, M, N, k_vecs);
  } else if (M == 2) {
    router_gemv_bf16_f32_kernel<2, ROWS_PER_CTA, WARPS_PER_ROW><<<grid, block, 0, stream>>>(x_u4, w_u4, y, M, N, k_vecs);
  } else if (M <= 4) {
    router_gemv_bf16_f32_kernel<4, ROWS_PER_CTA, WARPS_PER_ROW><<<grid, block, 0, stream>>>(x_u4, w_u4, y, M, N, k_vecs);
  } else if (M <= 6) {
    router_gemv_bf16_f32_kernel<6, ROWS_PER_CTA, WARPS_PER_ROW><<<grid, block, 0, stream>>>(x_u4, w_u4, y, M, N, k_vecs);
  } else if (M <= 8) {
    router_gemv_bf16_f32_kernel<8, ROWS_PER_CTA, WARPS_PER_ROW><<<grid, block, 0, stream>>>(x_u4, w_u4, y, M, N, k_vecs);
  } else if constexpr (WARPS_PER_ROW < 4) {
    if (M <= 12) {
      router_gemv_bf16_f32_kernel<12, ROWS_PER_CTA, WARPS_PER_ROW>
          <<<grid, block, 0, stream>>>(x_u4, w_u4, y, M, N, k_vecs);
    } else if (M <= 16) {
      router_gemv_bf16_f32_kernel<16, ROWS_PER_CTA, WARPS_PER_ROW>
          <<<grid, block, 0, stream>>>(x_u4, w_u4, y, M, N, k_vecs);
    } else {
      router_gemv_bf16_f32_kernel<24, ROWS_PER_CTA, WARPS_PER_ROW>
          <<<grid, block, 0, stream>>>(x_u4, w_u4, y, M, N, k_vecs);
    }
  } else {
    TORCH_CHECK(false, "router_gemv_bf16_f32: config R1_W4 only supports M <= 8, got M=", M);
  }
}

int select_config(int M, int N) {
  if (N <= 192) {
    return (M <= 8) ? kCfgR1W4 : kCfgR2W2;
  }
  if (N <= 640) {
    return kCfgR4W1;
  }
  return kCfgR8W1;
}

void router_gemv_bf16_f32(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t config) {
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && y.dim() == 2, "x, w, y must be 2D");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16, "x and w must be bfloat16");
  TORCH_CHECK(y.dtype() == torch::kFloat32, "y must be float32");
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && y.is_cuda(), "x, w, y must be CUDA tensors");
  TORCH_CHECK(x.device() == w.device() && x.device() == y.device(), "x, w, y must be on the same device");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous(), "x, w, y must be contiguous");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = w.size(0);
  TORCH_CHECK(w.size(1) == K, "K mismatch: x has ", K, ", w has ", w.size(1));
  TORCH_CHECK(y.size(0) == M && y.size(1) == N, "y shape mismatch: expected (", M, ", ", N, ")");
  TORCH_CHECK(M >= 1 && M <= kMaxM, "M must be in [1, ", kMaxM, "], got ", M);
  TORCH_CHECK(N >= 1, "N must be >= 1, got ", N);
  TORCH_CHECK(K >= 8 && (K % 8) == 0, "K must be a positive multiple of 8, got ", K);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) == 0, "x must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w.data_ptr()) % 16) == 0, "w must be 16-byte aligned");

  const int cfg = (config == kCfgAuto) ? select_config(static_cast<int>(M), static_cast<int>(N))
                                       : static_cast<int>(config);
  const int k_vecs = static_cast<int>(K / 8);

  c10::cuda::CUDAGuard device_guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
  const auto* x_u4 = reinterpret_cast<const uint4*>(x.data_ptr());
  const auto* w_u4 = reinterpret_cast<const uint4*>(w.data_ptr());
  auto* y_ptr = y.data_ptr<float>();

  switch (cfg) {
    case kCfgR4W1:
      launch_for_m<4, 1>(x_u4, w_u4, y_ptr, static_cast<int>(M), static_cast<int>(N), k_vecs, stream);
      break;
    case kCfgR8W1:
      launch_for_m<8, 1>(x_u4, w_u4, y_ptr, static_cast<int>(M), static_cast<int>(N), k_vecs, stream);
      break;
    case kCfgR2W2:
      launch_for_m<2, 2>(x_u4, w_u4, y_ptr, static_cast<int>(M), static_cast<int>(N), k_vecs, stream);
      break;
    case kCfgR1W4:
      launch_for_m<1, 4>(x_u4, w_u4, y_ptr, static_cast<int>(M), static_cast<int>(N), k_vecs, stream);
      break;
    default:
      TORCH_CHECK(false, "router_gemv_bf16_f32: unknown config ", cfg);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace dsv41_router_gemv

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("ABI") = 1;
  m.attr("MAX_M") = dsv41_router_gemv::kMaxM;
  m.attr("CFG_AUTO") = dsv41_router_gemv::kCfgAuto;
  m.attr("CFG_R4_W1") = dsv41_router_gemv::kCfgR4W1;
  m.attr("CFG_R8_W1") = dsv41_router_gemv::kCfgR8W1;
  m.attr("CFG_R2_W2") = dsv41_router_gemv::kCfgR2W2;
  m.attr("CFG_R1_W4") = dsv41_router_gemv::kCfgR1W4;
  m.def("router_gemv_bf16_f32", &dsv41_router_gemv::router_gemv_bf16_f32,
        "BF16 x BF16 -> FP32 small-M router GEMV (zero split-K global buffers)",
        py::arg("x"), py::arg("w"), py::arg("y"), py::arg("config") = 0);
}
