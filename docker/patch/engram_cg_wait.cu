// SPDX-License-Identifier: MIT
// In-CUDA-graph Engram AIO overlap wait-and-copy kernel for DeepSeek-V4.1-1214.
// Adapted from sfxnz/Qwen4-35B-A3B-FP8-vLLM-1x-DGX-Spark (kernels/mxfp8_fusion_sm121.cu, MIT).
//
// Background AIO thread gathers Engram table rows into cudaHostAllocMapped staging buffer
// while Embed + Layer 0 execute on GPU, then publishes completion via __ATOMIC_RELEASE.
// Inside the FULL CUDA graph, this kernel spins on ld.acquire.sys.global.s32 and copies
// the staged BF16 embedding rows into the destination CUDA tensor with zero host sync.

#include <cuda_runtime.h>
#include <stdint.h>

extern "C" __global__ void engram_wait_copy_kernel(
    const volatile int32_t* __restrict__ dev_flag,
    const uint8_t* __restrict__ src_mapped,
    uint8_t* __restrict__ dst_cuda,
    int64_t nbytes
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t v = 0;
        while (true) {
            asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(dev_flag) : "memory");
            if (v != 0) break;
            __nanosleep(100);
        }
    }
    __syncthreads();
    if (nbytes > 0 && src_mapped && dst_cuda) {
        const int64_t vec = nbytes >> 4;
        const uint4* sv = reinterpret_cast<const uint4*>(src_mapped);
        uint4* dv = reinterpret_cast<uint4*>(dst_cuda);
        for (int64_t i = threadIdx.x; i < vec; i += blockDim.x) {
            dv[i] = sv[i];
        }
        for (int64_t i = (vec << 4) + threadIdx.x; i < nbytes; i += blockDim.x) {
            dst_cuda[i] = src_mapped[i];
        }
    }
}
