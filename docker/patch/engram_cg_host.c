/* SPDX-License-Identifier: MIT
 * Host-side release/acquire helpers for the in-CUDA-graph Engram overlap.
 *
 * The background gather threads write the mapped host rows, then publish the
 * per-table flag with a release store. The GPU wait-copy kernel
 * (engram_cg_wait.cu) reads that flag with ld.acquire.sys.global.s32. On
 * aarch64 a plain ctypes store has no release ordering, so this helper supplies
 * the barrier. The matching acquire load is only used by offline self-tests.
 *
 * Built at first use by engram_cg_overlap.py with gcc (gcc is in the image).
 */
#include <stdint.h>

#define ENG_CG_HOST_ABI 1

int eng_cg_host_abi_version(void) { return ENG_CG_HOST_ABI; }

void eng_cg_publish(volatile int32_t *flag, int32_t value) {
    __atomic_store_n(flag, value, __ATOMIC_RELEASE);
}

int32_t eng_cg_load(const volatile int32_t *flag) {
    return __atomic_load_n(flag, __ATOMIC_ACQUIRE);
}
