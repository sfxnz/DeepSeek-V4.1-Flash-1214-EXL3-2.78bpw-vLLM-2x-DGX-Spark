# SPDX-License-Identifier: MIT
"""In-CUDA-graph Engram AIO overlap controller for DeepSeek-V4.1-1214.

Adapted from sfxnz/Qwen4-35B-A3B-FP8-vLLM-1x-DGX-Spark (kernels/ple_aio_offload.py, MIT).
DeepSeek-V4.1 has 2 Engram tables (Layer 1 and Layer 14) indexed by the same input tokens.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

ENV_ENGRAM_CG_OVERLAP = "DSV41_ENGRAM_CG_OVERLAP"
MAX_CG_TOKENS = 32  # Covers target FULL CUDA graphs (M <= 24..32)


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_ENGRAM_CG_OVERLAP, "0") or "0") == "1"


@dataclass
class MappedEngramSlot:
    """Layout of a cudaHostAllocMapped buffer for one Engram table."""
    flag_offset: int
    data_offset: int
    total_bytes: int

    @classmethod
    def create(cls, max_tokens: int, row_bytes: int) -> "MappedEngramSlot":
        # 64-byte aligned flag followed by 16-byte aligned BF16 row buffer
        flag_offset = 0
        data_offset = 64
        total_bytes = data_offset + max_tokens * row_bytes
        return cls(flag_offset=flag_offset, data_offset=data_offset, total_bytes=total_bytes)


def host_publish_flag_release(flag_addr: int, value: int = 1) -> None:
    """Publish completion from CPU AIO thread (paired with ld.acquire.sys on GPU)."""
    # On x86/ARM64 Linux, ctypes c_int32 store after pthread/AIO fence; in C extension
    # this is __atomic_store_n((int32_t*)flag_addr, value, __ATOMIC_RELEASE).
    ctypes.c_int32.from_address(flag_addr).value = value
