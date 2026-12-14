# SPDX-License-Identifier: MIT
"""Rank-aware UMA & TTFT serve flag helpers for DeepSeek-V4.1-1214."""

from __future__ import annotations

import os


def rank_uma_and_ttft_args(rank: int, env=None) -> list[str]:
    """Return rank-aware vLLM flags:
    - rank != 0: --mm-processor-cache-gb 0 (+256 MiB UMA on spark2 under vision_rank0_only).
    - DSV41_ASYNC_SCHEDULING=0: --no-async-scheduling for short-prompt TTFT A/B.
    """
    env = os.environ if env is None else env
    args: list[str] = []
    if rank != 0:
        args.extend(["--mm-processor-cache-gb", "0"])
    if (env.get("DSV41_ASYNC_SCHEDULING", "1") or "1") == "0":
        args.append("--no-async-scheduling")
    return args
