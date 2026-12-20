# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preserve ratio-2 compressor state across wide speculative rollbacks.

Adapted from https://github.com/vllm-project/vllm at 179dd0fa9,
models/deepseek_v4_1/{compressor.py,common/ops/fused_compress_quant_cache.py}.

A verify step can write anchor p and k proposals, then advance just one
position. At even p the next request program needs the original state at
p. An eight-row ring storing every row loses it to p+8 when k >= 8.

Only even rows start a pair. Odd rows always close it and never carry
state across calls. Store each even p at (p // 2) % capacity. The request
program already reads the previous open group and synchronizes its lanes
before saving the tail. That permits ceil((k + 1) / 2) slots, including an
odd start with a wrap. As in the pinned kernel, each request's positions
must be contiguous. Keep raw FP32 state, the original block IDs and
padding predicates, and all pooling and normalization arithmetic.

At k=5+4 (Block-2) or k=5+10 (SAM) this uses the existing eight rows,
32 KiB per ring and 96 KiB total per request per rank. Larger schedules
can increase the widest pooled KV page. Derive their allocation before
the planner queries CircularBufferSpec. No change to draft lookahead is
needed: target allocations already include scheduled proposals, the
compressor owns one block per request and Block-2 checks live draft slots.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

COMPRESSOR = "models/deepseek_v4_1/compressor.py"
OPS = "models/deepseek_v4_1/common/ops/fused_compress_quant_cache.py"
MARK = "dsv41-even-compressor-ring"


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    if env.get("DSV41_DSPARK_BLOCK2", "").strip() == "1":
        import dspark_block2

        if dspark_block2.config_from_env(env).enabled:
            return True
    if env.get("DSV41_SAM_DRAFT_EXT", "").strip() == "1":
        import sam_draft_ext

        return sam_draft_ext.config_from_env(env).enabled
    return False


def capacity(k_base: int, env=None) -> int:
    """Allocate for the larger of the two tails, which share proposal columns."""
    import dspark_block2
    import sam_draft_ext

    block2 = dspark_block2.config_from_env(env)
    sam = sam_draft_ext.config_from_env(env)
    extra = max(block2.max_extra_for_k(k_base), sam.max_extra if sam.enabled else 0)
    pairs = (k_base + extra + 2) // 2
    rows = max(8, k_base + 2, pairs)
    return 1 << (rows - 1).bit_length()


_ALLOCATION = (
    (
        """        # Drafts + bonus token + the previous row, as a power of two >= 8.
        rows_per_step = get_current_vllm_config().num_speculative_tokens + 2
        self.block_size = max(8, 1 << (rows_per_step - 1).bit_length())""",
        f"""        # {MARK}: account for tails outside vLLM's configured draft width.
        from compression_ring import capacity
        self.block_size = capacity(get_current_vllm_config().num_speculative_tokens)""",
    ),
)

_KERNEL = (
    (
        "    position ``p`` lives in row ``p % capacity`` and ``slot_mapping`` encodes",
        "    even ``p`` lives in row ``(p // 2) % capacity``. The stock slot map encodes",
    ),
    (
        "    then stores the chunk's last ``capacity`` rows to the ring; because the",
        "    then stores up to ``capacity`` trailing even rows. Because the",
    ),
    (
        "                prev = ring + ((position - 1) % STATE_BLOCK) * STATE_ROW_STRIDE",
        "                prev = ring + (((position - 1) // 2) % STATE_BLOCK) * STATE_ROW_STRIDE",
    ),
    (
        """            num_rows = tl.minimum(end - start, STATE_BLOCK)
            for k in tl.range(0, num_rows):
                token = end - num_rows + k""",
        f"""            # {MARK}: only an even row can be the next group's predecessor.
            tail = tl.maximum(start, end - 2 * STATE_BLOCK)
            first_even = tail + (tl.load(positions + tail).to(tl.int32) & 1)
            for token in tl.range(first_even, end, 2):""",
    ),
    (
        "                        + (slot % STATE_BLOCK) * STATE_ROW_STRIDE",
        "                        + ((tl.load(positions + token) // 2) % STATE_BLOCK) * STATE_ROW_STRIDE",
    ),
)


def _transform(src, edits, active):
    patched = MARK in src
    for before, after in edits:
        old, new = (after, before) if patched else (before, after)
        if src.count(old) != 1 or new in src:
            raise ValueError(f"unexpected compressor source near {old.splitlines()[0]!r}")
        if patched != active:
            src = src.replace(old, new)
    return src


def patch_kernel(src, active=True):
    return _transform(src, _KERNEL, active)


def patch_allocation(src, active=True):
    return _transform(src, _ALLOCATION, active)


def install(vllm_root, rewrite):
    """Validate both files before changing either. Restore stock on opt-out."""
    active = enabled()
    jobs = []
    for rel, transform in ((OPS, patch_kernel), (COMPRESSOR, patch_allocation)):
        path = Path(vllm_root) / rel
        if not active and (not path.is_file() or MARK not in path.read_text()):
            continue
        src = path.read_text()
        updated = transform(src, active)
        name = "vllm." + rel[:-3].replace("/", ".")
        if name in sys.modules and updated != src:
            raise RuntimeError(f"{name} loaded before compressor ring layout was selected")
        jobs.append((path, transform))
    for path, transform in jobs:
        rewrite(path, lambda src, fn=transform: fn(src, active))
    return "ratio-2 even predecessor ring" if active else "stock ring"
