# SPDX-License-Identifier: MIT
"""Keep DSpark's steady-state FULL graphs and the original mixed-batch path.

On vLLM 179dd0fa9 (Apache-2.0, https://github.com/vllm-project/vllm),
the target constructs every capture size rounded up for every draft tier.
The draft manager in dspark_per_batch_draft.py also captures coincident
widths, e.g. 12 rows for C4 at k=3, C6 at k=2 and C12 at k=1.

Filter both managers after tier resolution, immediately before capture.
Preserve PIECEWISE graphs for mixed batches, short prompts and Block-2.
A pruned entry can use only a fallback already in that exact dispatch
bucket, or the manager's normal eager path. No new padding is introduced.
"""

from __future__ import annotations

import functools
import os
import re

ENV_FLAG = "DSV41_PRIORITY_GRAPHS"
ENV_LEVELS = "DSV41_GRAPH_CONCURRENCY"
LOG_ENGAGED = "dsv41: priority graphs engaged"
LOG_DISARMED = "dsv41: priority graphs DISABLED ->"


def priority_levels(raw: str, max_reqs: int) -> set[int]:
    """Parse run.sh's inclusive priority list, bounded by scheduler slots."""
    levels: set[int] = set()
    for item in raw.replace(" ", "").split(","):
        match = re.fullmatch(r"([1-9][0-9]*)(?:-([1-9][0-9]*))?", item)
        if not match:
            raise ValueError(f"invalid {ENV_LEVELS} entry {item!r}")
        lo = int(match[1])
        hi = int(match[2] or lo)
        if hi < lo:
            raise ValueError(f"descending {ENV_LEVELS} entry {item!r}")
        levels.update(range(lo, min(hi, max_reqs) + 1))
    if not levels:
        raise ValueError(f"no {ENV_LEVELS} entries fit {max_reqs} slots")
    return levels


def _plan(manager, full, widths):
    """Drop non-priority FULL shapes from both capture and dispatch."""
    if manager is None or manager._graphs_captured:
        return None
    descs = manager._capture_descs.get(full)
    if not descs or any(d.uniform_token_count is None for d in descs):
        # Varlen graphs use a different dispatch contract and cost model.
        return None
    keep = [
        d for d in descs
        if d.num_reqs in widths and d.uniform_token_count == widths[d.num_reqs]
    ]
    if not keep:
        return None
    kept = set(keep)
    candidates = {
        key: [d for d in choices if d.cg_mode != full or d in kept]
        for key, choices in manager._candidates.items()
    }
    # Empty buckets fall back to eager in CudaGraphManager.dispatch.
    return {**manager._capture_descs, full: keep}, candidates


def select_graphs(runner, full, raw_levels: str) -> str:
    """Use the exact 1-indexed lookup resolved for DSpark on this worker."""
    draft = getattr(runner, "speculator", None)
    lookup = getattr(draft, "_dsv41_pbd_lookup", None)
    if not lookup:
        return f"{LOG_DISARMED} no per-batch DSpark lookup"
    target = runner.cudagraph_manager
    query = getattr(draft, "query_cudagraph_manager", None)
    levels = priority_levels(raw_levels, len(lookup) - 1)
    widths = {s: int(lookup[s]) for s in levels}
    # DSpark samples from the anchor, then verifies anchor + draft tokens.
    target_plan = _plan(target, full, {s: k + 1 for s, k in widths.items()})
    query_plan = _plan(query, full, widths)
    if target_plan is None or query_plan is None:
        return f"{LOG_DISARMED} no matching pair of uniform FULL capture plans"
    before = len(target._capture_descs[full]), len(query._capture_descs[full])
    target._capture_descs, target._candidates = target_plan
    query._capture_descs, query._candidates = query_plan
    return (
        f"{LOG_ENGAGED} (target FULL {before[0]} to {len(target._capture_descs[full])}, "
        f"draft FULL {before[1]} to {len(query._capture_descs[full])}, "
        f"levels={sorted(levels)}, PIECEWISE unchanged)"
    )


def install() -> str:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    original = GPUModelRunner.capture_model
    if getattr(original, "_dsv41_priority", False):
        return "already installed"

    @functools.wraps(original)
    def capture_model(self, *args, **kwargs):
        # Match run.sh when a worker starts without an explicit priority list.
        detail = select_graphs(self, CUDAGraphMode.FULL, os.environ.get(ENV_LEVELS, "1-4"))
        print(detail, flush=True)
        return original(self, *args, **kwargs)

    capture_model._dsv41_priority = True
    GPUModelRunner.capture_model = capture_model
    return "armed"
