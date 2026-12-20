# SPDX-License-Identifier: MIT
"""Share text prefills and protect an active FCFS cohort on vLLM 179dd0fa9.

Bound the eligible queue prefix for one call when a newcomer cannot join
an active share. vLLM owns the queues, allocation, caching and preemption.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import islice


LOG_ENGAGED = "dsv41: fair prefill armed (DSV41_SCHED_FAIR_PREFILL=1)"
LOG_DISARMED = "dsv41: fair prefill DISABLED"


def report_installation(armed: bool) -> None:
    if armed:
        print(f"{LOG_ENGAGED}", flush=True)
    else:
        print(f"{LOG_DISARMED} (unrecognized schedule source)", flush=True)


def supported(schedule_source: str) -> bool:
    """The pinned 179dd0fa9 admission check precedes waiting queue access."""
    digest = sha256(schedule_source.strip().encode()).hexdigest()
    return digest == "ffdf80f64ae0bd00c561ff750513db91afd7bf55da09090d6413fa28e34b22bd"


def _layout(coordinator):
    """Recognize packed V4.1 text layouts. All counts refer to scheduler groups."""
    counts = Counter()
    for manager in getattr(coordinator, "single_type_managers", ()):
        if getattr(manager, "dcp_world_size", None) != 1 or getattr(manager, "pcp_world_size", None) != 1:
            return None
        kind = type(manager).__name__
        if kind == "SlidingWindowManager":
            if manager.sliding_window != 128 or manager.block_size != 64 or manager.extra_retained_tokens:
                return None
            counts["windows"] += 1
        elif kind == "CircularBufferManager":
            counts["rings"] += 1
        elif kind == "FullAttentionManager":
            if manager.block_size not in (64, 128):
                return None
            counts[manager.block_size] += 1
        else:
            return None
    spec = counts[128], counts[64], counts["rings"], counts["windows"]
    return spec if spec in ((3, 1, 3, 43), (1, 0, 1, 11)) else None


def _share(ceiling: int, available: int, prompts: list[int]) -> int:
    """Largest common chunk fitting the budget. Recycle short final chunks."""
    if not prompts or available <= 0:
        return 0
    for i, need in enumerate(sorted(prompts)):
        share = available // (len(prompts) - i)
        if share < need:
            return min(ceiling, share)
        available -= need
    return ceiling


def fair_plan(s, ceiling: int) -> tuple[int, int | None]:
    """Return a row allowance and an optional temporary FCFS admission boundary."""
    running = s.running
    fallback = (ceiling, None)
    if not s.waiting and not s.skipped_waiting and not any(r.is_prefill_chunk for r in running):
        return fallback
    cfg = s.scheduler_config
    vc = s.vllm_config
    parallel = getattr(vc, "parallel_config", None)
    if (not cfg.enable_chunked_prefill or s.connector is not None or s.ec_connector is not None
            or s.lora_config or s.is_encoder_decoder or s.need_mamba_block_aligned_split
            or s.defer_block_free or s.num_prefill_lookahead > 1 or s.num_sampled_tokens_per_step != 1
            or getattr(s.policy, "value", s.policy) != "fcfs"
            or getattr(parallel, "pipeline_parallel_size", None) != 1):
        return fallback

    # Never constrain a fresh unsupported or oversubscribed workload. Keep
    # sharing if a later arrival would otherwise widen an active chunk.
    prior = getattr(s, "_dsv41_fair_ids", ())
    verify = 1 + s.num_spec_tokens
    # The final wide chunk can still be in flight after is_prefill_chunk
    # clears. Release the boundary once only ordinary decode rows remain.
    active = bool(prior) and any(
        r.request_id in prior and (r.is_prefill_chunk or r.num_in_flight_tokens > verify)
        for r in running
    )
    deferred = bool(s.skipped_waiting or s.num_waiting_for_streaming_input)
    if deferred and not active:
        return fallback
    free = max(0, s.max_num_running_reqs - len(running))
    waiting = () if deferred else islice(s.waiting, free)
    manager = s.kv_cache_manager
    coordinator = getattr(manager, "coordinator", None)
    if coordinator is None:
        return fallback
    cached = getattr(s, "_dsv41_fair_layout", None)
    if cached is None or cached[0] is not coordinator:
        cached = s._dsv41_fair_layout = (coordinator, _layout(coordinator))
    if cached[1] is None:
        return fallback
    c128, c64, rings, windows = cached[1]
    spec = vc.speculative_config
    draft_slots = spec.max_num_new_slots_for_drafting if spec else 0
    ahead = s.num_lookahead_tokens
    depth = vc.max_concurrent_batches
    pages = s.kv_cache_config.num_blocks - 1 - manager.watermark_blocks

    def price(stage, share, project):
        prefill, need, pending, end, start = stage
        chunk = min(share, need) if prefill else verify
        span = depth * chunk
        pos = end
        if project:
            pos = min(end, start + span + ahead)
            # The previous wider step can still own the old attention window.
            span = max(span, pending + chunk)
        full = rings + c128 * ((pos + 127) // 128) + c64 * ((pos + 63) // 64)
        # Up to 63 rows of left alignment, with whole 64-token pages.
        covered = 127 + 63 + span + ahead
        return full + windows * ((covered + 63) // 64)

    prompts = []
    stages = []
    steady = pending = decodes = 0
    for fresh, requests in ((False, running), (True, waiting)):
        for r in requests:
            if (r.has_encoder_inputs or r.mm_features or r.num_preemptions or not r.max_tokens
                    or (fresh and (s._is_blocked_waiting_status(r.status) or r.num_stale_output_tokens))):
                if not (active and fresh):
                    return fallback
                deferred = True
                break
            prefill = fresh or r.is_prefill_chunk
            if prefill:
                need = max(verify, r.num_tokens - r.num_computed_tokens)
            else:
                # Reserve the actual decoder width, including pending output.
                need = max(1, r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens)
                if need > verify:
                    return fallback
            # Budget all requested output and one speculative pipeline. A fresh
            # request can have a long hit. Do not look up or touch its prefix.
            end = min(s.max_model_len, r.num_prompt_tokens + r.max_tokens + depth * verify + ahead)
            start = end if fresh or not prefill else r.num_computed_tokens
            stage = (prefill, need, r.num_in_flight_tokens, end, start)
            steady += price(stage, verify, False)
            pending += price(stage, verify, True)
            if fresh:
                minimum = decodes + (len(prompts) + 1) * verify
                budget = min(s.max_num_scheduled_tokens,
                             cfg.max_num_batched_tokens - draft_slots * (len(stages) + 1))
                if steady > pages or minimum > budget or (active and pending > pages):
                    if not active:
                        return fallback
                    deferred = True
                    break
            elif steady > pages:
                return fallback
            stages.append(stage)
            if prefill:
                prompts.append(need)
            else:
                decodes += need

    # The scheduler itself stops at its slot check. Do not hide, requeue,
    # skip, or inspect a cached prefix for a deferred request.
    boundary = len(stages) if deferred else None
    if len(stages) < 2 or not prompts:
        return ceiling, boundary
    rows = min(s.max_num_scheduled_tokens, cfg.max_num_batched_tokens - draft_slots * len(stages))
    share = _share(ceiling, rows - decodes, prompts)
    if share < verify:
        return ceiling, boundary

    def fits(width):
        return sum(price(stage, width, True) for stage in stages) <= pages

    if fits(share):
        return share, boundary
    lo, hi = verify, share
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo, boundary


def fair_share(s, ceiling: int) -> int:
    """Return just the row allowance, for the offline sizing probes."""
    return fair_plan(s, ceiling)[0]
