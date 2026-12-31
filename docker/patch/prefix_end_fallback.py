"""Prompt-end SWA prefix-cache fallback (DSV41_PREFIX_END_FALLBACK, default 1; 0 = stock e15).

A sliding-window KV-cache group serves a prefix hit at a 128-aligned P only from its 2
window blocks [P-128, P) plus the DSpark (EAGLE) peek block [P, P+64), all cached. e15
caches them only around retained boundaries (SlidingWindowManager.reachable_block_mask).
With the default --prefix-cache-retention-interval 0 (kv-pack's 4096 adds a checkpoint
every 4096 tokens) those are the replay boundary N-1 of an N-token prompt and a
shared-prefix junction J, each floored to 128: at a prompt's end P = (N-1)//128*128
only. A resend caps its hit at N-1, so it needs [P, P+64) below N-1: a tail N-P >= 65.
A follow-up that diverges at N needs the whole peek block: N-P >= 64. Every other
prompt length (about half) gets no SWA hit, so the hybrid hit is 0 and the whole prompt
is prefilled again (Round 34 s13: resend tails 10-58 missed, 68-127 hit).

The lever adds b - 128 to the reachable boundaries of every SWA cache_blocks call: the
tail one hit unit below the replay boundary (and below a junction) is cached too, 2 more
blocks per boundary and SWA group. A resend or a follow-up that diverges at N then hits P
or P-128, at most 192 tokens recomputed, for every N. Dense retention (interval None)
caches every block already; the lever changes nothing there.

With decoder replay (decoder_replay.py) the fallback window [P-256, P-128) reaches
N-P+256 rows back, 384 for N a multiple of 128: the default W = 2670 keeps it in the valid
tail for every N. (W = 2606 covers resends and follow-ups that diverge at N, which need
P-128 only when N-P <= 64, but not a prompt that diverges in the last tokens past P.)

DSV41_PREFIX_EDIT_REPLAY=1 optionally keeps sparse earlier checkpoints for late edits.
For the original prompt end P only, try offsets 256, 512, 1024, ... while the complete
window stays in the proven exact tail. The DSpark slice uses the same calculation.
Junctions keep their original fallback. The scheduler still applies the CED guard.

Scheduler side (EngineCore); install() wraps the class in every process, so every rank's
log carries LOG_ENGAGED. Top-level imports are stdlib only. sitecustomize calls install().
"""

from __future__ import annotations

import os

# Boot-log markers for tools/engagement_audit.py.
LOG_ENGAGED = "dsv41: prefix-end fallback armed"
LOG_DISARMED = "dsv41: prefix-end fallback DISABLED ->"
LOG_EDIT_ARMED = "dsv41: prefix edit replay armed"
LOG_EDIT_VALIDATED = "dsv41: prefix edit replay validated"
LOG_EDIT_ENGAGED = "dsv41: prefix edit replay engaged"

ENV = "DSV41_PREFIX_END_FALLBACK"
EDIT_ENV = "DSV41_PREFIX_EDIT_REPLAY"
EDIT_ATTR = "_dsv41_prefix_edit_rows"
_STATE = {"engaged": False}
# SlidingWindowManager.reachable_block_mask's parameters in the pinned e15 tree.
PARAMS = ("cls", "start_block", "end_block", "alignment_tokens", "kv_cache_spec", "use_eagle",
          "retention_interval", "reachable_boundaries", "dcp_world_size")


def enabled(env=None) -> bool:
    """Unset/empty or 1 = on (the default), 0 = stock e15."""
    env = os.environ if env is None else env
    raw = (env.get(ENV, "") or "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{ENV}={raw!r}: 1 (default) or 0")
    return raw != "0"


def fallback_boundaries(boundaries, alignment: int) -> tuple:
    """The reachable boundaries plus, for each, the boundary one hit unit below (b - alignment),
    where that still floors to a boundary >= alignment (a hit at 0 is no hit)."""
    out = tuple(int(b) for b in boundaries)
    return out + tuple(b - alignment for b in out if b >= 2 * alignment)


def edit_rows_from_env(env=None) -> int:
    """One opt-in contract for the scheduler and every draft worker."""
    env = os.environ if env is None else env
    flag = env.get(EDIT_ENV, "0") or "0"
    if flag == "0":
        return 0
    if flag != "1":
        raise ValueError(f"{EDIT_ENV} must be 0 or 1")
    import decoder_replay as dr

    rows = dr.rows_from_env(env)
    if rows <= dr.DEFAULT_ROWS or not enabled(env):
        raise ValueError(f"{EDIT_ENV}=1 requires {dr.ENV}>{dr.DEFAULT_ROWS} and {ENV}=1")
    for name in ("DSV41_PREFILL_DSPARK_SLICE", "DSV41_PATCH_STRICT"):
        if env.get(name) != "1":
            raise ValueError(f"{EDIT_ENV}=1 requires {name}=1")
    return rows


def edit_tail(rows: int) -> int:
    """Exact tail for the pinned cut at layer 20 of 40, with a 128-token SWA."""
    import decoder_replay as dr

    return dr.valid_tail(rows, 128, 19) if rows > dr.DEFAULT_ROWS else 0


def edit_boundaries(prompt_len: int, tail: int) -> tuple[int, ...]:
    """Extra aligned B for which [B-128,B+64) lies inside the prompt's exact tail."""
    p = (prompt_len - 1) // 128 * 128
    first = max(0, prompt_len - tail) + 128
    offset = 256
    out = []
    while p - offset >= first:
        out.append(p - offset)
        offset *= 2
    return tuple(out)


def edit_contract(config, rows: int, minimum: int) -> tuple[int, int, int]:
    """Check the effective engine configuration on both sides of the scheduler RPC."""
    cache, spec, pc = config.cache_config, config.speculative_config, config.parallel_config
    interval = cache.prefix_cache_retention_interval
    if (not config.use_v2_model_runner or config.kv_transfer_config is not None
            or config.ec_transfer_config is not None or not cache.enable_prefix_caching
            or cache.block_size != 64 or type(interval) is not int or interval < 0
            or interval == 128 or interval % 128 or minimum < 1
            or pc.tensor_parallel_size != 2 or pc.pipeline_parallel_size != 1
            or pc.data_parallel_size != 1 or pc.decode_context_parallel_size != 1
            or pc.prefill_context_parallel_size != 1 or getattr(spec, "method", None) != "dspark"
            or getattr(spec.draft_model_config.hf_config, "sliding_window", None) != 128):
        raise RuntimeError(f"{EDIT_ENV} requires the pinned two-rank DSpark configuration and sparse local caching")
    return rows, interval, minimum


def edit_admission(data, config):
    """Bind a V2 admission to the exact CED rows the scheduler can cache."""
    import decoder_replay as dr

    n, hit = int(data.prompt_len), int(data.num_computed_tokens)
    j = getattr(data, dr.JUNCTION_ATTR, None)
    anchor = getattr(data, dr.ANCHOR_ATTR, None)
    if type(j) is not int or j < 0 or type(anchor) is not int or hit < 0:
        raise RuntimeError(f"{EDIT_ENV} missing or invalid CED admission")
    # A resumed V2 prefill may include already-generated tokens past n.
    keeps = dr.CacheGuard._keeps(data)
    rows = config[0]
    plan = dr.admission(n, hit, keeps, j, rows, edit_tail(rows), True)
    if anchor != plan[1]:
        raise RuntimeError(f"{EDIT_ENV} CED anchor disagrees with admission")
    return data.req_id, n, j, hit, keeps, plan, config


def _scheduler_contract(scheduler, rows: int, minimum: int):
    import decoder_replay as dr
    from fair_prefill import _layout

    config = edit_contract(scheduler.vllm_config, rows, minimum)
    manager = scheduler.kv_cache_manager
    pool, c = manager.block_pool, manager.coordinator
    guard = getattr(pool, "_dsv41_replay", None)
    swa = {i for i, m in enumerate(c.single_type_managers) if type(m).__name__ == "SlidingWindowManager"}
    if (scheduler.connector is not None or scheduler.ec_connector is not None
            or not scheduler.use_v2_model_runner or not scheduler.use_eagle_block_drop
            or not pool.enable_caching or c.block_pool is not pool or pool.hash_block_size != 64
            or c.scheduler_block_size != 128 or c.enable_partial_hash_hits or c.num_reprefillable_tokens
            or c.retention_interval != config[1] or _layout(c) != (3, 1, 3, 43)
            or not c.eagle_group_ids or not c.eagle_group_ids <= swa or not isinstance(guard, dr.CacheGuard)
            or guard.rows != rows or guard.tail != edit_tail(rows) or guard.before != 256
            or guard.swa_groups != swa
            or any(m.kv_cache_group_id != i or not m.use_eagle or m.cache_hit_alignment_tokens != 128
                   for i, m in enumerate(c.single_type_managers) if i in swa)):
        raise RuntimeError(f"{EDIT_ENV} requires the pinned CED guard and packed local EAGLE cache")
    return config


def _install_edit_owner(manager, rows: int, tail: int, minimum: int):
    """Bind each SWA mask to its owning Request. An isolated list could also name J."""
    import contextvars
    import functools
    import inspect

    import decoder_replay as dr
    from vllm.v1.core.sched.scheduler import Scheduler

    cache = manager.cache_blocks
    schedule = Scheduler.schedule
    if (tuple(inspect.signature(cache).parameters) != ("self", "request", "num_tokens", "retention_interval")
            or tuple(inspect.signature(schedule).parameters) != ("self", "throttle_prefills")):
        raise RuntimeError(f"{EDIT_ENV} requires the pinned cache_blocks and schedule")
    owner = contextvars.ContextVar("dsv41_prefix_edit_owner", default=None)
    validated = False

    @functools.wraps(schedule)
    def schedule_edits(self, throttle_prefills=False):
        nonlocal validated
        # CED installs its guard after Scheduler.__init__. Check before the
        # first cache operation and bind the actual pool, including new pools.
        pool = self.kv_cache_manager.block_pool
        config = getattr(pool, EDIT_ATTR, None)
        if config is None:
            config = _scheduler_contract(self, rows, minimum)
            setattr(pool, EDIT_ATTR, config)
        output = schedule(self, throttle_prefills=throttle_prefills)
        for data in output.scheduled_new_reqs:
            stamp = edit_admission(data, config)
            request = self.requests[data.req_id]
            # The pinned scheduler has already advanced the live request
            # by this step's scheduled tokens, including speculative padding.
            hit = request.num_computed_tokens - output.num_scheduled_tokens[data.req_id]
            if stamp != (request.request_id, request.num_prompt_tokens, int(request.shared_prefix_boundary or 0),
                         hit, dr.CacheGuard._keeps(request), getattr(request, dr.ATTR, None), config):
                raise RuntimeError(f"{EDIT_ENV} scheduler cache guard disagrees with CED admission")
            setattr(data, EDIT_ATTR, stamp)
            if not validated:
                validated = True
                print(f"{LOG_EDIT_VALIDATED} W={rows} exact_tail={tail} "
                      f"retention={config[1]} min_tokens={minimum}", flush=True)
        return output

    @functools.wraps(cache)
    def cache_blocks(self, request, num_tokens, retention_interval=None):
        n = int(request.num_prompt_tokens)
        j = int(request.shared_prefix_boundary or 0)
        guard = getattr(self.block_pool, "_dsv41_replay", None)
        config = getattr(self.block_pool, EDIT_ATTR, None)
        plan = getattr(request, dr.ATTR, None)
        # CacheGuard.mask still has the final say. In particular, never infer
        # eligibility for warmup, a stale admission or an unknown SWA group.
        active = (
            num_tokens > n - tail and 0 <= j < n and config == (rows, retention_interval, minimum)
            and isinstance(guard, dr.CacheGuard) and guard.rows == rows
            and guard.tail == tail and guard.before == 256 and self.kv_cache_group_id in guard.swa_groups
            and plan in ((0, 0), (n - tail, 0), (n - tail, j))
        )
        token = owner.set((n, j) if active else None)
        try:
            return cache(self, request, num_tokens, retention_interval=retention_interval)
        finally:
            owner.reset(token)

    manager.cache_blocks = cache_blocks
    Scheduler.schedule = schedule_edits
    return owner


def install(env=None) -> str:
    """Wrap SlidingWindowManager.reachable_block_mask. "off" when the env is 0."""
    import functools
    import inspect

    rows = edit_rows_from_env(env)
    if not enabled(env):
        return "off"
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    raw = SlidingWindowManager.__dict__.get("reachable_block_mask")
    stock = raw.__func__ if isinstance(raw, classmethod) else None
    if stock is not None and getattr(stock, "_dsv41_prefix_end_fallback", False):
        if getattr(stock, EDIT_ATTR, 0) != rows:
            raise RuntimeError(f"{EDIT_ENV} changed after installation")
        return "already installed"
    if stock is None or tuple(inspect.signature(stock).parameters) != PARAMS:
        reason = "SlidingWindowManager.reachable_block_mask is not the pinned classmethod"
        print("dsv41: prefix-end fallback DISABLED -> %s; stock SWA prefix-cache retention" % reason, flush=True)
        raise RuntimeError(reason)

    tail = edit_tail(rows) if rows else 0
    owner = None
    if rows:
        from prefill_dspark_slice import min_tokens

        owner = _install_edit_owner(SlidingWindowManager, rows, tail, min_tokens(env))
    edit_logged = False

    @functools.wraps(stock)
    def reachable_block_mask(cls, start_block, end_block, alignment_tokens, kv_cache_spec, use_eagle,
                             retention_interval=None, reachable_boundaries=(), dcp_world_size=1):
        nonlocal edit_logged
        if retention_interval is not None and alignment_tokens:
            wider = fallback_boundaries(reachable_boundaries, alignment_tokens)
            if len(wider) > len(reachable_boundaries) and not _STATE["engaged"]:
                _STATE["engaged"] = True
                print("dsv41: prefix-end fallback engaged: SWA boundaries %s also keep %s (interval %s)"
                      % (list(reachable_boundaries), list(wider[len(reachable_boundaries):]), retention_interval),
                      flush=True)
            current = owner.get() if owner is not None else None
            if (current and alignment_tokens == 128 and use_eagle and dcp_world_size == 1
                    and kv_cache_spec.block_size == 64 and kv_cache_spec.sliding_window == 128
                    and retention_interval >= 0 and retention_interval % 128 == 0):
                n, j = current
                expected = (n - 1, j) if j else (n - 1,)
                if tuple(reachable_boundaries) == expected:
                    extra = tuple(b for b in edit_boundaries(n, tail)
                                  if b - 128 < end_block * 64 and b + 64 > start_block * 64)
                    if extra:
                        args = (cls, start_block, end_block, alignment_tokens, kv_cache_spec, use_eagle)
                        result = stock(*args, retention_interval, wider + extra, dcp_world_size)
                        if not edit_logged:
                            base = stock(*args, retention_interval, wider, dcp_world_size)
                            if base is not None and result != base:
                                edit_logged = True
                                print(f"{LOG_EDIT_ENGAGED} N={n} W={rows} B={extra} "
                                      f"blocks=[{start_block},{end_block})", flush=True)
                        return result
            reachable_boundaries = wider
        return stock(cls, start_block, end_block, alignment_tokens, kv_cache_spec, use_eagle,
                     retention_interval=retention_interval, reachable_boundaries=reachable_boundaries,
                     dcp_world_size=dcp_world_size)

    reachable_block_mask._dsv41_prefix_end_fallback = True
    if rows:
        setattr(reachable_block_mask, EDIT_ATTR, rows)
        print(f"{LOG_EDIT_ARMED} W={rows} exact_tail={tail}", flush=True)
    SlidingWindowManager.reachable_block_mask = classmethod(reachable_block_mask)
    print("dsv41: prefix-end fallback armed (SWA prefix-cache tails at b and b-128 for every reachable boundary b)",
          flush=True)
    return "SlidingWindowManager.reachable_block_mask keeps b-128 next to every reachable boundary"
