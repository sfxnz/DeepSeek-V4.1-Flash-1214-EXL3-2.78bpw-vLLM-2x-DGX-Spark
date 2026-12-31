# SPDX-License-Identifier: MIT
"""Opt-in reuse of redundant free pages in the packed 1214 V1 cache.

The vLLM project, Apache-2.0, supplies the V1 block pool and queue interfaces.
https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/v1/core

A miss in a sliding window can force a fresh prefill even though most
compressed pages already exist. After a normal full-page insertion, move
an older unreferenced copy of that exact key to the front of the free
queue. vLLM still owns lookup, removal, refcounts and page assignment.
"""
from __future__ import annotations

import functools
import inspect
import os


ENV = "DSV41_PREFIX_RECYCLE_DUPLICATES"
LOG_ENGAGED = "dsv41: prefix duplicate recycling armed"
LOG_DISARMED = "dsv41: prefix duplicate recycling DISABLED"


def _eligible(pool, previous, block, key, tokens, width):
    """Only one full, single-key duplicate on the actual free list."""
    if (not width or not tokens or tokens % width or previous is block
            or previous.is_null or previous.ref_cnt != 0 or block.is_null or block.ref_cnt <= 0
            or previous.block_hash != key or block.block_hash != key
            or previous.block_hash_num_tokens != tokens or block.block_hash_num_tokens != tokens
            or previous.block_id in pool.cached_block_hashes_by_block
            or block.block_id in pool.cached_block_hashes_by_block):
        return False
    before, after = previous.prev_free_block, previous.next_free_block
    return (before is not None and after is not None
            and before.next_free_block is previous and after.prev_free_block is previous
            and pool.blocks[previous.block_id] is previous
            and pool.cached_block_hash_to_block.contain(key, block.block_id))


def _bind(pool, widths, get_group_id):
    """Install once on this scheduler pool. A cache reset can replace its index."""
    original = pool._insert_block_hash
    if getattr(original, "_dsv41_prefix_recycle", False):
        return
    if tuple(inspect.signature(original).parameters) != ("block_hash_with_group_id", "block", "num_tokens"):
        raise ValueError("unrecognized V1 block insertion signature")

    @functools.wraps(original)
    def insert(block_hash_with_group_id, block, num_tokens):
        key = block_hash_with_group_id
        fresh = block.block_hash is None
        result = original(key, block, num_tokens)
        if fresh:
            prior = pool.cached_block_hash_to_block.get_one_block(key)
            if (prior is not None and prior is not block
                    and _eligible(pool, prior, block, key, num_tokens, widths.get(get_group_id(key)))):
                queue = pool.free_block_queue
                queue.remove(prior)
                queue.prepend_n([prior])
                pool._dsv41_recycled_duplicates += 1
                if pool._dsv41_recycled_duplicates == 1:
                    print("dsv41: prefix duplicate recycling moved first free full page", flush=True)
        return result

    insert._dsv41_prefix_recycle = True
    pool._dsv41_recycled_duplicates = 0
    pool._insert_block_hash = insert


def arm(scheduler, get_group_id):
    from fair_prefill import _layout

    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    coordinator = manager.coordinator
    if (scheduler.connector is not None or scheduler.ec_connector is not None or scheduler.defer_block_free
            or not pool.enable_caching or pool.enable_kv_cache_events or coordinator.block_pool is not pool
            or getattr(coordinator, "enable_partial_hash_hits", True) or pool.hash_block_size != 64
            or _layout(coordinator) != (3, 1, 3, 43)):
        print(f"{LOG_DISARMED} on unsupported allocator or cache transport", flush=True)
        return False
    widths = {m.kv_cache_group_id: m.block_size for m in coordinator.single_type_managers
              if type(m).__name__ == "FullAttentionManager"}
    _bind(pool, widths, get_group_id)
    print(f"{LOG_ENGAGED} on compressed full groups", flush=True)
    return True


def install(env=None):
    raw = (os.environ if env is None else env).get(ENV, "0")
    if raw in ("", "0"):
        return "off"
    if raw != "1":
        raise ValueError(f"{ENV} must be 0 or 1")
    from vllm.v1.core.kv_cache_utils import get_group_id
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler.__init__
    if getattr(original, "_dsv41_prefix_recycle", False):
        return "already installed"

    @functools.wraps(original)
    def scheduler_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        arm(self, get_group_id)

    scheduler_init._dsv41_prefix_recycle = True
    Scheduler.__init__ = scheduler_init
    return "scheduler pool hook installed"
