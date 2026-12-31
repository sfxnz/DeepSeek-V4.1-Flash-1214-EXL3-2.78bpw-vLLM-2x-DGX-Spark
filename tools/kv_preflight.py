#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check one full-context request before launching the pinned e23 TP2 recipe.

run.sh checks the image, pack, backend, block size and CLI overrides. Unknown
schedule or draft layouts defer to vLLM. The engine decides how many requests
can share the pool at runtime.

Admission follows vLLM 179dd0fa9, Apache-2.0, contributors to the vLLM project.
https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/v1/core/kv_cache_utils.py
"""
from __future__ import annotations

import json
import subprocess
import sys

from kv_capacity_model import COMPRESSOR_RING_ROWS, CapacityPlan, PlannerParams, plan_capacity


# Existing e23 reference build. New builds from the pinned base carry the label.
REFERENCE_IMAGE = "sha256:484fd1cf7bd7c22b3acfe6f661e17cd03c2bc8996c95aebb870323bfa167c2ae"
PLANNER_LABEL = "179dd0fa9-packed-v1"


def known_image(image: str) -> bool:
    """Check the local image only when a live launch would be rejected."""
    fmt = '{{.Id}} {{index .Config.Labels "dsv41.recipe.kv_planner"}}'
    try:
        output = subprocess.check_output(
            ["docker", "image", "inspect", "--format", fmt, image],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    image_id, _, label = output.strip().partition(" ")
    return image_id == REFERENCE_IMAGE or label == PLANNER_LABEL


def modeled_draft(spec: dict) -> bool:
    """Recognize run.sh's fixed and tiered DSpark schedules with eight-row rings."""
    fields = {"method", "draft_sample_method", "num_speculative_tokens", "num_speculative_tokens_per_batch_size"}
    if not isinstance(spec, dict) or spec.keys() - fields:
        return False
    if spec.get("method") != "dspark" or spec.get("draft_sample_method") != "greedy":
        return False
    depth = spec.get("num_speculative_tokens")
    # CompressorStateCache rounds drafts + bonus + previous row up to a power of two.
    if type(depth) is not int or depth < 1 or depth + 2 > COMPRESSOR_RING_ROWS:
        return False
    if "num_speculative_tokens_per_batch_size" not in spec:
        return True
    tiers = spec["num_speculative_tokens_per_batch_size"]
    if not isinstance(tiers, list):
        return False
    start, deepest = 1, 0
    for tier in tiers:
        if not isinstance(tier, list) or len(tier) != 3 or not all(type(x) is int for x in tier):
            return False
        lo, hi, k = tier
        if lo != start or hi < lo or k < 1:
            return False
        start, deepest = hi + 1, max(deepest, k)
    return deepest == depth


def launch_plan(memory: str, length: str, batch: str, scheduling: str, spec_json: str) -> CapacityPlan | None:
    """Use exact decimal byte inputs. Leave automatic context selection to vLLM."""
    if scheduling not in ("0", "1") or not all(s.isdecimal() for s in (memory, length, batch)):
        return None
    try:
        pool, context, chunk = map(int, (memory, length, batch))
        spec = json.loads(spec_json)
    except (ValueError, RecursionError):
        return None
    if min(pool, context, chunk) <= 0 or not modeled_draft(spec):
        return None
    params = PlannerParams(max_model_len=context, max_num_batched_tokens=chunk, async_scheduling=scheduling == "1")
    try:
        return plan_capacity(params=params, memory_bytes=pool)
    except (ValueError, OverflowError):
        return None


def main(args: list[str]) -> int:
    guard = len(args) == 7 and args[0] == "--guard"
    if guard:
        image, args = args[1], args[2:]
    if len(args) != 5:
        raise SystemExit("usage: kv_preflight.py KV_CACHE_MEMORY MAX_MODEL_LEN MAX_NUM_BATCHED_TOKENS "
                         "ASYNC_SCHEDULING SPEC_CONFIG")
    plan = launch_plan(*args)
    if plan is None or plan.memory_bytes >= plan.minimum_memory_bytes:
        return 0
    if guard and image and not known_image(image):
        print("KV layout unverified. Deferring admission to vLLM.", file=sys.stderr)
        return 0
    print(
        f"KV_CACHE_MEMORY={plan.memory_bytes} cannot admit one request at MAX_MODEL_LEN={plan.params.max_model_len} "
        f"with MAX_NUM_BATCHED_TOKENS={plan.params.max_num_batched_tokens} "
        f"and ASYNC_SCHEDULING={int(plan.params.async_scheduling)}. "
        f"Each rank needs at least {plan.minimum_memory_bytes} bytes "
        f"({plan.pages_per_request} request blocks + 1 reserved block at {plan.bytes_per_block} bytes each). "
        "Use a smaller prefill batch or increase the pool if both ranks have sufficient memory.",
        file=sys.stderr,
    )
    # Distinguish a proven shortfall from an unavailable helper at launch.
    return 78 if guard else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
