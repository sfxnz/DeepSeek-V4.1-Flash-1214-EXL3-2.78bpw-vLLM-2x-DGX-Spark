#!/usr/bin/env python3
"""Screen offline dense GEMM timing rows for a serving A/B.

Input is a JSON list with shape (decode_timeline role), M, backend (b12x,
dg or a diagnostic variant), us_e2e and rel_fro. Supply calls_per_step on
baseline rows to estimate total savings. Shared projections may overlap.
The historical microbench uses target M=4 and draft M=3. Match the tested
verify width explicitly for other schedules. This never changes a launch.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "docker/patch"))
import dense_mxfp8_deepgemm as dg  # noqa: E402
from decode_timeline import WEIGHTS  # noqa: E402

ROLES = ("qkv_a", "wq_b", "wo_b", "shared_gate_up", "shared_down", "main_proj")
NOT_WIREABLE = {"wq_b"}  # Already quantized by fused q/kv RMSNorm.
SPLITK_SHAPES = {"qkv_a", "shared_gate_up"}


def shapes(target_m=4, draft_m=3):
    return [(name, *WEIGHTS[name][1:], (draft_m if name == "main_proj" else target_m,))
            for name in ROLES]


SHAPES = shapes()


def summarize(rows, target_m=4, draft_m=3):
    """Return candidate KxN settings. Failed samples invalidate their backend."""
    samples = defaultdict(list)
    for row in rows:
        samples[row["shape"], row["M"], row["backend"]].append(row)

    promoted = []
    per_shape = {}
    savings = {"serial": 0.0, "shared_maybe_hidden": 0.0}
    for role, k, n, (m,) in shapes(target_m, draft_m):
        if not 1 <= m <= dg.MAX_M:
            raise ValueError(f"M={m} is outside the patch's small-M path")
        timings = {}
        for (name, width, backend), group in samples.items():
            if name != role or width != m:
                continue
            if all("error" not in r and 0 < r.get("us_e2e", 0) < math.inf
                   and 0 <= r.get("rel_fro", math.inf) < dg.SELFTEST_TOL for r in group):
                timings[backend] = statistics.median(r["us_e2e"] for r in group)
        per_shape[role] = timings
        if role in NOT_WIREABLE:
            timings["not_wireable"] = True
            continue
        # The documented R34 gate requires at least 1.10x over b12x. An
        # empty shape setting loads defaults, so never enable it on a miss.
        if not {"b12x", "dg"} <= timings.keys() or timings["b12x"] / timings["dg"] < 1.10:
            continue
        promoted.append(f"{k}x{n}")
        bucket = "shared_maybe_hidden" if role.startswith("shared_") else "serial"
        counts = [r.get("calls_per_step") for r in samples[role, m, "b12x"]]
        if None in counts:
            savings[bucket] = None
        elif savings[bucket] is not None:
            savings[bucket] += (timings["dg"] - timings["b12x"]) * statistics.median(counts) / 1000
    return {
        dg.ENV_FLAG: "1" if promoted else "0",
        dg.ENV_SHAPES: ",".join(promoted),
        "per_shape": per_shape,
        **{f"est_ms_per_step_{key}": value for key, value in savings.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path)
    parser.add_argument("--target-m", type=int, default=4)
    parser.add_argument("--draft-m", type=int, default=3)
    args = parser.parse_args()
    result = summarize(json.loads(args.rows.read_text()), args.target_m, args.draft_m)
    print(json.dumps(result, indent=2, allow_nan=False))
