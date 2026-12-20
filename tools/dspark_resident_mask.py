#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Select or evaluate DSpark expert masks from anonymous route audit snapshots.

Supply snapshots from a single rank in chronological order. Counters from
the same server process are cumulative. Each new interval gets equal weight.
Never mix evaluation traffic into the fit. See docs/DSPARK_RESIDENCY.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
from dspark_resident import EXPERTS, EXPERT_BYTES, LAYERS, TOP_K, parse_masks


def _counters(path):
    counts, mass = path["counts"], path["weight_squared"]
    calls, rows = path["calls"], path["rows"]
    if (type(calls) is not int or type(rows) is not int or calls < 0 or rows < 0
            or (rows and not calls) or path["invalid"]
            or len(counts) != EXPERTS or len(mass) != EXPERTS
            or not all(type(x) is int and x >= 0 for x in counts)
            or not all(math.isfinite(x) and x >= 0 for x in mass)
            or not math.isfinite(sum(mass)) or (not rows and sum(mass))
            or sum(counts) != TOP_K * rows):
        raise ValueError("Invalid DSpark expert counts or weights")
    return counts, mass


def snapshot(path):
    data = json.loads(path.read_text())
    if (data["top_k"] != TOP_K or data["rank"] not in (0, 1)
            or len(data["layers"]) != LAYERS
            or not isinstance(data["started_ns"], int) or data["started_ns"] <= 0):
        raise ValueError("Expected a complete TP2 DSpark route audit")
    layers = []
    shapes = set()
    for i, layer in enumerate(data["layers"]):
        gemv, stock = layer["mxfp4_gemv"], layer["stock"]
        fast, fallback = _counters(gemv), _counters(stock)
        if (layer["layer"] != i or gemv["rows"] + stock["rows"] == 0
                or data["all_layers_fast"] is not (stock["calls"] == 0)):
            raise ValueError("Incomplete or inconsistent DSpark route audit")
        live = gemv.get("live_traffic")
        if live is not None and live["pairs"] != sum(fast[0]):
            raise ValueError("Incomplete DSpark GEMV route counters")
        shapes.add((gemv["calls"], gemv["rows"], stock["calls"], stock["rows"]))
        layers.append(tuple(
            [x + y for x, y in zip(a, b, strict=True)]
            for a, b in zip(fast, fallback, strict=True)
        ))
    if len(shapes) != 1:
        raise ValueError("DSpark layers saw different input batches")
    return (data["rank"], data["started_ns"]), layers


def intervals(paths, baseline=None):
    """De-duplicate cumulative snapshots and reject regressing counters."""
    prior = None if baseline is None else snapshot(baseline)
    result = []
    for path in paths:
        key, current = snapshot(path)
        if prior is not None:
            old, previous = prior
            if key[0] != old[0] or key[1] < old[1]:
                raise ValueError("Supply one rank's snapshots in chronological order")
            if not result and key != old:
                raise ValueError("Baseline belongs to a different engine")
        if prior is not None and key == prior[0]:
            wave = [
                tuple([a - b for a, b in zip(new, before, strict=True)]
                      for new, before in zip(layer, ref, strict=True))
                for layer, ref in zip(current, previous, strict=True)
            ]
        else:
            wave = current
        for counts, mass in wave:
            if min(counts) < 0 or min(mass) < 0 or not sum(counts) or not sum(mass):
                raise ValueError("Missing, duplicate or reversed route snapshots")
        result.append(wave)
        prior = (key, current)
    if not result:
        raise ValueError("Supply at least one route snapshot")
    return result


def score(waves):
    """Average observed route probability and normalized squared gate weight."""
    scores = [[0.0] * EXPERTS for _ in range(LAYERS)]
    for wave in waves:
        for i, (counts, mass) in enumerate(wave):
            total, norm = sum(counts), sum(mass)
            for j in range(EXPERTS):
                scores[i][j] += (counts[j] / total + mass[j] / norm) / (2 * len(waves))
    return scores


def allocate(scores, gib):
    """Equal expert bytes make the next highest marginal score optimal."""
    if not gib.is_finite() or gib < 0 or gib > (EXPERTS * LAYERS * EXPERT_BYTES) / 2**30:
        raise ValueError("Invalid per-rank savings target")
    missing = int((gib * 2**30 / EXPERT_BYTES).to_integral_value(rounding=ROUND_CEILING))
    slots = LAYERS * EXPERTS - missing
    if slots < LAYERS:
        raise ValueError("Requested savings leave fewer than one expert per draft layer")
    sizes = [1] * LAYERS
    rest = [(value, layer) for layer, row in enumerate(scores)
            for value in sorted(row, reverse=True)[1:]]
    for _, layer in sorted(rest, key=lambda p: (-p[0], p[1]))[:slots - LAYERS]:
        sizes[layer] += 1
    return sizes


def select(scores, sizes):
    if len(sizes) != LAYERS or any(not 1 <= n <= EXPERTS for n in sizes):
        raise ValueError("Expected three positive counts, each at most 128")
    masks = []
    for row, n in zip(scores, sizes, strict=True):
        ids = sorted(range(EXPERTS), key=lambda j: (-row[j], j))[:n]
        masks.append(f"{sum(1 << j for j in ids):032x}")
    return ":".join(masks)


def replay(wave, keep):
    rows = sum(wave[0][0]) // TOP_K
    lost = []
    total_mass = 0
    omitted_mass = 0
    for (counts, mass), ids in zip(wave, keep, strict=True):
        cold = set(range(EXPERTS)).difference(ids)
        lost.append(sum(counts[i] for i in cold))
        total_mass += sum(mass)
        omitted_mass += sum(mass[i] for i in cold)
    return {
        "rows": rows,
        "missing_routes_per_layer": lost,
        "route_hit_fraction": 1 - sum(lost) / (TOP_K * LAYERS * rows),
        "squared_weight_retained": 1 - omitted_mass / total_mass,
        "direct_hit_row_lower_bound": max(0.0, 1 - sum(lost) / rows),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--keep", help="Three comma-separated resident counts")
    group.add_argument("--save-gib", help="Minimum reduction in expert parameter GiB per rank")
    group.add_argument("--evaluate", metavar="MASK", help="Evaluate a previously frozen selection")
    parser.add_argument("--baseline", type=Path, help="Exclude counters through this snapshot")
    parser.add_argument("--json", action="store_true", help="Include interval diagnostics")
    parser.add_argument("snapshots", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        waves = intervals(args.snapshots, args.baseline)
        if args.evaluate is not None:
            mask = args.evaluate
        else:
            values = score(waves)
            if args.keep is not None:
                sizes = [int(n) for n in args.keep.split(",")]
            else:
                sizes = allocate(values, Decimal(args.save_gib))
            mask = select(values, sizes)
        keep = parse_masks(mask)
        if not keep:
            raise ValueError("Expected an explicit expert mask")
        if args.json or args.evaluate is not None:
            counts = [len(ids) for ids in keep]
            print(json.dumps({
                "mode": "evaluate" if args.evaluate is not None else "fit",
                "mask": mask, "keep": counts,
                "parameter_bytes_saved_per_rank": (LAYERS * EXPERTS - sum(counts)) * EXPERT_BYTES,
                "intervals": [replay(wave, keep) for wave in waves],
            }, indent=2, allow_nan=False))
        else:
            print(mask)
    except (OSError, ValueError, TypeError, KeyError, InvalidOperation, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
