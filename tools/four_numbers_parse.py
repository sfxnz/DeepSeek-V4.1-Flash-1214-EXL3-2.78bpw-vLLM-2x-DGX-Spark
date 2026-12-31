#!/usr/bin/env python3
"""Parse four-numbers capture logs into one JSON record.

Usage: four_numbers_parse.py ARM TS OUTDIR MODE   # MODE = complete|partial
       four_numbers_parse.py filter-env < Config.Env JSON > filtered JSON
       four_numbers_parse.py digest-cmd < Config.Cmd JSON > SHA-256
       four_numbers_parse.py count-disarms < scan output > counts JSON

Called by tools/four_numbers.sh both on success and from the EXIT trap, so a
failed capture still writes partial JSON (whatever logs exist get parsed).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_decode import verified_protocol  # noqa: E402


def verified_cell(row, phase, concurrency, samples=None) -> bool:
    """Require verified stream evidence before accepting a cell or its rates."""
    if (not isinstance(row, dict) or type(row.get("concurrency")) is not int
            or row["concurrency"] != concurrency):
        return False
    try:
        temperature = row["requested_temperature"]
        protocol = verified_protocol(phase, [row], temperature)
        n = row["n"]
        if (type(n) is not int or n < concurrency or n % concurrency
                or row["reasoning_chunks"] < n or row.get("output_flags")
                or row.get("post_eos_fraction") != 0):
            return False
        if phase == "sampled_prose":
            if not samples or not all(isinstance(s, dict) for s in samples):
                return False
            if verified_protocol(phase, samples, temperature) != protocol:
                return False
            if any(s.get("concurrency") != 1 or s.get("collapsed") is not False
                   or s.get("flags") != [] or s.get("reasoning_only") is not False for s in samples):
                return False
            values = [s["sampled_prose_tok_s"] for s in samples]
            reported = row["median_sampled_prose_tok_s"]
        else:
            values = row["per_stream_decode_tok_s"]
            reported = row["median_decode_tok_s"]
        return (isinstance(values, list) and len(values) == n
                and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values)
                and type(reported) in (int, float) and reported == statistics.median(values))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


# Unknown settings can hold credentials, addresses, local paths or nested JSON.
# Keep only explicit numeric settings. A duplicate or malformed known setting
# makes the rank comparison unavailable.
ENV_SWITCHES = frozenset({
    "DSV41_DSPARK_ADAPTIVE", "DSV41_DSPARK_AUX_ONLY", "DSV41_DSPARK_REFINE_PASS",
    "DSV41_ENGRAM_PREFETCH", "DSV41_KV_PACKED_GROUPS", "DSV41_LMHEAD_MXFP8",
    "DSV41_ODIRECT_COLOAD", "DSV41_ODIRECT_LOAD", "DSV41_PREFIX_RECYCLE_DUPLICATES",
    "DSV41_SCHED_FAIR_PREFILL", "DSV41_TRANSIENT_LM_UNPACK", "DSV41_WOA_PREPACK",
})
ENV_COUNTS = frozenset({"DSV41_PREFILL_EMPTY_CACHE_TOKENS"})


def filter_env(env: list[str]) -> list[str]:
    """Return only well-formed settings that can appear in a capture."""
    if not isinstance(env, list) or not all(isinstance(item, str) for item in env):
        return []
    kept = {}
    for item in env:
        key, sep, value = item.partition("=")
        if key not in ENV_SWITCHES and key not in ENV_COUNTS:
            continue
        pattern = r"[01]" if key in ENV_SWITCHES else r"[0-9]+"
        if key in kept or not sep or not re.fullmatch(pattern, value):
            return []
        kept[key] = item
    return sorted(kept.values())


def command_digest(argv) -> str:
    """Hash the same canonical command array as before without persisting it."""
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        return ""
    return hashlib.sha256(json.dumps(argv).encode()).hexdigest()


def env_digest(env: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(env)).encode()).hexdigest()


def env_rank_diff(a: list[str], b: list[str]) -> list[str]:
    """Compare only the documented subset of numeric settings."""
    da = dict(e.split("=", 1) for e in filter_env(a))
    db = dict(e.split("=", 1) for e in filter_env(b))
    return sorted(k for k in set(da) | set(db) if da.get(k) != db.get(k))


def parse_time(s: str) -> datetime | None:
    """RFC3339 from docker (ns precision) or the header ts; None if unparseable."""
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?Z", s.strip())
    if not m:
        return None
    frac = (m.group(2) or ".0")[:7]
    try:
        return datetime.fromisoformat(m.group(1) + frac + "+00:00")
    except ValueError:
        return None


def parse_host_state(text: str) -> dict:
    """00-host-state.log -> {node: {uptime_s, <meminfo key>_gib}}."""
    out: dict = {}
    node = None
    for ln in text.splitlines():
        m = re.match(r"^== (head|worker) ==$", ln)
        if m:
            node = m.group(1)
            out[node] = {}
            continue
        if node is None:
            continue
        m = re.match(r"^uptime_s ([0-9.]+)", ln)
        if m:
            out[node]["uptime_s"] = float(m.group(1))
            continue
        m = re.fullmatch(r"(MemAvailable|Buffers|Cached|Dirty|(?:Active|Inactive)\(file\)):\s+(\d+) kB", ln)
        if m:
            key = m.group(1).replace("(", "_").replace(")", "")
            out[node][f"{key}_gib"] = round(int(m.group(2)) / 1024 ** 2, 2)
    return out


def count_disarms(lines) -> dict[str, int]:
    """Scan emits the head section first. Do not persist labels or log text."""
    counts = {}
    labels = set()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r"== [^\s=]+ ==", line):
            if line in labels or len(labels) >= 2:
                return {}
            labels.add(line)
            node = "head" if not counts else "worker"
            counts[node] = 0
        elif counts:
            counts[node] += 1
        else:
            return {}
    return counts if len(counts) == 2 else {}


def parse_disarm(text: str) -> dict[str, int] | None:
    """Reject legacy raw logs and incomplete or unaudited sections."""
    try:
        counts = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if (not isinstance(counts, dict) or set(counts) != {"head", "worker"}
            or any(type(x) is not int or x < 0 for x in counts.values())):
        return None
    return counts


def parse(arm: str, ts: str, out: Path, mode: str) -> dict:
    res = {
        "arm": arm, "ts": ts, "host": "", "serve_image": None,
        "serve_cmd_digest": None, "prose_median_tok_s": None,
        "prose_runs": [], "acceptance": None, "prefill_8k_tok_s": None,
        "prefill_32k_tok_s": None, "sampled_prose_median_tok_s": None,
        "sampled_prose_runs": [], "sampled_prose_post_eos_fraction": None,
        "sampled_prose_cell": None, "rejected_decode": [],
        "memavail_after_prefill_gib_head": None,
        "memavail_after_prefill_gib_worker": None,
        "prefill_novel_8k_tok_s": None, "prefill_novel_32k_tok_s": None,
        "prose_cell": None, "prose_post_eos_fraction": None,
        "prose_median_ms_per_step": None, "prose_long_cells": [],
        "warm_prefix": None, "serve_env": {}, "serve_env_digest": {},
        "serve_env_ranks_match": None, "serve_env_rank_diff": None,
        "serve_started_at": {},
        "serve_uptime_s": None, "host_state": {},
        "disarm_counts": None, "lever_disarmed": None,
        "notes": "", "partial": mode == "partial",
    }

    def log(name: str) -> str:
        p = out / name
        return p.read_text(errors="replace") if p.exists() else ""

    def last_summary(text: str):
        """JSON value after the last 'SUMMARY ' marker (indented, multiline)."""
        i = text.rfind("SUMMARY ")
        if i < 0:
            return None
        try:
            return json.JSONDecoder().raw_decode(text[i + 8:].strip())[0]
        except json.JSONDecodeError:
            return None

    if re.search(r"(?:^| )host=head(?: |$)", log("00-header.log")):
        res["host"] = "head"
    image = log("serve_image.txt").strip()
    if re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        res["serve_image"] = image
    digest = log("serve_cmd.sha256").strip()
    if re.fullmatch(r"[0-9a-f]{64}", digest):
        res["serve_cmd_digest"] = digest

    # provenance: filtered env per rank, container start, host state
    for node in ("head", "worker"):
        try:
            env = filter_env(json.loads(log(f"serve_env_{node}.json") or "null"))
        except (ValueError, RecursionError):
            env = None
        if env:
            res["serve_env"][node] = env
            res["serve_env_digest"][node] = env_digest(env)
        started = parse_time(log(f"serve_started_{node}.txt"))
        if started:
            res["serve_started_at"][node] = started.isoformat()
    if len(res["serve_env"]) == 2:
        diff = env_rank_diff(res["serve_env"]["head"], res["serve_env"]["worker"])
        res["serve_env_rank_diff"] = diff
        res["serve_env_ranks_match"] = not diff
    t0, s1 = parse_time(ts), res["serve_started_at"].get("head")
    if t0 and s1:
        res["serve_uptime_s"] = round(
            (t0 - datetime.fromisoformat(s1)).total_seconds(), 1)
    res["host_state"] = parse_host_state(log("00-host-state.log"))

    # C1 prose rates come from the validated summary, never free-form stdout.
    m = last_summary(log("01-prose.log"))
    if isinstance(m, list) and len(m) == 1 and verified_cell(m[0], "prose", 1):
        e = m[0]
        res["prose_median_tok_s"] = round(e["median_decode_tok_s"], 2)
        res["prose_runs"] = [round(v, 2) for v in e["per_stream_decode_tok_s"]]
        if "acceptance_len" in e:
            res["acceptance"] = round(e["acceptance_len"], 3)
        res["prose_cell"] = e
        res["prose_post_eos_fraction"] = e["post_eos_fraction"]
        res["prose_median_ms_per_step"] = e.get("median_ms_per_step")
    elif m is not None or mode == "complete":
        res["rejected_decode"].append("prose")

    # 2) cold prefill medians (pp phase rows)
    m = last_summary(log("02-micro.log"))
    if isinstance(m, list):
        for row in m:
            # "pp" is the pre-2026-09-24 name of pp_warm
            kind = {"pp": "", "pp_warm": "", "pp_novel": "novel_"}.get(
                row.get("phase"))
            if kind is None:
                continue
            ctx = {8192: "8k", 32768: "32k"}.get(row.get("ctx"))
            if ctx:
                res[f"prefill_{kind}{ctx}_tok_s"] = row["median_rate_tok_s"]

    # 4) MemAvailable GiB - last 'Mem:' line (free -b) per host section
    sections = re.split(r"^== (head|worker) ==$", log("03-mem.log"),
                        flags=re.MULTILINE)
    for i in range(1, len(sections) - 1, 2):
        host, body = sections[i], sections[i + 1]
        mems = [ln for ln in body.splitlines() if ln.startswith("Mem:")]
        if not mems:
            continue
        toks = mems[-1].split()  # free -b: total used free shared buff cache available
        try:
            avail_b = int(toks[-1])
        except ValueError:
            continue
        gib = round(avail_b / 1024 ** 3, 2)
        if host == "head":
            res["memavail_after_prefill_gib_head"] = gib
        elif host == "worker":
            res["memavail_after_prefill_gib_worker"] = gib

    if (out / "08-disarm.log").exists() or (out / "08-disarm.status").exists():
        counts = parse_disarm(log("08-disarm.log"))
        res["disarm_counts"] = counts
        res["lever_disarmed"] = (log("08-disarm.status").strip() != "passed"
                                 or counts is None or any(counts.values()))

    # Validate every sampled continuation against its summary.
    text = log("04-sampled-prose.log")
    m = last_summary(text)
    try:
        samples = [json.loads(payload) for payload in re.findall(r"^run=\d+ (.*)$", text, re.M)]
    except json.JSONDecodeError:
        samples = []
    if verified_cell(m, "sampled_prose", 1, samples):
        res["sampled_prose_cell"] = m
        res["sampled_prose_runs"] = [round(s["sampled_prose_tok_s"], 2) for s in samples]
        res["sampled_prose_median_tok_s"] = round(m["median_sampled_prose_tok_s"], 2)
        res["sampled_prose_post_eos_fraction"] = m["post_eos_fraction"]
        if res["acceptance"] is None and "median_acceptance_len" in m:
            res["acceptance"] = round(m["median_acceptance_len"], 3)
    elif m is not None or mode == "complete":
        res["rejected_decode"].append("sampled_prose")

    # prose_long c=1/c=2 and warm-prefix cells
    m = last_summary(log("06-prose-long.log"))
    if (isinstance(m, list) and len(m) == 2
            and all(verified_cell(x, "prose_long", c) for c, x in enumerate(m, 1))):
        res["prose_long_cells"] = m
    elif m is not None or mode == "complete":
        res["rejected_decode"].append("prose_long")
    m = last_summary(log("07-warm-prefix.log"))
    if isinstance(m, dict):
        res["warm_prefix"] = m

    if res["rejected_decode"] or res["lever_disarmed"] is not False:
        res["partial"] = True


    res["notes"] = (
        "MoE and attention layer timing requires a separate profiling session. "
        "serve_cmd_digest is SHA-256 of json.dumps(Config.Cmd). "
        "The image is identified by its Docker image ID. Environment digests "
        "and rank comparisons cover only retained numeric settings. "
        "Host state is read before the benchmarks. "
        "MemAvailable read on both nodes right after benches/micro.py ends "
        "(the final 32k novel prefill uses one output token). "
        "Only sampled prose with observed reasoning and natural EOS is scored. "
        "The prose_cell, sampled_prose_cell and prose_long_cells carry the protocol."
    )
    return res


def main() -> int:
    if sys.argv[1:] in (["filter-env"], ["digest-cmd"]):
        try:
            raw = json.loads(sys.stdin.read())
        except (ValueError, RecursionError):
            raw = None
        if sys.argv[1] == "digest-cmd":
            print(command_digest(raw))
        else:
            print(json.dumps(filter_env(raw), indent=1))
        return 0
    if sys.argv[1:] == ["count-disarms"]:
        counts = count_disarms(sys.stdin)
        print(json.dumps(counts))
        return int(not counts or any(counts.values()))
    if len(sys.argv) != 5 or sys.argv[4] not in ("complete", "partial"):
        print("usage: four_numbers_parse.py ARM TS OUTDIR MODE", file=sys.stderr)
        return 2
    arm, ts, out, mode = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", arm) or not re.fullmatch(
            r"[0-9]{4}(-[0-9]{2}){2}T[0-9]{2}(:[0-9]{2}){2}Z", ts):
        print("Invalid arm label or UTC timestamp.", file=sys.stderr)
        return 2
    res = parse(arm, ts, out, mode)
    dest = out / "four_numbers.json"
    dest.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Wrote four_numbers.json (mode={mode})")
    print(json.dumps(res, indent=2))
    if mode == "complete" and res["lever_disarmed"] is not False:
        print("Missing, failed or dirty disarm scan.", file=sys.stderr)
        return 2
    if mode == "complete" and res["rejected_decode"]:
        print("Missing or unverified decode cells. See rejected_decode.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
