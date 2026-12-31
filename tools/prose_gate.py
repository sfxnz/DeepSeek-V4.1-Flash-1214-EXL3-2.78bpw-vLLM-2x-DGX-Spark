#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare a 1214 serve with the released checkpoint dequantized to BF16.

Only the reference command uses CUDA. See docs/PROSE_GATE.md for the
isolated job, host monitoring and the distinction from a training checkpoint.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "tools/calib"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import quality_eval  # noqa: E402
from pack_meta import PACK_REPO, SOURCE_REPO, SOURCE_REVISION  # noqa: E402

MODE = "official dequantized BF16 compute"
CORPUS = ROOT / "tests/quality/nll_passages.jsonl"
CORPUS_SHA = "f42064cdaa778ff3e5ee71eaf85ded2a8417ed6437daf62cd1a8e93f764d9281"
IDS_SHA = "40992b5f768bd85fb37b355de4f951cf94c7137d81045ff68f2b83fdf989f8ca"
START = 17  # BOS and the first 16 passage tokens are context only.
SCORED = 19812
NLL_LIMIT = 0.002
PROTOCOL = "completions/ids/teacher-forced/temperature=0/prompt_logprobs=0/v1"
SOURCE_SHA = {
    "model.safetensors.index.json": "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "tokenizer_config.json": "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547",
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "inference/config.json": "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
    "inference/engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "LICENSE": "f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040",
}
SHARDS_SHA = "c8f21582ecb87f20f487bab334dbf7a4491643b86b9a49db0d19aae440fe153f"
MAX_LAYER = 7563216600  # Largest streamed non-table layer, bytes.
SOFT_GUARD = 4 * 2**30  # GB10 memory watchdog soft threshold.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_digest(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def harness_hashes():
    return {name: digest(CALIB / name) for name in ("native.py", "refkernel.py", "stio.py")}


def corpus():
    require(digest(CORPUS) == CORPUS_SHA, "prose corpus changed")
    require(quality_eval.NLL_SKIP + 1 == START, "scoring offset changed")
    return [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines()]


def preflight(source, rehash=False):
    for name, sha in SOURCE_SHA.items():
        require(digest(source / name) == sha, f"wrong 1214 source file {name}")
    index = json.loads((source / "model.safetensors.index.json").read_bytes())
    shards = []
    for name in sorted(set(index["weight_map"].values())):
        path = source / name
        # A standard HF snapshot links to blobs named by the LFS SHA-256.
        oid = digest(path) if rehash else path.resolve(strict=True).name
        require(re.fullmatch("[a-f0-9]{64}", oid), "use --rehash for a materialized snapshot")
        shards.append((name, path.stat().st_size, oid))
    require(array_digest(shards) == SHARDS_SHA, "source shard names, sizes or digests changed")
    return {"rev": SOURCE_REVISION, "shards": len(shards), "shards_sha256": SHARDS_SHA,
            "verification": "full bytes" if rehash else "LFS names and sizes",
            "passages": len(corpus()), "scored_tokens": SCORED}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def reference_rows(hz, engine, tensor):
    rows = []
    for item in corpus():
        ids = [0] + hz.tokenizer.encode(item["text"], add_special_tokens=False)
        rows.append(engine.Row(id=item["id"], tokens=tensor(ids), domain="prose", score_start=START))
    require(array_digest([r.tokens.tolist() for r in rows]) == IDS_SHA, "1214 tokenization changed")
    head = engine.Head()
    per = {}
    # One stream per text. No variants, shared decisions, draft or EXL3 pack.
    for row in hz.run(rows, head_cb=head):
        ids = row.tokens.tolist()
        values = head.per_tok[row.id].double().tolist()
        require(len(values) == len(ids) - START and all(number(v) and v >= 0 for v in values),
                "invalid reference scores for " + row.id)
        per[row.id] = {"ids": ids, "n": len(values), "mean_nll": math.fsum(values) / len(values)}
    return per


def proc_value(path, key):
    with open(path) as f:
        for line in f:
            fields = line.split()
            if len(fields) >= 2 and fields[0].rstrip(":") == key:
                return int(fields[1])
    raise ValueError(f"missing {key}")


def reference(source, image, rehash=False):
    require(re.fullmatch("sha256:[a-f0-9]{64}", image), "expected image digest sha256:<hex>")
    require(Path("/proc/self/oom_score_adj").read_text().strip() == "500",
            "run the isolated reference with --oom-score-adj 500")
    require(1024 * proc_value("/proc/meminfo", "MemAvailable") >= SOFT_GUARD + 2 * MAX_LAYER,
            "insufficient memory for layer staging")
    source_info = preflight(source, rehash)
    sys.path.insert(0, str(CALIB))
    import torch
    import native

    start = time.monotonic()
    swap = proc_value("/proc/vmstat", "pswpout")

    class Monitored(native.Harness):
        def _tick(self, key, t0):
            super()._tick(key, t0)  # synchronizes CUDA before a pressure check
            free, total = torch.cuda.mem_get_info()
            available = 1024 * proc_value("/proc/meminfo", "MemAvailable")
            pages = proc_value("/proc/vmstat", "pswpout") - swap
            print(json.dumps({"stage": key, "cuda_used": total - free, "available": available,
                              "anon": 1024 * proc_value("/proc/self/status", "RssAnon"),
                              "pswpout_delta": pages}), file=sys.stderr, flush=True)
            require(available >= SOFT_GUARD + MAX_LAYER * (2 if pages else 1),
                    "memory pressure at synchronized reference stage")

    with torch.inference_mode():
        hz = Monitored(source, smooth=True, act_dtype=torch.bfloat16,
                       log=lambda msg: print(msg, file=sys.stderr, flush=True))
        require(hz.cfg.n_layers == 40 and hz.cfg.n_routed_experts == 384 and hz.use_engram,
                "incomplete 1214 reference")
        require(not native.FAKE_QUANT and not torch.backends.cuda.matmul.allow_tf32
                and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                "BF16 reference arithmetic mismatch")
        per = reference_rows(hz, native, torch.tensor)
        return {"ts": now(), "rev": SOURCE_REVISION, "mode": MODE, "corpus": CORPUS_SHA,
                "source": source_info, "start": START, "image": image, "torch": str(torch.__version__),
                "harness": harness_hashes(), "per_passage": per, "wall_s": time.monotonic() - start,
                "peak_allocated": torch.cuda.max_memory_allocated(),
                "peak_reserved": torch.cuda.max_memory_reserved(),
                "pswpout_delta": proc_value("/proc/vmstat", "pswpout") - swap}


def validate_ref(ref):
    require(ref["mode"] == MODE and ref["rev"] == SOURCE_REVISION and ref["corpus"] == CORPUS_SHA
            and type(ref["start"]) is int and ref["start"] == START,
            "wrong reference mode, revision, corpus or scoring offset")
    require(ref["harness"] == harness_hashes(), "reference calibration code differs from checkout")
    require(re.fullmatch("sha256:[a-f0-9]{64}", ref["image"]) and ref["torch"], "missing runtime pin")
    require(type(ref.get("pswpout_delta")) is int and ref["pswpout_delta"] == 0,
            "reference must report zero swap-out")
    if "source" in ref:  # Early 1214 runs logged the snapshot checks separately.
        source = ref["source"]
        require(source["shards_sha256"] == SHARDS_SHA and source["rev"] == SOURCE_REVISION,
                "inconsistent source manifest")
    rows = ref["per_passage"]
    require(isinstance(rows, dict) and list(rows) == [item["id"] for item in corpus()],
            "missing, reordered or extra reference rows")
    require(array_digest([r["ids"] for r in rows.values()]) == IDS_SHA, "wrong reference token IDs")
    for rid, row in rows.items():
        require(row["ids"][0] == 0 and type(row["n"]) is int and row["n"] == len(row["ids"]) - START,
                "invalid reference length for " + rid)
        require(number(row["mean_nll"]) and row["mean_nll"] >= 0, "invalid reference NLL for " + rid)
    require(sum(row["n"] for row in rows.values()) == SCORED, "wrong scored token count")


def served_row(client, rid, row):
    ids = row["ids"]
    response = client.post("/v1/completions", {"prompt": ids, "temperature": 0, "max_tokens": 1,
                                               "prompt_logprobs": 0, "return_token_ids": True})
    require(response["model"] == SOURCE_REPO and len(response["choices"]) == 1, "unexpected response")
    choice = response["choices"][0]
    scores = choice["prompt_logprobs"]
    require(array_digest(choice["prompt_token_ids"]) == array_digest(ids) and len(scores) == len(ids),
            "misaligned served tokens for " + rid)
    require(all(number(scores[i][str(ids[i])]["logprob"]) for i in range(START, len(ids))),
            "non-numeric served score for " + rid)
    lps = quality_eval.token_logprobs(scores, ids, START)
    require(len(lps) == row["n"] and all(math.isfinite(lp) and lp <= 0 for lp in lps),
            "invalid served scores for " + rid)
    return {"ids_sha256": array_digest(ids), "n": len(lps), "mean_nll": -math.fsum(lps) / len(lps),
            "logprobs": lps}


def weighted(rows):
    return math.fsum(row["mean_nll"] * row["n"] for row in rows.values()) / SCORED


def validate_provenance(pins):
    require(pins["pack"] == PACK_REPO and re.fullmatch("[a-f0-9]{40}", pins["revision"]),
            "expected an immutable EXL3 revision")
    require(re.fullmatch("sha256:[a-f0-9]{64}", pins["image"]), "expected serving image digest")
    require(type(pins["clock_lock_mhz"]) is int and pins["clock_lock_mhz"] > 0, "missing clock lock")
    require(re.fullmatch("[a-f0-9]{64}", pins["endpoint_sha256"]), "missing endpoint digest")
    require(pins["protocol"] == PROTOCOL, "wrong scoring protocol")


def serve(ref, ref_sha, url, repeats, *, pack_revision, image_id, clock_lock_mhz):
    validate_ref(ref)
    require(type(repeats) is int and repeats > 0, "need at least one complete pass")
    pins = {"pack": PACK_REPO, "revision": pack_revision, "image": image_id,
            "clock_lock_mhz": clock_lock_mhz,
            "endpoint_sha256": hashlib.sha256(url.rstrip("/").encode()).hexdigest(),
            "protocol": PROTOCOL}
    validate_provenance(pins)
    client = quality_eval.Client(url, SOURCE_REPO)
    require(SOURCE_REPO in {m["id"] for m in client.models["data"]}, "wrong model on server")
    runs = []
    for i in range(repeats):
        runs.append({rid: served_row(client, rid, row) for rid, row in ref["per_passage"].items()})
        print(f"pass {i + 1} NLL {weighted(runs[-1]):.8f}", file=sys.stderr, flush=True)
    return {"ts": now(), "capture_id": uuid.uuid4().hex, "provenance": pins,
            "model": SOURCE_REPO, "runs": runs, "corpus": CORPUS_SHA,
            "requested_repeats": repeats, "start": START, "ref_sha256": ref_sha}


def token_drift(rows, first, run):
    """Summarize changes at the same validated teacher-forced positions."""
    errors = [abs(x - y) for rid in rows
              for x, y in zip(first[rid]["logprobs"], run[rid]["logprobs"], strict=True)]
    return {"positions": len(errors), "changed": sum(x != 0 for x in errors),
            "mean_abs_dlogprob": math.fsum(errors) / len(errors),
            "max_abs_dlogprob": max(errors)}


def compare(ref, ref_sha, data, *, require_capture=False):
    validate_ref(ref)
    require(re.fullmatch("[a-f0-9]{64}", ref_sha) and data["ref_sha256"] == ref_sha,
            "served run used another reference file")
    require(data["model"] == SOURCE_REPO and data["corpus"] == CORPUS_SHA
            and type(data["start"]) is int and data["start"] == START
            and isinstance(data["runs"], list) and data["runs"], "invalid paired dataset")
    # Legacy source comparisons lack serving pins. They cannot be used as serving controls.
    capture = require_capture or "provenance" in data or "capture_id" in data
    if capture:
        require(re.fullmatch("[a-f0-9]{32}", data["capture_id"]), "missing capture ID")
        validate_provenance(data["provenance"])
    # Older campaign receipts stored the repeat count in the comparison.
    count = data.get("requested_repeats")
    if not capture and count is None and "comparison" in data:
        count = len(data["comparison"]["repeats"])
    require(type(count) is int and count == len(data["runs"]), "incomplete repeat set")
    rows = ref["per_passage"]
    ref_mean = weighted(rows)
    repeats = []
    for run in data["runs"]:
        require(isinstance(run, dict) and list(run) == list(rows), "missing, reordered or extra served rows")
        diffs = {}
        for rid, r in rows.items():
            s = run[rid]
            require(type(s["n"]) is int and s["n"] == r["n"] and s["ids_sha256"] == array_digest(r["ids"]),
                    "unpaired row " + rid)
            require(number(s["mean_nll"]) and s["mean_nll"] >= 0, "invalid served NLL for " + rid)
            if capture or "logprobs" in s:
                lps = s["logprobs"]
                require(isinstance(lps, list) and len(lps) == s["n"]
                        and all(number(lp) and lp <= 0 for lp in lps)
                        and s["mean_nll"] == -math.fsum(lps) / s["n"],
                        "inconsistent token scores for " + rid)
            diffs[rid] = math.exp(s["mean_nll"]) - math.exp(r["mean_nll"])
        worst = max(diffs, key=lambda rid: abs(diffs[rid]))
        mean = weighted(run)
        repeats.append({"nll": mean, "delta_nll": mean - ref_mean, "max_delta_ppl": max(diffs.values()),
                        "max_abs_delta_ppl": abs(diffs[worst]), "worst_abs_id": worst,
                        "pooled_delta_ppl": math.exp(mean) - math.exp(ref_mean), "passage_delta_ppl": diffs})
    # Compare the same teacher-forced positions. Equal means can hide
    # large changes of opposite sign in two token log probabilities.
    repeatability = []
    if capture:
        first = data["runs"][0]
        for i, run in enumerate(data["runs"][1:], start=2):
            repeatability.append({"repeat": i, **token_drift(rows, first, run)})
    ppl_ok = all(r["max_abs_delta_ppl"] < 0.05 for r in repeats)
    nll_ok = all(r["nll"] <= ref_mean + NLL_LIMIT for r in repeats)
    return {"ref_mode": MODE, "ref_nll": ref_mean, "n": SCORED, "passages": len(rows), "repeats": repeats,
            "versus_first_repeat": repeatability,
            "all_max_abs_delta_ppl_lt_0_05": ppl_ok, "all_prose_delta_nll_le_0_002": nll_ok,
            "pass": nll_ok}


def compare_control(ref, ref_sha, control, candidate):
    """Check serving drift separately from the quality of the pack against the source."""
    base = compare(ref, ref_sha, control, require_capture=True)
    trial = compare(ref, ref_sha, candidate, require_capture=True)
    require(control["capture_id"] != candidate["capture_id"], "candidate reuses control capture")
    require(control["provenance"] == candidate["provenance"], "different serving provenance")
    require(control["requested_repeats"] == candidate["requested_repeats"], "different repeat counts")
    repeats = []
    for i, (b, t) in enumerate(zip(base["repeats"], trial["repeats"], strict=True)):
        drift = token_drift(ref["per_passage"], control["runs"][i], candidate["runs"][i])
        repeats.append({"control_nll": b["nll"], "candidate_nll": t["nll"], "token_drift": drift,
                        "delta_nll": t["nll"] - b["nll"], "pass": t["nll"] <= b["nll"] + NLL_LIMIT})
    return {"ref_mode": "paired serving control", "n": SCORED, "passages": len(ref["per_passage"]),
            "control_capture_id": control["capture_id"], "candidate_capture_id": candidate["capture_id"],
            "ref_sha256": ref_sha, "provenance": control["provenance"], "repeats": repeats,
            "control_vs_source_pass": base["pass"], "candidate_vs_source_pass": trial["pass"],
            "pass": all(r["pass"] for r in repeats)}


def read_receipt(raw):
    def unique(items):
        record = dict(items)
        require(len(items) == len(record), "duplicate receipt keys")
        return record

    return json.loads(raw, object_pairs_hook=unique)


def save(path, data):
    text = json.dumps(data, indent=1, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("check", "reference", "serve", "compare", "compare-control"):
        p = sub.add_parser(command)
        if command in ("check", "reference"):
            p.add_argument("--source", type=Path, required=True, help="official 1214 snapshot directory")
            p.add_argument("--rehash", action="store_true", help="read and hash all 510 GB of source shards")
        else:
            p.add_argument("--reference", type=Path, required=True)
        if command in ("reference", "serve"):
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--image-id", required=True, help="container image digest sha256:<hex>")
        if command == "serve":
            p.add_argument("--url", default="http://127.0.0.1:8001")
            p.add_argument("--repeats", type=int, default=2)
            p.add_argument("--pack-revision", required=True, help="served EXL3 pack revision (40 hex digits)")
            p.add_argument("--clock-lock-mhz", required=True, type=int, help="verified GPU clock lock in MHz")
        if command in ("compare", "compare-control"):
            p.add_argument("--served", type=Path, required=True)
        if command == "compare-control":
            p.add_argument("--control", type=Path, required=True)
    args = parser.parse_args(argv)
    if hasattr(args, "out"):
        require(not args.out.exists(), "output already exists")
    if args.action == "check":
        result = preflight(args.source, args.rehash)
    elif args.action == "reference":
        ref = reference(args.source, args.image_id, args.rehash)
        validate_ref(ref)
        save(args.out, ref)
        result = {"ref_mode": MODE, "ref_nll": weighted(ref["per_passage"]), "ref_sha256": digest(args.out)}
    else:
        ref_bytes = args.reference.read_bytes()
        ref, ref_sha = read_receipt(ref_bytes), hashlib.sha256(ref_bytes).hexdigest()
        validate_ref(ref)
        if args.action == "serve":
            data = serve(ref, ref_sha, args.url, args.repeats, pack_revision=args.pack_revision,
                         image_id=args.image_id, clock_lock_mhz=args.clock_lock_mhz)
        else:
            data = read_receipt(args.served.read_bytes())
        if args.action == "compare-control":
            result = compare_control(ref, ref_sha, read_receipt(args.control.read_bytes()), data)
        else:
            result = compare(ref, ref_sha, data)
        if args.action == "serve":
            save(args.out, {**data, "comparison": result})
        result["repeats"] = [{k: v for k, v in row.items() if k != "passage_delta_ppl"}
                             for row in result["repeats"]]
    print(json.dumps(result, allow_nan=False))
    return 0 if result.get("pass", True) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, IndexError, OSError, OverflowError, RuntimeError, TypeError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(f"Invalid prose evaluation ({detail})", file=sys.stderr)
        sys.exit(2)
