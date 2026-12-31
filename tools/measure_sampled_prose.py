#!/usr/bin/env python3
"""Check sampled essay continuation at C1 with a 512-token maximum.

Uses bench_decode.py for verified thinking, natural EOS and stream timing.
Both compatibility rate fields now exclude the first completion token.
Historical forced-length runs used different sampling and arithmetic.
Only the visible answer reaches the repetition checks. No text is logged.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bench_decode as bench  # noqa: E402

PHASE = "sampled_prose"
SAMPLED_PROSE = bench.PHASES[PHASE]  # Also used by the offline routing census.
MAX_TOKENS = 512
TEMPERATURE = bench.DEFAULT_TEMPERATURE
sampled_decode_tok_s = bench.decode_rate


def prose_type_token_ratio(text: str) -> float:
    """Unique whitespace tokens over token count. A 9-word loop is ~0.02."""
    words = text.split()
    if not words:
        return 1.0
    return len(set(words)) / len(words)


def prose_ngram_diversity(text: str, ngram: int = 8) -> float:
    """Unique n-grams over window count. A rotating loop stays near 0."""
    words = text.split()
    if len(words) < ngram * 2:
        return 1.0
    windows = [
        " ".join(words[i : i + ngram]) for i in range(len(words) - ngram + 1)
    ]
    return len(set(windows)) / len(windows)


def prose_repeat_ratio(text: str, ngram: int = 8) -> float:
    """Share of n-gram windows equal to the most common window."""
    words = text.split()
    if len(words) < ngram * 2:
        return 0.0
    windows = [
        " ".join(words[i : i + ngram]) for i in range(len(words) - ngram + 1)
    ]
    top = Counter(windows).most_common(1)[0][1]
    return top / len(windows)


def prose_collapsed(text: str) -> bool:
    """True when the completion is a looping phrase, not an essay."""
    words = text.split()
    if len(words) < 32:
        return False
    return prose_type_token_ratio(text) < 0.12 or prose_ngram_diversity(text) < 0.12


def completion_body(model: str, ignore_eos: bool = False, temperature: float = TEMPERATURE) -> dict:
    return bench.completion_body(model, SAMPLED_PROSE, MAX_TOKENS, ignore_eos, temperature, phase=PHASE)


def stream_one(url: str, model: str, ignore_eos: bool = False, temperature: float = TEMPERATURE) -> dict:
    quality = {}

    def check_answer(text: str) -> None:
        quality.update(repeat_ratio=prose_repeat_ratio(text), collapsed=prose_collapsed(text))

    row = bench.stream_one(url, model, SAMPLED_PROSE, MAX_TOKENS, ignore_eos, temperature,
                           phase=PHASE, on_answer=check_answer)
    bench.verified_protocol(PHASE, [row], temperature)
    if row["reasoning_only"]:
        raise RuntimeError("no visible essay within the token budget, quality could not be verified")
    row.pop("_start")
    row.pop("_end")
    return {
        **row, **quality, "concurrency": 1,
        "sampled_prose_tok_s": row["decode_tok_s"],
        "recipe_tok_s": row["decode_tok_s"],
        "tokens_per_chunk": row["completion_tokens"] / row["chunks"],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--temperature", type=bench.temperature_arg, default=TEMPERATURE)
    args = p.parse_args(argv)
    if args.runs <= 0:
        p.error("runs must be positive")
    metrics_url = args.url.split("/v1/", 1)[0] + "/metrics"
    print(
        f"max_tokens={MAX_TOKENS} requested_temperature={args.temperature} runs={args.runs} "
        f"phase={PHASE} c=1 thinking=true domain=prose ignore_eos=false",
        flush=True,
    )
    rows = []
    for i in range(args.runs):
        before = bench.spec_counters(metrics_url)
        host = bench.host_counters()
        row = stream_one(args.url, args.model, temperature=args.temperature)
        row.update(bench.host_delta(host, bench.host_counters()))
        row.update(bench.acceptance(before, bench.spec_counters(metrics_url)))
        if row["collapsed"] or row["flags"]:
            print("Sampled prose failed the output quality check", file=sys.stderr, flush=True)
            return 2
        rows.append(row)
        print(f"run={i+1} {json.dumps(row, allow_nan=False)}", flush=True)
    rate = bench.median_key(rows, "decode_tok_s")
    summary = {
        **bench.verified_protocol(PHASE, rows, args.temperature),
        "concurrency": 1,
        "max_tokens": MAX_TOKENS,
        "n": len(rows),
        "reasoning_chunks": sum(r["reasoning_chunks"] for r in rows),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
        "post_eos_fraction": 0.0,
        "median_sampled_prose_tok_s": rate,
        "median_recipe_tok_s": rate,
        "median_ttft_s": bench.median_key(rows, "ttft_s"),
        "median_completion_tokens": bench.median_key(rows, "completion_tokens"),
    }
    accs = [r["acceptance_len"] for r in rows if "acceptance_len" in r]
    if accs:
        summary["median_acceptance_len"] = statistics.median(accs)
        summary["median_draft_acceptance_rate"] = statistics.median(
            r["draft_acceptance_rate"] for r in rows if "draft_acceptance_rate" in r
        )
    print("SUMMARY", json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
