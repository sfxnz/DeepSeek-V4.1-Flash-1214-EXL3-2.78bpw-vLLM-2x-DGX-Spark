#!/usr/bin/env python3
"""Measure prefill at fixed context lengths with one output token per request.

For each context length L in CONTEXTS:
  pp_warm@L : one fresh ~L-token repo-text prompt, max_tokens=1, stream.
          Prefill tok/s = prompt_tokens / TTFT. (TTFT includes one verify
          step; constant across configs, so comparisons are clean.) Repo text
          reuses the same n-grams every run, so Engram rows are page-cache
          warm. Historical "pp" rows are this cell.
  pp_novel@L: same, on seeded pseudo-word text (corpus novel=True):
          mostly-cold Engram (fresh word 3-grams per seed; the pseudo-words
          tokenize into short syllable pieces, so many token 2-grams repeat
          across seeds and those rows can be warm).
Generate fresh documents per run and retry prefix cache hits.

DSpark acceptance is read from /metrics deltas when speculative decoding
is enabled.

Run pp_warm then pp_novel at each context. For sampled prose decode use
python3 bench_decode.py --phase prose_long --distinct --concurrency 1 4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from bench_decode import acceptance, spec_counters  # noqa: E402
from corpus import (build_doc, char_ratio, make_tokenizer,  # noqa: E402
                    novel_segments, trim_to_tokens)

CHAT_KWARGS = {"thinking": False, "reasoning_effort": "low"}


def stream_once(url, model, prompt, max_tokens, timeout):
    if type(max_tokens) is not int or max_tokens != 1:
        raise ValueError("prefill measures only the first token, use bench_decode.py for decode")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
        "chat_template_kwargs": CHAT_KWARGS,
    }).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    t0 = time.perf_counter()
    first = None
    usage = {}
    done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            ev = json.loads(payload)
            if ev.get("error"):
                raise RuntimeError("server returned a prefill error")
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    if first is None:
                        first = time.perf_counter()
    t1 = time.perf_counter()
    if not done or first is None:
        raise RuntimeError("incomplete one-token prefill stream")
    prompt_tokens = usage.get("prompt_tokens")
    if (type(prompt_tokens) is not int or prompt_tokens < 1
            or type(usage.get("completion_tokens")) is not int or usage["completion_tokens"] != 1):
        raise RuntimeError("invalid one-token prefill usage")
    details = usage.get("prompt_tokens_details") or {}
    # The gateway uses DeepSeek's field. Direct vLLM uses the nested field.
    cached = usage.get("prompt_cache_hit_tokens", details.get("cached_tokens"))
    if cached is not None and (type(cached) is not int or not 0 <= cached <= prompt_tokens):
        raise RuntimeError("invalid prefix cache token count")
    return {
        "ttft_s": first - t0,
        "wall_s": t1 - t0,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "completion_tokens": 1,
    }


def fresh_doc(target, ratio, tok, seed, novel=False):
    doc = build_doc(target, ratio, seed=seed, novel=novel)
    # build_doc sizes from a 40-segment ratio sample and can land ~6% short;
    # give trim_to_tokens extra segments to top the doc up to [0.97, 1.0]x.
    extra = (novel_segments(seed * 1000 + 999, 256) if novel
             else build_doc(target, ratio, seed=-seed - 1).split("\n\n"))
    doc = trim_to_tokens(doc, target, tok, ratio=ratio, more_segs=extra)
    return doc, tok(doc)


def main() -> int:
    p = argparse.ArgumentParser(description="Cold prefill only. Run bench_decode.py for sampled prose decode.",
                                allow_abbrev=False)
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--contexts", type=int, nargs="+",
                   default=[512, 4096, 16384, 65536])
    p.add_argument("--tg-tokens", type=int, help=argparse.SUPPRESS)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args()
    if args.tg_tokens is not None:
        p.error("--tg-tokens was retired. Use python3 bench_decode.py --phase prose_long --distinct")
    if min(*args.contexts, args.runs, args.timeout) <= 0:
        p.error("contexts, runs and timeout must be positive")

    tok = make_tokenizer(args.url.rsplit("/v1", 1)[0], args.model)
    ratios = {False: char_ratio(tok), True: char_ratio(tok, novel=True)}
    metrics_url = args.url.split("/v1/", 1)[0] + "/metrics"
    rows = []
    # Fresh docs every invocation: the prefix cache makes any repeated
    # prompt a near-free prefill, which would poison pp numbers.
    base_seed = (time.time_ns() // 1000) % (1 << 30)
    seed = base_seed
    for ctx in args.contexts:
        for phase in ("pp_warm", "pp_novel"):
            novel = phase == "pp_novel"
            per = []
            for r in range(args.runs):
                seed += 1
                doc, ntok = fresh_doc(ctx, ratios[novel], tok, seed, novel)
                before = spec_counters(metrics_url)
                for attempt in range(4):
                    res = stream_once(args.url, args.model, doc, 1, args.timeout)
                    if not res["cached_tokens"]:
                        break
                    if attempt == 3:
                        raise RuntimeError("prefix cache hits persisted across fresh prefill documents")
                    print(f"  prefix cache hit ({res['cached_tokens']} cached tokens), "
                          f"fresh doc, attempt {attempt+2}", flush=True)
                    seed += 1
                    doc, ntok = fresh_doc(ctx, ratios[novel], tok, seed, novel)
                rate = res["prompt_tokens"] / res["ttft_s"]
                acc = acceptance(before, spec_counters(metrics_url))
                per.append({**res, "doc_tokens": ntok, "rate": rate, **acc})
                print(f"ctx={ctx} {phase} run={r+1} doc={ntok} "
                      f"ttft={res['ttft_s']:.2f}s rate={rate:.1f} tok/s "
                      f"acc={acc.get('acceptance_len', '-')}", flush=True)
            rows.append({
                "ctx": ctx, "phase": phase,
                "median_rate_tok_s": round(statistics.median(
                    x["rate"] for x in per), 1),
                "median_ttft_s": round(statistics.median(
                    x["ttft_s"] for x in per), 2),
                "doc_tokens": per[0]["doc_tokens"],
                "cache_miss_verified": all(x["cached_tokens"] == 0 for x in per),
                "acceptance_len": round(statistics.median(
                    [x.get("acceptance_len", 0) or 0 for x in per]), 2),
                "runs": len(per),
            })
    print("SUMMARY", json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
