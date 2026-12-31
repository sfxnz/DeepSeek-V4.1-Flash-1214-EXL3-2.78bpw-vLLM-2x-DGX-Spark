#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Measure first-token latency after a late edit through the chat gateway.

Run on an otherwise idle pair. Use the same seed, size and placement on
fresh control and candidate servers. Monitor both machines. Each run sends
the original text, a one-token change and the revised text again. The
gateway renders the actual prompts before timing. No cache salt, raw
completion IDs, forced answer or tokenization bypass is used for inference.

    python3 benches/revision.py --run --target 120000 --out revision.json

The target controls document generation. Results include the actual size,
position, prompt digests, scheduler counters and timing for each request.
This probe measures TTFT. Check answer accuracy separately with known facts.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

if __package__:
    from . import residency as rt
else:
    import residency as rt

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
T = 1.0
SAMPLING = {"domain": "prose", "temperature": T, "thinking": True}


def request(text, output):
    return {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": True, "thinking": True},
            "temperature": T, "max_tokens": output, "stream": True,
            "stream_options": {"include_usage": True}}


def render(gw, body):
    result = gw.fetch("/dsv41/render/chat", body)
    rt.check(result.get("fallback_reason") is None and result.get("thinking") is True,
             "expected the native thinking-on chat path")
    rt.check(result["max_tokens"] == body["max_tokens"]
             and math.isclose(result["sampling"]["temperature"], T, rel_tol=1e-6),
             "context exceeded or sampling protocol changed")
    ids = result["prompt_token_ids"]
    rt.check(ids and all(type(i) is int and i >= 0 for i in ids), "invalid rendered prompt")
    return ids


def edit_index(before, after):
    rt.check(len(before) == len(after), "revision changed token count")
    positions = [i for i, (old, new) in enumerate(zip(before, after)) if old != new]
    rt.check(len(positions) == 1, "expected one changed token")
    return positions[0]


def documents(gw, target, output, seed, paragraphs_after):
    qa = rt.quality_helpers()
    lead = f"River archive {seed}. The following are field notes from the estuary."
    end = ("Use the winter storm and these field notes to write a continuous lyrical essay "
           "about a riverside town and the lives of its people. Describe the physical "
           "aftermath of the storm in vivid prose. Begin in the harbor at sunrise.")
    weather = "After the winter storm, the river rose by 3 feet above the harbor wall."

    def body(count, level):
        notes = qa.filler_paragraphs(seed, count)
        notes.insert(count - paragraphs_after, weather.replace("3 feet", level + " feet"))
        return request("\n\n".join([lead, *notes, end]), output)

    # Start with a small sample. Use actual template lengths at each step.
    floor = paragraphs_after + 1
    count = max(floor, min(100, target // 100))
    lower, upper = 0, None
    while True:
        original = body(count, "3")
        ids = render(gw, original)
        n = len(ids)
        if n <= target and (target - n <= max(192, target // 200) or upper == count + 1):
            break
        if n > target:
            upper = count
            rt.check(count > floor, "target too small for the requested suffix")
            count = max(floor, lower + 1, min(count - 1, count * target // n))
        else:
            lower = count
            count = min(count * 4, max(count + 1, int(count * target / n * .995)))
            if upper is not None:
                count = min(count, upper - 1)
    revised = body(count, "8")
    edited_ids = render(gw, revised)
    position = edit_index(ids, edited_ids)
    return (rt.encoded(original), rt.encoded(revised), len(ids), position,
            [rt.digest(ids), rt.digest(edited_ids)])


def stream(lines, started, length, clock=time.monotonic):
    first = content = usage = finish = request_id = None
    reason_chars = text_chars = 0
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        rt.check(not event.get("error"), "gateway error")
        request_id = request_id or event.get("id")
        rt.check(request_id and request_id == event.get("id"), "changed response ID")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            rt.check(choice.get("index") == 0 and finish is None, "unexpected stream choice")
            delta = choice.get("delta") or {}
            reason = delta.get("reasoning_content") or delta.get("reasoning") or ""
            text = delta.get("content") or ""
            if (reason or text) and first is None:
                first = clock() - started
            if text and content is None:
                content = clock() - started
            reason_chars += len(reason)
            text_chars += len(text)
            finish = choice.get("finish_reason")
    else:
        raise rt.ProbeError("missing final event")
    rt.check(finish in ("stop", "length") and first and first > 0 and reason_chars > 0,
             "missing completion or thinking output")
    rt.check(usage and usage.get("prompt_tokens") == length and usage.get("completion_tokens", 0) > 0,
             "missing or invalid token usage")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = usage.get("prompt_cache_hit_tokens")
    rt.check(type(cached) is int and 0 <= cached < length, "cache details missing")
    return dict(response_sha256=rt.digest(request_id), ttft_s=first, content_s=content, reasoning_chars=reason_chars,
                content_chars=text_chars, finish=finish, cached=cached, uncached=length-cached,
                response_tokens=usage["completion_tokens"])


def checked_counters(before, after, length, cached):
    rt.check(not any(m["running"] or m["waiting"] for m in [before, after]), "scheduler busy")
    for key, delta in [("finished", 1), ("prompt", length), ("cached", cached), ("preemptions", 0)]:
        rt.check(after[key] - before[key] == delta, f"unexpected change in {key}")


def run(gw, engine, target, output, seed, paragraphs_after):
    a, b, size, index, hashes = documents(gw, target, output, seed, paragraphs_after)
    gc.collect()
    rows = []

    def metrics():
        return rt.metrics(engine.fetch("/metrics"))

    for label, payload in (("load", a), ("revision", b), ("repeat", b)):
        base = metrics()
        rt.check(base["running"] == base["waiting"] == 0, "another user is active")
        submitted = time.time()
        start = time.monotonic()
        with gw.request("/v1/chat/completions", payload) as resp:
            rt.check(resp.getheader("x-dsv41-gateway") == "api"
                     and resp.getheader("content-type", "").split(";", 1)[0] == "text/event-stream",
                     "expected native chat event stream")
            result = stream(resp, start, size)
        rt.check(all(x["response_sha256"] != result["response_sha256"] for x in rows),
                 "duplicate response ID")
        finished = time.time()
        while True:
            final = metrics()
            if final["finished"] > base["finished"] and not final["running"] and not final["waiting"]:
                break
            time.sleep(.1)
        hit = result["cached"]
        checked_counters(base, final, size, hit)
        rt.check(label != "load" or hit == 0, "initial prompt already cached")
        shared = index if label == "revision" else size - 1
        rt.check(not hit or (hit % 128 == 0 and hit + 64 <= shared), "invalid SWA hit")
        row = dict(**SAMPLING, **result, label=label, prompt_tokens=size,
                   submitted=submitted, finished=finished, before=base, after=final,
                   prompt_sha256=hashes[int(label != "load")])
        rows.append(row)
        print(label, size, "cached", hit, "first token (s)", round(row["ttft_s"], 4), flush=True)
    return dict(protocol="chat-revision-v1", target=target, paragraphs_after=paragraphs_after,
                seed=seed, max_tokens=output, changed_at=index, tokens_to_end=size-index, rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="submit all three requests")
    ap.add_argument("--target", type=int, required=True, help="approximate prompt length")
    ap.add_argument("--output", type=int, default=128)
    ap.add_argument("--seed", type=int, default=412149)
    ap.add_argument("--paragraphs-after", type=int, default=4)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--upstream", type=int, default=8001)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not a.run or a.out.exists() or min(a.target, a.timeout, a.output) < 1 or a.paragraphs_after < 0:
        ap.error("use --run, a new output file, positive sizes and a nonnegative suffix")
    with rt.Client(a.port, a.timeout) as gw, rt.Client(a.upstream, a.timeout) as engine:
        result = run(gw, engine, a.target, a.output, a.seed, a.paragraphs_after)
    with a.out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
