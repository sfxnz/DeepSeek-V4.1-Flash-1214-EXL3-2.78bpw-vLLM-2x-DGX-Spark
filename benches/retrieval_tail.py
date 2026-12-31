#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check cold, exact 1214 retrieval across short final prefill chunks.

Use an otherwise idle, monitored pair. Give the expected number of new
prompt tokens per full chunk with --chunk-tokens. The default assumes
2,044 prompt tokens on a 2,048-token batch with DSpark. Use 6,140 for
an isolated prefill with a 6,144-token batch and the same four reserved
positions. The direct API cannot verify the schedule or graph selection.

    python3 benches/retrieval_tail.py --run --chunk-tokens 6140 --out tails.json
    python3 benches/retrieval_tail.py --run --cases cases.json --port 8001

The sweep starts at two full chunks and adds 0 through 34, 64 and 65
tokens. At 2,044 tokens per chunk this spans 4,088 through 4,122 plus
4,152 and 4,153. To replace the sweep, supply a JSON array like
[{"prompt_tokens":4096,"seed":42,"depth":0.5}]. Each request uses a new cache
salt. A length finish counts as a miss. Exit 0 for all exact, 1 for misses,
or 2 for invalid inputs or incomplete evidence. This tool measures quality
only. It never launches, changes or stops the server.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import signal
import threading
import time
import uuid

if __package__:
    from . import residency as rt
else:
    import residency as rt

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
CHUNK = 2044
OFFSETS = (*range(35), 64, 65)


def case_list(args):
    if args.cases is None:
        seed = rt.DEFAULT_SEED if args.seed is None else args.seed
        depth = 0.5 if args.depth is None else args.depth
        data = [dict(prompt_tokens=2 * args.chunk_tokens + i, seed=seed, depth=depth) for i in OFFSETS]
    else:
        if args.seed is not None or args.depth is not None:
            raise ValueError("case list already defines seed and depth")
        data = json.loads(args.cases.read_bytes())
    if not isinstance(data, list) or not data:
        raise ValueError("expected a nonempty array")
    for case in data:
        if (not isinstance(case, dict) or set(case) != {"prompt_tokens", "seed", "depth"}
                or type(case["prompt_tokens"]) is not int or case["prompt_tokens"] <= 0
                or type(case["seed"]) is not int or type(case["depth"]) not in (int, float)
                or not 0 <= case["depth"] <= 1):
            raise ValueError("invalid retrieval case")
    return data


def read_stream(lines, prompt, limit, model):
    """Verify raw token IDs and terminal usage before removing the final EOS."""
    ids = []
    stream = finish = usage = None
    echoed = done = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        rt.check(not done and line.startswith(b"data:"), "invalid completion framing")
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        event = json.loads(data)
        rt.check(isinstance(event, dict) and not event.get("error"), "server reported a stream error")
        if stream is None:
            stream = event.get("id")
        rt.check(isinstance(stream, str) and stream and event.get("id") == stream
                 and event.get("model", model) == model, "unexpected stream identity")
        choices = event.get("choices")
        if event.get("usage") is not None:
            rt.check(usage is None and finish is not None and choices == [], "unexpected usage event")
            usage = event["usage"]
            continue
        rt.check(finish is None and isinstance(choices, list) and len(choices) == 1,
                 "unexpected number of choices")
        choice = choices[0]
        rt.check(isinstance(choice, dict) and type(choice.get("index")) is int
                 and choice["index"] == 0, "invalid choice index")
        echo = choice.get("prompt_token_ids")
        if echo is not None:
            rt.check(not echoed and echo == prompt and all(type(i) is int for i in echo),
                     "duplicate or incorrect prompt echo")
            echoed = True
        tokens = choice.get("token_ids")
        if tokens is not None:
            rt.check(isinstance(tokens, list) and all(type(i) is int and i >= 0 for i in tokens),
                     "invalid generated IDs")
            ids.extend(tokens)
            rt.check(len(ids) <= limit, "too many generated IDs")
        finish = choice.get("finish_reason")
    rt.check(done and echoed and ids and isinstance(usage, dict), "missing DONE, prompt echo, IDs or usage")
    for key, count in (("prompt_tokens", len(prompt)), ("completion_tokens", len(ids)),
                       ("total_tokens", len(prompt) + len(ids))):
        rt.check(type(usage.get(key)) is int and usage[key] == count, "inconsistent " + key)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    rt.check(type(cached) is int and cached == 0, "cached prompt or missing cache details")
    rt.check(rt.EOS_ID not in ids[:-1], "tokens after EOS")
    rt.check((finish == "stop" and ids[-1] == rt.EOS_ID)
             or (finish == "length" and len(ids) == limit), "invalid finish reason or length")
    return rt.digest(stream), ids, finish


def verify_metrics(first, last, prompt, output):
    rt.check(not any(m[k] for m in (first, last) for k in ("running", "waiting")), "engine busy")
    expected = dict(finished=1, prompt=prompt, output=output, preemptions=0, hits=0, cached=0, pool_pages=0)
    for key, value in expected.items():
        rt.check(last[key] - first[key] == value, "unexpected counter change in " + key)


def check_case(client, args, case, qa, previous):
    model, n, limit = args.model, case["prompt_tokens"], args.max_tokens
    prompt, code, offset = rt.make_prompt(client.fetch, qa, model, n, limit, case["seed"], case["depth"])
    rt.check(len(prompt) == n and 0 < offset < n, "invalid generated prompt")
    rt.check_idle_api(client)
    first = rt.metrics(client.fetch("/metrics"))
    rt.check(first["running"] == first["waiting"] == 0, "engine already in use")
    if previous is not None:
        rt.check(all(first[k] == previous[k] for k in (*rt.COUNTERS, "pool_pages")),
                 "counters changed between cases")
    rt.check(rt.page_floor(n + limit) < first["pool_pages"], "prompt exceeds the packed KV pool")
    body = dict(model=model, prompt=prompt, temperature=0, max_tokens=limit,
                cache_salt=uuid.uuid4().hex, stream=True, stream_options={"include_usage": True},
                add_special_tokens=False, return_token_ids=True)
    with client.request("/v1/completions", rt.encoded(body)) as response:
        stream, ids, finish = read_stream(response, prompt, limit, model)
    # The final usage packet can precede publication of the scheduler counters.
    while True:
        last = rt.metrics(client.fetch("/metrics"))
        rt.check(last["preemptions"] == first["preemptions"], "unexpected preemption")
        if last["finished"] != first["finished"] and not last["running"] and not last["waiting"]:
            break
        time.sleep(min(0.1, client.remaining()))
    verify_metrics(first, last, n, len(ids))
    rt.check_idle_api(client)
    answer = ids[:-1] if ids[-1] == rt.EOS_ID else ids
    text = client.fetch("/detokenize", dict(model=model, tokens=answer))["prompt"] if answer else ""
    normalized = text.strip()
    return dict(**case, expected_tail_rows=(n - 1) % args.chunk_tokens + 1, note_start=offset,
                stream_sha256=stream, prompt_sha256=rt.digest(prompt), output_sha256=rt.digest(ids),
                answer_sha256=rt.digest(normalized), expected_sha256=rt.digest(code),
                cached_tokens=0, completion_tokens=len(ids), finish=finish,
                exact=finish == "stop" and normalized == code), last


def run(args, cases):
    rows, seen = [], set()
    previous = error = None
    try:
        qa = rt.quality_helpers()
        for case in cases:
            with rt.Client(args.port, args.timeout) as client:
                if not rows:
                    models = client.fetch("/v1/models")["data"]
                    rt.check(len(models) == 1 and models[0]["id"] == args.model,
                             "unexpected model on direct listener")
                    context = models[0].get("max_model_len")
                    if context is not None:
                        rt.check(max(c["prompt_tokens"] for c in cases) + args.max_tokens <= context,
                                 "case exceeds served context length")
                row, previous = check_case(client, args, case, qa, previous)
                client.remaining()
            rt.check(row["stream_sha256"] not in seen, "duplicate response ID")
            seen.add(row["stream_sha256"])
            rows.append(row)
    except Exception as exc:
        # Never print request bodies, provider exceptions, or generated text.
        error = str(exc) if isinstance(exc, rt.ProbeError) else type(exc).__name__
    exact = sum(row["exact"] for row in rows)
    target = [row for row in rows if 5 <= row["expected_tail_rows"] <= 24]
    summary = dict(passed=error is None and exact == len(cases), complete=error is None,
                   requested=len(cases), checked=len(rows), exact=exact, misses=len(rows) - exact,
                   length_finishes=sum(row["finish"] == "length" for row in rows),
                   prompt_tokens=sum(row["prompt_tokens"] for row in rows),
                   completion_tokens=sum(row["completion_tokens"] for row in rows),
                   expected_tail_5_24=dict(checked=len(target), exact=sum(row["exact"] for row in target)))
    if error is not None:
        summary["error"] = error
    return dict(summary=summary, model_sha256=rt.digest(args.model), cases_sha256=rt.digest(cases),
                assumed_chunk_tokens=args.chunk_tokens, max_tokens=args.max_tokens, temperature=0, results=rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--run", action="store_true", required=True, help="send real local requests")
    p.add_argument("--port", type=int, default=8001, help="direct loopback vLLM port")
    p.add_argument("--model", default=MODEL, help="expected served model name")
    p.add_argument("--cases", type=Path, help="JSON list replacing the default sweep")
    p.add_argument("--chunk-tokens", type=int, default=CHUNK,
                   help="assumed full prefill chunk size, controls expected labels and default sweep")
    p.add_argument("--seed", type=int, help="archive seed for the default sweep")
    p.add_argument("--depth", type=float, help="requested needle depth, default 0.5")
    p.add_argument("--max-tokens", type=int, default=32, help="answer budget including EOS")
    p.add_argument("--timeout", type=float, default=600, help="deadline per case in seconds")
    p.add_argument("--out", type=Path, help="new JSON file for redacted evidence")
    args = p.parse_args(argv)
    if not (0 < args.port < 65536 and args.model.strip() and args.max_tokens > 0 and args.chunk_tokens > 0
            and math.isfinite(args.timeout) and 0 < args.timeout <= threading.TIMEOUT_MAX):
        p.error("invalid model, port, answer budget, chunk size or timeout")
    try:
        cases = case_list(args)
    except (OSError, ValueError, RecursionError):
        p.error("invalid cases, seed or depth configuration")
    try:
        with args.out.open("x") if args.out else nullcontext() as out:
            receipt = run(args, cases)
            if out:
                print(json.dumps(receipt, indent=2, allow_nan=False), file=out)
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        print("RETRIEVAL " + json.dumps(dict(passed=False, complete=False, error=type(exc).__name__)))
        return 2
    summary = receipt["summary"]
    print("RETRIEVAL " + json.dumps(summary, allow_nan=False))
    return 0 if summary["passed"] else 1 if summary["complete"] else 2


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
