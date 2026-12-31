#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify a visible fact through native chat after a single-token edit.

Use an idle, monitored pair and a cold original document. Each run sends
the original text, its revision and an identical repeat of the revision.
The seed controls the archive, not generation. Use --reverse on a fresh
cache to swap the two observations. Keep results from both directions.

    python3 benches/revision_answer.py --run --target 470000 --paragraphs-after 4 \
        --seed 1081371 --output 4096 --out answer.json

Times start before the HTTP request. ttft_s measures first reasoning text,
content_s measures first answer text and wall measures through stream EOF.
The visible score checks the requested measurement and excludes its alternate.
It does not assess literary quality. Only counts, digests and protocol metadata
are saved. A miss is a complete, counter-verified answer that failed this check.
"""
from __future__ import annotations

import argparse
import gc
import http.client
import json
import math
from pathlib import Path
import re
import time

if __package__:
    from . import revision as rev
else:
    import revision as rev

rt = rev.rt
TASK = ("In one vivid sentence, describe the flood in the harbor after the winter storm. "
        "Include how many feet the river rose above the harbor wall. Use the exact observation in these notes.")
NOTE = "After the winter storm, the river rose by {} feet above the harbor wall."
STAGES = ("time_to_first_token_seconds", "request_queue_time_seconds",
          "request_prefill_time_seconds", "request_prefill_kv_computed_tokens")


class Incomplete(rt.ProbeError):
    """The stream ended before a complete measurement was available."""


def documents(gw, target, output, seed, paragraphs_after, reverse=False):
    # Size the original essay first. Changing the task before sizing can change
    # the number of generated paragraphs, even at the same target and seed.
    a, b, *_ = rev.documents(gw, target, output, seed, paragraphs_after)

    def prepare(payload, height):
        body = json.loads(payload)
        message, = body["messages"]
        lead, sep, _ = message["content"].partition("Use the winter storm and these field notes")
        rt.check(sep and lead.endswith("\n\n") and lead.count(NOTE.format(height)) == 1,
                 "archive format changed")
        message["content"] = lead + TASK
        body["chat_template_kwargs"]["reasoning_effort"] = "low"
        wire = rt.encoded(body)
        info = gw.fetch("/dsv41/render/chat", json.loads(wire))
        temp = info["sampling"]["temperature"]
        rt.check(info["fallback_reason"] is None and info["thinking"] is True and info["effort"] == "low"
                 and info["image_count"] == 0 and type(info["max_tokens"]) is int and info["max_tokens"] == output
                 and type(temp) in (float, int) and temp == body["temperature"] == 1.0,
                 "native render or sampling changed")
        ids = info["prompt_token_ids"]
        rt.check(type(ids) is list and ids and all(type(i) is int and i >= 0 for i in ids),
                 "invalid rendered prompt IDs")
        return wire, ids

    original, before = prepare(a, 3)
    edited, after = prepare(b, 8)
    rt.check(original.replace(NOTE.format(3).encode(), NOTE.format(8).encode(), 1) == edited,
             "request changed outside observation")
    index = rev.edit_index(before, after)
    pair = [(original, rt.digest(before), 3), (edited, rt.digest(after), 8)]
    if reverse:
        pair.reverse()
    return (*pair, pair[1]), len(before), index


def sees(height, prose):
    # Ignore simple emphasis. Exclude signs, fractions and longer numbers.
    clean = re.sub(r"[*_~\x60]", "", prose).lower()
    measure = r"(?<![-+./\w−])(?:{}(?:\.0+)?|{})[ \t\n\r\u00a0‐‑-]*(?:feet|foot|ft\.?)(?!\w)"

    def found(n):
        return re.search(measure.format(n, "three" if n == 3 else "eight"), clean)

    return height in (3, 8) and bool(found(height)) and not found(11 - height)


def _object(pairs):
    obj = dict(pairs)
    rt.check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _invalid_number(_):
    raise rt.ProbeError("invalid JSON number")


def _events(lines):
    """The native chat endpoint emits one JSON data line and one blank line per event."""
    done = pending = False
    for raw in lines:
        if not raw.endswith(b"\n"):
            raise Incomplete("truncated event line")
        line = raw[:-1].removesuffix(b"\r")
        if not line:
            pending = False
            continue
        rt.check(not done and not pending and line.startswith(b"data:"), "unexpected event framing")
        pending = True
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        try:
            event = json.loads(data.decode(), object_pairs_hook=_object, parse_constant=_invalid_number)
        except ValueError:
            raise rt.ProbeError("malformed JSON event") from None
        rt.check(type(event) is dict and "error" not in event, "invalid or failed gateway event")
        yield event
    if not done or pending:
        raise Incomplete("missing complete terminal event")


def stream(lines, started, length, output, height, clock=time.monotonic):
    first = visible = usage = finish = response_id = None
    reason_chars = 0
    answer = []
    for event in _events(lines):
        rid = event.get("id")
        rt.check(type(rid) is str and rid.strip() and rid == (response_id or rid)
                 and event.get("model") == rev.MODEL and event.get("object") == "chat.completion.chunk",
                 "unexpected stream identity")
        response_id = rid
        choices = event.get("choices")
        rt.check(type(choices) is list and len(choices) <= 1 and usage is None, "unexpected stream choices")
        if choices:
            choice = choices[0]
            rt.check(type(choice) is dict and type(choice.get("index")) is int and choice["index"] == 0
                     and finish is None, "unexpected stream choice")
            delta = choice.get("delta")
            rt.check(type(delta) is dict and delta.keys() <= {"role", "content", "reasoning_content", "reasoning"}
                     and delta.get("role", "assistant") == "assistant"
                     and not ("reasoning" in delta and "reasoning_content" in delta),
                     "unexpected chat delta")
            reason, text = delta.get("reasoning_content", delta.get("reasoning")), delta.get("content")
            rt.check(all(x is None or type(x) is str for x in (reason, text)), "invalid delta text")
            if reason:
                rt.check(visible is None and not text, "out of order reasoning")
                if first is None:
                    first = clock() - started
                reason_chars += len(reason)
            if text:
                rt.check(first is not None, "answer preceded reasoning")
                if visible is None:
                    visible = clock() - started
                answer.append(text)
            finish = choice.get("finish_reason")
            rt.check(finish in (None, "stop", "length"), "unexpected finish")
        if event.get("usage") is not None:
            rt.check(finish is not None and type(event["usage"]) is dict, "unexpected usage event")
            usage = event["usage"]
        rt.check(choices or usage is not None, "empty stream event")
    if finish is None or usage is None:
        raise Incomplete("missing finish or usage")
    rt.check(first is not None and math.isfinite(first) and first > 0
             and (visible is None or math.isfinite(visible) and visible >= first), "invalid reasoning or timing")
    details = usage.get("prompt_tokens_details")
    tokens = usage.get("completion_tokens")
    rt.check(type(details) is dict and type(tokens) is int and tokens > 0
             and (tokens < output if finish == "stop" else tokens == output), "invalid completion budget")
    cached = details.get("cached_tokens")
    rt.check(type(cached) is int and 0 <= cached < length, "invalid cache count")
    for name, count in (("prompt_tokens", length), ("total_tokens", length + tokens),
                        ("prompt_cache_hit_tokens", cached), ("prompt_cache_miss_tokens", length - cached)):
        rt.check(type(usage.get(name)) is int and usage[name] == count, "inconsistent token usage")
    if "completion_tokens_details" in usage:
        extra = usage["completion_tokens_details"]
        rt.check(type(extra) is dict and type(extra.get("reasoning_tokens")) is int
                 and 0 < extra["reasoning_tokens"] <= tokens, "invalid thinking usage")
    text = "".join(answer)
    correct = finish == "stop" and sees(height, text)
    status = "incomplete" if finish == "length" else ("pass" if correct else "miss")
    return dict(response_sha256=rt.digest(response_id), visible_sha256=rt.digest(text),
                ttft_s=first, content_s=visible, reasoning_chars=reason_chars, content_chars=len(text),
                finish=finish, cached=cached, uncached=length - cached, response_tokens=tokens,
                expected_feet=height, correct=correct, status=status)


def ask(gw, payload, size, output, height):
    started = time.monotonic()
    with gw.request("/v1/chat/completions", payload) as response:
        rt.check(response.getheader("x-dsv41-gateway") == "api"
                 and response.getheader("content-type", "").split(";", 1)[0] == "text/event-stream",
                 "expected native chat event stream")
        row = stream(response, started, size, output, height)
    row["wall"] = time.monotonic() - started
    rt.check(math.isfinite(row["wall"]) and row["wall"] >= (row["content_s"] or row["ttft_s"]),
             "invalid end-to-end timing")
    return row


def stage_metrics(engine):
    raw = engine.fetch("/metrics")
    counters = rt.metrics(raw)
    for reason in ("stop", "length"):
        values = re.findall(r'^vllm:request_success_total\{[^\n]*\bfinished_reason="' + reason
                            + r'"[^\n]*\}[ \t]+(\S+)$', raw, re.M)
        rt.check(len(values) == 1, "missing or ambiguous finish counter")
        counters[reason] = int(float(values[0]))
    counters["stages"] = {}
    stages = {}
    for name in STAGES:
        pair = []
        for suffix in ("count", "sum"):
            values = re.findall(r"^vllm:" + name + "_" + suffix + r"(?:\{[^\n]*\})?[ \t]+(\S+)$", raw, re.M)
            if len(values) != 1:
                return counters
            try:
                value = float(values[0])
            except ValueError:
                return counters
            if not math.isfinite(value) or value < 0 or (suffix == "count" and not value.is_integer()):
                return counters
            pair.append(value)
        stages[name] = pair
    counters["stages"] = stages
    return counters


def stage_delta(before, after, size, hit, ttft):
    """Report one complete histogram observation per stage or no decomposition."""
    values = {}
    for name in STAGES:
        start, end = before["stages"].get(name), after["stages"].get(name)
        if not start or not end or end[0] - start[0] != 1 or end[1] < start[1]:
            return {}
        values[name] = end[1] - start[1]
    rt.check(values["request_prefill_kv_computed_tokens"] == size - hit, "wrong computed prompt count")
    engine = values["time_to_first_token_seconds"]
    if not 0 < engine <= ttft or values["request_queue_time_seconds"] + values["request_prefill_time_seconds"] > engine:
        return {}
    return dict(values, outside_engine_s=ttft - engine)


def checked_counters(before, after, size, row):
    rev.checked_counters(before, after, size, row["cached"])
    stopped = row["finish"] == "stop"
    # The native gateway strips the last EOS ID on a stop before counting
    # completion tokens. The engine generation counter includes that ID.
    for key, expected in (("hits", row["cached"]), ("pool_pages", 0), ("stop", int(stopped)),
                          ("length", int(not stopped)), ("output", row["response_tokens"] + int(stopped))):
        rt.check(after[key] - before[key] == expected, "inconsistent " + key + " counter")


def run(gw, engine, target=470000, output=4096, seed=1081371, paragraphs_after=4, reverse=False):
    rows = []
    result = dict(protocol="chat-revision-answer-v1", target=target, seed=seed, paragraphs_after=paragraphs_after,
                  max_tokens=output, reverse=reverse, rows=rows)
    label = "render"
    try:
        cases, size, index = documents(gw, target, output, seed, paragraphs_after, reverse)
        result.update(changed_at=index, tokens_to_end=size - index)
        gc.collect()
        for label, (payload, sha, height) in zip(("original", "edit", "repeat"), cases, strict=True):
            before = stage_metrics(engine)
            rt.check(before["running"] == before["waiting"] == 0, "scheduler busy")
            if rows:
                rt.check(all(before[k] == rows[-1]["after"][k] for k in (*rt.COUNTERS, "pool_pages")),
                         "engine counters changed between requests")
            submitted = time.time()
            row = ask(gw, payload, size, output, height)
            ended = time.time()
            rt.check(all(r["response_sha256"] != row["response_sha256"] for r in rows), "duplicate response ID")
            while True:
                after = stage_metrics(engine)
                if after["finished"] > before["finished"] and not after["running"] and not after["waiting"]:
                    break
                time.sleep(.1)
            hit = row["cached"]
            checked_counters(before, after, size, row)
            rt.check(label != "original" or hit == 0, "original prompt already cached")
            shared = index if label == "edit" else size - 1
            rt.check(not hit or hit % 128 == 0 and hit + 64 <= shared, "unsafe prefix hit")
            stages = stage_delta(before, after, size, hit, row["ttft_s"])
            rows.append(dict(**rev.SAMPLING, requested_temperature=1.0, effective_temperature=1.0,
                             effort="low", label=label, max_tokens=output, requested=target, n=size, edit=index,
                             sha=sha, submitted=submitted, ts=ended, before=before, after=after,
                             stage_delta=stages, **row))
        result["status"] = next((s for s in ("incomplete", "miss") if any(r["status"] == s for r in rows)), "pass")
    except (Incomplete, TimeoutError, http.client.IncompleteRead, ConnectionError):
        result.update(status="incomplete", failed_at=label, failure="incomplete request")
    except rt.ProbeError as exc:
        if str(exc) in ("wave timed out", "wave cancelled"):
            result.update(status="incomplete", failed_at=label, failure="request deadline reached")
        else:
            result.update(status="failed", failed_at=label, failure=str(exc))
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError, OSError, http.client.HTTPException):
        result.update(status="failed", failed_at=label, failure="invalid evidence or transport failure")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="submit all three loopback requests")
    ap.add_argument("--target", type=int, default=470000)
    ap.add_argument("--output", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=1081371)
    ap.add_argument("--paragraphs-after", type=int, default=4)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--upstream", type=int, default=8001)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if (not a.run or a.out.exists() or min(a.target, a.output, a.timeout) <= 0 or a.paragraphs_after < 0
            or not all(0 < p <= 65535 for p in (a.port, a.upstream))):
        ap.error("use --run, a new output file, positive sizes, valid ports and a nonnegative suffix")
    with a.out.open("x") as out:
        with rt.Client(a.port, a.timeout) as gw, rt.Client(a.upstream, a.timeout) as engine:
            result = run(gw, engine, a.target, a.output, a.seed, a.paragraphs_after, a.reverse)
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(result["status"], len(result["rows"]), "verified rows")
    return {"pass": 0, "miss": 1}.get(result["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
