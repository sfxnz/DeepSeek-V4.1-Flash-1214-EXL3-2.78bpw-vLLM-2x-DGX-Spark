#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
r"""Measure one uncached, overlapping decode wave on the 1214 FP8 packed serve.

Run on the head against an otherwise idle direct vLLM listener. Check memory
headroom on both nodes first. This client neither manages nor stops the server.
Port 8001 is the direct listener behind the default gateway. With the gateway
disabled, use 8000. A run can occupy the whole KV pool and pressure both hosts.

    python3 benches/residency.py --run --concurrency 4 --prompt-tokens 12288 \
        --output-tokens 512 --out wave.json

The answer before the first EOS token is decoded and scored exactly after trimming
outer whitespace. Literal text that spells the EOS marker has no special status.
Ignoring EOS keeps the streams decoding beyond that answer. This is a capacity
probe, unsuitable for prose throughput or output quality qualification.

All lengths count tokens, including chat formatting. The newest output token may
still need processing. At a qualifying scrape, count only earlier tokens already
seen by this client, less one per stream. This assumes ordered, append-only output
and no preemption, prefix reuse or KV transfer. Prometheus and SSE can lag and
are not an atomic device snapshot. Require two distinct generation updates
with intervening progress on every stream. Missing evidence is inconclusive.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import concurrent.futures as cf
import contextlib
import hashlib
import http.client
import importlib.util
from itertools import chain
import json
import math
from pathlib import Path
import re
import signal
import socket
import threading
import time
import uuid

EOS_ID = 1  # 1214 control ID, also pinned in tools/api_gateway_fixtures.py.
PAGE_BYTES = 46080  # e23 packed FP8 on each rank
DEFAULT_SEED = 180800
COUNTERS = {
    "preemptions": "num_preemptions_total",
    "hits": "prefix_cache_hits_total",
    "cached": "prompt_tokens_cached_total",
    "prompt": "prompt_tokens_total",
    "output": "generation_tokens_total",
    "finished": "request_success_total",
}
GAUGES = {"running": "num_requests_running", "waiting": "num_requests_waiting",
          "kv": "kv_cache_usage_perc"}


class ProbeError(Exception):
    """Messages are safe to display. Never include raw server data."""

    def __init__(self, message, *, preemptions=None):
        super().__init__(message)
        self.preemptions = preemptions


def check(condition, message):
    if not condition:
        raise ProbeError(message)


def encoded(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


class Client:
    """One deadline for prompt preparation, all streams and metrics.

    Track actual sockets, including ones handed off to HTTPResponse on a
    Connection: close response. Shutting down the sockets unblocks readers
    on timeout or peer failure, even inside an incomplete SSE event.
    """

    def __init__(self, port, timeout):
        self.port = port
        self.deadline = time.monotonic() + timeout
        self.timer = threading.Timer(timeout, self.cancel)
        self.lock = threading.Lock()
        self.active = set()
        self.cancelled = False

    def __enter__(self):
        self.timer.start()
        return self

    def __exit__(self, *_):
        self.timer.cancel()
        self.cancel()
        self.timer.join()

    def cancel(self):
        with self.lock:
            self.cancelled = True
            for sock in self.active:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        check(seconds > 0, "wave timed out")
        check(not self.cancelled, "wave cancelled")
        return seconds

    @contextlib.contextmanager
    def request(self, path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.remaining())
        sock = None
        try:
            conn.connect()
            sock = conn.sock
            with self.lock:
                self.remaining()
                self.active.add(sock)
            conn.request("GET" if payload is None else "POST", path, payload,
                         {"Content-Type": "application/json"})
            with conn.getresponse() as reply:
                check(reply.status == 200, f"{path} returned HTTP {reply.status}")
                yield reply
        finally:
            with self.lock:
                self.active.discard(sock)
            conn.close()

    def fetch(self, path, body=None):
        with self.request(path, None if body is None else encoded(body)) as reply:
            return reply.read().decode() if path == "/metrics" else json.load(reply)


def metrics(text, *, plans=None):
    """Accept the pinned vLLM single-engine Prometheus exposition."""
    result = {}
    for key, name in {**GAUGES, **COUNTERS}.items():
        vals = [float(v) for v in re.findall(
            rf"^vllm:{name}(?:\{{[^\n]*\}})?[ \t]+(\S+)$", text, re.M)]
        # request_success_total has a series for each completion reason.
        check(vals and (len(vals) == 1 or key == "finished"), "missing or ambiguous " + name)
        check(all(math.isfinite(v) and v >= 0 and (v <= 1 if key == "kv" else v.is_integer())
                  for v in vals), "invalid " + name)
        result[key] = vals[0] if key == "kv" else int(sum(vals))
    info = re.findall(r'^vllm:cache_config_info\{([^\n]*)\} 1(?:\.0)?$', text, re.M)
    check(len(info) == 1, "expected one engine cache configuration")
    labels = dict(re.findall(r'(?:^|,)(\w+)="([^"]*)"', info[0]))
    check(all(labels.get(k, "").isdecimal() for k in ("num_gpu_blocks", "kv_cache_memory_bytes")),
          "missing cache block count or byte budget")
    pages = int(labels["num_gpu_blocks"])
    budget = int(labels["kv_cache_memory_bytes"])
    check(labels.get("kv_offloading_size") == "None", "need KV offloading disabled")
    check(labels.get("block_size") == "64" and pages > 1 and pages == budget // PAGE_BYTES and
          labels.get("cache_dtype") in {"fp8", "fp8_ds_mla"}, "expected packed e23 FP8 KV")
    if plans is not None:
        plans.add((pages, labels.get("kv_cache_max_concurrency"), labels.get("kv_cache_size_tokens")))
    result["pool_pages"] = pages
    # V1 BlockPool.get_usage excludes the null page.
    result["live_pages"] = round(result["kv"] * (pages - 1))
    return result


def full_window_plan(plans, limit, n):
    """Invert the e23 planner only when every scrape reports the same exact quote."""
    if len(plans) != 1 or type(limit) is not int or limit <= 0:
        return None
    pages, ratio, tokens = next(iter(plans))
    try:
        # v1/core/kv_cache_utils.py uses pool pages / whole pages per
        # max-length request. Rounded log text cannot support this inversion.
        ratio, tokens = float(ratio), int(tokens)
        charge = round(pages / ratio)
        if charge < 1 or pages / charge != ratio or int(ratio * limit) != tokens:
            return None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    needed = 1 + n * charge  # one shared null page
    return dict(window_tokens=limit, planner_tokens=tokens, pages_each=charge,
                pages_with_null=needed, spare_pages=pages-needed)


def quality_helpers():
    path = Path(__file__).resolve().parents[1] / "tests/quality_eval.py"
    spec = importlib.util.spec_from_file_location("residency_quality", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_prompt(fetch, qa, model, length, generation, seed, depth):
    name, code = qa.needle_code(seed)
    header = f"Archive {seed}. Field notes follow."
    question = f"What is the vault code assigned to {name}? Reply with only the code."
    note = f"The vault code assigned to {name} is {code}. It was never written down again."

    def tokens(**kwargs):
        data = fetch("/tokenize", {"model": model, **kwargs})
        check(length + generation <= data["max_model_len"], "total exceeds served context length")
        ids = data["tokens"]
        check(ids and data["count"] == len(ids) and all(type(i) is int and i >= 0 for i in ids),
              "invalid tokenization")
        return ids

    # Prepare one complete chat turn with the same seeded paragraph generator
    # used by the recipe's needle suite. The server accepts oversized inputs
    # to /tokenize. Only the final exact-length prompt is submitted for inference.
    n = max(4, length // 98)
    low, high = 0, None
    while True:
        paragraphs = qa.filler_paragraphs(seed, n)
        text = qa.needle_doc(paragraphs, depth, name, code, header) + "\n\n" + question
        full = tokens(messages=[{"role": "user", "content": text}],
                      add_generation_prompt=True, chat_template_kwargs=qa.CHAT_KWARGS)
        if len(full) >= length:
            if len(full) <= length * 1.08 or n == low + 1:
                break
            high = n
            n = min(high - 1, max(low + 1, math.ceil(n * length / len(full))))
        else:
            low = n
            n = max(low + 1, math.ceil(n * length / len(full)))
            if high is not None:
                n = min(n, high)
    # Recover the actual control-token frame rather than spelling special
    # tokens into the user message or stitching together tokenized fragments.
    rendered = fetch("/detokenize", {"model": model, "tokens": full})["prompt"]
    begin, body, end = rendered.partition(text)
    check(begin and body and end, "chat template did not preserve the document")
    del paragraphs, text, body, rendered
    start_text, end_text = begin + header, question + end
    first = len(tokens(prompt=start_text, add_special_tokens=False))
    last = length - len(tokens(prompt=end_text, add_special_tokens=False))
    check(first < last, "prompt too short for chat boundaries")
    # Find the protected token span once. Terminal punctuation may be
    # joined to the paragraph separator, so match up to the last word.
    needle = tokens(prompt=note.removesuffix("."), add_special_tokens=False)
    offset = next((i for i, token in enumerate(full)
                   if token == needle[0] and full[i:i + len(needle)] == needle), None)
    check(offset is not None, "cannot locate the original needle tokens")

    # Trim away from the needle. Prefer keeping a full 128-token compressed
    # page at each end when there is room. If a join changes BPE segmentation,
    # move the cut within the same document, keeping the seed and length fixed.
    excess = len(full) - length
    if depth <= .5:
        pos = min(last, max(first, length - 128)) if length >= 256 else last
        cuts = chain(range(pos, first - 1, -1), range(pos + 1, last + 1))
    else:
        pos = max(first, min(last, 128)) if length >= 256 else first
        cuts = chain(range(pos, last + 1), range(pos - 1, first - 1, -1))
    for cut in cuts:
        if excess and cut < offset + len(needle) and cut + excess > offset:
            continue
        ids = full[:cut] + full[cut + excess:]
        rendered = fetch("/detokenize", {"model": model, "tokens": ids})["prompt"]
        if (rendered.startswith(start_text) and rendered.endswith(end_text)
                and rendered.count(code) == rendered.count(note) == 1
                and tokens(prompt=rendered, add_special_tokens=False) == ids):
            return ids, code, offset - excess if cut < offset else offset
        if not excess:
            break
    raise ProbeError("no canonical prompt preserving the needle and chat boundaries")


def parse_stream(lines, prompt_sha, length, generation, now):
    """e23 sends one JSON object per data line, potentially many tokens per event."""
    steps, ids = [], []
    stream_id = echo = usage = finish = None
    for raw in lines:
        if not raw.startswith(b"data:"):
            continue
        t = now()
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        check(not event.get("error"), "server reported a stream error")
        if stream_id is None:
            stream_id = event["id"]
        check(stream_id and stream_id == event["id"], "inconsistent stream ID")
        if event.get("usage") and not event["choices"]:
            check(usage is None and finish is not None, "unexpected usage event")
            usage = event["usage"]
        for choice in event["choices"]:
            check(choice["index"] == 0 and finish is None, "unexpected completion choice")
            if choice.get("prompt_token_ids") is not None:
                check(echo is None, "duplicate prompt echo")
                echo = digest(choice.pop("prompt_token_ids"))
            delta = choice.get("token_ids") or []
            if delta:
                check(all(type(i) is int and i >= 0 for i in delta), "invalid output token IDs")
                ids.extend(delta)
                steps.append((t, len(ids)))
            finish = choice.get("finish_reason")
    else:
        raise ProbeError("stream ended before DONE")
    check(finish == "length" and echo == prompt_sha and len(ids) == generation,
          "wrong completion length, finish reason or prompt echo")
    check(usage and type(usage.get("prompt_tokens")) is int and usage["prompt_tokens"] == length
          and type(usage.get("completion_tokens")) is int and usage["completion_tokens"] == generation,
          "missing or inconsistent usage")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    check(type(cached) is int and cached == 0, "cached prompt or missing cache details")
    # A literal rendering of the delimiter can occur before a real control
    # token. Decode the original IDs only, after the measured wave completes.
    eos = ids.index(EOS_ID) if EOS_ID in ids else None
    row = dict(stream_sha256=digest(stream_id), prompt_sha256=prompt_sha,
               output_sha256=digest(ids), prompt_tokens=length, output_tokens=len(ids),
               cached_tokens=cached, first_s=steps[0][0], last_s=steps[-1][0], steps=steps,
               eos_seen=eos is not None)
    return row, ids[:eos] if eos is not None else []


def exact_answer(fetch, model, prefix, code):
    if not prefix:
        return False
    answer = fetch("/detokenize", {"model": model, "tokens": prefix})["prompt"]
    return answer.strip() == code


def page_floor(tokens):
    # Four compressed sources only. Omit rings, SWA and outstanding drafts.
    return 3 * ((tokens + 127) // 128) + (tokens + 63) // 64


def assess(cells, samples, n, prompt, generation):
    """Separate the observed resident set from each stream's eventual length."""
    check(len(cells) == n and len({c["stream_sha256"] for c in cells}) == n,
          "missing or duplicate responses")
    check(len({c["prompt_sha256"] for c in cells}) == n, "duplicate prompts")
    first, last = samples[0], samples[-1]
    failures = []
    for key in ("preemptions", "hits", "cached", "pool_pages"):
        if any(s[key] != first[key] for s in samples):
            failures.append("changed " + key)
    for key, expected in (("prompt", n * prompt), ("output", n * generation), ("finished", n)):
        reset = any(a[key] > b[key] for a, b in zip(samples, samples[1:]))
        if reset or last[key] - first[key] != expected:
            failures.append("unexpected counter " + key)
    if any(s["waiting"] or s["running"] for s in (first, last)):
        failures.append("engine busy at boundary")
    start = max(c["first_s"] for c in cells)
    end = min(c["last_s"] for c in cells)
    overlap = independent = stale = 0
    first_overlap = last_overlap = committed = None
    for s in samples:
        if not (start < s["begin_s"] <= s["end_s"] < end and s["running"] == n
                and s["waiting"] == 0 and s["finished"] == first["finished"]
                and s["prompt"] - first["prompt"] == n * prompt):
            continue
        # SSE and Prometheus do not advance atomically. A scrape taken after
        # token k arrived must account for at least k generated tokens, but
        # only k-1 are charged as committed. Never project client progress
        # onto an older KV or generation sample.
        seen = []
        for cell in cells:
            steps = cell["steps"]
            prior = bisect_left(steps, s["begin_s"], key=lambda step: step[0])
            seen.append(steps[prior - 1][1])
        lengths = [prompt + count - 1 for count in seen]
        # With all n requests unfinished, each has generated at most
        # generation - 1 tokens. A newer counter can race an older gauge.
        generated = s["output"] - first["output"]
        if (not sum(seen) <= generated <= n * (generation - 1)
                or s["live_pages"] < sum(map(page_floor, lengths))):
            stale += 1
            continue
        overlap += 1
        # Repeated scrapes of one generation count are one observation.
        if last_overlap is None or s["output"] > last_overlap["output"]:
            independent += 1
            first_overlap = first_overlap or s
            last_overlap, committed = s, lengths
    if not independent:
        failures.append("inconclusive: no consistent simultaneous post-prefill sample")
    elif independent < 2 or not all(
            any(first_overlap["end_s"] < t < last_overlap["begin_s"] for t, _ in cell["steps"])
            for cell in cells):
        failures.append("inconclusive: no independent post-prefill progress on every stream")
    if failures:
        committed = None
    exact = sum(c["exact"] for c in cells)
    if exact != n:
        failures.append("needle retrieval failed")
    return dict(passed=not failures, failures=failures, concurrency=n, exact=exact,
                prompt_tokens_each=prompt, forced_output_each=generation,
                simultaneous_prompt_tokens=n * prompt if committed else None,
                committed_lower_bound_each=committed, overlap_samples=overlap,
                stale_samples=stale, independent_updates=independent,
                first_overlap=first_overlap, last_overlap=last_overlap,
                common_stream_interval_s=max(0., end - start),
                max_running=max(s["running"] for s in samples),
                max_waiting=max(s["waiting"] for s in samples),
                peak_live_pages=max(s["live_pages"] for s in samples),
                pool_pages=first["pool_pages"], preemptions=last["preemptions"] - first["preemptions"],
                cache_hits=last["hits"] - first["hits"], wall_s=max(c["done_s"] for c in cells))


def check_idle_api(client):
    # /load counts HTTP requests, which can differ from scheduled sequences.
    # Check the boundaries only. A negative or missing count is inconclusive.
    load = client.fetch("/load").get("server_load")
    check(type(load) is int and load == 0, "expected idle API with integer server_load == 0")


def measure(client, args):
    n, prompt, generation = args.concurrency, args.prompt_tokens, args.output_tokens
    models = client.fetch("/v1/models")["data"]
    check(len(models) == 1, "expected one model on the direct vLLM listener")
    model = models[0]["id"]
    if models[0].get("max_model_len"):
        check(prompt + generation <= models[0]["max_model_len"], "total exceeds served context length")
    plans = set()
    initial = metrics(client.fetch("/metrics"), plans=plans)
    check(initial["running"] == initial["waiting"] == 0, "engine already in use")
    check_idle_api(client)
    check(n * page_floor(prompt) < initial["pool_pages"], "compressed sources alone exceed KV pool")
    qa = quality_helpers()
    requests, prefixes, codes = [], set(), set()
    for i in range(n):
        ids, code, offset = make_prompt(client.fetch, qa, model, prompt, generation, args.seed + i,
                                        (.1, .5, .9, .3)[i % 4])
        prefixes.add(tuple(ids[:64]))
        codes.add(code)
        payload = encoded(dict(model=model, prompt=ids, stream=True, max_tokens=generation,
                               temperature=0, ignore_eos=True, skip_special_tokens=False,
                               add_special_tokens=False, return_token_ids=True, cache_salt=uuid.uuid4().hex,
                               stream_options={"include_usage": True}))
        requests.append((digest(ids), code, offset, payload))
        del ids
    check(len(prefixes) == n and len(codes) == n, "duplicate first pages or codes")
    samples = []
    t0 = time.monotonic()

    def release():
        nonlocal t0
        offset = time.monotonic() - t0
        t0 += offset
        before["begin_s"] -= offset
        before["end_s"] -= offset

    gate = threading.Barrier(n + 1, action=release)

    def now():
        return time.monotonic() - t0

    def sample():
        start = now()
        point = metrics(client.fetch("/metrics"), plans=plans)
        point.update(begin_s=start, end_s=now())
        samples.append(point)
        return point

    def stream(prompt_sha, code, offset, body):
        gate.wait(timeout=client.remaining())
        sent = now()
        with client.request("/v1/completions", body) as reply:
            row, prefix = parse_stream(reply, prompt_sha, prompt, generation, now)
        row.update(submitted_s=sent, ttft_s=row["first_s"] - sent, done_s=now(), note_start=offset)
        return row, prefix, code

    before = sample()
    check(before["running"] == before["waiting"] == 0, "engine became busy during preparation")
    with cf.ThreadPoolExecutor(max_workers=n) as pool:
        try:
            futures = [pool.submit(stream, *request) for request in requests]
            check_idle_api(client)
            gate.wait(timeout=client.remaining())
            pending = set(futures)
            while pending:
                done, pending = cf.wait(pending, min(args.poll, client.remaining()),
                                        return_when=cf.FIRST_EXCEPTION)
                for future in done:
                    future.result()
                current = sample()
                delta = current["preemptions"] - before["preemptions"]
                check(delta >= 0, "preemption counter reset")
                if delta:
                    raise ProbeError("KV preemption observed", preemptions=delta)
            results = [f.result() for f in futures]
        except BaseException:
            gate.abort()
            client.cancel()
            raise
    # Final streaming usage may arrive before the corresponding metrics update.
    while (current["finished"] < before["finished"] + n or current["running"] or current["waiting"]):
        time.sleep(min(args.poll, client.remaining()))
        current = sample()
    check_idle_api(client)
    cells = []
    for row, prefix, code in results:
        row["exact"] = exact_answer(client.fetch, model, prefix, code)
        cells.append(row)
    result = assess(cells, samples, n, prompt, generation)
    result["full_window_plan"] = full_window_plan(plans, models[0].get("max_model_len"), n)
    return dict(summary=result, seed=args.seed, streams=cells, samples=samples)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="store_true", required=True, help="send one real load wave")
    p.add_argument("--port", type=int, default=8001, help="direct vLLM port on 127.0.0.1")
    p.add_argument("--concurrency", type=int, required=True, help="simultaneous clients, e.g. 1, 4, 8 or 16")
    p.add_argument("--prompt-tokens", type=int, required=True, help="input per client including template")
    p.add_argument("--output-tokens", type=int, default=512, help="forced generation per client")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="first document seed, incremented per client (default %(default)s)")
    p.add_argument("--timeout", type=float, default=900., help="whole run deadline in seconds")
    p.add_argument("--poll", type=float, default=.25, help="seconds between metric scrapes")
    p.add_argument("--out", type=Path, help="new JSON file with sanitized stream and metric evidence")
    args = p.parse_args(argv)
    if not 0 < args.port < 65536 or min(args.concurrency, args.prompt_tokens, args.output_tokens) < 1:
        p.error("specify a valid port and positive client and token counts")
    if not all(math.isfinite(x) and 0 < x <= threading.TIMEOUT_MAX for x in (args.timeout, args.poll)):
        p.error("invalid timeout or poll interval")
    try:
        with args.out.open("x") if args.out else contextlib.nullcontext() as out:
            with Client(args.port, args.timeout) as client:
                try:
                    receipt = measure(client, args)
                    client.remaining()
                except Exception as exc:
                    # Neither terminal nor file may include a server error body.
                    message = str(exc) if isinstance(exc, ProbeError) else type(exc).__name__
                    if time.monotonic() >= client.deadline or isinstance(exc, TimeoutError):
                        message = "wave timed out"
                    receipt = {"summary": {"passed": False, "error": message}}
                    if isinstance(exc, ProbeError) and exc.preemptions is not None:
                        receipt["summary"]["preemptions"] = exc.preemptions
            if out:
                json.dump(receipt, out, indent=2, allow_nan=False)
                out.write("\n")
            summary = receipt["summary"]
    except KeyboardInterrupt:
        print('RESIDENCY {"passed":false,"error":"cancelled"}')
        return 130
    except OSError as exc:
        summary = {"passed": False, "error": type(exc).__name__}
    print("RESIDENCY " + json.dumps(summary, allow_nan=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
