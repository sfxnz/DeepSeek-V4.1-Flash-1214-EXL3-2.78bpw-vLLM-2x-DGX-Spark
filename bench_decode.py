#!/usr/bin/env python3
"""Sampled prose decode with thinking on at /v1/chat/completions.

Decode tok/s drops the first completion token (TTFT) and divides remaining
tokens by wall after first token. median_agg_tok_s preserves the historical
TTFT-adjusted rate. Use median_wall_tok_s for concurrent request throughput,
including prefill, queueing and tail latency.

Use --concurrency 1 4 with the default four scheduler slots. For the wider
panel below, launch the server with MAX_NUM_SEQS=16 or more first.
  python3 bench_decode.py --phase prose_long --distinct --concurrency 1 4 8 16 \
    --runs 6 --max-tokens 200 --jsonl waves.jsonl

The distinct panel is fixed across runs, with one discarded warmup per cell.
This is a warm decode test. Cached prompt counts, when reported by the server,
are recorded in the per-wave JSONL. Temperature defaults to 1.0.
The gateway can override the requested temperature when thinking is on.
The benchmark checks the native render before timing each distinct body.
On direct vLLM, temperature is the request value and effective_temperature
is null. The temperature_source field distinguishes these cases.
Check run_max_running for evidence of overlapping requests. A missing or low
gauge leaves concurrency unverified. Host busy cores include the server.

All requests use natural EOS. Every stream must contain actual reasoning.
TTFT ends at the first reasoning or answer delta. A length-limited stream
can finish during reasoning. Receipts flag these streams without storing text.

Additional measurements include
- Spec acceptance per run from /metrics vllm:spec_decode_* deltas, and
  ms/step = decode_s / (decode_tokens / acceptance_len), a client-side estimate.
  Acceptance is pooled over each wave, so this is approximate at concurrency.
- TTFT and inter-chunk gap p50/p90/p99.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path


DEFAULT_TEMPERATURE = 1.0
PHASES = {
    "prose": (
        "Write a short paragraph about why sparse attention helps long-context "
        "language models. Keep it around eighty words. No bullet points."
    ),
    "prose_long": (
        "Write a detailed essay of about six hundred words on why sparse "
        "attention helps long-context language models. Cover memory, compute "
        "and retrieval quality in separate paragraphs. No bullet points, no "
        "headings."
    ),
    "sampled_prose": (
        "Continue this essay in the same voice. Do not stop.\n\n"
        "Decode throughput and time-to-first-token feel different when a coding "
        "agent shares a long system prompt across tabs on a DGX Spark with unified "
        "memory. The KV cache is the product, not a leftover after util. "
    ),
}

# Slot zero preserves the original C1 question. Higher concurrency adds new
# tasks to the same panel rather than relabelling copies of one request.
TOPICS = (
    "how tides shape a rocky shoreline",
    "why a city might replace parking lanes with trees",
    "how a radio telescope separates a signal from background noise",
    "why bridges expand in hot weather",
    "how translators preserve humor across languages",
    "how a composer builds tension in a string quartet",
    "why a baker might choose a long fermentation",
    "how old maps can reveal the history of a neighborhood",
    "why a lake sometimes freezes from the surface down",
    "how astronomers measure the distance to a star",
    "why public libraries preserve local newspapers",
    "how a photographer chooses a focal length",
    "why the same melody sounds different on two instruments",
    "how a museum restores faded textiles",
    "why migrating birds change their routes",
)


def prose_prompt(phase: str, slot: int) -> str:
    if phase not in PHASES or type(slot) is not int or slot < 0:
        raise ValueError("expected a prose phase and a nonnegative panel index")
    if not slot:
        return PHASES[phase]
    edition, index = divmod(slot - 1, len(TOPICS))
    topic = TOPICS[index]
    if phase == "sampled_prose":
        prompt = (
            "Continue this essay in the same voice. Do not stop.\n\n"
            f"To understand {topic}, start with a familiar example. "
        )
    elif phase == "prose_long":
        prompt = (
            f"Write a detailed essay of about six hundred words on {topic}. "
            "Explain the main ideas in separate paragraphs with concrete examples. "
            "No bullet points, no headings."
        )
    else:
        prompt = (
            f"Write a short paragraph about {topic}. "
            "Keep it around eighty words. No bullet points."
        )
    if edition:
        prompt = f"For a class of {edition + 10} students, " + prompt[0].lower() + prompt[1:]
    return prompt


def panel(phase: str, concurrency: int) -> list[str]:
    return [prose_prompt(phase, i) for i in range(concurrency)]


def output_flags(content: str) -> list[str]:
    """Flag corrupted output and long verbatim loops without retaining text."""
    flags = []
    if not content.strip():
        flags.append("empty")
    if "\ufffd" in content:
        flags.append("replacement_character")
    words = content.split()
    if len(words) >= 32:
        shingles = {tuple(words[i : i + 8]) for i in range(len(words) - 7)}
        if len(shingles) < (len(words) - 7) / 2:
            flags.append("loop")
    return flags


def wall_rate(rows: list[dict], wall: float) -> float:
    """Count every billed completion token over first send to last finish."""
    if wall <= 0:
        raise ValueError("non-positive wave duration")
    return sum(row["completion_tokens"] for row in rows) / wall


def decode_tokens(completion_tokens: int) -> int:
    """Tokens counted toward decode rate: completion minus the first (TTFT)."""
    return max(int(completion_tokens) - 1, 0)


def decode_rate(completion_tokens: int, decode_s: float) -> float:
    """Per-stream decode tok/s from usage completion_tokens and post-TTFT wall."""
    n = decode_tokens(completion_tokens)
    if decode_s <= 0:
        return 0.0
    return n / decode_s


def aggregate_rate(
    completion_tokens_list: list[int], wall_s: float, median_ttft_s: float
) -> float:
    """Wave aggregate tok/s: sum of decode tokens over wall minus median TTFT."""
    n = sum(decode_tokens(c) for c in completion_tokens_list)
    adj = wall_s - median_ttft_s
    if adj <= 0:
        return 0.0
    return n / adj


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy's default method). None if empty."""
    xs = sorted(values)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def pct_fields(values: list[float], name: str) -> dict:
    """{name_p50, name_p90, name_p99} over values."""
    return {f"{name}_p{q}": percentile(values, q) for q in (50, 90, 99)}


def inter_chunk_ms(chunk_times: list[float]) -> list[float]:
    """Gaps in ms between consecutive content-chunk arrival times."""
    return [(b - a) * 1000.0 for a, b in zip(chunk_times, chunk_times[1:])]


def post_eos_fraction(
    measured_tokens: float, natural_tokens: int, natural_finish_reason: str | None
) -> float:
    """Share of measured completion tokens generated past the natural stop.

    0 when the natural probe ran into max_tokens ("length"): no EOS was seen,
    so every measured token is real output.
    """
    if natural_finish_reason == "length" or measured_tokens <= 0:
        return 0.0
    return max(0.0, measured_tokens - natural_tokens) / measured_tokens


def ms_per_step(
    completion_tokens: int, decode_s: float, acceptance_len: float | None
) -> float | None:
    """Estimate mean verify-step time from client decode time and acceptance."""
    n = decode_tokens(completion_tokens)
    if not acceptance_len or acceptance_len <= 0 or n <= 0 or decode_s <= 0:
        return None
    return 1000.0 * decode_s / (n / acceptance_len)


def checked_temperature(value: float) -> float:
    if type(value) not in (int, float) or not 0.7 <= value <= 1.0:
        raise ValueError("decode requires a temperature from 0.7 to 1.0")
    return float(value)


def temperature_fields(requested: float, effective: float | None) -> dict:
    requested = checked_temperature(requested)
    if effective is not None:
        effective = checked_temperature(effective)
    return {
        "requested_temperature": requested,
        "effective_temperature": effective,
        "temperature": requested if effective is None else effective,
        "temperature_source": "direct_request" if effective is None else "gateway_render",
    }


def verified_protocol(phase: str, rows: list[dict], temperature: float) -> dict:
    """Require the same requested and observed sampling across all scored streams."""
    temperature = checked_temperature(temperature)
    if phase not in PHASES or not rows:
        raise ValueError("expected measured prose streams")
    sampling = temperature_fields(temperature, rows[0].get("effective_temperature"))
    for r in rows:
        if (
            r.get("phase") != phase or r.get("domain") != "prose"
            or r.get("thinking") is not True or r.get("ignore_eos") is not False
            or checked_temperature(r.get("requested_temperature")) != temperature
            or checked_temperature(r.get("temperature")) != sampling["temperature"]
            or "effective_temperature" not in r
            or temperature_fields(temperature, r["effective_temperature"]) != sampling
            or r.get("temperature_source") != sampling["temperature_source"]
            or type(r.get("reasoning_chunks")) is not int or r["reasoning_chunks"] <= 0
        ):
            raise ValueError("missing reasoning evidence or mixed decode protocols")
    return {
        "phase": phase, "domain": "prose", **sampling,
        "thinking": True, "ignore_eos": False,
    }


def completion_body(
    model: str, prompt: str, max_tokens: int, ignore_eos: bool = False,
    temperature: float = DEFAULT_TEMPERATURE, *, phase: str = "prose", slot: int = 0,
) -> dict:
    if ignore_eos is not False or prompt != prose_prompt(phase, slot):
        raise ValueError("expected a fixed prose prompt with natural EOS")
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": checked_temperature(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
        "chat_template_kwargs": {"thinking": True, "enable_thinking": True},
    }


def prepare_request(url: str, request: dict) -> tuple[bytes, dict, int | None]:
    """Render the same bytes sent for inference. Keep only sampling and the token count."""
    payload = json.dumps(request, allow_nan=False).encode()
    endpoint = urllib.parse.urlsplit(url)
    prefix = endpoint.path.rpartition("/v1/")[0]
    render_url = endpoint._replace(path=prefix + "/dsv41/render/chat", query="", fragment="").geturl()
    probe = urllib.request.Request(render_url, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(probe, timeout=30) as resp:
            rendered = json.load(resp)
    except urllib.error.HTTPError as exc:
        with exc:
            if exc.code == 404:
                # A direct listener has no renderer. Require a headerless stream below.
                return payload, temperature_fields(request["temperature"], None), None
            raise RuntimeError(f"chat render returned HTTP {exc.code}") from None
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"chat render failed ({type(exc).__name__})") from None
    if not isinstance(rendered, dict):
        raise RuntimeError("invalid chat render")
    sampling = rendered.get("sampling")
    ids = rendered.get("prompt_token_ids")
    if (
        rendered.get("fallback_reason", True) is not None or rendered.get("thinking") is not True
        or rendered.get("image_count") != 0 or rendered.get("max_tokens") != request["max_tokens"]
        or not isinstance(sampling, dict) or sampling.get("max_tokens") != request["max_tokens"]
        or sampling.get("ignore_eos") is not False
        or not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids)
    ):
        raise RuntimeError("unverified gateway render or changed decode settings")
    try:
        effective = checked_temperature(sampling.get("temperature"))
    except ValueError:
        raise RuntimeError("missing or invalid gateway temperature") from None
    return payload, temperature_fields(request["temperature"], effective), len(ids)


def stream_one(
    url: str, model: str, prompt: str, max_tokens: int, ignore_eos: bool = False,
    temperature: float = DEFAULT_TEMPERATURE, *, phase: str = "prose", slot: int = 0,
    on_answer: Callable[[str], None] | None = None,
) -> dict:
    request = completion_body(model, prompt, max_tokens, ignore_eos, temperature, phase=phase, slot=slot)
    return _stream_prepared(url, prompt, max_tokens, phase, prepare_request(url, request), on_answer)


def _stream_prepared(
    url: str, prompt: str, max_tokens: int, phase: str, prepared: tuple[bytes, dict, int | None],
    on_answer: Callable[[str], None] | None = None,
) -> dict:
    payload, sampling, rendered_tokens = prepared
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first = None
    reasoning_chunks = 0
    chunk_times: list[float] = []
    finish_reason = None
    usage = {}
    parts = []
    done = False
    with urllib.request.urlopen(req, timeout=600) as resp:
        gateway = getattr(resp, "headers", {}).get("x-dsv41-gateway")
        if gateway != ("api" if rendered_tokens is not None else None):
            raise RuntimeError("unexpected gateway route")
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            ev = json.loads(payload)
            if "error" in ev:
                raise RuntimeError("server returned a streaming error")
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            if len(choices) != 1 or choices[0].get("index", 0) != 0:
                raise RuntimeError("expected a single stream choice")
            choice = choices[0]
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta") or {}
            # The DeepSeek gateway emits reasoning_content. Direct vLLM also
            # supports reasoning. Neither field is persisted in the receipt.
            content = delta.get("content")
            thoughts = (delta.get("reasoning_content"), delta.get("reasoning"))
            if any(v is not None and not isinstance(v, str) for v in (content, *thoughts)):
                raise RuntimeError("invalid streamed text")
            if content or any(thoughts):
                now = time.perf_counter()
                if first is None:
                    first = now
                chunk_times.append(now)
                if any(v and v.strip() for v in thoughts):
                    reasoning_chunks += 1
                if content:
                    parts.append(content)
    t1 = time.perf_counter()
    if first is None or not reasoning_chunks:
        raise RuntimeError("no streamed reasoning, thinking could not be verified")
    if not done or finish_reason not in {"length", "stop"}:
        raise RuntimeError("incomplete stream or unexpected finish reason")
    completion = usage.get("completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    if (
        type(completion) is not int or not 1 < completion <= max_tokens
        or type(prompt_tokens) is not int or prompt_tokens <= 0
        or (rendered_tokens is not None and prompt_tokens != rendered_tokens)
    ):
        raise RuntimeError("missing or invalid usage token counts")
    details = usage.get("completion_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise RuntimeError("invalid completion token details")
    reasoning_tokens = (details or {}).get("reasoning_tokens")
    if gateway == "api" or "reasoning_tokens" in (details or {}):
        if type(reasoning_tokens) is not int or not 0 < reasoning_tokens <= completion:
            raise RuntimeError("missing or invalid reasoning token count")
    content = "".join(parts)
    reasoning_only = not content.strip()
    if reasoning_only and finish_reason != "length":
        raise RuntimeError("stream stopped without an answer")
    if on_answer is not None:
        # Quality checks see only the visible answer, outside the timed region.
        on_answer(content)
    decode_s = t1 - first
    return {
        "_start": t0,
        "_end": t1,
        "phase": phase,
        "domain": "prose",
        **sampling,
        "thinking": True,
        "ignore_eos": False,
        "reasoning_chunks": reasoning_chunks,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_only": reasoning_only,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "output_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "flags": [] if reasoning_only else output_flags(content),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "ttft_s": first - t0,
        "total_s": t1 - t0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion,
        "decode_s": decode_s,
        "decode_tok_s": decode_rate(completion, decode_s),
        "chunks": len(chunk_times),
        "inter_chunk_ms": inter_chunk_ms(chunk_times),
        "finish_reason": finish_reason,
    }


def running_requests(metrics_url: str) -> int | None:
    """Sample the server gauge. A low or missing sample is not proof of overlap."""
    try:
        with urllib.request.urlopen(metrics_url, timeout=1) as resp:
            values = [
                int(float(line.rsplit(maxsplit=1)[-1])) for line in resp
                if line.split(b"{", 1)[0].split(b" ", 1)[0] == b"vllm:num_requests_running"
            ]
        return sum(values) if values else None
    except (OSError, ValueError):
        return None


def wave(
    url: str, model: str, prompt: str | list[str], max_tokens: int, concurrency: int,
    *, phase: str = "prose", temperature: float = DEFAULT_TEMPERATURE,
    metrics_url: str | None = None,
) -> tuple[list[dict], float, float]:
    distinct = isinstance(prompt, list)
    prompts = prompt if distinct else [prompt] * concurrency
    temperature = checked_temperature(temperature)
    if (
        concurrency < 1 or len(prompts) != concurrency
        or any(p != prose_prompt(phase, i if distinct else 0) for i, p in enumerate(prompts))
    ):
        raise ValueError("expected the selected prose panel")
    # Complete all render checks before the first stream starts. A late
    # render must never stagger part of a measured concurrent wave.
    prepared = {}
    for i, p in enumerate(prompts):
        if p not in prepared:
            request = completion_body(model, p, max_tokens, temperature=temperature,
                                      phase=phase, slot=i if distinct else 0)
            prepared[p] = prepare_request(url, request)
    if any(item[1] != prepared[prompts[0]][1] for item in prepared.values()):
        raise RuntimeError("mixed sampling across the rendered panel")
    t0 = time.perf_counter()
    out = []
    occupancy = []
    errors: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(_stream_prepared, url, p, max_tokens, phase, prepared[p])
            for p in prompts
        ]
        if metrics_url:
            while wait(futs, timeout=0.5).not_done:
                running = running_requests(metrics_url)
                if running is not None:
                    occupancy.append(running)
        for slot, fut in enumerate(futs):
            try:
                out.append({"slot": slot, **fut.result()})
            except Exception as exc:  # noqa: BLE001
                print(f"stream failed: {type(exc).__name__}", file=sys.stderr, flush=True)
                errors.append(exc)
    if errors:
        raise RuntimeError(f"{len(errors)} stream(s) in the wave failed")
    verified_protocol(phase, out, temperature)
    if any(int(r["completion_tokens"]) == 0 for r in out):
        raise RuntimeError("a stream returned completion_tokens==0")
    # Strict throughput excludes setup and any final gauge polling.
    elapsed = time.perf_counter() - t0
    first_start = min(r.pop("_start", t0) for r in out)
    last_end = max(r.pop("_end", t0 + elapsed) for r in out)
    wall = last_end - first_start
    if metrics_url:
        for r in out:
            r["wave_max_running"] = max(occupancy, default=None)
    ttfts = [r["ttft_s"] for r in out]
    agg = aggregate_rate(
        [int(r["completion_tokens"]) for r in out],
        wall,
        statistics.median(ttfts),
    )
    return out, wall, agg


def median_key(rows: list[dict], key: str) -> float:
    return statistics.median(r[key] for r in rows)


SPEC_COUNTERS = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")


def spec_counters(metrics_url: str) -> dict[str, float] | None:
    """Sum vLLM's spec-decode counters across label sets. None when absent."""
    try:
        with urllib.request.urlopen(metrics_url, timeout=10) as resp:
            text = resp.read().decode("utf-8", "replace")
    except (OSError, urllib.error.URLError):
        return None
    out = Counter()
    for line in text.splitlines():
        if not line.startswith("vllm:spec_decode_"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0].removeprefix("vllm:spec_decode_")
        name = name.removesuffix("_total")
        if name == "num_accepted_tokens_per_pos":
            pos = re.search(r'[{,]position="([0-9]+)"', line)
            if not pos:
                continue
            name = f"accepted_pos_{pos.group(1)}"
        elif name not in SPEC_COUNTERS:
            continue
        try:
            value = float(line.rsplit(maxsplit=1)[-1])
        except ValueError:
            return None
        if not math.isfinite(value):
            return None
        out[name] += value
    return dict(out) if all(k in out for k in SPEC_COUNTERS) else None


def spec_deltas(before: dict | None, after: dict | None) -> dict:
    """Record depth counts as well as totals. Discard partial or reset counters."""
    if before is None or after is None:
        return {}
    delta = {k: after[k] - before[k] for k in before.keys() & after.keys()}
    if any(k not in delta for k in SPEC_COUNTERS) or any(v < 0 for v in delta.values()):
        return {}
    if delta["num_accepted_tokens"] > delta["num_draft_tokens"]:
        return {}
    return delta


def acceptance(before: dict[str, float] | None, after: dict[str, float] | None) -> dict:
    delta = spec_deltas(before, after)
    if not delta or not delta["num_drafts"]:
        return {}
    drafts = delta["num_drafts"]
    draft_tokens = delta["num_draft_tokens"]
    accepted = delta["num_accepted_tokens"]
    return {
        "acceptance_len": 1.0 + accepted / drafts,
        "draft_acceptance_rate": (accepted / draft_tokens) if draft_tokens > 0 else 0.0,
    }


def cell_summary(
    phase: str,
    c: int,
    per_stream: list[dict],
    aggs: list[float],
    run_accs: list[dict],
    pooled_acc: dict,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
) -> dict:
    """One (phase, concurrency) SUMMARY row. per_stream rows carry the
    acceptance_len of their own wave (absent when /metrics had no counters)."""
    protocol = verified_protocol(phase, per_stream, temperature)
    accs = [a["acceptance_len"] for a in run_accs if "acceptance_len" in a]
    steps = [
        ms_per_step(r["completion_tokens"], r["decode_s"], r.get("acceptance_len"))
        for r in per_stream
    ]
    steps = [x for x in steps if x is not None]
    gaps = [g for r in per_stream for g in r.get("inter_chunk_ms", [])]
    finish = Counter(str(r.get("finish_reason")) for r in per_stream)
    return {
        **protocol,
        "concurrency": c,
        "reasoning_only_streams": sum(r["reasoning_only"] for r in per_stream),
        "reasoning_chunks": sum(r["reasoning_chunks"] for r in per_stream),
        "post_eos_fraction": 0.0,
        "per_stream_decode_tok_s": [r["decode_tok_s"] for r in per_stream],
        "median_decode_tok_s": median_key(per_stream, "decode_tok_s"),
        "median_ttft_s": median_key(per_stream, "ttft_s"),
        "median_agg_tok_s": statistics.median(aggs),
        "median_completion_tokens": median_key(per_stream, "completion_tokens"),
        "n": len(per_stream),
        # pooled over the whole cell (historical field)
        **pooled_acc,
        "run_acceptance_len": [round(a, 4) for a in accs],
        "median_run_acceptance_len": statistics.median(accs) if accs else None,
        "median_ms_per_step": statistics.median(steps) if steps else None,
        **pct_fields([r["ttft_s"] for r in per_stream], "ttft_s"),
        **pct_fields(gaps, "inter_chunk_ms"),
        "finish_reasons": dict(sorted(finish.items())),
    }


def host_counters() -> tuple[float, float, int] | None:
    """Linux busy CPU seconds (including the server) and swap-out pages."""
    try:
        cpu = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:]))
        busy = sum(cpu[:8]) - cpu[3] - cpu[4]
        swap = next(line for line in Path("/proc/vmstat").read_text().splitlines()
                    if line.startswith("pswpout "))
        return time.monotonic(), busy / os.sysconf("SC_CLK_TCK"), int(swap.split()[1])
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def host_delta(before, after) -> dict:
    if before is None or after is None or before[0] >= after[0]:
        return {}
    return {
        "host_busy_cores": (after[1] - before[1]) / (after[0] - before[0]),
        "pswpout_pages": after[2] - before[2],
    }


def temperature_arg(value: str) -> float:
    try:
        return checked_temperature(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a temperature from 0.7 to 1.0") from exc


def main() -> int:
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--runs", type=int, help="Measured waves per cell (6 distinct, 3 repeated)")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2])
    p.add_argument("--distinct", action="store_true",
                   help="Fixed distinct prompts, natural EOS and one discarded warmup per cell")
    p.add_argument("--jsonl", type=Path, help="Append a receipt per measured wave")
    p.add_argument("--metrics-url", help="Override metrics endpoint, e.g. behind a gateway")
    p.add_argument("--temperature", type=temperature_arg, default=DEFAULT_TEMPERATURE,
                   help="Requested prose temperature in [0.7, 1.0] (default 1.0)")
    p.add_argument("--phase", choices=list(PHASES), default="prose")
    args = p.parse_args()
    if args.runs is None:
        args.runs = 6 if args.distinct else 3
    if min(args.runs, args.max_tokens, *args.concurrency) <= 0:
        p.error("runs, max-tokens and concurrency must be positive")
    if args.max_tokens < 2:
        p.error("decode needs a token after the first token")

    phase = args.phase
    print(
        f"model={args.model} max_tokens={args.max_tokens} "
        f"runs={args.runs} concurrency={args.concurrency} phase={phase} "
        f"distinct={args.distinct} requested_temperature={args.temperature} thinking=true domain=prose",
        flush=True,
    )
    metrics_url = args.metrics_url or args.url.split("/v1/", 1)[0] + "/metrics"
    summary = []
    prompt = PHASES[phase]
    for c in args.concurrency:
        per_stream = []
        aggs = []
        wall_rates = []
        peaks = []
        run_accs = []
        prompts = panel(phase, c) if args.distinct else prompt
        if args.distinct:
            wave(args.url, args.model, prompts, args.max_tokens, c,
                 phase=phase, temperature=args.temperature)
        counters_before = spec_counters(metrics_url)
        for i in range(args.runs):
            before = spec_counters(metrics_url)
            start = time.time()
            host = host_counters()
            rows, wall, agg = wave(
                args.url, args.model, prompts, args.max_tokens, c,
                phase=phase, temperature=args.temperature,
                metrics_url=metrics_url if args.distinct else None,
            )
            protocol = verified_protocol(phase, rows, args.temperature)
            telemetry = host_delta(host, host_counters())
            after = spec_counters(metrics_url)
            acc = acceptance(before, after)
            run_accs.append(acc)
            for r in rows:
                r.update(acc)
            per_stream.extend(rows)
            aggs.append(agg)
            rate = wall_rate(rows, wall)
            wall_rates.append(rate)
            peak = rows[0].get("wave_max_running")
            peaks.append(peak)
            if args.jsonl:
                receipt = {
                    "start_unix_s": start, "model": args.model, **protocol,
                    "concurrency": c, "run": i + 1, "max_tokens": args.max_tokens,
                    "distinct": args.distinct,
                    "wall_s": wall, "wall_tok_s": rate, "agg_tok_s": agg,
                    "completion_tokens": sum(r["completion_tokens"] for r in rows),
                    "spec_deltas": spec_deltas(before, after),
                    "max_running": peak, "streams": rows, **acc, **telemetry,
                }
                with args.jsonl.open("a", encoding="utf-8") as f:
                    print(json.dumps(receipt, allow_nan=False), file=f)
            dec = ",".join(f"{r['decode_tok_s']:.2f}" for r in rows)
            ttft = ",".join(f"{r['ttft_s']:.3f}" for r in rows)
            step = ",".join(
                f"{x:.1f}"
                for x in (
                    ms_per_step(r["completion_tokens"], r["decode_s"], r.get("acceptance_len"))
                    for r in rows
                )
                if x is not None
            )
            print(
                f"phase={phase} c={c} run={i+1} domain=prose thinking=true "
                f"requested_temperature={protocol['requested_temperature']} "
                f"effective_temperature={protocol['effective_temperature']} "
                f"temperature_source={protocol['temperature_source']} wall={wall:.2f}s agg={agg:.2f} tok/s "
                f"per_stream=[{dec}] ttft=[{ttft}] "
                f"acc={acc.get('acceptance_len', float('nan')):.3f} ms_step=[{step}] "
                f"wall_tok_s={rate:.2f} max_running={peak} "
                f"busy_cores={telemetry.get('host_busy_cores', float('nan')):.2f} "
                f"swapout_pages={telemetry.get('pswpout_pages')}",
                flush=True,
            )
        cell = cell_summary(
            phase, c, per_stream, aggs, run_accs,
            acceptance(counters_before, spec_counters(metrics_url)), temperature=args.temperature,
        )
        cell.update(
            distinct=args.distinct,
            runs=args.runs, median_wall_tok_s=statistics.median(wall_rates),
            run_wall_tok_s=wall_rates, run_max_running=peaks,
            output_flags=dict(Counter(f for r in per_stream for f in r.get("flags", []))),
        )
        summary.append(cell)
    print("SUMMARY", json.dumps(summary, indent=2, allow_nan=False))
    return int(any(r["output_flags"] for r in summary))


if __name__ == "__main__":
    sys.exit(main())
