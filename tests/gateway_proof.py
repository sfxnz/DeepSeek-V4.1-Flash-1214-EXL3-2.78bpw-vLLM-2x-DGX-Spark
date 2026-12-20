#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run gateway, image or parallel tool checks on an isolated local 1214 serve.

The default is a plan with no requests. See docs/GATEWAY_PROOF.md for log capture.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import re
import secrets
import sys
import threading
import time

import api_eval as api
import gateway_proof_images as images
import gateway_proof_tools as tools
import quality_eval as q
import vision_order as order

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
CHAT = "/v1/chat/completions"
COMMON = dict(chat=4, vision=1, order=5, mixed=4, cards=8)
SUITES = {
    "gateway": dict(COMMON, gateway=4, tools=32, toolflow=6, stream_tools=2, stream_parity=2, needle=3),
    "vision": dict(COMMON, gateway=3, byte_control=8, first_slot=4),
    "boundary": dict(ocr=4, challenge=3, chat=2, gateway=3),
    "tools": dict(parallel=5, packet=2, schema=1, thinking=3),
}
CHAT_REQUESTS = {"gateway": 73, "vision": 33, "tools": 9, "boundary": 8}
RENDERS = {"tools": 6, "boundary": 7}
# Fixed 1214 gateway tokens for the transcription question with a single
# image placeholder. Compare native tokenization after image expansion.
OCR_IDS = [0, 128803, 9205, 17682, 270, 4031, 69790, 2004, 377, 566, 5474, 16, 20870,
           1353, 396, 2004, 295, 69790, 14, 2503, 59266, 339, 129264, 128804, 128822]
NEEDLE_LENGTH = 32768


class Failed(Exception):
    """A fixed diagnostic suitable for public reports."""


def require(ok, reason):
    if not ok:
        raise Failed(reason)


def _unique(items):
    result = dict(items)
    require(len(result) == len(items), "duplicate JSON key")
    return result


def _invalid_number(_):
    raise Failed("non-finite JSON number")


def _finite(text):
    value = float(text)
    require(math.isfinite(value), "non-finite JSON number")
    return value


def decode(raw):
    value = json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_number, parse_float=_finite)
    # Python also accepts unpaired UTF-16 surrogate escapes in JSON strings.
    json.dumps(value, ensure_ascii=False).encode("utf-8")
    return value


def checked_reply(raw, streaming, thinking, include_usage):
    reply = {"status": 200, "gateway": "api"}
    if streaming:
        events = reply["events"] = api.parse_sse(raw)
        require([i for i, (_, data) in enumerate(events) if data == "[DONE]"] == [len(events) - 1],
                "missing or misplaced stream terminator")
        slots = {}
        for event, data in events[:-1]:
            chunk = decode(data)
            require(event != "error" and "error" not in chunk and isinstance(chunk.get("id"), str)
                    and chunk["id"] and len(chunk["choices"]) == 1, "invalid stream choices")
            choice = chunk["choices"][0]
            require("reasoning" not in choice["delta"], "unexpected reasoning field")
            require(type(choice["index"]) is int and choice["index"] == 0, "unexpected choice index")
            for call in choice["delta"].get("tool_calls") or []:
                index = call["index"]
                require(type(index) is int and 0 <= index <= len(slots), "invalid stream tool index")
                # A later fragment must never replace a call's original ID or type.
                slot = slots.setdefault(index, {})
                for key in ("id", "type"):
                    value = call.get(key)
                    if value is not None:
                        require(isinstance(value, str) and value and slot.setdefault(key, value) == value,
                                "stream tool identity changed")
        msg, finish, usage, problems = api.assemble_stream(events, include_usage=include_usage)
        problems += api.message_violations(msg, finish, thinking)
        problems += api.usage_violations(usage, thinking, msg.get("reasoning_content"))
    else:
        body = reply["body"] = decode(raw)
        require("error" not in body and body.get("object") == "chat.completion"
                and isinstance(body.get("id"), str) and body["id"], "invalid completion")
        require(len(body["choices"]) == 1 and type(body["choices"][0]["index"]) is int
                and body["choices"][0]["index"] == 0, "expected one response choice")
        msg, finish, usage = api.choice_of(reply)
        problems = api.chat_violations(reply, thinking=thinking)
    require(not problems and msg.get("role") == "assistant" and finish in ("stop", "tool_calls"),
            "invalid chat structure, usage or finish")
    for key in ("prompt_tokens", "completion_tokens", "total_tokens",
                "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
        require(type(usage[key]) is int and usage[key] >= 0, "invalid usage counts")
    require(usage["completion_tokens"] > 0, "empty completion")
    if thinking:
        tokens = usage["completion_tokens_details"]["reasoning_tokens"]
        require(type(tokens) is int and 0 <= tokens <= usage["completion_tokens"], "invalid reasoning count")
    for call in msg.get("tool_calls") or []:
        require(api.CALL_ID.fullmatch(call["id"]), "invalid tool call ID")
        args = call["function"]["arguments"]
        require(isinstance(args, str) and isinstance(decode(args), dict), "invalid tool arguments")
    return reply


class Client(q.Client):
    """Use local connections directly. No proxy, credentials, redirect or remote fallback."""

    def __init__(self, args):
        self.gateway, self.engine = args.gateway_port, args.engine_port
        self.model, self.timeout = args.model, args.timeout
        self.chats = self.renders = 0
        self._counts = threading.Lock()

    def request(self, port, path, body=None, timeout=None):
        conn = HTTPConnection("127.0.0.1", port, timeout=timeout or self.timeout)
        try:
            data = None if body is None else json.dumps(body, allow_nan=False).encode()
            conn.request("GET" if data is None else "POST", path, data, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                require(response.status == 200, f"{path} HTTP {response.status}")
                if path == CHAT:
                    require(response.getheader(api.GATEWAY_HEADER) == "api", "gateway missing or fell back")
                    is_sse = response.headers.get_content_type() == "text/event-stream"
                    require(is_sse == bool(body.get("stream")), "unexpected response format")
                return response.read().decode("utf-8")
        finally:
            conn.close()

    def api_request(self, path, body, *, timeout=None, drop_ok=False):
        require(path in (CHAT, "/dsv41/render/chat") and not drop_ok, "unexpected API request")
        raw = self.request(self.gateway, path, {**body, "model": self.model}, timeout)
        with self._counts:
            if path == CHAT:
                self.chats += 1
            else:
                self.renders += 1
        if path != CHAT:
            return {"status": 200, "body": decode(raw)}
        reply = checked_reply(raw, bool(body.get("stream")), body.get("thinking") == api.THINK_LOW["thinking"],
                              bool(body.get("stream_options", {}).get("include_usage")))
        if not body.get("stream") and not body.get("tools"):
            require(api.choice_of(reply)[1] == "stop", "expected a natural text stop")
        return reply

    def post(self, path, body):
        return self.api_request(path, body)["body"]

    def count(self, text):
        n = decode(self.request(self.engine, "/tokenize", {"model": self.model, "prompt": text}))["count"]
        require(type(n) is int and n > 0, "invalid tokenizer count")
        return n

    def idle(self):
        deadline = time.monotonic() + 15
        while True:
            metrics = self.request(self.engine, "/metrics", timeout=5)
            busy = False
            for name in ("num_requests_running", "num_requests_waiting"):
                values = re.findall(rf"^vllm:{name}(?:\{{[^\n]*\}})?[ \t]+(\S+)", metrics, re.M)
                require(values and all(math.isfinite(float(x)) and float(x) >= 0 for x in values),
                        "missing or invalid engine counters")
                busy |= any(float(x) != 0 for x in values)
            if not busy or time.monotonic() >= deadline:
                return not busy
            time.sleep(0.5)


class HeadLog:
    """Observe the existing server's startup marker and count only new rank-zero calls."""

    LAYOUT = "dsv41-patch ok vision_1214: 1214 causal image layout, no alignment pad, full 1024-token budget"
    REFERENCE = "dsv41-patch ok vision_1214: reference causal image spans, no alignment pad, full 1024-token budget"
    ENCODE = re.compile(r"vision lazy-both encode done in [0-9]+(?:\.[0-9]+)? ms rank 0 "
                        r"\(stream_blocks=([01]), releasing tower\)")

    def __init__(self, path):
        require(path.is_file(), "head log must be a regular file")
        self.path, self.position, self.count = path, 0, 0
        self.inode = path.stat().st_ino
        self.modes = set()
        self.layouts = 0
        self.read()
        require(self.layouts == 1, "expected one 1214 causal no-pad launch in the head log")
        self.count = 0
        self.modes.clear()

    def read(self):
        with self.path.open("rb") as stream:
            info = self.path.stat()
            require(info.st_ino == self.inode and info.st_size >= self.position, "head log replaced or truncated")
            stream.seek(self.position)
            for raw in stream:
                if not raw.endswith(b"\n"):
                    break
                self.position += len(raw)
                line = raw.decode(errors="replace")
                self.layouts += int(self.LAYOUT in line or self.REFERENCE in line)
                require(self.layouts <= 1 and "vision_full_swa engaged" not in line
                        and not re.search(r"vision_1214 .*alignment_pads=[1-9]", line),
                        "incompatible vision path or multiple server launches")
                if match := self.ENCODE.search(line):
                    self.count += 1
                    self.modes.add(int(match[1]))
        return self.count

    def delta(self, before, fresh):
        deadline = time.monotonic() + 5
        while fresh and self.read() == before and time.monotonic() < deadline:
            time.sleep(0.05)
        return self.read() - before


def tool(client, spec, item):
    body = client.chat(item["prompt"], max_tokens=256, tool_choice="auto",
                       tools=[spec["tools"][key] for key in item["tools"]])
    choice, want = body["choices"][0], item["expect"]
    msg = choice["message"]
    score = q.score_tool_item(item, msg)
    count = len(want) if isinstance(want, list) else int(want is not None)
    return (score.get("exact", score.get("no_call_ok", False)) and score["n_calls"] == count
            and choice["finish_reason"] == ("tool_calls" if count else "stop")
            and (count > 0 or bool((msg.get("content") or "").strip())))


def streamed_tool(client, item):
    messages = [{"role": "user", "content": item["prompt"]}]
    mode = {"tools": item["tools"], **api.OFF}
    reply = api.chat(client, messages, max_tokens=256, stream=True, stream_options={"include_usage": True}, **mode)
    msg, finish, _, errors = api.assemble_stream(reply["events"], include_usage=True)
    calls = api.calls_of(msg)
    if errors or finish != "tool_calls" or not api.calls_match(calls, item["want"]):
        return False
    messages.append({"role": "assistant", "content": msg["content"], "tool_calls": msg["tool_calls"]})
    messages.extend({"role": "tool", "tool_call_id": tc["id"], "content": api.tool_output(name, args)}
                    for tc, (name, args) in zip(msg["tool_calls"], calls, strict=True))
    follow = api.chat(client, messages, max_tokens=256, **mode)
    answer, finish, _ = api.choice_of(follow)
    return finish == "stop" and all(x in (answer.get("content") or "") for x in item["final"])


def text_check(client, example):
    prompt, expect = example
    choice = client.chat(prompt, max_tokens=48)["choices"][0]
    return choice["finish_reason"] == "stop" and (choice["message"].get("content") or "").strip() == expect


def image_check(client, name, request, colors):
    body = client.post(CHAT, request)
    ok = order.check(body, colors)["pass"]
    if name == "vision/smoke_vision":
        ok &= body["choices"][0]["message"]["content"].strip().lower() == "red"
    return ok, body["usage"]


class Proof:
    def __init__(self, args):
        self.args, self.checks = args, {}
        self.client = Client(args)
        self.stage = "preflight"

    def record(self, name, passed, **details):
        require(name not in self.checks, "duplicate check")
        self.checks[name] = {"ok": passed is True, **details}

    def gateway_checks(self, nonce):
        c = self.client
        self.stage = "gateway/tool_fixture"
        spec = decode((q.DATA / "tools30.json").read_text())
        items = spec["items"] + q.PARALLEL_TOOL_ITEMS
        require(len(items) == len({item["id"] for item in items}) == 32, "missing or duplicate tool fixtures")
        self.record(self.stage, True)
        for item in items:
            self.stage = "tools/" + item["id"]
            self.record(self.stage, tool(c, spec, item))
        for item in api.TOOLFLOW:
            self.stage = "toolflow/" + item["id"]
            result = api.toolflow_item(c, item)
            self.record(self.stage, result["ok"] and not result["violations"])
        for item in api.TOOLFLOW:
            if item["id"] in ("single", "parallel"):
                self.stage = "stream_tools/" + item["id"]
                self.record(self.stage, streamed_tool(c, item))
        for item in api.STREAM:
            if item["id"] in ("answer_usage", "tool"):
                self.stage = "stream_parity/" + item["id"]
                result = api.stream_item(c, item)
                self.record(self.stage, result.get("equal", False) and not result["violations"])
        self.stage = "needle"
        cells = q.run_needle(c, (NEEDLE_LENGTH,), nonce)["cells"]
        for depth in q.DEPTHS:
            cell = cells[f"{NEEDLE_LENGTH}@{depth}"]
            count = cell["prompt_tokens"]
            ok = cell["found"] and 0.97 * (NEEDLE_LENGTH - 64) <= count <= NEEDLE_LENGTH
            self.record(f"needle/{depth}", ok, exact=cell["found"], prompt_tokens=count)

    def boundary_checks(self, log):
        c = self.client
        for name, body, word, tokens in images.boundary_cases(c.model):
            self.stage = name
            rendered = c.post("/dsv41/render/chat", body)
            layout = (rendered["prompt_token_ids"] == OCR_IDS and all(type(x) is int for x in rendered["prompt_token_ids"])
                      and type(rendered["image_count"]) is int and rendered["image_count"] == 1
                      and rendered["max_tokens"] == body["max_tokens"] and not rendered.get("fallback_reason"))
            before = log.read()
            reply = c.api_request(CHAT, body)
            if body.get("stream"):
                msg, finish, usage, errors = api.assemble_stream(reply["events"], include_usage=True)
                require(not errors, "invalid OCR stream")
            else:
                msg, finish, usage = api.choice_of(reply)
            launches = log.delta(before, True)
            answer = finish == "stop" and not msg.get("tool_calls") and (msg.get("content") or "").strip() == word
            slot = OCR_IDS.index(129264)
            ids = OCR_IDS[:slot] + [129264] * tokens + OCR_IDS[slot + 1:]
            budget = usage["prompt_tokens"] == len(ids)
            hits = usage["prompt_cache_hit_tokens"]
            # Low detail sends resized bytes to the engine. Native tokenizing
            # the original PNG would measure a different prompt in that case.
            messages = deepcopy(body["messages"])
            detail = messages[0]["content"][1]["image_url"].pop("detail")
            native_ids = None
            if detail == "high":
                query = {"model": c.model, "messages": messages,
                         "chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
                native = decode(c.request(c.engine, "/tokenize", query))
                native_ids = (native["tokens"] == ids and all(type(x) is int for x in native["tokens"])
                              and type(native["count"]) is int and native["count"] == len(ids))
            ok = answer and layout and budget and launches == 1 and hits == 0 and native_ids is not False
            self.record(name, ok, exact=answer, render_ok=layout, budget_ok=budget, native_ids_ok=native_ids,
                        prompt_tokens=usage["prompt_tokens"], encoder_calls=launches, kv_hits=hits)

    def execute(self):
        c = self.client
        tool_suite = self.args.suite == "tools"
        if not tool_suite:
            log = HeadLog(self.args.head_log)
        self.stage = "chat/model"
        models = decode(c.request(c.gateway, "/v1/models"))
        require(any(x["id"] == c.model for x in models["data"]), "served model not found")
        if not tool_suite:
            self.record(self.stage, True)
        # Require isolation before the first generation as well as after the last.
        self.stage = "gateway/initial_idle"
        require(c.idle(), "engine busy")
        if tool_suite:
            tools.run(self, decode, require)
            return
        self.record(self.stage, True)
        if self.args.suite == "boundary":
            self.boundary_checks(log)
        else:
            self.standard_checks(log)
        self.stage = "chat/post_images"
        self.record(self.stage, text_check(c, api.SMOKE))
        self.stage = "gateway/final_idle"
        self.record(self.stage, c.idle())
        self.stage = "gateway/witness"
        launches = log.read()
        self.record(self.stage, launches > 0 and len(log.modes) == 1, encoder_calls=launches,
                    causal_no_pad=True, stream_blocks=sorted(log.modes))

    def standard_checks(self, log):
        c = self.client
        for label, example in (("math", api.SMOKE), ("product", api.PRODUCT)):
            self.stage = "chat/" + label
            self.record(self.stage, text_check(c, example))
        nonce = secrets.token_hex(8)
        if self.args.suite == "gateway":
            self.gateway_checks(nonce)
        for name, request, colors in images.image_cases(c.model):
            self.stage = name
            ok, usage = image_check(c, name, request, colors)
            self.record(name, ok, prompt_tokens=usage["prompt_tokens"])
        if self.args.suite == "vision":
            for name, request, colors, fresh in images.cache_cases(c.model, nonce):
                self.stage = name
                before = log.read()
                ok, usage = image_check(c, name, request, colors)
                launches, hits = log.delta(before, fresh), usage["prompt_cache_hit_tokens"]
                self.record(name, ok and hits == 0 and launches == int(fresh),
                            order_ok=ok, fresh=fresh, encoder_calls=launches, kv_hits=hits)

    def run(self):
        suite = self.args.suite
        result = {"mode": "live", "suite": suite, "expected": sum(SUITES[suite].values()),
                  "checks": self.checks, "complete": False, "ok": False}
        try:
            self.execute()
            self.stage = "inventory"
            counts = Counter(name.split("/")[0] for name in self.checks)
            require(counts == SUITES[suite], "unexpected check inventory")
            require(self.client.chats == CHAT_REQUESTS[suite], "incomplete chat request count")
            if suite in RENDERS:
                require(self.client.renders == RENDERS[suite], "incomplete render request count")
            if suite == "boundary":
                require(sum(v.get("native_ids_ok") is not None for v in self.checks.values()) == 6,
                        "incomplete native token inventory")
            result["complete"] = True
        except Exception as exc:
            result["error"] = str(exc) if isinstance(exc, Failed) else type(exc).__name__
            result["stage"] = self.stage
        failed = [key for key, value in self.checks.items() if not value["ok"]]
        result.update(ok=result["complete"] and not failed, failed=failed, passed=len(self.checks) - len(failed),
                      chat_requests=self.client.chats)
        if suite in RENDERS:
            result["render_requests"] = self.client.renders
        if suite == "boundary":
            result["sections"] = {
                group: {"expected": SUITES[suite][group],
                        "passed": sum(v["ok"] for k, v in self.checks.items() if k.startswith(group + "/"))}
                for group in ("ocr", "challenge")}
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="send requests to an isolated local test server")
    parser.add_argument("--suite", choices=SUITES, default="gateway")
    parser.add_argument("--head-log", type=Path, help="live log of the head vLLM process, including startup")
    parser.add_argument("--gateway-port", type=int, default=8000)
    parser.add_argument("--engine-port", type=int, default=8001)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--timeout", type=int, default=1800, help="HTTP connection and read timeout in seconds")
    args = parser.parse_args(argv)
    if not (0 < args.gateway_port < 65536 and 0 < args.engine_port < 65536
            and args.engine_port != args.gateway_port and args.timeout > 0 and args.model.strip()):
        parser.error("use distinct valid TCP ports, a positive timeout and a nonempty model ID")
    if args.live and args.suite != "tools" and not args.head_log:
        parser.error("--live requires --head-log")
    if not args.live:
        sections = SUITES[args.suite]
        result = {"mode": "plan", "suite": args.suite, "expected": sum(sections.values()),
                  "sections": sections, "chat_requests": 0, "complete": False, "ok": None}
    else:
        result = Proof(args).run()
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return int(args.live and not result["ok"])


if __name__ == "__main__":
    sys.exit(main())
