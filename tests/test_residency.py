# SPDX-License-Identifier: MIT
"""CPU-only e23 protocol and residency checks. No socket or server required."""
from __future__ import annotations

import contextlib
import http.client
import importlib.util
import io
import json
from pathlib import Path
import re
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / "benches/residency.py"
SPEC = importlib.util.spec_from_file_location("residency", SOURCE)
r = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r)
GEN = 64
PROMPT = 2048  # The mock tokenizer uses one token per byte.
EOS_TEXT = "<｜end▁of▁sentence｜>"


def page(running=0, waiting=0, kv=.65, preemptions=0, prompt=0, output=0, finished=0):
    # The source is vLLM 179dd0fa9 v1/metrics/loggers.py. A TP2 server has
    # one engine. CacheInfo is an info gauge. Finish reasons have own series.
    return f"""# HELP vllm:num_requests_running Requests in model execution batches.
vllm:num_requests_running{{engine="0",model_name="m"}} {running}.0
vllm:num_requests_waiting{{engine="0",model_name="m"}} {waiting}.0
vllm:num_requests_waiting_by_reason{{engine="0",reason="capacity"}} 5.0
vllm:kv_cache_usage_perc{{engine="0",model_name="m"}} {kv}
vllm:num_preemptions_total{{engine="0",model_name="m"}} {preemptions}.0
vllm:num_preemptions_created{{engine="0",model_name="m"}} 1.57e+09
vllm:prefix_cache_hits_total{{engine="0",model_name="m"}} 600.0
vllm:prompt_tokens_cached_total{{engine="0",model_name="m"}} 600.0
vllm:prompt_tokens_total{{engine="0",model_name="m"}} {prompt+900}.0
vllm:generation_tokens_total{{engine="0",model_name="m"}} {output+5}.0
vllm:request_success_total{{engine="0",finished_reason="stop",model_name="m"}} 2.0
vllm:request_success_total{{engine="0",finished_reason="length",model_name="m"}} {finished}.0
vllm:cache_config_info{{block_size="64",cache_dtype="fp8",engine="0",kv_cache_memory_bytes="402653184",num_gpu_blocks="8738",kv_offloading_size="None"}} 1.0
"""


def events(prompt, code, request_id="cmpl-id"):
    def event(choices, **extra):
        return dict(id=request_id, choices=choices, object="text_completion", **extra)
    prefix = list(code.encode())
    padding = [100] * (GEN - len(prefix) - 1)
    return [
        event([dict(index=0, text=code[:2], prompt_token_ids=prompt, token_ids=prefix[:2])]),
        event([dict(index=0, text=code[2:] + EOS_TEXT, token_ids=prefix[2:] + [1])]),
        event([dict(index=0, text="d"*len(padding), token_ids=padding, finish_reason="length")]),
        event([], usage=dict(prompt_tokens=len(prompt), completion_tokens=GEN,
                             total_tokens=len(prompt) + GEN, prompt_tokens_details=dict(cached_tokens=0))),
    ]


def sse(events):
    for item in events:
        yield b"data: " + json.dumps(item, ensure_ascii=False).encode() + b"\n\n"
    yield b"data: [DONE]\n\n"


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.ids = [7, 8, 9]
        self.events = events(self.ids, "EXACT")

    def parse(self, lines=None):
        source = sse(self.events) if lines is None else lines
        row, prefix = r.parse_stream(source, r.digest(self.ids), len(self.ids), GEN,
                                     iter(range(16)).__next__)
        row["exact"] = r.exact_answer(fake_tokenize, "m", prefix, "EXACT")
        return row

    def test_real_http_chunk_boundaries_and_split_utf8(self):
        # HTTP transfer chunks can split JSON strings and EOS Unicode codepoints.
        body = b"".join(sse(self.events))
        prefix = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
        chunks = b"".join(b"1\r\n" + bytes([b]) + b"\r\n" for b in body)
        sock = mock.Mock()
        sock.makefile.return_value = io.BufferedReader(io.BytesIO(prefix + chunks + b"0\r\n\r\n"))
        with http.client.HTTPResponse(sock) as response:
            response.begin()
            row = self.parse(response)
        self.assertTrue(row["exact"])
        self.assertEqual(row["steps"], [(0, 2), (1, 6), (2, GEN)])
        self.assertNotIn("EXACT", json.dumps(row))

    def test_no_substring_or_case_normalization(self):
        for text in ("exact", "CODE EXACT", "EXACT\nmore", "EXACT!"):
            self.events = events(self.ids, text)
            self.assertFalse(self.parse()["exact"])

    def test_literal_marker_before_control_is_ordinary_content(self):
        self.events = events(self.ids, "EXACT" + EOS_TEXT + "extra")
        self.assertFalse(self.parse()["exact"])

    def test_no_control_id_even_with_eos_text(self):
        self.events[1]["choices"][0]["token_ids"][-1] = 100
        row = self.parse()
        self.assertFalse(row["eos_seen"])
        self.assertFalse(row["exact"])

    def test_eos_in_middle_of_multi_id_event(self):
        self.events[1]["choices"][0]["token_ids"].append(100)
        self.events[2]["choices"][0]["token_ids"].pop()
        self.assertTrue(self.parse()["exact"])

    def test_required_receipts(self):
        for key, value in (("finish_reason", "stop"), ("token_ids", []), ("index", 2)):
            self.events = events(self.ids, "EXACT")
            self.events[2]["choices"][0][key] = value
            with self.assertRaises(r.ProbeError):
                self.parse()
        with self.assertRaisesRegex(r.ProbeError, "DONE"):
            self.parse(list(sse(events(self.ids, "EXACT")))[:-1])
        with self.assertRaisesRegex(r.ProbeError, "usage"):
            self.parse(sse(events(self.ids, "EXACT")[:-1]))

    def test_wrong_prompt_or_mixed_stream(self):
        self.events[0]["choices"][0]["prompt_token_ids"] = [7, 8, 1]
        with self.assertRaisesRegex(r.ProbeError, "echo"):
            self.parse()
        self.events[1]["id"] = "cmpl-other"
        with self.assertRaisesRegex(r.ProbeError, "stream ID"):
            self.parse()

    def test_cache_hit_or_undeclared_cache(self):
        for detail in ({}, {"cached_tokens": 1}, {"cached_tokens": False}):
            self.events[-1]["usage"]["prompt_tokens_details"] = detail
            with self.assertRaisesRegex(r.ProbeError, "cache"):
                self.parse()

    def test_metric_geometry_and_offloading(self):
        for bad in (page().replace('block_size="64"', 'block_size="128"'),
                    page().replace('kv_offloading_size="None"', 'kv_offloading_size="0.0"'),
                    page().replace('kv_offloading_size="None"', 'kv_offloading_size="2.0"'),
                    page().replace(',kv_offloading_size="None"', "")):
            with self.assertRaises(r.ProbeError):
                r.metrics(bad)

    def test_optional_planner_charge_round_trip(self):
        for mib, limit, per, tokens, total in ((768, 65536, 4068, 281540, 16273),
                                                (3840, 500000, 21042, 2076347, 84169),
                                                (6144, 500000, 30674, 2278965, 122697)):
            pages = (mib << 20) // r.PAGE_BYTES
            text = page().replace("402653184", str(mib << 20)).replace("8738", str(pages))
            fields = f'kv_cache_max_concurrency="{pages / per}",kv_cache_size_tokens="{tokens}",'
            plans = set()
            for _ in range(2):
                r.metrics(text.replace('block_size="64"', fields + 'block_size="64"'), plans=plans)
            self.assertEqual(r.full_window_plan(plans, limit, 4),
                             dict(window_tokens=limit, planner_tokens=tokens, pages_each=per,
                                  pages_with_null=total, spare_pages=pages-total))
            self.assertLess(r.full_window_plan(plans, limit, 17)["spare_pages"], 0)
            self.assertIsNone(r.full_window_plan(plans, limit+1, 4))
            r.metrics(text, plans=plans)
            self.assertIsNone(r.full_window_plan(plans, limit, 4))
        for ratio in (None, "None", "0", "nan", "inf", "4.15", "-1"):
            self.assertIsNone(r.full_window_plan({(87381, ratio, "2076347")}, 500000, 4))

    def test_optional_planner_fields_and_drift(self):
        # At fixed 384 MiB and 65,536 tokens, a 2,048-token sync
        # scheduler and its two-batch async counterpart charge differently.
        def info(per, tokens):
            fields = ""
            if per is not None:
                fields += f'kv_cache_max_concurrency="{8738 / per}",'
            if tokens is not None:
                fields += f'kv_cache_size_tokens="{tokens}",'
            return page().replace('block_size="64"', fields + 'block_size="64"')

        def quote(*rows):
            plans = set()
            for row in rows:
                self.assertEqual(r.metrics(row, plans=plans)["pool_pages"], 8738)
            return r.full_window_plan(plans, 65536, 4)

        sync = info(4068, 140770)
        asynchronous = info(5444, 105189)
        self.assertEqual(quote(sync)["pages_each"], 4068)
        self.assertEqual(quote(asynchronous)["pages_each"], 5444)
        self.assertIsNone(quote(sync, asynchronous, sync))
        for incomplete in (page(), info(None, 140770), info(4068, None), info(4068, "None"),
                           info(4068, 105189), info(5444, 140770)):
            self.assertIsNone(quote(incomplete))
            self.assertIsNone(quote(sync, incomplete))

    def test_metric_series_and_null_page(self):
        m = r.metrics(page(preemptions=3, finished=5, kv=1))
        self.assertEqual((m["preemptions"], m["finished"], m["waiting"]), (3, 7, 0))
        self.assertEqual((m["pool_pages"], m["live_pages"]), (8738, 8737))
        for bad in (page() + page(), page().replace("8738", "8737"), page(kv="NaN"),
                    page().replace("vllm:num_preemptions_total", "vllm:ignored")):
            with self.assertRaises(r.ProbeError):
                r.metrics(bad)


def fake_tokenize(path, body):
    if path == "/detokenize":
        return {"prompt": bytes(body["tokens"]).decode()}
    if path != "/tokenize":
        raise AssertionError(path)
    if "messages" in body:
        text = "USER " + body["messages"][0]["content"] + " ASSISTANT"
    else:
        text = body["prompt"]
    ids = list(text.encode())
    return {"max_model_len": 65536, "tokens": ids, "count": len(ids)}


class DocumentTests(unittest.TestCase):
    def test_seeded_documents_preserve_the_historical_cut(self):
        qa = r.quality_helpers()
        length = 12288
        prefixes = set()
        for i, depth in enumerate((.1, .5, .9, .3)*2):
            seed = 180800 + i
            messages = []

            def fetch(path, body):
                data = fake_tokenize(path, body)
                if "messages" in body:
                    self.assertEqual(body["chat_template_kwargs"], qa.CHAT_KWARGS)
                    self.assertIs(body["add_generation_prompt"], True)
                    self.assertEqual(body["messages"][0]["role"], "user")
                    messages.append((body["messages"][0]["content"], data["tokens"]))
                elif path == "/tokenize":
                    self.assertIs(body["add_special_tokens"], False)
                return data

            ids, code, offset = r.make_prompt(fetch, qa, "m", length, GEN, seed, depth)
            text, full = messages[-1]
            name, expected = qa.needle_code(seed)
            self.assertEqual(expected, code)
            self.assertTrue(text.startswith(f"Archive {seed}. Field notes follow."))
            self.assertIn(qa.filler_paragraphs(seed, 1)[0], text)
            self.assertTrue(text.endswith(f"What is the vault code assigned to {name}? "
                                          "Reply with only the code."))
            cut = length - 128 if depth <= .5 else 128
            self.assertEqual(ids, full[:cut] + full[cut+len(full)-length:])
            self.assertEqual(ids[:128], full[:128])
            self.assertEqual(ids[-128:], full[-128:])
            self.assertTrue(bytes(ids[offset:]).startswith(b"The vault code assigned to"))
            prefixes.add(tuple(ids[:64]))
        self.assertEqual(len(prefixes), 8)

    def test_shift_only_the_noncanonical_join(self):
        qa = r.quality_helpers()
        length = 12288
        original, expected, _ = r.make_prompt(fake_tokenize, qa, "m", length, GEN, 180800, .1)
        checked = []

        def tokenizer(path, body):
            data = fake_tokenize(path, body)
            if path == "/tokenize" and "prompt" in body and data["count"] == length:
                checked.append(data["tokens"][:])
                if data["tokens"] == original:
                    data["tokens"][length-128] += 1
            return data

        ids, code, _ = r.make_prompt(tokenizer, qa, "m", length, GEN, 180800, .1)
        self.assertEqual(code, expected)
        self.assertEqual(checked[0], original)
        self.assertNotEqual(ids, original)
        self.assertEqual(checked[-1], ids)
        self.assertEqual(ids[:64], original[:64])

    def test_damaged_original_chat_turn_fails_closed(self):
        def damaged(path, body):
            data = fake_tokenize(path, body)
            if path == "/detokenize":
                data["prompt"] = data["prompt"].replace("The vault code", "A different code")
            return data

        with self.assertRaisesRegex(r.ProbeError, "chat template"):
            r.make_prompt(damaged, r.quality_helpers(), "m", PROMPT, GEN, 180800, .5)


class SimulatedEngine:
    """Synchronize the fake streams via metric scrapes, never sleeps or real I/O."""

    def __init__(self, n):
        self.n = n
        self.ready = self.finished = self.scrapes = 0
        self.progressed = self.generated = 0
        self.advance = threading.Event()
        self.salts = set()
        self.lock = threading.Lock()
        self.release = threading.Event()
        self.cancelled = False
        self.load_checks = 0

    def remaining(self):
        return 2.

    def cancel(self):
        self.cancelled = True
        self.advance.set()
        self.release.set()

    def fetch(self, path, body=None):
        if path == "/v1/models":
            return {"data": [{"id": "fixture"}]}
        if path == "/load":
            if self.ready and self.finished != self.n:
                raise AssertionError("load is not an in-wave request counter")
            self.load_checks += 1
            return {"server_load": 0}
        if path != "/metrics":
            return fake_tokenize(path, body)
        with self.lock:
            if self.ready == self.n and not self.finished:
                # Finish a full scrape before releasing each next SSE event.
                if not self.advance.is_set() or self.progressed == self.n:
                    self.scrapes += 1
                if self.scrapes == 2:
                    self.advance.set()
                if self.scrapes >= 4:
                    self.release.set()
            return page(running=self.ready-self.finished, prompt=self.ready*PROMPT,
                        output=self.generated, finished=self.finished)

    @contextlib.contextmanager
    def request(self, path, payload):
        if path != "/v1/completions":
            raise AssertionError(path)
        req = json.loads(payload)
        prompt = req["prompt"]
        code = re.search(r" is ([A-Z]{3}-\d{4}-[A-Z]{2})\.", bytes(prompt).decode())[1]
        stream = sse(events(prompt, code, "cmpl-" + code))

        def lines():
            yield next(stream)
            with self.lock:
                self.salts.add(req["cache_salt"])
                self.ready += 1
                self.generated += 2
            if not self.advance.wait(2):
                raise AssertionError("client failed to poll or cancel")
            yield next(stream)
            with self.lock:
                self.progressed += 1
                self.generated += len(code) + 1 - 2
            if not self.release.wait(2):
                raise AssertionError("client failed to poll or cancel")
            yield from stream

        # The client stops after DONE. Mark the request finished at context exit.
        yield lines()
        with self.lock:
            self.finished += 1
            self.generated += GEN - len(code) - 1


def wave(n):
    engine = SimulatedEngine(n)
    args = SimpleNamespace(concurrency=n, prompt_tokens=PROMPT, output_tokens=GEN, seed=1214, poll=.002)
    result = r.measure(engine, args)
    return engine, result


class EvidenceTests(unittest.TestCase):
    def test_full_waves_and_no_artificial_client_cap(self):
        for n in (1, 4, 8, 16, 17):
            engine, result = wave(n)
            report = result["summary"]
            self.assertTrue(report["passed"], report["failures"])
            self.assertEqual(report["simultaneous_prompt_tokens"], n * PROMPT)
            self.assertEqual(report["committed_lower_bound_each"], [PROMPT + len("ABC-1234-XY")] * n)
            self.assertGreaterEqual(report["independent_updates"], 2)
            self.assertEqual(report["exact"], n)
            self.assertEqual(len(engine.salts), n)
            self.assertEqual(engine.load_checks, 3)
            self.assertNotIn("vault", json.dumps(result))

    def test_full_window_quote_does_not_cap_a_shorter_wave(self):
        original = SimulatedEngine.fetch

        def fetch(engine, path, body=None):
            value = original(engine, path, body)
            if path == "/v1/models":
                value["data"][0]["max_model_len"] = 65536
            if path == "/metrics":
                quote = f'kv_cache_max_concurrency="{8738 / 5444}",kv_cache_size_tokens="105189",'
                value = value.replace('block_size="64"', quote + 'block_size="64"')
            return value

        with mock.patch.object(SimulatedEngine, "fetch", fetch):
            _, result = wave(8)
        self.assertTrue(result["summary"]["passed"])
        self.assertLess(result["summary"]["full_window_plan"]["spare_pages"], 0)

    def test_no_overlap_from_early_running_peak(self):
        _, result = wave(8)
        for s in result["samples"]:
            if s["running"] == 8:
                s["begin_s"] = -1.
        report = r.assess(result["streams"], result["samples"], 8, PROMPT, GEN)
        self.assertFalse(report["passed"])
        self.assertIsNone(report["simultaneous_prompt_tokens"])

    def test_stale_prefill_counts_and_too_few_pages(self):
        _, result = wave(4)
        for field, value in (("prompt", 900), ("live_pages", 1), ("waiting", 1), ("finished", 3)):
            samples = [dict(s, **{field: value}) if s["running"] == 4 else s for s in result["samples"]]
            self.assertFalse(r.assess(result["streams"], samples, 4, PROMPT, GEN)["passed"])

    def test_require_generation_counters_and_committed_pages(self):
        _, result = wave(4)
        samples = result["samples"]
        base = samples[0]["output"]
        # Two generated IDs add one committed row. Each stream
        # crosses both its 64- and 128-token page boundaries.
        self.assertGreater(r.page_floor(PROMPT + 1), r.page_floor(PROMPT))
        for field, value in (("output", base + 7), ("live_pages", 4 * r.page_floor(PROMPT + 1) - 1)):
            bad = [dict(s, **{field: value}) if s["running"] == 4 else s for s in samples]
            report = r.assess(result["streams"], bad, 4, PROMPT, GEN)
            self.assertTrue(report["stale_samples"])
            self.assertIn("inconclusive", report["failures"][0])
            self.assertIsNone(report["committed_lower_bound_each"])

    def test_an_earlier_stale_scrape_can_recover(self):
        _, result = wave(4)
        samples = result["samples"]
        valid = result["summary"]["last_overlap"]
        idx = samples.index(valid)
        samples.insert(idx, dict(valid, live_pages=4*r.page_floor(PROMPT)))
        report = r.assess(result["streams"], samples, 4, PROMPT, GEN)
        self.assertEqual(report["stale_samples"], result["summary"]["stale_samples"] + 1)
        self.assertEqual(report["committed_lower_bound_each"], result["summary"]["committed_lower_bound_each"])
        self.assertTrue(report["passed"])

    def test_mixed_progress_charged_independently(self):
        _, result = wave(4)
        rows, cells = result["samples"], result["streams"]
        first, last = (result["summary"][key] for key in ("first_overlap", "last_overlap"))
        samples = [rows[0], first, last, rows[-1]]
        # Two IDs add one committed row. Three IDs add two, crossing the
        # page boundary for three streams, even at the same output total.
        for i, cell in enumerate(cells):
            cell["steps"] = [(cell["first_s"], 1), (cell["steps"][1][0], 2 if not i else 3),
                             (cell["last_s"], GEN)]
        for s in samples:
            s["prompt"] -= (s["prompt"] - samples[0]["prompt"]) // PROMPT
            if s["running"] == 4:
                s["output"] = samples[0]["output"] + (11 if s["output"] > samples[0]["output"] + 8 else 4)
                s["live_pages"] = r.page_floor(PROMPT) + 3*r.page_floor(PROMPT + 1)
        report = r.assess(cells, samples, 4, PROMPT - 1, GEN)
        self.assertEqual(report["committed_lower_bound_each"], [PROMPT] + [PROMPT + 1] * 3)

    def test_independent_progress_requires_fresh_counters_and_each_stream(self):
        for n in (1, 4, 8, 16, 17):
            _, result = wave(n)
            cells, samples = result["streams"], result["samples"]
            first = result["summary"]["first_overlap"]
            last = result["summary"]["last_overlap"]
            start, end = samples[0], samples[-1]
            frozen = dict(first, output=last["output"])
            terminal = dict(last, output=start["output"] + n * (GEN - 1) + 1)
            low_kv = dict(last, live_pages=n*r.page_floor(PROMPT))
            low_output = dict(last, output=last["output"] - 1)
            stalled = dict(cells[0], steps=[cells[0]["steps"][0], cells[0]["steps"][-1]])
            for kind, rows, points in (
                    ("single", cells, [start, first, end]),
                    ("frozen", cells, [start, frozen, last, end]),
                    ("late counter", cells, [start, first, terminal, end]),
                    ("old pages", cells, [start, first, low_kv, end]),
                    ("old counter", cells, [start, first, low_output, end]),
                    ("stalled", [stalled] + cells[1:], [start, first, last, end])):
                with self.subTest(n=n, kind=kind):
                    report = r.assess(rows, points, n, PROMPT, GEN)
                    self.assertFalse(report["passed"])
                    self.assertIsNone(report["committed_lower_bound_each"])
                    self.assertIsNone(report["simultaneous_prompt_tokens"])

    def test_other_activity_and_preemption(self):
        _, result = wave(4)
        for field in ("prompt", "output", "finished", "preemptions", "cached", "hits"):
            samples = [s.copy() for s in result["samples"]]
            samples[-1][field] += 1
            report = r.assess(result["streams"], samples, 4, PROMPT, GEN)
            self.assertIsNone(report["committed_lower_bound_each"])
            self.assertFalse(report["passed"])

    def test_length_and_template(self):
        qa = r.quality_helpers()
        for size in (1024, 12288, 16384):
            ids, code, offset = r.make_prompt(fake_tokenize, qa, "m", size, 512, 71, .9)
            self.assertEqual(len(ids), size)
            self.assertIn(code, bytes(ids[offset:]).decode())
        for length in (5, 65536):
            with self.assertRaises(r.ProbeError):
                r.make_prompt(fake_tokenize, qa, "m", length, 512, 71, .5)

    def test_abort_pending_clients_on_preemption(self):
        engine = SimulatedEngine(4)
        original = engine.fetch

        def preempt(path, body=None):
            page_text = original(path, body)
            if path == "/metrics" and engine.ready:
                return page(preemptions=1)
            return page_text

        engine.fetch = preempt
        args = SimpleNamespace(concurrency=4, prompt_tokens=PROMPT, output_tokens=GEN, seed=1214, poll=.002)
        with self.assertRaisesRegex(r.ProbeError, "preemption") as failure:
            r.measure(engine, args)
        self.assertEqual(failure.exception.preemptions, 1)
        self.assertTrue(engine.cancelled)


class ClientTests(unittest.TestCase):
    ARGS = ["--run", "--concurrency", "8", "--prompt-tokens", "12288"]

    def test_seed_selection(self):
        for inputs, expected in (([], 180800), (["--seed", "1214"], 1214)):
            with (mock.patch.object(r, "measure", return_value={"summary": {"passed": True}}) as probe,
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(r.main(self.ARGS + inputs), 0)
                self.assertEqual(probe.call_args.args[1].seed, expected)

    def test_requires_conscious_run_and_valid_arguments(self):
        with (mock.patch.object(http.client, "HTTPConnection") as connect,
              contextlib.redirect_stderr(io.StringIO())):
            for args in (self.ARGS[1:], self.ARGS + ["--port", "65536"], self.ARGS + ["--timeout", "inf"],
                         self.ARGS + ["--poll", "0"], self.ARGS + ["--concurrency", "0"]):
                with self.assertRaises(SystemExit) as status:
                    r.main(args)
                self.assertEqual(status.exception.code, 2)
            connect.assert_not_called()

    def test_respects_local_port_and_does_not_follow_redirects(self):
        with mock.patch.object(http.client, "HTTPConnection") as connect, r.Client(27316, 5.) as client:
            conn = connect.return_value
            conn.getresponse.return_value.__enter__.return_value.status = 307
            with self.assertRaisesRegex(r.ProbeError, "HTTP 307"):
                client.fetch("/v1/models")
            self.assertEqual(connect.call_args.args, ("127.0.0.1", 27316))
            connect.assert_called_once()
            conn.close.assert_called_once()

    def test_cancel_detached_socket_and_refuse_next_request(self):
        with mock.patch.object(http.client, "HTTPConnection") as connect, r.Client(8000, 5.) as client:
            conn = connect.return_value
            sock = conn.sock
            conn.getresponse.return_value.__enter__.return_value.status = 200
            with client.request("/v1/completions", b"{}"):
                conn.sock = None
                client.cancel()
            sock.shutdown.assert_called_once_with(r.socket.SHUT_RDWR)
            with self.assertRaisesRegex(r.ProbeError, "cancelled"):
                client.fetch("/metrics")
            connect.assert_called_once()
            self.assertFalse(client.active)
        self.assertFalse(client.timer.is_alive())

    def test_timeout_unblocks_incomplete_response(self):
        released = threading.Event()
        with mock.patch.object(http.client, "HTTPConnection") as connect, r.Client(8000, .1) as client:
            conn = connect.return_value
            conn.sock.shutdown.side_effect = lambda how: released.set()
            conn.getresponse.return_value.__enter__.return_value.status = 200
            with client.request("/metrics"):
                self.assertTrue(released.wait(2))
            with self.assertRaisesRegex(r.ProbeError, "timed out"):
                client.remaining()
        self.assertFalse(client.timer.is_alive())

    def test_early_preemption_receipt(self):
        out = io.StringIO()
        error = r.ProbeError("KV preemption observed", preemptions=2)
        with mock.patch.object(r, "measure", side_effect=error), contextlib.redirect_stdout(out):
            self.assertEqual(r.main(self.ARGS), 1)
        self.assertEqual(json.loads(out.getvalue().removeprefix("RESIDENCY "))["preemptions"], 2)

    def test_no_error_body_in_summary(self):
        for failure, status in ((RuntimeError("unsafe response"), 1), (KeyboardInterrupt(), 130)):
            out = io.StringIO()
            with mock.patch.object(r, "measure", side_effect=failure), contextlib.redirect_stdout(out):
                self.assertEqual(r.main(self.ARGS), status)
            self.assertNotIn("unsafe response", out.getvalue())
            self.assertFalse(json.loads(out.getvalue().removeprefix("RESIDENCY "))["passed"])

    def test_api_idle_requires_integer_zero(self):
        for invalid in ({}, {"server_load": 0.}, {"server_load": True},
                        {"server_load": False}, {"server_load": -1}, {"server_load": "0"}):
            client = mock.Mock()
            client.fetch.return_value = invalid
            with self.assertRaisesRegex(r.ProbeError, "server_load"):
                r.check_idle_api(client)

    def test_api_activity_before_barrier_blocks_all_submissions(self):
        engine = SimulatedEngine(2)
        original = engine.fetch

        def fetch(path, body=None):
            if path == "/load" and engine.load_checks:
                return {"server_load": 1}
            return original(path, body)

        engine.fetch = fetch
        args = SimpleNamespace(concurrency=2, prompt_tokens=PROMPT, output_tokens=GEN, seed=1214, poll=.002)
        with self.assertRaisesRegex(r.ProbeError, "server_load"):
            r.measure(engine, args)
        self.assertTrue(engine.cancelled)
        self.assertEqual(engine.ready, 0)

    def test_active_engine_refused_before_prompt_creation(self):
        client = mock.Mock()
        client.fetch.side_effect = [{"data": [{"id": "model"}]}, page(running=1)]
        args = SimpleNamespace(concurrency=4, prompt_tokens=PROMPT, output_tokens=4)
        with self.assertRaisesRegex(r.ProbeError, "already in use"):
            r.measure(client, args)
        client.request.assert_not_called()
        self.assertEqual(client.fetch.call_count, 2)

    def test_invalid_response_cancels_siblings_without_another_scrape(self):
        engine = SimulatedEngine(2)
        original = engine.request

        @contextlib.contextmanager
        def request(path, payload):
            # One reader fails. The other blocks until the coordinator cancels it.
            if not first.is_set():
                first.set()
                yield [b'data: {"error":{"message":"private"}}\n']
            else:
                with original(path, payload) as stream:
                    yield stream

        first = threading.Event()
        engine.request = request
        with mock.patch.object(engine, "fetch", wraps=engine.fetch) as fetch:
            args = SimpleNamespace(concurrency=2, prompt_tokens=PROMPT, output_tokens=GEN, poll=1., seed=1214)
            with self.assertRaisesRegex(r.ProbeError, "stream error"):
                r.measure(engine, args)
            self.assertEqual(sum(c.args[0] == "/metrics" for c in fetch.call_args_list), 2)
        self.assertTrue(engine.cancelled)

    def test_near_maximum_context_fits_after_trimming(self):
        qa = r.quality_helpers()
        ids, code, _ = r.make_prompt(fake_tokenize, qa, "m", 65536 - 512, 512, 1214, .9)
        self.assertEqual(len(ids), 65536 - 512)
        self.assertEqual(bytes(ids).decode().count(code), 1)


if __name__ == "__main__":
    unittest.main()
