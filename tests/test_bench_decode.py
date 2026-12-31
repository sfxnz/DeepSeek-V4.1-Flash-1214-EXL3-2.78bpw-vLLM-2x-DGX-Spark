#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import statistics
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = {
    "phase": "prose", "domain": "prose", "temperature": 1.0, "thinking": True,
    "requested_temperature": 1.0, "effective_temperature": 1.0, "temperature_source": "gateway_render",
    "ignore_eos": False, "reasoning_chunks": 1, "reasoning_only": False,
}


def rendered(max_tokens=200, effective=1.0):
    return {"fallback_reason": None, "thinking": True, "image_count": 0, "max_tokens": max_tokens,
            "sampling": {"max_tokens": max_tokens, "ignore_eos": False, "temperature": effective},
            "prompt_token_ids": list(range(20))}


def as_json(value):
    return io.BytesIO(json.dumps(value).encode())


def headerless_stream():
    return io.BytesIO(
        b'data: {"choices":[{"delta":{"reasoning":"thought text"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"answer text"},"finish_reason":"stop"}]}\n\n'
        b'data: {"usage":{"prompt_tokens":20,"completion_tokens":78,"completion_tokens_details":'
        b'{"reasoning_tokens":5}}}\n\n'
        b'data: [DONE]\n\n'
    )


def _load_bench():
    path = ROOT / "bench_decode.py"
    spec = importlib.util.spec_from_file_location("bench_decode", path)
    if spec is None or spec.loader is None:
        raise AssertionError("cannot load bench_decode.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BenchDecodeArithmeticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bench = _load_bench()

    def test_decode_tokens_drops_first_completion_token(self) -> None:
        self.assertEqual(self.bench.decode_tokens(200), 199)
        self.assertEqual(self.bench.decode_tokens(1), 0)
        self.assertEqual(self.bench.decode_tokens(0), 0)

    def test_decode_rate_on_fixture_stream(self) -> None:
        # 200 completion tokens, first is TTFT, 19.9 s of decode wall → 10 tok/s.
        self.assertAlmostEqual(self.bench.decode_rate(200, 19.9), 10.0)
        self.assertEqual(self.bench.decode_rate(200, 0.0), 0.0)
        self.assertEqual(self.bench.decode_rate(1, 5.0), 0.0)

    def test_aggregate_rate_on_fixture_wave(self) -> None:
        # Two streams of 200 completion tokens, wall 21 s, median TTFT 1 s.
        # decode tokens = 2 * 199 = 398 over 20 s → 19.9 tok/s.
        rate = self.bench.aggregate_rate([200, 200], 21.0, 1.0)
        self.assertAlmostEqual(rate, 19.9)
        self.assertEqual(self.bench.aggregate_rate([200], 0.5, 1.0), 0.0)

    def test_median_key_matches_statistics_median(self) -> None:
        rows = [{"decode_tok_s": 8.0}, {"decode_tok_s": 10.0}, {"decode_tok_s": 12.0}]
        self.assertEqual(
            self.bench.median_key(rows, "decode_tok_s"),
            statistics.median([8.0, 10.0, 12.0]),
        )

    def test_reject_unsupported_protocol_before_network_access(self) -> None:
        self.assertEqual(set(self.bench.PHASES), {"prose", "prose_long", "sampled_prose"})
        invalid = [("--phase", p) for p in ("both", "all", "code", "structured")]
        invalid += [("--temperature", t) for t in ("model", "0", "0.2", ".699", "1.01", "nan", "inf")]
        invalid += [("--max-tokens", "1"), ("--thinking", "false")]
        with mock.patch.object(self.bench.urllib.request, "urlopen") as send:
            for args in invalid:
                with self.subTest(args=args), mock.patch.object(sys, "argv", ["bench_decode.py", *args]), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                    self.bench.main()
                self.assertEqual(exc.exception.code, 2)
            send.assert_not_called()

    def test_direct_calls_cannot_bypass_the_protocol(self) -> None:
        prompt = self.bench.PHASES["prose"]
        with mock.patch.object(self.bench.urllib.request, "urlopen") as send:
            for value in (None, True, False, "0.8", 0, 0.2, 1.1, float("nan")):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    self.bench.stream_one("unused", "model", prompt, 20, temperature=value)
            with self.assertRaises(ValueError):
                self.bench.stream_one("unused", "model", prompt, 20, ignore_eos=True)
            with self.assertRaises(ValueError):
                self.bench.stream_one("unused", "model", "Write code", 20)
            with self.assertRaises(ValueError):
                self.bench.wave("unused", "model", ["Write code"], 20, 1)
            send.assert_not_called()

    def test_acceptance_empty_when_counters_missing(self) -> None:
        self.assertEqual(self.bench.acceptance(None, None), {})
        before = {"num_drafts": 0.0, "num_draft_tokens": 0.0, "num_accepted_tokens": 0.0}
        after = {"num_drafts": 10.0, "num_draft_tokens": 50.0, "num_accepted_tokens": 20.0}
        got = self.bench.acceptance(before, after)
        self.assertAlmostEqual(got["acceptance_len"], 3.0)
        self.assertAlmostEqual(got["draft_acceptance_rate"], 0.4)


class BenchDecodeHonestyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bench = _load_bench()

    def test_percentile_is_linear_interpolation(self) -> None:
        xs = [5.0, 1.0, 3.0, 2.0, 4.0]
        self.assertEqual(self.bench.percentile(xs, 50), 3.0)
        self.assertAlmostEqual(self.bench.percentile(xs, 90), 4.6)
        self.assertAlmostEqual(self.bench.percentile(xs, 99), 4.96)
        self.assertEqual(self.bench.percentile([7.0], 99), 7.0)
        self.assertIsNone(self.bench.percentile([], 50))
        got = self.bench.pct_fields(xs, "ttft_s")
        self.assertEqual(sorted(got), ["ttft_s_p50", "ttft_s_p90", "ttft_s_p99"])

    def test_inter_chunk_gaps_in_ms(self) -> None:
        gaps = self.bench.inter_chunk_ms([1.0, 1.065, 1.2])
        self.assertEqual(len(gaps), 2)
        self.assertAlmostEqual(gaps[0], 65.0)
        self.assertAlmostEqual(gaps[1], 135.0)
        self.assertEqual(self.bench.inter_chunk_ms([1.0]), [])

    def test_post_eos_fraction_on_audit_probe(self) -> None:
        # Audit probe: prose stops at 78 tokens; the frozen cell runs to 200.
        self.assertAlmostEqual(self.bench.post_eos_fraction(200, 78, "stop"), 0.61)
        # Probe hit max_tokens: no EOS seen, nothing is post-EOS.
        self.assertEqual(self.bench.post_eos_fraction(200, 200, "length"), 0.0)
        self.assertEqual(self.bench.post_eos_fraction(200, 250, "stop"), 0.0)
        self.assertEqual(self.bench.post_eos_fraction(0, 78, "stop"), 0.0)

    def test_ms_per_step_on_synthetic_counts(self) -> None:
        # 201 completion tokens leave 200 tokens after TTFT.
        # Two accepted tokens per step give 100 steps in five seconds.
        self.assertAlmostEqual(self.bench.ms_per_step(201, 5.0, 2.0), 50.0)
        self.assertIsNone(self.bench.ms_per_step(201, 5.0, None))
        self.assertIsNone(self.bench.ms_per_step(1, 5.0, 2.0))
        self.assertIsNone(self.bench.ms_per_step(201, 0.0, 2.0))

    def test_cell_summary_per_run_acceptance_and_percentiles(self) -> None:
        rows = [
            {**PROTOCOL, "phase": "prose_long", "decode_tok_s": 30.0, "ttft_s": 0.2, "completion_tokens": 200,
             "decode_s": 199 / 30.0, "inter_chunk_ms": [60.0, 70.0],
             "finish_reason": "length", "acceptance_len": 2.0},
            {**PROTOCOL, "phase": "prose_long", "decode_tok_s": 40.0, "ttft_s": 0.4, "completion_tokens": 200,
             "decode_s": 199 / 40.0, "inter_chunk_ms": [80.0],
             "finish_reason": "length", "acceptance_len": 3.0},
        ]
        run_accs = [{"acceptance_len": 2.0}, {"acceptance_len": 3.0}]
        pooled = {"acceptance_len": 2.5, "draft_acceptance_rate": 0.5}
        got = self.bench.cell_summary("prose_long", 1, rows, [30.0, 40.0], run_accs, pooled)
        self.assertEqual(got["run_acceptance_len"], [2.0, 3.0])
        self.assertEqual(got["median_run_acceptance_len"], 2.5)
        self.assertEqual(got["acceptance_len"], 2.5)  # pooled field kept
        # ms/step: 1000/30*2 = 66.67 and 1000/40*3 = 75 -> median 70.83
        self.assertAlmostEqual(got["median_ms_per_step"], (2000 / 30 + 75.0) / 2)
        self.assertEqual(got["inter_chunk_ms_p50"], 70.0)
        self.assertAlmostEqual(got["ttft_s_p50"], 0.3)
        self.assertEqual(got["finish_reasons"], {"length": 2})
        self.assertEqual(got["n"], 2)

    def test_cell_summary_without_metrics(self) -> None:
        rows = [{**PROTOCOL, "decode_tok_s": 30.0, "ttft_s": 0.2, "completion_tokens": 200,
                 "decode_s": 6.6, "inter_chunk_ms": [], "finish_reason": None}]
        got = self.bench.cell_summary("prose", 1, rows, [30.0], [{}], {})
        self.assertIsNone(got["median_run_acceptance_len"])
        self.assertIsNone(got["median_ms_per_step"])
        self.assertIsNone(got["inter_chunk_ms_p50"])
        self.assertNotIn("acceptance_len", got)

    def test_summary_rejects_unverified_or_mixed_protocols(self) -> None:
        for field, value in (
            ("domain", "code"), ("phase", "prose_long"), ("temperature", 0.7),
            ("temperature", 0), ("thinking", False), ("thinking", 1),
            ("ignore_eos", True), ("reasoning_chunks", 0), ("reasoning_chunks", True),
            ("requested_temperature", 0.8), ("effective_temperature", 0.8),
            ("requested_temperature", True), ("effective_temperature", True),
            ("effective_temperature", None), ("temperature_source", "direct_request"),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.bench.cell_summary("prose", 2, [PROTOCOL, {**PROTOCOL, field: value}], [], [], {})
        for missing in ("temperature", "domain", "thinking", "reasoning_chunks",
                        "requested_temperature", "effective_temperature", "temperature_source"):
            unverified = {k: v for k, v in PROTOCOL.items() if k != missing}
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                self.bench.cell_summary("prose", 1, [unverified], [], [], {})

    def test_stream_one_records_finish_reason_and_chunk_gaps(self) -> None:
        events = [
            {"choices": [{"delta": {"reasoning_content": "private thought"}}]},
            {"choices": [{"delta": {"content": "B"}}]},
            {"choices": [{"delta": {"content": "C"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 3,
                                      "completion_tokens_details": {"reasoning_tokens": 1}}},
        ]
        lines = [f"data: {json.dumps(e)}\n".encode() for e in events] + [b"data: [DONE]\n"]
        sent = {}

        @contextlib.contextmanager
        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/dsv41/render/chat"):
                sent.update(json.loads(req.data))
                yield as_json(rendered())
                return
            self.assertEqual(sent, json.loads(req.data))
            sent.update(json.loads(req.data.decode()))
            resp = io.BytesIO(b"".join(lines))
            resp.headers = {"x-dsv41-gateway": "api"}
            yield resp

        with mock.patch.object(self.bench.urllib.request, "urlopen", fake_urlopen), \
                mock.patch.object(self.bench.time, "perf_counter", side_effect=[10, 11, 13, 14, 15]):
            row = self.bench.stream_one("http://x/v1/chat/completions", "m",
                                        self.bench.PHASES["prose"], 200, temperature=0.7)
        self.assertFalse(sent["ignore_eos"])
        self.assertEqual(sent["temperature"], 0.7)
        self.assertEqual(sent["chat_template_kwargs"], {"thinking": True, "enable_thinking": True})
        self.assertEqual(row["requested_temperature"], 0.7)
        self.assertEqual(row["effective_temperature"], 1.0)
        self.assertEqual(row["temperature"], 1.0)
        self.assertEqual(row["temperature_source"], "gateway_render")
        self.assertEqual(self.bench.verified_protocol("prose", [row], 0.7)["temperature"], 1.0)
        self.assertIs(row["thinking"], True)
        self.assertEqual(row["domain"], "prose")
        self.assertEqual(row["reasoning_tokens"], 1)
        self.assertEqual(row["reasoning_chunks"], 1)
        self.assertNotIn("private thought", json.dumps(row))
        self.assertEqual(row["ttft_s"], 1)
        self.assertEqual(row["decode_s"], 4)
        self.assertEqual(row["inter_chunk_ms"], [2000, 1000])
        self.assertEqual(row["finish_reason"], "stop")
        self.assertEqual(row["chunks"], 3)
        self.assertEqual(len(row["inter_chunk_ms"]), 2)
        self.assertEqual(row["completion_tokens"], 3)
        self.assertIn("decode_s", row)

    def test_gateway_render_must_prove_the_positive_protocol(self):
        invalid = [None, {}, {"fallback_reason": "unsupported"}, {"thinking": False},
                   {"image_count": 1}, {"max_tokens": None}, {"prompt_token_ids": []},
                   {"prompt_token_ids": [True]}, {"sampling": None}]
        for field, value in (("max_tokens", 201), ("ignore_eos", True), ("temperature", 0.2),
                             ("temperature", 1.01), ("temperature", True), ("temperature", None),
                             ("temperature", float("nan")), ("temperature", "0.8")):
            invalid.append({"sampling": {**rendered()["sampling"], field: value}})
        for override in invalid:
            result = {**rendered(), **override} if override else override
            with self.subTest(override=override), mock.patch.object(
                    self.bench.urllib.request, "urlopen", return_value=as_json(result)
            ) as send, self.assertRaises(RuntimeError):
                self.bench.stream_one("http://x/v1/chat/completions", "m", self.bench.PHASES["prose"], 200)
            self.assertEqual(send.call_count, 1)

    def test_direct_listener_records_only_requested_temperature(self):
        url = "http://x/prefix/v1/chat/completions"
        render_url = "http://x/prefix/dsv41/render/chat"
        responses = [urllib.error.HTTPError(render_url, 404, "", {}, None), headerless_stream()]
        with mock.patch.object(self.bench.urllib.request, "urlopen", side_effect=responses) as send:
            row = self.bench.stream_one(url, "m", self.bench.PHASES["prose"], 200, temperature=0.8)
        probe, request = [call.args[0] for call in send.call_args_list]
        self.assertEqual((probe.full_url, request.full_url), (render_url, url))
        self.assertEqual(probe.data, request.data)
        self.assertEqual(row["requested_temperature"], 0.8)
        self.assertEqual(row["temperature"], 0.8)
        self.assertIsNone(row["effective_temperature"])
        self.assertEqual(row["temperature_source"], "direct_request")
        self.assertEqual(self.bench.verified_protocol("prose", [row], 0.8)["temperature_source"], "direct_request")
        with self.assertRaises(ValueError):
            self.bench.verified_protocol("prose", [row, {**PROTOCOL, "requested_temperature": 0.8}], 0.8)

    def test_render_failures_and_route_changes_cannot_be_scored(self):
        url = "http://x/v1/chat/completions"
        for code in (400, 403, 405, 500):
            with self.subTest(code=code), mock.patch.object(
                    self.bench.urllib.request, "urlopen",
                    side_effect=urllib.error.HTTPError(url, code, "", {}, None)
            ) as send, self.assertRaises(RuntimeError):
                self.bench.stream_one(url, "m", self.bench.PHASES["prose"], 200)
            self.assertEqual(send.call_count, 1)
        for render, route in ((as_json(rendered()), None), (as_json(rendered()), "fallback"),
                              (as_json({**rendered(), "prompt_token_ids": [42]}), "api"),
                              (urllib.error.HTTPError(url, 404, "", {}, None), "api")):
            stream = headerless_stream()
            if route:
                stream.headers = {"x-dsv41-gateway": route}
            with self.subTest(route=route), mock.patch.object(
                    self.bench.urllib.request, "urlopen", side_effect=[render, stream]
            ), self.assertRaises(RuntimeError):
                self.bench.stream_one(url, "m", self.bench.PHASES["prose"], 200)

    def test_main_verifies_defaults_and_records_actual_protocol_everywhere(self) -> None:
        calls = []
        counters = {"n": 0.0}

        def fake_urlopen(req, timeout):
            if req.full_url.endswith("/dsv41/render/chat"):
                return as_json(rendered())
            calls.append(json.loads(req.data))
            response = headerless_stream()
            response.headers = {"x-dsv41-gateway": "api"}
            return response

        def fake_counters(url):
            counters["n"] += 1
            k = counters["n"]
            return {"num_drafts": 10 * k, "num_draft_tokens": 30 * k,
                    "num_accepted_tokens": 16 * k}

        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "waves.jsonl"
            argv = ["bench_decode.py", "--concurrency", "1", "--runs", "2", "--jsonl", str(output),
                    "--url", "http://example.invalid/v1/chat/completions?private-query"]
            out = io.StringIO()
            with mock.patch.object(self.bench.urllib.request, "urlopen", fake_urlopen), \
                    mock.patch.object(self.bench, "spec_counters", fake_counters), \
                    mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                self.assertEqual(self.bench.main(), 0)
            raw = output.read_text()
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertEqual(call["model"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
            self.assertEqual(call["messages"], [{"role": "user", "content": self.bench.PHASES["prose"]}])
            self.assertIs(call["ignore_eos"], False)
            self.assertEqual(call["temperature"], 1.0)
            self.assertIs(call["chat_template_kwargs"]["thinking"], True)
            self.assertIs(call["chat_template_kwargs"]["enable_thinking"], True)
        text = out.getvalue()
        for private in ("thought text", "answer text", "private-query"):
            self.assertNotIn(private, text + raw)
        rows = json.loads(text[text.rindex("SUMMARY ") + 8:])
        row = rows[0]
        waves = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(len(waves), 2)
        for record in [*rows, *waves, *(w["streams"][0] for w in waves)]:
            for key in ("phase", "domain", "temperature", "thinking", "ignore_eos",
                        "requested_temperature", "effective_temperature", "temperature_source"):
                self.assertEqual(record[key], PROTOCOL[key])
        self.assertEqual(row["finish_reasons"], {"stop": 2})
        self.assertEqual(row["reasoning_chunks"], 2)
        self.assertEqual(row["post_eos_fraction"], 0.0)
        self.assertEqual(len(row["run_acceptance_len"]), 2)
        self.assertIsNotNone(row["median_ms_per_step"])
        self.assertIn("ms_step=[", text)


    def test_no_partial_wave_score_if_one_stream_ignores_thinking(self) -> None:
        def fake_urlopen(req, timeout):
            if req.full_url.endswith("/dsv41/render/chat"):
                raise urllib.error.HTTPError(req.full_url, 404, "", {}, None)
            original = json.loads(req.data)["messages"][0]["content"] == self.bench.PHASES["prose"]
            delta = b'data: {"choices":[{"delta":{"reasoning":"test"}}]}\n\n' if original else b""
            return io.BytesIO(
                delta + b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                b'data: {"usage":{"prompt_tokens":20,"completion_tokens":8}}\n\n'
                b'data: [DONE]\n\n'
            )

        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "waves.jsonl"
            argv = ["bench_decode.py", "--distinct", "--concurrency", "2", "--runs", "1",
                    "--jsonl", str(output)]
            out = io.StringIO()
            with mock.patch.object(self.bench.urllib.request, "urlopen", fake_urlopen), \
                    mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(RuntimeError):
                self.bench.main()
            self.assertFalse(output.exists())
        self.assertNotIn("tok/s", out.getvalue())
        self.assertNotIn("SUMMARY", out.getvalue())


if __name__ == "__main__":
    unittest.main()
