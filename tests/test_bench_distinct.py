"""Network-free checks for the natural-EOS, distinct-stream decode ruler."""

import contextlib
import io
import json
import statistics
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_decode as bench  # noqa: E402


def sse(*events):
    return io.BytesIO(b"".join(
        f"data: {ev if isinstance(ev, str) else json.dumps(ev)}\n\n".encode()
        for ev in events
    ))


PROMPT = bench.PHASES["prose"]
THOUGHT = {"choices": [{"delta": {"reasoning_content": "thinking"}}]}
CONTENT = {"choices": [{"delta": {"content": "several tokens per chunk"}, "finish_reason": "stop"}]}
USAGE = {"usage": {"completion_tokens": 4, "prompt_tokens": 30,
                   "prompt_tokens_details": {"cached_tokens": 12}}}
VERIFIED = {"phase": "prose", "temperature": 1.0, "domain": "prose", "thinking": True,
            "requested_temperature": 1.0, "effective_temperature": None, "temperature_source": "direct_request",
            "ignore_eos": False, "reasoning_chunks": 1, "reasoning_only": False}


def direct():
    return urllib.error.HTTPError("http://server/dsv41/render/chat", 404, "", {}, None)


def render(temperature=1.0):
    return io.BytesIO(json.dumps({
        "thinking": True, "fallback_reason": None, "image_count": 0, "max_tokens": 200,
        "prompt_token_ids": list(range(30)),
        "sampling": {"temperature": temperature, "max_tokens": 200, "ignore_eos": False},
    }).encode())


class DistinctDecodeTests(unittest.TestCase):
    def test_panels_are_deterministic_nested_and_unbounded(self):
        for phase, anchor in bench.PHASES.items():
            large = bench.panel(phase, 64)
            self.assertEqual(len(set(large)), 64)
            self.assertEqual(large[0], anchor)
            for c in (1, 4, 8, 16):
                self.assertEqual(bench.panel(phase, c), large[:c])

    def test_repeated_prompt_rejected_before_requests(self):
        with mock.patch.object(bench, "prepare_request") as request:
            with self.assertRaises(ValueError):
                bench.wave("unused", "model", [PROMPT, PROMPT], 200, 2)
            request.assert_not_called()

    def test_strict_uses_first_send_to_last_finish_and_counts_all_tokens(self):
        # Staggered requests finish out of slot order, after different token counts.
        prompts = bench.panel("prose", 2)

        def stream(url, prompt, max_tokens, phase, prepared):
            slot = prompts.index(prompt)
            self.assertEqual(phase, "prose")
            self.assertEqual(prepared[1]["requested_temperature"], 1.0)
            start, end, n = [(100, 110, 101), (101, 108, 59)][slot]
            return {**VERIFIED, "_start": start, "_end": end, "ttft_s": 2, "completion_tokens": n}

        with mock.patch.object(bench, "_stream_prepared", stream), \
                mock.patch.object(bench.urllib.request, "urlopen", side_effect=[direct(), direct()]):
            rows, wall, adjusted = bench.wave("http://server/v1/chat/completions", "model", prompts, 200, 2)
        self.assertEqual([r["slot"] for r in rows], [0, 1])
        self.assertEqual(wall, 10)
        self.assertEqual(bench.wall_rate(rows, wall), 16)
        self.assertEqual(adjusted, (100 + 58) / 8)

    def test_repeated_body_renders_once_before_streams_and_mixed_panels_stop(self):
        url = "http://server/v1/chat/completions"
        prompts = bench.panel("prose", 2)
        with mock.patch.object(bench.urllib.request, "urlopen", side_effect=direct()) as render_call:
            def stream(*args):
                self.assertEqual(render_call.call_count, 1)
                return {**VERIFIED, "_start": 1., "_end": 3., "ttft_s": .5, "completion_tokens": 4}

            with mock.patch.object(bench, "_stream_prepared", stream):
                rows, _, _ = bench.wave(url, "model", PROMPT, 200, 2)
            self.assertEqual(len(rows), 2)
        for other in (render(0.8), direct()):
            with mock.patch.object(bench.urllib.request, "urlopen", side_effect=[render(), other]), \
                    mock.patch.object(bench, "_stream_prepared") as stream, self.assertRaises(RuntimeError):
                bench.wave(url, "model", prompts, 200, 2)
            stream.assert_not_called()

    def test_uses_usage_not_chunks_and_forwards_upper_temperature_bound(self):
        with mock.patch.object(bench.urllib.request, "urlopen",
                               side_effect=[direct(), sse(THOUGHT, CONTENT, USAGE, "[DONE]")]) as call:
            row = bench.stream_one("http://server", "model", PROMPT, 200, temperature=1.0)
        body = json.loads(call.call_args.args[0].data)
        self.assertEqual(body["temperature"], 1.0)
        self.assertIs(body["chat_template_kwargs"]["thinking"], True)
        self.assertFalse(body["ignore_eos"])
        self.assertEqual(row["completion_tokens"], 4)
        self.assertEqual(row["cached_tokens"], 12)
        self.assertEqual(row["chunks"], 2)
        self.assertEqual(row["flags"], [])

    def test_bad_streams_cannot_score(self):
        for lines in (
            (THOUGHT, CONTENT, USAGE),  # Truncated before [DONE].
            (THOUGHT, CONTENT, "[DONE]"),  # Missing usage.
            (THOUGHT, CONTENT, {"error": {"message": "generation failed"}}, USAGE, "[DONE]"),
            (THOUGHT, CONTENT, {"usage": {"prompt_tokens": 8, "completion_tokens": 201}}, "[DONE]"),
            (THOUGHT, {"choices": [{"delta": {"content": "abc"}}]}, USAGE, "[DONE]"),
            (CONTENT, USAGE, "[DONE]"),  # The server silently ignored the thinking switch.
            ({"choices": [{"delta": {"reasoning": "  "}}]}, CONTENT, USAGE, "[DONE]"),
            ({"choices": [{"delta": {"reasoning_content": 1}}]}, CONTENT, USAGE, "[DONE]"),
            (THOUGHT, {"choices": [{"delta": {}, "finish_reason": "stop"}]}, USAGE, "[DONE]"),
            (CONTENT, {"usage": {**USAGE["usage"], "completion_tokens_details": {"reasoning_tokens": 1}}},
             "[DONE]"),  # A bare counter cannot replace observed reasoning.
        ):
            with self.subTest(lines=lines), mock.patch.object(
                bench.urllib.request, "urlopen", side_effect=[direct(), sse(*lines)]
            ), self.assertRaises(RuntimeError):
                bench.stream_one("http://server", "model", PROMPT, 200)

    def test_gateway_rejects_fallback_and_missing_or_contradictory_reasoning_usage(self):
        for gateway, count in (("fallback", 1), ("api", None), ("api", True), ("api", 0),
                               ("api", -1), ("api", 5), ("api", "1"), (None, 0)):
            usage = dict(USAGE["usage"])
            if count is not None:
                usage["completion_tokens_details"] = {"reasoning_tokens": count}
            reply = sse(THOUGHT, CONTENT, {"usage": usage}, "[DONE]")
            reply.headers = {"x-dsv41-gateway": gateway}
            with self.subTest(gateway=gateway, count=count), mock.patch.object(
                bench.urllib.request, "urlopen", side_effect=[render() if gateway else direct(), reply]
            ), self.assertRaises(RuntimeError):
                bench.stream_one("http://server", "model", PROMPT, 200)

    def test_length_limited_reasoning_is_marked_and_text_is_never_saved(self):
        finish = {"choices": [{"delta": {}, "finish_reason": "length"}]}
        with mock.patch.object(bench.urllib.request, "urlopen",
                               side_effect=[direct(), sse(THOUGHT, finish, USAGE, "[DONE]")]):
            row = bench.stream_one("http://server", "model", PROMPT, 4)
        self.assertTrue(row["reasoning_only"])
        self.assertEqual(row["reasoning_chunks"], 1)
        self.assertEqual(row["flags"], [])
        self.assertNotIn("reasoning_content", row)
        self.assertNotIn("reasoning", row)

    def test_output_and_host_diagnostics(self):
        self.assertIn("loop", bench.output_flags("one two three four " * 20))
        self.assertIn("empty", bench.output_flags("\n\n"))
        self.assertIn("replacement_character", bench.output_flags("x\ufffdy"))
        self.assertEqual(bench.host_delta((10, 200, 1), (12, 205, 3)),
                         {"host_busy_cores": 2.5, "pswpout_pages": 2})
        self.assertEqual(bench.host_delta(None, None), {})

    def test_gauge_sums_engines_excludes_waiting(self):
        fixture = io.BytesIO(
            b"# HELP vllm:num_requests_running Running\n"
            b'vllm:num_requests_running{engine="0"} 12.0\n'
            b'vllm:num_requests_running{engine="1"} 4.0\n'
            b"vllm:num_requests_waiting 3\n"
        )
        with mock.patch.object(bench.urllib.request, "urlopen", return_value=fixture):
            self.assertEqual(bench.running_requests("unused"), 16)

    def test_depth_metrics_reject_resets_and_exclude_created_timestamps(self):
        fixture = io.BytesIO(
            b'vllm:spec_decode_num_drafts_total{engine="0"} 10.0\n'
            b'vllm:spec_decode_num_draft_tokens_total{engine="0"} 20.0\n'
            b'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 9.0\n'
            b'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 6.0\n'
            b'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 3.0\n'
            b'vllm:spec_decode_num_accepted_tokens_per_pos_created{position="0"} 12345.0\n'
        )
        with mock.patch.object(bench.urllib.request, "urlopen", return_value=fixture):
            after = bench.spec_counters("unused")
        before = {k: 0 for k in after}
        self.assertEqual(bench.spec_deltas(before, after)["accepted_pos_0"], 6)
        self.assertEqual(bench.acceptance(before, after)["acceptance_len"], 1.9)
        self.assertEqual(bench.acceptance(after, before), {})
        self.assertEqual(bench.acceptance({"num_drafts": 0}, after), {})
        self.assertEqual(bench.acceptance(before, {**after, "num_accepted_tokens": 21}), {})

    def test_one_warmup_per_cell_then_per_wave_receipts_and_medians(self):
        calls = []

        def fake_wave(url, model, prompts, max_tokens, c, **kwargs):
            calls.append(c)
            wall = len(calls)
            rows = [{**VERIFIED, "phase": "prose_long", "slot": i, "completion_tokens": 20, "decode_s": 2,
                     "decode_tok_s": 9.5, "ttft_s": 0.1, "finish_reason": "stop",
                     "wave_max_running": c, "flags": []} for i in range(c)]
            return rows, wall, 19 * c / (wall - 0.1)

        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "receipts.jsonl"
            argv = ["bench_decode.py", "--phase", "prose_long", "--distinct",
                    "--concurrency", "1", "4", "8", "16",
                    "--jsonl", str(output)]
            out = io.StringIO()
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(bench, "wave", side_effect=fake_wave), \
                    mock.patch.object(bench, "spec_counters", return_value=None), \
                    mock.patch.object(bench, "stream_one", side_effect=AssertionError), \
                    contextlib.redirect_stdout(out):
                self.assertEqual(bench.main(), 0)
            rows = json.loads(out.getvalue().split("SUMMARY ")[-1])
            receipts = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(calls, [c for c in (1, 4, 8, 16) for _ in range(7)])
        self.assertEqual(len(receipts), 24)
        for record in rows + receipts:
            self.assertEqual(record["domain"], "prose")
            self.assertEqual(record["temperature"], 1.0)
            self.assertEqual(record["temperature_source"], "direct_request")
            self.assertIsNone(record["effective_temperature"])
            self.assertEqual(record["phase"], "prose_long")
            self.assertIs(record["thinking"], True)
        for i, row in enumerate(rows):
            c = row["concurrency"]
            self.assertFalse(row["ignore_eos"])
            self.assertEqual(row["run_max_running"], [c] * 6)
            rates = [20 * c / (i * 7 + j) for j in range(2, 8)]
            self.assertEqual(row["median_wall_tok_s"], statistics.median(rates))
            self.assertEqual([r["wall_tok_s"] for r in receipts if r["concurrency"] == c],
                             rates)

    def test_distinct_cli_rejects_loop_even_with_valid_usage(self):
        def fake_urlopen(req, timeout):
            if isinstance(req, str):
                return io.BytesIO(b"")
            if req.full_url.endswith("/dsv41/render/chat"):
                raise direct()
            body = json.loads(req.data)
            self.assertFalse(body["ignore_eos"])
            self.assertEqual(body["temperature"], 1.0)
            self.assertIs(body["chat_template_kwargs"]["thinking"], True)
            return sse(
                THOUGHT,
                {"choices": [{"delta": {"content": "repeat " * 100}, "finish_reason": "stop"}]},
                {"usage": {"prompt_tokens": 35, "completion_tokens": 100}},
                "[DONE]",
            )

        argv = ["bench_decode.py", "--distinct", "--phase", "prose_long",
                "--runs", "1", "--concurrency", "1"]
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(bench.urllib.request, "urlopen", side_effect=fake_urlopen), \
                contextlib.redirect_stdout(out):
            self.assertEqual(bench.main(), 1)
        self.assertEqual(json.loads(out.getvalue().split("SUMMARY ")[-1])[0]["output_flags"],
                         {"loop": 1})


if __name__ == "__main__":
    unittest.main()
