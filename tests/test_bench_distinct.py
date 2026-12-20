"""Network-free checks for the natural-EOS, distinct-stream decode ruler."""

import contextlib
import io
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_decode as bench  # noqa: E402


def sse(*events):
    return io.BytesIO(b"".join(
        f"data: {ev if isinstance(ev, str) else json.dumps(ev)}\n\n".encode()
        for ev in events
    ))


CONTENT = {"choices": [{"delta": {"content": "several tokens per chunk"}, "finish_reason": "stop"}]}
USAGE = {"usage": {"completion_tokens": 4, "prompt_tokens": 30,
                   "prompt_tokens_details": {"cached_tokens": 12}}}


class DistinctDecodeTests(unittest.TestCase):
    def test_panels_are_deterministic_nested_and_unbounded(self):
        for phase, anchor in bench.PHASES.items():
            large = bench.panel(phase, 64)
            self.assertEqual(len(set(large)), 64)
            self.assertEqual(large[0], anchor)
            for c in (1, 4, 8, 16):
                self.assertEqual(bench.panel(phase, c), large[:c])

    def test_repeated_prompt_rejected_before_requests(self):
        with mock.patch.object(bench, "stream_one") as request:
            with self.assertRaises(ValueError):
                bench.wave("unused", "model", ["text", "text"], 200, 2)
            request.assert_not_called()

    def test_strict_uses_first_send_to_last_finish_and_counts_all_tokens(self):
        # Staggered requests finish out of slot order, after different token counts.
        def stream(url, model, prompt, max_tokens, ignore_eos):
            self.assertFalse(ignore_eos)
            start, end, n = {"a": (100, 110, 101), "b": (101, 108, 59)}[prompt]
            return {"_start": start, "_end": end, "ttft_s": 2, "completion_tokens": n}

        with mock.patch.object(bench, "stream_one", stream):
            rows, wall, adjusted = bench.wave("unused", "model", ["a", "b"], 200, 2)
        self.assertEqual([r["slot"] for r in rows], [0, 1])
        self.assertEqual(wall, 10)
        self.assertEqual(bench.wall_rate(rows, wall), 16)
        self.assertEqual(adjusted, (100 + 58) / 8)

    def test_uses_usage_not_chunks_and_omits_temperature_for_model(self):
        with mock.patch.object(bench.urllib.request, "urlopen",
                               return_value=sse(CONTENT, USAGE, "[DONE]")) as call:
            row = bench.stream_one("http://server", "model", "prompt", 200, False, None)
        body = json.loads(call.call_args.args[0].data)
        self.assertNotIn("temperature", body)
        self.assertFalse(body["ignore_eos"])
        self.assertEqual(row["completion_tokens"], 4)
        self.assertEqual(row["cached_tokens"], 12)
        self.assertEqual(row["chunks"], 1)
        self.assertEqual(row["flags"], [])

    def test_bad_streams_cannot_score(self):
        for lines in (
            (CONTENT, USAGE),  # Truncated before [DONE].
            (CONTENT, "[DONE]"),  # Missing usage.
            (CONTENT, {"error": {"message": "generation failed"}}, USAGE, "[DONE]"),
            (CONTENT, {"usage": {"prompt_tokens": 8, "completion_tokens": 201}}, "[DONE]"),
            ({"choices": [{"delta": {"content": "abc"}}]}, USAGE, "[DONE]"),
        ):
            with self.subTest(lines=lines), mock.patch.object(
                bench.urllib.request, "urlopen", return_value=sse(*lines)
            ), self.assertRaises(RuntimeError):
                bench.stream_one("http://server", "model", "prompt", 200, False)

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
            rows = [{"slot": i, "completion_tokens": 20, "decode_s": 2,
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
            body = json.loads(req.data)
            self.assertFalse(body["ignore_eos"])
            self.assertEqual(body["temperature"], 0)
            return sse(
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
