#!/usr/bin/env python3
"""Offline checks for the sampled essay entrypoint and its visible-answer guard."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "tools/measure_sampled_prose.py"
    spec = importlib.util.spec_from_file_location("measure_sampled_prose", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reply(answer="An essay.", thought="hidden thought", finish="stop"):
    events = [
        {"choices": [{"delta": {"reasoning_content": thought}}]},
        {"choices": [{"delta": {"content": answer}, "finish_reason": finish}]},
        {"usage": {"prompt_tokens": 64, "completion_tokens": 21,
                   "completion_tokens_details": {"reasoning_tokens": 5}}},
    ]
    return io.BytesIO(("".join(f"data: {json.dumps(x)}\n\n" for x in events) + "data: [DONE]\n\n").encode())


def direct():
    return urllib.error.HTTPError("http://example.invalid/dsv41/render/chat", 404, "", {}, None)


class SampledProseHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load()

    def test_request_preserves_essay_prompt_with_verified_sampling(self) -> None:
        s = self.mod
        self.assertEqual(s.MAX_TOKENS, 512)
        self.assertEqual(s.TEMPERATURE, 1.0)
        for temp in (0.7, 0.8, 1.0):
            body = s.completion_body("m", temperature=temp)
            self.assertEqual(body["max_tokens"], 512)
            self.assertNotIn("min_tokens", body)
            self.assertIs(body["ignore_eos"], False)
            self.assertEqual(body["temperature"], temp)
            self.assertTrue(body["stream"])
            self.assertEqual(body["messages"], [{"role": "user", "content": s.SAMPLED_PROSE}])
            self.assertTrue(s.SAMPLED_PROSE.startswith("Continue this essay in the same voice."))
            self.assertIs(body["chat_template_kwargs"]["thinking"], True)
            self.assertIs(body["chat_template_kwargs"]["enable_thinking"], True)
        with self.assertRaises(ValueError):
            s.completion_body("m", ignore_eos=True)
        with self.assertRaises(ValueError):
            s.completion_body("m", temperature=0.2)

    def test_stream_counts_after_ttft_and_checks_only_visible_answer(self) -> None:
        s = self.mod
        with mock.patch.object(s.bench.urllib.request, "urlopen", side_effect=[direct(), reply()]) as send, \
                mock.patch.object(s.bench.time, "perf_counter", side_effect=[10, 11, 12, 15]), \
                mock.patch.object(s, "prose_collapsed", return_value=False) as check:
            row = s.stream_one("http://example.invalid", "m")
        self.assertEqual(json.loads(send.call_args.args[0].data), s.completion_body("m"))
        check.assert_called_once_with("An essay.")
        self.assertEqual(row["ttft_s"], 1)
        self.assertEqual(row["decode_s"], 4)
        self.assertEqual(row["sampled_prose_tok_s"], (21 - 1) / 4)
        self.assertEqual(row["recipe_tok_s"], row["sampled_prose_tok_s"])
        self.assertEqual(row["reasoning_tokens"], 5)
        self.assertEqual(row["temperature_source"], "direct_request")
        self.assertIsNone(row["effective_temperature"])
        self.assertNotIn("hidden thought", json.dumps(row))
        self.assertNotIn("An essay.", json.dumps(row))

    def test_missing_thinking_or_no_visible_essay_fails_closed(self) -> None:
        for response in (reply(thought=""), reply(answer="", finish="length")):
            with mock.patch.object(self.mod.bench.urllib.request, "urlopen", side_effect=[direct(), response]), \
                    self.assertRaises(RuntimeError):
                self.mod.stream_one("http://example.invalid", "m")

    def _run(self, answer, runs=2):
        out = io.StringIO()
        err = io.StringIO()
        argv = ["measure_sampled_prose.py", "--runs", str(runs), "--temperature", "0.7"]

        def gateway(req, timeout):
            if req.full_url.endswith("/dsv41/render/chat"):
                return io.BytesIO(json.dumps({
                    "thinking": True, "fallback_reason": None, "image_count": 0, "max_tokens": 512,
                    "prompt_token_ids": list(range(64)),
                    "sampling": {"temperature": 1.0, "max_tokens": 512, "ignore_eos": False},
                }).encode())
            response = reply(answer)
            response.headers = {"x-dsv41-gateway": "api"}
            return response

        with mock.patch.object(self.mod.bench, "spec_counters", return_value=None), \
                mock.patch.object(self.mod.bench.urllib.request, "urlopen", side_effect=gateway) as send, \
                mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = self.mod.main()
        return rc, send, out.getvalue(), err.getvalue()

    def test_all_rows_and_summary_include_protocol_without_post_eos_probe(self) -> None:
        rc, send, text, _ = self._run("An essay.")
        self.assertEqual(rc, 0)
        self.assertEqual(send.call_count, 4)
        self.assertNotIn("hidden thought", text)
        self.assertNotIn("An essay.", text)
        for call in send.call_args_list:
            self.assertEqual(json.loads(call.args[0].data)["temperature"], 0.7)
        rows = [json.loads(line.split(" ", 1)[1]) for line in text.splitlines() if line.startswith("run=")]
        self.assertEqual(len(rows), 2)
        summary = json.loads(text.split("SUMMARY ")[-1])
        for item in [summary, *rows]:
            self.assertEqual(item["domain"], "prose")
            self.assertEqual(item["requested_temperature"], 0.7)
            self.assertEqual(item["effective_temperature"], 1.0)
            self.assertEqual(item["temperature"], 1.0)
            self.assertEqual(item["temperature_source"], "gateway_render")
            self.assertIs(item["thinking"], True)
            self.assertIs(item["ignore_eos"], False)
            self.assertGreater(item["reasoning_chunks"], 0)
        self.assertEqual(summary["post_eos_fraction"], 0.0)
        self.assertEqual(summary["finish_reasons"], {"stop": 2})

    def test_failed_essay_has_no_reported_speed_or_preview(self) -> None:
        rc, _, out, err = self._run("collapsed phrase " * 56)
        self.assertEqual(rc, 2)
        self.assertNotIn("tok_s", out)
        self.assertNotIn("collapsed phrase", out + err)

    def test_no_network_for_disallowed_cli(self) -> None:
        for flag, value in (("--runs", "0"), ("--temperature", "model"), ("--temperature", "0.2")):
            with mock.patch.object(sys, "argv", ["x", flag, value]), \
                    mock.patch.object(self.mod.bench.urllib.request, "urlopen") as send, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.mod.main()
            send.assert_not_called()

    def test_collapse_sample_is_detected(self) -> None:
        sample = (ROOT / "tests/fixtures/prose-collapse.txt").read_text()
        self.assertLess(self.mod.prose_type_token_ratio(sample), 0.12)
        self.assertLess(self.mod.prose_ngram_diversity(sample), 0.12)
        self.assertTrue(self.mod.prose_collapsed(sample))
        essay = (
            "The KV cache is the product, not a leftover after util. "
            "Unified memory on a Spark changes how a long system prompt "
            "is shared across tabs. Decode throughput and time-to-first-token "
            "are different numbers, and the essay has to keep moving through "
            "new sentences instead of repeating the same nine words. "
            "Batch size, expert count, and the captured graph all change "
            "the wall time in ways a looping prompt tail cannot."
        )
        self.assertFalse(self.mod.prose_collapsed(essay))
        self.assertGreater(self.mod.prose_type_token_ratio(essay), 0.12)


if __name__ == "__main__":
    unittest.main()
