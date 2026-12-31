# SPDX-License-Identifier: MIT
"""Offline 1214 retrieval checks using a synthetic tokenizer and mocked HTTP."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benches"))
import retrieval_tail as tail

rt = tail.rt


def events(prompt, output, finish="stop", stream="private-stream"):
    base = dict(id=stream, model=tail.MODEL)
    return [
        dict(**base, choices=[dict(index=0, prompt_token_ids=prompt, token_ids=output[:1])]),
        dict(**base, choices=[dict(index=0, token_ids=output[1:], finish_reason=finish)]),
        dict(**base, choices=[], usage=dict(
            prompt_tokens=len(prompt), completion_tokens=len(output),
            total_tokens=len(prompt) + len(output), prompt_tokens_details=dict(cached_tokens=0))),
    ]


def sse(items):
    return [b"data: " + rt.encoded(item) + b"\n\n" for item in items] + [b"data: [DONE]\n\n"]


class FakeEngine:
    def __init__(self, *modes):
        self.modes = iter(modes)
        self.calls = []
        self.codes = []
        self.metrics = dict.fromkeys((*rt.COUNTERS, *rt.GAUGES), 0)

    def remaining(self):
        return 60

    def fetch(self, path, body=None):
        if path == "/v1/models":
            return dict(data=[dict(id=tail.MODEL, max_model_len=500000)])
        if path == "/load":
            return dict(server_load=0)
        if path == "/metrics":
            values = [f"vllm:{name} {self.metrics[key]}.0"
                      for key, name in {**rt.COUNTERS, **rt.GAUGES}.items()]
            values.append('vllm:cache_config_info{block_size="64",cache_dtype="fp8",'
                          'num_gpu_blocks="8738",kv_cache_memory_bytes="402653184",'
                          'kv_offloading_size="None"} 1.0')
            return "\n".join(values)
        if path == "/tokenize":
            if "messages" in body:
                text = "<user>" + body["messages"][0]["content"] + "<assistant>"
            else:
                text = body["prompt"]
            return dict(tokens=list(map(ord, text)), count=len(text), max_model_len=500000)
        if path == "/detokenize":
            return dict(prompt="".join(map(chr, body["tokens"])))
        raise AssertionError("unexpected endpoint")

    @contextmanager
    def request(self, path, body):
        assert path == "/v1/completions"
        args = json.loads(body)
        self.calls.append(args)
        prompt = args["prompt"]
        text = "".join(map(chr, prompt))
        code = re.search(r"vault code assigned to .+? is ([A-Z]{3}-\d{4}-[A-Z]{2})\.", text)[1]
        self.codes.append(code)
        mode = next(self.modes)
        if mode == "error":
            raise OSError("private-server-message")
        answer = "WRONG" if mode == "miss" else " " + code + " "
        if mode == "length":
            # Looks exact after stripping. The budget was exhausted without EOS.
            tokens = list(map(ord, answer.ljust(args["max_tokens"])))
        else:
            tokens = list(map(ord, answer)) + [rt.EOS_ID]
        self.metrics["prompt"] += len(prompt)
        self.metrics["output"] += len(tokens)
        self.metrics["finished"] += 1
        index = 1 if mode == "duplicate" else len(self.calls)
        yield sse(events(prompt, tokens, "length" if mode == "length" else "stop",
                         f"private-stream-{index}"))


class RetrievalTailTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "report.json"
        self.cases = self.root / "cases.json"
        patcher = mock.patch.object(rt, "Client")
        self.client = patcher.start()
        self.addCleanup(patcher.stop)

    def invoke(self, *args):
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            rc = tail.main(list(args))
        return rc, output.getvalue()

    def study(self, *modes):
        self.engine = FakeEngine(*modes)
        self.client.side_effect = lambda *args: nullcontext(self.engine)
        data = [dict(prompt_tokens=4096 + i, seed=50 + i, depth=0.25 + 0.1 * i)
                for i in range(len(modes))]
        self.cases.write_text(json.dumps(data))
        rc, stdout = self.invoke("--run", "--cases", str(self.cases), "--out", str(self.out))
        raw = self.out.read_text()
        for forbidden in self.engine.codes + ["private-stream-", "private-server-message",
                                             "WRONG", "The vault code", "cache_salt", "ttft", "tok/s"]:
            self.assertNotIn(forbidden, raw + stdout)
        return rc, json.loads(raw)

    def test_run_required_and_invalid_inputs_make_no_requests(self):
        for flags in ([], ["--r"], ["--run", "--depth", "nan"], ["--run", "--max-tokens", "0"],
                      ["--run", "--timeout", "inf"], ["--run", "--port", "65536"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.invoke(*flags)
        for data in ([], [{}], [{"prompt_tokens": 4096, "seed": True, "depth": 0.5}],
                     [{"prompt_tokens": 4096, "seed": 10, "depth": 1.1}]):
            self.cases.write_text(json.dumps(data))
            with self.assertRaises(SystemExit):
                self.invoke("--run", "--cases", str(self.cases))
        self.out.write_text("keep existing")
        self.assertEqual(self.invoke("--run", "--out", str(self.out))[0], 2)
        self.assertEqual(self.out.read_text(), "keep existing")
        self.client.assert_not_called()

    def test_expected_chunk_moves_the_sweep(self):
        self.engine = FakeEngine(*(["ok"] * 37))
        self.client.side_effect = lambda *args: nullcontext(self.engine)
        rc, _ = self.invoke("--run", "--out", str(self.out), "--chunk-tokens", "6140")
        self.assertEqual(rc, 0)
        report = json.loads(self.out.read_text())
        self.assertEqual(report["assumed_chunk_tokens"], 6140)
        self.assertEqual([x["prompt_tokens"] for x in report["results"]],
                         [*range(12280, 12315), 12344, 12345])
        self.assertEqual([x["expected_tail_rows"] for x in report["results"]],
                         [6140, *range(1, 35), 64, 65])

    def test_custom_sweep_only_changes_expected_tail_labels(self):
        self.engine = FakeEngine("ok")
        self.client.side_effect = lambda *args: nullcontext(self.engine)
        self.cases.write_text(json.dumps([dict(prompt_tokens=4096, seed=42, depth=0.5)]))
        rc, _ = self.invoke("--run", "--out", str(self.out), "--cases", str(self.cases),
                            "--chunk-tokens", "4092")
        self.assertEqual(rc, 0)
        report = json.loads(self.out.read_text())
        row = report["results"][0]
        self.assertEqual((row["prompt_tokens"], row["expected_tail_rows"]), (4096, 4))
        self.assertEqual(report["summary"]["expected_tail_5_24"], dict(checked=0, exact=0))
        for setting in ("0", "-1"):
            with self.assertRaises(SystemExit):
                self.invoke("--run", "--chunk-tokens", setting)
        self.assertEqual(self.client.call_count, 1)

    def test_default_sweep_and_independent_salts(self):
        self.engine = FakeEngine(*(["ok"] * 37))
        self.client.side_effect = lambda *args: nullcontext(self.engine)
        rc, _ = self.invoke("--run", "--out", str(self.out), "--seed", "5", "--depth", "0.5")
        self.assertEqual(rc, 0)
        report = json.loads(self.out.read_text())
        self.assertEqual([x["expected_tail_rows"] for x in report["results"]],
                         [2044, *range(1, 35), 64, 65])
        self.assertEqual(report["summary"]["expected_tail_5_24"], dict(checked=20, exact=20))
        self.assertEqual(self.client.call_count, 37)
        self.assertEqual(len({a["cache_salt"] for a in self.engine.calls}), 37)
        for a, row in zip(self.engine.calls, report["results"]):
            self.assertEqual(row["prompt_sha256"], rt.digest(a["prompt"]))
            self.assertEqual(row["expected_sha256"], row["answer_sha256"])
            self.assertEqual(a["temperature"], 0)
            self.assertTrue(a["return_token_ids"] and a["stream_options"]["include_usage"])
            self.assertFalse(a["add_special_tokens"] or a.get("ignore_eos"))

    def test_wrong_answer_and_budget_finish_are_misses_without_dropping_cases(self):
        rc, report = self.study("miss", "length", "ok")
        self.assertEqual(rc, 1)
        s = report["summary"]
        self.assertTrue(s["complete"])
        self.assertEqual((s["checked"], s["misses"], s["exact"], s["length_finishes"]), (3, 2, 1, 1))
        self.assertEqual([r["exact"] for r in report["results"]], [False, False, True])
        self.assertEqual(len(set(self.engine.codes)), 3)

    def test_interruption_retains_verified_results_only(self):
        rc, report = self.study("ok", "error")
        self.assertEqual(rc, 2)
        self.assertFalse(report["summary"]["complete"])
        self.assertEqual(report["summary"]["checked"], 1)
        self.assertEqual(len(report["results"]), 1)

    def test_duplicate_response_is_inconclusive(self):
        rc, report = self.study("ok", "duplicate")
        self.assertEqual(rc, 2)
        self.assertIn("duplicate", report["summary"]["error"])

    def test_rejects_bad_frames_and_ids(self):
        prompt, output = [11, 12], [65, rt.EOS_ID]
        def read(lines):
            return tail.read_stream(lines, prompt, 32, tail.MODEL)
        valid = sse(events(prompt, output))
        self.assertEqual(read(valid)[1:], (output, "stop"))
        broken = [valid[:-1], valid[1:], valid + valid[-1:], valid[:2] + valid[-1:],
                  valid[:2] + valid[2:3] + valid[2:], sse(events(prompt, [65])),
                  sse(events(prompt, [1, 2, 1])), sse(events(prompt, output, "length")),
                  sse(events(prompt, [True, 1])), sse(events(prompt, output, "error"))]
        for index, key, value in ((0, "prompt_token_ids", [11]), (1, "prompt_token_ids", prompt),
                                  (0, "index", 1), (1, "token_ids", [-1])):
            frames = events(prompt, output)
            frames[index]["choices"][0][key] = value
            broken.append(sse(frames))
        for key, bad in (("prompt_tokens", 1), ("completion_tokens", 1), ("total_tokens", 5),
                         ("prompt_tokens_details", {}), ("prompt_tokens_details", {"cached_tokens": 1}),
                         ("prompt_tokens_details", {"cached_tokens": False})):
            frames = events(prompt, output)
            frames[-1]["usage"][key] = bad
            broken.append(sse(frames))
        frames = events(prompt, output)
        frames[1]["id"] = "other"
        broken.append(sse(frames))
        for i, lines in enumerate(broken):
            with self.subTest(i=i), self.assertRaises(rt.ProbeError):
                read(lines)

    def test_all_counter_deltas_are_checked(self):
        before = dict.fromkeys((*rt.COUNTERS, "running", "waiting", "pool_pages"), 0)
        after = dict(before, finished=1, prompt=4096, output=10)
        tail.verify_metrics(before, after, 4096, 10)
        for key in after:
            with self.subTest(key=key), self.assertRaises(rt.ProbeError):
                tail.verify_metrics(before, dict(after, **{key: after[key] + 1}), 4096, 10)


if __name__ == "__main__":
    unittest.main()
