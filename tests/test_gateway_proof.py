# SPDX-License-Identifier: MIT
"""Offline proof runner tests. No sockets, model, Docker client or external dependencies."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gateway_proof as proof  # noqa: E402
import test_api_eval as fake  # noqa: E402

ENCODE = "dsv41: vision lazy-both encode done in 380.1 ms rank 0 (stream_blocks=0, releasing tower)\n"


class ProofTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "head.log"
        self.log.write_text(proof.HeadLog.LAYOUT + "\n")
        self.live = ["--live", "--head-log", str(self.log)]

    def cli(self, *args):
        output = StringIO()
        with patch.object(proof, "HTTPConnection", side_effect=AssertionError("no network")), redirect_stdout(output):
            rc = proof.main(list(args))
        return rc, json.loads(output.getvalue())

    def test_opt_in_and_closed_failure(self):
        for suite, size in (("gateway", 71), ("vision", 37)):
            rc, plan = self.cli("--suite", suite)
            self.assertEqual((rc, plan["expected"], plan["chat_requests"], plan["ok"]), (0, size, 0, None))
        with self.assertRaises(SystemExit) as exc, redirect_stderr(StringIO()):
            self.cli("--live")
        self.assertEqual(exc.exception.code, 2)
        self.log.write_text(ENCODE)
        rc, report = self.cli(*self.live)
        self.assertEqual((rc, report["complete"], report["ok"]), (1, False, False))
        self.assertIn("causal", report["error"])

    def test_stale_launch_does_not_count(self):
        self.log.write_text(proof.HeadLog.LAYOUT + "\n" + ENCODE)
        head = proof.HeadLog(self.log)
        self.assertEqual(head.read(), 0)
        with self.log.open("a") as f:
            f.write(ENCODE)
        self.assertEqual(head.delta(0, True), 1)
        self.log.write_text("")
        with self.assertRaises(proof.Failed):
            head.read()

    def test_strict_stream_and_gateway_path(self):
        stream = fake._chat_stream(None, "323", [], False, True)
        with self.assertRaises(proof.Failed):
            proof.checked_reply(stream + "data: [DONE]\n\n", True, False, True)
        with self.assertRaises(proof.Failed):
            proof.checked_reply(stream.split("data: [DONE]")[0], True, False, True)
        with self.assertRaises(proof.Failed):
            proof.decode("1e999")
        with self.assertRaises(proof.Failed):
            proof.decode('{"city":"Paris","city":"Tokyo"}')
        args = type("Args", (), dict(model="test", gateway_port=8000, engine_port=8001, timeout=5))
        with patch.object(proof, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.getheader.return_value = "fallback"
            with self.assertRaises(proof.Failed):
                proof.Client(args).request(8000, proof.CHAT, {})
            conn.assert_called_once_with("127.0.0.1", 8000, timeout=5)

    def test_incompatible_attention_and_unrequested_tool(self):
        self.log.write_text(proof.HeadLog.LAYOUT + "\nvision_full_swa engaged ratio=0\n")
        with self.assertRaises(proof.Failed):
            proof.HeadLog(self.log)
        args = type("Args", (), dict(model="test", gateway_port=8000, engine_port=8001, timeout=5))
        response = fake._chat_full(None, "323", [("get_time", {"city": "Paris"})], False, False)
        with patch.object(proof.Client, "request", return_value=json.dumps(response)):
            with self.assertRaises(proof.Failed):
                proof.Client(args).chat("17*19", max_tokens=48)

    def simulate(self, suite, wrong=False):
        spec = proof.decode((proof.q.DATA / "tools30.json").read_text())
        tools = {item["prompt"]: item["expect"] for item in spec["items"] + proof.q.PARALLEL_TOOL_ITEMS}
        rows = [(colors, None) for _, _, colors in proof.images.image_cases(proof.MODEL)]
        if suite == "vision":
            rows.extend((colors, fresh) for _, _, colors, fresh in proof.images.cache_cases(proof.MODEL, "test"))

        def request(port, path, body=None, timeout=None):
            if path == "/v1/models":
                return json.dumps({"data": [{"id": proof.MODEL}]})
            if path == "/metrics":
                return "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
            if path == "/tokenize":
                return '{"count":32500}'
            if path == "/dsv41/render/chat":
                return json.dumps({"prompt": json.dumps(body)})
            parsed = fake._parse("chat", body)
            thinking, text = parsed[:2]
            reason, answer, calls = fake._brain(*parsed)
            if isinstance(body["messages"][0]["content"], list):
                colors, fresh = rows.pop(0)
                answer = ", ".join(colors)
                if fresh is not False:
                    with self.log.open("a") as f:
                        f.write(ENCODE)
            if text in tools:
                expect = tools[text]
                calls = [(item["name"], item["args"]) for item in
                         (expect if isinstance(expect, list) else [expect] if expect else [])]
                answer = "" if calls else "No action needed"
            if body.get("stream"):
                return fake._chat_stream(reason, answer, calls, thinking, bool(body.get("stream_options")))
            response = fake._chat_full(reason, answer, calls, thinking, False)
            if text.startswith("Archive "):
                code = re.search(r"[A-Z]{3}-\d{4}-[A-Z]{2}", text).group()
                response["choices"][0]["message"]["content"] = code + ("." if wrong else "")
                response["usage"].update(prompt_tokens=32500, prompt_cache_miss_tokens=32500,
                                         total_tokens=32500 + response["usage"]["completion_tokens"])
            return json.dumps(response)

        with patch.object(proof.Client, "request", side_effect=request):
            return self.cli(*self.live, "--suite", suite)

    def test_complete_suites(self):
        for suite, total, requests in (("gateway", 71, 73), ("vision", 37, 33)):
            rc, report = self.simulate(suite)
            self.assertEqual((rc, report["passed"], report["chat_requests"]), (0, total, requests), report)
            self.assertTrue(report["complete"] and report["ok"])

    def test_wrong_needle_fails_complete_run(self):
        rc, report = self.simulate("gateway", wrong=True)
        self.assertEqual((rc, report["complete"], report["passed"]), (1, True, 68), report)
        self.assertEqual(report["failed"], ["needle/0.1", "needle/0.5", "needle/0.9"])


if __name__ == "__main__":
    unittest.main()
