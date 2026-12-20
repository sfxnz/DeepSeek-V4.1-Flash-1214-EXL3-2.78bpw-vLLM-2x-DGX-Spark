# SPDX-License-Identifier: MIT
"""Offline HTTP fixtures for the optional gateway tool suite. No server is used."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gateway_proof as proof  # noqa: E402
import gateway_proof_tools as tools  # noqa: E402
import test_api_eval as fake  # noqa: E402

CALLS = [("lookup_record", {"key": key}) for key in ("OAK", "PINE")]
REASON = "I should check the ticket results."


def response(port, path, body=None, timeout=None):
    if path == "/v1/models":
        return json.dumps({"data": [{"id": proof.MODEL}]})
    if path == "/metrics":
        return "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
    thinking = body["thinking"]["type"] == "enabled"
    reason = REASON if thinking else None
    messages = body["messages"]
    calls, answer = [], ""
    if len(messages) > 1:
        # Resolve the result by the IDs the fixture returned, even when the
        # first tool call was for the second key in the user's question.
        by_id = {r["tool_call_id"]: json.loads(r["content"])["result"]["ticket"] for r in messages[2:]}
        tickets = [by_id[c["id"]] for c in fake._tool_calls(CALLS)]
        if path == "/dsv41/render/chat":
            return json.dumps({"prompt": messages[1].get("reasoning_content", "") + " ".join(tickets),
                               "thinking": thinking, "prompt_token_ids": [0] * 9 + list(map(int, tickets))})
        answer = "/".join(reversed(tickets))
    elif "response_format" in body:
        answer = tools.packed(tools.REPORT)
    elif body["tools"] == [tools.INSPECT]:
        calls = [("inspect_packet", tools.PACKET)]
    else:
        calls = CALLS
    if body.get("stream"):
        return fake._chat_stream(reason, answer, calls, thinking, body["stream_options"]["include_usage"])
    return json.dumps(fake._chat_full(reason, answer, calls, thinking, False))


class ToolProofTests(unittest.TestCase):
    def run_tools(self, request=response, live=True):
        output = StringIO()
        with (patch.object(proof, "HTTPConnection", side_effect=AssertionError("no network")),
              patch.object(proof.Client, "request", side_effect=request) as send, redirect_stdout(output)):
            rc = proof.main(["--suite", "tools"] + (["--live"] if live else []))
        self.assertNotIn(REASON, output.getvalue())
        self.assertNotIn("call_00", output.getvalue())
        return rc, json.loads(output.getvalue()), send.call_args_list

    def test_dry_run_and_complete_inventory(self):
        rc, plan, sent = self.run_tools(live=False)
        self.assertEqual((rc, plan["expected"], plan["ok"], sent), (0, 11, None, []))
        rc, report, sent = self.run_tools()
        self.assertTrue(report["ok"] and report["complete"], report)
        self.assertEqual((rc, report["passed"], report["chat_requests"], report["render_requests"]),
                         (0, 11, 9, 6))
        renders = [c.args[2]["messages"] for c in sent if c.args[1] == "/dsv41/render/chat"]
        self.assertEqual(renders[1][2:], renders[0][2:][::-1])
        expected_calls = fake._tool_calls(CALLS)
        for call in expected_calls:
            del call["index"]
        self.assertEqual(renders[0][1]["tool_calls"], expected_calls)
        self.assertEqual(renders[-1][1]["reasoning_content"], REASON)
        self.assertEqual(json.loads(renders[0][2]["content"]), {"note": tools.NOTE, "result": {"ticket": "46082"}})
        for before, after in zip(renders[1][2:], renders[2][2:], strict=True):
            self.assertEqual(before["tool_call_id"], after["tool_call_id"])
            self.assertNotEqual(before["content"], after["content"])

    def test_render_cannot_ignore_order_or_drop_reasoning(self):
        for defect in ("token_ids", "ordering", "reasoning", "fallback"):
            def wrong(port, path, body=None, timeout=None):
                raw = response(port, path, body, timeout)
                if path != "/dsv41/render/chat":
                    return raw
                data = json.loads(raw)
                if defect == "token_ids":
                    data["prompt_token_ids"] = [0] * 11
                elif defect == "ordering":
                    data["prompt"] = " ".join(reversed(data["prompt"].split()))
                elif defect == "reasoning":
                    data["prompt"] = data["prompt"].replace(REASON, "")
                else:
                    data["fallback_reason"] = "unknown"
                return json.dumps(data)

            with self.subTest(defect=defect):
                rc, report, _ = self.run_tools(wrong)
                self.assertEqual((rc, report["ok"], report["complete"]), (1, False, False))
                expected = "thinking/render" if defect == "reasoning" else "parallel/render"
                self.assertEqual(report["failed"], [expected], report)

    def test_wrong_values_and_types_are_scored(self):
        def wrong(port, path, body=None, timeout=None):
            raw = response(port, path, body, timeout)
            if path == proof.CHAT:
                if "response_format" in body:
                    return raw.replace("true", "1")
                if body.get("tools") == [tools.INSPECT]:
                    return raw.replace("false", "0")
                return raw.replace("46082/72513", "72513/46082")
            return raw

        rc, report, _ = self.run_tools(wrong)
        self.assertEqual((rc, report["ok"], report["complete"]), (1, False, True))
        self.assertCountEqual(report["failed"], ["parallel/swapped", "packet/full", "packet/stream", "schema/stream"])

    def test_changed_slot_and_duplicate_key_rejected_before_use(self):
        raw = fake._chat_stream(None, "", CALLS, False, True)
        chunks = [json.loads(data) for _, data in proof.api.parse_sse(raw)[:-1]]
        slot = chunks[2]["choices"][0]["delta"]["tool_calls"][0]
        for key, value in (("id", "call_00_other"), ("type", "other"), ("index", True),
                           ("index", -1), ("index", 999999999), ("function", {"arguments": '{"k":1,"k":2}'})):
            with self.subTest(key=key, value=value), patch.dict(slot, {key: value}):
                wire = "".join("data: " + json.dumps(c) + "\r\n\r\n" for c in chunks) + "data: [DONE]\r\n\r\n"
                with self.assertRaises(proof.Failed):
                    proof.checked_reply(wire, True, False, True)

    def test_usage_accounting_and_truncation(self):
        for defect in ("reasoning", "prompt", "truncated", "surrogate"):
            def wrong(port, path, body=None, timeout=None):
                raw = response(port, path, body, timeout)
                if path != proof.CHAT or body.get("stream"):
                    return raw
                reply = json.loads(raw)
                usage = reply["usage"]
                if defect == "reasoning" and "completion_tokens_details" in usage:
                    usage["completion_tokens_details"]["reasoning_tokens"] = True
                if defect == "prompt" and len(body["messages"]) > 1:
                    # Internally consistent, but inconsistent with the renderer.
                    for key in ("prompt_tokens", "prompt_cache_miss_tokens", "total_tokens"):
                        usage[key] += 1
                if defect == "truncated":
                    reply["choices"][0]["finish_reason"] = "length"
                if defect == "surrogate":
                    reply["choices"][0]["message"]["content"] = "\udc00"
                return json.dumps(reply)

            with self.subTest(defect=defect):
                rc, report, _ = self.run_tools(wrong)
                self.assertEqual((rc, report["ok"]), (1, False))
                if defect == "prompt":
                    self.assertTrue(report["complete"])
                    self.assertCountEqual(report["failed"], ["parallel/ordered", "parallel/swapped"])
                else:
                    self.assertFalse(report["complete"])

    def test_loopback_fallback_stops_before_results(self):
        with patch.object(proof, "HTTPConnection") as conn, redirect_stdout(StringIO()) as output:
            endpoint = conn.return_value.getresponse.return_value.__enter__.return_value
            endpoint.status = 200
            endpoint.getheader.return_value = "fallback"
            endpoint.read.side_effect = [response(8000, "/v1/models").encode(), response(8001, "/metrics").encode()]
            rc = proof.main(["--suite", "tools", "--live", "--gateway-port", "8040", "--engine-port", "8041"])
        report = json.loads(output.getvalue())
        self.assertEqual((rc, report["stage"], report["render_requests"]), (1, "parallel/calls", 0))
        self.assertEqual([c.args for c in conn.call_args_list],
                         [("127.0.0.1", port) for port in (8040, 8041, 8040)])
        self.assertIn("fell back", report["error"])

    def test_tools_must_be_generated(self):
        def skipped(port, path, body=None, timeout=None):
            if path == proof.CHAT:
                return fake._chat_stream(None, "72513/46082", [], False, True)
            return response(port, path, body, timeout)

        rc, report, _ = self.run_tools(skipped)
        self.assertEqual((rc, report["complete"], report["render_requests"]), (1, False, 0))
        self.assertEqual(report["failed"], ["parallel/calls"])


if __name__ == "__main__":
    unittest.main()
