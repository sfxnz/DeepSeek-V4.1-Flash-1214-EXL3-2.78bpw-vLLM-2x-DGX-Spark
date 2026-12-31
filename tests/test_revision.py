# SPDX-License-Identifier: MIT
"""Offline protocol and measurement checks for the late-edit benchmark."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benches"))
import revision as r


def frames(size=4096, hit=0, thinking=True, finish="length"):
    events = [
        {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
        {"choices": [{"index": 0, "delta": {"reasoning_content": "notes" if thinking else ""}}]},
        {"choices": [{"index": 0, "delta": {"content": "prose"}, "finish_reason": finish}]},
        {"choices": [], "usage": {"prompt_tokens": size, "completion_tokens": 32,
                                   "prompt_tokens_details": {"cached_tokens": hit}}},
    ]
    return [b"data: " + r.rt.encoded(dict(**e, id="doc")) for e in events] + [b"data: [DONE]"]


class Gateway:
    def __init__(self, hits):
        self.hits = iter(hits)
        self.done = 0
        self.cached = 0
        self.last = None

    def getheader(self, key, default=None):
        return {"x-dsv41-gateway": "api", "content-type": "text/event-stream; charset=utf-8"}.get(key, default)

    def __iter__(self):
        return iter([line.replace(b'"doc"', b'"doc%d"' % self.done) for line in frames(hit=self.active)])

    def fetch(self, route, body=None):
        if route == "/metrics":
            return dict(running=0, waiting=0, finished=self.done, prompt=4096*self.done,
                        cached=self.cached, preemptions=0)
        if route != "/dsv41/render/chat":
            raise AssertionError("unexpected endpoint")
        self.last = body
        return dict(thinking=body["chat_template_kwargs"]["thinking"],
                    max_tokens=body["max_tokens"], sampling={"temperature": body["temperature"]},
                    prompt_token_ids=[ord(c) for c in body["messages"][0]["content"]])

    @contextmanager
    def request(self, route, payload):
        if route != "/v1/chat/completions":
            raise AssertionError("expected chat route")
        hit = next(self.hits)
        self.active = hit
        yield self
        self.done += 1
        self.cached += hit


class RevisionTest(unittest.TestCase):
    def test_prompt_generation_has_one_change_and_keeps_the_tail(self):
        gw = Gateway([])
        a, b, size, index, hashes = r.documents(gw, 16000, 64, 12, 3)
        self.assertLessEqual(size, 16000)
        self.assertGreater(size, 14000)
        self.assertGreater(size - index, 600)
        self.assertIn(b"3 feet", a)
        self.assertIn(b"8 feet", b)
        self.assertNotEqual(hashes[0], hashes[1])
        self.assertTrue(gw.last["chat_template_kwargs"]["thinking"])
        self.assertEqual(gw.last["temperature"], 1.0)
        self.assertNotIn("cache_salt", gw.last)
        self.assertEqual((a, b, size, index, hashes), r.documents(gw, 16000, 64, 12, 3))

    def test_no_empty_document_or_false_edit(self):
        with self.assertRaises(r.rt.ProbeError):
            r.documents(Gateway([]), 100, 64, 11, 2)
        for other in [[1, 2], [3, 4], [1]]:
            with self.assertRaises(r.rt.ProbeError):
                r.edit_index([1, 2], other)

    def test_render_checks_protocol(self):
        for wrong in [dict(temperature=0), {"chat_template_kwargs": {"thinking": False}}]:
            with self.assertRaises(r.rt.ProbeError):
                r.render(Gateway([]), {**r.request("hello", 32), **wrong})

    def test_timing_begins_on_real_delta(self):
        row = r.stream(frames(hit=3072), 8., 4096, iter([9., 12.]).__next__)
        self.assertEqual((row["ttft_s"], row["content_s"]), (1., 4.))
        self.assertEqual((row["uncached"], row["cached"]), (1024, 3072))

    def test_incomplete_and_misattributed_streams(self):
        changed = frames()
        changed[1] = changed[1].replace(b'"doc"', b'"else"')
        for bad in [changed, frames()[:-1], frames(thinking=False), frames(size=10), frames(hit=4096),
                    frames(hit=None), frames(hit=-1), frames(finish=None), [b'data: {"error":true}']]:
            with self.assertRaises(r.rt.ProbeError):
                r.stream(bad, 1, 4096)

    def test_counter_mismatch(self):
        base = Gateway([]).fetch("/metrics")
        after = dict(base, finished=1, prompt=4096, cached=3072)
        for field in after:
            with self.assertRaises(r.rt.ProbeError):
                r.checked_counters(base, {**after, field: after[field]+1}, 4096, 3072)

    def wave(self, hits):
        gw = Gateway(hits)
        docs = (b"load", b"edit", 4096, 3150, ["old", "new"])
        with patch.object(r, "documents", return_value=docs), patch.object(r.rt, "metrics", lambda x: x):
            return r.run(gw, gw, 4096, 64, 42, 4)

    def test_load_revision_repeat(self):
        for hit in (0, 3072):
            rows = self.wave([0, hit, 3968])["rows"]
            self.assertEqual([row["cached"] for row in rows], [0, hit, 3968])
            self.assertEqual([row["prompt_sha256"] for row in rows], ["old", "new", "new"])
            for row in rows:
                self.assertEqual((row["temperature"], row["domain"], row["thinking"]), (1., "prose", True))

    def test_reject_fallback_and_repeated_response(self):
        with patch.object(Gateway, "getheader", return_value="fallback"), self.assertRaises(r.rt.ProbeError):
            self.wave([0, 0, 0])
        with patch.object(Gateway, "__iter__", lambda gw: iter(frames())), self.assertRaises(r.rt.ProbeError):
            self.wave([0, 0, 0])

    def test_reject_warm_load_and_unsafe_hits(self):
        for bad in [[128, 0, 0], [0, 3136, 0], [0, 3200, 0], [0, 0, 4095]]:
            with self.assertRaises(r.rt.ProbeError):
                self.wave(bad)


if __name__ == "__main__":
    unittest.main()
