# SPDX-License-Identifier: MIT
"""Offline controls for the native visible-answer check. No sockets or model."""
from contextlib import contextmanager, redirect_stderr
import copy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benches"))
import revision_answer as r  # noqa: E402


def events(size=4096, cached=0, text="A wave rose **three feet**.", finish="stop", rid="synthetic"):
    def chunk(**fields):
        return dict(id=rid, object="chat.completion.chunk", model=r.rev.MODEL,
                    choices=[dict(index=0, delta=fields, finish_reason=None)])

    result = [chunk(role="assistant", content=None, reasoning_content=""),
              chunk(reasoning_content="Private scratch. Eight feet.", content=None),
              chunk(content=text[:9]), chunk(content=text[9:]), chunk(content="")]
    result[-1]["choices"][0]["finish_reason"] = finish
    tokens = 32 if finish == "length" else 17
    result[-1]["usage"] = dict(
        prompt_tokens=size, completion_tokens=tokens, total_tokens=size + tokens,
        prompt_tokens_details=dict(cached_tokens=cached), prompt_cache_hit_tokens=cached,
        prompt_cache_miss_tokens=size - cached, completion_tokens_details=dict(reasoning_tokens=7))
    return result


def wire(chunks):
    data = [r.rt.encoded(chunk) for chunk in chunks] + [b"[DONE]"]
    return [line for payload in data for line in (b"data: " + payload + b"\n", b"\n")]


def read(lines, height=3):
    return r.stream(lines, 7.0, 4096, 32, height, iter((8.5, 10.0)).__next__)


def metrics(done=0, prompt=0, cached=0, output=0, clipped=0):
    counts = dict(running=0, waiting=0, kv=0, hits=cached, cached=cached,
                  prompt=prompt, output=output, preemptions=0)
    names = {**r.rt.COUNTERS, **r.rt.GAUGES}
    lines = [f"vllm:{names[k]} {v}" for k, v in counts.items()]
    lines += [f'vllm:request_success_total{{engine="0",finished_reason="stop"}} {done-clipped}',
              f'vllm:request_success_total{{engine="0",finished_reason="length"}} {clipped}',
              'vllm:cache_config_info{block_size="64",cache_dtype="fp8",kv_offloading_size="None",'
              f'num_gpu_blocks="64",kv_cache_memory_bytes="{64 * r.rt.PAGE_BYTES}"}} 1.0']
    for name, total in zip(r.STAGES, (done * .5, done * .01, done * .4, prompt - cached), strict=True):
        lines.extend((f"vllm:{name}_count {done}", f"vllm:{name}_sum {total}"))
    return "\n".join(lines) + "\n"


class Fake:
    """Render one ID per code point. Count one engine EOS at each stop."""

    def __init__(self, hits=(0, 128, 256), misses=(), clipped=(), invalid=None):
        self.hits, self.misses, self.clipped, self.invalid = hits, misses, clipped, invalid
        self.sent = []
        self.prompt = self.cached = self.output = self.length = 0
        self.render_overrides = {}

    def fetch(self, path, body=None):
        if path == "/metrics":
            return metrics(len(self.sent), self.prompt, self.cached, self.output, self.length)
        if path != "/dsv41/render/chat":
            raise AssertionError("unexpected route")
        text = body["messages"][0]["content"]
        options = body["chat_template_kwargs"]
        info = dict(prompt_token_ids=list(map(ord, text)), thinking=options["thinking"], image_count=0,
                    effort=options.get("reasoning_effort"), max_tokens=body["max_tokens"],
                    sampling=dict(temperature=body["temperature"]), fallback_reason=None)
        if text.endswith(r.TASK):
            info.update(self.render_overrides)
        return info

    @contextmanager
    def request(self, path, payload):
        if path != "/v1/chat/completions":
            raise AssertionError("unexpected route")
        i = len(self.sent)
        text = json.loads(payload)["messages"][0]["content"]
        level = 3 if r.NOTE.format(3) in text else 8
        if i in self.misses:
            level = 11 - level
        finish = "length" if i in self.clipped else "stop"
        rid = "hidden-" + str(i)
        if i == 1 and self.invalid == "duplicate":
            rid = "hidden-0"
        self.frames = wire(events(len(text), self.hits[i], f"The river rose {level} feet.", finish, rid))
        if i == 1 and self.invalid == "short":
            self.frames = self.frames[:-2]
        yield self
        self.sent.append(payload)
        self.prompt += len(text)
        self.cached += self.hits[i]
        self.output += 18 if finish == "stop" else 32
        self.length += int(finish == "length")
        if i == 1 and self.invalid == "counter":
            self.output += 1

    def getheader(self, key, default=None):
        if self.invalid == "fallback":
            return "fallback"
        return {"x-dsv41-gateway": "api", "content-type": "text/event-stream; charset=utf-8"}.get(key, default)

    def __iter__(self):
        return iter(self.frames)


def wave(fake, reverse=False):
    qa = SimpleNamespace(filler_paragraphs=lambda seed, n: [f"Note {seed} {i}. " + "a" * 95 for i in range(n)])
    with patch.object(r.rt, "quality_helpers", return_value=qa):
        return r.run(fake, fake, target=4096, output=32, seed=42, paragraphs_after=4, reverse=reverse)


class AnswerTests(unittest.TestCase):
    def test_visible_measurement_without_alternate(self):
        for text in ("**three feet**", "3 ft.", "3.00 feet", "three-foot wave", "3 FEET"):
            self.assertTrue(r.sees(3, text))
        for text in ("13 feet", "0.3 feet", "3.2 ft", "3", "-3 feet", "1/3 feet", "3 feet or eight foot",
                     "three feet, 8 ft.", "THREE-FOOT and eight-foot", "twenty-three feet", "three footnotes"):
            self.assertFalse(r.sees(3, text))
        self.assertTrue(r.sees(8, "an eight-foot surge"))

    def test_timing_ignores_role_and_reasoning_does_not_score(self):
        row = read(wire(events(cached=128)))
        self.assertEqual((row["ttft_s"], row["content_s"], row["cached"], row["uncached"]), (1.5, 3., 128, 3968))
        self.assertEqual(row["status"], "pass")
        self.assertEqual(row["visible_sha256"], r.rt.digest("A wave rose **three feet**."))
        self.assertEqual(read(wire(events()), height=8)["status"], "miss")
        self.assertEqual(read(wire(events(text="")))["status"], "miss")
        self.assertEqual(read(wire(events(finish="length")))["status"], "incomplete")
        chunks = events()
        chunks.append(dict(chunks[-1], choices=[], usage=chunks[-1].pop("usage")))
        self.assertTrue(read(wire(chunks))["correct"])

    def test_truncated_or_malformed_sse(self):
        good = wire(events())
        for lines in (good[:-2], good[:-1], good[:-2] + [b"data: [DO"]):
            with self.assertRaises(r.Incomplete):
                read(lines)
        for lines in (good + good, good[:1] + good[2:], [b"event: error\n"] + good,
                      [b"data: {bad json}\n"] + good, [b'data: {"error":"private"}\n'] + good,
                      [b'data: {"id":"x","id":"y"}\n'] + good, [b"data: \xff\n"] + good):
            with self.assertRaises(r.rt.ProbeError):
                read(lines)

    def test_identity_order_shape_and_usage_guards(self):
        bad = []
        for key, value in (("id", "other"), ("model", "other"), ("choices", []), ("error", {}),
                           ("usage", {}), ("object", "text_completion")):
            chunks = events()
            chunks[1][key] = value
            bad.append(chunks)
        for key, value in (("index", False), ("index", 1), ("delta", {"content": 5}),
                           ("delta", {"content": "early"}), ("delta", {"tool_calls": []}),
                           ("delta", {"reasoning": "x", "reasoning_content": "y"})):
            chunks = events()
            chunks[1]["choices"][0][key] = value
            bad.append(chunks)
        for key, value in (("prompt_tokens", 1), ("completion_tokens", True), ("total_tokens", 1),
                           ("prompt_cache_hit_tokens", 1), ("prompt_cache_miss_tokens", 3),
                           ("prompt_tokens_details", {"cached_tokens": False}),
                           ("completion_tokens_details", {"reasoning_tokens": 200})):
            chunks = events()
            chunks[-1]["usage"][key] = value
            bad.append(chunks)
        chunks = events()
        bad.extend([chunks + chunks[-1:], chunks[:3] + chunks[1:], events(finish="error")])
        for finish, tokens in (("stop", 32), ("length", 31)):
            chunks = events(finish=finish)
            chunks[-1]["usage"].update(completion_tokens=tokens, total_tokens=4096 + tokens)
            bad.append(chunks)
        for index, invalid in enumerate(bad):
            with self.subTest(index=index), self.assertRaises(r.rt.ProbeError):
                read(wire(invalid))

    def test_counters_and_all_or_nothing_stage_breakdown(self):
        def snapshot(raw):
            return r.stage_metrics(SimpleNamespace(fetch=lambda _: raw))

        before = snapshot(metrics())
        raw = metrics(1, 4096, 128, 18)
        after = snapshot(raw)
        row = read(wire(events(cached=128)))
        r.checked_counters(before, after, 4096, row)
        for key in ("hits", "cached", "running", "waiting", "prompt", "output", "pool_pages",
                    "finished", "stop", "length", "preemptions"):
            with self.subTest(key=key), self.assertRaises(r.rt.ProbeError):
                r.checked_counters(before, {**after, key: after[key] + 1}, 4096, row)
        values = r.stage_delta(before, after, 4096, 128, 1.5)
        self.assertEqual(values["outside_engine_s"], 1.)
        self.assertEqual(values["request_prefill_kv_computed_tokens"], 3968)
        with self.assertRaises(r.rt.ProbeError):
            r.stage_delta(before, after, 4096, 256, 1.5)
        for text in (raw.replace("_sum 0.5", "_missing 0.5"), raw.replace("_sum 0.5", "_sum NaN"),
                     raw.replace("_count 1", "_count 2"), raw + "vllm:time_to_first_token_seconds_count 1\n"):
            self.assertEqual(r.stage_delta(before, snapshot(text), 4096, 128, 1.5), {})
        self.assertEqual(r.stage_delta(before, after, 4096, 128, .4), {})

    def test_both_directions_exact_edit_and_redacted_receipts(self):
        for reverse in (False, True):
            fake = Fake()
            result = wave(fake, reverse)
            self.assertEqual(result["status"], "pass")
            rows = result["rows"]
            self.assertEqual([row["label"] for row in rows], ["original", "edit", "repeat"])
            self.assertEqual([row["expected_feet"] for row in rows], [8, 3, 3] if reverse else [3, 8, 8])
            self.assertEqual([row["cached"] for row in rows], [0, 128, 256])
            self.assertEqual(fake.sent[1], fake.sent[2])
            self.assertEqual(sum(a != b for a, b in zip(*fake.sent[:2], strict=True)), 1)
            for payload, row in zip(fake.sent, rows, strict=True):
                req = json.loads(payload)
                self.assertEqual(req["chat_template_kwargs"]["reasoning_effort"], "low")
                text = req["messages"][0]["content"]
                self.assertTrue(text.endswith(r.TASK))
                self.assertEqual(text[result["changed_at"]], str(row["expected_feet"]))
                self.assertEqual(row["sha"], r.rt.digest(list(map(ord, text))))
                self.assertEqual(row["effective_temperature"], 1.)
                self.assertTrue(row["wall"] >= row["content_s"] >= row["ttft_s"] > 0.)
            data = json.dumps(result, allow_nan=False)
            for excluded in ("Private scratch", "The river rose", "hidden-", r.TASK, "Note 42"):
                self.assertNotIn(excluded, data)

    def test_every_verified_miss_survives_and_bad_evidence_never_passes(self):
        result = wave(Fake(misses=(0, 1, 2)))
        self.assertEqual(result["status"], "miss")
        self.assertEqual([row["status"] for row in result["rows"]], ["miss"] * 3)
        self.assertEqual(wave(Fake(clipped=(1,)))["status"], "incomplete")
        for reason in ("duplicate", "short", "counter"):
            partial = wave(Fake(misses=(0,), invalid=reason))
            self.assertEqual(partial["status"], "incomplete" if reason == "short" else "failed")
            self.assertEqual(partial["failed_at"], "edit")
            self.assertEqual([row["status"] for row in partial["rows"]], ["miss"])
        for fake in (Fake(invalid="fallback"), Fake(hits=(128, 128, 256)), Fake(hits=(0, 127, 256))):
            self.assertEqual(wave(fake)["status"], "failed")
        for change in (dict(thinking=False), dict(effort="high"), dict(fallback_reason="fallback"),
                       dict(sampling={"temperature": True}), dict(sampling={"temperature": .8}),
                       dict(max_tokens=1), dict(prompt_token_ids=[1, 2])):
            fake = Fake()
            fake.render_overrides = copy.deepcopy(change)
            self.assertEqual(wave(fake)["status"], "failed")
            self.assertFalse(fake.sent)

    def test_no_implicit_run_or_overwrite(self):
        with TemporaryDirectory() as tmp, patch.object(r.rt, "Client") as client, redirect_stderr(io.StringIO()):
            path = Path(tmp) / "result.json"
            with self.assertRaises(SystemExit):
                r.main(["--out", str(path)])
            self.assertFalse(path.exists())
            path.touch()
            with self.assertRaises(SystemExit):
                r.main(["--run", "--out", str(path)])
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
