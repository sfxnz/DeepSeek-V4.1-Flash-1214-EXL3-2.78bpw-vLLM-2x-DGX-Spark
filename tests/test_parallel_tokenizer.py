# SPDX-License-Identifier: MIT
"""Native 1214 token ID parity, cut safety and request lifetime.

Use the same wheel and tokenizer as test_api_gateway. Exercise the encoder
directly so the oracle stays independent of the gateway's dispatch policy.
There are no server, HTTP, model or timing dependencies.
"""
import gc
import json
import random
import string
import sys
import threading
import tracemalloc
import unittest
import weakref
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from itertools import pairwise, takewhile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_api_gateway import SERVED, TOKENIZER, fx, have_wheel  # noqa: E402
from test_gateway_retention import gateway  # noqa: E402


def chat(text, thinking=True, **extra):
    return {"model": SERVED, "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"thinking": thinking}, **extra}


def clean_prompts():
    # Include NFC, NFD, compatibility characters, combining runs, ZWJ,
    # bidirectional text and non-BMP code points on both sides of the cut.
    left = ("", "\r", "\r\n", "\n\n", " \r\n \t", "?!", "...", "\u0000", "\f\v",
            "  \u00a0", "x\u0301\u0308", "👩🏽‍💻", "क्", "日本語", "カタカナ",
            "e\u0301", "é", "بِ", "𐐷", "𠀀", "9１١234567", "\u2028", "‘\\\"’")
    right = ("", "Z", "\u0301", "\u0301\ufe0f\u200d", "ﬁ", "é", "e\u0301", "中", "９", "🇳🇿",
             "\u2067אב\u2069", "\r\n9", "\nK", "\nＡ", "\n\tA", "|＜＞")
    for i, prefix in enumerate(left):
        for j, suffix in enumerate(right):
            letter = string.ascii_letters[(i * len(right) + j) % 52]
            yield "Start" + prefix + "\n" + letter + suffix + "."
    yield "a\nB\nC."  # Equidistant cuts around the midpoint.
    yield "a\nB" + "𐐷" * 1024 + "\nZ"  # Several targets can choose the same cut.
    yield "Start" + "\r\n" * 257 + "A\nB\nX\nY\nZ."
    rng = random.Random(1214)
    for _ in range(128):
        parts = ["Start"]
        for _ in range(rng.randint(4, 13)):
            parts.extend((rng.choice(left), "\n", rng.choice(string.ascii_letters),
                          rng.choice(right), "x" * rng.randrange(24)))
        yield "".join(parts) + "."


def expected_lengths(text, workers):
    # Independent exhaustive search in code points. A tie selects the earlier LF.
    legal = [i for i in range(1, len(text))
             if text[i - 1] == "\n" and text[i] in string.ascii_letters]
    targets = [(len(text) * j + workers // 2) // workers for j in range(1, workers)]
    cuts = sorted({min(legal, key=lambda i: abs(i - target)) for target in targets})
    return [b - a for a, b in pairwise([0, *cuts, len(text)])]


def drain(pool):
    """Make every dedicated worker release its last work item."""
    barrier = threading.Barrier(4)
    jobs = [pool.submit(barrier.wait) for _ in range(4)]
    for job in jobs:
        job.result()


@unittest.skipUnless(have_wheel() and TOKENIZER.is_file(), "needs gateway wheel and pack tokenizer")
class ParallelTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module, cls.gw = gateway()
        import parallel_tokenizer

        cls.parallel = parallel_tokenizer
        cls.pool = ThreadPoolExecutor(max_workers=4)
        cls.addClassCleanup(cls.pool.shutdown)
        drain(cls.pool)
        cls.encoders = {
            2: parallel_tokenizer.SplitEncoder(cls.gw, TOKENIZER, cls.pool, workers=2),
            4: parallel_tokenizer.SplitEncoder(cls.gw, TOKENIZER.read_bytes(), cls.pool, workers=4),
        }
        for encoder in cls.encoders.values():
            if encoder.disabled is not None:
                raise AssertionError("The pinned native split encoder was disabled")

    def reference(self, body):
        self.assertIsNone(self.module.shim_chat(body))
        request = self.module.PROTOCOLS["chat"][0](body)
        conversation = request.convert(self.gw.options).conversation
        rendered = self.gw.encoding.render_conversation(conversation)
        return conversation, rendered, body, self.gw.encoding.encode(conversation)

    def check(self, encoder, case, mode, reason=None, **kwargs):
        conversation, rendered, body, expected = case
        ids, stats = encoder.encode(conversation, rendered, body=body, **kwargs)
        # Report only the case number and status. Never format prompts or token lists.
        self.assertTrue(ids == expected, "native prompt token IDs differ")
        self.assertTrue(stats["mode"] == mode, "wrong encoding path")
        if reason is not None:
            self.assertTrue(stats["reason"] == reason, "unexpected fallback reason")
        if mode == "native":
            self.assertEqual((stats["jobs"], stats["cuts"]), (0, 0))
        return stats

    def test_exact_ids_and_actual_submitted_boundaries(self):
        submit = self.pool.submit
        lengths = []

        def observe(fn, chunk):
            lengths.append(len(chunk))
            return submit(fn, chunk)

        with patch.object(self.pool, "submit", observe):
            for index, text in enumerate(clean_prompts()):
                case = self.reference(chat(text, thinking=bool(index % 2), stream=bool(index % 3)))
                for workers, encoder in self.encoders.items():
                    with self.subTest(index=index, workers=workers):
                        lengths.clear()
                        stats = self.check(encoder, case, "split", "ok")
                        self.assertEqual(lengths, expected_lengths(text, workers))
                        self.assertEqual((stats["jobs"], stats["cuts"], stats["specials"]),
                                         (len(lengths), len(lengths) - 1, len(case[1].special_ranges)))

    def test_no_cut_before_unicode_lookalikes_or_without_lf(self):
        for index, sep in enumerate(("\rB", "\u0085B", "\u2028B", "\u2029B", "\n0", "\nK",
                                     "\nſ", "\nİ", "\nı", "\nＡ", "\n中", "\n\u0301A",
                                     "\n_A", "\n B", "\n\rB", "\n\tB", "\n", "")):
            with self.subTest(index=index):
                case = self.reference(chat("First" + sep + "."))
                self.check(self.encoders[4], case, "native", "no_lf_cut")

    def test_every_added_spelling_in_plain_text_uses_native_conversation_encoding(self):
        # The pinned metadata precedes the large BPE vocabulary.
        with TOKENIZER.open(encoding="utf-8") as source:
            prefix = "".join(takewhile(lambda s: not s.startswith('  "normalizer":'), source))
        added = json.loads(prefix.rstrip().removesuffix(",") + "}")["added_tokens"]
        self.assertEqual(len(added), 1283)
        spellings = [entry["content"] for entry in added] + ["<", "｜", "</thi", "｜DSML｜"]
        for index, spelling in enumerate(spellings):
            with self.subTest(index=index):
                case = self.reference(chat("Header\nLiteral " + spelling + "\nTail"))
                self.check(self.encoders[2 if index % 2 else 4], case, "native", "literal_control")

    def test_request_and_render_guards(self):
        text = "Answer in JSON\nPlease reply."
        encoder = self.encoders[4]
        case = self.reference(chat(text))
        self.check(encoder, case, "native", "request_shape", protocol="messages")
        self.check(encoder, case, "native", "request_shape", include_prompt=True)
        conversation, rendered, body, ids = case
        self.check(encoder, (conversation, rendered, dict(body, model="other"), ids), "native")
        other = self.reference(chat(text.replace("Answer", "Return")))
        self.check(encoder, (conversation, other[1], body, ids), "native", "user_gap")
        with patch.object(self.gw, "tokenizer", None):
            self.check(encoder, case, "native", "binding_changed")
        disabled = self.parallel.SplitEncoder(self.gw, b"{}", self.pool)
        self.check(disabled, case, "native", "tokenizer_fingerprint")
        with patch.object(self.parallel, "NATIVE_SHA256", "0" * 64):
            disabled = self.parallel.SplitEncoder(self.gw, TOKENIZER, self.pool)
        self.check(disabled, case, "native", "native_fingerprint")
        for index, request in enumerate((
            chat(text, thinking=False, tools=[fx.CHAT_TOOL]),
            chat(text, thinking=False, response_format={"type": "json_object"}),
            chat([{"type": "text", "text": text}]),
            chat([{"type": "image_url", "image_url": {"url": fx.RED}}, {"type": "text", "text": text}]),
            dict(chat(text), messages=[{"role": "system", "content": "Brief."}, *body["messages"]]),
        )):
            with self.subTest(index=index):
                special = self.reference(request)
                self.check(encoder, special, "native")
                # Even a stale plain body must not override native tools, formats or media.
                if index in (0, 1, 3):
                    self.check(encoder, (*special[:2], body, special[3]), "native", "media_or_tools")

    def test_failure_joins_all_jobs_and_preserves_cancellation_and_memory_errors(self):
        class ObservedFuture(Future):
            joined = False

            def exception(self, timeout=None):
                self.joined = True
                return super().exception(timeout)

        case = self.reference(chat("Alpha\nBravo\nCharlie\nDelta"))
        for failure in ("submit", RuntimeError, CancelledError, MemoryError):
            with self.subTest(failure=failure), ThreadPoolExecutor(max_workers=4) as pool:
                encoder = self.parallel.SplitEncoder(self.gw, TOKENIZER, pool)
                futures = []

                def submit(fn, chunk):
                    if failure == "submit" and len(futures) == 2:
                        raise RuntimeError("simulated submission failure")
                    future = ObservedFuture()
                    futures.append(future)
                    if len(futures) == 2 and failure is CancelledError:
                        future.cancel()
                    elif len(futures) == 2 and failure != "submit":
                        future.set_exception(failure("simulated worker failure"))
                    else:
                        future.set_result(fn(chunk))
                    return future

                with patch.object(pool, "submit", submit):
                    if failure in (CancelledError, MemoryError):
                        with self.assertRaises(failure):
                            encoder.encode(*case[:2], body=case[2])
                    else:
                        self.check(encoder, case, "native", "native_failure")
                self.assertEqual(len(futures), 2 if failure == "submit" else 4)
                self.assertTrue(all(f.done() and f.joined != f.cancelled() for f in futures))
                if failure == "submit":
                    self.check(encoder, case, "native", "submission_failed")
                else:
                    self.check(encoder, case, "split")

    def test_thread_start_failure_drops_unreturned_work_item(self):
        # Real submit enqueues a slice before attempting to start a thread.
        case = self.reference(chat("Alpha\nBravo\nCharlie\nDelta"))
        with ThreadPoolExecutor(max_workers=4) as pool:
            encoder = self.parallel.SplitEncoder(self.gw, TOKENIZER, pool)
            with patch.object(threading.Thread, "start", side_effect=RuntimeError("start failed")):
                self.check(encoder, case, "native", "native_failure")
            self.check(encoder, case, "native", "submission_failed")
            with self.assertRaises(RuntimeError):
                pool.submit(int)
            # Shutdown may leave a single sentinel. No user text can remain.
            while not pool._work_queue.empty():
                self.assertIsNone(pool._work_queue.get_nowait())

    def test_simultaneous_callers_and_nested_pool_guard(self):
        encoder = self.encoders[4]
        cases = [self.reference(chat(f"Round {i}\nSecond {i} 水\nThird {i}\nFinal {i}"
                                     + ("<think>" if i % 5 == 0 else ""), thinking=bool(i % 2)))
                 for i in range(32)]
        barrier = threading.Barrier(4)

        def caller(offset):
            barrier.wait()
            for i in range(offset, len(cases), 4):
                self.check(encoder, cases[i], "native" if i % 5 == 0 else "split")

        with ThreadPoolExecutor(max_workers=4) as callers:
            list(callers.map(caller, range(4)))
        # Prime the dedicated workers before checking membership from a worker.
        drain(self.pool)
        self.pool.submit(self.check, encoder, cases[1], "native", "nested_pool").result()

    def test_no_request_or_worker_result_retained_by_live_encoder(self):
        encoder = self.encoders[4]
        submit = self.pool.submit
        refs = []

        def track(fn, chunk):
            future = submit(fn, chunk)
            refs.append(weakref.ref(future))
            return future

        def run(repeats):
            text = "A river flows east through the valley.\n" * repeats + "The end."
            self.check(encoder, self.reference(chat(text)), "split")
            return len(text)

        run(8)
        drain(self.pool)
        gc.collect()
        owned = not tracemalloc.is_tracing()
        if owned:
            tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            with patch.object(self.pool, "submit", track):
                size = run(4096)
            drain(self.pool)
            gc.collect()
            retained = tracemalloc.get_traced_memory()[0] - before
        finally:
            if owned:
                tracemalloc.stop()
        self.assertEqual(len(refs), 4)
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertLess(retained, size)  # Even one live copy of the request would exceed this.


if __name__ == "__main__":
    unittest.main()
