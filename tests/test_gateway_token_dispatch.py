# SPDX-License-Identifier: MIT
"""Dispatch tests for concurrent native chat conversion. No model server."""
import asyncio
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_api_gateway import GATEWAY, TOKENIZER, SERVED, have_wheel  # noqa: E402


def equivalent(a, b):
    # The model-facing request, including the sampling policy, must match.
    return (a.id != b.id and a.greq["request_id"] == a.id and b.greq["request_id"] == b.id
            and a.greq == {**b.greq, "request_id": a.id})


def request(text=None):
    if text is None:
        text = "Beyond the last bend of the river.\nA steep bank, 日月 and a little rain.\n" * 80
    return {"model": SERVED, "messages": [{"role": "user", "content": text}],
            "chat_template_kwargs": {"thinking": True}, "max_tokens": 256, "temperature": 1.0}


@unittest.skipUnless(have_wheel() and TOKENIZER.is_file(), "requires the 1214 tokenizer and native gateway")
class GatewayTokenDispatch(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(GATEWAY.parent))
        import dsv41_gateway as gateway
        import parallel_tokenizer
        cls.module = gateway
        cls.backend = parallel_tokenizer
        cls.reference = gateway.Gateway(str(TOKENIZER), SERVED, vision_no_pad=True)

    def prepare_workers(self):
        # Exercise dispatch independently of the CPU quota assigned to the test runner.
        with patch.object(self.backend, "token_fanout", return_value=4):
            g = self.module.Gateway(str(TOKENIZER), SERVED, vision_no_pad=True, token_workers=4)
        self.addCleanup(g.close_token_pool)
        self.assertIsNotNone(g._split)
        return g

    async def test_only_offloaded_generation_can_use_the_pool(self):
        gw = self.prepare_workers()
        cases = [(request("river\nA town"), False, False), (request(), True, False),
                 (request(), False, True)]
        for body, show, expected in cases:
            ref = await self.reference.prepare("chat", json.loads(json.dumps(body)), include_prompt=show)
            with patch.object(gw._split, "encode", wraps=gw._split.encode) as encode:
                got = await gw.prepare("chat", body, include_prompt=show)
            self.assertEqual(encode.call_count, int(expected))
            self.assertTrue(equivalent(ref, got))
            self.assertEqual(gw._split_seen, expected)

    async def test_default_render_and_restarted_pool_fallback(self):
        gw = self.prepare_workers()
        ref = await self.reference.prepare("chat", request())
        got = await gw.prepare("chat", request())
        self.assertFalse(gw._split_seen)
        self.assertTrue(equivalent(ref, got) and ref.prompt == got.prompt)
        gw.close_token_pool()
        got = await gw.prepare("chat", request(), include_prompt=False)
        self.assertFalse(gw._split_seen)
        self.assertTrue(equivalent(ref, got))
        self.assertIsNone(self.reference._split)

    async def test_cancelled_caller_keeps_lease_until_worker_finishes(self):
        gw = self.prepare_workers()
        ready = threading.Event()
        release = threading.Event()
        completed = threading.Event()
        dispatch = gw._split.encode
        ref = await self.reference.prepare("chat", request(), include_prompt=False)

        def blocked(*args, **kwargs):
            ready.set()
            try:
                if not release.wait(15):
                    raise AssertionError("conversion did not resume")
                return dispatch(*args, **kwargs)
            finally:
                completed.set()

        with patch.object(gw._split, "encode", side_effect=blocked) as encode:
            task = asyncio.create_task(gw.prepare("chat", request(), include_prompt=False))
            try:
                self.assertTrue(await asyncio.to_thread(ready.wait, 10))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                fallback = await asyncio.wait_for(gw.prepare("chat", request(), include_prompt=False), 5)
                self.assertTrue(equivalent(fallback, ref))
                self.assertEqual(encode.call_count, 1)
                self.assertFalse(gw._split_seen)
            finally:
                release.set()
            self.assertTrue(await asyncio.to_thread(completed.wait, 10))
        await asyncio.to_thread(gw.close_token_pool)
        self.assertTrue(gw._split_seen)
        self.assertIsNone(gw._token_pool)

    async def test_invalid_worker_settings(self):
        for value in [0, -1, True, "2"]:
            with self.assertRaises(ValueError):
                self.module.Gateway(str(TOKENIZER), SERVED, token_workers=value)

    async def test_unrecognized_native_wheel_falls_back(self):
        with patch.object(self.backend, "NATIVE_SHA256", "0" * 64):
            g = self.module.Gateway(str(TOKENIZER), SERVED, vision_no_pad=True, token_workers=4)
        self.addCleanup(g.close_token_pool)
        self.assertIsNone(g._token_pool)
        native = await self.reference.prepare("chat", request(), include_prompt=False)
        response = await g.prepare("chat", request(), include_prompt=False)
        self.assertTrue(equivalent(response, native))
