"""Exercise the shutdown fence with ASGI mocks and real file locks."""
from __future__ import annotations

import asyncio
import fcntl
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

SOURCE = Path(__file__).resolve().parents[1] / "docker" / "patch" / "launch_drain.py"
SPEC = importlib.util.spec_from_file_location("launch_drain_test", SOURCE)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)
TOKEN = b"9" * 32
HEADER = b"x-dsv41-drain"
ACK = b"dsv41-drained:"
MARK = b"draining\nbarrier:"


class DeviceDrainTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "gate"
        self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        self.addCleanup(os.close, self.fd)
        self.app = AsyncMock()
        self.gate = type("Gate", (MOD.DrainGate,), {"admission_file": self.path})(self.app)
        self.engine = SimpleNamespace(
            pause_generation=AsyncMock(return_value=None), is_paused=AsyncMock(return_value=True)
        )
        self.state = SimpleNamespace(engine_client=self.engine)

    def challenge(self, token=TOKEN, *, lock=True):
        if lock:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.ftruncate(self.fd, 0)
        os.pwrite(self.fd, MARK + token + b"\n", 0)

    async def request(self, token=TOKEN, **kwargs):
        messages = []

        async def send(msg):
            messages.append(msg)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/load",
            "headers": [(HEADER, token)],
            "app": SimpleNamespace(state=self.state),
            "client": ("127.0.0.1", 54321),
            **kwargs,
        }
        await self.gate(scope, None, send)
        if not messages:
            return None
        self.assertEqual([m["type"] for m in messages], ["http.response.start", "http.response.body"])
        self.assertIn((b"cache-control", b"no-store"), messages[0]["headers"])
        return messages[0]["status"], messages[1]["body"]

    async def test_ordinary_probes_do_not_pause(self):
        self.challenge()
        for scope in (dict(headers=[]), dict(path="/metrics"), dict(method="HEAD")):
            self.assertIsNone(await self.request(**scope))
        self.assertEqual(self.app.await_count, 3)
        self.engine.pause_generation.assert_not_called()

    async def test_wrong_owner_empty_file_or_no_exclusive_lock(self):
        self.assertEqual((await self.request())[0], 403)
        self.challenge(lock=False)
        self.assertEqual((await self.request())[0], 403)
        fcntl.flock(self.fd, fcntl.LOCK_SH)
        self.assertEqual((await self.request())[0], 403)
        self.challenge()
        for kwargs in (
            dict(client=None), dict(client=("192.0.2.1", 123)),
            dict(headers=[(HEADER, TOKEN), (HEADER, TOKEN)]),
            dict(token=b"A" * 32), dict(token=b"a" * 31), dict(token=b"a" * 32),
        ):
            self.assertEqual((await self.request(**kwargs))[0], 403)
        os.pwrite(self.fd, b"extra", len(MARK + TOKEN + b"\n"))
        self.assertEqual((await self.request())[0], 403)
        self.engine.pause_generation.assert_not_called()

    async def test_replaced_or_missing_marker(self):
        self.challenge()
        self.path.unlink()
        self.assertEqual((await self.request())[0], 403)
        self.path.write_bytes(MARK + TOKEN + b"\n")
        with self.path.open("rb") as new:
            fcntl.flock(new, fcntl.LOCK_EX)
            self.assertEqual((await self.request())[0], 403)
        self.engine.pause_generation.assert_not_called()

    async def test_wait_for_device_future_even_when_already_paused(self):
        self.challenge()
        entered, done = asyncio.Event(), asyncio.Event()

        async def pending(**kwargs):
            entered.set()
            await done.wait()

        self.engine.pause_generation.side_effect = pending
        task = asyncio.create_task(self.request())
        await asyncio.wait_for(entered.wait(), 1)
        self.assertFalse(task.done())
        self.engine.is_paused.assert_not_called()
        done.set()
        self.assertEqual(await task, (200, ACK + TOKEN))
        self.engine.pause_generation.assert_awaited_once_with(mode="wait", clear_cache=False)
        self.engine.is_paused.assert_awaited_once_with()
        self.assertEqual(await self.request(), (200, ACK + TOKEN))
        self.assertEqual(self.engine.pause_generation.await_count, 2)

    async def test_unavailable_unsupported_and_negative_receipts_fail_closed(self):
        self.challenge()
        self.state.engine_client = None
        self.assertEqual((await self.request())[0], 503)
        self.state.engine_client = self.engine
        self.engine.pause_generation.side_effect = RuntimeError("unsupported")
        self.assertEqual((await self.request())[0], 503)
        self.engine.is_paused.assert_not_called()
        self.engine.pause_generation.side_effect = None
        self.engine.is_paused.return_value = False
        self.assertEqual((await self.request())[0], 503)
        self.engine.is_paused.return_value = True
        self.assertEqual(await self.request(), (200, ACK + TOKEN))

    async def test_rotated_challenge_denies_late_completion(self):
        self.challenge()
        self.engine.pause_generation.side_effect = lambda **kw: self.challenge(b"4" * 32)
        self.assertEqual((await self.request())[0], 503)

    async def test_cancellation_and_retry_share_outstanding_pause(self):
        self.challenge()
        entered, done = asyncio.Event(), asyncio.Event()

        async def pending(**kwargs):
            entered.set()
            await done.wait()

        self.engine.pause_generation.side_effect = pending
        first = asyncio.create_task(self.request())
        await asyncio.wait_for(entered.wait(), 1)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        fresh = b"3" * 32
        self.challenge(fresh)
        retry = asyncio.create_task(self.request(fresh))
        await asyncio.sleep(0)
        self.assertFalse(retry.done())
        done.set()
        self.assertEqual(await asyncio.wait_for(retry, 1), (200, ACK + fresh))
        self.engine.pause_generation.assert_awaited_once_with(mode="wait", clear_cache=False)


if __name__ == "__main__":
    unittest.main()
