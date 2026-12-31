# SPDX-License-Identifier: MIT
"""Exercise live requests in the ASGI gateway without sockets or a model.

Run with the gateway wheel, pack tokenizer, Starlette and HTTPX installed.
Use --measure to record Python allocations during an open response. The
in-process transport reads each upload like the network transport. Calling
Request.aread() in a mock transport would cache an extra copy of the body.
"""
import asyncio
import gc
import importlib.util
import json
from pathlib import Path
import sys
import tracemalloc
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_api_gateway import GATEWAY, SERVED, TOKENIZER, have_wheel  # noqa: E402


def gateway():
    sys.path.insert(0, str(GATEWAY.parent))
    import dsv41_gateway as module

    return module, module.Gateway(str(TOKENIZER), SERVED, vision_no_pad=True)


def chat(paragraphs, stream=True, **extra):
    text = "The river bends around the village and flows east through the valley. " * paragraphs
    return json.dumps({"model": SERVED, "messages": [{"role": "user", "content": text}],
                       "stream": stream, "max_tokens": 8, **extra}).encode()


async def serve(module, gw, body, path, transport, receive, send, *, measure=False, spec="2.4"):
    import httpx

    scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(),
             "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
             "query_string": b"", "asgi": {"version": "3.0", "spec_version": spec}}
    app = module.make_app(gw)
    client = httpx.AsyncClient
    with patch.object(httpx, "AsyncClient", lambda **kwargs: client(transport=transport, **kwargs)):
        async with app.router.lifespan_context(app):
            if measure:
                gc.collect()
                tracemalloc.start()
            try:
                await app(scope, receive, send)
            finally:
                if measure:
                    tracemalloc.stop()


async def exchange(module, gw, body, *, path="/v1/chat/completions", measure=False, reject_at=None):
    """Pause after a response token, with the HTTPX request and response still live."""
    import httpx

    results = {}

    class Tokens(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"token_ids":[16]}]}\n\n'
            if measure:
                gc.collect()
                results["live_bytes"], results["peak_bytes"] = tracemalloc.get_traced_memory()
            yield b'data: {"choices":[{"token_ids":[17],"finish_reason":"stop"}]}\n\n'
            yield b'data: [DONE]\n\n'

        async def aclose(self):
            results["closed"] = True

    class Rejection(httpx.AsyncByteStream):
        async def __aiter__(self):
            results["live_bytes"] = tracemalloc.get_traced_memory()[0]
            yield b"request too large"

    class Upstream(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if reject_at:
                if reject_at == "body":
                    # A peer can reject the write before HTTPX exhausts the upload.
                    chunks = aiter(request.stream)
                    await anext(chunks)
                    await chunks.aclose()
                return httpx.Response(413, stream=Rejection())
            sent = b"".join([part async for part in request.stream])
            results.update(url=request.url.path, length=request.headers.get("content-length"),
                           transfer=request.headers.get("transfer-encoding"), upload_bytes=len(sent))
            if request.url.path == module.GENERATE:
                results["prompt_tokens"] = len(json.loads(sent)["token_ids"])
            else:
                results["unchanged"] = sent == body
                if measure:
                    del sent
                    # A fallback traceback can retain both raw and decoded inputs until GC.
                    results["preheader_bytes"] = tracemalloc.get_traced_memory()[0]
            return httpx.Response(200, stream=Tokens())

    offset = 0

    async def receive():
        nonlocal offset
        if offset == len(body):
            await asyncio.Future()  # Keep the ASGI client connected.
        part = body[offset:offset + 65536]
        offset += len(part)
        return {"type": "http.request", "body": part, "more_body": offset < len(body)}

    async def send(message):
        if message["type"] == "http.response.start":
            results["status"] = message["status"]
            results["route"] = dict(message["headers"]).get(b"x-dsv41-gateway", b"").decode()
        else:
            results["response"] = results.get("response", b"") + message.get("body", b"")

    await serve(module, gw, body, path, Upstream(), receive, send, measure=measure)
    return results


def check_answer(response, stream):
    if stream:
        frames = [line.removeprefix(b"data: ") for line in response.splitlines() if line]
        assert frames.pop() == b"[DONE]"
        events = [json.loads(frame) for frame in frames]
        text = "".join(event["choices"][0]["delta"]["content"] for event in events)
        last = events[-1]
    else:
        last = json.loads(response)
        text = last["choices"][0]["message"]["content"]
    assert text == "./", text  # The pack decodes token IDs 16 and 17 as '.' and '/'.
    assert last["choices"][0]["finish_reason"] == "stop"
    assert last["usage"]["completion_tokens"] == 2


@unittest.skipUnless(have_wheel() and TOKENIZER.is_file() and importlib.util.find_spec("starlette")
                     and importlib.util.find_spec("httpx"), "needs gateway wheel, tokenizer, Starlette and HTTPX")
class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module, cls.gw = gateway()
        # Exclude lazy HTTP imports even when a memory test runs in isolation.
        asyncio.run(exchange(cls.module, cls.gw, chat(1)))

    def test_live_memory_does_not_scale_with_prompt_length(self):
        async def run(stream):
            await exchange(self.module, self.gw, chat(1, stream))
            return await exchange(self.module, self.gw, chat(4096, stream), measure=True)

        for stream in (True, False):
            with self.subTest(stream=stream):
                result = asyncio.run(run(stream))
                self.assertEqual((result["status"], result["route"], result["closed"]), (200, "api", True))
                self.assertEqual(int(result["length"]), result["upload_bytes"])
                self.assertIsNone(result["transfer"])
                self.assertGreater(result["prompt_tokens"], 50000)
                check_answer(result["response"], stream)
                # Even one retained request buffer exceeds this allowance.
                self.assertLess(result["live_bytes"], len(chat(4096, stream)))

    def test_fallback_and_passthrough_upload_original_bytes(self):
        body = chat(2048, return_token_ids=True)
        for path, route in (("/v1/chat/completions", "fallback"), ("/v1/completions", "")):
            with self.subTest(path=path):
                result = asyncio.run(exchange(self.module, self.gw, body, path=path, measure=True))
                self.assertEqual((result["route"], result["url"]), (route, path))
                self.assertTrue(result["closed"] and result["unchanged"])
                self.assertEqual(int(result["length"]), len(body))
                self.assertIsNone(result["transfer"])
                self.assertLess(result["preheader_bytes"], len(body))
                self.assertLess(result["live_bytes"], len(body))

    def test_rejected_upload_releases_body_before_reading_response(self):
        body = chat(4096)
        for stage in ("headers", "body"):
            with self.subTest(stage=stage):
                result = asyncio.run(exchange(self.module, self.gw, body, path="/v1/completions",
                                              measure=True, reject_at=stage))
                self.assertEqual((result["status"], result["response"]), (413, b"request too large"))
                self.assertLess(result["live_bytes"], len(body))

    async def disconnect(self, phase, *, spec="2.4", path="/v1/chat/completions", closed_writes=False):
        """Stop the client at an exact boundary, even when the upstream sends no more bytes."""
        import httpx

        gone = asyncio.Event()
        owner = asyncio.current_task()
        closing = phase in ("closing", "empty_stream", "empty_nonstream")
        body = chat(1, stream=phase not in ("nonstream", "decode", "empty_nonstream"))
        events = []
        uploaded = False

        async def receive():
            nonlocal uploaded
            if not uploaded:
                uploaded = True
                if phase == "upload":
                    gone.set()
                    return {"type": "http.request", "body": body[:1], "more_body": True}
                return {"type": "http.request", "body": body}
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if closed_writes and gone.is_set():
                events.append("closed write")
                raise BrokenPipeError()
            if message["type"] == "http.response.start":
                events.append(message["status"])
                if phase != "write" and not closing:
                    gone.set()
            elif phase == "write":
                raise BrokenPipeError()

        async def stall(*args, **kwargs):
            gone.set()
            try:
                await asyncio.Future()
            finally:
                events.append("cancelled")

        class Stalled(httpx.AsyncByteStream):
            async def __aiter__(self):
                try:
                    if closing:
                        if phase == "closing":
                            yield b"ok"
                        return
                    if phase == "decode":
                        yield b'data: {"choices":[{"token_ids":[16]}]}\n\n'
                    if phase in ("error", "nonstream", "decode"):
                        gone.set()
                    await asyncio.Future()
                finally:
                    events.append("reader stopped")

            async def aclose(self):
                if closing:
                    import anyio

                    # HTTPX has already set is_closed. Interrupting the pool's
                    # shielded release here would leave the connection active.
                    with anyio.CancelScope(shield=True):
                        gone.set()
                        await asyncio.sleep(0.01)
                events.append("closed")

        class Upstream(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                events.append("sent")
                async for _ in request.stream:
                    pass
                if phase == "headers":
                    await stall()
                if phase == "late":
                    gone.set()  # Disconnect and response headers arrive together.
                if phase == "shutdown":
                    owner.cancel()  # Response arrives just as the ASGI task is cancelled.
                return httpx.Response(503 if phase == "error" else 200, stream=Stalled())

        prepare = stall if phase == "prepare" else self.gw.prepare
        with patch.object(self.gw, "prepare", prepare), patch.object(self.module, "FIRST_EVENT_GRACE_S", 0.0):
            try:
                await serve(self.module, self.gw, body, path, Upstream(), receive, send, spec=spec)
            except asyncio.CancelledError:
                if phase != "shutdown":
                    raise
                events.append("shutdown")
        return events

    def test_disconnect_before_response(self):
        for phase, expected in (("upload", [499]), ("prepare", ["cancelled", 499]),
                                ("headers", ["sent", "cancelled", 499]),
                                ("late", ["sent", "closed", 499]),
                                ("error", ["sent", "reader stopped", "closed", 499]),
                                ("nonstream", ["sent", "reader stopped", "closed", 499]),
                                ("decode", ["sent", "reader stopped", "closed", 499]),
                                ("shutdown", ["sent", "closed", "shutdown"])):
            with self.subTest(phase=phase):
                self.assertEqual(asyncio.run(asyncio.wait_for(self.disconnect(phase), 1)), expected)

    def test_disconnect_during_silent_prefill(self):
        for spec in ("2.3", "2.4"):
            for path in ("/v1/chat/completions", "/v1/completions"):
                with self.subTest(spec=spec, path=path):
                    events = asyncio.run(asyncio.wait_for(self.disconnect("stream", spec=spec, path=path), 1))
                    self.assertEqual(events, ["sent", 200, "reader stopped", "closed"])

    def test_closed_client_refuses_disconnect_status(self):
        for phase, expected in (("upload", ["closed write"]),
                                ("late", ["sent", "closed", "closed write"]),
                                ("nonstream", ["sent", "reader stopped", "closed", "closed write"])):
            with self.subTest(phase=phase):
                events = asyncio.run(asyncio.wait_for(self.disconnect(phase, closed_writes=True), 1))
                self.assertEqual(events, expected)

    def test_disconnect_signaled_only_by_broken_pipe(self):
        events = asyncio.run(asyncio.wait_for(self.disconnect("write"), 1))
        self.assertEqual(events, ["sent", 200, "reader stopped", "closed"])

    def test_disconnect_during_upstream_eof_releases_connection(self):
        for phase in ("closing", "empty_stream", "empty_nonstream"):
            with self.subTest(phase=phase):
                path = "/v1/completions" if phase == "closing" else "/v1/chat/completions"
                events = asyncio.run(asyncio.wait_for(self.disconnect(phase, path=path), 1))
                self.assertIn("reader stopped", events)
                self.assertEqual(events.count("closed"), 1)


async def measure():
    module, gw = gateway()
    for stream in (True, False):
        await exchange(module, gw, chat(1, stream))
        body = chat(8192, stream)
        result = await exchange(module, gw, body, measure=True)
        assert result["status"] == 200 and result["route"] == "api"
        check_answer(result.pop("response"), stream)
        print(json.dumps({"stream": stream, "input_bytes": len(body), **result}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--measure"]:
        asyncio.run(measure())
    else:
        unittest.main()
