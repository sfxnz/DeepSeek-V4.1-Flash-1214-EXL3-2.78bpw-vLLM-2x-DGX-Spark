"""Fence direct vLLM admissions while the TP ranks drain.

The launcher bind-mounts one empty regular file read-only into the head. Each
request keeps a shared lock until ASGI finishes, including body reads, streaming
and disconnect cleanup. stop.sh writes a permanent marker and waits for an
exclusive lock on the same inode. A loopback challenge on the existing /load
probe asks the pinned engine to finish queued batches and fence both GPUs.
"""
from __future__ import annotations

import asyncio
import errno
import fcntl
from functools import wraps
import hmac
import os
import re
import stat
import sys


def _check_serve_args(args, host, port):
    """Check e23's final namespace, including YAML and abbreviated flags."""
    # stop.sh uses the first --port in the actual Docker argv. The drain
    # middleware and scheduler gauges must share that HTTP listener.
    if (args.host != host or args.port != port or args.uds or args.ssl_keyfile
            or args.ssl_certfile or args.headless or args.grpc
            or (args.api_server_count is not None and args.api_server_count < 1)
            or args.data_parallel_multi_port_external_lb):
        raise ValueError("The launch needs the original HTTP listener for readiness and graceful drain")
    if "launch_drain.DrainGate" not in args.middleware:
        raise ValueError("The launch needs its admission middleware for graceful drain")
    if args.disable_log_stats is not False or args.enable_server_load_tracking is not True:
        raise ValueError("Graceful drain requires server load tracking and scheduler metrics")


def install_serve_guard():
    """Check launch invariants after CLI parsing, before engine construction.

    Hook for vLLM contributors' ServeSubcommand.validate, Apache-2.0.
    https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/entrypoints/cli/serve.py
    """
    from vllm.entrypoints.cli.serve import ServeSubcommand

    validate = ServeSubcommand.validate
    if getattr(validate, "_dsv41_drain", False):
        return "already installed"

    @wraps(validate)
    def checked(self, args):
        result = validate(self, args)
        # The launcher supplies these flags before EXTRA_ARGS. Keep their
        # values independent of vLLM's later argument and config expansion.
        argv = sys.argv[1:]
        try:
            host = argv[argv.index("--host") + 1]
            port = int(argv[argv.index("--port") + 1])
        except (IndexError, ValueError):
            raise ValueError("The launch has no explicit HTTP address for graceful drain") from None
        _check_serve_args(args, host, port)
        print("dsv41: drain guard verified HTTP listener, admission middleware, load tracking and scheduler stats",
              flush=True)
        return result

    checked._dsv41_drain = True
    ServeSubcommand.validate = checked
    return "checking effective serve arguments before engine startup"


class DrainGate:
    """Pure ASGI middleware. Never block the event loop on an exclusive lock."""

    admission_file = "/run/dsv41-admission"
    probes = frozenset({"/health", "/load", "/metrics", "/metrics/"})

    def __init__(self, app):
        self.app = app
        marker = os.stat(self.admission_file, follow_symlinks=False)
        if not stat.S_ISREG(marker.st_mode):
            raise RuntimeError("Missing launch admission file")

        self._inode = marker.st_dev, marker.st_ino
        self._fence = None

    def _owner(self, nonce):
        """Match a fresh stop challenge on the original, exclusively locked inode."""
        if re.fullmatch(rb"[0-9a-f]{32}", nonce) is None:
            return False
        expected = b"draining\nbarrier:" + nonce + b"\n"
        try:
            fd = os.open(self.admission_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                marker = os.fstat(fd)
                if (marker.st_dev, marker.st_ino) != self._inode:
                    return False
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        return hmac.compare_digest(os.pread(fd, len(expected) + 1, 0), expected)
                # If a shared lock succeeded, the owner does not hold LOCK_EX.
                return False
            finally:
                os.close(fd)
        except OSError:
            return False

    @staticmethod
    async def _pause(engine):
        # On vLLM 179dd0fa9 EngineCoreProc waits for has_work(), including its
        # async batch queue, then calls synchronize_device on every TP worker.
        # A paused state by itself does not establish that the RPC completed.
        try:
            await engine.pause_generation(mode="wait", clear_cache=False)
            return await engine.is_paused() is True
        except Exception:
            return False

    async def _drain(self, scope, send, tokens):
        client = scope.get("client")
        if not client or client[0] != "127.0.0.1" or len(tokens) != 1 or not self._owner(tokens[0]):
            status, body = 403, b"Denied"
        else:
            status, body = 503, b"Device drain incomplete"
            app = scope.get("app")
            engine = getattr(getattr(app, "state", None), "engine_client", None)
            if engine is not None:
                # Keep a single in-flight request across client cancellations.
                # Retry performs a new full fence once the prior call completed.
                if self._fence is None or self._fence[1].done():
                    self._fence = engine, asyncio.create_task(self._pause(engine))
                owner, task = self._fence
                if (owner is engine and await asyncio.shield(task)
                        and app.state.engine_client is engine and self._owner(tokens[0])):
                    status, body = 200, b"dsv41-drained:" + tokens[0]
        await send({
            "type": "http.response.start", "status": status,
            "headers": [(b"content-type", b"text/plain"), (b"cache-control", b"no-store")],
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind == "http" and scope["method"] == "GET" and scope["path"] == "/load":
            tokens = [v for k, v in scope.get("headers", ()) if k.lower() == b"x-dsv41-drain"]
            if tokens:
                await self._drain(scope, send, tokens)
                return
        if kind not in ("http", "websocket") or (
            kind == "http" and scope["method"] in ("GET", "HEAD") and scope["path"] in self.probes
        ):
            await self.app(scope, receive, send)
            return

        fd = None
        try:
            try:
                fd = os.open(self.admission_file, os.O_RDONLY | os.O_NOFOLLOW)
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                admit = os.fstat(fd).st_size == 0
            except OSError:
                admit = False
            if admit:
                await self.app(scope, receive, send)
                return
        finally:
            if fd is not None:
                os.close(fd)

        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1013})
            return
        await send({
            "type": "http.response.start",
            "status": 503,
            "headers": [(b"content-type", b"application/json"), (b"retry-after", b"1")],
        })
        await send({
            "type": "http.response.body",
            "body": b'{"error":{"message":"Server draining","type":"server_error"}}',
        })
