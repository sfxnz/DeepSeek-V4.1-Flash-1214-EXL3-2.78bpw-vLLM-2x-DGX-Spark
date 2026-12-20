"""Fence direct vLLM admissions while the TP ranks drain.

The launcher bind-mounts one empty regular file read-only into the head. Each
request keeps a shared lock until ASGI finishes, including body reads, streaming
and disconnect cleanup. stop.sh writes a permanent marker and waits for an
exclusive lock on the same inode. No control route or mutable GPU state.
"""
from __future__ import annotations

import fcntl
import os
import stat


class DrainGate:
    """Pure ASGI middleware. Never block the event loop on an exclusive lock."""

    admission_file = "/run/dsv41-admission"
    probes = frozenset({"/health", "/load", "/metrics", "/metrics/"})

    def __init__(self, app):
        self.app = app
        if not stat.S_ISREG(os.stat(self.admission_file, follow_symlinks=False).st_mode):
            raise RuntimeError("Missing launch admission file")

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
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
