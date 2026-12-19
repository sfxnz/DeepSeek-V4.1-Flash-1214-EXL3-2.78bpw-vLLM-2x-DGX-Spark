# SPDX-License-Identifier: MIT
"""Pre-reserve the KV backing buffer before weight loading, then reuse it.

Why: vLLM allocates the whole KV backing buffer as one torch.zeros at the end of
engine init.  On a 128 GB GB10 node that late 6 GiB allocation is a sharp drop in
MemAvailable at the exact moment the node is already tight; host memory
watchdogs (sparktuner dgxgb10-memory-watchdog, PSI/rate projection) can treat the
drop as an impending OOM and SIGTERM the worker.  The final footprint is the same
either way.

This patch allocates the same bytes at Worker.load_model entry (when plenty of
memory is free), then makes the KV backing torch.zeros consume that buffer.
The planner's buffer size is <= the --kv-cache-memory budget on this recipe
(measured: 6,442,398,720 B vs 6,442,450,944 B requested), so a slice of the
pre-reserved tensor serves the allocation.  A match is only accepted when the
requested int8 CUDA tensor is within 256 MiB of the reservation and no larger
than it; anything else falls back to a normal allocation.

Env: DSV41_KV_PREALLOC_BYTES (default derived from KV_CACHE_MEMORY in run.sh;
0 disables).  Disabled or unmatched runs keep stock behavior.
"""

from __future__ import annotations

import math
import os

ENV_BYTES = "DSV41_KV_PREALLOC_BYTES"
LOG_ARMED = "dsv41: kv prealloc armed"
LOG_REUSED = "dsv41: kv prealloc reused"
LOG_DISABLED = "dsv41: kv prealloc DISABLED ->"
MAX_SLACK = 256 * 1024 * 1024

_STATE = {
    "installed": False,
    "allocated": False,
    "armed": False,
    "buf": None,
    "orig_zeros": None,
    "driver_installed": False,
    "bytes": 0,
}


def enabled(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get(ENV_BYTES, "") or "").strip()
    if not raw or raw == "0":
        return 0
    try:
        n = int(raw)
    except ValueError:
        return 0
    return n if n > 0 else 0


def _numel(size, dtype=None) -> int:
    import torch

    if size is None:
        return 0
    if isinstance(size, torch.Size):
        return math.prod(size)
    if isinstance(size, (tuple, list)):
        return math.prod(int(x) for x in size)
    return int(size)


def _is_cuda(device) -> bool:
    if device is None:
        return False
    try:
        import torch

        return torch.device(device).type == "cuda"
    except Exception:
        return False


def _wrap_zeros() -> None:
    import torch

    if _STATE["driver_installed"]:
        return
    orig = torch.zeros
    _STATE["orig_zeros"] = orig

    def zeros(*args, **kwargs):
        buf = _STATE.get("buf")
        if buf is not None and _STATE.get("armed"):
            try:
                size = kwargs.get("size", args[0] if args else None)
                dtype = kwargs.get("dtype")
                device = kwargs.get("device")
                numel = _numel(size)
                if (
                    dtype is torch.int8
                    and _is_cuda(device)
                    and 0 < numel <= buf.numel()
                    and numel >= buf.numel() - MAX_SLACK
                ):
                    _STATE["buf"] = None
                    _STATE["armed"] = False
                    out = buf[:numel]
                    print(
                        f"{LOG_REUSED} ({numel} B of {buf.numel()} B at {int(torch.cuda.current_device())})",
                        flush=True,
                    )
                    return out
            except Exception:
                pass
        return orig(*args, **kwargs)

    torch.zeros = zeros
    _STATE["driver_installed"] = True


def _wrap_worker() -> None:
    if _STATE["installed"]:
        return
    try:
        import torch
        from vllm.v1.worker import gpu_worker as gw
    except Exception as exc:
        print(f"{LOG_DISABLED} worker import ({exc!r})", flush=True)
        return
    Worker = getattr(gw, "Worker", None)
    if Worker is None or not hasattr(Worker, "load_model"):
        print(f"{LOG_DISABLED} no Worker.load_model", flush=True)
        return
    orig_load = Worker.load_model

    def load_model(self, *args, **kwargs):
        nbytes = enabled()
        if nbytes and not _STATE["allocated"]:
            try:
                device = getattr(self, "device", None)
                if device is None:
                    device = torch.device("cuda", torch.cuda.current_device())
                # Use the original allocator: the interceptor is not installed yet.
                buf = torch.zeros(nbytes, dtype=torch.int8, device=device)
                _STATE["buf"] = buf
                _STATE["bytes"] = nbytes
                _STATE["allocated"] = True
                _wrap_zeros()
                print(f"{LOG_ARMED} ({nbytes} B at {device})", flush=True)
            except Exception as exc:
                print(f"{LOG_DISABLED} allocation ({exc!r})", flush=True)
                _STATE["allocated"] = True
        try:
            out = orig_load(self, *args, **kwargs)
        finally:
            if _STATE.get("buf") is not None:
                _STATE["armed"] = True
        return out

    Worker.load_model = load_model
    _STATE["installed"] = True


def install() -> str:
    if not enabled():
        return "off"
    _wrap_worker()
    if not _STATE["installed"]:
        return "off"
    return "armed"
