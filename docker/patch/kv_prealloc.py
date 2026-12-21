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

Env: DSV41_KV_PREALLOC_BYTES (default 0, disabled). The planner checks
the backing size against the launcher pin even with preallocation off.
"""

from __future__ import annotations

from functools import wraps
import math
import os

ENV_BYTES = "DSV41_KV_PREALLOC_BYTES"
ENV_PACED_ZERO = "DSV41_KV_PACED_ZERO"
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


def install_budget_guard(kvu, pin: int) -> str:
    """Check the e23 allocation before EngineCore sends plans to workers.

    vLLM 179dd0fa9 can replace available_memory when num_gpu_blocks_override
    is set, including via --config. The allocator uses one shared backing
    per worker, so all descriptors name the same size.
    """
    original = kvu.get_kv_cache_configs

    @wraps(original)
    def checked(vllm_config, kv_cache_specs, available_memory):
        if pin <= 0 or vllm_config.cache_config.kv_cache_memory_bytes != pin:
            raise RuntimeError("effective vLLM KV budget differs from KV_CACHE_MEMORY")
        limits = tuple(min(pin, n) for n in available_memory)
        plans = original(vllm_config, kv_cache_specs, available_memory)
        pre = enabled()
        for rank, (plan, limit) in enumerate(zip(plans, limits, strict=True)):
            sizes = {t.size for t in plan.kv_cache_tensors}
            if len(sizes) != 1:
                raise RuntimeError(f"rank {rank} expected a single KV backing size")
            size = sizes.pop()
            if not 0 < size <= limit:
                raise RuntimeError(f"rank {rank} KV backing {size} exceeds or conflicts with {limit} bytes")
            if pre and not (size <= pre <= min(limit, size + MAX_SLACK)):
                raise RuntimeError(f"rank {rank} KV preallocation cannot be reused within its byte budget")
        return plans

    kvu.get_kv_cache_configs = checked
    return "checking per-worker KV backing sizes"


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


def _check_reservation(worker, nbytes: int, pin: int) -> None:
    """Apply the same IPC allowance as e23 before allocating the early buffer."""
    from vllm.multimodal.gpu_ipc_memory import reserve_mm_ipc_gpu_memory

    if worker.cache_config.kv_cache_memory_bytes != pin:
        raise RuntimeError("effective vLLM KV budget differs from KV_CACHE_MEMORY")
    remaining = reserve_mm_ipc_gpu_memory(
        pin, worker.model_config.multimodal_config,
        getattr(worker.parallel_config, "_api_process_count", 1),
    )
    if nbytes > remaining:
        raise RuntimeError("early KV preallocation exceeds the post-IPC worker budget")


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
            if "KV_CACHE_MEMORY" in os.environ:
                _check_reservation(self, nbytes, int(os.environ["KV_CACHE_MEMORY"]))
            try:
                device = getattr(self, "device", None)
                if device is None:
                    device = torch.device("cuda", torch.cuda.current_device())
                # Use the original allocator: the interceptor is not installed yet.
                buf = torch.zeros(nbytes, dtype=torch.int8, device=device)
                _STATE["buf"] = buf
                _STATE["bytes"] = nbytes
                _STATE["allocated"] = True
                print(f"{LOG_ARMED} ({nbytes} B at {device})", flush=True)
            except Exception as exc:
                print(f"{LOG_DISABLED} allocation ({exc!r})", flush=True)
                _STATE["allocated"] = True
        try:
            out = orig_load(self, *args, **kwargs)
        finally:
            if _STATE.get("buf") is not None:
                _wrap_zeros()
                _STATE["armed"] = True
        return out

    Worker.load_model = load_model
    _STATE["installed"] = True


def _install_paced_zero() -> str:
    """Pace large int8 CUDA torch.zeros inside Worker.initialize_from_config.

    Allocating 3-6 GiB via one torch.zeros faults physical UMA pages at >10 GiB/s,
    which can trigger dgxgb10-memory-watchdog's rate*horizon projection even with
    >4 GiB free. Zeroing in 256 MiB slices keeps peak fault rate <= 1.3 GiB/s.
    """
    import time
    import torch
    from vllm.v1.worker import gpu_worker as gw

    Worker = getattr(gw, "Worker", None)
    if Worker is None or not hasattr(Worker, "initialize_from_config"):
        return "off"
    orig_init = Worker.initialize_from_config
    if getattr(orig_init, "_dsv41_kv_paced_zero", False):
        return "already installed"

    step_bytes = 256 * 1024 * 1024
    min_bytes = 512 * 1024 * 1024

    @wraps(orig_init)
    def initialize_from_config(self, *args, **kwargs):
        orig_zeros = torch.zeros

        def paced_zeros(*z_args, **z_kwargs):
            size = z_kwargs.get("size", z_args[0] if z_args else None)
            dtype = z_kwargs.get("dtype")
            device = z_kwargs.get("device")
            numel = _numel(size)
            if dtype is torch.int8 and _is_cuda(device) and numel >= min_bytes:
                buf = torch.empty(size, dtype=dtype, device=device)
                flat = buf.view(-1)
                for off in range(0, numel, step_bytes):
                    end = min(off + step_bytes, numel)
                    flat[off:end].zero_()
                    torch.cuda.synchronize()
                    if end < numel:
                        time.sleep(0.20)
                print(
                    f"dsv41: kv paced zero done ({numel} B in {(numel + step_bytes - 1) // step_bytes} slices)",
                    flush=True,
                )
                return buf
            return orig_zeros(*z_args, **z_kwargs)

        torch.zeros = paced_zeros
        try:
            return orig_init(self, *args, **kwargs)
        finally:
            torch.zeros = orig_zeros

    initialize_from_config._dsv41_kv_paced_zero = True
    Worker.initialize_from_config = initialize_from_config
    return "paced-zero armed"


def install() -> str:
    if enabled():
        _wrap_worker()
        if not _STATE["installed"]:
            return "off"
        return "armed"
    if (os.environ.get(ENV_PACED_ZERO, "0") or "0").strip() == "1":
        return _install_paced_zero()
    return "off"
