"""Limit the rate of UMA consumption during EXL3 pool construction.

The two Sparks share DRAM between Linux and CUDA. A rapid burst of empty
expert pools precedes checkpoint I/O. Leave time for page reclaim as the
available budget shrinks, without changing allocation size or model layout.
"""
import functools
import os
import time

GIB = 1 << 30
# GB10 host watchdog thresholds. The safety margin below SOFT_BYTES is
# available for rate calculations only. Never budget it for a new allocation.
SOFT_BYTES = int(float(os.environ.get("DSV41_UMA_SOFT_GIB", "4.0") or "4.0") * GIB)
HARD_BYTES = 2 * GIB
PROJECTION_S = 0.5
LOG_ENGAGED = "dsv41: UMA EXL3 pool metering active"
LOG_DISARMED = "dsv41: UMA allocation pacing failed"


def available_bytes():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("missing Linux MemAvailable")


def _require_headroom(available):
    if available <= SOFT_BYTES:
        raise MemoryError(
            f"{LOG_DISARMED} (MemAvailable={available} B, soft threshold={SOFT_BYTES} B)"
        )


def delay(available, consumed, elapsed):
    """Return remaining seconds after charging actual construction time."""
    _require_headroom(available)
    # Aim for two projection periods of runway above the soft threshold.
    # Near it, dividing by a few remaining KiB could sleep for days. Even
    # at the soft threshold, the watchdog's projected draw at the minimum
    # pacing rate below uses only half the gap to the hard threshold.
    runway_bytes = max(available - SOFT_BYTES, SOFT_BYTES - HARD_BYTES)
    return max(0.0, 2 * PROJECTION_S * consumed / runway_bytes - elapsed)


def install():
    if os.environ.get("DSV41_UMA_POOL_PACING", "0") != "1":
        return
    import torch
    from vllm_exl3.exl3 import Exl3MoEMethod

    original = Exl3MoEMethod.create_weights
    if getattr(original, "_dsv41_pacing", False):
        return

    Exl3MoEMethod.create_weights = _paced(
        original, torch.cuda.memory_allocated, report_target=True
    )


def _paced(original, allocation_counter=None, *, report_target=False):
    reported = False

    @functools.wraps(original)
    def paced(*args, **kwargs):
        nonlocal reported
        before = available_bytes()
        _require_headroom(before)
        # A simultaneous cache release can make MemAvailable increase
        # while the CUDA allocator acquires another full layer.
        allocated = allocation_counter() if allocation_counter is not None else 0
        start = time.monotonic()
        result = original(*args, **kwargs)
        after = available_bytes()
        used = before - after
        if allocation_counter is not None:
            used = max(used, allocation_counter() - allocated)
        while (wait := delay(after, used, time.monotonic() - start)):
            interval = min(wait, PROJECTION_S)
            print(f"dsv41: UMA allocation pacing {interval:.3f}s available={after/GIB:.2f} GiB", flush=True)
            time.sleep(interval)
            # Reclaim can shorten the wait. Abort before the next constructor
            # if unrelated allocations consumed the remaining headroom.
            after = available_bytes()
        if report_target and not reported:
            print(f"{LOG_ENGAGED} (CUDA and Linux)", flush=True)
            reported = True
        return result

    paced._dsv41_pacing = True
    return paced


def install_draft():
    """Pace DSpark separately. Its three MXFP4 blocks bypass EXL3."""
    if os.environ.get("DSV41_UMA_POOL_PACING", "0") != "1":
        return "off"
    import torch
    import vllm.models.deepseek_v4_1.nvidia.dspark as draft

    if getattr(draft, "_dsv41_pacing", False):
        return "already installed"
    # Only replace the three constructors bound in the pinned DSpark module.
    # The target's classes, allocator and distributed process are untouched.
    for name in ("VocabParallelEmbedding", "DeepseekV4DecoderLayer", "ParallelLMHead"):
        setattr(draft, name, _paced(getattr(draft, name), torch.cuda.memory_allocated))
    draft._dsv41_pacing = True
    return "armed"
