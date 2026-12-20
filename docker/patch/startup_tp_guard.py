# SPDX-License-Identifier: MIT
"""Keep failed startup cancellable on the isolated TP1 headless worker.

Pinned vLLM 179dd0fa9, Apache-2.0, https://github.com/vllm-project/vllm.
WorkerProc runs in pid 1 and raises SystemExit on SIGTERM. GPUModelRunner
synchronizes before GroupCoordinator destroys communicators. If rank zero
vanishes mid-profile, an unmatched eager NCCL operation can block that
synchronization indefinitely. Yield to Python while waiting for the exact
enqueue stream and let the existing eager communicator clean up first.

Only a pinned-KV profile is eligible. No new signal handler, GPU timeout,
cross-rank RPC, steady-state wrapper or captured-graph synchronization.
"""
from __future__ import annotations

import functools
import os
import threading
import time

LOG_ENGAGED = (
    "dsv41: startup TP1 guard active for pinned KV profile",
    "dsv41: startup TP1 guard restored, checked ",
)
LOG_DISARMED = "dsv41: startup TP1 guard restored, checked 0 eager operations"
ENV = "DSV41_STARTUP_TP_GUARD"
# These TP calls each enqueue a complete operation on the chosen stream.
# Never insert waits between point-to-point operations or inside a group.
COLLECTIVES = frozenset({"all_reduce", "all_gather", "reduce_scatter", "broadcast", "reduce"})


def report(text):
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        # Closed supervisor output must never prevent cleanup.
        pass


def eligible(runner):
    pc = runner.parallel_config
    return (
        threading.current_thread() is threading.main_thread()
        and pc.node_rank_within_dp == 1 and pc.local_world_size == 1
        and pc.nnodes_within_dp == 2 and pc.tensor_parallel_size == 2
        and pc.world_size == 2 and pc.data_parallel_size == 1
        and bool(runner.cache_config.kv_cache_memory_bytes)
        and runner.cudagraph_manager is None
    )


class _ProfileTP:
    """Temporary proxy for the TP device communicator's graph/eager router."""

    def __init__(self, router, current_stream):
        self.router = router
        self.current_stream = current_stream
        self.cancelled = None
        self.group_depth = 0
        self.calls = 0

    def group_start(self):
        result = self.router.group_start()
        self.group_depth += 1
        return result

    def group_end(self):
        result = self.router.group_end()
        self.group_depth -= 1
        return result

    def __getattr__(self, name):
        if name not in COLLECTIVES:
            return getattr(self.router, name)

        def call(*args, **kwargs):
            if self.cancelled is not None:
                raise self.cancelled
            # Let the recipe's validated router decide which communicator
            # owns the operation, preserving stream and capture selection.
            selected = self.router._pick(name, args, kwargs)
            op = getattr(selected, name)
            if selected is not self.router._eager or self.group_depth:
                return op(*args, **kwargs)
            stream = kwargs.get("stream")
            index = self.router._positions[name]
            if stream is None and index < len(args):
                stream = args[index]
            if stream is None:
                stream = self.current_stream()
            self.calls += 1
            try:
                value = op(*args, **kwargs)
                # PyNccl enqueues on this stream asynchronously. Blocking in
                # cudaStreamSynchronize here would starve Python's SIGTERM.
                while not stream.query():
                    time.sleep(0.0005)
                return value
            except SystemExit as exc:
                self.cancelled = exc
                # Only the local eager twin. vLLM's destroy() is idempotent,
                # owns device binding and its own bounded abort thread.
                report(f"dsv41: startup TP1 {name} interrupted, closing eager twin")
                try:
                    selected.destroy()
                except Exception as error:
                    report(f"dsv41: eager twin cleanup raised {type(error).__name__}")
                raise

        return call


def guarded_profile(device_comm, current_stream, profile, *args, **kwargs):
    original = device_comm.pynccl_comm
    proxy = _ProfileTP(original, current_stream)
    try:
        device_comm.pynccl_comm = proxy
        return profile(*args, **kwargs)
    finally:
        device_comm.pynccl_comm = original
        # Some custom-op boundaries translate SystemExit into RuntimeError.
        # WorkerProc handles SystemExit outside its ordinary RPC error path.
        if proxy.cancelled is not None:
            raise proxy.cancelled
        if proxy.calls:
            report(f"dsv41: startup TP1 guard restored, checked {proxy.calls} eager operations")
        else:
            report(f"{LOG_DISARMED}")


def install():
    if any(os.getenv(key) != "1" for key in (ENV, "DSV41_HEADLESS_INPROC", "DSV41_NCCL_EAGER_TWIN")):
        return "off"
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    stock = GPUModelRunner.profile_run
    if getattr(stock, "_dsv41_tp_guard", False):
        return "already armed"

    @functools.wraps(stock)
    def profile_run(self, *args, **kwargs):
        if not eligible(self):
            return stock(self, *args, **kwargs)
        from nccl_eager_twin import GraphEagerRouter
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.utils.torch_utils import current_stream

        tp = get_tp_group()
        comm = tp.device_communicator
        router = getattr(comm, "pynccl_comm", None)
        if (
            tp.rank_in_group != 1 or tp.world_size != 2
            or not isinstance(router, GraphEagerRouter)
            or router._eager is None or router._eager.disabled
            or not COLLECTIVES.issubset(router._positions)
        ):
            raise RuntimeError("startup TP guard requires an active TP1 eager twin")
        report("dsv41: startup TP1 guard active for pinned KV profile")
        return guarded_profile(comm, current_stream, stock, self, *args, **kwargs)

    profile_run._dsv41_tp_guard = True
    GPUModelRunner.profile_run = profile_run
    return "armed"
