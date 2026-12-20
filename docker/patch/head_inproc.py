# SPDX-License-Identifier: MIT
"""Optional rank-zero WorkerProc in the EngineCore process on two Sparks.

The vLLM RPC transport, scheduler, remote follower and worker model loop stay
intact. Rank zero gets a dedicated thread, its own copied config and the same
READY response and EOF sentinel that MultiprocExecutor already monitors.
Local SHM readers park on events so the waiting interpreter yields the GIL.
The process main thread keeps its signal handlers and process title.
This adapter never forks CUDA or sends process signals on thread exit.

Implements the WorkerProc startup protocol of vllm-project/vllm (Apache-2.0),
revision 179dd0fa9, vllm/v1/executor/multiproc_executor.py. See NOTICE.
"""
from __future__ import annotations

import functools
import inspect
import logging
import multiprocessing as mp
import os
import pickle
import threading

ENV = "DSV41_HEAD_INPROC"
LOG_ENGAGED = "dsv41: head in-process worker engaged"
LOG_DISARMED = "dsv41: head in-process worker DISABLED"
_LOG = logging.getLogger(__name__)
_OUTPUT_END = object()


def enabled(env=None):
    return (os.environ if env is None else env).get(ENV) == "1"


def _eligible(args):
    """The multirank IPC handshake is only valid with one rank on the head."""
    cfg = args["vllm_config"]
    pc = cfg.parallel_config
    geometry = {
        "node_rank_within_dp": 0, "local_world_size": 1,
        "nnodes_within_dp": 2, "world_size": 2, "tensor_parallel_size": 2,
        "data_parallel_size": 1, "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1, "decode_context_parallel_size": 1,
    }
    return (
        args["rank"] == args["local_rank"] == 0
        and args["is_driver_worker"]
        and args["input_shm_handle"] is not None
        and args.get("inherited_fds") is None
        and os.getenv("VLLM_USE_SPINLOOP_EXT", "0") == "0"
        and all(getattr(pc, key, None) == val for key, val in geometry.items())
        and not any(getattr(pc, key, False) for key in (
            "numa_bind", "enable_fault_tolerance", "enable_expert_parallel",
            "enable_elastic_ep", "worker_extension_cls", "use_ray",
        ))
        and getattr(cfg, "kv_transfer_config", None) is None
        and getattr(cfg, "ec_transfer_config", None) is None
        and getattr(cfg.device_config.device, "type", None) == "cuda"
        and getattr(cfg.speculative_config, "method", None) == "dspark"
        and (
            ("EngineCore" in mp.current_process().name
             and threading.current_thread() is threading.main_thread())
            or (os.environ.get("DSV41_API_INPROC") == "1"
                and getattr(threading.current_thread(), "_dsv41_inline_core", False))
        )
    )


class _LocalWakeup:
    """Replace just one local SHM pair's SpinCondition wakeup mechanism.

    The default reader repeatedly calls sched_yield for up to 1 s. Inside
    one interpreter this competes with the model thread for the GIL.
    vLLM publishes ring metadata before notify(), checks it before waiting
    and rechecks on every wake. Events may therefore coalesce writes, and
    clearing a raced notification is safe. Reader shutdown sets the same
    event after publishing its cancellation flag. Remote ZMQ, overflow,
    serialization, memory fences and RPC deadlines remain vLLM's.
    """

    def __init__(self):
        self._event = threading.Event()
        self._address = None

    def wait(self, timeout_ms=None):
        self._event.wait(None if timeout_ms is None else timeout_ms / 1000)
        self._event.clear()

    def bind(self, mq, *, reader):
        spin = mq._spin_condition
        address = mq.handle.local_notify_addr
        if (
            not address or mq.handle.local_reader_ranks != [0]
            or (mq._is_local_reader, mq._is_writer) != (reader, not reader)
            or spin is None or spin.is_reader is not reader
            or self._address not in (None, address)
        ):
            raise RuntimeError("Invalid rank-zero SHM wakeup pair")
        self._address = address
        if reader:
            spin.wait = self.wait
            spin.cancel = self._event.set
        else:
            spin.notify = self._event.set


def _worker_class(mpe):
    class LocalWorker(mpe.WorkerProc):
        @staticmethod
        def setup_proc_title_and_log_prefix(enable_ep):
            # Titles and log decoration are process-wide.
            pass

        def async_output_busy_loop(self):
            # The stock copy thread exits with the worker process. Here it must
            # return before distributed teardown to release the model.
            try:
                if hasattr(self.worker, "device"):
                    mpe.current_platform.set_device(self.worker.device)
                while True:
                    output = self.async_output_queue.get()
                    if output is _OUTPUT_END:
                        return
                    self.enqueue_output(output)
            except BaseException:
                _LOG.exception("rank-zero async output failed")
                self.output_failed.set()
                if getattr(self, "rpc_broadcast_mq", None) is not None:
                    self.rpc_broadcast_mq.shutdown()

        def __init__(self):
            # The stock constructor can fail after starting the output thread
            # but before creating both message queues. Keep a cleanup handle
            # before entering it and supply the fields WorkerProc.shutdown reads.
            self.worker = None
            self.rpc_broadcast_mq = None
            self.worker_response_mq = None
            self.async_output_copy_thread = None
            self.output_failed = threading.Event()

        def initialize(self, **kwargs):
            super().__init__(**kwargs)

        def shutdown(self):
            copier = self.async_output_copy_thread
            if copier is not None and copier.is_alive():
                self.async_output_queue.put(_OUTPUT_END)
                copier.join(timeout=mpe.envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS)
                if copier.is_alive():
                    # The copy loop can still be using the model's CUDA buffers.
                    if not getattr(self, "_inline_owner", False):
                        raise RuntimeError("rank-zero async output missed vLLM shutdown timeout")
                    # The non-daemon API core owns this thread until all GPU
                    # users have stopped. Keep the model alive for a late copy.
                    self.output_failed.set()
                    _LOG.error("rank-zero async output missed vLLM shutdown timeout")
                    copier.join()
            if self.worker is not None:
                super().shutdown()

    return LocalWorker


class _HeadThread(threading.Thread):
    """Expose only the process interface used by vLLM's existing monitor."""

    def __init__(self, mpe, worker_args, ready_writer):
        super().__init__(name="VllmWorker-0", daemon=True)
        self.mpe = mpe
        self._inline_owner = getattr(threading.current_thread(), "_dsv41_inline_core", False)
        self.worker_args = worker_args
        self.ready_writer = ready_writer
        self.sentinel, self._notify_exit = mp.Pipe(duplex=False)
        self.exitcode = None
        self._stop_requested = threading.Event()
        self._input = None
        self.requests = _LocalWakeup()
        self.responses = _LocalWakeup()

    def request_stop(self):
        self._stop_requested.set()
        reader = self._input
        if reader is not None:
            reader.shutdown()

    def run(self):
        worker = None
        code = 1
        try:
            cfg = self.worker_args["vllm_config"]
            ids = cfg.parallel_config.assigned_physical_gpu_ids
            if ids is not None:
                from vllm.platforms.interface import set_assigned_physical_gpu_ids
                set_assigned_physical_gpu_ids(ids)
            self.mpe.set_worker_net_device(0, cfg)
            worker = _worker_class(self.mpe)()
            worker._inline_owner = self._inline_owner
            worker.initialize(**self.worker_args)
            if worker.rpc_broadcast_mq is None or worker.worker_response_mq is None:
                raise RuntimeError("Missing rank-zero message queues")
            self.requests.bind(worker.rpc_broadcast_mq, reader=True)
            self.responses.bind(worker.worker_response_mq, reader=False)
            self._input = worker.rpc_broadcast_mq
            if worker.output_failed.is_set():
                raise RuntimeError("Async output worker failed during startup")
            if self._stop_requested.is_set():
                return

            self.ready_writer.send({
                "status": worker.READY_STR,
                "handle": worker.worker_response_mq.export_handle(),
                "peer_response_handles": worker.peer_response_handles,
            })
            self.ready_writer.close()
            # Match MultiprocExecutor's collective order exactly.
            self._input.wait_until_ready()
            worker.worker_response_mq.wait_until_ready()
            print(f"{LOG_ENGAGED} pid={os.getpid()} rank=0", flush=True)
            worker.worker_busy_loop()
            if not self._stop_requested.is_set():
                raise RuntimeError("rank-zero worker stopped unexpectedly")
            code = 0
        except BaseException as exc:
            if self._stop_requested.is_set() and isinstance(exc, RuntimeError) and str(exc) == "cancelled":
                code = 0
            else:
                _LOG.exception("rank-zero worker failed")
        finally:
            self.ready_writer.close()
            try:
                if worker is not None:
                    worker.shutdown()
                    if worker.output_failed.is_set():
                        code = 1
            except BaseException:
                code = 1
                _LOG.exception("rank-zero worker cleanup failed")
            finally:
                self._input = None
                self.worker_args.clear()
                self.exitcode = code
                self._notify_exit.close()


def _patch(mpe):
    factory = mpe.WorkerProc.make_worker_process
    if getattr(factory, "_dsv41_head_inproc", False):
        return "already armed"
    signature = inspect.signature(factory)
    if tuple(signature.parameters) != (
        "vllm_config", "local_rank", "rank", "distributed_init_method",
        "input_shm_handle", "shared_worker_lock", "is_driver_worker", "inherited_fds",
    ):
        raise RuntimeError("Unsupported WorkerProc.make_worker_process signature")
    terminate = mpe.MultiprocExecutor._ensure_worker_termination
    post_init = mpe.MultiprocExecutor._post_init_executor

    @functools.wraps(post_init)
    def bind_local_mqs(executor):
        # RayExecutorV2 also inherits this hook without local process handles.
        workers = getattr(executor, "workers", ())
        if not isinstance(workers, list) or len(workers) != 1:
            return post_init(executor)
        proc = getattr(workers[0], "proc", None)
        if isinstance(proc, _HeadThread):
            proc.requests.bind(executor.rpc_broadcast_mq, reader=False)
            proc.responses.bind(executor.response_mqs[0], reader=True)
            print("dsv41: rank-zero local SHM event wakeups engaged", flush=True)
        return post_init(executor)

    @functools.wraps(factory)
    def make_worker(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        config = bound.arguments
        owner = threading.current_thread()
        inline = getattr(owner, "_dsv41_inline_core", False)
        if not _eligible(config):
            if inline:
                raise RuntimeError("Inline API requires rank-zero worker threading")
            if config["rank"] == 0:
                print(f"{LOG_DISARMED} (unsupported head configuration)", flush=True)
            return factory(*args, **kwargs)
        if mpe.model_parallel_is_initialized():
            raise RuntimeError("Refusing to reuse a live distributed worker")
        # Like spawn, isolate worker-side changes to rank, model and compilation
        # state. The transport handle and multimodal lock stay shared.
        config["vllm_config"] = pickle.loads(pickle.dumps(config["vllm_config"]))
        config.pop("inherited_fds", None)
        reader, writer = mp.Pipe(duplex=False)
        thread = _HeadThread(mpe, config, writer)
        if inline:
            thread._dsv41_api_stop = getattr(owner, "requested", None)
            owner._dsv41_inline_worker = thread
        handle = mpe.UnreadyWorkerProcHandle(thread, 0, reader, None)
        thread.start()
        return handle

    @functools.wraps(terminate)
    def stop_workers(worker_procs):
        others = []
        for proc in worker_procs:
            if isinstance(proc, _HeadThread):
                proc.request_stop()
                proc.join(timeout=mpe.envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS)
                if proc.is_alive():
                    raise RuntimeError("rank-zero worker missed vLLM shutdown timeout")
            else:
                others.append(proc)
        if others:
            terminate(others)

    make_worker._dsv41_head_inproc = True
    mpe.MultiprocExecutor._post_init_executor = bind_local_mqs
    mpe.MultiprocExecutor._ensure_worker_termination = staticmethod(stop_workers)
    mpe.WorkerProc.make_worker_process = staticmethod(make_worker)
    return "armed"


def install(env=None):
    if not enabled(env):
        return "off"
    from vllm.v1.executor import multiproc_executor
    return _patch(multiproc_executor)
