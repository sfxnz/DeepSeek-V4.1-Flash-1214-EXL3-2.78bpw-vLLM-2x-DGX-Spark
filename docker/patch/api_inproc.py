# SPDX-License-Identifier: MIT
"""Opt-in EngineCoreProc thread in the single API server on two Sparks.

Targets vllm-project/vllm 179dd0fa9 (Apache-2.0), v1/engine/{core,utils}.py.
The pinned AsyncMPClient needs EngineCoreProc's ZMQ protocol for request
cancellation, scheduler utilities, multi-modal tensors and streamed outputs.
Keep both endpoints and the native liveness monitor. Replace only process
startup and signal-based shutdown on a supported head. The ASGI main thread
retains signal handlers and its process title. No process-wide ZMQ patch.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import inspect
import logging
import multiprocessing as mp
import os
import pickle
import threading
import time
from types import FunctionType
import weakref

ENV = "DSV41_API_INPROC"
LOG = "dsv41: API in-process EngineCore"
LOG_ENGAGED = "dsv41: API in-process EngineCore engaged"
LOG_DISARMED = "dsv41: API in-process EngineCore DISABLED"
_END = object()
_LOG = logging.getLogger(__name__)


class _EndIO(BaseException):
    """Normal return from an otherwise process-lifetime socket loop."""


class _StartupCancelled(Exception):
    """The client exited before replying to HELLO."""


class _StartupSocket:
    def __init__(self, socket, requested):
        self.send = socket.send
        self.recv = socket.recv
        self._poll = socket.poll
        self._requested = requested

    def poll(self, timeout):
        # Only used during startup. An interrupted API can otherwise wait
        # minutes for a reply from its own already closed ROUTER socket.
        end = time.monotonic() + timeout / 1000
        while not self._requested.is_set():
            remaining = end - time.monotonic()
            if remaining <= 0:
                return 0
            events = self._poll(timeout=min(100, max(1, round(remaining * 1000))))
            if events:
                return events
        raise _StartupCancelled


class _ReadySocket:
    """Interrupt only the blocking reads in the TP startup handshake."""

    def __init__(self, socket, check):
        self.socket, self.check = socket, check

    def recv(self):
        while True:
            self.check()
            if self.socket.poll(timeout=100):
                self.check()
                return self.socket.recv()

    def send(self, data):
        self.check()
        return self.socket.send(data)


def _patch_readiness(queue_type):
    # vLLM 179dd0fa9 shm_broadcast.MessageQueue.shutdown wakes the ring
    # reader but cannot interrupt an earlier XPUB/SUB subscription recv.
    # Preserve native READY ordering and leave runtime RPCs untouched.
    wait = queue_type.wait_until_ready
    if getattr(wait, "_dsv41_ready", False):
        return

    @wraps(wait)
    def wait_until_ready(mq):
        owner = threading.current_thread()
        core = isinstance(owner, _CoreThread)
        cancel = owner.requested if core else getattr(owner, "_dsv41_api_stop", None)
        if cancel is None:
            return wait(mq)

        def check():
            if core and cancel.is_set():
                raise _StartupCancelled
            if not core and (cancel.is_set() or owner._stop_requested.is_set()):
                owner._stop_requested.set()
                raise RuntimeError("cancelled")
            if mq.shutting_down:
                raise RuntimeError("TP queue closed before READY")

        class View:
            def __getattr__(self, name):
                attr = getattr(mq, name)
                if name in ("local_socket", "remote_socket") and attr is not None:
                    return _ReadySocket(attr, check)
                return attr

        return wait(View())

    wait_until_ready._dsv41_ready = True
    queue_type.wait_until_ready = wait_until_ready


def _socket_loop(method, owner, *, reading):
    # The stock input socket loop parks in poll() until its process exits.
    # Add a stop descriptor to this one loop's poller. All message handling
    # stays in the upstream function, including both abort queues.
    names = set(method.__code__.co_names)
    if not {"zmq", "Context", "make_zmq_socket"} <= names:
        raise RuntimeError("Unsupported EngineCore socket loop")
    if reading and not {"Poller", "poll"} <= names:
        raise RuntimeError("Unsupported EngineCore input poller")
    zmq = method.__globals__["zmq"]

    class LocalContext(zmq.Context):
        def __exit__(self, *args):
            # Upstream's ExitStack closes after the context. These sockets
            # all belong to this one thread. Close them here explicitly,
            # preserving the native output linger and dropping only a
            # never-delivered startup handshake on input teardown.
            self.destroy(linger=0 if reading else None)

    class LocalPoller(zmq.Poller):
        def __init__(self):
            super().__init__()
            self.register(owner._read_stop.fileno(), zmq.POLLIN)

        def poll(self, *args, **kwargs):
            events = super().poll(*args, **kwargs)
            if owner.closing.is_set():
                raise _EndIO
            return events

    class LocalZmq:
        Poller = LocalPoller
        Context = LocalContext

        def __getattr__(self, name):
            return getattr(zmq, name)

    namespace = dict(method.__globals__, zmq=LocalZmq())
    local = FunctionType(
        method.__code__, namespace, method.__name__, method.__defaults__, method.__closure__,
    )
    local.__kwdefaults__ = method.__kwdefaults__
    return local


def _engine_class(core, owner):
    base = core.EngineCoreProc
    receive = _socket_loop(base.process_input_sockets, owner, reading=True)
    send = _socket_loop(base.process_output_sockets, owner, reading=False)

    class LocalCore(base):
        def __init__(self, *args, **kwargs):
            owner.partial = self
            super().__init__(*args, **kwargs)

        @contextmanager
        def _perform_handshake(self, ctx, *args, **kwargs):
            # The local DP=1 head has exactly one handshake. Its context is
            # owned by this thread. Upstream otherwise relies on GC at exit.
            try:
                with super()._perform_handshake(ctx, *args, **kwargs) as addresses:
                    yield addresses
            finally:
                ctx.destroy()

        @staticmethod
        def startup_handshake(socket, *args, **kwargs):
            return base.startup_handshake(_StartupSocket(socket, owner.requested), *args, **kwargs)

        def process_input_sockets(self, *args, **kwargs):
            owner.input_thread = threading.current_thread()
            # A failure starting the output thread may have closed the
            # stop descriptor before this daemon got its first timeslice.
            if owner.closing.is_set():
                return
            try:
                receive(self, *args, **kwargs)
            except _EndIO:
                return
            except BaseException:
                owner.io_failed(self)

        def process_output_sockets(self, *args, **kwargs):
            # A normal shutdown drains the queue and sends no fake DEAD.
            # Fatal errors keep the native _send_engine_dead() path.
            owner.output_thread = threading.current_thread()
            queue = self.output_queue
            get = queue.get

            def next_output(*a, **kw):
                output = get(*a, **kw)
                if output is _END:
                    raise _EndIO
                return output

            queue.get = next_output
            try:
                send(self, *args, **kwargs)
            except _EndIO:
                return
            except BaseException:
                owner.io_failed(self)
            finally:
                del queue.get

    return LocalCore


class _CoreThread(threading.Thread):
    """Expose the name, exit status and pollable fd consumed by vLLM."""

    _dsv41_inline_core = True

    def __init__(self, core, args):
        # A timeout may return control to ASGI while model teardown is
        # finishing. Keep CPython alive until every GPU user is done.
        super().__init__(name="EngineCore", daemon=False)
        self.core = core
        self.args = args
        self._read_exit, self._write_exit = mp.Pipe(duplex=False)
        self._read_stop, self._write_stop = mp.Pipe(duplex=False)
        self.sentinel = self._read_exit.fileno()
        self.exitcode = None
        self.requested = threading.Event()
        self.closing = threading.Event()
        self.failed = threading.Event()
        self.engine = self.partial = None
        self.input_thread = self.output_thread = None
        self._dsv41_inline_worker = None

    def request_stop(self):
        self.requested.set()
        current = self.engine
        if current is not None and current.shutdown_state == self.core.EngineShutdownState.RUNNING:
            current.shutdown_state = self.core.EngineShutdownState.REQUESTED
            current.input_queue.put_nowait((self.core.EngineCoreRequestType.WAKEUP, None))

    def io_failed(self, engine):
        _LOG.exception("%s socket thread failed", LOG)
        self.failed.set()
        engine.input_queue.put_nowait((self.core.EngineCoreRequestType.EXECUTOR_FAILED, None))

    def _close_io(self):
        self.closing.set()
        self._write_stop.send_bytes(b"x")
        if self.output_thread is None:
            self.output_thread = getattr(self.partial, "output_thread", None)
        if self.output_thread and self.output_thread.is_alive():
            self.partial.output_queue.put_nowait(_END)
        for thread in (self.input_thread, self.output_thread):
            if thread is not None and thread.ident is not None:
                thread.join()

    def run(self):
        code = 1
        try:
            config = self.args["vllm_config"].parallel_config
            config.data_parallel_index = 0
            config.reconfigure_for_independent_dp_rank()
            self.engine = _engine_class(self.core, self)(**self.args, engine_index=0)
            if self.requested.is_set():
                self.request_stop()
            print(f"{LOG_ENGAGED} pid={os.getpid()}", flush=True)
            self.engine.run_busy_loop()
            raise RuntimeError("EngineCore busy loop returned unexpectedly")
        except _StartupCancelled:
            code = 0 if self.requested.is_set() and self.engine is None else 1
        except SystemExit as exc:
            if (exc.code in (0, None) and self.requested.is_set() and not self.failed.is_set()
                    and self.engine is not None
                    and not self.engine.has_work()
                    and self.engine.shutdown_state == self.core.EngineShutdownState.SHUTTING_DOWN):
                code = 0
            else:
                _LOG.exception("%s exited unexpectedly", LOG)
        except BaseException:
            _LOG.exception("%s failed", LOG)
            if self.engine is not None:
                self.engine._send_engine_dead()
        finally:
            try:
                self._close_io()
            except BaseException:
                code = 1
                _LOG.exception("%s socket teardown failed", LOG)
            try:
                if self.engine is not None:
                    self.engine.shutdown()
                elif all(getattr(self.partial, field, None) is not None for field in (
                    "model_executor", "structured_output_manager", "scheduler",
                )):
                    # An I/O or READY failure can happen after EngineCore
                    # froze the shared interpreter heap. At this point all
                    # fields used by its native shutdown are available.
                    self.partial.shutdown()
                elif (executor := getattr(self.partial, "model_executor", None)) is not None:
                    executor.shutdown()
            except BaseException:
                code = 1
                _LOG.exception("%s teardown failed", LOG)
            try:
                worker = self._dsv41_inline_worker
                if worker is not None:
                    if worker.is_alive():
                        # A partial executor or a worker shutdown timeout can
                        # leave a daemon worker still touching CUDA buffers.
                        try:
                            worker.request_stop()
                        finally:
                            worker.join()
                    # The executor normally joins the worker before we get
                    # here. Its shutdown may have failed during that join.
                    if worker.exitcode != 0:
                        code = 1
            except BaseException:
                code = 1
                _LOG.exception("%s rank-zero worker teardown failed", LOG)
            finally:
                self.args.clear()
                self.engine = self.partial = None
                self._dsv41_inline_worker = None
                self._read_stop.close()
                self._write_stop.close()
                # An I/O error can arrive while draining the output queue,
                # after the busy loop chose its provisional exit status.
                if self.failed.is_set():
                    code = 1
                self.exitcode = code
                self._write_exit.close()
                print(f"{LOG} stopped exitcode={code}", flush=True)


def _start(manager, core, kwargs):
    core.maybe_register_config_serialize_by_value()
    # Spawn isolates mutable config. The tensor IPC queue, if used, must
    # remain the very same queue as the front-end sender.
    config = pickle.loads(pickle.dumps(kwargs["vllm_config"]))
    kwargs["vllm_config"] = config
    manager._request_shutdown_timeout = config.shutdown_timeout
    proc = _CoreThread(core, kwargs)
    manager.processes = [proc]
    manager.manager_stopped = threading.Event()
    manager.failed_proc_name = None
    manager._dsv41_core_thread = proc
    manager._dsv41_shutdown_lock = threading.Lock()
    manager._dsv41_cleanup_grace = core.envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS
    manager._finalizer = weakref.finalize(manager, proc.request_stop)
    # CPython joins non-daemon threads *before* normal atexit functions.
    # Run the idempotent stop callback first, even on an exceptional exit.
    # After normal teardown the finalizer holds no reference to the core.
    threading._register_atexit(manager._finalizer)
    try:
        proc.start()
    except BaseException:
        manager._finalizer()
        raise


def _eligible(args):
    cfg = args["vllm_config"]
    parallel = cfg.parallel_config
    geometry = {
        "node_rank_within_dp": 0, "nnodes_within_dp": 2, "tensor_parallel_size": 2,
        "world_size": 2, "local_world_size": 1, "data_parallel_size": 1,
        "data_parallel_size_local": 1, "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1, "decode_context_parallel_size": 1,
        "_api_process_count": 1, "_api_process_rank": 0,
    }
    return (
        args["local_engine_count"] == 1
        and args["start_index"] == args["local_start_index"] == 0
        and args["local_client"] and args.get("client_handshake_address") is None
        and all(getattr(parallel, key, None) == value for key, value in geometry.items())
        and not any(getattr(parallel, k, False) for k in (
            "numa_bind", "enable_elastic_ep", "enable_fault_tolerance", "enable_expert_parallel",
            "worker_extension_cls", "use_ray", "enable_eplb",
        ))
        and all(getattr(cfg, k, None) is None for k in (
            "kv_transfer_config", "ec_transfer_config", "weight_transfer_config",
        ))
        and getattr(cfg.speculative_config, "method", None) == "dspark"
        and getattr(cfg.device_config.device, "type", None) == "cuda"
        and os.getenv("VLLM_USE_SPINLOOP_EXT", "0") == "0"
        and callable(getattr(threading, "_register_atexit", None))
        and threading.current_thread() is threading.main_thread()
    )


def _patch(manager_type, load_core):
    initialize = manager_type.__init__
    if getattr(initialize, "_dsv41_inline_core", False):
        return "already installed"
    shutdown = manager_type.shutdown
    signature = inspect.signature(initialize)
    if tuple(signature.parameters) != (
        "self", "local_engine_count", "start_index", "local_start_index",
        "vllm_config", "local_client", "handshake_address", "executor_class",
        "log_stats", "client_handshake_address", "tensor_queue",
    ):
        raise RuntimeError("Unsupported CoreEngineProcManager signature")

    @wraps(initialize)
    def start(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        core = load_core(bound.arguments["executor_class"]) if _eligible(bound.arguments) else None
        if core is None:
            print(f"{LOG_DISARMED} (unsupported configuration or worker startup)", flush=True)
            return initialize(self, *args, **kwargs)
        payload = {key: val for key, val in bound.arguments.items() if key not in (
            "self", "local_engine_count", "start_index", "local_start_index",
        )}
        _start(self, core, payload)

    @wraps(shutdown)
    def stop(self, timeout=None):
        proc = getattr(self, "_dsv41_core_thread", None)
        if proc is None:
            return shutdown(self, timeout=timeout)
        with self._dsv41_shutdown_lock:
            if self.manager_stopped.is_set():
                return
            self.manager_stopped.set()
            self._finalizer()
        if proc is threading.current_thread():
            return
        # Preserve vLLM's request drain/abort policy, then allow its worker
        # cleanup grace. No repeated wait when MPClient closes its resources.
        budget = max(self._request_shutdown_timeout, timeout or 0) + self._dsv41_cleanup_grace
        proc.join(timeout=budget)
        if proc.is_alive():
            _LOG.error(
                "%s shutdown exceeded %ss. Core remains alive until GPU teardown completes.",
                LOG, budget,
            )

    start._dsv41_inline_core = True
    manager_type.__init__ = start
    manager_type.shutdown = stop
    return "armed"


def install():
    if os.environ.get(ENV) != "1":
        return "off"
    if os.environ.get("DSV41_STARTUP_ZYGOTE", "0") != "0" or os.environ.get("DSV41_HEAD_INPROC") != "1":
        raise RuntimeError("API inline core requires zygote off and rank-zero worker threading")
    from vllm.v1.engine.utils import CoreEngineProcManager

    def load_core(executor_class):
        from vllm.v1.engine import core
        from vllm.v1.executor import multiproc_executor as mpe
        if not (
            executor_class is mpe.MultiprocExecutor
            and mpe.get_mp_context().get_start_method() == "spawn"
            and getattr(mpe.WorkerProc.make_worker_process, "_dsv41_head_inproc", False)
        ):
            return None
        _patch_readiness(mpe.MessageQueue)
        return core

    return _patch(CoreEngineProcManager, load_core)
