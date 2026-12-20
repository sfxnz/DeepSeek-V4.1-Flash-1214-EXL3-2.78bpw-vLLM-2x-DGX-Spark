# SPDX-License-Identifier: MIT
"""CPU-only IPC check. Pass a pinned source tree's vllm/ directory.

Uses the original vLLM 179dd0fa9 (Apache-2.0) socket loops, async request
methods, shutdown state machine, sentinel monitor and message tracking.
Only the model, scheduler and transport payloads are simulated.
"""
from __future__ import annotations

import ast
import asyncio
from collections import deque
from contextlib import ExitStack, contextmanager
from enum import Enum
import hashlib
import logging
from multiprocessing import connection
from pathlib import Path
import queue
import signal
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
from typing import Any, cast
import unittest

import msgspec
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import api_inproc as inline  # noqa: E402

SOURCE_HASH = {
    "core": "ef709a037077f48db65d381305a0427c25749bd5dc7997f3dec5b5539f1f0dc4",
    "core_client": "f9a721c21088ea2f38d74139c78bab2eb6b535b561724ea2cd06ba30497f283a",
    "utils": "d09f86b107b3c63b62f40a6590036be5b711778ea997fc5a6af6de94fdd2ccd3",
}


def pinned(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASH[path.stem]:
        raise ValueError(f"Expected unmodified vLLM 179dd0fa9 source for {path.name}")
    return ast.parse(data).body


logger = logging.getLogger(__name__)
FT_UTILITY_METHOD = "ft"
EngineCoreOutputs = NS
RequestStatus = NS(FINISHED_ABORTED="aborted")
EngineShutdownState = Enum("Shutdown", "RUNNING REQUESTED SHUTTING_DOWN")
EngineCoreRequestType = Enum("Kind", dict(ADD=b"a", ABORT=b"b", UTILITY=b"u",
                                         WAKEUP=b"w", EXECUTOR_FAILED=b"x"))
CoreEngineState = Enum("State", "NEW CONNECTED READY")
STARTUP_POLL_PERIOD_MS = 500
HANDSHAKE_TIMEOUT_MINS = 1
IDENTITY = b"\0\0"


class EngineCoreRequest(msgspec.Struct):
    request_id: str
    mm: bytes = b""
    client_index: int = 0


class Addresses(msgspec.Struct):
    inputs: list[str]
    outputs: list[str]
    coordinator_input: None = None
    coordinator_output: None = None
    frontend_stats_publish_address: None = None


class EngineHandshakeMetadata(msgspec.Struct):
    addresses: Addresses
    parallel_config: dict


def TensorIpcReceiver(shared):
    return shared


class Config(NS):
    def __post_init__(self):
        self.configured = True


def load(cls, root, module, *names):
    path = root / "v1" / "engine" / (module + ".py")
    node = next(n for n in pinned(path)
                if isinstance(n, ast.ClassDef) and n.name == cls.__name__)
    for name in names:
        fn = next(n for n in node.body if getattr(n, "name", None) == name)
        fn.decorator_list = [d for d in fn.decorator_list
                             if getattr(d, "id", None) == "staticmethod"]
        local = {}
        exec(compile(ast.Module([fn], []), str(path), "exec"), globals(), local)
        setattr(cls, name, local[name])


def load_core(root):
    global EngineCoreProc
    path = root / "v1" / "engine" / "core.py"
    node = next(n for n in pinned(path)
                if isinstance(n, ast.ClassDef) and n.name == "EngineCoreProc")
    wanted = {"__init__", "_perform_handshake", "_perform_handshakes", "startup_handshake",
              "_init_data_parallel", "process_input_sockets", "process_output_sockets",
              "_send_msg_tracking_payload", "run_busy_loop", "_handle_shutdown", "_send_engine_dead"}
    node.body = [n for n in node.body if getattr(n, "name", None) in wanted]
    assert len(node.body) == len(wanted)
    node.bases = [ast.Name(id="CoreSimulation", ctx=ast.Load())]
    for fn in node.body:
        fn.decorator_list = [d for d in fn.decorator_list
                             if getattr(d, "id", None) in ("staticmethod", "contextmanager")]
    exec(compile(ast.fix_missing_locations(ast.Module([node], [])), str(path), "exec"), globals())
    core.EngineCoreProc = EngineCoreProc
    path = path.with_name("utils.py")
    fn = next(n for n in pinned(path)
              if getattr(n, "name", None) == "wait_for_engine_startup")
    exec(compile(ast.Module([fn], []), str(path), "exec"), globals())


class MsgpackDecoder:
    def __init__(self, typ=Any, **kwargs):
        self.typ = typ

    def decode(self, frames):
        return msgspec.msgpack.decode(bytes(frames[0]), type=self.typ)


class MsgpackEncoder:
    def encode_into(self, obj, target):
        target[:] = msgspec.msgpack.encode(vars(obj))
        return [target]


def make_zmq_socket(ctx, path, kind, *, identity=None, bind=False, linger=0):
    assert not bind
    socket = ctx.socket(kind)
    if identity is not None:
        socket.identity = identity
    socket.linger = linger
    socket.connect(path)
    return socket


class Parallel(NS):
    def reconfigure_for_independent_dp_rank(self):
        self.independent = True


class CoreSimulation:
    ENGINE_CORE_DEAD = b"ENGINE_CORE_DEAD"

    def __init__(self, vllm_config, *args):
        self.aborts_queue = queue.Queue()
        self.vllm_config = vllm_config
        self.model_executor = NS(shutdown=self.tensor_ipc_receiver.shutdown.set)
        self.scheduler = self
        if self.tensor_ipc_receiver.bad:
            raise RuntimeError("simulated boot failure")

    def _make_ready_response(self):
        return {"ready": True}

    def preprocess_add_request(self, request):
        return request

    def get_num_unfinished_requests(self):
        return self.tensor_ipc_receiver.active

    def finish_requests(self, requests, reason):
        shared = self.tensor_ipc_receiver
        shared.aborted_at_exit += shared.active
        shared.active = 0
        return []

    def _send_abort_outputs(self, aborted):
        pass

    def has_work(self):
        return self.get_num_unfinished_requests() > 0

    def _maybe_publish_request_counts(self):
        pass

    def _process_engine_step(self):
        if self.shutdown_state == EngineShutdownState.SHUTTING_DOWN:
            self.tensor_ipc_receiver.active = 0

    def _process_input_queue(self):
        if self.shutdown_state == EngineShutdownState.SHUTTING_DOWN:
            return
        kind, body = self.input_queue.get(timeout=3)
        if kind == EngineCoreRequestType.WAKEUP:
            return
        if kind == EngineCoreRequestType.EXECUTOR_FAILED:
            raise RuntimeError("simulated failure")
        if kind == EngineCoreRequestType.ADD:
            self.tensor_ipc_receiver.active += 1
        if kind == EngineCoreRequestType.ABORT:
            self.tensor_ipc_receiver.active -= 1
            assert self.aborts_queue.get_nowait() == body
        self.output_queue.put_nowait((0, NS(kind=kind.value, body=body)))

    def shutdown(self):
        self.model_executor.shutdown()


class CoreEngineProcManager:
    pass


class AsyncMPClient:
    def __init__(self, inbound):
        self.inbound = inbound
        self.client_index = 0
        self.resources = NS(engine_dead=False)
        self.started = False

    async def _send_input(self, kind, body):
        self.inbound.send_multipart([IDENTITY, kind.value, msgspec.msgpack.encode(body)])

    def _ensure_output_queue_task(self):
        self.started = True


core = NS(EngineShutdownState=EngineShutdownState, envs=NS(VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=5),
          EngineCoreRequestType=EngineCoreRequestType, maybe_register_config_serialize_by_value=lambda: None)


def get_mp_context():
    raise ValueError("stock constructor")


class InlineTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        base = self.stack.enter_context(tempfile.TemporaryDirectory(dir="."))
        self.address = [f"ipc://./{Path(base).name}/{name}" for name in ("in", "out", "startup")]
        ctx = self.stack.enter_context(zmq.Context())
        self.inbound = self.stack.enter_context(ctx.socket(zmq.ROUTER))
        self.outbound = self.stack.enter_context(ctx.socket(zmq.PULL))
        self.handshake = self.stack.enter_context(ctx.socket(zmq.ROUTER))
        for sock, path in zip((self.inbound, self.outbound, self.handshake), self.address):
            sock.linger = 0
            sock.bind(path)
        self.client = AsyncMPClient(self.inbound)
        self.shared = NS(active=0, aborted_at_exit=0, shutdown=threading.Event())
        self.cfg = Config(parallel_config=Parallel(
            node_rank_within_dp=0, nnodes_within_dp=2, tensor_parallel_size=2,
            world_size=2, local_world_size=1, data_parallel_size=1,
            _api_process_count=1, _api_process_rank=0,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            data_parallel_hybrid_lb=False, data_parallel_external_lb=False, enable_fault_tolerance=False,
            pipeline_parallel_size=1, data_parallel_size_local=1),
            speculative_config=NS(method="dspark"), device_config=NS(device=NS(type="cuda")),
            shutdown_timeout=0)
        self.handlers = [signal.getsignal(x) for x in (signal.SIGINT, signal.SIGTERM)]

    def start(self, address=None):
        self.shared.bad = address == "bad"
        self.manager = CoreEngineProcManager(1, 0, 0, self.cfg, True, self.address[2],
                                             object, False, tensor_queue=self.shared)
        self.addCleanup(self.manager.shutdown)
        self.proc = self.manager.processes[0]
        self.monitor = threading.Thread(target=self.manager.monitor_engine_liveness, daemon=True)
        self.monitor.start()
        if address == "interrupted":
            self.assertTrue(self.handshake.poll(3000))
            return
        engine = NS(local=True, state=CoreEngineState.NEW, identity=IDENTITY)
        launch = NS(addresses=Addresses([self.address[0]], [self.address[1]]),
                    engine_manager=self.manager, coordinator=None, watched_frontend_processes=[])
        args = (self.handshake, [engine], self.cfg.parallel_config, False, NS(), launch)
        if self.shared.bad:
            with self.assertRaisesRegex(RuntimeError, "Engine core initialization failed"):
                wait_for_engine_startup(*args)
            return
        wait_for_engine_startup(*args)
        self.assertEqual(engine.state, CoreEngineState.READY)
        self.assertTrue(self.inbound.poll(3000))
        identity, ready = self.inbound.recv_multipart()
        self.assertEqual(identity, IDENTITY)
        self.assertEqual(msgspec.msgpack.decode(ready), {"ready": True})
        self.assertFalse(hasattr(self.cfg.parallel_config, "independent"))
        self.assertFalse(connection.wait(self.manager.sentinels(), timeout=0))

    def recv(self, raw=False):
        self.assertTrue(self.outbound.poll(3000))
        data = self.outbound.recv()
        return data if raw else NS(**msgspec.msgpack.decode(data))

    def verify_exit(self, error=False, had_executor=True):
        self.monitor.join(4)
        self.assertFalse(self.monitor.is_alive())
        self.assertEqual(self.manager.finished_procs(), {"EngineCore": int(error)})
        self.assertEqual(self.manager.failed_proc_name, "EngineCore" if error else None)
        self.assertEqual(self.shared.shutdown.is_set(), had_executor)
        self.assertTrue(connection.wait(self.manager.sentinels(), timeout=0))
        for proc in (self.proc, self.proc.input_thread, self.proc.output_thread):
            if proc:
                self.assertFalse(proc.is_alive())
        self.assertEqual(self.handlers, [signal.getsignal(x) for x in (signal.SIGINT, signal.SIGTERM)])

    def test_live_cancel_and_resume(self):
        self.start()
        for i in range(24):
            request = EngineCoreRequest(str(i), mm=bytes([i]) * 10)
            asyncio.run(self.client.add_request_async(request))
            asyncio.run(self.client.abort_requests_async([str(i)]))
            add, abort = self.recv(), self.recv()
            self.assertEqual((add.engine_index, add.kind, EngineCoreRequest(**add.body)), (0, b"a", request))
            self.assertEqual((abort.kind, abort.body), (b"b", [str(i)]))
        self.assertTrue(self.client.started)
        self.assertEqual(self.shared.active, 0)
        asyncio.run(self.client._send_input(EngineCoreRequestType.UTILITY, (0, 42, "ping", [])))
        self.assertEqual(self.recv().body, [0, 42, "ping", []])
        self.manager.shutdown(timeout=0)
        self.manager.shutdown()
        self.verify_exit()

    def test_clean_abort(self):
        self.start()
        asyncio.run(self.client.add_request_async(EngineCoreRequest("live")))
        self.recv()
        self.manager.shutdown(timeout=0)
        self.verify_exit()
        self.assertEqual(self.shared.aborted_at_exit, 1)

    def test_clean_drain(self):
        self.cfg.shutdown_timeout = 5
        self.start()
        asyncio.run(self.client.add_request_async(EngineCoreRequest("live")))
        self.recv()
        self.manager.shutdown(timeout=1)
        self.verify_exit()
        self.assertEqual((self.shared.aborted_at_exit, self.shared.active), (0, 0))

    def test_boot_failure(self):
        with self.assertLogs("api_inproc", "ERROR"):
            self.start("bad")
            self.verify_exit(error=True)

    def test_interrupted_handshake(self):
        self.start("interrupted")
        self.manager.shutdown(timeout=0)
        self.verify_exit(had_executor=False)

    def test_runtime_failure(self):
        self.start()
        with self.assertLogs("api_inproc", "ERROR"):
            asyncio.run(self.client._send_input(EngineCoreRequestType.EXECUTOR_FAILED, None))
            self.assertEqual(self.recv(raw=True), EngineCoreProc.ENGINE_CORE_DEAD)
            self.verify_exit(error=True)

    def test_stock_fallback(self):
        self.cfg.parallel_config.tensor_parallel_size = 1
        with self.assertRaisesRegex(ValueError, "stock constructor"):
            self.start()


if __name__ == "__main__":
    tree = Path(sys.argv.pop(1))
    load_core(tree)
    load(CoreEngineProcManager, tree, "utils", "__init__", "monitor_engine_liveness",
         "shutdown", "finished_procs", "sentinels")
    load(AsyncMPClient, tree, "core_client", "add_request_async", "abort_requests_async")
    if inline._patch(CoreEngineProcManager, lambda cls: core) != "armed":
        raise RuntimeError("Inline core patch did not arm")
    if inline._patch(CoreEngineProcManager, lambda cls: core) != "already installed":
        raise RuntimeError("Repeated installation changed the manager")
    unittest.main()
