# SPDX-License-Identifier: MIT
"""CPU checks of the optional EngineCore manager. No vLLM import required."""
from __future__ import annotations

import multiprocessing.connection
import os
from pathlib import Path
import queue
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import api_inproc as api  # noqa: E402


class Parallel(NS):
    def reconfigure_for_independent_dp_rank(self):
        self.independent = True


def config():
    return NS(
        parallel_config=Parallel(
            node_rank_within_dp=0, nnodes_within_dp=2, tensor_parallel_size=2,
            world_size=2, local_world_size=1, data_parallel_size=1,
            pipeline_parallel_size=1, data_parallel_size_local=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            _api_process_count=1, _api_process_rank=0,
        ),
        device_config=NS(device=NS(type="cuda")),
        speculative_config=NS(method="dspark"), shutdown_timeout=0,
    )


def manager_type():
    class Manager:
        def __init__(self, local_engine_count, start_index, local_start_index,
                     vllm_config, local_client, handshake_address, executor_class,
                     log_stats, client_handshake_address=None, tensor_queue=None):
            self.stock = (vllm_config, tensor_queue)

        def shutdown(self, timeout=None):
            self.stock_timeout = timeout

    return Manager


class Engine:
    def __init__(self, *, vllm_config, tensor_queue, **kwargs):
        self.shutdown_state = "running"
        self.input_queue = queue.Queue()
        self.vllm_config = vllm_config
        self.shared = tensor_queue

    def run_busy_loop(self):
        self.shared.started.set()
        if self.input_queue.get(timeout=3) != ("wakeup", None) or self.shutdown_state != "requested":
            raise RuntimeError("Invalid shutdown")
        self.shutdown_state = "draining"
        raise SystemExit

    def has_work(self):
        return False

    def _send_engine_dead(self):
        self.shared.failed.set()

    def shutdown(self):
        self.shared.cleaning.set()
        if not self.shared.release.wait(3):
            raise TimeoutError("Test did not release executor")


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"VLLM_USE_SPINLOOP_EXT": "0"}))
        self.core = NS(
            maybe_register_config_serialize_by_value=Mock(),
            EngineCoreRequestType=NS(WAKEUP="wakeup"),
            EngineShutdownState=NS(RUNNING="running", REQUESTED="requested",
                                   SHUTTING_DOWN="draining"),
            envs=NS(VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=2),
        )
        self.shared = NS(started=threading.Event(), failed=threading.Event(),
                         cleaning=threading.Event(), release=threading.Event())
        self.load = Mock(return_value=self.core)
        self.manager = manager_type()
        self.assertEqual(api._patch(self.manager, self.load), "armed")
        self.assertEqual(api._patch(self.manager, self.load), "already installed")
        self.cfg = config()

    def build(self):
        return self.manager(1, 0, 0, self.cfg, True, "socket", object, True,
                            tensor_queue=self.shared)

    def launch(self):
        self.enterContext(patch.object(api, "_engine_class", return_value=Engine))
        manager = self.build()
        proc, = manager.processes
        self.addCleanup(proc._read_exit.close)
        self.addCleanup(proc.join, 3)
        self.addCleanup(manager.shutdown)
        self.addCleanup(self.shared.release.set)
        self.assertTrue(self.shared.started.wait(2))
        self.assertFalse(proc.daemon)
        return manager, proc

    def test_flag_off_and_conflict_checks(self):
        with patch.dict(os.environ, {api.ENV: "0"}):
            self.assertEqual(api.install(), "off")
        for head, zygote in (("1", "1"), ("0", "0")):
            with patch.dict(os.environ, {api.ENV: "1", "DSV41_HEAD_INPROC": head,
                                         "DSV41_STARTUP_ZYGOTE": zygote}):
                with self.assertRaisesRegex(RuntimeError, "requires"):
                    api.install()

    def test_manager_signature_drift_is_loud(self):
        manager = manager_type()
        manager.__init__ = lambda self, model: None
        with self.assertRaisesRegex(RuntimeError, "signature"):
            api._patch(manager, self.load)

    def test_unsupported_or_unarmed_preserves_stock_manager(self):
        for key, value in (
            ("_api_process_count", 2), ("_api_process_rank", -1),
            ("world_size", 1), ("node_rank_within_dp", 1), ("enable_fault_tolerance", True),
            ("enable_expert_parallel", True), ("decode_context_parallel_size", 2),
        ):
            self.cfg = config()
            setattr(self.cfg.parallel_config, key, value)
            self.assertEqual(self.build().stock, (self.cfg, self.shared))
        self.assertFalse(self.load.called)
        self.cfg = config()
        self.load.return_value = None
        manager = self.build()
        self.assertEqual(manager.stock, (self.cfg, self.shared))
        manager.shutdown(timeout=11)
        self.assertEqual(manager.stock_timeout, 11)

    def test_native_shutdown_is_idempotent_and_preserves_tensor_queue(self):
        manager, proc = self.launch()
        self.assertIs(proc.engine.shared, self.shared)
        self.assertTrue(proc.engine.vllm_config.parallel_config.independent)
        self.assertFalse(hasattr(self.cfg.parallel_config, "independent"))
        self.assertFalse(multiprocessing.connection.wait([proc.sentinel], timeout=0))
        self.shared.release.set()
        manager.shutdown(timeout=0)
        manager.shutdown()
        self.assertFalse(proc.is_alive())
        self.assertEqual(proc.exitcode, 0)
        self.assertTrue(multiprocessing.connection.wait([proc.sentinel], timeout=0))
        self.assertFalse(self.shared.failed.is_set())
        self.assertFalse(manager._finalizer.alive)

    def test_worker_ready_race_respects_both_cancellation_channels(self):
        class MQ:
            shutting_down = False

            def wait_until_ready(self):
                self.local_socket.recv()
                self.local_socket.send(b"READY")

        api._patch_readiness(MQ)
        for stop in ("_dsv41_api_stop", "_stop_requested"):
            owner = NS(_dsv41_api_stop=threading.Event(), _stop_requested=threading.Event())
            mq = MQ()
            mq.local_socket = Mock()

            def ready_and_cancel(timeout):
                getattr(owner, stop).set()
                return True

            mq.local_socket.poll.side_effect = ready_and_cancel
            with self.subTest(stop=stop), patch.object(api.threading, "current_thread", return_value=owner):
                with self.assertRaisesRegex(RuntimeError, "cancelled"):
                    mq.wait_until_ready()
                self.assertTrue(owner._stop_requested.is_set())
                mq.local_socket.recv.assert_not_called()
                mq.local_socket.send.assert_not_called()

    def test_missing_tp_subscriber_does_not_strand_core_shutdown(self):
        waiting = threading.Event()
        release = threading.Event()

        class MQ:
            shutting_down = False

            def wait_until_ready(self):
                self.remote_socket.recv()
                self.remote_socket.send(b"READY")

        api._patch_readiness(MQ)
        api._patch_readiness(MQ)
        queue = MQ()
        # Stock callers must never have their socket polled by this hook.
        queue.remote_socket = Mock()
        queue.wait_until_ready()
        queue.remote_socket.poll.assert_not_called()
        queue.remote_socket.send.assert_called_once_with(b"READY")

        def poll(timeout):
            waiting.set()
            return release.wait(timeout / 1000)

        queue.remote_socket = Mock()
        queue.remote_socket.poll.side_effect = poll

        class MissingPeer(Engine):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                queue.wait_until_ready()

        with patch.object(api, "_engine_class", return_value=MissingPeer):
            manager = self.build()
            proc, = manager.processes
            self.addCleanup(proc._read_exit.close)
            self.addCleanup(manager.shutdown)
            self.addCleanup(release.set)
            self.assertTrue(waiting.wait(2))
            manager.shutdown()
            self.assertFalse(proc.is_alive())
            self.assertEqual(proc.exitcode, 0)
            self.assertFalse(self.shared.started.is_set())
            queue.remote_socket.send.assert_not_called()

    def test_late_teardown_returns_without_killing_the_worker(self):
        self.core.envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS = 0
        manager, proc = self.launch()
        with self.assertLogs("api_inproc", "ERROR") as captured:
            manager.shutdown(timeout=0)
        self.assertIn("shutdown exceeded", captured.output[-1])
        self.assertTrue(self.shared.cleaning.wait(2))
        self.assertTrue(proc.is_alive())
        self.assertIsNone(proc.exitcode)
        self.shared.release.set()
        proc.join(2)
        self.assertEqual(proc.exitcode, 0)

    def test_constructor_failure_cleans_up_the_initialized_resources(self):
        for late in (True, False):
            resources = NS(model_executor=Mock(), shutdown=Mock())
            if late:
                resources.structured_output_manager = Mock()
                resources.scheduler = Mock()

            def factory(_core, owner):
                def fail(**kwargs):
                    owner.partial = resources
                    raise RuntimeError("startup failure")
                return fail

            with self.subTest(late=late), patch.object(api, "_engine_class", factory), \
                    self.assertLogs("api_inproc", "ERROR"):
                manager = self.build()
                proc, = manager.processes
                self.addCleanup(proc._read_exit.close)
                self.addCleanup(manager.shutdown)
                proc.join(2)
            self.assertFalse(proc.is_alive())
            self.assertEqual(proc.exitcode, 1)
            self.assertEqual(resources.shutdown.call_count, int(late))
            self.assertEqual(resources.model_executor.shutdown.call_count, int(not late))

    def test_failed_worker_already_joined_is_not_a_clean_stop(self):
        manager, proc = self.launch()
        worker = NS(is_alive=lambda: False, request_stop=Mock(), join=Mock(), exitcode=1)
        proc._dsv41_inline_worker = worker
        self.shared.release.set()
        manager.shutdown()
        worker.request_stop.assert_not_called()
        worker.join.assert_not_called()
        self.assertEqual(proc.exitcode, 1)

    def test_io_failure_while_draining_reaches_exit_status(self):
        manager, proc = self.launch()
        self.core.EngineCoreRequestType.EXECUTOR_FAILED = "executor_failed"
        close = proc._close_io

        def close_with_failure():
            try:
                raise OSError("output failed during drain")
            except OSError:
                proc.io_failed(proc.engine)
            close()

        proc._close_io = close_with_failure
        self.shared.release.set()
        with self.assertLogs("api_inproc", "ERROR"):
            manager.shutdown()
        self.assertTrue(proc.failed.is_set())
        self.assertEqual(proc.exitcode, 1)

    def test_partial_worker_teardown_is_owned_until_exit(self):
        manager, proc = self.launch()
        worker = NS(is_alive=lambda: True, request_stop=Mock(), join=Mock(), exitcode=0)
        proc._dsv41_inline_worker = worker
        self.shared.release.set()
        manager.shutdown()
        self.assertEqual(proc.exitcode, 0)
        worker.request_stop.assert_called_once_with()
        worker.join.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
