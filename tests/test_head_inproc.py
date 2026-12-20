"""CPU-only tests of the opt-in rank-zero thread and vLLM IPC contract."""
from __future__ import annotations

import multiprocessing.connection
import queue
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import head_inproc as hi  # noqa: E402


def arguments():
    config = Obj(
        parallel_config=Obj(
            node_rank_within_dp=0, local_world_size=1, nnodes_within_dp=2,
            tensor_parallel_size=2, world_size=2, data_parallel_size=1,
            pipeline_parallel_size=1, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, assigned_physical_gpu_ids=None,
        ),
        device_config=Obj(device=Obj(type="cuda")),
        speculative_config=Obj(method="dspark"),
    )
    return dict(
        vllm_config=config, rank=0, local_rank=0, distributed_init_method="local",
        input_shm_handle="broadcast", shared_worker_lock=object(), is_driver_worker=True,
    )


def endpoint(address, reader, **attrs):
    return Obj(
        _spin_condition=Obj(is_reader=reader),
        _is_local_reader=reader, _is_writer=not reader,
        handle=Obj(local_notify_addr=address, local_reader_ranks=[0]),
        **attrs,
    )


def fake_module(*, fail_init=False, async_output=True, fail_copy=False):
    events = []
    stopped = threading.Event()
    serving = threading.Event()
    error = threading.Event()

    class Worker:
        READY_STR = "READY"

        @staticmethod
        def make_worker_process(
            vllm_config, local_rank, rank, distributed_init_method,
            input_shm_handle, shared_worker_lock, is_driver_worker, inherited_fds=None,
        ):
            return "spawned"

        def __init__(self, *, vllm_config, shared_worker_lock, **kwargs):
            if fail_init:
                raise ValueError("load failed")
            events.append(shared_worker_lock)
            vllm_config.parallel_config.world_size = 0
            self.setup_proc_title_and_log_prefix(False)
            self.worker = Obj(device="cuda:0")
            self.rpc_broadcast_mq = endpoint(
                "requests", True,
                wait_until_ready=lambda: events.append("input"),
                shutdown=stopped.set,
            )
            self.worker_response_mq = endpoint(
                "responses", False,
                wait_until_ready=lambda: events.append("output"),
                export_handle=lambda: "local",
            )
            self.peer_response_handles = ["peer"]
            self.use_async_scheduling = async_output
            if async_output:
                self.async_output_queue = queue.Queue()
                self.async_output_copy_thread = threading.Thread(target=self.async_output_busy_loop, daemon=True)
                self.async_output_copy_thread.start()

        def enqueue_output(self, output):
            if fail_copy:
                raise ValueError("copy failed")
            events.append(output)

        def worker_busy_loop(self):
            if async_output:
                self.async_output_queue.put(None)
                self.async_output_queue.put("last result")
            serving.set()
            if not stopped.wait(5):
                raise TimeoutError
            if error.is_set():
                raise ValueError("model failed")
            raise RuntimeError("cancelled")

        def shutdown(self):
            events.append("shutdown")

    class Executor:
        _ensure_worker_termination = staticmethod(Mock())

        def _post_init_executor(self):
            return "stock post-init"

    return Obj(
        WorkerProc=Worker, MultiprocExecutor=Executor, set_worker_net_device=Mock(),
        current_platform=Obj(set_device=Mock()), model_parallel_is_initialized=Mock(return_value=False),
        UnreadyWorkerProcHandle=lambda proc, rank, ready, death: Obj(proc=proc, ready_pipe=ready),
        envs=Obj(VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=3), serving=serving,
        events=events, stopped=stopped, error=error,
    )


class HeadWorkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(hi.mp, "current_process", return_value=Obj(name="EngineCore")))

    def start(self, mpe, args):
        self.assertEqual(hi._patch(mpe), "armed")
        self.assertEqual(hi._patch(mpe), "already armed")
        h = mpe.WorkerProc.make_worker_process(**args)
        self.addCleanup(h.proc.sentinel.close)
        self.addCleanup(h.ready_pipe.close)
        self.addCleanup(mpe.MultiprocExecutor._ensure_worker_termination, [h.proc])
        self.assertTrue(h.ready_pipe.poll(3))
        return h

    def test_disabled_no_import(self):
        self.assertEqual(hi.install({}), "off")
        self.assertFalse(hi.enabled({hi.ENV: "0"}))
        self.assertTrue(hi.enabled({hi.ENV: "1"}))

    def test_only_inline_core_can_own_a_worker_in_the_api_process(self):
        self.enterContext(patch.object(hi.mp, "current_process", return_value=Obj(name="MainProcess")))
        self.enterContext(patch.dict(hi.os.environ, {"DSV41_API_INPROC": "1"}))
        m = fake_module()
        hi._patch(m)
        self.assertEqual(m.WorkerProc.make_worker_process(**arguments()), "spawned")
        with patch.object(threading.current_thread(), "_dsv41_inline_core", True, create=True), \
                patch.object(threading.current_thread(), "_dsv41_inline_worker", None, create=True):
            with self.assertRaisesRegex(RuntimeError, "requires rank-zero"):
                m.WorkerProc.make_worker_process(**{**arguments(), "inherited_fds": []})
            h = m.WorkerProc.make_worker_process(**arguments())
            self.addCleanup(h.proc.sentinel.close)
            self.addCleanup(h.ready_pipe.close)
            self.addCleanup(m.MultiprocExecutor._ensure_worker_termination, [h.proc])
            self.assertIs(threading.current_thread()._dsv41_inline_worker, h.proc)
            self.assertTrue(h.ready_pipe.poll(3))
            self.assertEqual(h.ready_pipe.recv()["status"], "READY")

    def test_unsupported_execution_preserves_stock_behavior(self):
        m = fake_module()
        old_stop = m.MultiprocExecutor._ensure_worker_termination
        hi._patch(m)
        for field, value in (
            ("node_rank_within_dp", 1), ("world_size", 3), ("numa_bind", True),
            ("enable_expert_parallel", True), ("local_world_size", 2),
            ("enable_fault_tolerance", True), ("tensor_parallel_size", 1),
        ):
            args = arguments()
            setattr(args["vllm_config"].parallel_config, field, value)
            self.assertEqual(m.WorkerProc.make_worker_process(**args), "spawned")
        for field, value in (("rank", 1), ("input_shm_handle", None), ("inherited_fds", [7]), ("inherited_fds", [])):
            self.assertEqual(m.WorkerProc.make_worker_process(**{**arguments(), field: value}), "spawned")
        with patch.dict(hi.os.environ, {"VLLM_USE_SPINLOOP_EXT": "1"}):
            self.assertEqual(m.WorkerProc.make_worker_process(**arguments()), "spawned")
        with patch.object(hi.mp, "current_process", return_value=Obj(name="MainProcess")):
            self.assertEqual(m.WorkerProc.make_worker_process(**arguments()), "spawned")
        other = m.MultiprocExecutor()
        self.assertEqual(other._post_init_executor(), "stock post-init")
        other.workers = [Obj()]
        self.assertEqual(other._post_init_executor(), "stock post-init")
        m.MultiprocExecutor._ensure_worker_termination(["ordinary worker"])
        old_stop.assert_called_once_with(["ordinary worker"])

    def test_refuse_an_existing_group_or_incompatible_factory(self):
        m = fake_module()
        m.WorkerProc.make_worker_process = lambda **kw: None
        with self.assertRaisesRegex(RuntimeError, "signature"):
            hi._patch(m)
        m = fake_module()
        hi._patch(m)
        m.model_parallel_is_initialized.return_value = True
        with self.assertRaisesRegex(RuntimeError, "live distributed"):
            m.WorkerProc.make_worker_process(**arguments())

    def test_ready_channel_config_isolation_drain_and_sentinel(self):
        for is_async in (True, False):
            m = fake_module(async_output=is_async)
            args = arguments()
            h = self.start(m, args)
            self.assertEqual(h.ready_pipe.recv(), {
                "status": "READY", "handle": "local", "peer_response_handles": ["peer"],
            })
            self.assertTrue(m.serving.wait(3))
            self.assertEqual(args["vllm_config"].parallel_config.world_size, 2)
            self.assertEqual(m.events[:3], [args["shared_worker_lock"], "input", "output"])
            self.assertFalse(multiprocessing.connection.wait([h.proc.sentinel], timeout=0))
            m.MultiprocExecutor._ensure_worker_termination([h.proc])
            self.assertFalse(h.proc.is_alive())
            self.assertEqual(h.proc.exitcode, 0)
            self.assertEqual(multiprocessing.connection.wait([h.proc.sentinel], timeout=1), [h.proc.sentinel])
            self.assertEqual(m.events[3:], [None, "last result", "shutdown"] if is_async else ["shutdown"])
            if is_async:
                m.current_platform.set_device.assert_called_once_with("cuda:0")

    def test_init_failure_closes_ready_pipe_without_a_false_ready(self):
        m = fake_module(fail_init=True)
        with self.assertLogs("head_inproc", level="ERROR"):
            h = self.start(m, arguments())
            with self.assertRaises(EOFError):
                h.ready_pipe.recv()
            h.proc.join(timeout=3)
        self.assertEqual(h.proc.exitcode, 1)
        self.assertTrue(h.proc.sentinel.poll())
        self.assertNotIn("shutdown", m.events)

    def test_queue_init_failure_drains_copy_before_releasing_model(self):
        # Upstream starts the copy thread between load_model and MQ creation.
        # The parent must receive EOF even while the model is being released.
        m = fake_module()
        original_init = m.WorkerProc.__init__
        releasing = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        state = {}

        def fail_queues(worker, **kwargs):
            original_init(worker, **kwargs)
            worker.rpc_broadcast_mq = worker.worker_response_mq = None
            state["copier"] = worker.async_output_copy_thread
            raise RuntimeError("failed to establish worker queues")

        def shutdown(worker):
            state["alive_at_release"] = worker.async_output_copy_thread.is_alive()
            releasing.set()
            release.wait(3)
            m.events.append("shutdown")

        m.WorkerProc.__init__ = fail_queues
        m.WorkerProc.shutdown = shutdown
        with self.assertLogs("head_inproc", level="ERROR") as errors:
            h = self.start(m, arguments())
            try:
                with self.assertRaises(EOFError):
                    h.ready_pipe.recv()
                self.assertTrue(releasing.wait(2))
                self.assertIsNone(h.proc.exitcode)
                self.assertFalse(h.proc.sentinel.poll())
            finally:
                release.set()
            h.proc.join(timeout=3)
        self.assertTrue(any("failed to establish worker queues" in entry for entry in errors.output))
        self.assertFalse(state["alive_at_release"])
        self.assertFalse(state["copier"].is_alive())
        self.assertFalse(h.proc.is_alive())
        self.assertTrue(h.proc.sentinel.poll())
        self.assertTrue(h.proc.ready_writer.closed)
        self.assertEqual(h.proc.exitcode, 1)
        self.assertEqual(h.proc.worker_args, {})
        self.assertEqual(m.events.count("shutdown"), 1)

    def test_stuck_copy_fails_without_releasing_live_cuda_buffers(self):
        m = fake_module()
        worker = hi._worker_class(m)()
        worker.worker = Obj()
        worker.async_output_queue = queue.Queue()
        copier = worker.async_output_copy_thread = Mock()
        copier.is_alive.return_value = True
        with self.assertRaisesRegex(RuntimeError, "async output missed"):
            worker.shutdown()
        self.assertIs(worker.async_output_queue.get_nowait(), hi._OUTPUT_END)
        copier.join.assert_called_once_with(timeout=m.envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS)
        self.assertNotIn("shutdown", m.events)

    def test_runtime_failure_reaches_stock_monitor(self):
        m = fake_module()
        h = self.start(m, arguments())
        self.assertTrue(m.serving.wait(3))
        with self.assertLogs("head_inproc", level="ERROR"):
            m.error.set()
            m.stopped.set()
            self.assertTrue(h.proc.sentinel.poll(3))
        self.assertEqual(h.proc.exitcode, 1)
        self.assertEqual(m.events[-1], "shutdown")

    def test_async_failure_cancels_worker_and_notifies_monitor(self):
        m = fake_module(fail_copy=True)
        with self.assertLogs("head_inproc", level="ERROR") as errors:
            h = self.start(m, arguments())
            self.assertTrue(h.proc.sentinel.poll(3))
        self.assertTrue(any("async output failed" in entry for entry in errors.output))
        self.assertEqual(h.proc.exitcode, 1)
        self.assertEqual(m.events[-1], "shutdown")

    def test_copy_failure_during_cancellation_fails_worker(self):
        m = fake_module()

        def fail_during_stop(_worker, _output):
            if not m.stopped.wait(2):
                raise TimeoutError("worker did not receive stop")
            raise RuntimeError("copy failed after stop")

        m.WorkerProc.enqueue_output = fail_during_stop
        h = self.start(m, arguments())
        self.assertTrue(m.serving.wait(2))
        with self.assertLogs("head_inproc", "ERROR") as errors:
            m.MultiprocExecutor._ensure_worker_termination([h.proc])
        self.assertTrue(any("copy failed after stop" in line for line in errors.output))
        self.assertEqual(h.proc.exitcode, 1)
        self.assertEqual(m.events[-1], "shutdown")

    def test_inline_copy_outlives_grace_and_releases_model_after_completion(self):
        m = fake_module()
        m.envs.VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS = 0
        worker = hi._worker_class(m)()
        worker._inline_owner = True
        worker.worker = Obj()
        worker.async_output_queue = queue.Queue()
        copier = worker.async_output_copy_thread = Mock()
        copier.is_alive.side_effect = [True, True]
        copier.join.side_effect = lambda **kw: m.events.append("grace" if kw else "copy done")
        with self.assertLogs("head_inproc", "ERROR"):
            worker.shutdown()
        self.assertTrue(worker.output_failed.is_set())
        self.assertEqual(m.events, ["grace", "copy done", "shutdown"])

    def test_wakes_both_directions_and_leaves_remote_queue_untouched(self):
        m = fake_module()
        h = self.start(m, arguments())
        engine = m.MultiprocExecutor()
        engine.workers = [h]
        engine.rpc_broadcast_mq = endpoint("requests", False)
        remote = Obj(_spin_condition=None)
        engine.response_mqs = [endpoint("responses", True), remote]
        self.assertEqual(engine._post_init_executor(), "stock post-init")
        engine.rpc_broadcast_mq._spin_condition.notify()
        self.assertTrue(h.proc.requests._event.is_set())
        self.assertFalse(h.proc.responses._event.is_set())
        h.proc._input._spin_condition.wait(timeout_ms=100)
        self.assertFalse(h.proc.requests._event.is_set())
        engine.response_mqs[0]._spin_condition.cancel()
        self.assertTrue(h.proc.responses._event.is_set())
        self.assertIsNone(remote._spin_condition)

    def test_wakeup_races_cancellation_and_timeout(self):
        local = hi._LocalWakeup()
        writer, reader = endpoint("local", False), endpoint("local", True)
        local.bind(reader, reader=True)
        local.bind(writer, reader=False)
        for notify in (writer._spin_condition.notify, reader._spin_condition.cancel):
            woke = threading.Event()
            def consume():
                reader._spin_condition.wait(timeout_ms=5000)
                woke.set()
            waiter = threading.Thread(target=consume, daemon=True)
            waiter.start()
            notify()
            self.assertTrue(woke.wait(timeout=1))
            waiter.join()
        with patch.object(local._event, "wait") as wait:
            reader._spin_condition.wait(timeout_ms=25)
            wait.assert_called_once_with(0.025)

    def test_invalid_shm_pairs_fail_closed(self):
        local = hi._LocalWakeup()
        local.bind(endpoint("local", True), reader=True)
        for writer in (endpoint("other", False), endpoint("local", True), endpoint(None, False)):
            with self.assertRaisesRegex(RuntimeError, "SHM wakeup"):
                local.bind(writer, reader=False)
        writer = endpoint("local", False)
        writer.handle.local_reader_ranks.append(1)
        with self.assertRaisesRegex(RuntimeError, "SHM wakeup"):
            local.bind(writer, reader=False)


if __name__ == "__main__":
    unittest.main()
