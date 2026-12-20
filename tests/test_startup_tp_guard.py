# SPDX-License-Identifier: MIT
"""CPU-only fakes for an interrupted rank-one KV profile. No OS signals."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker/patch"))

import nccl_eager_twin as twin
import startup_tp_guard as guard


class Stream:
    def __init__(self, finish_at=1, capture=False, interrupt=False):
        self.finish_at = finish_at
        self.capture = capture
        self.interrupt = interrupt
        self.queries = 0

    def query(self):
        self.queries += 1
        if self.interrupt:
            raise SystemExit(73)
        return self.queries >= self.finish_at


class LocalComm:
    disabled = False

    def __init__(self, logs, label):
        self.logs = logs
        self.label = label
        self.destroy_count = 0

    def destroy(self):
        if not self.disabled:
            self.destroy_count += 1
            self.logs.append(self.label + ".destroy")
            self.disabled = True

    def __getattr__(self, name):
        def call(*args, **kwargs):
            assert not self.disabled
            self.logs.append(self.label + "." + name)
            return args[0] if args else None
        return call


def runner(rank=1):
    return NS(
        parallel_config=NS(node_rank_within_dp=rank, local_world_size=1, nnodes_within_dp=2,
                           tensor_parallel_size=2, world_size=2, data_parallel_size=1),
        cache_config=NS(kv_cache_memory_bytes=1),
        cudagraph_manager=None,
    )


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.logs = []
        self.graph = LocalComm(self.logs, "graph")
        self.eager = LocalComm(self.logs, "eager")
        self.default = Stream()
        self.router = twin.GraphEagerRouter(
            self.graph, self.eager, lambda stream: bool(stream and stream.capture),
            "tp:0", {name: 1 for name in twin.ROUTED}, log=lambda *_: None,
        )
        self.cc = NS(pynccl_comm=self.router)
        self.tp = NS(world_size=2, rank_in_group=1, device_communicator=self.cc)

    def run_profile(self, fn):
        try:
            return guard.guarded_profile(self.cc, lambda: self.default, fn)
        finally:
            self.assertIs(self.cc.pynccl_comm, self.router)

    def test_completion_exact_stream_result_and_restore(self):
        obj = object()
        expected = Stream(finish_at=4)

        def profile():
            comm = self.cc.pynccl_comm
            self.assertIs(comm.all_reduce(obj, expected), obj)
            self.assertIs(comm.all_gather(obj, stream=expected), obj)
            return comm.broadcast(obj)

        with patch.object(guard.time, "sleep") as pause:
            self.assertIs(self.run_profile(profile), obj)
        self.assertEqual(expected.queries, 5)
        self.assertEqual(self.default.queries, 1)
        self.assertEqual(pause.call_count, 3)
        self.assertFalse(self.eager.disabled)
        self.assertFalse(self.graph.disabled)
        # No polling on subsequent traffic.
        self.cc.pynccl_comm.all_reduce(obj)
        self.assertEqual(self.default.queries, 1)

    def test_nontrivial_slow_call_never_triggers_timeout(self):
        slow = Stream(finish_at=3000)
        with patch.object(guard.time, "sleep"):
            self.run_profile(lambda: self.cc.pynccl_comm.all_reduce(1, slow))
        self.assertEqual(slow.queries, 3000)
        self.assertFalse(self.eager.disabled)

    def test_system_exit_releases_pending_eager_before_stock_sync(self):
        waiting = Stream(interrupt=True)
        with self.assertRaises(SystemExit) as exit_info:
            try:
                self.run_profile(lambda: self.cc.pynccl_comm.all_reduce(1, waiting))
            finally:
                self.logs.append("model.synchronize")
                self.assertTrue(self.eager.disabled)
                self.assertFalse(self.graph.disabled)
                self.cc.pynccl_comm.destroy()
        self.assertEqual(exit_info.exception.code, 73)
        self.assertEqual(self.logs, ["eager.all_reduce", "eager.destroy", "model.synchronize", "graph.destroy"])
        self.assertEqual(self.eager.destroy_count, 1)

    def test_signal_cleanup_does_not_need_working_supervisor_logs(self):
        with patch("builtins.print", side_effect=BrokenPipeError), self.assertRaises(SystemExit):
            self.run_profile(lambda: self.cc.pynccl_comm.all_reduce(1, Stream(interrupt=True)))
        self.assertEqual(self.eager.destroy_count, 1)
        self.assertFalse(self.graph.disabled)

    def test_failed_destroy_preserves_exit_and_restores_router(self):
        with patch.object(self.eager, "destroy", side_effect=RuntimeError("abort failed")) as destroy:
            with self.assertRaises(SystemExit) as exit_info:
                self.run_profile(lambda: self.cc.pynccl_comm.all_reduce(1, Stream(interrupt=True)))
            destroy.assert_called_once_with()
        self.assertEqual(exit_info.exception.code, 73)
        self.assertFalse(self.graph.disabled)

    def test_rpc_must_not_swallow_translated_exit(self):
        def translated():
            try:
                self.cc.pynccl_comm.all_gather(1, stream=Stream(interrupt=True))
            except SystemExit as exc:
                raise RuntimeError("custom op translated the signal") from exc
        with self.assertRaises(SystemExit) as exit_info:
            self.run_profile(translated)
        self.assertEqual(exit_info.exception.code, 73)
        self.assertEqual(self.eager.destroy_count, 1)
        self.assertEqual(self.graph.destroy_count, 0)

    def test_capture_and_explicit_group_stay_untouched(self):
        captured = Stream(capture=True, interrupt=True)
        grouped = Stream(interrupt=True)

        def profile():
            comm = self.cc.pynccl_comm
            comm.all_reduce(1, stream=captured)
            comm.group_start()
            comm.send(1, grouped)
            comm.all_gather(1, stream=grouped)
            comm.group_end()
        self.run_profile(profile)
        self.assertEqual(self.logs, ["graph.all_reduce", "graph.group_start", "eager.send",
                                     "eager.all_gather", "graph.group_end"])
        self.assertEqual(captured.queries + grouped.queries, 0)

    def test_independent_profile_error_propagates_without_destroy(self):
        def fail():
            raise RuntimeError("invalid coefficients")
        with self.assertRaisesRegex(RuntimeError, "invalid coefficients"):
            self.run_profile(fail)
        self.assertFalse(self.eager.disabled)
        self.assertFalse(self.graph.disabled)

    def test_only_matching_pre_graph_tp1_pinned_profile_eligible(self):
        self.assertTrue(guard.eligible(runner()))
        self.assertFalse(guard.eligible(runner(0)))
        for obj, field, new in (("parallel_config", "world_size", 4), ("parallel_config", "local_world_size", 2),
                                ("parallel_config", "data_parallel_size", 2),
                                ("cache_config", "kv_cache_memory_bytes", None)):
            r = runner()
            setattr(getattr(r, obj), field, new)
            self.assertFalse(guard.eligible(r))
        r = runner()
        for captured in (False, True):
            r.cudagraph_manager = NS(_graphs_captured=captured)
            self.assertFalse(guard.eligible(r))
        with patch.object(guard.threading, "main_thread", return_value=object()):
            self.assertFalse(guard.eligible(runner()))

    def test_install_flag_gates_idempotence_and_rank_isolation(self):
        class Model:
            def profile_run(model, arg):
                return (arg, self.cc.pynccl_comm is self.router)
        modules = {
            "vllm.v1.worker.gpu.model_runner": NS(GPUModelRunner=Model),
            "vllm.distributed.parallel_state": NS(get_tp_group=lambda: self.tp),
            "vllm.utils.torch_utils": NS(current_stream=lambda: self.default),
        }
        env = {guard.ENV: "1", "DSV41_HEADLESS_INPROC": "1", "DSV41_NCCL_EAGER_TWIN": "1"}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, env):
            for key in env:
                with patch.dict(os.environ, {key: "0"}):
                    self.assertEqual(guard.install(), "off")
            self.assertEqual(guard.install(), "armed")
            self.assertEqual(guard.install(), "already armed")
            self.assertEqual(Model.profile_run(runner(0), 7), (7, True))
            self.assertEqual(Model.profile_run(runner(), 8), (8, False))
            self.assertIs(self.cc.pynccl_comm, self.router)
            self.tp.rank_in_group = 0
            with self.assertRaisesRegex(RuntimeError, "active TP1 eager twin"):
                Model.profile_run(runner(), 9)
            self.assertFalse(self.eager.disabled)
            self.assertFalse(self.graph.disabled)


if __name__ == "__main__":
    unittest.main()
