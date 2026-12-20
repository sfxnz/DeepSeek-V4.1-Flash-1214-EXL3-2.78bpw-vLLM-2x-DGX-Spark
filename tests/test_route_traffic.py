# SPDX-License-Identifier: MIT
"""Small CPU tests for the e23 route audit. No vLLM installation or CUDA needed."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import route_traffic as traffic  # noqa: E402


def _layer():
    h, d = 5120, 1152
    gu, down = (2, 3, 4), (4, 2, 3)
    layout = SimpleNamespace(k_gu=gu, k_d=down, w13_total_words=sum(gu) * h * d // 8,
                             w2_total_words=sum(down) * h * d // 16)

    def tensor(*shape):
        return SimpleNamespace(shape=shape, element_size=lambda: 2, numel=lambda: int(np.prod(shape)))

    return SimpleNamespace(
        _exl3_is_rmix=True, _exl3_k_gu_list=gu, _exl3_k_d_list=down, _exl3_pool_layout=layout,
        _exl3_hidden_size=h, _exl3_intermediate_local=d, local_num_experts=3, global_num_experts=3,
        w13_suh=tensor(3, 2, h), w13_svh=tensor(3, 2, d), w2_suh=tensor(3, d), w2_svh=tensor(3, h),
        w13_trellis=tensor(layout.w13_total_words), w2_trellis=tensor(layout.w2_total_words), top_k=2,
    )


class PayloadTests(unittest.TestCase):
    def test_disabled_has_no_import_or_hook_requirements(self):
        for env in ({}, {traffic.ENV: ""}, {traffic.ENV: "0"}):
            self.assertEqual(traffic.install(None, None, env), "off")

    def test_rank_local_gate_up_and_down_widths_and_scales(self):
        layer = _layer()
        self.assertEqual(traffic.expert_bytes(layer), [737280 * k + 37632 for k in (8, 8, 11)])
        for name, bad in (("_exl3_k_d_list", (2, 2, 2)), ("local_num_experts", 2),
                          ("w13_suh", layer.w2_suh), ("w2_trellis", layer.w13_trellis)):
            damaged = _layer()
            setattr(damaged, name, bad)
            with self.assertRaises(ValueError):
                traffic.expert_bytes(damaged)

    def setUp(self):
        self.costs = np.array([[10, 20, 30, 40], [100, 200, 300, 400]], dtype=np.int64)
        # Two layers, two slots each. Row 1 reuses row 0 via fused remap.
        # Row 3 is graph padding, outside the three real rows.
        self.frame = np.array([
            [0, 1, 1, 0, 0, 0],
            [3, 2, 3, 2, 1, 0],
            [1, 2, 0, 1, 0, 2],
            [2, 3, 1, 2, 0, 3],
            [-1] * 6,
        ], dtype=np.int32)
        self.meta = (2, 3, 4, False)

    def test_fused_and_router_remaps_match_and_padding_is_separate(self):
        expected = ("decode", 2, 3, 4, 2, 5, 360, 7, 700)
        self.assertEqual(traffic.summarize(self.frame, self.costs, 2, self.meta), expected)
        self.frame[1, :4] = self.frame[0, :4]
        self.assertEqual(traffic.summarize(self.frame, self.costs, 2, self.meta), expected)
        self.frame[3, -2:] = [1, 0]
        self.assertEqual(traffic.summarize(self.frame, self.costs, 2, self.meta)[-2:], (5, 360))

    def test_missing_layers_invalid_ids_and_stale_anchor_sources_never_count(self):
        for row, col, value in ((4, 0, 1), (1, 4, 0), (2, 5, 0), (1, 5, 2), (1, 5, -1), (0, 2, -1), (2, 2, 4)):
            with self.subTest(row=row, col=col, value=value), self.assertRaises(ValueError):
                damaged = self.frame.copy()
                damaged[row, col] = value
                traffic.summarize(damaged, self.costs, 2, self.meta)


class _Tensor(np.ndarray):
    @property
    def device(self):
        return "cuda:0"

    def fill_(self, value):
        self.fill(value)

    def copy_(self, value, non_blocking=False):
        self[:] = value

    def numpy(self):
        return np.asarray(self)


class _Event:
    ready = True

    def record(self):
        pass

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True


class HookTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.env = {traffic.ENV: "1", "DSV41_JIT_CACHE_DIR": temp.name}
        self.path = Path(temp.name) / "route_traffic_rank1.json"
        torch = SimpleNamespace(
            int32=np.int32, int64=np.int64, inference_mode=nullcontext, cuda=SimpleNamespace(Event=_Event),
            empty=lambda shape, dtype, **kw: np.empty(shape, dtype=dtype).view(_Tensor),
        )
        dist = SimpleNamespace(get_tensor_model_parallel_rank=lambda: 1)
        modules = patch.dict(sys.modules, {"torch": torch, "vllm.distributed": dist})
        modules.start()
        self.addCleanup(modules.stop)
        self.state = SimpleNamespace(
            remap=lambda weights, ids: (weights, ids), prepare=lambda batch: None,
            masked=np.array([False, True]), src=np.array([0, 0]),
        )
        self.layers = [
            SimpleNamespace(router=SimpleNamespace(_dsv41_av_remap=self.state.remap),
                            layer_name=f"language_model.model.layers.{i}.ffn.experts",
                            routed_experts=_layer())
            for i in (1, 0)
        ]
        self.output = SimpleNamespace(finished_req_ids=set(), total_num_scheduled_tokens=2)
        self.batch = SimpleNamespace(num_tokens=2, num_tokens_after_padding=2, num_reqs=1, has_prefill=False)
        self.ids = np.array([[0, 1], [1, 2]], np.int32).view(_Tensor)

        def execute(output):
            if output.total_num_scheduled_tokens:
                self.state.prepare(self.batch)
                if hasattr(self, "replay"):
                    for dst, src in self.replay:
                        dst.copy_(src)
                    return "executed"
                for layer in self.layers:
                    weights, ids = layer.router._dsv41_av_remap("weights", self.ids)
                    self.assertIs(ids, self.ids)
                    self.assertEqual(weights, "weights")
            return "executed"

        self.runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(
                num_hidden_layers=2, num_experts_per_tok=2, n_routed_experts=3)),
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            model=SimpleNamespace(modules=lambda: iter(self.layers)), max_num_tokens=8, device="cuda:0",
            execute_model=execute, shutdown=lambda: "closed",
        )

    def test_samples_real_steps_and_flushes_only_histograms(self):
        self.env[traffic.ENV] = "2"
        self.assertEqual(traffic.install(self.runner, self.state, self.env), "armed")
        self.assertEqual(json.loads(self.path.read_text())["status"], "armed")
        for i in range(3):
            if i == 2:
                self.state.masked[1], self.state.src[1] = False, 1
            self.assertEqual(self.runner.execute_model(self.output), "executed")
        self.runner.execute_model(SimpleNamespace(finished_req_ids={"private-id"}, total_num_scheduled_tokens=0))
        self.assertNotIn("private-id", self.path.read_text())
        self.assertEqual(json.loads(self.path.read_text())["status"], "running")
        self.assertEqual(self.runner.shutdown(), "closed")
        report = json.loads(self.path.read_text())
        self.assertEqual(report["rank"], 1)
        self.assertEqual(report["real_forwards"], 3)
        self.assertEqual(report["sampled_steps"], 2)
        self.assertTrue(report["coverage_complete"])
        costs = traffic.expert_bytes(_layer())
        rows = [dict(zip(report["columns"], row)) for row in report["histogram"]]
        self.assertEqual([r["active_rows"] for r in rows], [1, 2])
        self.assertEqual([r["active_bytes"] for r in rows], [2 * sum(costs[:2]), 2 * sum(costs)])

    def test_graph_replay_needs_only_static_copies_and_excludes_capture(self):
        self.assertEqual(traffic.install(self.runner, self.state, self.env), "armed")
        self.replay = []
        # Capture stores the views, and subsequent calls replay just these
        # copies into the same slots without calling the Python routers.
        with patch.object(_Tensor, "copy_", lambda dst, src: self.replay.append((dst, src))):
            for layer in self.layers:
                layer.router._dsv41_av_remap("weights", self.ids)
        self.assertEqual(len(self.replay), 2)
        self.runner.execute_model(self.output)
        self.ids[0] = [1, 2]
        self.runner.execute_model(self.output)
        self.runner.shutdown()
        report = json.loads(self.path.read_text())
        self.assertEqual(report["real_forwards"], 2)
        self.assertEqual(report["sampled_steps"], 2)
        self.assertTrue(report["coverage_complete"])
        costs = traffic.expert_bytes(_layer())
        self.assertEqual({row[report["columns"].index("active_bytes")] for row in report["histogram"]},
                         {2 * sum(costs[:2]), 2 * sum(costs[1:])})

    def test_capture_failure_leaves_model_live_and_invalidates_audit(self):
        self.assertEqual(traffic.install(self.runner, self.state, self.env), "armed")
        bad = self.ids[:, :1]
        _, got = self.layers[0].router._dsv41_av_remap("weights", bad)
        self.assertIs(got, bad)
        self.assertEqual(self.runner.execute_model(self.output), "executed")
        report = json.loads(self.path.read_text())
        self.assertEqual(report["status"], "disabled")
        self.assertFalse(report["coverage_complete"])

    def test_async_pressure_drops_samples_without_waiting_or_claiming_complete(self):
        with patch.object(_Event, "ready", False):
            self.assertEqual(traffic.install(self.runner, self.state, self.env), "armed")
            for _ in range(3):
                self.runner.execute_model(self.output)
            self.runner.shutdown()
        report = json.loads(self.path.read_text())
        self.assertEqual(report["dropped_busy"], 1)
        self.assertEqual(report["sampled_steps"], 2)
        self.assertFalse(report["coverage_complete"])

    def test_missing_target_layer_disables_before_binding(self):
        self.layers.pop()
        old = self.runner.execute_model
        self.assertEqual(traffic.install(self.runner, self.state, self.env), "disabled")
        self.assertIs(self.runner.execute_model, old)
        self.assertFalse(json.loads(self.path.read_text())["coverage_complete"])

    def test_partial_install_restores_all_previous_bindings(self):
        class ReadOnlyShutdown(SimpleNamespace):
            def __setattr__(self, name, value):
                if name == "shutdown":
                    raise AttributeError(name)
                super().__setattr__(name, value)

        runner = ReadOnlyShutdown(**vars(self.runner))
        prepare = self.state.prepare
        self.assertEqual(traffic.install(runner, self.state, self.env), "disabled")
        self.assertIs(self.state.prepare, prepare)
        self.assertIs(runner.execute_model, self.runner.execute_model)
        for layer in self.layers:
            self.assertIs(layer.router._dsv41_av_remap, self.state.remap)

    def test_replay_without_router_copies_is_rejected(self):
        self.assertEqual(traffic.install(self.runner, self.state, self.env), "armed")
        self.runner.execute_model(self.output)
        self.layers.pop()
        self.batch.has_prefill = True
        self.runner.execute_model(self.output)
        self.runner.shutdown()
        report = json.loads(self.path.read_text())
        self.assertEqual(report["rejected_samples"], 1)
        self.assertEqual(report["rejected_by_phase"], {"prefill_or_mixed": 1})
        self.assertEqual(report["sampled_steps"], 1)
        self.assertFalse(report["coverage_complete"])


if __name__ == "__main__":
    unittest.main()
