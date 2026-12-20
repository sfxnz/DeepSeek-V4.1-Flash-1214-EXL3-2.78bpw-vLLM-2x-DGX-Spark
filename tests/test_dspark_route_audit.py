# SPDX-License-Identifier: MIT
"""Small CPU checks for the opt-in DSpark route counters."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import dspark_route_audit as audit
import dspark_mxfp4_moe as gemv


def weight(address):
    return NS(shape=(128, 2304, 2560), data_ptr=lambda: address)


def draft(*addresses):
    def layer(address):
        names = [("other.weight", object()), ("experts.routed_experts.w13_weight", weight(address))]
        return NS(ffn=NS(named_parameters=lambda: iter(names)))

    return NS(
        sample_from_anchor=True,
        model=NS(model=NS(layers=[layer(a) for a in addresses])),
    )


class RouteTest(unittest.TestCase):
    def test_gemv_all_miss_does_not_verify_arbitrary_outputs(self):
        ref = Mock()
        fake = Mock()
        fake.equal.side_effect = lambda a, b: a is b
        with patch.dict(sys.modules, {"torch": fake}):
            ref.norm.return_value.item.return_value = 0.0
            self.assertIsNone(gemv._verification_cosine(ref, ref))
            self.assertEqual(gemv._verification_cosine(object(), ref), 0.0)
            for invalid in (float("nan"), float("inf")):
                ref.norm.return_value.item.return_value = invalid
                with self.assertRaisesRegex(RuntimeError, "nonfinite"):
                    gemv._verification_cosine(object(), ref)
            ref.norm.return_value.item.return_value = 1.0
            fake.nn.functional.cosine_similarity.return_value.item.return_value = 0.999
            self.assertEqual(gemv._verification_cosine(object(), ref), 0.999)

    def test_off_by_default(self):
        self.assertIsNone(audit.install({}))
        self.assertIsNone(audit.install({audit.ENV: "0"}))

    def test_match_loaded_draft_only(self):
        self.assertEqual(audit.draft_layers(draft(12, 8, 19)), {12: 0, 8: 1, 19: 2})
        bad_anchor = draft(12, 8, 19)
        bad_anchor.sample_from_anchor = False
        for spec in (bad_anchor, draft(12, 12, 19), draft(12, 8)):
            with self.assertRaises(ValueError):
                audit.draft_layers(spec)

    def test_bad_w13_is_rejected(self):
        model = draft(12, 8, 19)
        value = weight(12)
        value.shape = (384, 2304, 2560)
        model.model.model.layers[0].ffn.named_parameters = lambda: [("w13_weight", value)]
        with self.assertRaises(ValueError):
            audit.draft_layers(model)

    def test_requires_every_layer_and_no_fallback(self):
        counts = [[[0] * 130 for _ in range(3)] for _ in range(2)]
        mass = [[[0.0] * 130 for _ in range(3)] for _ in range(2)]
        for i in range(3):
            self.assertFalse(audit.summarize(counts, mass)["all_layers_fast"])
            counts[0][i][i] = 3
            counts[0][i][-1] = 1
        self.assertTrue(audit.summarize(counts, mass)["all_layers_fast"])
        counts[1][1][2] = 3
        self.assertFalse(audit.summarize(counts, mass)["all_layers_fast"])
        counts[1][1][2] = 0
        counts[0][0][128] = 1
        self.assertFalse(audit.summarize(counts, mass)["all_layers_fast"])

    def test_weight_loads_reuse_groups_of_two_and_four(self):
        source = (Path(audit.__file__).parent / "dspark_mxfp4_moe.cu").read_text()
        self.assertIn("constexpr int kFc1Chunk = 2;", source)
        self.assertIn("constexpr int kFc2Chunk = 4;", source)
        # One expert with two rows and another with five.
        stats = audit.gemv_traffic([126, 0, 1, 0, 0, 1])
        self.assertEqual(stats["pairs"], 7)
        self.assertEqual(stats["expert_calls"], 2)
        self.assertEqual(stats["union_bytes"], 2 * 9_400_320)
        self.assertEqual(stats["weight_read_bytes"], 2 * 552_960 + 4 * 5_898_240 + 3 * 2_949_120)

    def test_worker_boundaries_and_unconditional_shutdown(self):
        class Worker:
            model_runner = NS(speculator=object())
            rank = 1

            def load_model(self):
                return 11

            def execute_model(self, scheduler_output):
                return 22

            def shutdown(self):
                return 33

        state = Mock(layers={0: 1, 1: 2, 2: 3}, live=True)
        state.snapshot.side_effect = OSError
        output = io.StringIO()
        with patch.object(audit, "RouteAudit", return_value=state), redirect_stdout(output):
            observe = audit.install({audit.ENV: "1"}, Worker)
            worker = Worker()
            self.assertEqual(worker.load_model(), 11)
            observe(1, 2, 3, fast=True)
            self.assertEqual(worker.execute_model(NS(finished_req_ids={"private-id"})), 22)
            state.before_step.assert_called_once_with(True)
            self.assertEqual(worker.shutdown(), 33)
            observe(4, 5, 6, fast=True)
            state.observe.assert_called_once_with(1, 2, 3, fast=True)
            state.snapshot.assert_called_once_with("shutdown")
        self.assertNotIn("private-id", output.getvalue())

    def test_active_gemv_and_stock_are_labeled_at_dispatch(self):
        class Kernel:
            fused_experts = NS(w1_scale=1, w2_scale=2, gemm1_clamp_limit=None)
            prepare_finalize = None

            def apply(self, **kwargs):
                return "stock"

        layers = "vllm.model_executor.layers.fused_moe."
        modules = {
            layers + "modular_kernel": NS(FusedMoEKernelModularImpl=Kernel),
            layers + "activation": NS(MoEActivation=NS(SILU="silu")),
            "torch": NS(int32="int32", float32="float32", int8="int8",
                        empty_like=lambda x: "gemv"),
        }
        env = {gemv.ENV_FLAG: "1", gemv.ENV_VERIFY: "0", audit.ENV: "1"}
        observe = Mock()
        with patch.dict(sys.modules, modules), patch.object(audit, "install", return_value=observe), \
                patch.object(gemv, "_get_ext", return_value=Mock()), \
                patch.object(gemv, "_get_scratch", return_value=range(7)), \
                patch.object(gemv, "_reject_reason", side_effect=[None, "not_dg_fp4"]), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(gemv.install(env), "armed")
            x = NS(shape=(2, 5120), device="cpu")
            x.contiguous = lambda: x
            w = NS(shape=audit.W13_SHAPE, view=lambda _: None)
            ids = NS(dtype="int32")
            ids.contiguous = lambda: ids
            weights = NS(dtype="float32")
            weights.contiguous = lambda: weights
            k = Kernel()
            self.assertEqual(k.apply(x, w, w, ids, weights), "gemv")
            observe.assert_called_once_with(w, ids, weights, fast=True)
            observe.reset_mock()
            self.assertEqual(k.apply(x, w, w, ids, weights), "stock")
            observe.assert_called_once_with(w, ids, weights, fast=False)

    def test_scatter_padding_and_eager_warmup_reset(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch on CPU")

        spec = draft(12, 8, 19)
        spec.sample_idx_mapping = torch.tensor([0, 1, -1], dtype=torch.int32)
        ids = torch.tensor([[7, 1, 2], [1, 4, 3], [-1, 128, 7]], dtype=torch.int32)
        weights = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.25, 0.25], [float("nan"), 0.0, 1.0]])
        with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
            state = audit.RouteAudit(spec, 1, folder)
            ptrs = state.counts.data_ptr(), state.mass.data_ptr()
            state.observe(weight(12), ids, weights, fast=True)
            state.before_step(False)
            self.assertEqual(ptrs, (state.counts.data_ptr(), state.mass.data_ptr()))
            state.observe(weight(32), ids, weights, fast=False)
            for address in (12, 8, 19):
                state.observe(weight(address), ids, weights, fast=True)
            state.before_step(True)
            report = json.loads(state.file.read_text())
            self.assertTrue(report["all_layers_fast"])
            self.assertEqual(report["phase"], "running")
            for layer in report["layers"]:
                fast = layer["mxfp4_gemv"]
                self.assertEqual(fast["rows"], 2)
                self.assertEqual(fast["calls"], 1)
                self.assertEqual(fast["invalid"], 0)
                self.assertEqual(fast["live_traffic"]["pairs"], 6)
                self.assertEqual(fast["executed_traffic"]["pairs"], 7)
                self.assertEqual(fast["live_traffic"]["union_bytes"], 5 * 9_400_320)
                self.assertEqual(fast["counts"][1], 2)
                self.assertEqual(fast["counts"][7], 1)
                self.assertEqual(fast["weight_squared"][1], 0.5)
                self.assertEqual(fast["weight_squared"][7], 0.25)
                self.assertEqual(layer["stock"]["calls"], 0)
            spec.sample_idx_mapping[:] = torch.tensor([-1, -1, 1])
            state.observe(weight(12), ids, weights.nan_to_num(), fast=False)
            state.snapshot("shutdown")
            report = json.loads(state.file.read_text())
            self.assertFalse(report["all_layers_fast"])
            self.assertEqual(report["layers"][0]["stock"]["invalid"], 2)
            self.assertEqual(report["layers"][0]["stock"]["rows"], 1)
            self.assertEqual(list(Path(folder).iterdir()), [state.file])


if __name__ == "__main__":
    unittest.main()
