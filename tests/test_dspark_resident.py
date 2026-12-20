# SPDX-License-Identifier: MIT
"""Small CPU tests for the optional TP2 DSpark resident subset."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import dspark_resident as resident

try:
    import torch
except ImportError:
    torch = None


# Noncontiguous synthetic expert IDs exercise remapping including bit 127.
KEEP = ((2, 6, 127), (1,), (23, 44, 90))


def encoded(keeps=KEEP):
    return ":".join(f"{sum(1 << i for i in layer):032x}" for layer in keeps)


class ResidentContract(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(resident.parse_masks(encoded()), KEEP)
        self.assertEqual(resident.parse_masks(encoded().upper()), KEEP)
        self.assertEqual(resident.EXPERT_BYTES, 9_400_320)
        for bad in ("f" * 32, "-1", encoded() + ":", "f" * 96, encoded(((), (3,), (0,)))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resident.parse_masks(bad)
        with self.assertRaises(ValueError):
            resident.install({resident.ENV: encoded(), "DSV41_DSPARK_ROUTE_AUDIT": "1"})

    def test_default_is_inert(self):
        class Spec:
            def load_draft_model(self, target_model):
                pass

        base = Spec.load_draft_model
        self.assertEqual(resident.install({}, Spec), "off")
        self.assertEqual(resident.install({resident.ENV: "0"}, Spec), "off")
        self.assertIs(base, Spec.load_draft_model)
        env = {resident.ENV: encoded()}
        self.assertEqual(resident.install(env, Spec), "armed")
        once = Spec.load_draft_model
        self.assertEqual(resident.install(env, Spec), "already installed")
        self.assertIs(once, Spec.load_draft_model)

    def test_parallel_guards(self):
        params = dict(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1,
                      enable_expert_parallel=False)
        resident._validate_parallel(NS(**params))
        for key, value in (("tensor_parallel_size", 1), ("data_parallel_size", 2),
                           ("pipeline_parallel_size", 2), ("enable_expert_parallel", True),
                           ("enable_eplb", True), ("decode_context_parallel_size", 2),
                           ("use_ubatching", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                resident._validate_parallel(NS(**{**params, key: value}))

    def test_checkpoint_selection(self):
        plan = resident.LoadPlan(KEEP, 40)
        skip = plan._filter(lambda key, local: key.endswith("ignored"))
        self.assertTrue(skip("mtp.0.ffn.experts.0.w2.weight", None))
        self.assertTrue(skip("mtp.1.ffn.experts.2.w3.scale", None))
        self.assertFalse(skip("mtp.0.ffn.experts.2.w2.weight", None))
        self.assertFalse(skip("mtp.1.ffn.experts.1.w2.scale", None))
        self.assertFalse(skip("mtp.0.ffn.gate.weight", None))
        self.assertFalse(skip("layers.0.ffn.experts.0.w2.weight", None))
        self.assertTrue(skip("layers.0.ignored", None))
        with patch.object(resident.threading, "get_ident", return_value=plan.owner + 1):
            self.assertFalse(skip("mtp.0.ffn.experts.0.w2.weight", None))

    def test_direct_alignment(self):
        plan = resident.LoadPlan(KEEP, 40)
        entries = [(f"mtp.{i}", "U8", [b - a], a, b)
                   for i, (a, b) in enumerate(((0, 1), (1, 8), (16, 18), (22, 28)))]
        sink = Mock(side_effect=lambda base, rows, size, **kwargs: [rows])
        split = plan._split(sink, 4)
        self.assertEqual(split(1, entries, 32), [entries[:2], entries[2:]])
        self.assertEqual(sink.call_count, 2)
        other = [("layers.0", "U8", [1], 0, 1), *entries]
        self.assertEqual(split(1, other, 32), [other])

    def test_tp_writer_and_coverage(self):
        plan = resident.LoadPlan(KEEP, 40)
        for i, ids in enumerate(KEEP):
            writer = Mock(return_value=True)
            load = plan._writer(i, writer)
            for source in ids:
                for part in ("w1", "w2", "w3"):
                    for suffix in ("_weight", "_weight_scale"):
                        self.assertTrue(load(None, None, part + suffix, part, source, True))
                        self.assertEqual(writer.call_args.args[4], ids.index(source))
            self.assertFalse(load(None, None, "w13_weight", "w1", 0, True))
            self.assertEqual(writer.call_count, 6 * len(ids))
            with self.assertRaises(ValueError):
                load(None, None, "w13_weight", "w1", ids[0], True)
            plan.bound[i] = i
        plan.validate()
        plan.loaded[0].pop()
        with self.assertRaises(ValueError):
            plan.validate()

    def test_restore_on_load_failure(self):
        plan = resident.LoadPlan(KEEP, 40)
        original = Mock()
        placeholder = Mock(return_value=False)
        cls = NS(create_weights=original)
        wu = NS(should_skip_weight=placeholder)
        direct = NS(_plan_chunks=placeholder, ALIGN=4096)
        layer = NS(layer_name="model.layers.40.ffn.experts")
        with self.assertRaises(ValueError):
            with plan.scoped(cls, wu, direct):
                cls.create_weights(object(), layer, 128, 5120, 1152, object(), weight_loader=placeholder)
                self.assertEqual(original.call_args.args[2], len(KEEP[0]))
                self.assertIsNot(original.call_args.kwargs["weight_loader"], placeholder)
                cls.create_weights(object(), layer, 128, 5120, 1152, object(), weight_loader=placeholder)
        self.assertIs(cls.create_weights, original)
        self.assertIs(wu.should_skip_weight, placeholder)
        self.assertIs(direct._plan_chunks, placeholder)

    def test_attach_keeps_target_isolated(self):
        # The full-width layer needs no lookup. A shared target parameter,
        # aliased kernel or swapped layer must fail before any kernel changes.
        keeps = (KEEP[0], tuple(range(128)), KEEP[2])
        plan = Mock()
        plan.bound = {}
        layers = []
        apply = [Mock() for _ in keeps]
        for i in range(len(keeps)):
            params = {name: NS(device="cpu", data_ptr=Mock(return_value=4 * i + j))
                      for j, name in enumerate(resident.NAMES)}
            layer = NS(quant_method=NS(moe_kernel=NS(apply=apply[i])), **params)
            plan.bound[i] = id(layer)
            layers.append(layer)
        draft = NS(model=NS(layers=layers))
        target = NS(parameters=Mock(return_value=[layers[1].w2_weight_scale]))
        with patch.object(resident, "_validate", side_effect=lambda layer, count: layer), \
                patch.object(resident, "_lookup", return_value=object()) as lookup:
            with self.assertRaises(ValueError):
                resident._attach(draft, target, plan, keeps)
            target.parameters.return_value = []
            with patch.object(layers[2], "quant_method", layers[1].quant_method), self.assertRaises(ValueError):
                resident._attach(draft, target, plan, keeps)
            with patch.dict(plan.bound, {1: id(layers[2])}), self.assertRaises(ValueError):
                resident._attach(draft, target, plan, keeps)
            lookup.assert_not_called()
            resident._attach(draft, target, plan, keeps)
            self.assertEqual(lookup.call_count, 2)
            for i, layer in enumerate(layers):
                self.assertEqual(layer.quant_method.moe_kernel.apply is apply[i], i == 1)

    def test_no_backbone_layer_allocation(self):
        plan = resident.LoadPlan(KEEP, 40)
        create = plan._create(Mock())
        layer = NS(layer_name="model.layers.39.ffn.experts")
        with self.assertRaises(ValueError):
            create(object(), layer, 128, 5120, 1152, object(), weight_loader=Mock())


@unittest.skipIf(torch is None, "needs CPU torch")
class ResidentNumerics(unittest.TestCase):
    def test_tp_consensus(self):
        group = NS(world_size=2, cpu_group=object())

        def agree(masks, local, group):
            for output in masks:
                output.copy_(local)

        def disagree(masks, local, group):
            agree(masks, local, group)
            masks[1][0, 127] = 0

        with patch.object(torch.distributed, "all_gather", side_effect=agree):
            resident._agree(KEEP, group)
        with patch.object(torch.distributed, "all_gather", side_effect=disagree), self.assertRaises(ValueError):
            resident._agree(KEEP, group)
        with self.assertRaises(ValueError):
            resident._agree(KEEP, NS(world_size=1))

    def test_packed_scale_bindings(self):
        # Use meta tensors to exercise shapes and storage extent without
        # allocating full slabs on either host or device.
        class Packed:
            is_cuda = True

            def __init__(self, tensor):
                self.tensor = tensor

            def __getattr__(self, key):
                return getattr(self.tensor, key)

        class Experts:
            pass

        class MoEPrepareAndFinalizeNoDPEPModular:
            pass

        e = 47
        experts = Experts()
        kernel = NS(fused_experts=experts, prepare_finalize=MoEPrepareAndFinalizeNoDPEPModular())
        with torch.device("meta"):
            routed = NS(
                _parameters={"w13_weight": True}, quant_method=NS(moe_kernel=kernel),
                expert_map=None, apply_router_weight_on_input=False, global_num_experts=128, top_k=3,
                w13_weight=Packed(torch.empty(e, 2304, 2560, dtype=torch.uint8)),
                w2_weight=Packed(torch.empty(e, 5120, 576, dtype=torch.uint8)),
                w13_weight_scale=Packed(torch.empty(e, 40, 2304, dtype=torch.int32).transpose(1, 2)),
                w2_weight_scale=Packed(torch.empty(e, 9, 5120, dtype=torch.int32).transpose(1, 2)),
            )
        experts.w1_scale = routed.w13_weight_scale
        experts.w2_scale = routed.w2_weight_scale
        layer = NS(ffn=NS(modules=lambda: [routed]))
        backend = "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe"
        with patch.dict(sys.modules, {backend: NS(DeepGemmFP4Experts=Experts)}):
            self.assertIs(resident._validate(layer, e), routed)
            with self.assertRaises(ValueError):
                resident._validate(layer, 128)
            with patch.object(experts, "w1_scale", None), self.assertRaises(ValueError):
                resident._validate(layer, e)
            # Shape, total bytes and binding identity alone allow the wrong scale layout.
            wrong = Packed(torch.empty(e, 2304, 40, dtype=torch.int32, device="meta"))
            with patch.object(routed, "w13_weight_scale", wrong), patch.object(experts, "w1_scale", wrong):
                with self.assertRaises(ValueError):
                    resident._validate(layer, e)
            with patch.object(routed, "top_k", 4), self.assertRaises(ValueError):
                resident._validate(layer, e)

    def test_native_and_stock_widths(self):
        lookup = resident._lookup(KEEP[0], "cpu")
        for dtype, width in ((torch.int32, 16), (torch.int64, 33)):
            ids = torch.tensor([[127, 0, 6], [2, -1, 128], [-3, 5, 1]], dtype=dtype)
            ids = ids.repeat(width, 1)[:width]
            sent = ids.clone()
            weights = torch.ones_like(ids, dtype=torch.float32)
            packed = torch.zeros(3, 4, 8)
            kernel = Mock()
            apply = resident._wrap_kernel(kernel, lookup, 3)
            args = (None, packed, packed, weights, ids, None, 128)
            apply(*args, None, False)
            values = kernel.call_args.kwargs
            self.assertEqual(values["global_num_experts"], 3)
            self.assertIs(values["topk_weights"], weights)
            mapped = values["topk_ids"]
            self.assertEqual(mapped.dtype, dtype)
            self.assertEqual(mapped[:3].tolist(), [[2, -1, 1], [0, -1, -1], [-1, -1, -1]])
            self.assertTrue(torch.equal(sent, ids))
            with self.assertRaises(RuntimeError):
                apply(*args, None, True)
            with self.assertRaises(RuntimeError):
                apply(*args, object(), False)

    def test_sum_of_tp_shards_matches_zero_contribution_reference(self):
        rng = torch.Generator().manual_seed(701)
        keep = KEEP[0]
        lookup = resident._lookup(keep, "cpu")
        ids = torch.tensor([[2, 6, 127], [0, 127, 90], [19, 76, 94], [40, 81, 2]])
        weights = torch.randn(4, 3, generator=rng).softmax(1)
        x = torch.randn(4, 8, generator=rng)

        def run(hidden_states, w1, topk_ids, topk_weights, **kwargs):
            # The pinned GEMV and DeepGEMM paths both skip negative IDs.
            factors = topk_weights.masked_fill(topk_ids < 0, 0)
            return torch.einsum("rkoi,ri,rk->ro", w1[topk_ids.clamp_min(0)], hidden_states, factors)

        wrapped = resident._wrap_kernel(run, lookup, len(keep))
        expected, actual = 0, 0
        for _ in range(2):
            full = torch.randn(128, 4, 8, generator=rng)
            full[lookup[:-1] < 0] = 0.0
            packed = full.index_select(0, torch.tensor(keep))
            expected += run(x, full, ids, weights)
            actual += wrapped(x, packed, packed, weights, ids, None, 128, None, False)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual[2].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
