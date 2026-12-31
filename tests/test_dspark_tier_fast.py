# SPDX-License-Identifier: MIT
"""CPU tests of the actual per-tier and local-top-k hook composition."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))

import dspark_block2 as block2
import dspark_fast_draft as fast
import dspark_per_batch_draft as tiers


class _TierFallback(Exception):
    """Stop at the first operation of the existing dynamic-width sampler."""


class _Buffer(np.ndarray):
    def zero_(self):
        self.fill(0)

    def dim(self):
        return self.ndim

    def copy_(self, source):
        self[:] = source


class TierFastTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.multiple(fast, _MARKOV_VERIFIED=True, _MARKOV_DISARMED=False))
        self.enterContext(patch.dict("os.environ", {fast.ENV_FUSED_MARKOV: "1"}))
        self.gather = self.enterContext(patch.object(fast, "_local_lmhead_topk_allgather", return_value=("packed", 1024)))
        self.fused = self.enterContext(patch.object(fast, "_run_fused_markov_greedy"))

    def install(self, enabled=True, local=True, dynamic=True, async_scheduling=True, expect_local=None):
        class Runner:
            scheduler_config = SimpleNamespace(async_scheduling=async_scheduling)

            def take_draft_token_ids(self):
                return self.proposals

        self.runner = Runner()

        class Spec:
            vllm_config = SimpleNamespace(scheduler_config=Runner.scheduler_config)
            max_num_reqs = 16
            num_speculative_steps = num_query_per_req = 5
            sample_from_anchor = enable_adaptive_verification = True
            device = "cpu"
            draft_logits = None
            sample_indices = np.arange(80)
            draft_token_confidence_probs = np.ones((16, 5)).view(_Buffer)
            draft_tokens = np.ones((16, 5)).view(_Buffer)
            model = SimpleNamespace(draft_id_to_target_id=None, compute_draft_logits=Mock(side_effect=_TierFallback))
            speculative_config = SimpleNamespace(
                uses_dynamic_speculative_decoding=lambda: dynamic,
                num_speculative_tokens_per_batch_size=None,
            )
            init_cudagraph_manager = Mock()
            _sample_sequential = Mock(return_value="stock sample", spec=[])
            _generate_draft = Mock(return_value="stock draft")

            def _run_model(self, rows, *_):
                return np.arange(rows)

            def propose(self, batch, *args, **kwargs):
                self._generate_draft(batch.num_reqs, batch.num_reqs * self.num_query_per_req, None, None, None)
                return self.draft_tokens[:batch.num_reqs]

        modules = {
            "torch": SimpleNamespace(arange=lambda n, **_: np.arange(n), int64=np.int64),
            "vllm.config.compilation": SimpleNamespace(CUDAGraphMode=SimpleNamespace(NONE=None, FULL="full", PIECEWISE="piece")),
            "vllm.v1.spec_decode.dynamic.utils": SimpleNamespace(
                build_dynamic_sd_schedule_lookup=lambda *a, **k: [0, 5, 5, 3, 3] + [2] * 4 + [1] * 8,
            ),
            "vllm.v1.worker.gpu.cudagraph_utils": SimpleNamespace(BatchExecutionDescriptor=SimpleNamespace),
            "vllm.v1.worker.gpu.model_runner": SimpleNamespace(GPUModelRunner=Runner),
            "vllm.v1.worker.gpu.spec_decode.dspark.speculator": SimpleNamespace(DSparkSpeculator=Spec),
            "vllm.v1.worker.gpu.spec_decode.dflash.speculator": SimpleNamespace(DFlashSpeculator=object),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        if local:
            fast._install_local_topk_markov(512)
        requested = local if expect_local is None else expect_local
        env = {tiers.ENV_FLAG: "1", fast.ENV_LOCAL_TOPK: "512" if requested else "0"}
        if enabled:
            env[tiers.ENV_TIER_FAST] = "1"
        tiers.install(env)
        self.runner.speculator = Spec()
        return self.runner.speculator

    def test_disjoint_explicit_plan_removes_stock_draft_descriptors_and_dispatch(self):
        spec = self.install(dynamic=False)
        stale = SimpleNamespace(num_tokens=80, num_active_loras=0)
        piece = SimpleNamespace(num_tokens=2, num_active_loras=0)
        for sizes in (None, [], [1, 4], [1, 5, 20]):
            for mixed in (False, True):
                with self.subTest(sizes=sizes, mixed=mixed):
                    spec.vllm_config.compilation_config = SimpleNamespace(cudagraph_capture_sizes=sizes)
                    descs = {"full": [stale]}
                    if mixed:
                        descs["piece"] = [piece]
                    mgr = spec.query_cudagraph_manager = SimpleNamespace(
                        _capture_descs=descs, _candidates={(80, 0): [stale]},
                        lora_capture_cases=[0], needs_capture=lambda: bool(descs),
                    )
                    spec.init_cudagraph_manager("full")
                    if sizes is None:
                        self.assertEqual(mgr._candidates, {(80, 0): [stale]})
                        continue
                    self.assertNotIn((80, 0), mgr._candidates)
                    if sizes == [1, 5, 20]:
                        self.assertEqual([d.num_reqs for d in descs["full"]], [4, 1])
                        self.assertEqual(mgr._candidates[(6, 0)][0].num_tokens, 20)
                    else:
                        self.assertNotIn("full", descs)
                        self.assertEqual(mgr.needs_capture(), mixed)
                        self.assertEqual(mgr._candidates, {(i, 0): [piece] for i in range(3)} if mixed else {})

    def test_sync_tiers_publish_only_current_drafts(self):
        class SamplerTensor(_Buffer):
            def view(self, *shape):
                return self.reshape(shape)

        def sample_fast(spec, batch, hidden, packed, stride, width):
            spec.draft_tokens[:batch, :width] = np.arange(width) + 11

        self.fused.side_effect = sample_fast
        batches = ((1, 5), (4, 3), (8, 2), (16, 1), (2, 5), (3, 3))
        for use_fast in (True, False):
            spec = self.install(enabled=use_fast, async_scheduling=False)
            # Exercise the full dense fallback loop with deterministic CPU logits.
            spec.sample_idx_mapping = spec.sample_pos = np.arange(80).view(SamplerTensor)
            spec._anchor_idx = np.arange(16) * 5
            spec.input_buffers = SimpleNamespace(input_ids=np.arange(80))
            spec._draft_topk = None
            spec.model.compute_draft_logits = lambda h: np.zeros((len(h), 32)).view(SamplerTensor)
            spec.model.markov_embed = lambda prev: prev
            spec.model.markov_bias = lambda prev: 0.0
            spec._sample_logits = lambda logits, ids, pos, i: np.full(len(ids), i + 11)
            spec.model.compute_confidence = lambda h, m: np.ones(len(h)).view(SamplerTensor)
            sys.modules["torch"].stack = lambda embeds, dim: SimpleNamespace(flatten=lambda *args: None)
            for batch, width in batches:
                with self.subTest(fast=use_fast, batch=batch, width=width):
                    spec.draft_tokens.fill(77)
                    spec.draft_token_confidence_probs.fill(1)
                    active = list(range(11, 11 + width))
                    out = spec.propose(SimpleNamespace(num_reqs=batch))
                    self.assertEqual(out.tolist(), [active + [0] * (5 - width)] * batch)
                    self.assertTrue((spec.draft_tokens[batch:] == 77).all())
                    self.assertTrue((spec.draft_token_confidence_probs[:batch, width:] == 0).all())
                    # V2 copies real tokens for mixed structured batches and
                    # placeholders otherwise. Retain wide tails on full tiers.
                    for row in (out[0].tolist() + [31] * 4, [-1] * 9):
                        self.runner.proposals = SimpleNamespace(
                            req_ids=list(range(batch)), draft_token_ids=[row.copy() for _ in range(batch)],
                        )
                        result = self.runner.take_draft_token_ids()
                        self.assertEqual(result.draft_token_ids, [row if width == 5 else row[:width]] * batch)
        self.assertEqual(self.fused.call_count, len(batches))

    def test_sync_tier_guard_leaves_async_and_unrelated_runners_alone(self):
        spec = self.install(async_scheduling=False)
        tiers._install_sync_tier_guard()
        self.runner.proposals = None
        self.assertIsNone(self.runner.take_draft_token_ids())
        for async_mode, current in ((True, spec), (False, None)):
            self.runner.scheduler_config.async_scheduling = async_mode
            self.runner.speculator = current
            self.runner.proposals = SimpleNamespace(req_ids=list(range(4)), draft_token_ids=[[-1] * 5 for _ in range(4)])
            self.assertEqual(self.runner.take_draft_token_ids().draft_token_ids, [[-1] * 5] * 4)

    def test_captured_descriptor_controls_width_and_anchor_stride(self):
        spec = self.install()
        for batch, k in [(1, 5), (4, 3), (8, 2), (16, 1), (2, 5)]:
            with self.subTest(batch=batch, k=k):
                # Direct graph capture and Block-2 replay do not set the
                # speculator's instance width to the descriptor width.
                spec.draft_token_confidence_probs.fill(1)
                spec._generate_draft(batch, batch * k, None, None, None)
                self.assertEqual(spec.num_speculative_steps, 5)
                np.testing.assert_array_equal(self.gather.call_args.args[1], np.arange(batch * k))
                self.assertEqual(self.gather.call_args.args[2], 512)
                self.assertEqual(self.fused.call_args.args[3:], ("packed", 1024, k))
                np.testing.assert_array_equal(fast._resolve_anchor_idx(spec, k)[:batch], np.arange(batch) * k)
                self.assertTrue((spec.draft_token_confidence_probs[:batch, :k] == 1).all())
                self.assertTrue((spec.draft_token_confidence_probs[:batch, k:] == 0).all())
                self.assertTrue((spec.draft_token_confidence_probs[batch:] == 1).all())
        self.assertEqual(self.output.getvalue().count("dspark tier fast engaged"), 4)

    def test_eager_proposal_restores_width(self):
        spec = self.install()
        spec.propose(SimpleNamespace(num_reqs=8))
        self.assertEqual(self.fused.call_args.args[-1], 2)
        self.assertEqual((spec.num_query_per_req, spec.num_speculative_steps), (5, 5))

    def test_block2_wrapper_preserves_tier_dispatch(self):
        cfg = block2.Block2Config(enabled=True)
        batch = SimpleNamespace(num_reqs=1)
        for enabled in (False, True):
            spec = self.install(enabled=enabled)
            spec._dsv41_b2_wide_buf = np.zeros((16, 9)).view(_Buffer)
            self.assertTrue(block2._wrap_speculator_propose_block2(spec, cfg, max_extra=4))
            if not enabled:
                with self.assertRaises(_TierFallback):
                    spec.propose(batch, *([None] * 10))
                self.fused.assert_not_called()
            else:
                out = spec.propose(batch, *([None] * 10))
                self.fused.assert_called_once()
                self.assertEqual(self.fused.call_args.args[-1], 5)
                self.assertEqual(out.tolist(), [[1] * 5 + [0] * 4])

    def test_fallback_uses_dynamic_sampler(self):
        for case in ("off", "missing", "probabilistic", "reduced", "rank"):
            with self.subTest(case=case):
                spec = self.install(enabled=case != "off", local=case != "missing")
                if case == "probabilistic":
                    spec.draft_logits = object()
                if case == "reduced":
                    spec.model.draft_id_to_target_id = object()
                if case == "rank":
                    spec.model.config = SimpleNamespace(dspark_markov_rank=513)
                with self.assertRaises(_TierFallback):
                    spec.propose(SimpleNamespace(num_reqs=16))
                spec.model.compute_draft_logits.assert_called_once()
                self.assertEqual(spec.num_speculative_steps, 5)
        self.gather.assert_not_called()

    def test_missing_configured_hook_cannot_switch_to_dynamic_sampler(self):
        spec = self.install(local=False, expect_local=True)
        with self.assertRaisesRegex(RuntimeError, "missing DSpark"):
            spec._generate_draft(4, 12, None, None, None)
        self.gather.assert_not_called()
        spec.model.compute_draft_logits.assert_not_called()

    def test_missing_configured_anchor_cannot_switch_to_dynamic_sampler(self):
        spec = self.install()
        del spec._dsv41_pbd_anchors[3]
        with self.assertRaisesRegex(RuntimeError, "missing DSpark anchor"):
            spec._generate_draft(4, 12, None, None, None)
        self.gather.assert_not_called()
        spec.model.compute_draft_logits.assert_not_called()

    def test_kernel_failure_never_reenters_dynamic_sampler(self):
        spec = self.install()
        self.fused.side_effect = RuntimeError("unavailable")
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                spec._generate_draft(4, 12, None, None, None)
        self.gather.assert_called_once()
        spec.model.compute_draft_logits.assert_not_called()
        self.fused.assert_called_once()
        self.assertTrue(fast._MARKOV_DISARMED)
        self.assertNotIn("dspark tier fast engaged", self.output.getvalue())

    def test_uniform_filter_only_and_original_fallback(self):
        spec = self.install(dynamic=False)
        self.assertEqual(spec._generate_draft(4, 20, None, None, None), "stock draft")
        spec.model.draft_id_to_target_id = object()
        self.assertEqual(spec._sample_sequential(4, np.arange(20)), "stock sample")
        self.gather.assert_not_called()


if __name__ == "__main__":
    unittest.main()
