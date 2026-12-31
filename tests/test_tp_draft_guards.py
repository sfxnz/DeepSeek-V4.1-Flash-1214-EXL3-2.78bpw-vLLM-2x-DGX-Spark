# SPDX-License-Identifier: MIT
"""CPU-only checks for DSpark TP error and fallback boundaries."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import ast
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch

PATCH = Path(__file__).resolve().parents[1] / "docker" / "patch"
sys.path.insert(0, str(PATCH))

import dspark_block2 as b2  # noqa: E402
import dspark_fast_draft as fast  # noqa: E402
import dspark_per_batch_draft as tiers  # noqa: E402
import startup_boot_cache as cache  # noqa: E402


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.log = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(cache._STATE))
        self.enterContext(patch.multiple(fast, _MARKOV_VERIFIED=False, _MARKOV_DISARMED=False,
                                        _WKV_VERIFIED=False, _dsv41_boot_cached=False, create=True))
        self.enterContext(patch.object(b2, "_B2_DISARMED", False))
        self.stock = Mock(return_value="full-logits")
        stock = self.stock

        class Spec:
            num_speculative_steps = 1
            model = NS(draft_id_to_target_id=None, config=NS(dspark_markov_rank=128),
                       model=NS(markov_head=NS(markov_w2=NS(weight=MagicMock()))),
                       logits_processor=NS(scale=1.), markov_embed=MagicMock())
            draft_tokens = MagicMock()
            draft_logits = None
            sample_indices = MagicMock()
            input_buffers = NS(input_ids=MagicMock())
            _anchor_idx = MagicMock()
            enable_adaptive_verification = False
            vocab_size = 100

            def _sample_sequential(self, num_reqs, hidden):
                return stock()

        self.spec = Spec()
        self.capturing = False
        self.torch = NS(cuda=NS(is_current_stream_capturing=lambda: self.capturing),
                        int64=int, float32=float, int32=int, int8=int, bmm=MagicMock(),
                        empty_like=MagicMock(), equal=Mock(return_value=True), tensor=MagicMock())
        self.enterContext(patch.dict(sys.modules, {
            "torch": self.torch,
            "vllm.v1.worker.gpu.spec_decode.dspark.speculator": NS(DSparkSpeculator=Spec),
        }))
        self.gather = self.enterContext(patch.object(fast, "_local_lmhead_topk_allgather",
                                                     return_value=(MagicMock(), 1024)))
        self.kernel = self.enterContext(patch.object(fast, "_run_fused_markov_greedy"))
        with patch.object(fast, "fused_markov_from_env", return_value=True), \
                patch.object(fast, "markov_parts_from_env", return_value=16):
            fast._install_local_topk_markov(512)

    def sample(self):
        return self.spec._sample_sequential(1, MagicMock())

    def test_shared_unsupported_uses_stock_before_candidate_gather(self):
        self.spec.model.draft_id_to_target_id = object()
        self.assertEqual(self.sample(), "full-logits")
        self.spec.model.draft_id_to_target_id = None
        self.spec.model.config.dspark_markov_rank = 513
        self.assertEqual(self.sample(), "full-logits")
        self.gather.assert_not_called()
        self.kernel.assert_not_called()

    def test_pre_gather_error_cannot_switch_to_full_logits(self):
        self.spec.sample_indices.__getitem__.side_effect = RuntimeError("bad index")
        with self.assertRaisesRegex(RuntimeError, "bad index"):
            self.sample()
        self.gather.assert_not_called()
        self.stock.assert_not_called()

    def test_failed_candidate_collective_never_retries(self):
        self.gather.side_effect = RuntimeError("candidate collective")
        with self.assertRaisesRegex(RuntimeError, "candidate collective"):
            self.sample()
        with self.assertRaisesRegex(RuntimeError, "previously failed"):
            self.sample()
        self.gather.assert_called_once()
        self.kernel.assert_not_called()
        self.stock.assert_not_called()

    def test_kernel_failure_in_capture_does_not_reenter_stock(self):
        self.capturing = True
        self.kernel.side_effect = RuntimeError("failed capture")
        with self.assertRaisesRegex(RuntimeError, "failed capture"):
            self.sample()
        self.gather.assert_called_once()
        self.torch.equal.assert_not_called()
        self.stock.assert_not_called()

    def test_post_gather_verification_error_aborts_instead_of_stock(self):
        self.torch.equal.return_value = False
        with self.assertRaisesRegex(RuntimeError, "self-check failed"):
            self.sample()
        self.gather.assert_called_once()
        self.kernel.assert_called_once()
        self.stock.assert_not_called()
        self.assertFalse(fast._MARKOV_VERIFIED)
        self.assertIn(fast.LOG_DISARMED_MARKOV, self.log.getvalue())

    def test_capture_defers_verification_until_first_eager_even_when_cached(self):
        for hit in (False, True):
            with self.subTest(hit=hit), patch.object(cache, "enabled", return_value=True):
                fast._MARKOV_VERIFIED = False
                cache._STATE["hit"] = hit
                cache.apply_module_cache_hit("dspark_fast_draft", fast)
                self.assertFalse(fast._MARKOV_VERIFIED)
                self.capturing = True
                self.sample()
                self.torch.equal.assert_not_called()
                self.capturing = False
                self.sample()
                self.sample()
                self.torch.equal.assert_called_once()
                self.torch.equal.reset_mock()
                self.assertTrue(fast._MARKOV_VERIFIED)
        self.assertEqual(self.gather.call_count, 6)
        self.assertEqual(self.kernel.call_count, 6)
        self.assertEqual(self.log.getvalue().count(fast.LOG_ENGAGED_MARKOV), 2)
        self.stock.assert_not_called()

    def test_dynamic_schedule_must_cover_each_slot_with_a_valid_width(self):
        spec = NS(uses_dynamic_speculative_decoding=lambda: True, num_speculative_tokens_per_batch_size=[])
        for table in ([0, 5], [0, 5, 0], [0, 6, 3]):
            with self.subTest(table=table), self.assertRaisesRegex(RuntimeError, "malformed"):
                tiers.draft_lookup_plan(spec, max_num_reqs=2, k_max=5, num_query_per_req=5,
                                        sample_from_anchor=True, build_lookup=Mock(return_value=table))

    def test_paired_callbacks_cannot_disappear_in_optional_lever_loop(self):
        source = ast.parse((PATCH / "sitecustomize.py").read_text())
        source.body = [node for node in source.body
                       if getattr(node, "name", None) in {"_paired_hook", "_PairedPatchFailure"}]
        options = {"DSV41_DSPARK_PER_BATCH_DRAFT": "1", "DSV41_DSPARK_LOCAL_TOPK": "512",
                   "DSV41_DSPARK_BLOCK2": "1"}
        scope = dict(os=NS(environ=options))
        exec(compile(source, "sitecustomize.py", "exec"), scope)
        for hook in ("dspark_fast_draft_topk", "dspark_block2_sched", "dspark_block2_worker", "decode_levers"):
            self.assertTrue(scope["_paired_hook"](hook))
        source = ast.parse((PATCH / "decode_levers.py").read_text())
        source.body = [node for node in source.body if getattr(node, "name", None) == "install"]
        for node in ast.walk(source):
            if isinstance(node, ast.Name) and node.id.startswith(("_install_", "_check_")):
                scope[node.id] = Mock()
        exec(compile(source, "decode_levers.py", "exec"), scope)
        scope["_install_sparse_markov"].side_effect = scope["_PairedPatchFailure"]("nested")
        with self.assertRaisesRegex(RuntimeError, "nested"):
            scope["install"](options)
        scope["_install_sparse_markov"].side_effect = None
        scope["_install_dspark_per_batch_draft"].side_effect = RuntimeError("tier")
        with self.assertRaisesRegex(RuntimeError, "tier"):
            scope["install"](options)

    def block2(self, mode):
        class Spec:
            num_speculative_steps = num_query_per_req = 5
            max_num_reqs = 1
            max_model_len = 8192
            enable_adaptive_verification = sample_from_anchor = True
            draft_logits = None
            draft_kv_cache_group_id = 0
            draft_kv_cache_group_ids = [0]
            block_tables = MagicMock(cp_size=1)
            _dsv41_b2_pending = (True, [4])
            _dsv41_b2_wide_buf = MagicMock(shape=(1, 9))
            draft_tokens = MagicMock(shape=(1, 5))
            draft_token_confidence_probs = MagicMock()
            input_buffers = MagicMock()
            sample_pos = MagicMock()
            parallel_drafting_token_id = 0
            query_cudagraph_manager = MagicMock()
            draft_max_seq_len = 1024
            _build_draft_attn_metadata = Mock()
            _prepare_eplb_forward = Mock()
            _group_causal = False
            kv_cache_config = NS()
            dp_rank, dp_size = 0, 1
            _generate_draft = Mock()

            def propose(self, batch, *args, **kwargs):
                return self.draft_tokens

        spec = Spec()
        for suffix in ("d1", "c1", "rk", "ok"):
            setattr(spec, "_dsv41_b2_s_" + suffix, MagicMock(shape=(1, 5)))
        spec.block_tables.input_block_tables[0].shape = (1, 20)
        spec.block_tables.kernel_block_sizes[0] = 64
        desc = NS(num_reqs=1, num_tokens=5, cg_mode=mode)
        self.enterContext(patch.dict(sys.modules, {
            "vllm.config.compilation": NS(CUDAGraphMode=NS(FULL="full")),
            "vllm.v1.attention.backends.utils": NS(PAD_SLOT_ID=-1),
            "vllm.v1.worker.gpu.attn_utils": NS(build_slot_mappings_by_layer=Mock()),
            "vllm.v1.worker.gpu.dp_utils": NS(dispatch_cg_and_sync_dp=Mock(return_value=(desc, None))),
        }))
        self.commit = MagicMock()
        self.enterContext(patch.object(b2, "get_block2_triton_kernels",
                                       return_value=(MagicMock(), MagicMock(), self.commit)))
        b2._wrap_speculator_propose_block2(spec, b2.Block2Config(enabled=True), 4)
        return spec

    def test_partial_block2_replay_is_never_returned(self):
        for mode in ("full", "eager"):
            with self.subTest(mode=mode), patch.object(b2, "_B2_DISARMED", False):
                spec = self.block2(mode)
                caller = spec.query_cudagraph_manager.run_fullgraph if mode == "full" else spec._generate_draft
                caller.side_effect = RuntimeError("incomplete replay")
                with self.assertRaisesRegex(RuntimeError, "incomplete replay"):
                    spec.propose(MagicMock(), *([None] * 10))
                self.assertEqual(spec.draft_max_seq_len, 1024)
                caller.assert_called_once()
                self.commit.__getitem__.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "previously failed"):
                    spec.propose(MagicMock(), *([None] * 10))
                caller.assert_called_once()

    def test_scheduled_block2_missing_state_is_not_a_short_draft(self):
        spec = self.block2("eager")
        spec.block_tables.num_blocks.gpu = None
        with self.assertRaisesRegex(RuntimeError, "missing state"):
            spec.propose(MagicMock(), *([None] * 10))
        spec._generate_draft.assert_not_called()
        spec.query_cudagraph_manager.run_fullgraph.assert_not_called()


if __name__ == "__main__":
    unittest.main()
