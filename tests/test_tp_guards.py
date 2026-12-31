# SPDX-License-Identifier: MIT
"""CPU failure injection for eager TP projections, handoffs and draft planning."""
import ast
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

PATCH = Path(__file__).resolve().parents[1] / "docker" / "patch"
sys.path.insert(0, str(PATCH))
import mhc_prefill as mhc  # noqa: E402
import mhc_prefill_rs2 as rs  # noqa: E402
import prefill_cudnn_fast as fast  # noqa: E402
import prefill_dspark_slice as draft  # noqa: E402
import prefill_mxfp8_cudnn as dense  # noqa: E402
import startup_boot_cache as boot  # noqa: E402


class Stub:
    """Expose metadata and view operations. No tensor storage or GPU."""

    ndim = 2
    dtype = "bf16"
    shape = (512, 128)
    device = "cpu"

    def data_ptr(self):
        return id(self)

    def numel(self):
        return self.shape[0] * self.shape[1]

    def is_contiguous(self):
        return True

    def item(self):
        return 0.0

    def view(self, *args):
        return self

    __getitem__ = t = reshape = transpose = contiguous = flatten = view
    float = abs = max = mean = __mul__ = __pow__ = __sub__ = view


class Guards(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        for mod in (dense, boot, mhc, rs, fast, draft):
            self.enterContext(patch.dict(mod._STATE))
        for fn in (fast.clear_qkv_handoff, fast._clear_wob_handoff, dense.clear_fused_woa):
            fn()
            self.addCleanup(fn)
        self.capturing = False
        self.in_context = True
        self.mode = "none"
        self.packed = False
        self.peer = 1
        self.events = []
        self.group = object()
        self.torch = NS(
            cuda=NS(is_current_stream_capturing=lambda: self.capturing),
            Tensor=Stub, bfloat16="bf16", float8_e4m3fn="fp8", int32="i32",
            empty=lambda *a, **k: Stub(), tensor=self.tensor, sqrt=lambda x: x,
            isfinite=lambda x: NS(all=lambda: NS(item=lambda: True)),
            inference_mode=lambda: lambda fn: fn,
            distributed=NS(is_available=lambda: True, is_initialized=lambda: True,
                           ReduceOp=NS(MIN="min"), all_reduce=self.vote),
        )
        self.projection = NS(deep_gemm_fp8_o_proj=self.stock_woa)
        self.layer = NS(prefix="model.layers.0.attn.fused_wqa_wkv",
                        weight=Stub(), weight_scale=Stub())
        self.woa = NS(prefix="model.layers.0.attn.wo_a", weight=NS(dtype="fp8"))
        self.mm = Mock(return_value=Stub())
        self.stock = Mock(return_value=Stub())
        stock = self.stock

        class Kernel:
            def apply_weights(self, layer, x, bias=None):
                return stock(layer, x)

            def input_quant_key(self):
                return None

        self.kernel = Kernel()
        self.enterContext(patch.dict(sys.modules, {
            "torch": self.torch,
            "flashinfer": NS(mm_mxfp8=self.mm),
            "vllm.models.deepseek_v4.nvidia.ops": NS(o_proj=self.projection),
            "vllm.utils": NS(flashinfer=NS(mm_mxfp8=self.mm)),
            "vllm.model_executor.kernels.linear.mxfp8.flashinfer":
                NS(FlashInferCutlassMxfp8LinearKernel=Kernel),
            "vllm.model_executor.layers.fusion.quant_activation":
                NS(as_quantized_activation=lambda *args: None),
            "vllm.model_executor.layers.quantization.utils.mxfp8_utils":
                NS(mxfp8_e4m3_quantize=lambda *a, **k: (Stub(), Stub())),
            "vllm.config.compilation": NS(CUDAGraphMode=NS(NONE="none")),
            "vllm.forward_context": NS(is_forward_context_available=lambda: self.in_context,
                                       get_forward_context=lambda: NS(cudagraph_runtime_mode=self.mode)),
            "vllm.distributed.parallel_state": NS(get_tp_group=lambda: NS(
                world_size=2, rank_in_group=0, device_group=self.group)),
            "dense_gemv_mxfp6": NS(enabled_from_env=lambda: self.packed, free_fp8_from_env=lambda: True,
                                   shapes_from_env=lambda: {(5120, 1792)}, dense_mxfp4_shapes_from_env=set),
        }))
        self.enterContext(patch.object(dense, "min_m", return_value=512))
        self.enterContext(patch.object(dense, "pad_mxfp8_for_cudnn", return_value=(Stub(), Stub())))
        self.enterContext(patch.object(dense, "_dense_self_check_metrics", return_value=(True, 0., 0., .01)))
        self.weights = self.enterContext(patch.object(dense, "_get_woa_swizzled_weights",
                                                       return_value=([], [])))
        self.enterContext(patch.object(dense, "fused_inv_rope_mxfp8_swizzled", return_value=([], [])))
        self.enterContext(patch.object(dense, "_project_groups"))
        dense._STATE.update(rs2_bound=True, min_m=512, dense_armed=True)

    def tensor(self, values, **kw):
        flag = NS(value=values[0])
        flag.item = lambda: flag.value
        return flag

    def vote(self, flag, *, op, group):
        self.assertIs(group, self.group)
        self.assertEqual(op, "min")
        self.assertFalse(self.capturing)
        self.events.append(("vote", flag.value))
        flag.value = min(flag.value, self.peer)

    def stock_woa(self, o, positions, cache, woa, wob, **kw):
        return wob(o)

    def wob(self, x):
        self.events.append(("wo_b", 1))
        return x

    def project(self, wob=None):
        return self.projection.deep_gemm_fp8_o_proj(
            Stub(), Stub(), None, self.woa, wob or self.wob, n_groups=1,
            heads_per_group=1, nope_dim=128, rope_dim=0, o_lora_rank=128,
            einsum_recipe=(1, 1, 32), tma_aligned_scales=False)

    def apply(self, x=None):
        return self.kernel.apply_weights(self.layer, x or Stub())

    def test_all_four_boot_cache_pairs_keep_both_first_votes(self):
        traces = {}
        for hit in (True, False):
            with self.subTest(hit=hit), patch.object(boot, "enabled", return_value=True):
                boot._STATE["hit"] = hit
                with patch.object(dense, "install_dense", wraps=dense.install_dense), \
                        patch.object(dense, "install_woa", wraps=dense.install_woa), \
                        patch.object(dense, "woa_enabled", return_value=True):
                    result = boot.apply_module_cache_hit("prefill_mxfp8_cudnn", dense)
                    self.assertEqual(result, "retained collective checks" if hit else "miss")
                    dense.install_dense()
                    dense.install_woa()
                    self.assertFalse(dense._STATE["dense_checked"])
                    self.assertFalse(dense._STATE["woa_checked"])
                    self.apply()
                    self.project()
                    self.apply()
                    self.project()
                    traces[hit] = self.events.copy()
                    self.assertEqual(traces[hit], [("vote", 1), ("vote", 1), ("wo_b", 1), ("wo_b", 1)])
            if hit:
                # A separate process gets pristine wrappers and module state.
                type(self.kernel).apply_weights = type(self.kernel).apply_weights.__wrapped__
                self.projection.deep_gemm_fp8_o_proj = self.stock_woa
                self.events.clear()
        for first in (True, False):
            for second in (True, False):
                self.assertEqual(traces[first], traces[second])

    def test_setup_graph_vision_and_draft_never_cast_a_vote(self):
        dense._install_dense()
        dense._install_woa()
        for reason in ("setup", "capture", "graph", "vision", "draft"):
            with self.subTest(reason=reason):
                self.capturing = reason == "capture"
                self.in_context = reason != "setup"
                self.mode = "full" if reason == "graph" else "none"
                for layer in (self.layer, self.woa):
                    layer._dsv41_is_draft_layer = reason == "draft"
                with patch.object(self.layer, "prefix", "vision.proj" if reason == "vision" else self.layer.prefix), \
                        patch.object(self.woa, "prefix", "vision.wo_a" if reason == "vision" else self.woa.prefix):
                    self.apply()
                    self.project()
        self.assertEqual(self.events, [("wo_b", 1)] * 5)
        self.assertFalse(dense._STATE["dense_checked"])
        self.assertFalse(dense._STATE["woa_checked"])
        self.capturing = True
        with self.assertRaisesRegex(RuntimeError, "capture"):
            dense._tp_all_ok(True, "cpu")

    def test_freed_qkv_uses_engram_wkv_anchor(self):
        dense._install_dense()
        self.packed = True
        self.apply()
        self.assertEqual(self.events, [])
        self.layer.prefix = "model.layers.1.engram.wkv"
        self.apply()
        self.assertEqual(self.events, [("vote", 1)])

    def test_uninitialized_dist_cannot_mark_local_probe_as_verified(self):
        dense._install_dense()
        dense._install_woa()
        with patch.object(self.torch.distributed, "is_initialized", return_value=False):
            self.apply()
            self.project()
        self.assertEqual(self.events, [("wo_b", 1)])
        self.assertFalse(dense._STATE["dense_checked"])
        self.assertFalse(dense._STATE["woa_checked"])

    def test_peer_rejection_disables_future_fp8_path(self):
        dense._install_dense()
        self.peer = 0
        self.apply()
        self.assertTrue(dense._STATE["dense_declined"])
        self.assertFalse(dense._STATE["dense_armed"])
        self.assertEqual(self.events, [("vote", 1)])
        self.assertFalse(self.require())

    def test_dense_local_fault_casts_one_negative_vote(self):
        dense._install_dense()
        self.mm.side_effect = RuntimeError("local kernel")
        self.apply()
        self.assertEqual(self.events, [("vote", 0)])
        self.assertTrue(dense._STATE["dense_declined"])
        self.stock.assert_called_once()

    def test_broken_vote_does_not_retry(self):
        dense._install_dense()
        dense._install_woa()
        for operation in (self.apply, self.project):
            with patch.object(self.torch.distributed, "all_reduce", side_effect=RuntimeError("vote")) as vote:
                with self.assertRaisesRegex(RuntimeError, "vote"):
                    operation()
                vote.assert_called_once()
        self.assertEqual(self.events, [])
        self.stock.assert_not_called()

    def test_missing_woa_weights_decline_before_single_wo_b(self):
        dense._install_woa()
        self.weights.return_value = None
        self.project()
        self.assertEqual(self.events, [("vote", 0), ("wo_b", 1)])
        self.assertFalse(dense._STATE["woa_armed"])

    def test_woa_peer_failure_uses_reference_and_one_reduction(self):
        dense._install_woa()
        self.peer = 0
        self.project()
        self.assertEqual(self.events, [("vote", 1), ("wo_b", 1)])
        self.assertFalse(dense._STATE["woa_armed"])

    def require(self, *, qkv=True, compressor=None, rows=512, bucket=512, eligible=False):
        rs._STATE.update(fp8_ag_armed=True, fp8_min_rows=512)
        attn = NS(compressor=compressor, indexer=None, fused_wqa_wkv=self.layer if qkv else None)
        with patch.object(fast, "qkv_handoff_eligible", return_value=eligible):
            return rs._require_fp8_path(NS(attn=attn), rows, bucket, fast, dense)

    def test_only_shared_decisions_can_switch_swa_collectives(self):
        dense._STATE["dense_declined"] = False
        self.assertFalse(self.require(compressor=object()))
        self.assertFalse(self.require(rows=256))
        self.assertTrue(self.require(eligible=True))
        for kw in ({}, {"qkv": False}, {"bucket": 511, "eligible": True}):
            with self.subTest(kw=kw), self.assertRaisesRegex(RuntimeError, "consumer"):
                self.require(**kw)
        for mod, disarm in ((dense, dense._disarm_dense), (mhc, mhc._disarm),
                            (fast, fast._disarm_dense_fast)):
            with self.subTest(mod=mod.__name__), patch.dict(mod._STATE, rs2_bound=True):
                with self.assertRaises(RuntimeError):
                    disarm("fault")

    def test_post_enable_dense_failure_never_enters_local_stock(self):
        dense._install_dense()
        self.apply()
        self.mm.side_effect = RuntimeError("later kernel failure")
        with self.assertRaisesRegex(RuntimeError, "Local cuDNN disarm"):
            self.apply()
        self.stock.assert_not_called()
        self.assertEqual(self.events, [("vote", 1)])

    def test_handoff_mismatch_never_projects_the_stub(self):
        fast._install_dense_fast()
        x = Stub()
        for stash in (fast.stash_qkv_handoff, fast._stash_wob_handoff):
            for fault in ("owner", "ptr", "rows", "capture", "consumer", "kernel"):
                with self.subTest(fault=fault), patch.dict(fast._STATE):
                    self.capturing = fault == "capture"
                    fast._STATE["dense_fast_armed"] = fault != "consumer"
                    self.mm.side_effect = RuntimeError("kernel") if fault == "kernel" else None
                    stash(object() if fault == "owner" else self.layer, x.data_ptr() + (fault == "ptr"),
                          511 if fault == "rows" else 512, 512, 128, Stub(), Stub(), x.dtype)
                    with self.assertRaises(RuntimeError):
                        self.apply(x)
                    self.assertFalse(fast.qkv_handoff_completed())
                    self.assertFalse(getattr(fast._TLS, "wob_done", False))
                    fast.clear_qkv_handoff()
                    fast._clear_wob_handoff()
        self.stock.assert_not_called()

    def test_completion_requires_output_not_just_a_cleared_slot(self):
        fast._install_dense_fast()
        x = Stub()
        payload = (self.layer, x.data_ptr(), 512, 512, 128, Stub(), Stub(), x.dtype)
        fast.stash_qkv_handoff(*payload)
        self.assertIsNotNone(fast.consume_qkv_handoff(self.layer, x, 512, 128))
        self.assertFalse(fast.qkv_handoff_completed())
        fast.stash_qkv_handoff(*payload)
        self.apply(x)
        self.assertTrue(fast.qkv_handoff_completed())
        fast.clear_qkv_handoff()
        self.assertFalse(fast.qkv_handoff_completed())
        fast._stash_wob_handoff(*payload)
        self.apply(x)
        self.assertTrue(fast._TLS.wob_done)
        self.stock.assert_not_called()

    def test_wo_b_entry_is_never_retried(self):
        dense._install_woa()
        with patch.object(dense, "woa_enabled", return_value=True):
            fast._install_woa_wob_handoff()
        fast._STATE["wob_handoff_checked"] = True
        with patch.object(fast, "_wob_handoff_eligible", return_value=True), \
                patch.object(fast._POOLS, "get_woa_z", return_value=Stub()), \
                patch.object(fast, "fused_woa_transpose_mxfp8", return_value=(Stub(), Stub())):
            for fault in (None, RuntimeError("collective")):
                wob = Mock(side_effect=fault)
                with self.assertRaises(RuntimeError):
                    self.project(wob)
                wob.assert_called_once()
                self.assertIsNone(fast._TLS.wob_handoff)
        self.assertEqual(self.events, [])

    def test_plan_error_propagates_with_edit_disabled(self):
        stock = Mock(return_value="stock")

        class DFlash:
            def propose(self, input_batch, *args, last_hidden_states=None,
                        aux_hidden_states=None, dummy_run=False, **kw):
                return stock()

        modules = {
            "prefix_end_fallback": NS(EDIT_ENV="EDIT", EDIT_ATTR="_edit", edit_contract=None,
                                      edit_rows_from_env=lambda: 0, edit_tail=None),
            "vllm.v1.worker.gpu.attn_utils": NS(build_slot_mappings_by_layer=None),
            "vllm.v1.worker.gpu.dp_utils": NS(dispatch_cg_and_sync_dp=None),
            "vllm.v1.worker.gpu.spec_decode.dflash.speculator":
                NS(DFlashSpeculator=DFlash, prepare_dflash_inputs=None),
        }
        with patch.dict(sys.modules, modules), patch.object(draft, "_check_edit_admissions"), \
                patch.object(draft, "min_tokens", return_value=256):
            draft.install()
            spec = DFlash()
            spec.draft_model_config = NS(hf_config=NS(sliding_window=128))
            spec.vllm_config = NS(cache_config=NS())
            batch = NS(num_tokens=1024, has_prefill=True, num_reqs=1)
            args = (batch,) + (None,) * 10
            with patch.object(draft, "plan_prefill", side_effect=ValueError("planning")):
                with self.assertRaisesRegex(ValueError, "planning"):
                    spec.propose(*args)
                stock.assert_not_called()
                self.assertEqual(spec.propose(*args, dummy_run=True), "stock")
            with patch.object(draft, "plan_prefill", return_value=None):
                self.assertEqual(spec.propose(*args), "stock")
            draft._STATE["armed"] = False
            with self.assertRaisesRegex(RuntimeError, "changed"):
                spec.propose(*args)
            self.assertEqual(stock.call_count, 2)

    def test_paired_import_failure_propagates_even_without_strict(self):
        names = {"_PairedPatchFailure", "_PatchSkip", "_PatchAbsent", "_paired_hook", "_patch"}
        tree = ast.parse((PATCH / "sitecustomize.py").read_text())
        tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
        options = {"DSV41_PREFILL_MXFP8_CUDNN": "1", "DSV41_PREFILL_FAST_PAD": "1",
                   "DSV41_PREFILL_RS2": "1", "DSV41_MHC_PREFILL_FUSED": "1",
                   "DSV41_PREFILL_DSPARK_SLICE": "1", "DSV41_DECODER_REPLAY_ROWS": "2670"}
        scope = dict(os=NS(environ=options), sys=sys, _PATCH_STRICT=False)
        exec(compile(tree, "sitecustomize.py", "exec"), scope)
        with redirect_stderr(StringIO()):
            for name in ("prefill_dspark_slice", "decoder_replay", "mhc_prefill_rs2",
                         "prefill_mxfp8_cudnn_dense", "prefill_mxfp8_cudnn_woa", "prefill_cudnn_fast"):
                with self.subTest(name=name), self.assertRaises(scope["_PairedPatchFailure"]):
                    scope["_patch"](name, Mock(side_effect=RuntimeError()))
            options.clear()
            scope["_patch"]("prefill_dspark_slice", Mock(side_effect=RuntimeError()))


if __name__ == "__main__":
    unittest.main()
