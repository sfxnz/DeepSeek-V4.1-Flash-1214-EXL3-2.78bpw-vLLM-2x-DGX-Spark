# SPDX-License-Identifier: MIT
"""Optional TP2 resident subset for the 1214 DSpark proposal MoEs.

DSV41_DSPARK_RESIDENT is a list of three 128-bit hex masks separated by
colons. Expert i corresponds to bit i. The default loads every expert.
The full draft router still chooses three winners. Omitted routes contribute
zero, with no reweighting. The target and rejection sampler stay unchanged.

This integration targets the Apache-2.0 vLLM 179dd0fa9 DSpark loader,
Mxfp4MoEMethod and DeepGemmFP4Experts in the pinned image. See NOTICE.
"""
from __future__ import annotations

import functools
import os
import re
import threading
from contextlib import contextmanager

ENV = "DSV41_DSPARK_RESIDENT"
LOG_ENGAGED = "dsv41: DSpark direct resident"
LAYERS = 3
EXPERTS = 128
TOP_K = 3
HIDDEN = 5120
INTERMEDIATE = 1152
NAMES = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
MATRIX = HIDDEN * INTERMEDIATE
SIZES = (MATRIX, MATRIX // 2, MATRIX // 16, MATRIX // 32)
EXPERT_BYTES = sum(SIZES)
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.ffn\.experts(?:\.|$)")
CHECKPOINT = re.compile(r"mtp\.(\d+)\.ffn\.experts\.(\d+)\.w[123]\.(?:scale|weight)")


def parse_masks(raw: str) -> tuple[tuple[int, ...], ...]:
    if raw in ("", "0"):
        return ()
    parts = raw.split(":")
    if len(parts) != LAYERS or any(not re.fullmatch(r"[0-9a-fA-F]{32}", p) for p in parts):
        raise ValueError(f"{ENV} needs three colon-delimited 128-bit hex masks")
    masks = tuple(int(p, 16) for p in parts)
    if not all(masks):
        raise ValueError("Each DSpark layer needs at least one resident expert")
    return tuple(tuple(i for i in range(EXPERTS) if mask & (1 << i)) for mask in masks)


def _validate_parallel(parallel):
    if (parallel.tensor_parallel_size != 2 or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1 or parallel.enable_expert_parallel
            or getattr(parallel, "enable_eplb", False)
            or getattr(parallel, "prefill_context_parallel_size", 1) != 1
            or getattr(parallel, "decode_context_parallel_size", 1) != 1
            or getattr(parallel, "use_ubatching", False)):
        raise ValueError("DSpark resident masks require plain TP2")


def _agree(keeps, group):
    """Check the full mapping on CPU before either rank allocates draft slabs."""
    import torch

    if group.world_size != 2:
        raise ValueError("Expected a two-rank tensor-parallel group")
    local = torch.tensor([[i in keep for i in range(EXPERTS)] for keep in keeps],
                         dtype=torch.uint8, device="cpu")
    masks = [torch.empty_like(local) for _ in range(group.world_size)]
    torch.distributed.all_gather(masks, local, group=group.cpu_group)
    if not all(torch.equal(local, mask) for mask in masks):
        raise ValueError("Different DSpark expert masks on the two TP ranks")


def _runs(base, entries, alignment):
    """Keep adjacent aligned reads together and avoid reading omitted slabs."""
    run = []
    end = None
    for entry in entries:
        start = (base + entry[3]) // alignment * alignment
        if end is not None and start > end:
            yield run
            run = []
        run.append(entry)
        end = (base + entry[4] + alignment - 1) // alignment * alignment
    if run:
        yield run


class LoadPlan:
    """Scope three temporary loader hooks to the draft constructor's thread."""

    def __init__(self, keeps, first_layer):
        self.first_layer = first_layer
        self.slots = [{src: dst for dst, src in enumerate(keep)} for keep in keeps]
        self.loaded = [set() for _ in keeps]
        self.bound = {}
        self.owner = threading.get_ident()

    def validate(self):
        if len(self.bound) != LAYERS:
            raise ValueError("Expected exactly three allocated DSpark MoEs")
        for loaded, slots in zip(self.loaded, self.slots, strict=True):
            required = {(i, shard, scale) for i in slots for shard in ("w1", "w2", "w3")
                        for scale in (True, False)}
            if loaded != required:
                raise ValueError("Incomplete DSpark expert weights or scales")

    def _filter(self, previous):
        @functools.wraps(previous)
        def skip(name, *args, **kwargs):
            if threading.get_ident() == self.owner:
                match = CHECKPOINT.fullmatch(name)
                if match is not None and int(match[2]) not in self.slots[int(match[1])]:
                    return True
            return previous(name, *args, **kwargs)
        return skip

    def _split(self, previous, alignment):
        @functools.wraps(previous)
        def chunks(data_base, entries, file_size, *args, **kwargs):
            if (threading.get_ident() != self.owner or not entries
                    or not all(t[0].startswith("mtp.") for t in entries)):
                return previous(data_base, entries, file_size, *args, **kwargs)
            return [item for group in _runs(data_base, entries, alignment)
                    for item in previous(data_base, group, file_size, *args, **kwargs)]
        return chunks

    def _writer(self, index, previous):
        slots = self.slots[index]
        loaded = self.loaded[index]

        @functools.wraps(previous)
        def load(param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            slot = slots.get(expert_id)
            if slot is None:
                # A buffered or alternative loader can still visit a cold tensor.
                return False if return_success else None
            key = (expert_id, shard_id, weight_name.endswith("_scale"))
            if key in loaded:
                raise ValueError("Duplicate DSpark expert matrix")
            ok = previous(param, loaded_weight, weight_name, shard_id, slot, return_success=True)
            if not ok:
                raise ValueError("DSpark TP2 loader declined a retained matrix")
            loaded.add(key)
            return True if return_success else None
        return load

    def _create(self, previous):
        @functools.wraps(previous)
        def create(method, layer, num_experts, hidden_size, intermediate_size_per_partition,
                   params_dtype, **kwargs):
            if threading.get_ident() == self.owner:
                match = LAYER.search(layer.layer_name)
                shape = (num_experts, hidden_size, intermediate_size_per_partition)
                if match is None or shape != (EXPERTS, HIDDEN, INTERMEDIATE):
                    raise ValueError("Unexpected DSpark MXFP4 layer")
                index = int(match[1]) - self.first_layer
                if not 0 <= index < LAYERS or index in self.bound:
                    raise ValueError("Unexpected or duplicate DSpark layer index")
                self.bound[index] = id(layer)
                num_experts = len(self.slots[index])
                kwargs["weight_loader"] = self._writer(index, kwargs["weight_loader"])
            return previous(method, layer, num_experts, hidden_size, intermediate_size_per_partition,
                            params_dtype, **kwargs)
        return create

    @contextmanager
    def scoped(self, method, weights, direct):
        create = method.create_weights
        skip = weights.should_skip_weight
        chunks = direct._plan_chunks
        try:
            method.create_weights = self._create(create)
            weights.should_skip_weight = self._filter(skip)
            direct._plan_chunks = self._split(chunks, direct.ALIGN)
            yield
        finally:
            method.create_weights = create
            weights.should_skip_weight = skip
            direct._plan_chunks = chunks


def _lookup(keep, device):
    import torch

    # The extra entry also represents negative and positive padding sentinels.
    slots = [-1] * (EXPERTS + 1)
    for dst, src in enumerate(keep):
        slots[src] = dst
    return torch.tensor(slots, dtype=torch.int32, device=device)


def _wrap_kernel(stock, lookup, count):
    @functools.wraps(stock)
    def apply(hidden_states, w1, w2, topk_weights, topk_ids, activation,
              global_num_experts, expert_map, apply_router_weight_on_input,
              shared_experts=None, shared_experts_input=None):
        if (expert_map is not None or apply_router_weight_on_input or not topk_ids.dtype.is_signed
                or w1.size(0) != count or w2.size(0) != count
                or global_num_experts not in (EXPERTS, -1)):
            raise RuntimeError("DSpark routing contract changed after compaction")
        # group_pairs_kernel and DeepGEMM ep_scatter and ep_gather all skip
        # negative IDs. CUDA graph replay needs no host decision per route.
        ids = lookup[topk_ids.long().clamp(-1, EXPERTS)].to(dtype=topk_ids.dtype)
        return stock(hidden_states=hidden_states, w1=w1, w2=w2,
                     topk_ids=ids, topk_weights=topk_weights, activation=activation,
                     global_num_experts=count, expert_map=None,
                     apply_router_weight_on_input=False, shared_experts=shared_experts,
                     shared_experts_input=shared_experts_input)
    return apply


def _validate(layer, count):
    import torch
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import DeepGemmFP4Experts

    candidates = [m for m in layer.ffn.modules() if "w13_weight" in m._parameters]
    if len(candidates) != 1:
        raise ValueError("Expected one routed DSpark MoE per layer")
    routed = candidates[0]
    kernel = routed.quant_method.moe_kernel
    if (not isinstance(kernel.fused_experts, DeepGemmFP4Experts)
            or type(kernel.prepare_finalize).__name__ != "MoEPrepareAndFinalizeNoDPEPModular"
            or routed.expert_map is not None or routed.apply_router_weight_on_input
            or routed.global_num_experts != EXPERTS or routed.top_k != TOP_K
            or getattr(routed, "w13_bias", None) is not None
            or getattr(routed, "w2_bias", None) is not None):
        raise ValueError("Expected TP-only DSpark DeepGEMM FP4 experts")
    if (kernel.fused_experts.w1_scale is not routed.w13_weight_scale
            or kernel.fused_experts.w2_scale is not routed.w2_weight_scale):
        raise ValueError("DSpark kernel scale bindings changed")
    if (tuple(routed.w13_weight.shape) != (count, 2 * INTERMEDIATE, HIDDEN // 2)
            or tuple(routed.w2_weight.shape) != (count, HIDDEN, INTERMEDIATE // 2)
            or tuple(routed.w13_weight_scale.shape) != (count, 2 * INTERMEDIATE, HIDDEN // 128)
            or tuple(routed.w2_weight_scale.shape) != (count, HIDDEN, INTERMEDIATE // 128)):
        raise ValueError("Unexpected DSpark TP2 expert shape")
    for name, size in zip(NAMES, SIZES, strict=True):
        value = getattr(routed, name)
        scale = name.endswith("_scale")
        if (not value.is_cuda or value.device != routed.w13_weight.device
                or value.ndim != 3 or value.shape[0] != count
                or value.numel() != count * value.stride(0)
                or value.stride(0) * value.element_size() != size
                or value.untyped_storage().nbytes() != count * size
                or value.storage_offset() != 0
                # DeepGEMM consumes packed UE8M0 in MN-major order.
                or (scale and (value.dtype != torch.int32 or value.stride(1) != 1
                               or value.stride(2) != value.shape[1]))
                or (not scale and (value.dtype not in (torch.uint8, torch.int8)
                                   or not value.is_contiguous()))
                or value.requires_grad):
            raise ValueError(f"Unexpected packed TP2 DSpark storage for {name}")
    return routed


def _attach(draft, target, plan, keeps):
    plan.validate()
    if len(draft.model.layers) != LAYERS:
        raise ValueError("Unexpected DSpark layer count")
    layers = [_validate(layer, len(keep))
              for layer, keep in zip(draft.model.layers, keeps, strict=True)]
    pointers = {getattr(layer, name).data_ptr() for layer in layers for name in NAMES}
    if (len(pointers) != LAYERS * len(NAMES)
            or any(p.data_ptr() in pointers for p in target.parameters())):
        raise ValueError("DSpark experts share storage with another expert slab or the target")
    kernels = [layer.quant_method.moe_kernel for layer in layers]
    if (len({id(kernel) for kernel in kernels}) != LAYERS
            or any(plan.bound[index] != id(layer) for index, layer in enumerate(layers))):
        raise ValueError("Aliased or mismatched DSpark expert kernel")
    for routed, kernel, keep in zip(layers, kernels, keeps, strict=True):
        if len(keep) < EXPERTS:
            lookup = _lookup(keep, routed.w13_weight.device)
            kernel.apply = _wrap_kernel(kernel.apply, lookup, len(keep))


def install(env=None, spec_cls=None):
    env = os.environ if env is None else env
    keeps = parse_masks(env.get(ENV, ""))
    if not keeps:
        return "off"
    if env.get("DSV41_DSPARK_ROUTE_AUDIT") == "1":
        raise ValueError("Collect route calibration before enabling DSpark resident masks")
    if spec_cls is None:
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator as spec_cls
    stock = spec_cls.load_draft_model
    if getattr(stock, "_dsv41_resident", False):
        return "already installed"

    @functools.wraps(stock)
    def load_draft_model(self, target_model, *args, **kwargs):
        import odirect_loader
        from vllm.distributed import get_tp_group
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
        from vllm.model_executor.model_loader import weight_utils

        _validate_parallel(self.vllm_config.parallel_config)
        group = get_tp_group()
        _agree(keeps, group)
        plan = LoadPlan(keeps, self.draft_model_config.hf_config.num_hidden_layers)
        with plan.scoped(Mxfp4MoEMethod, weight_utils, odirect_loader):
            draft = stock(self, target_model, *args, **kwargs)
        _attach(draft, target_model, plan, keeps)
        counts = tuple(map(len, keeps))
        saved = (EXPERTS * LAYERS - sum(counts)) * EXPERT_BYTES
        print(f"{LOG_ENGAGED} rank={group.rank_in_group} keep={counts} "
              f"payload_saved_bytes={saved} matrices={sum(map(len, plan.loaded))}", flush=True)
        return draft

    load_draft_model._dsv41_resident = True
    spec_cls.load_draft_model = load_draft_model
    return "armed"
