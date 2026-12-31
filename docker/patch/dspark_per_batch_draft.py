#!/usr/bin/env python3
"""Per-batch DSpark draft width matching dynamic SD tiers (DSV41_DSPARK_PER_BATCH_DRAFT=1).

When NUM_SPECULATIVE_TOKENS_PER_BATCH is configured (e.g. 1-2:5,3-4:3), stock
vLLM's AsyncScheduler sets request.spec_token_ids to k_c = dynamic_sd_lookup[num_reqs]
for the next step (5 at C1-C2, 3 at C3-C4), so columns k_c..k_max-1 drafted by
DSpark are discarded immediately. Yet stock DSparkSpeculator still runs all
k_max=5 query rows per request (M=20 at C4, ~8.5 ms in MoE + 5 Markov steps)
instead of k_c=3 (M=12, ~4.5 ms + 3 Markov steps), wasting ~4.8 ms/step on C4.

This patch makes DSparkSpeculator draft exactly k_c = dynamic_sd_lookup[num_reqs]
tokens per request:
  1. Filters DFlashCudaGraphManager capture descriptors to the (s, s*k_c)
     pairs whose draft width is in the compiled capture list (for the default
     priority concurrency list, 4 draft graphs at 4 seqs: (1,5),(2,10),(3,9),
     (4,12); at a wider MAX_NUM_SEQS only the captured widths are kept, never
     one graph per request slot), saving capture time and VRAM.
  2. Runs prepare_dflash_inputs, attention metadata, and FULL graph dispatch at
     uniform_token_count = k_c for each batch size s.
  3. Runs _sample_sequential / _sample_sequential_topk for n_spec = k_c steps
     using precomputed anchor indices for k_c. Clear unused token and confidence
     columns and trim synchronous scheduler proposals to the active tier.
  4. Keeps k_max during dummy_run memory profiling so VRAM headroom stays conservative.

DSV41_DSPARK_TIER_FAST=1 lets greedy tiers use the installed per-shard
top-k and Markov fast path. A missing or disarmed hook, a reduced draft
vocabulary or probabilistic drafting keeps this module's width-aware sampler.
"""

from __future__ import annotations

import functools
import os
from itertools import groupby

ENV_FLAG = "DSV41_DSPARK_PER_BATCH_DRAFT"
ENV_TIER_FAST = "DSV41_DSPARK_TIER_FAST"
LOG_ENGAGED = "dsv41: dspark per-batch draft armed"
LOG_DISARMED = "dsv41: dspark per-batch draft DISABLED ->"


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def captured_concurrency(lookup, capture_sizes, max_num_reqs: int) -> list[int]:
    """Batch sizes whose per-batch draft width is in the compiled capture list.

    run.sh targets the priority concurrency levels (default 1-4) and emits
    s * k_s for each of them, so only those pairs get draft FULL graphs. Other
    batch sizes bucket into a larger captured descriptor with the same tier k
    or run eager; concurrency is not capped.
    """
    caps = {int(x) for x in (capture_sizes or ())}
    out: list[int] = []
    n = min(int(max_num_reqs), len(lookup) - 1)
    for s in range(1, n + 1):
        k_c = int(lookup[s])
        if k_c >= 1 and s * k_c in caps:
            out.append(s)
    return out


def draft_lookup_plan(
    spec,
    *,
    max_num_reqs: int,
    k_max: int,
    num_query_per_req,
    sample_from_anchor: bool,
    build_lookup,
) -> tuple[list[int], bool]:
    """Resolve the per-slot draft width lookup and whether only graph filtering is active.

    Returns ``(lookup, filter_only)``.  A dynamic schedule whose tiers vary below
    k_max gets the real per-slot lookup.  Uniform/stock drafting, or a schedule
    with no variation, still needs a lookup so init_cudagraph_manager can filter
    draft FULL graphs to the target capture sizes; ``filter_only`` tells the
    draft/propose paths to keep stock execution for that case.
    """
    dynamic = bool(
        spec is not None
        and spec.uses_dynamic_speculative_decoding()
        and sample_from_anchor
    )
    if dynamic:
        try:
            cand = build_lookup(
                spec.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=int(max_num_reqs),
                vllm_num_speculative_tokens=int(k_max),
            )
            if (len(cand) != max_num_reqs + 1
                    or not all(1 <= int(k) <= k_max for k in cand[1:])):
                raise RuntimeError("malformed dynamic draft schedule")
            if len(set(int(k) for k in cand[1:])) > 1:
                return [int(k) for k in cand], False
        except Exception as exc:
            # A local uniform fallback could execute a different width or
            # change a full-logits gather into a candidate gather.
            print(f"{LOG_DISARMED} schedule lookup failed ({type(exc).__name__})", flush=True)
            raise
    k_uniform = int(num_query_per_req if num_query_per_req is not None else k_max)
    return [0] + [k_uniform] * int(max_num_reqs), True


def _install_sync_tier_guard() -> None:
    """Keep the V2 runner's fixed-width buffers private to the worker.

    In sync mode DraftTokensHandler returns every column as either an ID
    (structured batches) or a placeholder. The scheduler uses the whole
    list as the next verify width. Trim using the proposing batch, before
    requests can finish or be reordered. Only full tiers support wide tails.
    """
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    take = GPUModelRunner.take_draft_token_ids
    if getattr(take, "_dsv41_sync_tiers", False):
        return

    @functools.wraps(take)
    def take_draft_token_ids(self):
        result = take(self)
        if result is None or self.scheduler_config.async_scheduling:
            return result
        spec = self.speculator
        lookup = getattr(spec, "_dsv41_pbd_lookup", None)
        count = len(result.req_ids)
        if lookup is not None and not spec._dsv41_pbd_filter_only and 0 < count < len(lookup):
            width = lookup[count]
            if width < spec._dsv41_pbd_max_k:
                for tokens in result.draft_token_ids:
                    del tokens[width:]
        return result

    take_draft_token_ids._dsv41_sync_tiers = True
    GPUModelRunner.take_draft_token_ids = take_draft_token_ids


def install(env=None) -> str:
    env = os.environ if env is None else env
    if not enabled(env):
        return "off"

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if getattr(DSparkSpeculator.__init__, "_dsv41_pbd", False):
        return "already installed"

    stock_init = DSparkSpeculator.__init__
    stock_init_cg = DSparkSpeculator.init_cudagraph_manager
    stock_propose = DSparkSpeculator.propose
    stock_generate_draft = DSparkSpeculator._generate_draft
    tier_fast = env.get(ENV_TIER_FAST, "0") == "1"
    expect_local_topk = int(env.get("DSV41_DSPARK_LOCAL_TOPK", "") or "0") > 0
    logged_widths: set[int] = set()

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        self._dsv41_pbd_lookup: list[int] | None = None
        self._dsv41_pbd_anchors: dict[int, object] = {}
        self._dsv41_pbd_max_k: int = int(self.num_speculative_steps)
        self._dsv41_pbd_active_k: int = int(self.num_speculative_steps)
        self._dsv41_pbd_filter_only: bool = False

        lookup, filter_only = draft_lookup_plan(
            self.speculative_config,
            max_num_reqs=self.max_num_reqs,
            k_max=self._dsv41_pbd_max_k,
            num_query_per_req=getattr(self, "num_query_per_req", self._dsv41_pbd_max_k),
            sample_from_anchor=bool(getattr(self, "sample_from_anchor", False)),
            build_lookup=build_dynamic_sd_schedule_lookup,
        )
        self._dsv41_pbd_lookup = lookup
        self._dsv41_pbd_filter_only = filter_only
        if not filter_only:
            import torch

            scheduler = getattr(getattr(self, "vllm_config", None), "scheduler_config", None)
            if scheduler is not None and not scheduler.async_scheduling:
                _install_sync_tier_guard()
            for k in sorted(set(lookup[1:])):
                self._dsv41_pbd_anchors[k] = (
                    torch.arange(self.max_num_reqs, dtype=torch.int64, device=self.device) * k
                )
            tiers_desc = ",".join(f"{s}:{lookup[s]}" for s in range(1, self.max_num_reqs + 1))
            print(f"dsv41: dspark per-batch draft armed (tiers={tiers_desc})", flush=True)
        else:
            # Uniform/stock drafting. Still filter the draft FULL graphs to the
            # target capture sizes: stock builds one descriptor per request slot
            # (1..max_num_reqs), so raising MAX_NUM_SEQS from 4 to 16 captures
            # 16 draft graphs and can exhaust UMA. Filtering keeps only the
            # levels whose s*k draft width was requested by the main config.
            k_uniform = lookup[1] if len(lookup) > 1 else self._dsv41_pbd_max_k
            print(
                "dsv41: dspark per-batch draft armed (filter-only, "
                f"uniform k={k_uniform}, max_num_reqs={self.max_num_reqs})",
                flush=True,
            )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        stock_init_cg(self, cudagraph_mode)
        lookup = getattr(self, "_dsv41_pbd_lookup", None)
        mgr = getattr(self, "query_cudagraph_manager", None)
        if lookup is None or mgr is None or not mgr.needs_capture():
            return
        # Restrict FULL draft capture descriptors to the exact (s, s*k_c, k_c) pairs.
        full_descs = mgr._capture_descs.get(CUDAGraphMode.FULL)
        if not full_descs:
            return
        sizes = getattr(self.vllm_config.compilation_config, "cudagraph_capture_sizes", None)
        if sizes is None:
            return
        levels = captured_concurrency(lookup, sizes, self.max_num_reqs)
        wanted = []
        for num_active_loras in mgr.lora_capture_cases:
            for s in levels:
                k_c = lookup[s]
                wanted.append(
                    BatchExecutionDescriptor(
                        cg_mode=CUDAGraphMode.FULL,
                        num_tokens=s * k_c,
                        num_reqs=s,
                        uniform_token_count=k_c,
                        num_active_loras=num_active_loras,
                    )
                )
        wanted.sort(key=lambda d: d.num_tokens, reverse=True)
        if wanted:
            mgr._capture_descs[CUDAGraphMode.FULL] = wanted
        else:
            # An explicit plan with no matching width must not restore
            # stock FULL capture for all request slots. needs_capture()
            # checks for mode keys, even if their descriptors are empty.
            mgr._capture_descs.pop(CUDAGraphMode.FULL)
        # Rebuild _candidates cleanly from the filtered _capture_descs.
        mgr._candidates.clear()
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
            mode_descs = tuple(reversed(mgr._capture_descs.get(mode, [])))
            for num_active_loras in mgr.lora_capture_cases:
                lora_descs = [d for d in mode_descs if d.num_active_loras == num_active_loras]
                current_range_start = 0
                for num_tokens, group in groupby(lora_descs, lambda d: d.num_tokens):
                    matching = list(group)
                    for i in range(current_range_start, num_tokens + 1):
                        key = (i, num_active_loras)
                        mgr._candidates.setdefault(key, []).extend(matching)
                    current_range_start = num_tokens + 1

    def _sample_with_k(self, num_reqs: int, head_hidden, n_spec: int) -> None:
        import torch

        # Bypass the uniform _sample_sequential wrapper. Its fallback uses the
        # configured k_max, which can exceed the rows of a captured descriptor.
        if (n_spec not in self._dsv41_pbd_anchors and n_spec in self._dsv41_pbd_lookup[1:]):
            raise RuntimeError("missing DSpark anchor for configured draft tier")
        if tier_fast and self.draft_logits is None and n_spec in self._dsv41_pbd_anchors:
            try_sample = getattr(self, "_dsv41_try_sample_local_topk", None)
            if try_sample is None and expect_local_topk:
                raise RuntimeError("missing DSpark local topk hook for configured draft tier")
            if try_sample is not None and try_sample(num_reqs, head_hidden, n_spec):
                if n_spec not in logged_widths:
                    logged_widths.add(n_spec)
                    print(f"dsv41: dspark tier fast engaged (k={n_spec}, batch={num_reqs})", flush=True)
                return

        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        anchor_idx = self._dsv41_pbd_anchors.get(n_spec, self._anchor_idx)
        prev = self.input_buffers.input_ids[anchor_idx[:num_reqs]]

        if self._draft_topk is not None:
            base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
            base_logits.fill_(float("-inf"))
            for i in range(n_spec):
                markov_embed = self.model.markov_embed(prev)
                if self.enable_adaptive_verification:
                    confidence_markov_embeds.append(markov_embed)
                logits_i = self.model.apply_markov_bias_gathered(
                    markov_embed,
                    base_logits[:, i],
                    base_values[:, i],
                    draft_indices[:, i],
                )
                draft_sampled_i = self._sample_logits(logits_i, idx_map[:, i], sample_pos[:, i], i)
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i
        else:
            for i in range(n_spec):
                markov_embed = self.model.markov_embed(prev)
                if self.enable_adaptive_verification:
                    confidence_markov_embeds.append(markov_embed)
                bias = self.model.markov_bias(markov_embed)
                logits_i = base_logits[:, i] + bias
                draft_sampled_i = self._sample_logits(logits_i, idx_map[:, i], sample_pos[:, i], i)
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i

        if self.enable_adaptive_verification:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs, :n_spec] = confidence.view(num_reqs, n_spec)

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        lookup = getattr(self, "_dsv41_pbd_lookup", None)
        if lookup is None or getattr(self, "_dsv41_pbd_filter_only", False):
            return stock_generate_draft(
                self,
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
        n_spec = num_tokens_padded // num_reqs if num_reqs > 0 else self._dsv41_pbd_max_k
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        _sample_with_k(self, num_reqs, head_hidden, n_spec)
        # V2 copies full rows to request state, including mixed structured
        # batches. Never expose a previous request's tokens or confidence.
        if n_spec < self._dsv41_pbd_max_k:
            self.draft_tokens[:num_reqs, n_spec:].zero_()
            if self.enable_adaptive_verification:
                self.draft_token_confidence_probs[:num_reqs, n_spec:].zero_()

    def propose(self, input_batch, *args, **kwargs):
        lookup = getattr(self, "_dsv41_pbd_lookup", None)
        if lookup is None or getattr(self, "_dsv41_pbd_filter_only", False):
            return stock_propose(self, input_batch, *args, **kwargs)
        dummy_run = bool(kwargs.get("dummy_run", False))
        skip_attn = bool(kwargs.get("skip_attn_for_dummy_run", False))
        num_reqs = input_batch.num_reqs
        if (dummy_run and skip_attn) or not (1 <= num_reqs < len(lookup)):
            k_c = self._dsv41_pbd_max_k
        else:
            k_c = lookup[num_reqs]
        prev_q = self.num_query_per_req
        prev_s = self.num_speculative_steps
        self.num_query_per_req = k_c
        self.num_speculative_steps = k_c
        try:
            return stock_propose(self, input_batch, *args, **kwargs)
        finally:
            self.num_query_per_req = prev_q
            self.num_speculative_steps = prev_s

    __init__._dsv41_pbd = True
    DSparkSpeculator.__init__ = __init__
    DSparkSpeculator.init_cudagraph_manager = init_cudagraph_manager
    DSparkSpeculator._generate_draft = _generate_draft
    DSparkSpeculator.propose = propose
    return "hooks bound to DSparkSpeculator"
