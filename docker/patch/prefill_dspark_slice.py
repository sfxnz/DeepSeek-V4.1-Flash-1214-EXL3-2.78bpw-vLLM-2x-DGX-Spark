"""Prefill DSpark context-KV slicing + intermediate-chunk draft skip (DSV41_PREFILL_DSPARK_SLICE=1).

In stock vLLM (dflash/speculator.py:346-428), DSpark runs combine_hidden_states
(main_proj: [T, 15360] x [15360, 5120] -> ~26 ms at T=8188), 3x SWA KV projections
(~21 ms), and draft generation + lm_head (~15 ms) on EVERY chunk of a multi-chunk
prefill, even intermediate chunks where num_sampled == 0.

DSpark reads a 128-token context window. Preserve the union of:
  1. For every periodic retention boundary B, write [B-128, B+64) across
     every intersecting chunk, including the EAGLE peek block.
  2. The trailing sliding_window (128) positions of the chunk itself:
     [max(pos_start, pos_end - W), pos_end).
     (Essential for BOTH the final chunk's decode start AND intermediate chunks whose
      end e.g. 8188 feeds a retention boundary like 8192 in the next chunk!)
  3. The prompt-end and shared-prefix junction windows. For each aligned
     boundary P the scheduler can also return P-128 (prefix_end_fallback).
     Write [P-256, P+64) across all intersecting chunks, even when periodic
     checkpoints are disabled. A hit at P drops the peek, but e15 can
     reuse it by hash as a window block at P+128.
  4. All rows on dense retention or resumed generation, where the reply
     retention patch may make every generated block reachable.
  5. With DSV41_PREFIX_EDIT_REPLAY=1, [B-128,B+64) for each additional
     prompt-end checkpoint. Use the scheduler's exact same boundaries.

Additionally, when ALL requests in the batch are strictly intermediate prefill chunks
(num_computed + num_sched < prefill_len -> zero sampled tokens this step), we skip
_build_draft_attn_metadata + _generate_draft + lm_head + Markov sampling completely
and return self.draft_tokens[:num_reqs] immediately after storing the sliced context KV.

An ordinary intermediate 8188-row chunk starting at zero needs 320 rows.
The plan uses CPU arrays only. Dummy runs, profiling, graph capture and
unknown cache boundaries take the stock path.

Attribution (AGENTS.md Sec 8):
  - Hooks vLLM DFlashSpeculator.propose (vllm-project/vllm, Apache-2.0).

Top-level imports are stdlib only.
"""

from __future__ import annotations

import os
from typing import Any

LOG_ENGAGED = "dsv41: prefill dspark slice engaged"
LOG_DISARMED = "dsv41: prefill dspark slice DISABLED ->"
LOG_EDIT_ARMED = "dsv41: prefix edit draft armed"
LOG_EDIT_VALIDATED = "dsv41: prefix edit draft validated"
LOG_EDIT_ENGAGED = "dsv41: prefix edit draft engaged"

ENV = "DSV41_PREFILL_DSPARK_SLICE"
ENV_MIN_TOKENS = "DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS"
DEFAULT_MIN_TOKENS = 256
_LOCAL_WARMUP_REQUEST = None

_STATE: dict[str, Any] = {
    "armed": False,
    "logged": False,
    "min_tokens": DEFAULT_MIN_TOKENS,
    "chunks_sliced": 0,
    "drafts_skipped": 0,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def min_tokens(env=None) -> int:
    env = os.environ if env is None else env
    val = int(env.get(ENV_MIN_TOKENS, "") or DEFAULT_MIN_TOKENS)
    if val < 1:
        raise ValueError(f"{ENV_MIN_TOKENS}={val} must be >= 1")
    return val


def compute_keep_indices(
    query_start_loc_np,
    num_computed_tokens_np,
    prefill_len_np,
    num_reqs: int,
    num_target_tokens: int,
    *,
    sliding_window: int = 128,
    retention_interval: int | None = 4096,
    prefix_boundaries=None,
    edit_tail: int = 0,
) -> tuple[list[int], bool]:
    """Compute sorted batch-row indices to retain for DSpark SWA context KV + all_intermediate flag.

    Args:
        query_start_loc_np: [num_reqs + 1] cumulative token offsets into batch.
        num_computed_tokens_np: [num_reqs] tokens already computed BEFORE this step
            (note: input_batch.num_computed_tokens_np holds pre-step computed count).
        prefill_len_np: [num_reqs] total prefill length per request.
        num_reqs: active requests in batch.
        num_target_tokens: total active target tokens in batch.
        sliding_window: DSpark SWA window (128).
        retention_interval: periodic checkpoint interval (None dense, 0 no periodic checkpoints).
        prefix_boundaries: (original prompt lengths, raw shared junctions) in
            batch order. Standalone callers can omit this for fresh prompts
            without a junction. The runtime only slices with known boundaries.
        edit_tail: Exact CED rows available for extra prompt-end checkpoints.

    Returns:
        (keep_indices, all_intermediate_prefill)
          - keep_indices: sorted list of unique row indices in [0, num_target_tokens).
          - all_intermediate_prefill: True iff EVERY request in the batch has
            pos_end < prefill_len_np[r] (no token is sampled on this step).
    """
    keep_ranges: list[tuple[int, int]] = []
    all_intermediate = num_reqs > 0

    for r in range(num_reqs):
        q0 = int(query_start_loc_np[r])
        q1 = int(query_start_loc_np[r + 1])
        n_sched = q1 - q0
        if n_sched <= 0:
            continue

        pos_start = int(num_computed_tokens_np[r])
        pos_end = pos_start + n_sched
        p_len = int(prefill_len_np[r])
        if pos_end >= p_len:
            all_intermediate = False

        prompt_len, junction = (p_len, 0) if prefix_boundaries is None else (
            int(prefix_boundaries[0][r]), int(prefix_boundaries[1][r])
        )
        # A resumed request can also prefill generated tokens. Prefix reply
        # retention makes those blocks reachable independently of checkpoints.
        if (n_sched <= sliding_window or retention_interval is None or
                p_len != prompt_len or junction < 0 or pos_end > p_len or
                (edit_tail and (sliding_window != 128 or junction >= prompt_len))):
            keep_ranges.append((q0, q1))
            continue

        req_spans: list[tuple[int, int]] = []
        # 1) Preserve every cacheable periodic window and its peek, including
        # when pos_start lies inside the previous boundary's peek block.
        peek = sliding_window // 2
        if retention_interval > 0:
            first_k = max(1, pos_start // retention_interval)
            b = first_k * retention_interval
            while b < pos_end + sliding_window:
                lo_pos = max(pos_start, b - sliding_window)
                hi_pos = min(pos_end, b + peek)
                if lo_pos < hi_pos:
                    req_spans.append((q0 + (lo_pos - pos_start), q0 + (hi_pos - pos_start)))
                b += retention_interval

        # 2) Always keep the trailing sliding_window positions of this request's chunk
        #    (covers decode start on final chunk AND cross-chunk SWA tail for next chunk's checkpoint).
        tail_lo = max(pos_start, pos_end - sliding_window)
        req_spans.append((q0 + (tail_lo - pos_start), q1))

        # 3) Prefix-end replay and junction fallback. At N=4041, the regular
        # hit is P=3968 and the fallback is 3840. A trailing 128 alone writes
        # [3913,4041), missing most of the former and all of the latter.
        for boundary in (prompt_len - 1, junction):
            aligned = (boundary // sliding_window) * sliding_window
            first = max(pos_start, aligned - 2 * sliding_window)
            if not aligned:
                continue
            end = min(pos_end, aligned + peek)
            if first < end:
                req_spans.append((q0 + first - pos_start, q0 + end - pos_start))

        # 4) A chunk may begin inside a checkpoint or its peek. Clip in
        # request coordinates before mapping to the packed batch.
        if edit_tail and pos_end > prompt_len - edit_tail:
            from prefix_end_fallback import edit_boundaries

            for b in edit_boundaries(prompt_len, edit_tail):
                first, end = max(pos_start, b - sliding_window), min(pos_end, b + peek)
                if first < end:
                    req_spans.append((q0 + first - pos_start, q0 + end - pos_start))

        # Merge overlapping/adjacent spans within this request.
        req_spans.sort()
        for a, b_idx in req_spans:
            a = max(q0, min(a, num_target_tokens))
            b_idx = max(a, min(b_idx, num_target_tokens))
            if b_idx <= a:
                continue
            if keep_ranges and a <= keep_ranges[-1][1]:
                keep_ranges[-1] = (keep_ranges[-1][0], max(keep_ranges[-1][1], b_idx))
            else:
                keep_ranges.append((a, b_idx))

    keep_indices: list[int] = []
    for a, b_idx in keep_ranges:
        keep_indices.extend(range(a, b_idx))
    return keep_indices, all_intermediate


def plan_prefill(input_batch, cache_config, window: int, *, edit_tail: int = 0):
    """Return None when the pinned 128-aligned hit geometry is unavailable."""
    from decoder_replay import BATCH_PREFIX_ATTR

    boundaries = getattr(input_batch, BATCH_PREFIX_ATTR, None)
    retention = getattr(cache_config, "prefix_cache_retention_interval", None)
    if (boundaries is None or window != 128 or retention is None
            or getattr(cache_config, "block_size", None) != 64):
        return None
    retention = int(retention)
    if retention < 0 or retention % window:
        return None
    return compute_keep_indices(
        input_batch.query_start_loc_np,
        input_batch.num_computed_tokens_np,
        input_batch.prefill_len_np,
        int(input_batch.num_reqs),
        int(input_batch.num_tokens),
        sliding_window=window,
        retention_interval=retention,
        prefix_boundaries=boundaries,
        edit_tail=edit_tail,
    )


def install_edit_warmup() -> str:
    """Identify synthetic requests only in the worker's local V2 warmup module."""
    import sys

    from prefix_end_fallback import edit_rows_from_env

    global _LOCAL_WARMUP_REQUEST
    if not edit_rows_from_env():
        return "off"
    from vllm.v1.core.sched.output import NewRequestData

    warmup = sys.modules["vllm.v1.worker.gpu.warmup"]
    if _LOCAL_WARMUP_REQUEST is not None and warmup.NewRequestData is _LOCAL_WARMUP_REQUEST:
        return "already installed"
    if warmup.NewRequestData is not NewRequestData:
        raise RuntimeError("Unexpected V2 warmup NewRequestData binding")

    # warmup_kernels uses from_request. The mixed warmup constructs it directly.
    # Both are local. A transported scheduler request can never acquire this type.
    class LocalWarmupRequest(NewRequestData):
        pass

    _LOCAL_WARMUP_REQUEST = warmup.NewRequestData = LocalWarmupRequest
    return "local V2 warmup requests use the complete draft context"


def _edit_draft_groups_valid(speculator) -> bool:
    """All draft KV writes must target the pinned SWA shape, including the EAGLE group."""
    from vllm.v1.kv_cache_interface import SlidingWindowSpec, iter_layer_specs

    groups = speculator.kv_cache_config.kv_cache_groups
    ids = set(speculator.draft_kv_cache_group_ids)
    eagle = {i for i, group in enumerate(groups) if group.is_eagle_group}
    if not eagle or not eagle <= ids or not ids.issubset(range(len(groups))):
        return False
    for i in ids:
        specs = tuple(iter_layer_specs(groups[i].kv_cache_spec))
        if not specs or any(not isinstance(s, SlidingWindowSpec) or s.sliding_window != 128
                            or s.block_size != 64 for s in specs):
            return False
    return True


def _check_edit_admissions(rows: int, minimum: int) -> None:
    """Reject a scheduler/worker disagreement before any sliced KV writes.

    Check even a locally disabled rank. The default adds no request state,
    cached blocks, per-token checks or device buffers.
    """
    import functools

    import decoder_replay as dr
    from prefix_end_fallback import EDIT_ATTR, EDIT_ENV, edit_admission, edit_contract, edit_tail

    add = dr.ReplayRunner.add_request
    if hasattr(add, EDIT_ATTR):
        if getattr(add, EDIT_ATTR) != (rows, minimum):
            raise RuntimeError(f"{EDIT_ENV} changed after installation")
        return

    def worker_contract(runner):
        if ((runner.rows, runner.cut, runner.after, runner.window, runner.mode, runner.anchor_len)
                != (rows, 20, 19, 128, "exact", dr.anchor_rows(128, 19)) or runner.disarmed is not None):
            raise RuntimeError(f"{EDIT_ENV} draft worker replay geometry changed or disabled")
        return edit_contract(runner.vllm_config, rows, minimum)

    @functools.wraps(add)
    def add_request(self, req_index, new_req_data):
        stamp = getattr(new_req_data, EDIT_ATTR, None)
        if not rows and stamp is None:
            return add(self, req_index, new_req_data)
        if not rows:
            raise RuntimeError(f"{EDIT_ENV} enabled only on scheduler")
        if not hasattr(self, EDIT_ATTR):
            setattr(self, EDIT_ATTR, {})
        slots = getattr(self, EDIT_ATTR)
        slots.pop(req_index, None)
        if type(new_req_data) is _LOCAL_WARMUP_REQUEST:
            result = add(self, req_index, new_req_data)
            slots[req_index] = (new_req_data.req_id, _LOCAL_WARMUP_REQUEST)
            return result
        if stamp != edit_admission(new_req_data, worker_contract(self)):
            raise RuntimeError(f"{EDIT_ENV} scheduler and draft worker disagree on CED admission")
        result = add(self, req_index, new_req_data)
        slots[req_index] = stamp
        return result

    if rows:
        share = dr.ReplayRunner.share_prefix_boundaries
        tail = edit_tail(rows)
        validated = False

        @functools.wraps(share)
        def share_prefix_boundaries(self, input_batch):
            nonlocal validated
            setattr(input_batch, EDIT_ATTR, None)
            setattr(input_batch, dr.BATCH_PREFIX_ATTR, None)
            share(self, input_batch)
            bounds = getattr(input_batch, dr.BATCH_PREFIX_ATTR, None)
            # Expose the batch only after every slot matches. A small prefill
            # runs the CED target even when the draft uses its stock path.
            setattr(input_batch, dr.BATCH_PREFIX_ATTR, None)
            if not input_batch.num_reqs:
                return
            # V2 re-adds resumed requests. A cached continuation uses the
            # original slot, possibly in a new batch order. Only a completely
            # local warmup batch can bypass validation and use the stock store.
            slots = getattr(self, EDIT_ATTR, {})
            config = worker_contract(self)
            synthetic = 0
            for r in range(input_batch.num_reqs):
                slot = int(input_batch.idx_mapping_np[r])
                req_id = input_batch.req_ids[r]
                stamp = slots.get(slot)
                if _LOCAL_WARMUP_REQUEST and stamp == (req_id, _LOCAL_WARMUP_REQUEST):
                    synthetic += 1
                    continue
                if bounds is None:
                    raise RuntimeError(f"{EDIT_ENV} missing CED batch boundaries")
                n, j = int(bounds[0][r]), int(bounds[1][r])
                hit, keeps = int(self.hit[slot]), bool(self.keeps[slot])
                plan = (dr.frontier(n, hit, keeps, rows, tail), int(self.anchor[slot]))
                if stamp != (req_id, n, j, hit, keeps, plan, config):
                    raise RuntimeError(f"{EDIT_ENV} stale or missing CED slot admission")
            if synthetic:
                if synthetic != input_batch.num_reqs:
                    raise RuntimeError(f"{EDIT_ENV} mixed warmup and scheduler requests")
                setattr(input_batch, EDIT_ATTR, _LOCAL_WARMUP_REQUEST)
                return
            setattr(input_batch, dr.BATCH_PREFIX_ATTR, bounds)
            setattr(input_batch, EDIT_ATTR, config)
            if not validated:
                validated = True
                print(f"{LOG_EDIT_VALIDATED} W={rows} exact_tail={tail} "
                      f"retention={config[1]} min_tokens={minimum}", flush=True)

        dr.ReplayRunner.share_prefix_boundaries = share_prefix_boundaries

    setattr(add_request, EDIT_ATTR, (rows, minimum))
    dr.ReplayRunner.add_request = add_request


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        _STATE["armed"] = False
        print(f"dsv41: prefill dspark slice DISABLED -> stock propose ({reason})", flush=True)  # LOG_DISARMED


def install() -> str:
    """Wrap DFlashSpeculator.propose to slice large prefill chunks to SWA checkpoint+tail windows."""
    import inspect
    import torch
    from prefix_end_fallback import EDIT_ATTR, EDIT_ENV, edit_contract, edit_rows_from_env, edit_tail
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
    from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        DFlashSpeculator,
        prepare_dflash_inputs,
    )

    rows = edit_rows_from_env()
    tail = edit_tail(rows) if rows else 0
    minimum = min_tokens()
    cls = DFlashSpeculator
    if getattr(cls.propose, "_dsv41_prefill_dspark_slice", False):
        if getattr(cls.propose, EDIT_ATTR, None) != ((rows, minimum) if rows else None):
            raise RuntimeError(f"{EDIT_ENV} changed after installation")
        return "already installed"

    orig_propose = cls.propose
    sig_params = tuple(inspect.signature(orig_propose).parameters)
    required = ("self", "input_batch", "last_hidden_states", "aux_hidden_states", "dummy_run")
    if any(p not in sig_params for p in required):
        raise RuntimeError(f"DFlashSpeculator.propose signature drift: {sig_params}")

    _check_edit_admissions(rows, minimum)
    edit_logged = False
    _STATE["armed"] = True
    _STATE["min_tokens"] = minimum

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync=None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs=None,
        is_profile: bool = False,
    ):
        nonlocal edit_logged
        num_target_tokens = int(input_batch.num_tokens)
        if not _STATE["armed"] or _STATE["min_tokens"] != minimum:
            raise RuntimeError("draft slice settings changed after installation")
        if (
            dummy_run
            or skip_attn_for_dummy_run
            or is_profile
            or num_target_tokens < _STATE["min_tokens"]
            or torch.cuda.is_current_stream_capturing()
            or not getattr(input_batch, "has_prefill", False)
            or (rows and _LOCAL_WARMUP_REQUEST is not None
                and getattr(input_batch, EDIT_ATTR, None) is _LOCAL_WARMUP_REQUEST)
        ):
            return orig_propose(
                self, input_batch, attn_metadata, slot_mappings,
                last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync=dp_sync, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs, is_profile=is_profile,
            )

        # Keep stock drafting for known unsupported geometry. A local
        # planning exception must not enter TP draft while its peer skips.
        num_reqs = int(input_batch.num_reqs)
        hf_cfg = getattr(self.draft_model_config, "hf_config", None)
        configured = getattr(hf_cfg, "sliding_window", None)
        if rows:
            config = edit_contract(self.vllm_config, rows, minimum)
            if (getattr(input_batch, EDIT_ATTR, None) != config or configured != 128
                    or not _edit_draft_groups_valid(self)):
                raise RuntimeError(f"{EDIT_ENV} unverified draft batch, checkpoint settings or SWA groups")
        window = int(configured or 128)
        cache_config = self.vllm_config.cache_config
        plan = plan_prefill(input_batch, cache_config, window, edit_tail=tail)
        if rows and plan is None:
            raise RuntimeError(f"{EDIT_ENV} missing draft boundaries")
        extra_rows = 0
        if tail and not edit_logged and plan is not None:
            base = plan_prefill(input_batch, cache_config, window)
            if base is not None:
                extra_rows = len(plan[0]) - len(base[0])

        if plan is None or (len(plan[0]) >= num_target_tokens and not plan[1]):
            return orig_propose(
                self, input_batch, attn_metadata, slot_mappings,
                last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync=dp_sync, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs, is_profile=is_profile,
            )

        keep_list, all_intermediate = plan
        num_query_tokens = num_reqs * self.num_query_per_req
        max_seq_len = int(input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item())
        self.draft_max_seq_len = min(max_seq_len + self.num_query_per_req, self.max_model_len)

        # Prepare context_positions and _context_slot_mappings via stock Triton kernel (~15 us)
        # BEFORE slicing hidden states, so slot mappings match target positions identically.
        assert self.draft_kv_cache_group_id >= 0
        for i, gid in enumerate(self.draft_kv_cache_group_ids):
            prepare_dflash_inputs(
                self.input_buffers,
                self.block_tables.slot_mappings[gid],
                self.context_positions,
                self._context_slot_mappings[i],
                self.sample_indices,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                input_batch,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                self.block_tables.input_block_tables[gid],
                self.block_tables.kernel_block_sizes[gid],
                self.block_tables.cp_rank,
                self.block_tables.cp_size,
                self.block_tables.cp_interleave,
                self.parallel_drafting_token_id,
                self.num_query_per_req,
                self.num_speculative_steps,
                self.max_num_reqs,
                self.max_num_tokens,
                self.max_model_len,
                self.sample_from_anchor,
            )

        if keep_list:
            keep_idx = torch.tensor(keep_list, dtype=torch.int64, device=last_hidden_states.device)
            if aux_hidden_states:
                sliced_aux = [h.index_select(0, keep_idx) for h in aux_hidden_states]
                main_x = self.model.combine_hidden_states(torch.cat(sliced_aux, dim=-1))
            else:
                main_x = last_hidden_states.index_select(0, keep_idx)

            ctx_pos = self.context_positions.index_select(0, keep_idx)
            if self._layer_group_idx is not None:
                ctx_slots = [
                    self._context_slot_mappings[gidx].index_select(0, keep_idx)
                    for gidx in self._layer_group_idx
                ]
            else:
                ctx_slots = self._context_slot_mappings[0].index_select(0, keep_idx)

            self.model.precompute_and_store_context_kv(main_x, ctx_pos, ctx_slots)
            if extra_rows:
                edit_logged = True
                print(f"{LOG_EDIT_ENGAGED} W={rows} T={num_target_tokens} extra_rows={extra_rows}", flush=True)

        _STATE["chunks_sliced"] += 1
        if not _STATE["logged"]:
            _STATE["logged"] = True
            print(
                f"dsv41: prefill dspark slice engaged (T={num_target_tokens} -> kept={len(keep_list)}, "
                f"window={window}, retention={self.vllm_config.cache_config.prefix_cache_retention_interval}, "
                f"all_intermediate={all_intermediate})",
                flush=True,
            )

        # Intermediate prefill chunks sample 0 tokens: skip draft forward + lm_head + Markov!
        if all_intermediate:
            _STATE["drafts_skipped"] += 1
            return self.draft_tokens[:num_reqs]

        # Final chunk (or mixed chunk with decode reqs): run normal draft generation.
        batch_sync, num_batch_tokens = (
            self._build_uniform_batch_dp_sync(dp_sync, num_reqs, self.num_query_per_req)
            if dp_sync is not None
            else (None, num_query_tokens)
        )
        batch_desc, batch_sync = dispatch_cg_and_sync_dp(
            self.query_cudagraph_manager,
            num_reqs,
            num_batch_tokens,
            uniform_token_count=self.num_query_per_req,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile,
            dp_sync=batch_sync,
        )
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        num_tokens_padded = batch_desc.num_tokens
        num_tokens_across_dp = (
            batch_sync.num_tokens_across_dp if batch_sync is not None else None
        )
        draft_attn_metadata = self._build_draft_attn_metadata(
            num_reqs=num_reqs,
            num_reqs_padded=num_reqs_padded,
            num_tokens_padded=num_tokens_padded,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
            step=self.num_query_per_req,
            causal=self._group_causal,
        )
        draft_slot_mappings_by_layer = build_slot_mappings_by_layer(
            self.block_tables.slot_mappings[:, :num_tokens_padded],
            self.kv_cache_config,
        )
        self._prepare_eplb_forward(num_query_tokens)
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            assert self.query_cudagraph_manager is not None
            self.query_cudagraph_manager.run_fullgraph(batch_desc)
        else:
            self._generate_draft(
                num_reqs,
                num_tokens_padded,
                draft_attn_metadata,
                draft_slot_mappings_by_layer,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=batch_desc.cg_mode,
            )
        return self.draft_tokens[:num_reqs]

    propose._dsv41_prefill_dspark_slice = True
    if rows:
        setattr(propose, EDIT_ATTR, (rows, minimum))
        print(f"{LOG_EDIT_ARMED} W={rows} exact_tail={tail}", flush=True)
    propose.__wrapped__ = orig_propose
    cls.propose = propose
    return f"DFlashSpeculator.propose wrapped (min_tokens={_STATE['min_tokens']})"
