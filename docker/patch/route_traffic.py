# SPDX-License-Identifier: MIT
"""Opt-in e23 target routed-expert payload audit on each TP rank.

DSV41_ROUTE_TRAFFIC=N samples the first real target forward and every Nth
one thereafter (0 disables).
Report the local trellis and FP16 scaling vectors once per (layer, expert).
This measures logical payload. Repeated cooperative chunks, cache hits,
activations and the draft model are outside this measure. Warmups and
dummy forwards are excluded. Unequal layer widths (decoder replay) cannot
use the regular row mask, so their samples are explicitly rejected.

Router snapshots are fixed-address device copies, including during FULL
graph replay. Sampling, D2H, reductions and file I/O run outside the graphs.
Two pinned slots allow asynchronous copies. Only aggregate histograms reach
disk, with no prompts, token IDs, routing IDs, request IDs or timestamps.
Use a separate diagnostic run for this audit.
"""

from __future__ import annotations

import functools
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

ENV = "DSV41_ROUTE_TRAFFIC"
LOG_ENGAGED = "dsv41: route traffic audit armed"
LOG_DISARMED = "dsv41: route traffic audit DISABLED"
COLUMNS = (
    "phase", "requests", "rows", "padded_rows", "active_rows",
    "active_expert_layer_pairs", "active_bytes",
    "dispatched_expert_layer_pairs", "dispatched_bytes",
)


def _require(condition):
    if not condition:
        raise ValueError("unsupported route traffic layout")


def expert_bytes(layer):
    """Use the rank-local loaded pools. Cross-check the size of both trellises."""
    _require(layer._exl3_is_rmix)
    layout = layer._exl3_pool_layout
    gu, down = tuple(layer._exl3_k_gu_list), tuple(layer._exl3_k_d_list)
    n = len(gu)
    _require(n == len(down) == layer.global_num_experts == layer.local_num_experts and n > 0)
    _require(gu == tuple(layout.k_gu) and down == tuple(layout.k_d))
    _require(set(gu + down) <= {2, 3, 4})
    h, d = int(layer._exl3_hidden_size), int(layer._exl3_intermediate_local)
    _require(h > 0 and d > 0 and h % 16 == d % 16 == 0)
    for tensor, words, total in (
        (layer.w13_trellis, layout.w13_total_words, 2 * sum(gu)),
        (layer.w2_trellis, layout.w2_total_words, sum(down)),
    ):
        _require(tensor.element_size() == 2 and tensor.numel() == words == total * h * d // 16)
    scales = 0
    for tensor in (layer.w13_suh, layer.w13_svh, layer.w2_suh, layer.w2_svh):
        _require(tensor.shape[0] == n and tensor.numel() % n == 0 and tensor.element_size() == 2)
        scales += tensor.numel() // n * tensor.element_size()
    _require(scales == 6 * (h + d))
    return [scales + h * d * (2 * int(g) + int(w)) // 8 for g, w in zip(gu, down)]


def _target_layout(runner, state):
    cfg = runner.model_config.hf_text_config
    layers, routers = {}, {}
    for module in runner.model.modules():
        router = getattr(module, "router", None)
        if router is None or getattr(router, "_dsv41_av_remap", None) != state.remap:
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", module.layer_name)
        _require(match is not None)
        index = int(match[1])
        _require(index not in layers and id(router) not in routers)
        layer = module.routed_experts
        _require(layer.top_k == cfg.num_experts_per_tok)
        layers[index] = expert_bytes(layer)
        _require(len(layers[index]) == cfg.n_routed_experts)
        routers[id(router)] = (index, router)
    _require(layers and set(layers) == set(range(cfg.num_hidden_layers)))
    return [layers[i] for i in range(len(layers))], list(routers.values()), int(cfg.num_experts_per_tok)


def summarize(sample, costs, topk, meta):
    """One sampled step. Last two columns hold adaptive mask and anchor source."""
    import numpy as np

    requests, rows, padded, prefill = meta
    layers, experts = costs.shape
    _require(0 < requests <= rows <= padded and sample.shape == (padded + 1, layers * topk + 2))
    # One sentinel row detects graphs that wrote more rows than scheduled.
    _require((sample[padded] == -1).all())
    frame = sample[:padded]
    masked, src = frame[:, -2], frame[:, -1]
    row = np.arange(padded)
    _require(((masked == 0) | (masked == 1)).all())
    _require(((src >= 0) & (src <= row)).all())
    _require(((src != row) == (masked != 0)).all() and (masked[src] == 0).all())
    ids = frame[:, :-2].reshape(padded, layers, topk)
    # Negative sentinels also catch a missing layer or a partial replay.
    _require(ids.min() >= 0 and ids.max() < experts)
    active = (row < rows) & (masked == 0)
    _require(active.sum() >= requests)
    # The fused MoE path consumes src inside the kernel. The ordinary path
    # already copied the anchor IDs. Either way a masked row adds no expert.
    def union(selected):
        keys = ids[selected] + np.arange(layers, dtype=np.int32)[None, :, None] * experts
        seen = np.bincount(keys.ravel(), minlength=costs.size) > 0
        return int(seen.sum()), int(costs.ravel()[seen].sum(dtype=np.int64))

    live = union(active)
    dispatched = union(masked == 0) if padded > rows else live
    return ("prefill_or_mixed" if prefill else "decode", requests, rows, padded, int(active.sum()),
            *live, *dispatched)


def _write(path, data):
    """Atomic replacement also invalidates a prior run's report on startup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as out:
        try:
            json.dump(data, out, separators=(",", ":"))
            out.write("\n")
            out.close()
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


class _Audit:
    def __init__(self, runner, state, costs, topk, every, rank, path):
        import numpy as np
        import torch

        self.torch, self.state = torch, state
        self.costs = np.asarray(costs, dtype=np.int64)
        self.topk, self.every, self.rank, self.path = topk, every, rank, path
        self.hist = Counter()
        self.seen = self.dropped = self.rejected = 0
        self.rejected_by_phase = Counter()
        self.failed = self.reported_failure = False
        self.current = None
        self.pending = []
        shape = (int(runner.max_num_tokens) + 1, len(costs) * topk + 2)
        self.frame = torch.empty(shape, dtype=torch.int32, device=runner.device)
        self.free = [(torch.empty(shape, dtype=torch.int32, device="cpu", pin_memory=True), torch.cuda.Event())
                     for _ in range(2)]

    def snapshot(self, index, remap):
        """Capture a fixed-shape device copy, without reading any device value."""
        def observe(weights, ids):
            result = remap(weights, ids)
            if not self.failed:
                try:
                    chosen = result[1]
                    n = int(chosen.shape[0])
                    _require(0 < n < self.frame.shape[0])
                    _require(chosen.shape == (n, self.topk) and chosen.device == self.frame.device)
                    _require(chosen.dtype in (self.torch.int32, self.torch.int64))
                    start = index * self.topk
                    self.frame[:n, start:start + self.topk].copy_(chosen)
                except Exception:
                    # No logging or host I/O inside CUDA graph capture.
                    self.failed = True
            return result
        return observe

    def begin(self, batch):
        self.seen += 1
        if (self.seen - 1) % self.every:
            return
        self.drain()
        if not self.free:
            self.dropped += 1
            return
        n = int(batch.num_tokens_after_padding)
        _require(0 < n < self.frame.shape[0])
        self.current = (int(batch.num_reqs), int(batch.num_tokens), n, bool(batch.has_prefill))
        self.frame[:n + 1].fill_(-1)
        self.frame[:n, -2].copy_(self.state.masked[:n])
        self.frame[:n, -1].copy_(self.state.src[:n])

    def finish(self):
        if self.current is None:
            return
        host, event = self.free.pop()
        end = self.current[2] + 1
        with self.torch.inference_mode():
            host[:end].copy_(self.frame[:end], non_blocking=True)
            event.record()
        self.pending.append((host, event, self.current))
        self.current = None

    def drain(self, wait=False):
        while self.pending:
            host, event, meta = self.pending[0]
            if wait:
                event.synchronize()
            elif not event.query():
                return
            try:
                key = summarize(host[:meta[2] + 1].numpy(), self.costs, self.topk, meta)
                self.hist[key] += 1
            except ValueError:
                self.rejected += 1
                self.rejected_by_phase["prefill_or_mixed" if meta[3] else "decode"] += 1
            self.free.append((host, event))
            self.pending.pop(0)

    def publish(self, status):
        count = sum(self.hist.values())
        expected = (self.seen + self.every - 1) // self.every
        complete = count == expected and not (
            self.failed or self.dropped or self.rejected or self.pending or self.current
        )
        _write(self.path, {
            "version": 1, "rank": self.rank, "status": status,
            "measure": "unique rank-local target EXL3 trellis and scaling bytes per layer",
            "target_layers": len(self.costs), "experts_per_layer": self.costs.shape[1],
            "target_routed_pool_bytes": int(self.costs.sum()),
            "topk": self.topk, "sample_every": self.every,
            "real_forwards": self.seen, "requested_samples": expected, "sampled_steps": count,
            "dropped_busy": self.dropped, "rejected_samples": self.rejected, "pending": len(self.pending),
            "rejected_by_phase": self.rejected_by_phase,
            "coverage_complete": bool(count and complete),
            "columns": (*COLUMNS, "steps"), "histogram": [(*key, n) for key, n in sorted(self.hist.items())],
        })

    def disable(self):
        self.failed = True
        if self.reported_failure:
            return
        self.reported_failure = True
        try:
            self.publish("disabled")
        except Exception:
            pass
        print(LOG_DISARMED, flush=True)


def _bind(audit, runner, state, routers):
    prepare, execute, shutdown = state.prepare, runner.execute_model, runner.shutdown

    @functools.wraps(prepare)
    def prepare_sample(batch):
        result = prepare(batch)
        if audit.failed:
            # A capture-time layout mismatch is reported on the next real
            # preparation, outside CUDA graph capture.
            audit.disable()
        else:
            try:
                audit.begin(batch)
            except Exception:
                audit.failed = True
        return result

    @functools.wraps(execute)
    def execute_model(scheduler_output, *args, **kwargs):
        if audit.failed:
            return execute(scheduler_output, *args, **kwargs)
        result = execute(scheduler_output, *args, **kwargs)
        try:
            if audit.failed:
                audit.disable()
            else:
                audit.finish()
                if scheduler_output.finished_req_ids:
                    audit.drain(wait=scheduler_output.total_num_scheduled_tokens == 0)
                    audit.publish("running")
        except Exception:
            audit.disable()
        return result

    @functools.wraps(shutdown)
    def close(*args, **kwargs):
        try:
            audit.drain(wait=True)
            audit.publish("disabled" if audit.failed else "closed")
        except Exception:
            audit.disable()
        return shutdown(*args, **kwargs)

    bindings = [
        (router, "_dsv41_av_remap", audit.snapshot(index, router._dsv41_av_remap))
        for index, router in routers
    ]
    bindings.extend(((state, "prepare", prepare_sample), (runner, "execute_model", execute_model),
                     (runner, "shutdown", close)))
    previous = []
    try:
        for owner, name, wrapper in bindings:
            old = getattr(owner, name)
            setattr(owner, name, wrapper)
            previous.append((owner, name, old))
    except Exception:
        for owner, name, old in reversed(previous):
            setattr(owner, name, old)
        raise


def install(runner, state, env=None):
    """Install after adaptive verify arms, before collecting any CUDA graphs."""
    env = os.environ if env is None else env
    raw = (env.get(ENV) or "0").strip()
    if raw in ("", "0"):
        return "off"
    path = None
    stage = "configuration"
    try:
        from vllm.distributed import get_tensor_model_parallel_rank

        rank = int(get_tensor_model_parallel_rank())
        folder = Path(env["DSV41_JIT_CACHE_DIR"])
        _require(rank in (0, 1) and folder.is_absolute())
        path = folder / f"route_traffic_rank{rank}.json"
        every = int(raw)
        _require(every > 0 and runner.parallel_config.tensor_parallel_size == 2)
        stage = "target layout"
        costs, routers, topk = _target_layout(runner, state)
        stage = "snapshot buffers"
        audit = _Audit(runner, state, costs, topk, every, rank, path)
        stage = "report"
        audit.publish("armed")
        stage = "hooks"
        _bind(audit, runner, state, routers)
    except Exception as exc:
        if path is not None:
            try:
                _write(path, {"version": 1, "status": "disabled", "coverage_complete": False})
            except Exception:
                pass
        print(f"{LOG_DISARMED} ({stage}, {type(exc).__name__})", flush=True)
        return "disabled"
    print(f"{LOG_ENGAGED} (rank={rank}, layers={len(costs)}, every={every})", flush=True)
    return "armed"
