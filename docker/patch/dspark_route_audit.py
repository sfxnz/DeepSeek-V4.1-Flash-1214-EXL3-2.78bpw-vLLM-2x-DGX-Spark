# SPDX-License-Identifier: MIT
"""Opt-in calibration counters for the three 1214 DSpark MXFP4 layers.

DSV41_DSPARK_ROUTE_AUDIT=1 records the proposed rows, including any second
draft block. These are neither accepted-token counts nor target MoE routes.
The vLLM 179dd0fa9 DSpark anchor layout has one sample index per query row,
with a negative request mapping for every padded row. Keep that mask and all
counters on device so FULL graphs update them on replay. This audit adds
kernels and synchronizes at request boundaries. Disable it for timings.

Each rank publishes cumulative counts, squared router mass and logical weight reads to
DSV41_JIT_CACHE_DIR/dspark_route_rank<RANK>.json. No text, request IDs, token
IDs, activation values or per-request traces are saved.
"""
from __future__ import annotations

import functools
import json
import os
import tempfile
import time
from pathlib import Path

ENV = "DSV41_DSPARK_ROUTE_AUDIT"
EXPERTS = 128
LAYERS = 3
TOP_K = 3
W13_SHAPE = (EXPERTS, 2304, 2560)
PATHS = ("mxfp4_gemv", "stock")


def draft_layers(spec):
    """Match only the loaded draft's W13 tensors, never the target's."""
    if not getattr(spec, "sample_from_anchor", False):
        raise ValueError("requires DSpark anchor layout")
    layers = spec.model.model.layers
    if len(layers) != LAYERS:
        raise ValueError("expected three draft layers")
    addresses = {}
    for i, layer in enumerate(layers):
        params = [p for n, p in layer.ffn.named_parameters() if n.split(".")[-1] == "w13_weight"]
        if len(params) != 1 or tuple(params[0].shape) != W13_SHAPE:
            raise ValueError("unexpected DSpark TP2 W13 layout")
        addresses[params[0].data_ptr()] = i
    if len(addresses) != LAYERS:
        raise ValueError("aliased draft layers")
    return addresses


def gemv_traffic(multiplicity):
    """Logical loads in dspark_mxfp4_moe.cu. L2 hits can reduce DRAM reads.

    Each active expert loads its three scale matrices once. The gate/up and
    down kernels reuse each MXFP4 weight for chunks of two and four rows.
    """
    matrix = 5120 * 1152
    unique = sum(multiplicity[1:])
    gate_up = sum(((n + 1) // 2) * freq for n, freq in enumerate(multiplicity))
    down = sum(((n + 3) // 4) * freq for n, freq in enumerate(multiplicity))
    return {
        "pairs": sum(n * freq for n, freq in enumerate(multiplicity)),
        "expert_calls": unique,
        "union_bytes": unique * (3 * matrix // 2 + 3 * matrix // 32),
        "weight_read_bytes": unique * (3 * matrix // 32) + gate_up * matrix + down * (matrix // 2),
    }


def summarize(counts, mass):
    layers = []
    for i in range(LAYERS):
        info = {"layer": i}
        for path, name in enumerate(PATHS):
            totals = counts[path][i]
            info[name] = {
                "counts": totals[:EXPERTS],
                "weight_squared": mass[path][i][:EXPERTS],
                "invalid": totals[EXPERTS],
                "calls": totals[EXPERTS + 1],
                "rows": sum(totals[:EXPERTS + 1]) // TOP_K,
            }
        layers.append(info)
    rows = [layer["mxfp4_gemv"]["rows"] for layer in layers]
    calls = [layer["mxfp4_gemv"]["calls"] for layer in layers]
    complete = (
        min(rows) > 0 and len(set(rows)) == 1
        and min(calls) > 0 and len(set(calls)) == 1
        and not any(layer["stock"]["calls"] or layer["stock"]["rows"] or layer["mxfp4_gemv"]["invalid"]
                    for layer in layers)
    )
    return {"layers": layers, "all_layers_fast": complete}


class RouteAudit:
    def __init__(self, spec, rank, directory):
        import torch

        self.layers = draft_layers(spec)
        self.mapping = spec.sample_idx_mapping
        self.rank = rank
        self.file = Path(directory) / f"dspark_route_rank{rank}.json"
        self.started_ns = time.time_ns()
        self.live = False
        self.counts = torch.zeros((len(PATHS), LAYERS, EXPERTS + 2), dtype=torch.int64, device=self.mapping.device)
        self.mass = torch.zeros_like(self.counts, dtype=torch.float32)
        self.multiplicity = self.counts.new_zeros((LAYERS, 2, self.mapping.numel() * TOP_K + 1))
        self.snapshot("armed")

    def observe(self, w1, ids, weights, *, fast):
        """Capture only tensor operations. No dynamic indexing or host reads."""
        if getattr(w1, "shape", None) != W13_SHAPE:
            return
        layer = self.layers.get(w1.data_ptr())
        if layer is None:
            return
        if ids.ndim != 2 or ids.shape[1] != TOP_K or ids.shape != weights.shape or ids.shape[0] > self.mapping.numel():
            raise ValueError("unexpected DSpark top-k shape")
        import torch

        path = 0 if fast else 1
        valid = (self.mapping[:ids.shape[0]] >= 0)[:, None].expand_as(ids)
        idx = torch.where((ids >= 0) & (ids < EXPERTS), ids, EXPERTS).long().reshape(-1)
        mass = torch.where(valid, weights.float(), 0.0).square()
        counts = self.counts[path, layer]
        live = valid.long().reshape(-1)
        counts.scatter_add_(0, idx, live)
        counts[EXPERTS + 1].add_(1)
        self.mass[path, layer].scatter_add_(0, idx, mass.reshape(-1))
        if fast:
            # Every replay groups the rows again. Count expert multiplicities
            # separately for real proposals and for all executed rows, since
            # the GEMV code also reads whatever experts graph padding selected.
            source = torch.stack((live, torch.ones_like(idx)))
            hits = counts.new_zeros((2, EXPERTS + 1))
            hits.scatter_add_(1, idx.expand_as(source), source)
            experts = hits[:, :EXPERTS]
            self.multiplicity[layer].scatter_add_(1, experts, torch.ones_like(experts))

    def before_step(self, finished):
        # The worker's first scheduler RPC follows dummy runs and graph capture.
        # Never replace these tensors. Graphs hold their original addresses.
        if not self.live:
            import torch

            with torch.inference_mode():
                self.counts.zero_()
                self.mass.zero_()
                self.multiplicity.zero_()
            self.live = True
        elif finished:
            try:
                self.snapshot("running")
            except (OSError, ValueError) as exc:
                print(f"dsv41: DSpark route audit snapshot failed ({type(exc).__name__})", flush=True)

    def snapshot(self, phase):
        report = summarize(self.counts.tolist(), self.mass.tolist())
        for layer, (live, padded) in zip(report["layers"], self.multiplicity.tolist()):
            fast = layer["mxfp4_gemv"]
            fast["live_traffic"] = gemv_traffic(live)
            fast["executed_traffic"] = gemv_traffic(padded)
            if fast["live_traffic"]["pairs"] != sum(fast["counts"]):
                report["all_layers_fast"] = False
        report.update(rank=self.rank, started_ns=self.started_ns, phase=phase, top_k=TOP_K)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.file.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                json.dump(report, stream, allow_nan=False)
                # The mounted cache is owned by the host operator, but model
                # containers normally write as root. Only aggregates are public.
                os.fchmod(stream.fileno(), 0o644)
                stream.flush()
                os.replace(tmp, self.file)
            finally:
                tmp.unlink(missing_ok=True)


def install(env, worker_cls=None):
    if env.get(ENV) != "1":
        return None
    if worker_cls is None:
        from vllm.v1.worker.gpu_worker import Worker as worker_cls

    directory = env.get("DSV41_JIT_CACHE_DIR") or "/tmp/dsv41-jit"
    load = worker_cls.load_model
    execute = worker_cls.execute_model
    shutdown = worker_cls.shutdown
    audit = None

    @functools.wraps(load)
    def load_model(worker, *args, **kwargs):
        nonlocal audit
        result = load(worker, *args, **kwargs)
        audit = RouteAudit(worker.model_runner.speculator, worker.rank, directory)
        print(f"dsv41: DSpark route audit armed rank={worker.rank} layers={len(audit.layers)}", flush=True)
        return result

    @functools.wraps(execute)
    def execute_model(worker, scheduler_output, *args, **kwargs):
        if audit is not None:
            audit.before_step(bool(scheduler_output.finished_req_ids))
        return execute(worker, scheduler_output, *args, **kwargs)

    @functools.wraps(shutdown)
    def finish(worker, *args, **kwargs):
        nonlocal audit
        if audit is not None and audit.live:
            try:
                audit.snapshot("shutdown")
            except Exception as exc:
                print(f"dsv41: DSpark route audit final snapshot failed ({type(exc).__name__})", flush=True)
        audit = None
        return shutdown(worker, *args, **kwargs)

    def observe(*args, **kwargs):
        if audit is not None:
            audit.observe(*args, **kwargs)

    worker_cls.load_model = load_model
    worker_cls.execute_model = execute_model
    worker_cls.shutdown = finish
    return observe
