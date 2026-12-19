#!/usr/bin/env python3
"""Run the image's real vLLM KV planner on CPU for the 1214 topology.

This is the container-side cross-check for tools/kv_capacity_model.py. Run it
inside the recipe image (no GPU, no model server):

    docker run --rm --runtime=runc --entrypoint bash \
      -e DSV41_KV_PACKED_GROUPS=1 -e DSV41_FAST_KV_PLANNER=1 \
      -v "$PWD/tools/kv_planner_probe_image.py:/tmp/kv_planner_probe_image.py:ro" \
      -v "$PWD/docker/patch:/opt/dsv41-patch:ro" \
      -v "$PWD/docker/patch/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro" \
      dsv41-flash-exl3-sm121:e23-1214 \
      python3 /tmp/kv_planner_probe_image.py

The default image already contains the recipe patch dir and sitecustomize; the
mounts above are only needed when validating a modified patch directory while a
GPU benchmark is not running. Do not start this while another agent has a GPU
benchmark: Docker containers are visible to run.sh's foreign-serve checks.

It builds the same 50-group topology the model builds (43 SWA, 3 ratio-2
MLA+indexer, 1 ratio-1 MLA+indexer, 3 compressor rings) and runs the image's
`_get_packed_kv_cache_groups`, `get_kv_cache_config_from_groups`, and
`get_kv_cache_capacity`. The v4_584 numbers must match the boot log.
"""
from __future__ import annotations

import types

import torch

from vllm.v1.core import kv_cache_utils as kvu
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    get_kv_quant_mode,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

MAX_MODEL_LEN = 500000
KV_CACHE_MEMORY = 6442450944
COMPRESS_RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0] * 3
KV_SOURCE_LAYERS = (2, 8, 14, 20)


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def build_specs(swa_bpt: int, comp_bpt: int, align: int, idx_align: int, ratio2_blk: int = 128):
    specs = {}
    kvsrc = set(KV_SOURCE_LAYERS)
    for layer in range(43):
        cr = COMPRESS_RATIOS[layer]
        specs[f"layers.{layer}.attn.swa_cache"] = SlidingWindowMLASpec(
            block_size=64,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            sliding_window=128,
            cache_dtype_str="fp8_ds_mla",
            state_content_bytes=swa_bpt,
            alignment=align,
            model_version="deepseek_v4",
            kv_quant_mode=get_kv_quant_mode("fp8_ds_mla"),
        )
        if layer in kvsrc:
            blk = ratio2_blk if cr == 2 else 64
            specs[f"layers.{layer}.attn"] = MLAAttentionSpec(
                block_size=blk,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.uint8,
                tokens_per_state=cr,
                cache_dtype_str="fp8_ds_mla",
                alignment=align,
                model_version="deepseek_v4",
                kv_quant_mode=get_kv_quant_mode("fp8_ds_mla"),
                state_content_bytes=comp_bpt,
            )
            specs[f"layers.{layer}.attn.indexer.k_cache"] = MLAAttentionSpec(
                block_size=blk,
                num_kv_heads=1,
                head_size=132,
                dtype=torch.uint8,
                tokens_per_state=cr,
                alignment=idx_align,
            )
        if cr > 1 and layer in kvsrc:
            specs[f"layers.{layer}.attn.compressor.state_cache"] = CircularBufferSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=1024,
                head_size_v=0,
                dtype=torch.float32,
            )
    return specs


class _CacheConfig:
    def __init__(self, retention: int):
        self.kv_cache_layout = "BLHNC"
        self.cache_dtype = "fp8_ds_mla"
        self.block_size = 64
        self.prefix_cache_retention_interval = retention
        self.num_gpu_blocks_override = None

    def get_resolved_kv_cache_layout(self):
        return KVCacheLayout[self.kv_cache_layout]


def run(
    name: str,
    swa_bpt: int,
    comp_bpt: int,
    align: int,
    idx_align: int,
    mbt: int = 8192,
    retention: int = 4096,
    mem: int = KV_CACHE_MEMORY,
    ratio2_blk: int = 128,
):
    cfg = types.SimpleNamespace(
        cache_config=_CacheConfig(retention),
        model_config=types.SimpleNamespace(max_model_len=MAX_MODEL_LEN),
        parallel_config=types.SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=2,
        ),
        speculative_config=None,
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=mbt, max_num_seqs=4, async_scheduling=True
        ),
        max_in_flight_tokens=2 * mbt,
    )
    specs = build_specs(swa_bpt, comp_bpt, align, idx_align, ratio2_blk)
    groups = kvu._get_packed_kv_cache_groups(cfg, specs)
    cfg2 = kvu.get_kv_cache_config_from_groups(cfg, groups, mem)
    num_tokens, conc = kvu.get_kv_cache_capacity(cfg, cfg2)
    bpb = kvu._get_kv_cache_bytes_per_block(groups)
    rpb = sum(
        cdiv(g.kv_cache_spec.max_memory_usage_bytes(cfg), g.kv_cache_spec.page_size_bytes)
        for g in groups
    )
    print(
        f"{name}: groups={len(groups)} block={bpb} pages_per_req={rpb} "
        f"B/tok={bpb * rpb / MAX_MODEL_LEN:.2f} "
        f"tok/GiB={int((1 << 30) // bpb / rpb * MAX_MODEL_LEN)} "
        f"tokens={num_tokens} conc@500K={conc:.4f}"
    )
    return groups


def main() -> int:
    g = run("v4_584 current", 584, 584, 576, 576)
    run("v4_584 retention=0", 584, 584, 576, 576, retention=0)
    run("v4_584 retention=8192", 584, 584, 576, 576, retention=8192)
    run("fp8_dsv41 528 idx512", 528, 528, 512, 512)
    run("fp8_dsv41 528 idx576", 528, 528, 512, 576)
    run("nvfp4_ds_mla 528+288", 528, 288, 512, 512)
    run("v4_584 mbt=4096", 584, 584, 576, 576, mbt=4096)
    run("v4_584 mbt=2048", 584, 584, 576, 576, mbt=2048)
    run("fp8_dsv41 mbt=4096", 528, 528, 512, 512, mbt=4096)
    run("nvfp4_ds_mla mbt=4096", 528, 288, 512, 512, mbt=4096)

    from collections import Counter

    counts = Counter((grp.kv_cache_spec.page_size_bytes, len(grp.layer_names)) for grp in g)
    print("v4 group (page,layers) counts:", sorted(counts.items()))
    for grp in g:
        if len(grp.layer_names) <= 4 and not all("swa_cache" in n for n in grp.layer_names):
            print("group", grp.kv_cache_spec.page_size_bytes, grp.layer_names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
