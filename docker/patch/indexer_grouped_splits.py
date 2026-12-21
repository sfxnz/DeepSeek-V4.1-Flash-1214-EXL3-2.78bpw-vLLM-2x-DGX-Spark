# SPDX-License-Identifier: MIT
"""Build one complete set of metadata per split prefill request.

The vLLM 179dd0fa9 planner partitions a single request by query interval
to bound the score tensor. Its metadata producer computes K bounds from the
absolute query offset and the same K prefix each time. Generate this
metadata once. Keep the original queries, score launches and K gathers.
Each subchunk still receives contiguous, base-aligned causal vectors.

Upstream interface, copyright vLLM contributors (Apache-2.0)
https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/v1/attention/backends/mla/indexer.py
"""

from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path
import sys

ENV = "DSV41_INDEXER_GROUPED_SPLITS"
REL = "v1/attention/backends/mla/indexer.py"
MODULE = "vllm.v1.attention.backends.mla.indexer"
VERSION = "0.1.dev20904+g179dd0fa9"
PINS = {
    "DeepseekV32IndexerPrefillChunkMetadata": "0f633eaa80c93429f80de0608c3710a62cfed2d44d5ec6aae710cef08f799295",
    "split_indexer_prefill_chunks": "69abb95a157165bb133b5347e12c8effd608bb00ed607053332b362f9fd61018",
    "build_prefill_chunk_metadata": "819751fb106dc8f34b99d88d5caec3f0ab63ebe7b3274be1853baf65f38b4569",
    "BuildPrefillChunkMetadataKernel": "7dc813f001abde5f664b587254dd0aabc91890cd374e394178c94d89b999284f",
}
LOOP = "66d44d9890178257755bceb7909f5da118dc5c0bc96887f0be43b7d048abc993"
START = "            chunks = []\n"
END = "            prefill_metadata = DeepseekV32IndexerPrefillMetadata("
FOR = "            for req_slice, query_slice in chunk_specs:\n"
APPEND = "                    chunks.append(metadata)\n"
GROUP = """            _dsv41_group_end = 0
            for _dsv41_i, (req_slice, query_slice) in enumerate(chunk_specs):
                if _dsv41_i < _dsv41_group_end:
                    continue
                _dsv41_group_end = _dsv41_i + 1
                if (
                    query_slice.start == 0
                    and req_slice.stop == req_slice.start + 1
                    and self.dcp_world_size == 1
                    and not self.use_pcp
                ):
                    while _dsv41_group_end < len(chunk_specs):
                        _req, _part = chunk_specs[_dsv41_group_end]
                        if _req != req_slice or _part.start != query_slice.stop:
                            break
                        query_slice = slice(0, _part.stop)
                        _dsv41_group_end += 1
"""
SPLIT = """                    if _dsv41_group_end == _dsv41_i + 1:
                        chunks.append(metadata)
                        continue
                    from dataclasses import replace as _dsv41_split

                    # Split only metadata. A later slice may start one int32 past
                    # an aligned address. Keep the original CUDA allocation alignment.
                    for _, _part in chunk_specs[_dsv41_i:_dsv41_group_end]:
                        _ks = metadata.cu_seqlen_ks[_part]
                        _ke = metadata.cu_seqlen_ke[_part]
                        if _part.start:
                            _ks = _ks.clone()
                            _ke = _ke.clone()
                        chunks.append(_dsv41_split(
                            metadata,
                            cu_seqlen_ks=_ks,
                            cu_seqlen_ke=_ke,
                            token_start=metadata.token_start + _part.start,
                            token_end=metadata.token_start + _part.stop,
                            skip_kv_gather=_part.start > 0,
                        ))
"""


def patch_source(src: str) -> str:
    """Pin all producers and the complete insertion region. Accept repeat installation."""
    tree = ast.parse(src)
    for name, pin in PINS.items():
        matches = [node for node in tree.body if getattr(node, "name", None) == name]
        if len(matches) != 1 or sha256(ast.get_source_segment(src, matches[0]).encode()).hexdigest() != pin:
            raise ValueError(f"unsupported sparse indexer producer {name}")
    if src.count("@dataclass\nclass DeepseekV32IndexerPrefillChunkMetadata:") != 1:
        raise ValueError("unexpected prefill chunk dataclass declaration")
    if src.count(START) != 1 or src.count(END) != 1:
        raise ValueError("missing or ambiguous sparse indexer builder")
    begin, end = src.index(START), src.index(END)
    loop = src[begin:end]
    original = loop.replace(GROUP, FOR).replace(SPLIT, APPEND)
    if sha256(original.encode()).hexdigest() != LOOP:
        raise ValueError("unsupported sparse indexer chunk loop")
    updated = original.replace(FOR, GROUP).replace(APPEND, SPLIT)
    if loop not in (original, updated) or src.count("_dsv41_group_end") != loop.count("_dsv41_group_end"):
        raise ValueError("partial or out-of-place grouped split patch")
    return src[:begin] + updated + src[end:]


def requested(vllm_root, env) -> bool:
    """Refuse stale rewrites on a control run in an existing container."""
    value = env.get(ENV) or "0"
    if value == "1":
        return True
    if value != "0":
        raise ValueError(f"{ENV} requires 0 or 1")
    target = Path(vllm_root) / REL
    if target.is_file():
        text = target.read_text()
        if "_dsv41_group_end" in text or "_dsv41_split" in text:
            raise RuntimeError(f"stale grouped prefill rewrite with {ENV}=0")
    return False


def install(vllm_root, rewrite, modules=None) -> str:
    root = Path(vllm_root)
    version = (root / "_version.py").read_text().splitlines()
    if version.count(f"__version__ = version = {VERSION!r}") != 1:
        raise ValueError("unexpected vLLM version for sparse indexer grouped splits")
    if MODULE in (sys.modules if modules is None else modules):
        raise RuntimeError("sparse indexer builder imported before grouped split change")
    return rewrite(root / REL, patch_source)
