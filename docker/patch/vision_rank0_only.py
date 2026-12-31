"""Vision encoder placement and on-demand, checked weight loading for DeepSeek V4.1.

Under MM_ENCODER_TP_MODE=data, stock vLLM loads all 925.58 MiB (0.904 GiB) of
DeepseekV4ViT + DeepseekV4Aligner onto BOTH TP ranks, eating directly into bottleneck
worker's UMA headroom (3.85 GiB soak min).

With DSV41_VISION_RANK0_ONLY=1 (TP world_size > 1, vision enabled):
  1. Rank 0 (head): keeps full DeepseekV4ViT + DeepseekV4Aligner (disable_tp=True
     under MM_ENCODER_TP_MODE=data) and sets self.use_data_parallel = False so ALL
     images execute locally on rank 0 with zero internal ViT TP collectives.
  2. Rank 1 (worker): stubs DeepseekV4ViT and DeepseekV4Aligner during __init__
     (0 bytes allocated!), skips shard-1 pure-vision local NVMe read in odirect_loader,
     and filters vision.*/aligner.* keys in load_weights.
  3. embed_multimodal: rank 0 runs Vision + Aligner + _build_image_span locally and
     broadcasts the compact [N_img_tok, 5120] BF16 embeddings (<10 MiB, <0.5 ms over
     ConnectX-7 RoCE via tp_group.broadcast_object + tp_group.broadcast) to rank 1.

With DSV41_VISION_LAZY_LOAD=1 (and DSV41_VISION_RANK0_ONLY=0), both ranks stub
Vision+Aligner at boot and load their own copy on each uncached encoder call. This is
the 1214 fallback when rank-0-only cannot be used: each rank keeps the stock
MM_ENCODER_TP_MODE=data arithmetic, so the quality path is identical to stock, and
both ranks reclaim 925.55 MiB (0.904 GiB) while no image request is in flight. The
first image request transients 0.904 GiB per rank, so pair it with a KV budget that
leaves that much headroom. DSV41_VISION_RANK0_ONLY=1 takes precedence when both are set.
Setting both flags to 0 restores the stock resident Vision+Aligner on both ranks.

With DSV41_VISION_STREAM_BLOCKS=1 in either lazy mode, keep the patch embed,
norm, aligner and one reusable ViT block for the encode (165.68 MiB of BF16
parameters on 1214). The pinned vLLM ViT iterates the blocks in order. Refill
that slot synchronously on the current stream for each layer. This trades
extra NVMe reads when a rank handles several images for lower peak memory.

Lazy shard resolution scans every safetensors shard for vision./aligner. tensors. The
1214 pack spreads vision weights over mixed shards (only model-00001 is pure), so
returning just the boot-skipped pure shard was incomplete and produced gibberish on
1214. The first image scans both pure and mixed shards with direct header reads
where supported. This avoids refilling the file cache after weight loading.

Env: DSV41_VISION_RANK0_ONLY=1 selects rank-0-only; DSV41_VISION_LAZY_LOAD=1
(run.sh default) selects lazy loading in either mode; both 0 keeps stock
resident Vision+Aligner on both ranks.
"""
from __future__ import annotations

import copy
import functools
import gc
import itertools
import json
import math
import mmap
import os
import struct
import time
from pathlib import Path
from typing import Any, NamedTuple

ENV_FLAG = "DSV41_VISION_RANK0_ONLY"
ENV_LAZY_FLAG = "DSV41_VISION_LAZY_LOAD"
ENV_STREAM_FLAG = "DSV41_VISION_STREAM_BLOCKS"
LOG_ENGAGED = "dsv41: vision rank0-only"
LOG_DISARMED = "dsv41: vision rank0-only DISABLED"

VISION_SKIP_PREFIXES = ("vision.", "aligner.")
_LAZY_VISION_SHARDS: list[str] = []
_ALIGN = 4096
_ODIR_WIN = 32 * 1024 * 1024


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    if (env.get("LANGUAGE_MODEL_ONLY", "0") or "0") == "1":
        return False
    # Rank-0-only Vision requires unsharded ViT weights (MM_ENCODER_TP_MODE=data -> disable_tp=True).
    if (env.get("MM_ENCODER_TP_MODE", "data") or "data") != "data":
        return False
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def lazy_enabled(env=None) -> bool:
    """Wave 2: also avoid holding 925.55 MiB Vision+Aligner resident on rank 0 (head) at boot."""
    env = os.environ if env is None else env
    if not enabled(env):
        return False
    return (env.get(ENV_LAZY_FLAG, "0") or "0") == "1"


def lazy_both_enabled(env=None) -> bool:
    """Both ranks load Vision+Aligner on demand (no rank-0-only broadcast).

    Activated by the existing DSV41_VISION_LAZY_LOAD=1 when DSV41_VISION_RANK0_ONLY=0.
    1214's pack spreads vision weights over mixed shards and rank-0-only was reported
    to produce gibberish; lazy-both keeps the stock per-rank data-parallel encode
    path while still reclaiming 925.55 MiB per rank at boot. Rank-0-only wins when
    both modes are requested.
    """
    env = os.environ if env is None else env
    if (env.get("LANGUAGE_MODEL_ONLY", "0") or "0") == "1":
        return False
    if (env.get("MM_ENCODER_TP_MODE", "data") or "data") != "data":
        return False
    if enabled(env):
        return False
    return (env.get(ENV_LAZY_FLAG, "0") or "0") == "1"


def vision_boot_split_enabled(env=None) -> bool:
    """True when pure vision shards must be routed symmetrically to local files."""
    return enabled(env) or lazy_both_enabled(env)


def is_pure_vision_shard(path: str) -> bool:
    """Return True iff every tensor in safetensors shard starts with vision./aligner."""
    try:
        with open(path, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len))
    except Exception:
        return False
    keys = [k for k in hdr.keys() if k != "__metadata__"]
    return bool(keys) and all(k.startswith(VISION_SKIP_PREFIXES) for k in keys)


def should_skip_local_shard(path: str) -> bool:
    """Called by odirect_loader on rem_files (after _coload_agree) to skip pure vision shard.

    - With DSV41_VISION_RANK0_ONLY=1 alone: skips on rank > 0 (worker).
    - With DSV41_VISION_LAZY_LOAD=1 as well: skips on BOTH rank 0 and rank > 0 at boot
      (reclaiming 925.55 MiB on BOTH head and worker), recording shard path for on-demand O_DIRECT.
    - With DSV41_VISION_LAZY_LOAD=1 (rank-0-only off): skips on BOTH ranks and records
      the pure shard for the per-rank on-demand load.
    """
    if not vision_boot_split_enabled():
        return False
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        if int(get_tensor_model_parallel_world_size()) <= 1:
            return False
        tp_rank = int(get_tensor_model_parallel_rank())
    except Exception:
        return False
    if not is_pure_vision_shard(path):
        return False
    if lazy_both_enabled():
        if path not in _LAZY_VISION_SHARDS:
            _LAZY_VISION_SHARDS.append(path)
        return True
    if tp_rank == 0:
        if lazy_enabled():
            if path not in _LAZY_VISION_SHARDS:
                _LAZY_VISION_SHARDS.append(path)
            return True
        return False
    return True


class _TensorInfo(NamedTuple):
    path: str
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int


def _header_end(path, length, size):
    if len(length) != 8:
        raise ValueError(f"Truncated header in {Path(path).name}")
    base = 8 + struct.unpack("<Q", length)[0]
    if base > size:
        raise ValueError(f"Truncated header in {Path(path).name}")
    return base


def _vision_header(path):
    """Read the header without evicting pages already cached by other readers."""
    if getattr(os, "O_DIRECT", 0) and hasattr(os, "preadv"):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            try:
                size = os.fstat(fd).st_size
                # A short file can end in the first aligned window. Never parse
                # the zero-filled tail of a short read as checkpoint metadata.
                with _read_direct_window(fd, 0, max(8, min(size, _ALIGN))) as page:
                    base = _header_end(path, page[:8], size)
                    raw = page[8:base]
                if base > _ALIGN:
                    with _read_direct_window(fd, _ALIGN, base) as tail:
                        raw += tail[:base - _ALIGN]
            finally:
                os.close(fd)
        except OSError:
            # Unsupported direct I/O or a short read. Retry the whole header.
            pass
        else:
            return size, base, json.loads(raw)

    with open(path, "rb") as fh:
        if hasattr(os, "POSIX_FADV_RANDOM"):
            try:
                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
            except OSError:
                pass
        size = os.fstat(fh.fileno()).st_size
        base = _header_end(path, fh.read(8), size)
        return size, base, json.loads(fh.read(base - 8))


def _vision_entries(paths):
    """Index only vision entries. A missed mixed shard can leave an entire ViT block uninitialized."""
    entries = []
    seen = set()
    for path in paths:
        size, base, header = _vision_header(path)
        for name, meta in header.items():
            if not name.startswith(VISION_SKIP_PREFIXES):
                continue
            if name in seen:
                raise ValueError(f"Duplicate vision tensor: {name}")
            seen.add(name)
            start, end = meta["data_offsets"]
            if not 0 <= start < end <= size - base:
                raise ValueError(f"Invalid or truncated vision data: {name}")
            entries.append(_TensorInfo(str(path), name, meta["dtype"], tuple(meta["shape"]),
                                       base + start, base + end))
    return tuple(sorted(entries, key=lambda e: (e.path, e.start)))


def _vision_plan(model_dir):
    # The list of boot-skipped pure shards is incomplete for 1214. Never combine
    # global paths from another checkpoint with this model's own directory.
    paths = sorted(Path(model_dir).glob("*.safetensors")) if model_dir else _LAZY_VISION_SHARDS
    return _vision_entries(paths)


def resolve_vision_shards(model_dir: str | Path | None = None) -> list[str]:
    """Return all shards with Vision+Aligner tensors, including mixed shards."""
    if not model_dir:
        return list(_LAZY_VISION_SHARDS)
    return list(dict.fromkeys(e.path for e in _vision_plan(model_dir)))


def _read_direct_window(fd, start, end):
    """One aligned read. The last page may end at EOF, but must cover the full payload."""
    size = (end - start + _ALIGN - 1) // _ALIGN * _ALIGN
    data = mmap.mmap(-1, size)
    if os.preadv(fd, [data], start) < end - start:
        raise OSError("short O_DIRECT read")
    return data


def _iter_vision_weights(entries):
    """Read complete windows or fall back only for entries that have not yet been delivered."""
    import torch

    dtypes = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
        "U8": torch.uint8,
        "I32": torch.int32,
        "I64": torch.int64,
    }
    for path, group in itertools.groupby(entries, key=lambda e: e.path):
        pending = list(group)
        idx = 0
        if getattr(os, "O_DIRECT", 0) and all(dtypes.get(e.dtype) is not None for e in pending):
            fd = None
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                while idx < len(pending):
                    start = pending[idx].start // _ALIGN * _ALIGN
                    stop = idx + 1
                    while stop < len(pending) and pending[stop].end - start <= _ODIR_WIN:
                        stop += 1
                    data = _read_direct_window(fd, start, pending[stop - 1].end)
                    for e in pending[idx:stop]:
                        dtype = dtypes[e.dtype]
                        count = math.prod(e.shape)
                        if e.end - e.start != count * dtype.itemsize:
                            raise ValueError(f"Invalid vision tensor byte count: {e.name}")
                        # Each mapping belongs to one window. frombuffer retains it
                        # for the lifetime of the views, including across yields.
                        tensor = torch.frombuffer(data, dtype=dtype, count=count, offset=e.start - start)
                        idx += 1
                        yield e.name, tensor.view(e.shape)
                        del tensor
                    del data
            except OSError:
                # Unsupported filesystem or a short read. Preserve exact-once
                # delivery if earlier windows of the same file already loaded.
                pass
            finally:
                if fd is not None:
                    os.close(fd)
        if idx < len(pending):
            from safetensors import safe_open

            with safe_open(path, framework="pt") as sf:
                for e in pending[idx:]:
                    yield e.name, sf.get_tensor(e.name)


def iter_vision_weights_odirect(shard_paths: list[str]):
    """Stream only Vision+Aligner tensors from the given safetensors files."""
    yield from _iter_vision_weights(_vision_entries(shard_paths))


def _load_checked(module, entries, mapper, prefix=""):
    """The pinned vLLM AutoWeightsLoader returns loaded names even for partial loads."""
    from vllm.model_executor.models.utils import AutoWeightsLoader

    weights = _iter_vision_weights(entries)
    if mapper is not None:
        weights = mapper.apply(weights)
    if prefix:
        weights = ((name.removeprefix(prefix), tensor) for name, tensor in weights)
    loaded = AutoWeightsLoader(module).load_weights(weights)
    missing = sorted(prefix + name for name, _ in module.named_parameters() if name not in loaded)
    if missing:
        raise RuntimeError(f"Incomplete vision load: missing {len(missing)} tensors, first {missing[0]}")


def _split_blocks(entries, count, slot):
    """Validate all blocks before the first encode, including on ranks with no assigned images."""
    base = []
    layers = [[] for _ in range(count)]
    for e in entries:
        if not e.name.startswith("vision.blocks."):
            base.append(e)
            continue
        index = int(e.name.split(".", 3)[2])
        if not 0 <= index < count:
            raise ValueError(f"Unexpected vision tensor: {e.name}")
        layers[index].append(e)
    expected = {name: tuple(param.shape) for name, param in slot.named_parameters()}
    for i, layer in enumerate(layers):
        actual = {e.name.removeprefix(f"vision.blocks.{i}."): e.shape for e in layer}
        if actual != expected:
            raise ValueError(f"Missing or incompatible vision block {i} weights")
    return base, layers


def _make_tower(ctx, config, dev, mapper, stream_blocks):
    """Build the exact pinned vLLM modules. Keep the metadata index, never the weights."""
    import torch
    from torch import nn
    from vllm.config import set_current_vllm_config
    from vllm.utils.torch_utils import set_default_torch_dtype

    if "weight_plan" not in ctx:
        ctx["weight_plan"] = _vision_plan(ctx.get("model_dir"))
    entries = ctx["weight_plan"]
    if not entries:
        raise RuntimeError("No Vision+Aligner weights found for the active checkpoint")

    # Construct directly on the target device in the serving dtype. Building a
    # full FP32 CPU tower first can transiently double memory on GB10 UMA.
    dtype = ctx.get("dtype") or torch.bfloat16
    vit_config = config
    if stream_blocks:
        vit_config = copy.copy(config)
        vit_config.vision_n_layers = 1
    holder = nn.Module()
    with set_current_vllm_config(ctx["vllm_config"]), set_default_torch_dtype(dtype), torch.device(dev):
        holder.vision = ctx["vit_cls"](vit_config).to(dtype=dtype)
        holder.aligner = ctx["aligner_cls"](config).to(dtype=dtype)

    if stream_blocks:
        slot = holder.vision.blocks[0]
        holder.vision.blocks = nn.ModuleList()
        entries, layers = _split_blocks(entries, config.vision_n_layers, slot)

    _load_checked(holder, entries, mapper)
    if stream_blocks:
        # DeepseekV4ViT.forward in vLLM g179dd0fa9 iterates self.blocks.
        # Keep its patching, RoPE, per-image order and DP all-gather untouched.
        class StreamingBlocks(nn.Module):
            def __init__(self):
                super().__init__()
                self.slot = slot

            def __iter__(self):
                for i, tensors in enumerate(layers):
                    _load_checked(self.slot, tensors, mapper, f"vision.blocks.{i}.")
                    yield self.slot

        holder.vision.blocks = StreamingBlocks()
    return holder.eval()


def _dtype_from_name(name: str):
    import torch

    attr = name.removeprefix("torch.")
    dt = getattr(torch, attr, None)
    if dt is None:
        raise ValueError(f"Unknown torch dtype name in vision broadcast: {name!r}")
    return dt


def broadcast_embeddings_from_rank0(
    embeds: Any | None,
    tp_group: Any,
    device: Any,
) -> tuple[Any, ...]:
    """Broadcast a tuple/list of multimodal embedding tensors from TP rank 0 to all TP ranks."""
    import torch

    is_rank0 = int(tp_group.rank_in_group) == 0
    if is_rank0:
        if embeds is None:
            items: list[torch.Tensor] = []
        elif isinstance(embeds, torch.Tensor):
            items = [embeds]
        else:
            items = list(embeds)
        meta = [(tuple(int(d) for d in t.shape), str(t.dtype)) for t in items]
        tp_group.broadcast_object(meta, src=0)
        if not items:
            return tuple()
        # Pack into one contiguous uint8 byte buffer for a single RoCE broadcast regardless of dtype.
        byte_chunks = [t.contiguous().reshape(-1).view(torch.uint8) for t in items]
        flat = torch.cat(byte_chunks, dim=0) if len(byte_chunks) > 1 else byte_chunks[0]
        if not flat.is_cuda and device is not None:
            flat = flat.to(device=device)
        tp_group.broadcast(flat, src=0)
        return tuple(items)

    meta = tp_group.broadcast_object(None, src=0)
    if not meta:
        return tuple()
    total_bytes = 0
    specs = []
    for shape, dt_name in meta:
        dt = _dtype_from_name(dt_name)
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * dt.itemsize
        specs.append((shape, dt, total_bytes, total_bytes + nbytes))
        total_bytes += nbytes

    flat = torch.empty(total_bytes, dtype=torch.uint8, device=device)
    tp_group.broadcast(flat, src=0)
    out = []
    for shape, dt, start, end in specs:
        chunk = flat[start:end].clone().view(dt).reshape(shape)
        out.append(chunk)
    return tuple(out)


def install() -> str:
    """Patch DeepseekV41ForCausalLM for rank-0-only resident Vision + RoCE broadcast."""
    if not vision_boot_split_enabled():
        return "off"

    import torch.nn as nn
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )
    from vllm.models.deepseek_v4_1.nvidia import vl_model

    cls = vl_model.DeepseekV41ForCausalLM
    if getattr(cls.__init__, "_dsv41_vision_rank0", False):
        return "already armed"

    orig_init = cls.__init__
    orig_embed_mm = cls.embed_multimodal
    orig_load_weights = cls.load_weights

    class _EmptyVisionStub(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

        def forward(self, *args, **kwargs):
            raise RuntimeError("Rank > 0 Vision stub called directly; embeddings must come from rank 0 broadcast")

    @functools.wraps(orig_init)
    def wrapped_init(self, *args, **kwargs) -> None:
        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank())
        if tp_size <= 1:
            return orig_init(self, *args, **kwargs)

        # Verify ViT is configured with disable_tp=True (MM_ENCODER_TP_MODE=data) before stubbing rank > 0.
        vllm_cfg = kwargs.get("vllm_config")
        hf_cfg = getattr(getattr(vllm_cfg, "model_config", None), "hf_config", None)
        vit_dp = True
        if hf_cfg is not None and hasattr(vl_model, "is_vit_use_data_parallel"):
            try:
                vit_dp = bool(vl_model.is_vit_use_data_parallel(hf_cfg.vision_n_heads))
            except Exception:
                vit_dp = False
        if not vit_dp:
            print("dsv41: vision rank0-only DISABLED -> ViT not in data-parallel unsharded mode", flush=True)  # LOG_DISARMED
            return orig_init(self, *args, **kwargs)

        if lazy_both_enabled():
            # Both ranks keep the stock data-parallel vision path, but no Vision+Aligner
            # weights are allocated at boot. Each rank streams its own copy on the first
            # image and frees it after encoding.
            orig_vit = vl_model.DeepseekV4ViT
            orig_aligner = vl_model.DeepseekV4Aligner
            vl_model.DeepseekV4ViT = _EmptyVisionStub
            vl_model.DeepseekV4Aligner = _EmptyVisionStub
            try:
                orig_init(self, *args, **kwargs)
            finally:
                vl_model.DeepseekV4ViT = orig_vit
                vl_model.DeepseekV4Aligner = orig_aligner
            self._dsv41_vision_rank0_mode = "lazy_both"
            mcfg = getattr(vllm_cfg, "model_config", None)
            self._dsv41_vision_lazy_ctx = {
                "vllm_config": vllm_cfg,
                "hf_config": hf_cfg,
                "dtype": getattr(mcfg, "dtype", None),
                "model_dir": str(getattr(mcfg, "model", "") or ""),
                "vit_cls": orig_vit,
                "aligner_cls": orig_aligner,
            }
            print(
                f"dsv41: vision lazy-both: rank {tp_rank} stubbed Vision+Aligner "
                "(-925.55 MiB CUDA weights reclaimed at boot; loads on first image)",
                flush=True,
            )
            return

        if tp_rank == 0:
            if lazy_enabled():
                # Wave 2: stub Vision+Aligner at boot on rank 0 (head) too (-925.55 MiB reclaimed!).
                # image_start/image_end/image_newline (60 KiB) stay resident; Vision+Aligner stream
                # on-demand from model-00001 via O_DIRECT (~80 ms) and free immediately after encoding.
                orig_vit = vl_model.DeepseekV4ViT
                orig_aligner = vl_model.DeepseekV4Aligner
                vl_model.DeepseekV4ViT = _EmptyVisionStub
                vl_model.DeepseekV4Aligner = _EmptyVisionStub
                try:
                    orig_init(self, *args, **kwargs)
                finally:
                    vl_model.DeepseekV4ViT = orig_vit
                    vl_model.DeepseekV4Aligner = orig_aligner
                self.use_data_parallel = False
                self._dsv41_vision_rank0_mode = "lazy_owner"
                mcfg = getattr(vllm_cfg, "model_config", None)
                self._dsv41_vision_lazy_ctx = {
                    "vllm_config": vllm_cfg,
                    "hf_config": hf_cfg,
                    "dtype": getattr(mcfg, "dtype", None),
                    "model_dir": str(getattr(mcfg, "model", "") or ""),
                    "vit_cls": orig_vit,
                    "aligner_cls": orig_aligner,
                }
                print(
                    "dsv41: vision rank0-only: rank 0 lazy on-demand Vision+Aligner "
                    "(-925.55 MiB CUDA weights reclaimed at boot)",
                    flush=True,
                )
                return
            orig_init(self, *args, **kwargs)
            # Keep Vision layers with disable_tp=True (from MM_ENCODER_TP_MODE=data),
            # but run all images locally on rank 0 without data-parallel split/all_gather.
            self.use_data_parallel = False
            self._dsv41_vision_rank0_mode = "owner"
            print("dsv41: vision rank0-only: rank 0 owns full Vision+Aligner (local encode + RoCE broadcast)", flush=True)
            return

        # Rank > 0 (worker): stub DeepseekV4ViT & DeepseekV4Aligner before allocation -> 0 B Vision CUDA alloc.
        orig_vit = vl_model.DeepseekV4ViT
        orig_aligner = vl_model.DeepseekV4Aligner
        vl_model.DeepseekV4ViT = _EmptyVisionStub
        vl_model.DeepseekV4Aligner = _EmptyVisionStub
        try:
            orig_init(self, *args, **kwargs)
        finally:
            vl_model.DeepseekV4ViT = orig_vit
            vl_model.DeepseekV4Aligner = orig_aligner
        self.use_data_parallel = False
        self._dsv41_vision_rank0_mode = "follower"
        print(
            f"dsv41: vision rank0-only: rank {tp_rank} stubbed Vision+Aligner (-925.55 MiB CUDA weights reclaimed)",
            flush=True,
        )

    @functools.wraps(orig_load_weights)
    def wrapped_load_weights(self, weights):
        if getattr(self, "_dsv41_vision_rank0_mode", None) in ("follower", "lazy_owner", "lazy_both"):
            def _filtered(it):
                for name, tensor in it:
                    if name.startswith(VISION_SKIP_PREFIXES):
                        continue
                    yield name, tensor

            return orig_load_weights(self, _filtered(weights))
        return orig_load_weights(self, weights)

    @functools.wraps(orig_embed_mm)
    def wrapped_embed_multimodal(self, **kwargs):
        mode = getattr(self, "_dsv41_vision_rank0_mode", None)
        if mode is None:
            return orig_embed_mm(self, **kwargs)

        tp_group = get_tp_group()
        # Resolve target CUDA device from language_model parameters (always present on all ranks).
        try:
            dev = next(self.language_model.parameters()).device
        except StopIteration:
            dev = None

        if mode == "owner":
            embeds = orig_embed_mm(self, **kwargs)
            out = broadcast_embeddings_from_rank0(embeds, tp_group, dev)
            return list(out) if not out else out

        if mode in ("lazy_both", "lazy_owner"):
            image_input = self._parse_and_validate_image_input(**kwargs)
            if image_input is None:
                if mode == "lazy_owner":
                    broadcast_embeddings_from_rank0((), tp_group, dev)
                    return []
                return orig_embed_mm(self, **kwargs)

            import torch

            ctx = self._dsv41_vision_lazy_ctx
            stream_blocks = os.environ.get(ENV_STREAM_FLAG, "0") == "1"
            t0 = time.perf_counter()
            stubs = self.vision, self.aligner
            holder = None
            try:
                with torch.no_grad():
                    holder = _make_tower(
                        ctx, ctx.get("hf_config") or self.config, dev,
                        getattr(self, "hf_to_vllm_mapper", None), stream_blocks,
                    )
                    self.vision, self.aligner = holder.vision, holder.aligner
                    embeds = self._process_image_input(image_input)
                    if mode == "lazy_owner":
                        embeds = broadcast_embeddings_from_rank0(embeds, tp_group, dev)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    label = "lazy-both" if mode == "lazy_both" else "rank0-only lazy"
                    print(
                        f"dsv41: vision {label} encode done in {dt_ms:.1f} ms rank "
                        f"{int(get_tensor_model_parallel_rank())} "
                        f"(stream_blocks={int(stream_blocks)}, releasing tower)",
                        flush=True,
                    )
                    return embeds
            finally:
                self.vision, self.aligner = stubs
                del holder
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Follower rank: do not invoke stubbed Vision/Aligner; receive exact BF16 embeddings over RoCE.
        out = broadcast_embeddings_from_rank0(None, tp_group, dev)
        return list(out) if not out else out

    wrapped_init._dsv41_vision_rank0 = True
    wrapped_load_weights._dsv41_vision_rank0 = True
    wrapped_embed_multimodal._dsv41_vision_rank0 = True
    cls.__init__ = wrapped_init
    cls.load_weights = wrapped_load_weights
    cls.embed_multimodal = wrapped_embed_multimodal
    return "armed"
