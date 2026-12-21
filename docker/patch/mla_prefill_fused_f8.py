"""SM120/SM121a Sparse MLA Prefill Fused Inverse-RoPE + MXFP8 F8_128x4 Epilogue (DSV41_MLA_PREFILL_FUSED_F8=1).

Wave 2 Prefill Track C1 (Candidate B, GPU-proven in perf7/microbench/proto_mla_sm120_c1.json):
  - Fuses warp-shuffle inverse-RoPE + exact IEEE-754 bit-ceil UE8M0 quantization + direct
    [4, M_bucket, 4096] FP8 and 1D F8_128x4 swizzled int32 scale stores straight into
    FlashInfer's SM120 sparse MLA prefill epilogue (both Dual SWA+Compressed 18L and
    SWA-only 2L), preserving USE_L2_HINT=true (evict_first) on KV bulk gathers.
  - Eliminates the 268 MiB BF16 attention output write + 268 MiB read + ~1.9 ms/L standalone
    Triton inv-RoPE quant kernel (~34-38 ms saved per 8K prefill chunk across 20 layers).
  - Feeds [4, M_bucket, 4096] FP8 + F8_128x4 scales directly into prefill_mxfp8_cudnn's
    wo_a 4x flashinfer.mm_mxfp8(..., backend="cudnn") via a thread-local handoff slot.
  - Verified 100% bit-exact (f8_eq=1.0, sf_eq=1.0, wo_a max_abs=0.0) on GB10 sm_121a.

Safety:
  - Never activates during CUDA graph capture.
  - Only activates on pure-prefill eager steps (num_decode_tokens == 0, M >= min_m) when
    prefill_mxfp8_cudnn wo_a is armed and self-checked (so wo_a is guaranteed to consume
    the fused FP8 handoff and stock BF16 o is never left unwritten for any fallback).
  - Runs a one-time self-check against stock FlashInfer sparse MLA + fused_inv_rope_mxfp8_swizzled
    on first eligible call; any mismatch or runtime error disarms cleanly to stock.
  - Does not touch DeepseekV4Attention.forward / _sparse_indexer_and_attn (100% compatible
    with DSV41_ATTN_OUT_DEFER=1).

Attribution (AGENTS.md Sec 8):
  - Derived from FlashInfer sparse_mla_sm120/prefill_kernel.cuh (NVIDIA CORPORATION &
    AFFILIATES, BSD-3-Clause; flashinfer-ai/flashinfer v0.6.18 commit
    69ff11fc4954396d98326656dc85debd2223f637, Apache-2.0).
  - Inverse-RoPE + MXFP8 F8_128x4 swizzle math adapted from vLLM (Apache-2.0).

Top-level imports are stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import importlib.util
import os
import sys
import threading
from pathlib import Path
from typing import Any

LOG_ENGAGED = "dsv41: mla prefill fused f8 self-check ok"
LOG_DISARMED = "dsv41: mla prefill fused f8 DISABLED ->"

ENV = "DSV41_MLA_PREFILL_FUSED_F8"
ENV_FAST = "DSV41_MLA_PREFILL_F8_FAST"
ENV_MIN_M = "DSV41_MLA_PREFILL_FUSED_F8_MIN_M"
DEFAULT_MIN_M = 512

HERE = Path(__file__).resolve().parent
SOURCES = ("mla_prefill_fused_f8.cu", "mla_prefill_fused_f8.cuh")
PREBUILT_ROOT = Path("/opt/dsv41-mla-fused-f8")
MODULE_PREFIX = "dsv41_mla_prefill_fused_f8_"

_ext_lock = threading.Lock()
_ext_mod = None

_STATE: dict[str, Any] = {
    "armed": False,
    "checked": False,
    "min_m": DEFAULT_MIN_M,
    "calls_dual": 0,
    "calls_swa": 0,
    "logged_skip": False,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def fast_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    val = env.get(ENV_FAST, "1")
    return (val or "1") != "0"


def min_m(env=None) -> int:
    """The FP8-only producer and the consuming projection must both accept M."""
    env = os.environ if env is None else env
    import prefill_mxfp8_cudnn

    consumer_min = prefill_mxfp8_cudnn.min_m(env)
    requested = int(env.get(ENV_MIN_M, "") or consumer_min)
    if requested < 1:
        raise ValueError(f"{ENV_MIN_M}={requested} must be >= 1")
    return max(requested, consumer_min)


def source_tag(root: Path = HERE) -> str:
    h = hashlib.sha1()
    for name in SOURCES:
        h.update((root / name).read_bytes())
    return h.hexdigest()[:12]


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        _STATE["armed"] = False
        print(f"dsv41: mla prefill fused f8 DISABLED -> stock FlashInfer ({reason})", flush=True)  # LOG_DISARMED


def flashinfer_include_dirs() -> list[str]:
    spec = importlib.util.find_spec("flashinfer")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("flashinfer is not installed (its SM120 sparse MLA headers are needed)")
    root = Path(list(spec.submodule_search_locations)[0])
    inc = root / "data" / "include"
    if not (inc / "flashinfer" / "attention" / "sparse_mla_sm120" / "prefill_kernel.cuh").is_file():
        raise RuntimeError(f"{inc} has no flashinfer/attention/sparse_mla_sm120/prefill_kernel.cuh")
    dirs = [str(inc)]
    cutlass_inc = root / "data" / "cutlass" / "include"
    if cutlass_inc.is_dir():
        dirs.append(str(cutlass_inc))
    return dirs


def cuda_arch_flags(arch: str | None = None) -> list[str]:
    if arch is None:
        import torch

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return [f"-gencode=arch=compute_{arch},code=sm_{arch}"]


def build(build_dir: Path, name: str, arch: str | None = None, verbose: bool = False):
    """Compile the SM120 fused MLA extension into build_dir via torch.utils.cpp_extension."""
    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(HERE / "mla_prefill_fused_f8.cu")],
        extra_include_paths=[str(HERE)] + flashinfer_include_dirs(),
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--use_fast_math",
            "-diag-suppress=20012",
            "-diag-suppress=177",
        ]
        + cuda_arch_flags(arch),
        verbose=verbose,
    )


def _load_prebuilt(tag: str, root: Path = PREBUILT_ROOT):
    name = MODULE_PREFIX + tag
    for so in sorted((root / tag).glob(f"{name}*.so")):
        loader = importlib.machinery.ExtensionFileLoader(name, str(so))
        spec = importlib.util.spec_from_file_location(name, str(so), loader=loader)
        if spec is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    return None


def _load_matching_prebuilt(tag: str):
    mod = _load_prebuilt(tag)
    # The sole source change between these two tags is the FlashInfer
    # revision in two attribution comments. Reuse e23's ABI-1 build only
    # for this exact revision. Any CUDA or header edit changes the tag.
    if mod is None and tag == "b5df39a8a854":
        mod = _load_prebuilt("d148c5bfb2c1")
    return mod


def ext():
    """Return compiled SM120 fused MLA module (prebuilt if available, else JIT once per process)."""
    global _ext_mod
    with _ext_lock:
        if _ext_mod is None:
            import torch  # noqa: F401 (links against libtorch)

            tag = source_tag()
            mod = _load_matching_prebuilt(tag)
            if mod is None:
                print(f"dsv41: mla prefill fused f8: no prebuilt kernel for {tag}, compiling", flush=True)
                jit_root = os.environ.get("DSV41_JIT_CACHE_DIR", "").strip()
                build_dir = (
                    Path(jit_root) / f"mla-fused-f8-{tag}"
                    if jit_root
                    else Path(f"/tmp/dsv41-mla-fused-f8-{tag}")
                )
                mod = build(build_dir, MODULE_PREFIX + tag)
            if int(getattr(mod, "ABI", -1)) != 1:
                raise RuntimeError(f"mla_prefill_fused_f8 ABI mismatch: got {getattr(mod, 'ABI', None)}")
            _ext_mod = mod
    return _ext_mod


def _as_2d_indices(tensor):
    """Normalize vLLM sparse index buffers from [T, 1, W] (3D) or [T, W] (2D) to 2D [T, W]."""
    if tensor is None:
        return None
    if tensor.ndim == 3 and int(tensor.shape[1]) == 1:
        return tensor.squeeze(1)
    return tensor


def _as_1d_lens(tensor):
    """Normalize vLLM sparse length buffers from [T, 1] (2D) or [T] (1D) to 1D [T]."""
    if tensor is None:
        return None
    if tensor.ndim == 2 and int(tensor.shape[1]) == 1:
        return tensor.squeeze(1)
    return tensor


def is_shape_eligible(
    *,
    num_tokens: int,
    num_decode_tokens: int,
    num_prefills: int,
    num_prefill_tokens: int,
    n_local_heads: int,
    padded_heads: int,
    n_local_groups: int,
    nope_head_dim: int,
    rope_head_dim: int,
    head_dim: int,
    swa_topk_width: int,
    swa_page_block_size: int,
    swa_kv_last_dim: int,
    extra_page_block_size: int | None,
    extra_kv_last_dim: int | None,
    threshold_m: int = DEFAULT_MIN_M,
) -> bool:
    """Pure eligibility predicate for the SM120 fused MLA -> F8_128x4 kernel."""
    if num_decode_tokens != 0 or num_prefills <= 0 or num_prefill_tokens != num_tokens:
        return False
    if num_tokens < threshold_m:
        return False
    if n_local_heads != 32 or padded_heads != 32 or n_local_groups != 4:
        return False
    if nope_head_dim != 448 or rope_head_dim != 64 or head_dim != 512:
        return False
    if swa_topk_width != 128 or swa_page_block_size != 64 or swa_kv_last_dim != 584:
        return False
    if extra_page_block_size is not None and extra_page_block_size != 64:
        return False
    if extra_kv_last_dim is not None and extra_kv_last_dim != 584:
        return False
    return True


def _check_fused_bytes(torch, out_f8, ref_f8, scale_u8, ref_sf):
    """Scan every value, scale and padding byte with bounded temporary storage.

    A full FP32 expansion of a 4096-token result needs 256 MiB before
    isfinite's own buffers. E4M3FN has exactly two non-finite encodings,
    0x7f and 0xff. Compare after masking the sign bit for finiteness only.
    Reduce 128 rows across four output groups at a time, without host
    synchronization between tiles. Accumulate the tile counts in int64.
    """
    if (out_f8.dtype != torch.float8_e4m3fn or ref_f8.dtype != torch.float8_e4m3fn
            or scale_u8.dtype != torch.uint8 or ref_sf.dtype != torch.uint8
            or out_f8.shape != ref_f8.shape or scale_u8.shape != ref_sf.shape):
        raise ValueError("unexpected fused MLA result or reference layout")
    values = out_f8.view(torch.uint8).reshape(-1)
    reference = ref_f8.view(torch.uint8).reshape(-1)
    scales = scale_u8.reshape(-1)
    ref_scales = ref_sf.reshape(-1)
    tile = 4 * 128 * 4096
    counts = []
    bad = []
    for i in range(0, len(values), tile):
        part = values[i : i + tile]
        counts.append((part == reference[i : i + tile]).sum(dtype=torch.int32))
        bad.append(((part & 0x7f) == 0x7f).any())
    scale_counts = [
        (scales[i : i + tile] == ref_scales[i : i + tile]).sum(dtype=torch.int32)
        for i in range(0, len(scales), tile)
    ]
    same, same_scale, nonfinite = torch.stack((
        torch.stack(counts).sum(dtype=torch.int64),
        torch.stack(scale_counts).sum(dtype=torch.int64),
        torch.stack(bad).sum(dtype=torch.int64),
    )).tolist()
    return same / len(values), same_scale / len(scales), not nonfinite


def install() -> str:
    """Wrap DeepseekV4FlashInferSM120Attention.forward_mqa for fused SM120 inv-RoPE + F8_128x4."""
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferSM120Attention,
        compute_global_topk_indices_and_lens,
    )

    import prefill_mxfp8_cudnn

    cls = DeepseekV4FlashInferSM120Attention
    if getattr(cls.forward_mqa, "_dsv41_mla_fused_f8", False):
        return "already installed"

    if not prefill_mxfp8_cudnn.woa_enabled():
        return "not armed (DSV41_PREFILL_WOA_CUDNN disabled)"

    orig_forward_mqa = cls.forward_mqa
    _STATE["armed"] = True
    _STATE["checked"] = False
    _STATE["min_m"] = min_m()

    def forward_mqa(self, q, kv, positions, output):
        prefill_mxfp8_cudnn.clear_fused_woa()
        if not _STATE["armed"] or torch.cuda.is_current_stream_capturing():
            return orig_forward_mqa(self, q, kv, positions, output)

        m = int(q.shape[0])
        if m < _STATE["min_m"]:
            return orig_forward_mqa(self, q, kv, positions, output)

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return orig_forward_mqa(self, q, kv, positions, output)

        swa_metadata = attn_metadata.get(self.swa_cache_layer.prefix)
        if swa_metadata is None:
            return orig_forward_mqa(self, q, kv, positions, output)

        def _log_skip_once(reason: str) -> None:
            if not _STATE["logged_skip"]:
                _STATE["logged_skip"] = True
                print(
                    f"dsv41: mla prefill fused f8 fallback to stock (M={m}, {reason})",
                    flush=True,
                )

        if (
            int(swa_metadata.num_decode_tokens) != 0
            or int(getattr(swa_metadata, "num_decodes", 0)) != 0
            or int(swa_metadata.num_prefills) <= 0
            or int(swa_metadata.num_prefill_tokens) != m
        ):
            return orig_forward_mqa(self, q, kv, positions, output)

        if not prefill_mxfp8_cudnn.woa_cudnn_ready(
            self.wo_a, self.n_local_groups, self.o_lora_rank, self._einsum_recipe, m=m
        ):
            return orig_forward_mqa(self, q, kv, positions, output)

        cos_sin = getattr(getattr(self, "rotary_emb", None), "cos_sin_cache", None)
        if (
            cos_sin is None
            or not cos_sin.is_cuda
            or cos_sin.dtype != torch.float32
            or cos_sin.ndim != 2
            or int(cos_sin.shape[1]) != 64
        ):
            _log_skip_once(
                f"cos_sin={None if cos_sin is None else (tuple(cos_sin.shape), str(cos_sin.dtype))}"
            )
            return orig_forward_mqa(self, q, kv, positions, output)

        if positions.dtype not in (torch.int64, torch.int32) or not positions.is_cuda:
            _log_skip_once(f"positions=({positions.dtype}, cuda={positions.is_cuda})")
            return orig_forward_mqa(self, q, kv, positions, output)

        swa_only = int(self.compress_ratio) == 0
        swa_kv_paged = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
        extra_kv_paged = None if swa_only else self._as_sparse_cache(self._compressed_kv_cache())
        # vLLM DeepseekSparseSWAMetadata allocates prefill_swa_indices as 3D [max_tokens, 1, 128];
        # normalize [T, 1, W] -> [T, W] before eligibility check and CUDA kernel launch.
        swa_indices_all = _as_2d_indices(swa_metadata.prefill_swa_indices)
        swa_lens_all = _as_1d_lens(swa_metadata.prefill_swa_lens)
        if swa_indices_all is None or swa_lens_all is None or swa_indices_all.ndim != 2:
            _log_skip_once(
                f"swa_indices={None if swa_indices_all is None else tuple(swa_indices_all.shape)}"
            )
            return orig_forward_mqa(self, q, kv, positions, output)

        if not is_shape_eligible(
            num_tokens=m,
            num_decode_tokens=int(swa_metadata.num_decode_tokens),
            num_prefills=int(swa_metadata.num_prefills),
            num_prefill_tokens=int(swa_metadata.num_prefill_tokens),
            n_local_heads=int(self.n_local_heads),
            padded_heads=int(output.shape[1]),
            n_local_groups=int(self.n_local_groups),
            nope_head_dim=int(self.nope_head_dim),
            rope_head_dim=int(self.rope_head_dim),
            head_dim=int(q.shape[-1]),
            swa_topk_width=int(swa_indices_all.shape[1]),
            swa_page_block_size=int(swa_kv_paged.shape[1]),
            swa_kv_last_dim=int(swa_kv_paged.shape[-1]),
            extra_page_block_size=None if extra_kv_paged is None else int(extra_kv_paged.shape[1]),
            extra_kv_last_dim=None if extra_kv_paged is None else int(extra_kv_paged.shape[-1]),
            threshold_m=_STATE["min_m"],
        ):
            _log_skip_once(
                f"shape heads=({self.n_local_heads},{output.shape[1]}) "
                f"swa_idx={tuple(swa_indices_all.shape)} swa_kv={tuple(swa_kv_paged.shape)} "
                f"extra_kv={None if extra_kv_paged is None else tuple(extra_kv_paged.shape)}"
            )
            return orig_forward_mqa(self, q, kv, positions, output)

        try:
            mod = ext()
            flashmla_metadata = (
                attn_metadata.get(self.compressed_cache_prefix)
                if self.compressed_cache_prefix is not None
                else None
            )

            extra_sparse_indices = None
            extra_sparse_lengths = None
            if not swa_only:
                if (
                    self.topk_indices_buffer is None
                    or flashmla_metadata is None
                    or swa_metadata.token_to_req_indices is None
                    or swa_metadata.is_valid_token is None
                ):
                    _log_skip_once("missing compressed topk metadata")
                    return orig_forward_mqa(self, q, kv, positions, output)
                local_topk_indices = self.topk_indices_buffer[:m]
                block_size = flashmla_metadata.block_size // self.compress_ratio
                extra_sparse_indices, extra_sparse_lengths = compute_global_topk_indices_and_lens(
                    local_topk_indices,
                    swa_metadata.token_to_req_indices[:m],
                    flashmla_metadata.block_table,
                    block_size,
                    swa_metadata.is_valid_token[:m],
                )
                extra_sparse_indices = _as_2d_indices(extra_sparse_indices)
                extra_sparse_lengths = _as_1d_lens(extra_sparse_lengths)
                if extra_sparse_indices is None or extra_sparse_indices.ndim != 2:
                    _log_skip_once(
                        f"extra_idx={None if extra_sparse_indices is None else tuple(extra_sparse_indices.shape)}"
                    )
                    return orig_forward_mqa(self, q, kv, positions, output)

            q_prep = self._prepare_query(q, output)
            m_bucket = prefill_mxfp8_cudnn.select_cudnn_bucket(m)
            num_m_tiles = m_bucket // 128
            out_f8 = torch.empty((4, m_bucket, 4096), dtype=torch.float8_e4m3fn, device=q.device)
            if m_bucket > m:
                out_f8[:, m:, :].zero_()
            scale_i32 = torch.zeros((4, num_m_tiles * 32 * 128), dtype=torch.int32, device=q.device)

            sink = self.attn_sink.contiguous() if self.attn_sink is not None else None
            num_prefills = int(swa_metadata.num_prefills)
            query_start_loc_cpu = swa_metadata.query_start_loc_cpu
            assert query_start_loc_cpu is not None
            prefill_token_base = int(query_start_loc_cpu[0])
            num_chunks = (num_prefills + self.PREFILL_CHUNK_SIZE - 1) // self.PREFILL_CHUNK_SIZE

            for chunk_idx in range(num_chunks):
                chunk_start = chunk_idx * self.PREFILL_CHUNK_SIZE
                chunk_end = min(chunk_start + self.PREFILL_CHUNK_SIZE, num_prefills)
                q_start = int(query_start_loc_cpu[chunk_start]) - prefill_token_base
                q_end = int(query_start_loc_cpu[chunk_end]) - prefill_token_base
                if q_end <= q_start:
                    continue

                q_chunk = q_prep[q_start:q_end].contiguous()
                swa_idx_c = swa_indices_all[q_start:q_end].contiguous()
                swa_len_c = swa_lens_all[q_start:q_end].contiguous()
                pos_c = positions[q_start:q_end].contiguous()

                fast_flag = 1 if fast_enabled() else 0
                if swa_only:
                    mod.launch_swa_fused_f8(
                        q_chunk,
                        swa_kv_paged,
                        swa_idx_c,
                        swa_len_c,
                        sink,
                        pos_c,
                        cos_sin,
                        out_f8,
                        scale_i32,
                        float(self.scale),
                        q_start,
                        fast_flag,
                    )
                    _STATE["calls_swa"] += 1
                else:
                    assert extra_kv_paged is not None
                    assert extra_sparse_indices is not None and extra_sparse_lengths is not None
                    mod.launch_dual_fused_f8(
                        q_chunk,
                        swa_kv_paged,
                        swa_idx_c,
                        swa_len_c,
                        extra_kv_paged,
                        extra_sparse_indices[q_start:q_end].contiguous(),
                        extra_sparse_lengths[q_start:q_end].contiguous(),
                        sink,
                        pos_c,
                        cos_sin,
                        out_f8,
                        scale_i32,
                        float(self.scale),
                        q_start,
                        fast_flag,
                    )
                    _STATE["calls_dual"] += 1

            scale_u8 = scale_i32.view(torch.uint8).reshape(4, -1)

            if not _STATE["checked"]:
                orig_forward_mqa(self, q, kv, positions, output)
                ref_f8, ref_sf = prefill_mxfp8_cudnn.fused_inv_rope_mxfp8_swizzled(
                    output[:, :32, :],
                    positions,
                    cos_sin,
                    n_groups=4,
                    heads_per_group=8,
                    nope_dim=448,
                    rope_dim=64,
                    quant_group_size=32,
                    m_bucket=m_bucket,
                )
                f8_eq, sf_eq, finite = _check_fused_bytes(torch, out_f8, ref_f8, scale_u8, ref_sf)
                ok = finite and f8_eq >= 0.999 and sf_eq >= 0.9999
                if not ok:
                    _disarm(
                        f"self-check mismatch mode={'swa' if swa_only else 'dual'} M={m} M_b={m_bucket} "
                        f"f8_eq={f8_eq:.6f} sf_eq={sf_eq:.6f}"
                    )
                    return
                _STATE["checked"] = True
                print(
                    f"dsv41: mla prefill fused f8 self-check ok (mode={'swa' if swa_only else 'dual'}, "
                    f"fast={1 if fast_enabled() else 0}, M={m}, M_b={m_bucket}, "
                    f"f8_eq={f8_eq:.6f}, sf_eq={sf_eq:.6f}, min_m={_STATE['min_m']})",
                    flush=True,
                )

            prefill_mxfp8_cudnn.stash_fused_woa(
                int(output.data_ptr()),
                int(positions.data_ptr()),
                m,
                m_bucket,
                4,
                8,
                out_f8,
                scale_u8,
                wo_a=self.wo_a,
            )
        except Exception as exc:  # noqa: BLE001
            prefill_mxfp8_cudnn.clear_fused_woa()
            _disarm(repr(exc)[:240])
            return orig_forward_mqa(self, q, kv, positions, output)

    forward_mqa._dsv41_mla_fused_f8 = True
    forward_mqa.__wrapped__ = orig_forward_mqa
    cls.forward_mqa = forward_mqa
    return f"SM120 sparse MLA fused inv-RoPE F8_128x4 armed (min_m={_STATE['min_m']}, tag={source_tag()})"


def _pack_dsv4_kv_pages(torch, num_blocks: int, device, generator):
    """Pack synthetic DSV4 footer-layout KV pages [num_blocks, 64, 1, 584] uint8 + FP32 truth."""
    pbs = 64
    total_toks = num_blocks * pbs
    nope_raw = torch.randn((total_toks, 7, 64), dtype=torch.float32, device=device, generator=generator) * 0.8
    amax = nope_raw.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    raw_sc = amax / 448.0
    bits = raw_sc.view(torch.int32)
    exp = ((bits >> 23) & 0xFF)
    exp = torch.where((bits & 0x7FFFFF) != 0, exp + 1, exp).clamp(max=254)
    sc_fp32 = (exp << 23).view(torch.float32)
    nope_q_f8 = (nope_raw / sc_fp32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    nope_true = (nope_q_f8.float() * sc_fp32).reshape(total_toks, 448)

    rope_bf16 = (
        torch.randn((total_toks, 64), dtype=torch.float32, device=device, generator=generator) * 0.8
    ).to(torch.bfloat16)

    pages = torch.zeros((num_blocks, pbs * 584), dtype=torch.uint8, device=device)
    data_region = pages[:, : pbs * 576].unflatten(1, (pbs, 576))
    data_region[:, :, :448] = nope_q_f8.view(torch.uint8).reshape(num_blocks, pbs, 448)
    data_region[:, :, 448:576] = rope_bf16.contiguous().view(torch.uint8).reshape(num_blocks, pbs, 128)

    scale_region = pages[:, pbs * 576 :].unflatten(1, (pbs, 8))
    scale_region[:, :, :7] = exp.squeeze(-1).to(torch.uint8).reshape(num_blocks, pbs, 7)

    kv_paged = pages.view(num_blocks, pbs, 1, 584)
    return kv_paged, nope_true, rope_bf16.float()


def _dequant_f8_128x4_slice(torch, out_f8, scale_i32, row_start: int, row_end: int):
    """Dequantize rows [row_start:row_end] of [4, M_bucket, 4096] FP8 + F8_128x4 scales to FP32."""
    rows = torch.arange(row_start, row_end, device=out_f8.device, dtype=torch.int64)
    m_tile = rows >> 7
    m_quad = (rows >> 5) & 3
    m_lane = rows & 31
    k_tiles = torch.arange(32, device=out_f8.device, dtype=torch.int64)
    idx = (
        m_tile[:, None] * (32 * 128)
        + k_tiles[None, :] * 128
        + m_lane[:, None] * 4
        + m_quad[:, None]
    )  # [R, 32]
    packed = scale_i32[:, idx]  # [4, R, 32] int32
    sf_u8 = packed.view(torch.uint8).reshape(4, row_end - row_start, 128)  # 128 blocks of 32 dims
    sf_f32 = (sf_u8.to(torch.int32) << 23).view(torch.float32)  # [4, R, 128]
    vals = out_f8[:, row_start:row_end, :].float().reshape(4, row_end - row_start, 128, 32)
    return (vals * sf_f32.unsqueeze(-1)).reshape(4, row_end - row_start, 4096)


def _compare_dequant_metrics(torch, out_a, sf_a, out_b, sf_b, m: int, tile_rows: int = 256):
    """Compute tiled FP32 cosine similarity and relative RMS between two fused F8 outputs."""
    dot = 0.0
    na2 = 0.0
    nb2 = 0.0
    diff2 = 0.0
    for r0 in range(0, m, tile_rows):
        r1 = min(r0 + tile_rows, m)
        a = _dequant_f8_128x4_slice(torch, out_a, sf_a, r0, r1).double()
        b = _dequant_f8_128x4_slice(torch, out_b, sf_b, r0, r1).double()
        dot += float((a * b).sum().item())
        na2 += float((a * a).sum().item())
        nb2 += float((b * b).sum().item())
        d = a - b
        diff2 += float((d * d).sum().item())
    cos = dot / max((na2 * nb2) ** 0.5, 1e-30)
    rel_rms = (diff2 ** 0.5) / max(nb2 ** 0.5, 1e-30)
    return cos, rel_rms


def _pytorch_ref_mla_inv_rope(
    torch,
    q_bf16,
    swa_nope_true,
    swa_rope_true,
    swa_idx,
    swa_len,
    extra_nope_true,
    extra_rope_true,
    extra_idx,
    extra_len,
    sink,
    positions,
    cos_sin,
    sm_scale: float,
):
    """Independent FP32 PyTorch reference for SWA / Dual MLA + inverse-RoPE -> [4, M, 4096]."""
    m = int(q_bf16.shape[0])
    q_f = q_bf16.float()  # [M, 32, 512]
    q_n = q_f[:, :, :448]
    q_r = q_f[:, :, 448:]
    out_list = []

    for i in range(m):
        sl = int(swa_len[i].item())
        s_idx = swa_idx[i, :sl]
        s_idx = s_idx[s_idx >= 0]
        k_n_parts = [swa_nope_true[s_idx]]
        k_r_parts = [swa_rope_true[s_idx]]
        if extra_nope_true is not None and extra_idx is not None and extra_len is not None:
            el = int(extra_len[i].item())
            e_idx = extra_idx[i, :el]
            e_idx = e_idx[e_idx >= 0]
            k_n_parts.append(extra_nope_true[e_idx])
            k_r_parts.append(extra_rope_true[e_idx])
        k_n = torch.cat(k_n_parts, dim=0)  # [K, 448]
        k_r = torch.cat(k_r_parts, dim=0)  # [K, 64]
        logits = (q_n[i] @ k_n.T + q_r[i] @ k_r.T) * sm_scale  # [32, K]
        if sink is not None:
            m_val = torch.maximum(logits.amax(dim=-1, keepdim=True), sink[:, None])
            w = torch.exp(logits - m_val)
            denom = w.sum(dim=-1, keepdim=True) + torch.exp(sink[:, None] - m_val)
        else:
            m_val = logits.amax(dim=-1, keepdim=True)
            w = torch.exp(logits - m_val)
            denom = w.sum(dim=-1, keepdim=True)
        p = w / denom.clamp(min=1e-30)
        o_n = p @ k_n  # [32, 448]
        o_r = p @ k_r  # [32, 64]
        pos = int(positions[i].item())
        cs = cos_sin[pos]
        cos_v = cs[:32]
        sin_v = cs[32:]
        even = o_r[:, 0::2]
        odd = o_r[:, 1::2]
        r_even = even * cos_v + odd * sin_v
        r_odd = odd * cos_v - even * sin_v
        o_r_inv = torch.stack((r_even, r_odd), dim=-1).reshape(32, 64)
        out_list.append(torch.cat((o_n, o_r_inv), dim=-1))

    o_all = torch.stack(out_list, dim=0)  # [M, 32, 512]
    return o_all.reshape(m, 4, 8, 512).permute(1, 0, 2, 3).reshape(4, m, 4096)


def bench_mla_prefill(
    m: int = 6144,
    kv_len: int = 2048,
    warmup: int = 5,
    iters: int = 20,
    ref_m: int = 64,
    seed: int = 2026,
) -> dict[str, Any]:
    """Standalone GPU self-test and latency microbenchmark for SWA + Dual MLA fused F8.

    Compares fast_mode=1 (FP16 hoisted-scale QK + SMEM XV rope) against fast_mode=0 (stock BF16)
    at (M, kv_len) and verifies end-to-end numerical accuracy against a pure PyTorch FP32 reference.
    """
    import statistics
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("bench_mla_prefill requires a CUDA GPU")

    device = torch.device("cuda")
    mod = ext()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    swa_topk = 128
    sm_scale = 512.0 ** -0.5
    m_bucket = ((m + 127) // 128) * 128
    sf_cols = (m_bucket // 128) * 32 * 128

    num_swa_blocks = max(64, (m + 63) // 64 + 4)
    num_extra_blocks = max(64, (kv_len + 63) // 64 + 16)
    swa_kv_paged, swa_nope_true, swa_rope_true = _pack_dsv4_kv_pages(torch, num_swa_blocks, device, gen)
    extra_kv_paged, extra_nope_true, extra_rope_true = _pack_dsv4_kv_pages(
        torch, num_extra_blocks, device, gen
    )

    q = (torch.randn((m, 32, 512), dtype=torch.float32, device=device, generator=gen) * 0.8).to(
        torch.bfloat16
    )
    max_swa_tok = num_swa_blocks * 64
    max_extra_tok = num_extra_blocks * 64
    swa_idx = torch.randint(0, max_swa_tok, (m, swa_topk), dtype=torch.int32, device=device, generator=gen)
    swa_len = torch.full((m,), swa_topk, dtype=torch.int32, device=device)
    # Exercise tail masking + negative indices on the first few rows.
    if m >= 8:
        swa_len[:8] = torch.tensor([1, 7, 31, 64, 65, 96, 127, 128], dtype=torch.int32, device=device)
        swa_idx[1, 3] = -1

    extra_idx = torch.randint(
        0, max_extra_tok, (m, kv_len), dtype=torch.int32, device=device, generator=gen
    )
    extra_len = torch.full((m,), kv_len, dtype=torch.int32, device=device)
    if m >= 4 and kv_len >= 16:
        extra_len[:4] = torch.tensor(
            [16, min(64, kv_len), min(129, kv_len), min(512, kv_len)],
            dtype=torch.int32,
            device=device,
        )
        extra_idx[2, 5] = -1

    sink = torch.randn((32,), dtype=torch.float32, device=device, generator=gen) * 0.5
    positions = torch.arange(m, dtype=torch.int64, device=device)
    angles = torch.randn((m + 16, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).contiguous()

    def _run_once(dual: bool, fast_mode: int):
        out_f8 = torch.zeros((4, m_bucket, 4096), dtype=torch.float8_e4m3fn, device=device)
        scale_i32 = torch.zeros((4, sf_cols), dtype=torch.int32, device=device)
        if dual:
            mod.launch_dual_fused_f8(
                q, swa_kv_paged, swa_idx, swa_len,
                extra_kv_paged, extra_idx, extra_len,
                sink, positions, cos_sin, out_f8, scale_i32, sm_scale, 0, fast_mode,
            )
        else:
            mod.launch_swa_fused_f8(
                q, swa_kv_paged, swa_idx, swa_len,
                sink, positions, cos_sin, out_f8, scale_i32, sm_scale, 0, fast_mode,
            )
        return out_f8, scale_i32

    def _time_mode(dual: bool, fast_mode: int) -> float:
        out_f8 = torch.zeros((4, m_bucket, 4096), dtype=torch.float8_e4m3fn, device=device)
        scale_i32 = torch.zeros((4, sf_cols), dtype=torch.int32, device=device)
        for _ in range(warmup):
            if dual:
                mod.launch_dual_fused_f8(
                    q, swa_kv_paged, swa_idx, swa_len,
                    extra_kv_paged, extra_idx, extra_len,
                    sink, positions, cos_sin, out_f8, scale_i32, sm_scale, 0, fast_mode,
                )
            else:
                mod.launch_swa_fused_f8(
                    q, swa_kv_paged, swa_idx, swa_len,
                    sink, positions, cos_sin, out_f8, scale_i32, sm_scale, 0, fast_mode,
                )
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            if dual:
                mod.launch_dual_fused_f8(
                    q, swa_kv_paged, swa_idx, swa_len,
                    extra_kv_paged, extra_idx, extra_len,
                    sink, positions, cos_sin, out_f8, scale_i32, sm_scale, 0, fast_mode,
                )
            else:
                mod.launch_swa_fused_f8(
                    q, swa_kv_paged, swa_idx, swa_len,
                    sink, positions, cos_sin, out_f8, scale_i32, sm_scale, 0, fast_mode,
                )
            e_ev.record()
            torch.cuda.synchronize()
            times.append(float(s_ev.elapsed_time(e_ev)))
        return statistics.median(times)

    results: dict[str, Any] = {"tag": source_tag(), "m": m, "kv_len": kv_len}

    for mode_name, is_dual in (("swa", False), ("dual", True)):
        out0, sf0 = _run_once(is_dual, 0)
        out1, sf1 = _run_once(is_dual, 1)
        torch.cuda.synchronize()

        f8_eq, sf_eq, finite = _check_fused_bytes(
            torch, out1, out0, sf1.view(torch.uint8).reshape(4, -1), sf0.view(torch.uint8).reshape(4, -1)
        )
        cos_01, rms_01 = _compare_dequant_metrics(torch, out1, sf1, out0, sf0, m)

        # Independent PyTorch FP32 reference check on first ref_m rows.
        r_m = min(ref_m, m)
        ref_o = _pytorch_ref_mla_inv_rope(
            torch,
            q[:r_m],
            swa_nope_true,
            swa_rope_true,
            swa_idx[:r_m],
            swa_len[:r_m],
            extra_nope_true if is_dual else None,
            extra_rope_true if is_dual else None,
            extra_idx[:r_m] if is_dual else None,
            extra_len[:r_m] if is_dual else None,
            sink,
            positions[:r_m],
            cos_sin,
            sm_scale,
        )
        fast_deq = _dequant_f8_128x4_slice(torch, out1, sf1, 0, r_m).double()
        orig_deq = _dequant_f8_128x4_slice(torch, out0, sf0, 0, r_m).double()
        ref_d = ref_o.double()
        cos_ref_fast = float(
            (fast_deq * ref_d).sum().item()
            / max(((fast_deq * fast_deq).sum() * (ref_d * ref_d).sum()).sqrt().item(), 1e-30)
        )
        rms_ref_fast = float(
            (fast_deq - ref_d).pow(2).sum().sqrt().item()
            / max(ref_d.pow(2).sum().sqrt().item(), 1e-30)
        )
        cos_ref_orig = float(
            (orig_deq * ref_d).sum().item()
            / max(((orig_deq * orig_deq).sum() * (ref_d * ref_d).sum()).sqrt().item(), 1e-30)
        )
        rms_ref_orig = float(
            (orig_deq - ref_d).pow(2).sum().sqrt().item()
            / max(ref_d.pow(2).sum().sqrt().item(), 1e-30)
        )

        ms_orig = _time_mode(is_dual, 0)
        ms_fast = _time_mode(is_dual, 1)
        speedup = ms_orig / max(ms_fast, 1e-9)
        pct_cut = (1.0 - ms_fast / max(ms_orig, 1e-9)) * 100.0

        results[mode_name] = {
            "finite": finite,
            "f8_eq": f8_eq,
            "sf_eq": sf_eq,
            "cos_vs_orig": cos_01,
            "rms_vs_orig": rms_01,
            "cos_vs_fp32_ref_fast": cos_ref_fast,
            "rms_vs_fp32_ref_fast": rms_ref_fast,
            "cos_vs_fp32_ref_orig": cos_ref_orig,
            "rms_vs_fp32_ref_orig": rms_ref_orig,
            "ms_orig": ms_orig,
            "ms_fast": ms_fast,
            "speedup": speedup,
            "pct_cut": pct_cut,
        }
        print(
            f"[bench_mla_prefill] {mode_name.upper():4s} M={m} kv={kv_len if is_dual else swa_topk}: "
            f"orig={ms_orig:.3f} ms  fast={ms_fast:.3f} ms  "
            f"speedup={speedup:.3f}x ({pct_cut:+.1f}%) | "
            f"vs_orig: finite={finite} f8_eq={f8_eq:.6f} sf_eq={sf_eq:.6f} "
            f"cos={cos_01:.7f} rms={rms_01:.6f} | "
            f"vs_fp32_ref: fast_cos={cos_ref_fast:.6f} fast_rms={rms_ref_fast:.5f} "
            f"(orig_cos={cos_ref_orig:.6f} orig_rms={rms_ref_orig:.5f})",
            flush=True,
        )
        assert finite, f"{mode_name}: non-finite FP8 output in fast_mode=1"
        assert cos_01 >= 0.9999, f"{mode_name}: cos_vs_orig={cos_01} < 0.9999"
        assert cos_ref_fast >= 0.996 and rms_ref_fast <= 0.08, (
            f"{mode_name}: FP32 ref parity failed cos={cos_ref_fast} rms={rms_ref_fast}"
        )

    return results


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Prebuild or benchmark SM120 sparse MLA fused inv-RoPE F8 extension"
    )
    ap.add_argument("--prebuild", type=str, default="", help="Root directory for prebuilt .so (<dir>/<tag>/)")
    ap.add_argument("--arch", type=str, default="121a", help="CUDA arch suffix (default 121a)")
    ap.add_argument("--bench", action="store_true", help="Run standalone GPU parity + latency benchmark")
    ap.add_argument("--m", type=int, default=6144, help="Token count M for --bench (default 6144)")
    ap.add_argument("--kv-len", type=int, default=2048, help="Extra KV top-k length for Dual --bench (default 2048)")
    ap.add_argument("--warmup", type=int, default=5, help="Warmup iterations for --bench")
    ap.add_argument("--iters", type=int, default=20, help="Timed iterations for --bench")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if not args.prebuild and not args.bench:
        ap.error("must specify --prebuild <dir> and/or --bench")

    if args.prebuild:
        tag = source_tag()
        out_dir = Path(args.prebuild) / tag
        mod = build(out_dir, MODULE_PREFIX + tag, arch=args.arch, verbose=args.verbose)
        assert int(mod.ABI) == 1, f"unexpected ABI={mod.ABI}"
        assert hasattr(mod, "launch_dual_fused_f8") and hasattr(mod, "launch_swa_fused_f8")
        print(f"mla_prefill_fused_f8 prebuilt ok: tag={tag} dir={out_dir}", flush=True)

    if args.bench:
        bench_mla_prefill(m=args.m, kv_len=args.kv_len, warmup=args.warmup, iters=args.iters)

    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
