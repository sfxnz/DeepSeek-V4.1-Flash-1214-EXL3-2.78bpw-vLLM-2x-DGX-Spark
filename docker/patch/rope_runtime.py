# SPDX-License-Identifier: MIT
"""Right-size the two FP32 DeepSeek V4.1 RoPE tables at construction time.

Targets vLLM 179dd0fa9 (Apache-2.0, https://github.com/vllm-project/vllm).
The scheduler bounds every target position by max_model_len. DFlash clamps
DSpark's query positions to max_model_len - 1, as does the Block-2 replay.
Only the position range changes. In particular, neither YaRN's frequency
calculation nor the model's original maximum position may be shortened.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import os

ENV_FLAG = "DSV41_ROPE_RUNTIME"
LOG_ENGAGED = ("dsv41: runtime RoPE engaged main", "dsv41: runtime RoPE engaged compressed")
LOG_DISARMED = "dsv41: runtime RoPE DISABLED"
# Bound the temporary FP32 phase matrix to 8 MiB. The final table spans
# the entire configured context, even for a full 1,048,576-token launch.
_PHASE_BYTES = 8 * 1024**2
_ROWS = ContextVar("dsv41_rope_rows", default=None)


def _rows(config, params, native_max):
    length = getattr(getattr(config, "model_config", None), "max_model_len", None)
    if not (type(length) is int and type(native_max) is int
            and 0 < length <= native_max and isinstance(params, dict)
            and params.get("is_deepseek_v4") is True
            and params.get("rope_type") in ("deepseek_yarn", "deepseek_llama_scaling")
            and params.get("rope_dim") == 64):
        return None
    base = params.get("original_max_position_embeddings")
    scale = params.get("factor")
    if (type(base) is not int or type(scale) not in (int, float)
            or base <= 0 or scale <= 0 or base * scale != native_max):
        return None
    return length


def _build_cache(layer, rows, torch):
    inv = layer._compute_inv_freq(layer.scaling_factor)
    width = inv.numel()
    tile = max(1, _PHASE_BYTES // (width * inv.element_size()))
    out = torch.empty((rows, 2 * width), dtype=inv.dtype, device=inv.device)
    for start in range(0, rows, tile):
        end = min(rows, start + tile)
        pos = torch.arange(start, end, device=inv.device, dtype=torch.float32)
        angles = torch.einsum("i,j -> ij", pos, inv)
        out[start:end, :width].copy_(angles.cos() * layer.mscale)
        out[start:end, width:].copy_(angles.sin() * layer.mscale)
        del angles
    full = int(layer.max_position_embeddings * layer.scaling_factor)
    saved = (full - rows) * 2 * width * inv.element_size()
    marker = ("dsv41: runtime RoPE engaged main" if layer.scaling_factor == 1
              else "dsv41: runtime RoPE engaged compressed")
    print(f"{marker} rows={rows} native={full} "
          f"theta={layer.base} tile_rows={tile} saved_bytes={saved}", flush=True)
    return out


def _bind(common_rope, cls, get_config, torch):
    get = common_rope.get_rope
    if getattr(get, "_dsv41_runtime_rope", False):
        return "already installed"
    compute = cls._compute_cos_sin_cache

    @wraps(compute)
    def cache(self):
        rows = _ROWS.get()
        if rows is None:
            return compute(self)
        return _build_cache(self, rows, torch)

    warned = False

    @wraps(get)
    def scoped(*args, **kwargs):
        nonlocal warned
        params = kwargs.get("rope_parameters")
        rows = _rows(get_config(), params, kwargs.get("max_position"))
        if rows is None or kwargs.get("dual_chunk_attention_config") is not None:
            if not warned:
                print(f"{LOG_DISARMED} unsupported configuration, using native table", flush=True)
                warned = True
            return get(*args, **kwargs)
        # get_rope includes the entire parameter mapping in its cache key.
        # Never hand a later, longer context the shorter table, even when
        # engines in the same process share vLLM's module-level dictionary.
        kwargs["rope_parameters"] = {**params, "_dsv41_runtime_rows": rows}
        token = _ROWS.set(rows)
        try:
            result = get(*args, **kwargs)
        finally:
            _ROWS.reset(token)
        if result.cos_sin_cache.shape[0] < rows:
            raise RuntimeError("DSV41 RoPE table shorter than the configured context")
        return result

    scoped._dsv41_runtime_rope = True
    cls._compute_cos_sin_cache = cache
    common_rope.get_rope = scoped
    return "armed"


def install():
    if os.environ.get(ENV_FLAG) != "1":
        return "off"
    import torch
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.rotary_embedding import DeepseekV4ScalingRotaryEmbedding
    from vllm.models.deepseek_v4_1.common import rope

    return _bind(rope, DeepseekV4ScalingRotaryEmbedding,
                 get_current_vllm_config_or_none, torch)
