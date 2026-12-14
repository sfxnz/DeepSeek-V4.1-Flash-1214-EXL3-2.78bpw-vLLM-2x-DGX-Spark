# SPDX-License-Identifier: MIT
"""Flat 1D int16 pool DirectSlotOp planner for per-expert mixed-K trellis loading.

Zero C++ changes are needed in `dsv41_direct_loader.cpp` because `DirectSlotOp`
already takes `(dst_param_id, dst_byte_off, shard_op=SHARD_OP_FULL)`.
This helper maps per-expert safetensors keys (`gate_proj.trellis`, `up_proj.trellis`,
`down_proj.trellis`) into their exact byte offset inside the layer's flat 1D
`w13_pool` / `w2_pool` parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from widen_p2b_rmix import LayerExpertKLayout


@dataclass(frozen=True)
class PoolSlotTarget:
    dst_param_id: int
    dst_byte_off: int
    expected_nbytes: int


def map_expert_trellis_to_pool_slot(
    layer_layout: LayerExpertKLayout,
    w13_param_id: int,
    w2_param_id: int,
    local_expert_idx: int,
    proj: str,
    hidden_tiles: int,
    inter_tiles: int,
) -> PoolSlotTarget:
    """Return exact (dst_param_id, dst_byte_off, expected_nbytes) for one expert projection."""
    if not 0 <= local_expert_idx < len(layer_layout.k_gu):
        raise IndexError(f"local_expert_idx {local_expert_idx} out of range")

    if proj == "gate":
        k = layer_layout.k_gu[local_expert_idx]
        word_off = layer_layout.w13_gate_word_offsets[local_expert_idx]
        nbytes = hidden_tiles * inter_tiles * (k * 16) * 2
        return PoolSlotTarget(w13_param_id, word_off * 2, nbytes)
    if proj == "up":
        k = layer_layout.k_gu[local_expert_idx]
        word_off = layer_layout.w13_up_word_offsets[local_expert_idx]
        nbytes = hidden_tiles * inter_tiles * (k * 16) * 2
        return PoolSlotTarget(w13_param_id, word_off * 2, nbytes)
    if proj == "down":
        k = layer_layout.k_d[local_expert_idx]
        word_off = layer_layout.w2_word_offsets[local_expert_idx]
        nbytes = inter_tiles * hidden_tiles * (k * 16) * 2
        return PoolSlotTarget(w2_param_id, word_off * 2, nbytes)
    raise ValueError(f"Unknown projection {proj!r}; expected 'gate', 'up', or 'down'")
