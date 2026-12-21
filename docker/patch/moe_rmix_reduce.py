# SPDX-License-Identifier: MIT
"""Optional routed FP32 slots and FP16 down projection for 1214 mixed-K prefill.

The vllm-exl3 map returns n_local for every skipped route, including a
negative, non-local or unrepresentable expert ID. Stable sorting puts all
of these slots in the last bin. The remaining slots enter one GU bucket and
one DN bucket each. The original route position stays unique even when two
routes choose the same expert. Use native split I/O when available. Otherwise
the pinned e23 kernel uses a single index for both row reads and row writes.

This implementation extends sfxnz's MIT 1017 EXL3 prefill work, pinned in NOTICE.
"""

from __future__ import annotations

import os


def options(env=None):
    """This path always returns a private FP32 result. No shared mutation."""
    env = os.environ if env is None else env
    fixed = env.get("DSV41_MOE_RMIX_FIXED", "0") or "0"
    half = env.get("DSV41_MOE_RMIX_FP16_DN", "0") or "0"
    if fixed not in ("0", "1") or half not in ("0", "1"):
        raise ValueError("DSV41_MOE_RMIX_FIXED and DSV41_MOE_RMIX_FP16_DN must be 0 or 1")
    if fixed == half == "0":
        return None
    if (env.get("DSV41_MOE_PREFILL_TC") != "1" or env.get("DSV41_MOE_PREFILL_FP8") != "1"
            or env.get("DSV41_MOE_PREFILL_BF16_OUT") != "0"):
        raise ValueError("mixed-K FP32 options require TC=1, FP8=1 and BF16_OUT=0")
    return fixed == "1", half == "1"


def tile_rows(budget, topk, hidden, inter, split, input_bytes):
    """Bound expansion and FP32 slots by the stock fallback scratch size.

    The shared-index path uses the same tile as the independent numerical
    reference. A2, metadata and the final [tokens, hidden] result are separate.
    The split path also budgets a worst-case FP16 A2 and leaves space for
    sorted indices, counts and worklists. Never limit the request size.
    """
    if min(budget, topk, hidden, inter, input_bytes) <= 0:
        raise ValueError("invalid mixed-K scratch dimensions")
    if split:
        per_slot = hidden * 4 + 2 * inter + 128
        rows = budget // (topk * per_slot)
        # Align complete tiles to the largest native DN worklist block.
        if rows >= 128:
            rows -= rows % 128
    else:
        rows = budget // (topk * hidden * (4 + input_bytes))
    return max(rows, 1)


def _check_layout(layer, experts):
    # Every valid route must be assigned to both projections. Silent K
    # omissions would leave uninitialized FP32 slots in the split epilogue.
    # Validate immutable CPU lists when a layer is first used or reloaded.
    gu, dn = layer._exl3_k_gu_list, layer._exl3_k_d_list
    a, b = layer._exl3_k_gu_arr, layer._exl3_k_d_arr
    old = getattr(layer, "_dsv41_rmix_layout", None)
    if (old is not None and old[0] is gu and old[1] is dn and old[2] is a and old[3] is b
            and old[4] == experts):
        return
    import torch
    if (experts < 1 or len(gu) != experts or len(dn) != experts
            or any(k not in (2, 3, 4) for seq in (gu, dn) for k in seq)
            or any(t.dtype != torch.uint8 or t.numel() != experts or not t.is_contiguous() for t in (a, b))):
        raise ValueError("unsupported per-expert mixed-K layout")
    layer._dsv41_rmix_layout = gu, dn, a, b, experts
    layer._dsv41_rmix_pairs = None
    layer._dsv41_rmix_k_masks = None
    layer._dsv41_rmix_k_masks_src = None
    layer._dsv41_rmix_k_masks_reg = None


def _k_masks(layer):
    # Compute and cache 3-bit K-bucket masks (gu_mask, dn_mask) from CPU metadata.
    gu, dn = layer._exl3_k_gu_list, layer._exl3_k_d_list
    src = getattr(layer, "_dsv41_rmix_k_masks_src", None)
    cached = getattr(layer, "_dsv41_rmix_k_masks", None)
    if cached is not None and src is not None and src[0] is gu and src[1] is dn:
        return cached
    gu_mask = 0
    for k in gu:
        ki = int(k)
        if ki not in (2, 3, 4):
            raise ValueError(f"unsupported mixed-K gu value {k!r}")
        gu_mask |= 1 << (ki - 2)
    dn_mask = 0
    for k in dn:
        ki = int(k)
        if ki not in (2, 3, 4):
            raise ValueError(f"unsupported mixed-K d value {k!r}")
        dn_mask |= 1 << (ki - 2)
    masks = (gu_mask, dn_mask)
    layer._dsv41_rmix_k_masks = masks
    layer._dsv41_rmix_k_masks_src = (gu, dn)
    return masks


def _ensure_registered(mod, layer, gu_mask, dn_mask):
    # moe_prefill_tc_rmix_split preserves its 25-arg ABI and reads masks from the C++ registry.
    a, b = layer._exl3_k_gu_arr, layer._exl3_k_d_arr
    reg = getattr(layer, "_dsv41_rmix_k_masks_reg", None)
    if (reg is not None and reg[0] is mod and reg[1] is a and reg[2] is b
            and reg[3] == gu_mask and reg[4] == dn_mask):
        return
    mod.register_rmix_k_mask(a, b, gu_mask, dn_mask)
    layer._dsv41_rmix_k_masks_reg = (mod, a, b, gu_mask, dn_mask)


def _pairs(layer):
    # Immutable CPU metadata from widen_p2b_rmix. Never inspect live router IDs.
    cached = getattr(layer, "_dsv41_rmix_pairs", None)
    if cached is None:
        import torch
        gu, dn = layer._exl3_k_gu_list, layer._exl3_k_d_list
        pairs = tuple(sorted(set(zip(gu, dn))))
        # Key 9 is the invalid bin. Its routing weight is never used.
        table = torch.tensor([3 * (a - 2) + b - 2 for a, b in zip(gu, dn)] + [9],
                             device=layer._exl3_k_gu_arr.device, dtype=torch.int32)
        cached = layer._dsv41_rmix_pairs = pairs, table
    return cached


def stripe_rows(budget, topk, hidden, inter):
    """Maximum rows for half-width route slots and one full FP16 activation.

    Sorted metadata and the final FP32 result are separate. Both halves
    must contain entire 128-column Hadamard groups.
    """
    if hidden % 256:
        return 0
    return budget // (topk * (2 * hidden + 2 * inter))


def _dispatch(mod, x, ids, weights, layer, experts, ptrs, lim, fixed, half, split, target=None):
    import torch

    rows, hidden = x.shape
    topk = ids.shape[1]
    slots, inter = rows * topk, int(layer._exl3_intermediate_local)
    dev = x.device
    flat = ids.reshape(-1)
    weights = weights.reshape(-1).to(torch.float16)
    if fixed and not split:
        x = x.repeat_interleave(topk, dim=0)
    x = x.contiguous()
    # A split fixed-order kernel writes every valid slot once and zeros only
    # the invalid suffix. The original e23 entry points accumulate into zeros.
    allocate = torch.empty if split and fixed else torch.zeros
    columns = hidden if target is None else hidden // 2
    y = allocate((slots if fixed else rows, columns), device=dev, dtype=torch.float32)
    a2 = torch.empty((slots, inter), device=dev, dtype=torch.float16 if half else torch.uint8)
    scales = torch.empty(0 if half else (inter // 128, slots), device=dev, dtype=torch.float32)
    ctrl = torch.empty(12, device=dev, dtype=torch.int32)
    counts = torch.empty(experts + 1, device=dev, dtype=torch.long)
    ones = torch.ones_like(flat)
    if half and not split:
        # e23 only exposes GU-only FP8 on uniform-K groups. All groups use
        # the same slot numbering, stream, activation scratch and FP32 output.
        pairs, table = _pairs(layer)
        route = table[flat]
        gu_rows, dn_rows = int(mod.MT1), int(mod.MT2)
        work1 = torch.empty(4 * (-(-slots // gu_rows) + experts), device=dev, dtype=torch.int32)
        work2 = torch.empty(4 * (-(-slots // dn_rows) + experts), device=dev, dtype=torch.int32)
        for gu, dn in pairs:
            key = (gu - 2) * 3 + dn - 2
            bucket = torch.where(route == key, flat, experts)
            order = torch.argsort(bucket, stable=True)
            counts.zero_().scatter_add_(0, bucket, ones)
            tok = order if fixed else torch.div(order, topk, rounding_mode="floor")
            mod.moe_prefill_tc_fp8(
                x, y, tok.int(), weights[order], counts, *ptrs,
                a2, scales, work1, work2, ctrl, int(gu), int(dn), lim, 2,
            )
    else:
        gu_mask, dn_mask = _k_masks(layer)
        has_masks = callable(getattr(mod, "register_rmix_k_mask", None))
        order = torch.argsort(flat, stable=True)
        counts.zero_().scatter_add_(0, flat, ones)
        dn_rows = 64 if half else 128
        work1 = torch.empty(12 * (-(-slots // 64) + experts), device=dev, dtype=torch.int32)
        work2 = torch.empty(12 * (-(-slots // dn_rows) + experts), device=dev, dtype=torch.int32)
        common = (weights[order], counts, *ptrs, layer._exl3_k_gu_arr, layer._exl3_k_d_arr,
                  a2, scales, work1, work2, ctrl, lim, 2 if half else 1)
        if split:
            token = torch.div(order, topk, rounding_mode="floor").int()
            if target is not None:
                if has_masks:
                    mod.moe_prefill_tc_rmix_stripes(
                        x, y, token, order.int(), *common, True, target, gu_mask, dn_mask)
                else:
                    mod.moe_prefill_tc_rmix_stripes(x, y, token, order.int(), *common, True, target)
                return None
            if has_masks:
                _ensure_registered(mod, layer, gu_mask, dn_mask)
            mod.moe_prefill_tc_rmix_split(x, y, token, order.int() if fixed else token, *common, fixed)
        else:
            token = order if fixed else torch.div(order, topk, rounding_mode="floor")
            if has_masks:
                mod.moe_prefill_tc_fp8_rmix(x, y, token.int(), *common, gu_mask, dn_mask)
            else:
                mod.moe_prefill_tc_fp8_rmix(x, y, token.int(), *common)
    return y


def apply(mod, x, ids, weights, layer, experts, mapping, limit, map_local, ptr_names,
          policy, budget, *, compat=False):
    """Process all rows in shape-only tiles and reduce in original slot order."""
    import torch

    rows, hidden = x.shape
    fixed, half = policy
    inter = int(layer._exl3_intermediate_local)
    if (ids.ndim != 2 or ids.shape[0] != rows or ids.numel() != weights.numel()
            or not ids.shape[1] or x.device != ids.device or x.device != weights.device):
        raise ValueError("mixed-K routing shape or device mismatch")
    if not rows:
        return torch.empty((0, hidden), dtype=torch.float32, device=x.device)
    _check_layout(layer, experts)
    topk = ids.shape[1]
    split = not compat and hasattr(mod, "moe_prefill_tc_rmix_split")
    full = tile_rows(budget, topk, hidden, inter, split, x.element_size())
    tile = full
    if fixed and split and rows > full and hasattr(mod, "moe_prefill_tc_rmix_stripes"):
        tile = max(full, stripe_rows(budget, topk, hidden, inter))
    ptrs = tuple(layer._exl3_ptrs[k] for k in ptr_names)
    lim = float(limit) if limit is not None and limit > 0 else 0.0
    weights = weights.reshape(rows, topk)
    output = torch.empty((rows, hidden), dtype=torch.float32, device=x.device) if fixed else None
    for start in range(0, rows, tile if fixed else rows):
        span = slice(start, start + tile) if fixed else slice(None)
        # The map, order and duplicate handling match the deployed plugin ABI.
        local = map_local(ids[span], experts, mapping).reshape(-1, topk).long()
        target = output[span] if fixed and local.shape[0] > full else None
        slots = _dispatch(mod, x[span], local, weights[span], layer, experts,
                          ptrs, lim, fixed, half, split, target)
        if target is not None:
            continue
        if not fixed:
            return slots
        torch.sum(slots.view(-1, topk, hidden), dim=1, dtype=torch.float32, out=output[span])
        # Release this tile before allocating the next one on the same stream.
        del slots
    return output
