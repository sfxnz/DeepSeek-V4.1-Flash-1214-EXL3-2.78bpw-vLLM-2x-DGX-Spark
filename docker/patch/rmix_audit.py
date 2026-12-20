# SPDX-License-Identifier: MIT
"""One-shot evidence of e23 per-expert dispatch during warmup or capture.

The rmix plugin bypasses both uniform-K log sites. Match native arguments by
identity to the two tables built at load. Explicit native opt-outs use the
eager TC layer tables instead. Hash their ordered CPU inputs only,
without reading GPU data or synchronizing. This observes dispatch, not kernel
completion, and restores the original binding after every layer has been seen.
"""
from __future__ import annotations

import hashlib
import re

LOG_ENGAGED = "dsv41: p2b rmix dispatched"
LOG_TC = "dsv41: tc rmix dispatched"


def observe(module, layer, *, tc=False) -> None:
    """Observe the chosen native binding or the eager TC call when P2B is off."""
    symbol = "run" if tc else "p2b_fused_moe_rmix"
    native = getattr(module, symbol, None)
    if not callable(native):  # older images never enter the rmix binding
        return
    name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", "")
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    gu, down = layer._exl3_k_gu_list, layer._exl3_k_d_list
    if not match or not gu or len(gu) != len(down):
        raise ValueError("missing rmix layer index or malformed K tables")
    digest = hashlib.sha256(bytes(gu) + bytes(down)).hexdigest()
    marker = f"{LOG_TC if tc else LOG_ENGAGED} layer={int(match[1])} experts={len(gu)} layout={digest}"
    gu_arr, d_arr = layer._exl3_k_gu_arr, layer._exl3_k_d_arr
    pending = getattr(native, "_dsv41_rmix_pending", None)
    if pending is None:
        pending = {}

        def dispatch(*args, **kwargs):
            result = native(*args, **kwargs)
            if result is None:
                return result
            if tc and len(args) == 9:
                # moe_prefill_tc.run(mod, x, ids, weights, layer, ...).
                a = getattr(args[4], "_exl3_k_gu_arr", None)
                b = getattr(args[4], "_exl3_k_d_arr", None)
            elif not tc and len(args) == 17:
                # Native x, out, nine pointer tables, then K_gu and K_d.
                a, b = args[11:13]
            else:
                return result
            entry = pending.get(id(a))
            if entry and a is entry[0] and b is entry[1]:
                del pending[id(a)]
                if not pending and getattr(module, symbol) is dispatch:
                    setattr(module, symbol, native)
                print(entry[2], flush=True)
            return result

        dispatch._dsv41_rmix_pending = pending
        setattr(module, symbol, dispatch)
    pending[id(gu_arr)] = (gu_arr, d_arr, marker)
