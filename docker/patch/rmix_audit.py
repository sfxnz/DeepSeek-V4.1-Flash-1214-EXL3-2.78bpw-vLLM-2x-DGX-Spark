# SPDX-License-Identifier: MIT
"""One-shot evidence of e23 per-expert p2b dispatch during warmup or capture.

The rmix plugin bypasses both uniform-K log sites. Match native arguments by
identity to the two tables built at load. Hash their ordered CPU inputs only,
without reading GPU data or synchronizing. This observes dispatch, not kernel
completion, and restores the original binding after every layer has been seen.
"""
from __future__ import annotations

import hashlib
import re

LOG_ENGAGED = "dsv41: p2b rmix dispatched"


def observe(module, layer) -> None:
    """Register one loaded layer with the native module's temporary observer."""
    native = getattr(module, "p2b_fused_moe_rmix", None)
    if not callable(native):  # older images never enter the rmix binding
        return
    name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", "")
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
    gu, down = layer._exl3_k_gu_list, layer._exl3_k_d_list
    if not match or not gu or len(gu) != len(down):
        raise ValueError("missing rmix layer index or malformed K tables")
    digest = hashlib.sha256(bytes(gu) + bytes(down)).hexdigest()
    marker = f"{LOG_ENGAGED} layer={int(match[1])} experts={len(gu)} layout={digest}"
    gu_arr, d_arr = layer._exl3_k_gu_arr, layer._exl3_k_d_arr
    pending = getattr(native, "_dsv41_rmix_pending", None)
    if pending is None:
        pending = {}

        def dispatch(*args, **kwargs):
            result = native(*args, **kwargs)
            # widen_p2b_rmix.patch_py passes x, out, nine pointer tables,
            # then the layer's K_gu and K_d. Unknown ABIs get no receipt.
            if result is not None and len(args) == 17:
                entry = pending.get(id(args[11]))
                if entry and args[11] is entry[0] and args[12] is entry[1]:
                    del pending[id(args[11])]
                    if not pending and module.p2b_fused_moe_rmix is dispatch:
                        module.p2b_fused_moe_rmix = native
                    print(entry[2], flush=True)
            return result

        dispatch._dsv41_rmix_pending = pending
        module.p2b_fused_moe_rmix = dispatch
    pending[id(gu_arr)] = (gu_arr, d_arr, marker)
