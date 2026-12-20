# SPDX-License-Identifier: MIT
"""Explicit GPU comparison of mixed-K split slots against the e23 ABI.

Run with --gpu-parity on one idle sm_121 device. Uses synthetic MCG weights
and generated inputs. Unit test discovery does not import torch or CUDA.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace


def _fixture(torch, tc, generator, hidden, inter):
    # The raw EXL3 MCG trellis has exactly 16*K one-word entries per 16x16 tile.
    pairs = list(itertools.product((2, 3, 4), repeat=2))
    gu, dn = map(list, zip(*pairs))
    tensors = {k: [] for k in tc.PTR_NAMES}
    for kg, kd in pairs:
        for projection in ("gate", "up", "down"):
            width, features, bits = (inter, hidden, kd) if projection == "down" else (hidden, inter, kg)
            data = torch.randint(-32768, 32768, (width // 16, features // 16, 16 * bits),
                                 dtype=torch.int16, device="cuda", generator=generator)
            tensors[projection + "_trellis"].append(data)
            for suffix, n, magnitude in (("_suh", width, 1.), ("_svh", features, width ** -0.5)):
                signs = torch.randint(0, 2, (n,), generator=generator, device="cuda")
                tensors[projection + suffix].append(((2 * signs - 1).float() * magnitude).half())
    return SimpleNamespace(
        _exl3_ptrs={k: torch.tensor([t.data_ptr() for t in group], device="cuda",
                                    dtype=torch.long) for k, group in tensors.items()},
        _exl3_k_gu_list=gu, _exl3_k_d_list=dn, _exl3_k_gu_arr=torch.tensor(gu, device="cuda", dtype=torch.uint8),
        _exl3_k_d_arr=torch.tensor(dn, device="cuda", dtype=torch.uint8), _exl3_intermediate_local=inter,
        _dsv41_temps_key=("cuda", hidden, inter, 6), _keepalive=tensors,
    )


def _compare(torch, tc, reduce):
    mod = tc.ext(require_split=True)
    if not hasattr(mod, "moe_prefill_tc_rmix_split"):
        raise RuntimeError("split entry point missing from this build")
    rng = torch.Generator(device="cuda").manual_seed(121415)
    h, inter = 5120, 1152
    layer = _fixture(torch, tc, rng, h, inter)
    experts = len(layer._exl3_k_gu_list)
    budget = tc.temps_bytes(layer._dsv41_temps_key)
    split_tile = reduce.tile_rows(budget, 6, h, inter, True, 2)
    tests = 0

    def local(ids, count, _):
        return torch.where((ids < 0) | (ids >= count), count, ids).reshape(-1)

    def timing(fn):
        intervals = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                     for _ in range(6)]
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for start, end in intervals:
            start.record()
            fn()
            end.record()
        torch.cuda.synchronize()
        delta = torch.cuda.max_memory_allocated() - before
        return {"median_ms": median(a.elapsed_time(b) for a, b in intervals), "peak_delta_bytes": delta}

    if not hasattr(mod, "moe_prefill_tc_rmix_stripes"):
        raise RuntimeError("striped entry point missing from this build")
    prior = SimpleNamespace(moe_prefill_tc_rmix_split=mod.moe_prefill_tc_rmix_split)
    stripe_tile = reduce.stripe_rows(budget, 6, h, inter)
    for rows in (1, 65, 129, 511, 2044, split_tile, split_tile + 1, 4057,
                 stripe_tile, stripe_tile + 1, 8188):
        for dtype in ((torch.bfloat16, torch.float16) if rows == 129 else (torch.bfloat16,)):
            x = torch.randn((rows, h), generator=rng, device="cuda", dtype=dtype)
            ids = torch.randint(0, experts, (rows, 6), generator=rng, device="cuda", dtype=torch.long)
            weights = torch.rand((rows, 6), generator=rng, device="cuda")
            ids[0] = -1
            ids[1::5, :2] = 1
            ids[2::3, 3] = experts
            ids[3::5, 4] = 1 << 40
            weights.masked_fill_((ids < 0) | (ids >= experts), float("nan"))
            for fixed, half in ((True, False), (True, True), (False, True)):
                def run(compat, kernel=mod):
                    return reduce.apply(kernel, x, ids, weights, layer, experts, None, 10.0, local,
                                        tc.PTR_NAMES, (fixed, half), budget, compat=compat)

                a = run(True)
                b = run(False)
                c = run(False)
                if (not torch.isfinite(a).all() or not torch.isfinite(b).all() or not torch.isfinite(c).all()
                        or torch.count_nonzero(b[0]) or (rows > 1 and not torch.count_nonzero(b[1:]))):
                    raise RuntimeError(f"bad output on {rows=} {fixed=} {half=}")
                bitwise = torch.equal(a.view(torch.int32), b.view(torch.int32))
                repeat = torch.equal(b.view(torch.int32), c.view(torch.int32))
                if fixed and not (bitwise and repeat):
                    raise RuntimeError(f"FP32 slot mismatch on {rows=} {half=} {bitwise=} {repeat=}")
                if not fixed:
                    for out in (b, c):
                        torch.testing.assert_close(out, a, rtol=1e-4, atol=1e-5)
                item = dict(rows=rows, dtype=str(dtype), fixed=fixed, fp16_dn=half,
                            bitwise=bitwise, repeat=repeat, max_error=float((a - b).abs().max()))
                if rows > split_tile and fixed:
                    old = run(False, prior)
                    item["same_as_unstriped"] = torch.equal(old.view(torch.int32), b.view(torch.int32))
                    if not item["same_as_unstriped"]:
                        raise RuntimeError("stripe output differs from full-width pass")
                    del old
                del a, b, c
                if rows in (2044, 4057, 8188) and fixed:
                    item["ctl_split_ctl"] = [timing(lambda: run(mode)) for mode in (True, False, True)]
                    item["unstriped_split_unstriped"] = [
                        timing(lambda: run(False, kernel)) for kernel in (prior, mod, prior)
                    ]
                print(json.dumps(item, sort_keys=True), flush=True)
                tests += 1
    print(f"PASS {tests} mixed-K synthetic checks, split={split_tile} source={tc.source_tag()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-parity", action="store_true", required=True)
    parser.parse_args()
    os.environ.setdefault("MAX_JOBS", "1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker/patch"))
    import torch
    import moe_prefill_tc as tc
    import moe_rmix_reduce as reduce
    with torch.inference_mode():
        _compare(torch, tc, reduce)


if __name__ == "__main__":
    main()
