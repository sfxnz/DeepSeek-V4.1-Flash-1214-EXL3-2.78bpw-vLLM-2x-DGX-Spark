"""Routed-MoE prefill on tensor cores, EXL3 trellis decoded once per row chunk (DSV41_MOE_PREFILL_TC=1, default off).

vllm_exl3's apply_exl3_fused_moe serves every routed-expert call above the native p2b decode cap (8 rows).
For an 8192-token chunk it costs ~110-115 ms per layer per rank on the 1017 pack (kernel_study/p2b_kbits/
prefill_kbits.py, kb-final-prefill.log), flat in K: exllamav3 exl3_moe decodes each 16x16 trellis tile once
per 16 routed rows, and experts with > 256 rows are reconstructed to fp16 (35 MB each) for cuBLAS.

With the lever, a call with >= DSV41_MOE_PREFILL_TC_MIN_ROWS token rows (default 9: every call the
native p2b decode kernels do not take; kernel_study/moe_prefill pm-time-small: faster than stock at every m
from 16 up) runs moe_prefill_tc.cuh instead: rows sorted by expert on the device (stable argsort, no host sync), a one-block
work list, then two persistent kernels whose warps decode each gate/up/down tile once per chunk of 64
(gate/up) or 128 (down) rows of one expert and feed it to every row of the chunk with mma.sync, fp32
accumulate. The decoded fp16 weights are ExLlamaV3's own (dq_dispatch); the input/output rotations are
ExLlamaV3's had_r_128 math; the activation is the fat path's (clamp, sigmoid(g) * g * u in fp32, fp16).
The K sum of each output runs in ascending order inside one CTA, and the six experts of a token meet in
fp32 atomic adds into the output, as today. Bits differ from the stock path (its exl3_moe keeps split-K
partial sums in fp16, its fat path is cuBLAS), so the gate is an error bound, not equality:

- self-check, first eager call of the process: synthetic rows on that layer's weights (hot experts that
  span several chunks, a one-row chunk, an invalid id) through both paths; max |d| / max |stock| <=
  TOL_MAX and rms(d) / rms(stock) <= TOL_RMS, else the lever disarms (LOG_DISARMED) and the stock path
  serves everything. Pass prints LOG_ENGAGED with the measured errors.
- the first DSV41_MOE_PREFILL_TC_VERIFY (default 2) real eager calls run both paths and compare the same
  way; a failure disarms and returns the stock output.
Never during CUDA graph capture (prefill runs eager; captured decode batches are native).

exllamav3 exl3_moe's scratch (concurrency x 2048 rows x (2 hidden + 2 intermediate) fp16, 294 MiB per rank,
one buffer shared by all layers) is no longer allocated at load: build_exl3_fused_state is rewritten (anchor
TEMPS_OLD, else it stays eager and LOG_DISARMED says so) to leave it unset, and the first stock call that
needs it (a disarmed lever, a call under DSV41_MOE_PREFILL_TC_MIN_ROWS, a captured batch the native kernels do
not take) allocates it once with LOG_TEMPS. The self-check / verify references borrow it and free it again.

The kernel is built ahead of time by docker/Dockerfile and docker/Dockerfile.e16 (prebuilt/<source hash>/), else
compiled at first use with torch.utils.cpp_extension against the installed ExLlamaV3's headers (~1-2 min per rank).
Top-level imports are stdlib only; decode_levers.install() calls install() when the env is on.
For 1214 mixed-K layers DSV41_MOE_RMIX_FIXED=1 reduces separate FP32 router slots.
DSV41_MOE_RMIX_FP16_DN=1 independently uses FP16 for the down projection.
Both options retain the existing native decode path. See moe_rmix_reduce.py.
The stock fallback above requires one K pair per layer. For per-expert K,
a native decline always uses the mixed-K eager kernel regardless of MIN_ROWS.
A failed kernel or an unsupported capture cannot use the uniform-K fallback.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import threading
from pathlib import Path

# Boot-log markers for tools/engagement_audit.py.
LOG_ENGAGED = "dsv41: moe prefill tc self-check ok"
LOG_DISARMED = "dsv41: moe prefill tc DISABLED ->"

ENV = "DSV41_MOE_PREFILL_TC"
ENV_FUSE_SHARED = "DSV41_MOE_PREFILL_FUSE_SHARED"
DEFAULT_MIN_ROWS = 9
LOG_TEMPS = "dsv41: moe prefill tc: exl3_moe scratch allocated at the first stock call"
LOG_FUSE_SHARED = "dsv41: moe prefill tc fused shared_out accumulation engaged"
DEFAULT_VERIFY = 2
TOL_MAX = 2e-2
TOL_RMS = 5e-3
TOL_FP8_COS = 0.996
TOL_FP8_RMS = 0.08

HERE = Path(__file__).resolve().parent
SOURCES = ("moe_prefill_tc.cu", "moe_prefill_tc.cuh", "moe_prefill_tc_rmix_buckets.cuh")
PREBUILT_ROOT = Path("/opt/dsv41-moe-prefill-tc")
MODULE_PREFIX = "dsv41_moe_prefill_tc_"

_FUSE_TLS = threading.local()
_STATE = {"armed": True, "bypass": False, "checked": False, "verify_left": DEFAULT_VERIFY,
          "min_rows": DEFAULT_MIN_ROWS, "bf16_out": False, "fp8_mode": 0, "fuse_shared": False,
          "fuse_shared_logged": False, "reasons": set(),
          "lazy_temps": False, "temps_logged": False, "rmix_policy": None}

# build_exl3_fused_state's exl3_moe scratch allocation (vllm_exl3 d3cfd39 + widen_p2b_kbits, e15-kbits), and
# its lazy replacement: the key is kept on the layer, the tensors come from ensure_temps().
TEMPS_OLD = """    key = (str(device), hidden, intermediate, concurrency)
    temps = _FUSED_TEMP_CACHE.get(key)
    if temps is None:
        temps = (
            torch.empty((concurrency, TEMP_ROWS_FUSED, hidden), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, hidden), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, intermediate), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, intermediate), dtype=torch.float16, device=device),
        )
        _FUSED_TEMP_CACHE[key] = temps
    layer._exl3_fused_temps = temps
"""
TEMPS_NEW = """    key = (str(device), hidden, intermediate, concurrency)
    # dsv41 moe_prefill_tc: exl3_moe scratch allocated at the first stock call (moe_prefill_tc.ensure_temps).
    layer._exl3_fused_temps = _FUSED_TEMP_CACHE.get(key)
    layer._dsv41_temps_key = key
"""


def patch_build_source(src: str) -> str:
    """vllm_exl3 build_exl3_fused_state without the eager exl3_moe scratch."""
    if src.count(TEMPS_OLD) != 1:
        raise ValueError("build_exl3_fused_state scratch block not found verbatim")
    return src.replace(TEMPS_OLD, TEMPS_NEW)


def temps_bytes(key) -> int:
    _dev, hidden, intermediate, concurrency = key
    return 2 * concurrency * 2048 * (2 * hidden + 2 * intermediate)


def ensure_temps(exl3, layer, rows: int, borrow: bool = False) -> bool:
    """Give the layer exl3_moe's scratch before a stock call; True when this call allocated it."""
    if getattr(layer, "_exl3_fused_temps", None) is not None:
        return False
    key = getattr(layer, "_dsv41_temps_key", None)
    if key is None:
        return False  # not a lazily built layer (native-only build, or an older layer object)
    cache = exl3._FUSED_TEMP_CACHE
    made = key not in cache
    if made:
        import torch

        dev, hidden, intermediate, concurrency = key
        rows_cap = exl3.TEMP_ROWS_FUSED
        cache[key] = tuple(
            torch.empty((concurrency, rows_cap, n), dtype=torch.float16, device=torch.device(dev))
            for n in (hidden, hidden, intermediate, intermediate)
        )
        if not borrow and not _STATE["temps_logged"]:
            _STATE["temps_logged"] = True
            print(f"{LOG_TEMPS} ({temps_bytes(key) / 2**20:.0f} MiB per rank; a {rows}-row call)", flush=True)
    layer._exl3_fused_temps = cache[key]
    return made


def release_temps(exl3, layer) -> None:
    """Undo a borrow: the scratch goes back to the allocator."""
    key = getattr(layer, "_dsv41_temps_key", None)
    if key is not None:
        exl3._FUSED_TEMP_CACHE.pop(key, None)
        layer._exl3_fused_temps = None
_ext_lock = threading.Lock()
_ext_mod = None


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get("DSV41_MOE_PREFILL_TC", "0") or "0") == "1"


def bf16_out_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get("DSV41_MOE_PREFILL_BF16_OUT", "0") or "0") == "1"


def fp8_mode(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get("DSV41_MOE_PREFILL_FP8", "0") or "0").strip()
    val = int(raw)
    if val not in (0, 1, 2):
        raise ValueError(f"DSV41_MOE_PREFILL_FP8={raw!r} (want 0, 1, or 2)")
    return val


def gu128_mode(env=None) -> int:
    """DSV41_MOE_PREFILL_GU128: 0=pure gu64, 1=hybrid gu64+gu128 (default), 2=pure gu128."""
    env = os.environ if env is None else env
    raw = (env.get("DSV41_MOE_PREFILL_GU128", "") or "").strip()
    if raw == "":
        return 1
    if raw == "0":
        return 0
    if raw == "2":
        return 2
    return 1


def gu128_enabled(env=None) -> bool:
    """True when DSV41_MOE_PREFILL_GU128 is non-zero (1=hybrid default, 2=pure gu128)."""
    return gu128_mode(env) != 0


def min_rows(env=None) -> int:
    env = os.environ if env is None else env
    return max(9, int(env.get("DSV41_MOE_PREFILL_TC_MIN_ROWS", "") or DEFAULT_MIN_ROWS))


def verify_calls(env=None) -> int:
    env = os.environ if env is None else env
    return max(0, int(env.get("DSV41_MOE_PREFILL_TC_VERIFY", "") or DEFAULT_VERIFY))


def source_tag(root: Path = HERE) -> str:
    h = hashlib.sha1()
    for name in SOURCES:
        h.update((root / name).read_bytes())
    return h.hexdigest()[:12]


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        print(f"dsv41: moe prefill tc DISABLED -> {reason}", flush=True)  # LOG_DISARMED
    _STATE["armed"] = False


def _note(reason: str) -> None:
    """A call the kernel does not take (shape, codebook): one line per reason; the stock path serves it."""
    if reason not in _STATE["reasons"]:
        _STATE["reasons"].add(reason)
        print(f"dsv41: moe prefill tc DISABLED -> this call: {reason}", flush=True)  # LOG_DISARMED


def exllamav3_include_dirs() -> list[str]:
    spec = importlib.util.find_spec("exllamav3")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("exllamav3 is not installed (its extension headers are needed)")
    ext = Path(list(spec.submodule_search_locations)[0]) / "exllamav3_ext"
    if not (ext / "quant" / "exl3_dq.cuh").is_file():
        raise RuntimeError(f"{ext} has no quant/exl3_dq.cuh")
    return [str(ext), str(ext / "quant")]


def cuda_arch_flags(arch: str | None = None) -> list[str]:
    """-gencode for `arch` (e.g. "121a"), else for the current device."""
    if arch is None:
        import torch

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return [f"-gencode=arch=compute_{arch},code=sm_{arch}"]


def build(build_dir: Path, name: str, arch: str | None = None, verbose: bool = False):
    """Compile the extension into build_dir (torch.utils.cpp_extension, ninja)."""
    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(HERE / "moe_prefill_tc.cu")],
        extra_include_paths=[str(HERE)] + exllamav3_include_dirs(),
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-diag-suppress=20012"] + cuda_arch_flags(arch),
        verbose=verbose,
    )


def _load_prebuilt(tag: str):
    name = MODULE_PREFIX + tag
    for so in sorted((PREBUILT_ROOT / tag).glob(f"{name}*.so")):
        loader = importlib.machinery.ExtensionFileLoader(name, str(so))
        spec = importlib.util.spec_from_file_location(name, str(so), loader=loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    return None


# Audited pair of kernel source tags. The added entry point leaves the e23
# ABI unchanged. Never use the older binary for a different source revision
# or when split-index arithmetic or 128-row worklists are requested.
SPLIT_TAG = "490637a6ed96"
E23_TAG = "f6b5294540f7"


def _runtime_prebuilt(tag: str, *, allow_e23: bool):
    mod = _load_prebuilt(tag)
    if mod is not None or not allow_e23 or tag != SPLIT_TAG:
        return mod
    prior = _load_prebuilt(E23_TAG)
    if (getattr(prior, "ABI", None) == 1
            and all(callable(getattr(prior, symbol, None)) for symbol in (
                "moe_prefill_tc", "moe_prefill_tc_fp8", "moe_prefill_tc_fp8_rmix"))
            and getattr(prior, "MT1", 0) == 64 and getattr(prior, "MT2", 0) == 64):
        print(f"dsv41: moe prefill tc: using e23 default kernel {E23_TAG}", flush=True)
        return prior
    return None


def _has_split(mod) -> bool:
    return all(callable(getattr(mod, symbol, None)) for symbol in (
        "moe_prefill_tc_rmix_split", "moe_prefill_tc_rmix_stripes"))


def ext(*, require_split: bool = False):
    """The compiled module: prebuilt for these sources if the image has it, else built once per process."""
    global _ext_mod
    with _ext_lock:
        need_split = require_split or _STATE["rmix_policy"] is not None
        if _ext_mod is None or (need_split and not _has_split(_ext_mod)):
            import torch  # noqa: F401  (the extension links against libtorch)

            tag = source_tag()
            # The e23 fallback has no GU128 entry point. It silently ran
            # only 64-row tiles even when the launcher requested hybrid.
            mod = _runtime_prebuilt(tag, allow_e23=not need_split and not gu128_enabled())
            if mod is None:
                print(f"dsv41: moe prefill tc: no prebuilt kernel for {tag}, compiling (1-2 min)", flush=True)
                jit_root = os.environ.get("DSV41_JIT_CACHE_DIR", "").strip()
                build_dir = Path(jit_root) / f"moe-prefill-tc-{tag}" if jit_root else Path(f"/tmp/dsv41-moe-prefill-tc-{tag}")
                mod = build(build_dir, MODULE_PREFIX + tag)
            if int(getattr(mod, "ABI", 0)) != 1:
                raise RuntimeError(f"unexpected kernel ABI {getattr(mod, 'ABI', None)}")
            if need_split and not _has_split(mod):
                raise RuntimeError("mixed-K split entry point unavailable")
            if gu128_enabled():
                mode = getattr(mod, "gu128_mode", None)
                if not callable(mode) or mode() != gu128_mode():
                    raise RuntimeError("compiled GU128 mode does not match requested dispatch")
            _ext_mod = mod
        return _ext_mod


def unsupported(layer, x2d, inners) -> str | None:
    """Why this call cannot take the kernel, or None."""
    import torch

    if x2d.dim() != 2 or not x2d.is_cuda or x2d.dtype not in (torch.bfloat16, torch.float16):
        return f"x {tuple(x2d.shape)} {x2d.dtype}"
    hidden = int(x2d.shape[1])
    inter = int(getattr(layer, "_exl3_intermediate_local", -1))
    if hidden % 128 or inter <= 0 or inter % 128 or hidden != int(getattr(layer, "_exl3_hidden_size", hidden)):
        return f"hidden {hidden} / intermediate {inter} not multiples of 128"
    flags = tuple(getattr(layer, "_exl3_codebook_flags", ()))
    if flags != (True, False, True, False, True, False):
        return f"codebook flags {flags} (MCG only)"
    if getattr(layer, "_exl3_is_rmix", False):
        if _STATE["fp8_mode"] != 1:
            return "rmix requires DSV41_MOE_PREFILL_FP8=1"
        if getattr(layer, "_exl3_k_gu_arr", None) is None or getattr(layer, "_exl3_k_d_arr", None) is None:
            return "missing rmix K arrays"
    else:
        k, k_d = int(getattr(layer, "_exl3_k", -1)), int(getattr(layer, "_exl3_k_d", -1))
        if k not in (2, 3, 4) or k_d not in (2, 3, 4):
            return f"K_gu/K_d {k}/{k_d}"
    ptrs = getattr(layer, "_exl3_ptrs", None)
    if not isinstance(ptrs, dict) or any(n not in ptrs for n in PTR_NAMES):
        return "no pointer tables"
    if not 1 <= len(inners) <= 1024:
        return f"{len(inners)} local experts"
    return None


PTR_NAMES = ("gate_trellis", "gate_suh", "gate_svh", "up_trellis", "up_suh", "up_svh",
             "down_trellis", "down_suh", "down_svh")


def fuse_shared_enabled(env=None) -> bool:
    """DSV41_MOE_PREFILL_FUSE_SHARED=1: accumulate routed MoE directly into BF16 shared_out."""
    env = os.environ if env is None else env
    raw = env.get(ENV_FUSE_SHARED, "")
    if raw == "":
        return False
    return raw == "1"


def rmix_k_masks(layer) -> tuple[int, int]:
    """Compute and cache 3-bit K-bucket masks (gu_mask, dn_mask) from CPU expert K lists."""
    gu = getattr(layer, "_exl3_k_gu_list", None)
    dn = getattr(layer, "_exl3_k_d_list", None)
    if gu is None or dn is None:
        return 7, 7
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


def run(mod, x2d, ids, weights, layer, inners, expert_map, limit, map_topk_to_local, acc_out=None):
    """fp32 or bf16 [T, hidden] routed output (accumulating into acc_out when safe and BF16)."""
    import torch

    if _STATE["rmix_policy"] and getattr(layer, "_exl3_is_rmix", False):
        import moe_rmix_reduce
        return moe_rmix_reduce.apply(
            mod, x2d, ids, weights, layer, len(inners), expert_map, limit, map_topk_to_local,
            PTR_NAMES, _STATE["rmix_policy"], temps_bytes(layer._dsv41_temps_key),
        )
    tokens, hidden = x2d.shape
    topk = int(ids.shape[-1])
    n_exp = len(inners)
    dev = x2d.device
    inter = int(layer._exl3_intermediate_local)
    local = map_topk_to_local(ids, n_exp, expert_map).reshape(-1)  # invalid -> n_exp, sorts last
    order = torch.argsort(local, stable=True)
    counts = torch.zeros(n_exp + 1, dtype=torch.long, device=dev)
    counts.scatter_add_(0, local, torch.ones_like(local))
    token_sorted = torch.div(order, topk, rounding_mode="floor").to(torch.int32)
    weight_sorted = weights.reshape(-1).to(torch.float16)[order]  # the stock path's fp16 routing weights
    slots = tokens * topk
    out_dtype = torch.bfloat16 if (_STATE["bf16_out"] and x2d.dtype == torch.bfloat16) else torch.float32
    use_acc = (
        acc_out is not None
        and out_dtype == torch.bfloat16
        and acc_out.is_cuda
        and acc_out.dtype == torch.bfloat16
        and tuple(acc_out.shape) == (tokens, hidden)
        and acc_out.is_contiguous()
        and acc_out.data_ptr() != x2d.data_ptr()
    )
    out = acc_out if use_acc else torch.zeros(tokens, hidden, dtype=out_dtype, device=dev)
    items1 = torch.empty(4 * (-(-slots // int(mod.MT1)) + n_exp), dtype=torch.int32, device=dev)
    items2 = torch.empty(4 * (-(-slots // int(mod.MT2)) + n_exp), dtype=torch.int32, device=dev)
    ctrl = torch.empty(4, dtype=torch.int32, device=dev)
    p = layer._exl3_ptrs
    lim = float(limit) if (limit is not None and limit > 0) else 0.0
    mode = int(_STATE["fp8_mode"])
    if getattr(layer, "_exl3_is_rmix", False):
        gu_mask, dn_mask = rmix_k_masks(layer)
        gu_rows = 128 if (gu128_enabled() and callable(getattr(mod, "gu128_enabled", None))) else 64
        a2 = torch.empty(slots, inter, dtype=torch.uint8, device=dev)
        a2_scale = torch.empty(inter // 128, slots, dtype=torch.float32, device=dev)
        items1_rmix = torch.empty(3 * 4 * (-(-slots // gu_rows) + n_exp), dtype=torch.int32, device=dev)
        items2_rmix = torch.empty(3 * 4 * (-(-slots // 128) + n_exp), dtype=torch.int32, device=dev)
        ctrl_rmix = torch.empty(12, dtype=torch.int32, device=dev)
        if callable(getattr(mod, "register_rmix_k_mask", None)):
            mod.moe_prefill_tc_fp8_rmix(
                x2d.contiguous(), out, token_sorted, weight_sorted.contiguous(), counts,
                *(p[n] for n in PTR_NAMES), layer._exl3_k_gu_arr, layer._exl3_k_d_arr,
                a2, a2_scale, items1_rmix, items2_rmix, ctrl_rmix, lim, mode,
                gu_mask, dn_mask,
            )
        else:
            mod.moe_prefill_tc_fp8_rmix(
                x2d.contiguous(), out, token_sorted, weight_sorted.contiguous(), counts,
                *(p[n] for n in PTR_NAMES), layer._exl3_k_gu_arr, layer._exl3_k_d_arr,
                a2, a2_scale, items1_rmix, items2_rmix, ctrl_rmix, lim, mode,
            )
        return out
    if mode in (1, 2):
        if mode == 1:
            a2 = torch.empty(slots, inter, dtype=torch.uint8, device=dev)
            a2_scale = torch.empty(inter // 128, slots, dtype=torch.float32, device=dev)
        else:
            a2 = torch.empty(slots, inter, dtype=torch.float16, device=dev)
            a2_scale = torch.empty(0, dtype=torch.float32, device=dev)
        mod.moe_prefill_tc_fp8(
            x2d.contiguous(), out, token_sorted, weight_sorted.contiguous(), counts,
            *(p[n] for n in PTR_NAMES), a2, a2_scale, items1, items2, ctrl,
            int(layer._exl3_k), int(layer._exl3_k_d), lim, mode,
        )
    else:
        a2 = torch.empty(slots, inter, dtype=torch.float16, device=dev)
        mod.moe_prefill_tc(
            x2d.contiguous(), out, token_sorted, weight_sorted.contiguous(), counts,
            *(p[n] for n in PTR_NAMES), a2, items1, items2, ctrl,
            int(layer._exl3_k), int(layer._exl3_k_d), lim,
        )
    return out


def compare(out, ref) -> tuple[bool, float, float]:
    """(ok, max |d| / max |ref|, rms(d) / rms(ref)) in fp64 over the finite entries; the non-finite
    entries must sit at the same positions in both."""
    import torch

    o, r = out.double(), ref.double()
    fo, fr = torch.isfinite(o), torch.isfinite(r)
    if not torch.equal(fo, fr):
        return False, float("inf"), float("inf")
    o, r = o[fr], r[fr]
    if r.numel() == 0:
        return True, 0.0, 0.0
    d = o - r
    mx = float(d.abs().max() / r.abs().max().clamp_min(1e-30))
    rms = float(d.pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-30))
    return (mx <= TOL_MAX and rms <= TOL_RMS), mx, rms


def compare_fp8(out, ref) -> tuple[bool, float, float]:
    """(ok, cos, rms(d) / rms(ref)) in fp64 for opt-in FP8 E4M3 prefill mode."""
    import torch

    o, r = out.double(), ref.double()
    fo, fr = torch.isfinite(o), torch.isfinite(r)
    if not torch.equal(fo, fr):
        return False, 0.0, float("inf")
    o, r = o[fr], r[fr]
    if r.numel() == 0:
        return True, 1.0, 0.0
    on = float(o.norm())
    rn = float(r.norm())
    if rn == 0.0 and on == 0.0:
        return True, 1.0, 0.0
    d = o - r
    cos = float(torch.dot(o, r) / max(on * rn, 1e-30))
    rms = float(d.pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-30))
    return (cos >= TOL_FP8_COS and rms <= TOL_FP8_RMS), cos, rms


def synthetic_case(n_exp: int, hidden: int, dtype, device, topk: int = 6, rows: int = 256):
    """Rows for the self-check: expert 0 in 150 rows (3 gate/up chunks, 2 down chunks), expert 1 in 129
    (a one-row down chunk), the rest spread; one invalid id. Distinct experts per row."""
    import torch

    g = torch.Generator(device="cpu")
    g.manual_seed(1017)
    ids = torch.empty(rows, topk, dtype=torch.long)
    for t in range(rows):
        picks = []
        if t < 150:
            picks.append(0)
        if t < 129:
            picks.append(1 if n_exp > 1 else 0)
        while len(picks) < topk:
            e = int(torch.randint(0, n_exp, (1,), generator=g))
            if e not in picks or n_exp < topk:
                picks.append(e)
        ids[t] = torch.tensor(picks[:topk])
    ids[rows - 1, topk - 1] = -1
    x = (torch.randn(rows, hidden, generator=g) * 0.5).to(dtype)
    w = torch.rand(rows, topk, generator=g) + 0.05
    w = w / w.sum(dim=1, keepdim=True) * 2.5
    return x.to(device), ids.to(device), w.to(device)


def install_lazy_temps(exl3) -> str:
    """Rewrite build_exl3_fused_state (must run before the weights load) so exl3_moe's scratch is lazy."""
    import inspect

    fn = exl3.build_exl3_fused_state
    if getattr(fn, "_dsv41_lazy_temps", False):
        return "lazy"
    try:
        new_src = patch_build_source(inspect.getsource(fn))
    except (OSError, ValueError) as exc:
        print(f"dsv41: moe prefill tc DISABLED -> scratch: exl3_moe scratch stays eager ({exc})", flush=True)
        return "eager"
    exec(compile(new_src, f"{exl3.__file__} [dsv41 moe_prefill_tc]", "exec"), exl3.__dict__)
    exl3.__dict__["build_exl3_fused_state"]._dsv41_lazy_temps = True
    _STATE["lazy_temps"] = True
    return "lazy"


def install() -> str:
    import torch
    import vllm_exl3.exl3 as exl3

    orig = exl3.apply_exl3_fused_moe
    if getattr(orig, "_dsv41_moe_prefill_tc", False):
        return "already installed"
    _STATE["min_rows"] = min_rows()
    _STATE["verify_left"] = verify_calls()
    _STATE["bf16_out"] = bf16_out_enabled()
    _STATE["fp8_mode"] = fp8_mode()
    import moe_rmix_reduce
    _STATE["rmix_policy"] = moe_rmix_reduce.options()
    _STATE["fuse_shared"] = fuse_shared_enabled() and _STATE["bf16_out"]
    _STATE["fuse_shared_logged"] = False
    map_local = exl3.map_topk_to_local
    scratch = install_lazy_temps(exl3)
    if _STATE["rmix_policy"] and scratch != "lazy":
        raise RuntimeError("requested mixed-K prefill requires lazy EXL3 scratch metadata")

    def _score(out, ref) -> tuple[bool, str]:
        if _STATE["fp8_mode"] in (1, 2):
            ok, cos, rms = compare_fp8(out, ref)
            return ok, f"cos {cos:.6f}, rms_rel {rms:.3g}"
        ok, mx, rms = compare(out, ref)
        return ok, f"max_rel {mx:.3g}, rms_rel {rms:.3g}"

    def fallback(*args):
        """A stock call: exl3_moe's scratch exists from here on (allocated once, LOG_TEMPS)."""
        ensure_temps(exl3, args[3], int(args[0].shape[0]))
        return orig(*args)

    def stock(*args):
        """The stock path for a self-check / verify reference. It borrows exl3_moe's scratch when nothing holds
        it yet and drops its fat-expert scratch (persistent, ~0.2 GB per row bucket) afterwards."""
        layer = args[3]
        made = ensure_temps(exl3, layer, int(args[0].shape[0]), borrow=True)
        _STATE["bypass"] = True
        try:
            return orig(*args)
        finally:
            _STATE["bypass"] = False
            getattr(exl3, "_FAT_SCRATCH_CACHE", {}).clear()
            if made:
                release_temps(exl3, layer)

    def self_check(mod, layer, inners, x2d, limit) -> bool:
        if getattr(layer, "_exl3_is_rmix", False):
            x, ids, w = synthetic_case(len(inners), int(x2d.shape[1]), x2d.dtype, x2d.device)
            policy = _STATE["rmix_policy"]
            if policy:
                # Include duplicate routes, an entirely absent row and a
                # masked NaN that cannot contribute to a valid output slot.
                ids[-1] = -1
                ids[-2, 1] = ids[-2, 0]
                w[-1] = float("nan")
            out = run(mod, x, ids, w, layer, inners, None, limit, map_local)
            if policy:
                import moe_rmix_reduce
                fixed, half = policy
                budget = temps_bytes(layer._dsv41_temps_key)
                ref = moe_rmix_reduce.apply(
                    mod, x, ids, w, layer, len(inners), None, limit, map_local,
                    PTR_NAMES, policy, budget, compat=True,
                )
                ok = (torch.equal(out.view(torch.int32), ref.view(torch.int32)) if fixed
                      else torch.allclose(out, ref, atol=1e-5, rtol=1e-4))
                if not ok or not torch.isfinite(out).all() or torch.count_nonzero(out[-1]):
                    raise RuntimeError("mixed-K FP32 route self-check failed")
                split = hasattr(mod, "moe_prefill_tc_rmix_split")
                tile = moe_rmix_reduce.tile_rows(
                    budget, ids.shape[-1], x.shape[1], int(layer._exl3_intermediate_local),
                    split, x.element_size(),
                )
                if fixed and split and hasattr(mod, "moe_prefill_tc_rmix_stripes") and x.shape[1] % 256 == 0:
                    # Exercise both halves on this small synthetic input. The
                    # real tile budget stays unchanged for serving calls.
                    short = ids.numel() * (2 * x.shape[1] + 2 * int(layer._exl3_intermediate_local))
                    striped = moe_rmix_reduce.apply(
                        mod, x, ids, w, layer, len(inners), None, limit, map_local,
                        PTR_NAMES, policy, short,
                    )
                    if not torch.equal(striped.view(torch.int32), ref.view(torch.int32)):
                        raise RuntimeError("mixed-K striped route self-check failed")
                    tile = max(tile, moe_rmix_reduce.stripe_rows(
                        budget, ids.shape[-1], x.shape[1], int(layer._exl3_intermediate_local),
                    ))
                _STATE["verify_left"] = 0
                backend = "split" if split else "compat"
                module = getattr(mod, "__name__", "unknown")
                print(f"{LOG_ENGAGED} (rmix fixed={int(fixed)} fp16_dn={int(half)} "
                      f"backend={backend} tile={tile if fixed else 'all'} module={module} gu128={gu128_mode()})", flush=True)
                return True
            if not torch.isfinite(out).all():
                _disarm("rmix self-check produced non-finite values")
                return False
            _STATE["verify_left"] = 0
            if callable(getattr(mod, "gu128_mode", None)):
                gu128_tag = mod.gu128_mode()
            else:
                gu128_tag = int(gu128_enabled() and callable(getattr(mod, "gu128_enabled", None)))
            print(f"dsv41: moe prefill tc self-check ok (rmix 3-bucket fp8=1 gu128={gu128_tag} finite check)", flush=True)
            return True
        x, ids, w = synthetic_case(len(inners), int(x2d.shape[1]), x2d.dtype, x2d.device)
        out = run(mod, x, ids, w, layer, inners, None, limit, map_local)
        ref = stock(x, ids, w, layer, inners, None, limit)
        ok, detail = _score(out, ref)
        if not ok:
            _disarm(f"self-check vs stock failed ({detail})")
            return False
        fp8_tag = f", fp8={_STATE['fp8_mode']}, gu128={gu128_mode()}" if _STATE["fp8_mode"] else ""
        print(f"dsv41: moe prefill tc self-check ok (synthetic 256 rows vs stock: {detail}; "
              f"K_gu/K_d {layer._exl3_k}/{layer._exl3_k_d}; min rows {_STATE['min_rows']}, "
              f"verify {_STATE['verify_left']}, out={'bf16' if _STATE['bf16_out'] else 'fp32'}{fp8_tag})", flush=True)
        return True

    def apply_exl3_fused_moe(x2d, ids, weights, layer, inners, expert_map, limit=None):
        args = (x2d, ids, weights, layer, inners, expert_map, limit)
        mixed = getattr(layer, "_exl3_is_rmix", False)
        if _STATE["bypass"] and not mixed:
            return orig(*args)  # inside a reference call (stock's own 2048-row re-slices)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing or int(x2d.shape[0]) < _STATE["min_rows"]:
            if not mixed:
                return fallback(*args)
            # vllm-exl3 d3cfd39 tries P2B before this wrapper. Direct callers
            # also need native decode. Its generic exl3_moe fallback accepts
            # only one K pair for the entire layer, incompatible with the pool.
            if os.environ.get("DSV41_P2B_COOP") == "2" and exl3.get_moe_kernel_backend() == "native":
                native = exl3._apply_native_fused_moe(*args)
                if native is not None:
                    layer._exl3_last_apply = "native"
                    return native
            if capturing:
                raise RuntimeError("mixed-K graph capture requires native P2B dispatch")
            # Eager calls declined by P2B still need the per-expert K tables.
        if not _STATE["armed"]:
            if mixed:
                raise RuntimeError("mixed-K prefill was disarmed")
            return fallback(*args)
        reason = unsupported(layer, x2d, inners)
        if reason is not None:
            _note(reason)
            if mixed:
                raise RuntimeError(f"mixed-K prefill is unsupported: {reason}")
            return fallback(*args)
        # Only accumulate directly into shared_out once boot self-check and verify calls
        # are complete (isolated buffer during check/verify/fallback prevents any mutation).
        cand_acc = None
        if _STATE["fuse_shared"] and _STATE["checked"] and _STATE["verify_left"] == 0:
            cand_acc = getattr(_FUSE_TLS, "acc_out", None)
        try:
            mod = ext()
            if not _STATE["checked"]:
                _STATE["checked"] = True
                if not self_check(mod, layer, inners, x2d, limit):
                    if mixed:
                        raise RuntimeError("mixed-K prefill self-check failed")
                    return fallback(*args)
            if cand_acc is not None:
                out = run(mod, x2d, ids, weights, layer, inners, expert_map, limit, map_local, acc_out=cand_acc)
            else:
                out = run(mod, x2d, ids, weights, layer, inners, expert_map, limit, map_local)
        except Exception as exc:  # noqa: BLE001 - only uniform K supports the stock path
            _disarm(f"{type(exc).__name__}: {exc}"[:300])
            if mixed:
                raise
            return fallback(*args)
        if cand_acc is not None and out is cand_acc:
            _FUSE_TLS.consumed = True
            if not _STATE["fuse_shared_logged"]:
                _STATE["fuse_shared_logged"] = True
                print(f"{LOG_FUSE_SHARED} (T={int(x2d.shape[0])}, H={int(x2d.shape[1])})", flush=True)
        if _STATE["verify_left"] > 0 and not getattr(layer, "_exl3_is_rmix", False):
            _STATE["verify_left"] -= 1
            ref = stock(*args)
            ok, detail = _score(out, ref)
            if not ok:
                _disarm(f"verify of a {int(x2d.shape[0])}-row call failed ({detail})")
                return ref
        layer._exl3_last_apply = "prefill_tc"
        return out

    apply_exl3_fused_moe._dsv41_moe_prefill_tc = True
    apply_exl3_fused_moe.__wrapped__ = orig
    exl3.apply_exl3_fused_moe = apply_exl3_fused_moe

    fuse_detail = ""
    if _STATE["fuse_shared"]:
        fuse_detail = _install_fuse_shared_hooks(exl3)
    return (f"vllm_exl3 apply_exl3_fused_moe wrapped (min rows {_STATE['min_rows']}, "
            f"verify {_STATE['verify_left']}; self-check at the first eager call; "
            f"exl3_moe scratch {scratch}{fuse_detail})")


def _install_fuse_shared_hooks(exl3) -> str:
    """Wrap MoERunner.forward + Exl3MoEMethod.apply + MoERunner._maybe_apply_routed_scale_to_output.

    Keeps _apply_quant_method and _maybe_combine returning non-optional (shared_out, fused_out)
    so _maybe_combine's `assert shared_output is not None` and torch.ops.vllm.moe_forward_shared's
    schema stay 100% intact, then suppresses the duplicate `shared_output + fused_output` add
    right after _unpack(result) when dn_kernel_fp8 already accumulated routed output into shared_out.
    """
    try:
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    except Exception:  # noqa: BLE001 - host unit tests without full vLLM runner
        return ""

    exl3_method_cls = getattr(exl3, "Exl3MoEMethod", None)
    if (
        exl3_method_cls is None
        or not hasattr(exl3_method_cls, "apply")
        or not hasattr(MoERunner, "forward")
        or not hasattr(MoERunner, "_apply_quant_method")
        or not hasattr(MoERunner, "_maybe_apply_routed_scale_to_output")
    ):
        return ""
    if getattr(MoERunner.forward, "_dsv41_fuse_shared", False):
        return "; fuse_shared already installed"

    orig_runner_forward = MoERunner.forward
    orig_runner_apply = MoERunner._apply_quant_method
    orig_maybe_scale = MoERunner._maybe_apply_routed_scale_to_output
    orig_exl3_apply = exl3_method_cls.apply

    def _wrapped_runner_forward(self, *args, **kwargs):
        prev_allow = getattr(_FUSE_TLS, "allow", False)
        prev_consumed = getattr(_FUSE_TLS, "consumed", False)
        prev_acc = getattr(_FUSE_TLS, "acc_out", None)
        _FUSE_TLS.allow = False
        _FUSE_TLS.consumed = False
        _FUSE_TLS.acc_out = None
        try:
            return orig_runner_forward(self, *args, **kwargs)
        finally:
            _FUSE_TLS.allow = prev_allow
            _FUSE_TLS.consumed = prev_consumed
            _FUSE_TLS.acc_out = prev_acc

    def _wrapped_runner_apply(
        self,
        hidden_states,
        router_logits,
        shared_experts_input,
        input_ids=None,
        shared_experts_overlapping=False,
    ):
        _FUSE_TLS.allow = (
            _STATE["armed"]
            and _STATE["fuse_shared"]
            and _STATE["checked"]
            and _STATE["verify_left"] == 0
            and not shared_experts_overlapping
            and self._shared_experts is not None
            and not getattr(self, "_fused_output_is_reduced", False)
            and float(getattr(self, "routed_scaling_factor", 1.0)) == 1.0
        )
        _FUSE_TLS.consumed = False
        _FUSE_TLS.acc_out = None
        try:
            return orig_runner_apply(
                self,
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids=input_ids,
                shared_experts_overlapping=shared_experts_overlapping,
            )
        finally:
            _FUSE_TLS.allow = False
            _FUSE_TLS.acc_out = None

    def _wrapped_exl3_apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        if getattr(_FUSE_TLS, "allow", False) and shared_experts is not None:
            idx = getattr(shared_experts, "_output_idx", 0)
            outs = getattr(shared_experts, "_output", None)
            if isinstance(outs, list) and 0 <= idx < len(outs) and outs[idx] is not None:
                _FUSE_TLS.acc_out = outs[idx]
        try:
            return orig_exl3_apply(
                self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
        finally:
            _FUSE_TLS.acc_out = None

    def _wrapped_maybe_scale(self, shared_output, fused_output):
        if (
            getattr(_FUSE_TLS, "consumed", False)
            and shared_output is not None
            and fused_output is not None
            and shared_output.data_ptr() == fused_output.data_ptr()
        ):
            _FUSE_TLS.consumed = False
            return None, fused_output
        return orig_maybe_scale(self, shared_output, fused_output)

    _wrapped_runner_forward._dsv41_fuse_shared = True
    _wrapped_runner_forward.__wrapped__ = orig_runner_forward
    _wrapped_runner_apply._dsv41_fuse_shared = True
    _wrapped_runner_apply.__wrapped__ = orig_runner_apply
    _wrapped_maybe_scale._dsv41_fuse_shared = True
    _wrapped_maybe_scale.__wrapped__ = orig_maybe_scale
    _wrapped_exl3_apply._dsv41_fuse_shared = True
    _wrapped_exl3_apply.__wrapped__ = orig_exl3_apply

    MoERunner.forward = _wrapped_runner_forward
    MoERunner._apply_quant_method = _wrapped_runner_apply
    MoERunner._maybe_apply_routed_scale_to_output = _wrapped_maybe_scale
    exl3_method_cls.apply = _wrapped_exl3_apply
    return "; fuse_shared armed"


def bench_gu128(
    tokens: int = 6144,
    hidden: int = 5120,
    inter: int = 1152,
    n_exp: int = 384,
    topk: int = 6,
    zipf_alpha: float = 0.70,
    warmup: int = 3,
    iters: int = 10,
    limit: float = 0.0,
    device: str = "cuda",
) -> dict:
    """Standalone GPU parity and timing A/B across GU128=0 (pure 64), GU128=2 (pure 128), and GU128=1 (hybrid)."""
    import torch

    mod = ext()
    if not callable(getattr(mod, "gu128_mode", None)):
        raise RuntimeError("compiled extension does not export gu128_mode (rebuild required)")
    dev = torch.device(device)
    g = torch.Generator(device="cpu")
    g.manual_seed(1214)
    g_dev = torch.Generator(device=dev)
    g_dev.manual_seed(1214)

    k_gu_list = [2 + (e % 3) for e in range(n_exp)]
    k_d_list = [2 + ((e + 1) % 3) for e in range(n_exp)]
    k_gu_arr = torch.tensor(k_gu_list, dtype=torch.uint8, device=dev)
    k_d_arr = torch.tensor(k_d_list, dtype=torch.uint8, device=dev)
    gu_mask = 0
    for k in k_gu_list:
        gu_mask |= 1 << (k - 2)
    dn_mask = 0
    for k in k_d_list:
        dn_mask |= 1 << (k - 2)

    # Synthetic EXL3 MCG trellis weights and Hadamard sign/scale vectors per expert.
    h16, i16 = hidden // 16, inter // 16
    gate_t_l, gate_suh_l, gate_svh_l = [], [], []
    up_t_l, up_suh_l, up_svh_l = [], [], []
    dn_t_l, dn_suh_l, dn_svh_l = [], [], []
    for e in range(n_exp):
        kg, kd = k_gu_list[e], k_d_list[e]
        gate_t_l.append(torch.randint(-32768, 32768, (h16, i16, 16 * kg), generator=g_dev, dtype=torch.int16, device=dev))
        up_t_l.append(torch.randint(-32768, 32768, (h16, i16, 16 * kg), generator=g_dev, dtype=torch.int16, device=dev))
        dn_t_l.append(torch.randint(-32768, 32768, (i16, h16, 16 * kd), generator=g_dev, dtype=torch.int16, device=dev))
        gate_suh_l.append((torch.randint(0, 2, (hidden,), generator=g_dev, device=dev) * 2 - 1).to(torch.float16))
        up_suh_l.append((torch.randint(0, 2, (hidden,), generator=g_dev, device=dev) * 2 - 1).to(torch.float16))
        dn_suh_l.append((torch.randint(0, 2, (inter,), generator=g_dev, device=dev) * 2 - 1).to(torch.float16))
        gate_svh_l.append((torch.randn(inter, generator=g_dev, device=dev) * 0.05).to(torch.float16))
        up_svh_l.append((torch.randn(inter, generator=g_dev, device=dev) * 0.05).to(torch.float16))
        dn_svh_l.append((torch.randn(hidden, generator=g_dev, device=dev) * 0.05).to(torch.float16))

    def _ptrs(tensors):
        return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64, device=dev)

    ptrs = (
        _ptrs(gate_t_l), _ptrs(gate_suh_l), _ptrs(gate_svh_l),
        _ptrs(up_t_l), _ptrs(up_suh_l), _ptrs(up_svh_l),
        _ptrs(dn_t_l), _ptrs(dn_suh_l), _ptrs(dn_svh_l),
    )

    def _run_once(x, local, weights, gmode: int, lim: float):
        prev = os.environ.get("DSV41_MOE_PREFILL_GU128")
        os.environ["DSV41_MOE_PREFILL_GU128"] = str(gmode)
        try:
            t_rows = int(x.shape[0])
            slots = int(local.numel())
            order = torch.argsort(local, stable=True)
            counts = torch.zeros(n_exp + 1, dtype=torch.long, device=dev)
            counts.scatter_add_(0, local, torch.ones_like(local))
            tok_s = torch.div(order, topk, rounding_mode="floor").to(torch.int32)
            w_s = weights.reshape(-1).to(torch.float16)[order].contiguous()
            out = torch.zeros(t_rows, hidden, dtype=torch.float32, device=dev)
            a2 = torch.zeros(slots, inter, dtype=torch.uint8, device=dev)
            a2_scale = torch.zeros(inter // 128, slots, dtype=torch.float32, device=dev)
            gu_rows = 128 if gmode != 0 else 64
            it1 = torch.empty(3 * 4 * (-(-slots // gu_rows) + n_exp), dtype=torch.int32, device=dev)
            it2 = torch.empty(3 * 4 * (-(-slots // 128) + n_exp), dtype=torch.int32, device=dev)
            ctrl = torch.empty(12, dtype=torch.int32, device=dev)
            mod.moe_prefill_tc_fp8_rmix(
                x, out, tok_s, w_s, counts, *ptrs, k_gu_arr, k_d_arr,
                a2, a2_scale, it1, it2, ctrl, lim, 1, gu_mask, dn_mask,
            )
            return out, a2, a2_scale
        finally:
            if prev is None:
                os.environ.pop("DSV41_MOE_PREFILL_GU128", None)
            else:
                os.environ["DSV41_MOE_PREFILL_GU128"] = prev

    def _make_edge(edge_counts):
        edge_ids = []
        for idx, cnt in enumerate(edge_counts):
            edge_ids.extend([idx % n_exp] * cnt)
        edge_ids.extend([n_exp] * 7)  # invalid sentinel routes
        pad = (-len(edge_ids)) % topk
        edge_ids.extend([n_exp] * pad)
        edge_t = len(edge_ids) // topk
        edge_local = torch.tensor(edge_ids, dtype=torch.long, device=dev)
        edge_x = (torch.randn(edge_t, hidden, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
        edge_w = (torch.rand(edge_t, topk, generator=g) + 0.05).to(dev)
        return edge_x, edge_local, edge_w

    # 1a. Mixed edge-case parity: 1, 63, 64, 65, 127, 128, 129, 192, 193, 256, 257 row chunks + invalid routes.
    edge_x, edge_local, edge_w = _make_edge([1, 63, 64, 65, 127, 128, 129, 192, 193, 256, 257])
    parity = {}
    for lim_v in (0.0, 10.0):
        out64, _, _ = _run_once(edge_x, edge_local, edge_w, 0, lim_v)
        out_hyb, _, _ = _run_once(edge_x, edge_local, edge_w, 1, lim_v)
        out128, _, _ = _run_once(edge_x, edge_local, edge_w, 2, lim_v)
        ok_h, cos_h, rms_h = compare_fp8(out_hyb, out64)
        ok_128, cos_128, rms_128 = compare_fp8(out128, out64)
        parity[lim_v] = {
            "hybrid_vs_64": {"ok": ok_h, "cos": cos_h, "rms_rel": rms_h},
            "gu128_vs_64": {"ok": ok_128, "cos": cos_128, "rms_rel": rms_128},
        }
        if not ok_h or cos_h < 0.999:
            raise RuntimeError(f"bench_gu128 hybrid parity failed (limit={lim_v}): cos={cos_h:.6f} rms_rel={rms_h:.6f}")
        if not ok_128 or cos_128 < 0.999:
            raise RuntimeError(f"bench_gu128 gu128 parity failed (limit={lim_v}): cos={cos_128:.6f} rms_rel={rms_128:.6f}")

    # 1b. Exact boundary parity: all <=64 (empty it128 -> bit-exact to GU128=0) and all >64 (empty it64 -> bit-exact to GU128=2).
    sm_x, sm_local, sm_w = _make_edge([1, 7, 16, 33, 63, 64])
    _, a2_sm_0, sc_sm_0 = _run_once(sm_x, sm_local, sm_w, 0, 0.0)
    _, a2_sm_1, sc_sm_1 = _run_once(sm_x, sm_local, sm_w, 1, 0.0)
    if not torch.equal(a2_sm_1, a2_sm_0) or not torch.equal(sc_sm_1, sc_sm_0):
        raise RuntimeError("bench_gu128 all-small (<=64) hybrid vs gu64 a2/scale mismatch")

    lg_x, lg_local, lg_w = _make_edge([65, 96, 127, 128, 193, 256])
    _, a2_lg_2, sc_lg_2 = _run_once(lg_x, lg_local, lg_w, 2, 0.0)
    _, a2_lg_1, sc_lg_1 = _run_once(lg_x, lg_local, lg_w, 1, 0.0)
    if not torch.equal(a2_lg_1, a2_lg_2) or not torch.equal(sc_lg_1, sc_lg_2):
        raise RuntimeError("bench_gu128 all-large (>64) hybrid vs gu128 a2/scale mismatch")

    # 2. Full-size timing A/B at realistic skewed Zipf E=384, T=6144, topk=6 routing.
    x_bench = (torch.randn(tokens, hidden, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    slots = tokens * topk
    if zipf_alpha > 0.0:
        ranks = torch.arange(1, n_exp + 1, dtype=torch.float64)
        probs = ranks.pow(-zipf_alpha)
        probs = probs / probs.sum()
        # Shuffle expert ranks deterministically so hot experts span all K buckets (K=2, 3, 4).
        perm = torch.randperm(n_exp, generator=g)
        sampled = torch.multinomial(probs, slots, replacement=True, generator=g)
        ids_bench = perm[sampled].to(torch.long).to(dev)
    else:
        ids_bench = torch.randint(0, n_exp, (slots,), generator=g, dtype=torch.long).to(dev)
    w_bench = (torch.rand(tokens, topk, generator=g) + 0.05).to(dev)
    order = torch.argsort(ids_bench, stable=True)
    counts = torch.zeros(n_exp + 1, dtype=torch.long, device=dev)
    counts.scatter_add_(0, ids_bench, torch.ones_like(ids_bench))
    tok_s = torch.div(order, topk, rounding_mode="floor").to(torch.int32)
    w_s = w_bench.reshape(-1).to(torch.float16)[order].contiguous()

    cnt_cpu = counts[:n_exp].cpu().tolist()
    exp_le64 = sum(1 for c in cnt_cpu if 0 < c <= 64)
    exp_gt64 = sum(1 for c in cnt_cpu if c > 64)
    items128_cnt = sum((c + 63) >> 7 for c in cnt_cpu)
    items64_cnt = sum(1 for c in cnt_cpu if 0 < (c & 127) <= 64)
    tok_in_128 = sum((c // 128) * 128 + (c % 128 if (c % 128) > 64 else 0) for c in cnt_cpu)

    out_buf = torch.zeros(tokens, hidden, dtype=torch.bfloat16, device=dev)
    a2_buf = torch.empty(slots, inter, dtype=torch.uint8, device=dev)
    a2_sc_buf = torch.empty(inter // 128, slots, dtype=torch.float32, device=dev)
    it1_64 = torch.empty(3 * 4 * (-(-slots // 64) + n_exp), dtype=torch.int32, device=dev)
    it1_128 = torch.empty(3 * 4 * (-(-slots // 128) + n_exp), dtype=torch.int32, device=dev)
    it2_buf = torch.empty(3 * 4 * (-(-slots // 128) + n_exp), dtype=torch.int32, device=dev)
    ctrl_buf = torch.empty(12, dtype=torch.int32, device=dev)

    def _time_mode(gmode: int) -> float:
        prev = os.environ.get("DSV41_MOE_PREFILL_GU128")
        os.environ["DSV41_MOE_PREFILL_GU128"] = str(gmode)
        it1 = it1_128 if gmode != 0 else it1_64
        try:
            for _ in range(warmup):
                out_buf.zero_()
                mod.moe_prefill_tc_fp8_rmix(
                    x_bench, out_buf, tok_s, w_s, counts, *ptrs, k_gu_arr, k_d_arr,
                    a2_buf, a2_sc_buf, it1, it2_buf, ctrl_buf, limit, 1, gu_mask, dn_mask,
                )
            torch.cuda.synchronize()
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(iters):
                out_buf.zero_()
                mod.moe_prefill_tc_fp8_rmix(
                    x_bench, out_buf, tok_s, w_s, counts, *ptrs, k_gu_arr, k_d_arr,
                    a2_buf, a2_sc_buf, it1, it2_buf, ctrl_buf, limit, 1, gu_mask, dn_mask,
                )
            t1.record()
            torch.cuda.synchronize()
            return t0.elapsed_time(t1) / iters
        finally:
            if prev is None:
                os.environ.pop("DSV41_MOE_PREFILL_GU128", None)
            else:
                os.environ["DSV41_MOE_PREFILL_GU128"] = prev

    ms64 = _time_mode(0)
    ms128 = _time_mode(2)
    ms_hyb = _time_mode(1)
    res = {
        "tokens": tokens,
        "hidden": hidden,
        "inter": inter,
        "n_exp": n_exp,
        "topk": topk,
        "zipf_alpha": zipf_alpha,
        "exp_le64": exp_le64,
        "exp_gt64": exp_gt64,
        "items64": items64_cnt,
        "items128": items128_cnt,
        "tok_in_128_pct": 100.0 * tok_in_128 / max(slots, 1),
        "gu64_total_ms": ms64,
        "gu128_total_ms": ms128,
        "hybrid_total_ms": ms_hyb,
        "hybrid_vs_gu64": ms64 / max(ms_hyb, 1e-9),
        "hybrid_vs_gu128": ms128 / max(ms_hyb, 1e-9),
        "parity": parity,
    }
    print(
        f"bench_gu128 (T={tokens}, H={hidden}, I={inter}, E={n_exp}, topk={topk}, zipf={zipf_alpha:.2f}; "
        f"exp<=64={exp_le64}/{n_exp}, items64={items64_cnt}, items128={items128_cnt}, tok_in_128={res['tok_in_128_pct']:.1f}%): "
        f"gu64(0)={ms64:.2f} ms, gu128(2)={ms128:.2f} ms, hybrid(1)={ms_hyb:.2f} ms "
        f"(hybrid vs gu64={res['hybrid_vs_gu64']:.3f}x, vs gu128={res['hybrid_vs_gu128']:.3f}x); "
        f"parity lim=0 hyb_cos={parity[0.0]['hybrid_vs_64']['cos']:.6f} rms={parity[0.0]['hybrid_vs_64']['rms_rel']:.5f}; "
        f"lim=10 hyb_cos={parity[10.0]['hybrid_vs_64']['cos']:.6f} rms={parity[10.0]['hybrid_vs_64']['rms_rel']:.5f}; "
        f"boundary exact ok",
        flush=True,
    )
    return res


def main(argv: list[str] | None = None) -> int:
    """Image build (docker/Dockerfile, docker/Dockerfile.e16): compile into <prebuild>/<source tag>/ without a GPU."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--prebuild", type=Path, default=None)
    ap.add_argument("--arch", default="121a")
    ap.add_argument("--bench-gu128", action="store_true")
    ap.add_argument("--tokens", type=int, default=6144)
    ap.add_argument("--n-exp", type=int, default=384)
    ap.add_argument("--zipf", type=float, default=0.70)
    args = ap.parse_args(argv)
    if args.bench_gu128:
        bench_gu128(tokens=args.tokens, n_exp=args.n_exp, zipf_alpha=args.zipf)
        return 0
    if args.prebuild is None:
        ap.error("--prebuild is required unless --bench-gu128 is set")
    tag = source_tag()
    build(args.prebuild / tag, MODULE_PREFIX + tag, arch=args.arch, verbose=True)
    print(f"moe_prefill_tc prebuilt {args.prebuild / tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
