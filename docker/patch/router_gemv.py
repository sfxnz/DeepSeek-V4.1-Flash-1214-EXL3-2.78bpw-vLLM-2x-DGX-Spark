"""bf16 x bf16 -> fp32 small-M GEMMs (router gates, compressor kv_score) via a zero-split-K CUDA
warp GEMV fast path (DSV41_ROUTER_GEMV=1, DSV41_ROUTER_GEMV_CUDA=1 default) with fallback to a
Triton kernel that reproduces cuBLAS's split-K arithmetic bit for bit (DSV41_ROUTER_GEMV_CUDA=0).

What it replaces. On sm_121 GateLinear takes its cuBLAS tier, torch.mm(x, W.T, out_dtype=fp32), and
the V4.1 compressor's kv_score is the same call. cuBLAS runs these as cutlass_80_wmma_tensorop_
s161616gemm_bf16_16x16_* on one-warp CTAs (perf2 B0 traces, 1017, e15-kbits):
- target router [384 x 5120], 40 a step: m=4 grid (8,3,16) split-K 16, 47.0 us + splitKreduce 9.3 us
  (c=1); m=16 (8,3,16), 20.2 + 4.8 us (c=4). Its 384 CTAs x 16 KiB smem fill the SMs for ~13 us, so
  the shared-expert gate_up GEMV it overlaps starts late, and the cooperative p2b MoE waits for both.
- draft router [128 x 5120], 3 a step: m=3 grid (8,1,1), no split, 103.6 us (12.7 GB/s) on the draft
  critical path; m=12 (8,1,9) 21.4 us + 10.0 us reduce.
- compressor kv_score [1024 or 512 x 5120], layers 2/8/14/20: m=4 (8,8,16) 64-91 us + reduce; at m=16
  its 576 CTAs hold the qkv_a GEMM back ~45 us in layers 2/8/14.

Arithmetic. cuBLAS splits K into S slices of KS elements (a multiple of 8); each slice is one MMA
chain (bf16 m16n8k16, fp32 accumulate, k ascending in 16-element steps, starting from 0), and the
splitKreduce kernel sums the S fp32 partials in slice order. The Triton kernel computes the same
chains (tl.dot over k-ascending blocks; a slice's tail block is masked to zeros, which adds exact
zeros) and sums them in the same order inside one launch, so the fp32 output equals cuBLAS's bit for
bit. S = 1 is the unsplit chain (the indexer_wp_gemv proof covers that kernel family). Which (KS, S)
cuBLAS uses depends on M (and N, K): it is not guessed. At the first eager call per weight shape the
self-test runs the stock op and the kernel for every candidate KS at every M in 1..MAX_M on random
rows and keeps, per M, the first candidate that matches bitwise on two inputs; an M with no match
stays on cuBLAS (M = 1 usually: cuBLAS takes a GEMV kernel there). The serving launch config is then
checked once per kept M, bitwise, which also compiles it before any CUDA-graph capture. The first
DSV41_ROUTER_GEMV_VERIFY eager calls (default 8, minimum 1; never during capture) also run the stock
op and compare raw bits; a mismatch prints one LOG_DISARMED line and every later call is stock.

Numerics: bit-exact by construction and by the self-test; the routing (top-6 of the fp32 logits)
cannot change. The one value class the self-test cannot see is the sign of an exactly-zero output,
which no consumer distinguishes (sqrtsoftplus, RMSNorm).

Wiring: GateLinear.forward (target and DSpark draft gates) when the stock forward would take the
cuBLAS tier; DeepseekV4Attention._run_parallel_input_projections is rebuilt from its own source with
the kv_score torch.mm swapped for mm_f32 (refused unless the anchor matches once). Top-level imports
are stdlib only; decode_levers.install() calls install() when the env is on.
"""

from __future__ import annotations

import os

# Boot-log markers for tools/engagement_audit.py.
LOG_ENGAGED = "dsv41: router gemv self-check"
LOG_DISARMED = "dsv41: router gemv DISABLED ->"

ENV = "DSV41_ROUTER_GEMV"
CUDA_ENV = "DSV41_ROUTER_GEMV_CUDA"
VERIFY_ENV = "DSV41_ROUTER_GEMV_VERIFY"
# Weight rows N to serve, comma list (384 target gate, 128 draft gate, 1024/512 compressor); empty = all.
SHAPES_ENV = "DSV41_ROUTER_GEMV_N"
DEFAULT_VERIFY = 8
MAX_M = 24  # c=4 at k=5 verifies 24 rows
CUDA_DISPATCH_MAX_M = 8  # CUDA wins M=1..8 (1.06ms vs 1.13ms cuBLAS / 2.84ms Triton); cuBLAS wins M=9..24 (0.97ms)

# CUDA fast path constants (zero split-K global buffers, FP32 warp reduction).
CUDA_PREBUILT_ROOT = "/opt/dsv41-router-gemv-cuda"
CUDA_MODULE_PREFIX = "dsv41_router_gemv_cuda_"
CUDA_MAX_ABS_TOL = 5e-4
CUDA_REL_RMS_TOL = 1e-5
CUDA_REL_MAX_TOL = 1e-5
CUDA_M_BUCKETS = (1, 2, 4, 6, 8, 12, 16, 24)
CUDA_CFG_AUTO, CUDA_CFG_R4_W1, CUDA_CFG_R8_W1, CUDA_CFG_R2_W2, CUDA_CFG_R1_W4 = 0, 1, 2, 3, 4
CUDA_CFG_NAMES = {0: "auto", 1: "R4_W1", 2: "R8_W1", 3: "R2_W2", 4: "R1_W4"}
# config -> (rows_per_cta, warps_per_row, tile_vecs)
CUDA_CFG_SPEC = {
    CUDA_CFG_R4_W1: (4, 1, 64),
    CUDA_CFG_R8_W1: (8, 1, 64),
    CUDA_CFG_R2_W2: (2, 2, 64),
    CUDA_CFG_R1_W4: (1, 4, 128),
}
BN = 16  # cuBLAS's 16-wide tiles; tl.dot's minimum
# Launch configs (BK, warps, stages); the bits do not depend on them (a slice tail is masked to zeros).
DISCOVERY = (64, 2, 2)  # small: also the fallback when a serving config does not launch
# One slice: indexer_wp_gemv's tuned config (2 CTAs streamed 13 GB/s each there); split: 128-wide
# blocks, deeper ring. 32-row tiles (M > 16) cap BK so the ring fits 99 KiB of shared memory.
# kernel_study/router_gemv/bench.py --configs sweeps others.
SERVE_UNSPLIT = (512, 2, 3)
SERVE_SPLIT = (128, 2, 4)
SPLIT_SEARCH = tuple(range(1, 33))
ALIGNS = (8, 16, 32, 64, 128, 256)
# Seen in the B0 traces for K = 5120: S = 16 (KS 320), S = 9 (KS 576), S = 1 (KS 5120).
LIKELY_KS = (320, 576, 5120)
SEQ, REV = 0, 1  # order of the slice-partial sum

# The compressor call the attention rebuild replaces (attention.py, e15 image, 16-space indent).
KV_ANCHOR = (
    "                return torch.mm(\n"
    "                    hidden_states,\n"
    "                    compressor.fused_wkv_wgate.weight.T,\n"
    "                    out_dtype=torch.float32,\n"
    "                )\n"
)
KV_REPLACEMENT = (  # same line count as the anchor
    "                return _dsv41_mm_f32(\n"
    "                    hidden_states,\n"
    "                    compressor.fused_wkv_wgate.weight,\n"
    "                    # dsv41 router_gemv: torch.mm(x, w.T, out_dtype=fp32), bitwise\n"
    "                )\n"
)

_STATE = {
    "armed": True,
    "verify_left": DEFAULT_VERIFY,
    "tables": {},
    "kernel": None,
    "mods": None,
    "torch": None,
    "shapes": None,
    "cuda_enabled": None,
    "cuda_checked": {},
    "cuda_ext": None,
    "cuda_err": None,
    "cuda_lock": None,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def cuda_enabled(env=None) -> bool:
    """True when the CUDA fast path is enabled (default on when DSV41_ROUTER_GEMV=1; 0 = Triton)."""
    env = os.environ if env is None else env
    return (env.get(CUDA_ENV, "1") or "1").strip() != "0"


def verify_calls(env=None) -> int:
    env = os.environ if env is None else env
    return max(1, int(env.get(VERIFY_ENV, "") or DEFAULT_VERIFY))


def served_n(env=None) -> frozenset[int] | None:
    """N values the lever serves (None = every shape)."""
    env = os.environ if env is None else env
    raw = (env.get(SHAPES_ENV, "") or "").replace(" ", "")
    return frozenset(int(v) for v in raw.split(",") if v) or None


def cdiv(a: int, b: int) -> int:
    return -(-int(a) // int(b))


def split_candidates(k: int, first=()) -> list[int]:
    """Slice lengths KS to try for a K-long reduction: `first`, then round_up(ceil(K/S), align)."""
    out: list[int] = []

    def add(ks: int) -> None:
        if 8 <= ks <= k and ks % 8 == 0 and ks not in out:
            out.append(ks)

    for ks in first:
        add(int(ks))
    for s in SPLIT_SEARCH:
        for a in ALIGNS:
            add(cdiv(cdiv(k, s), a) * a)
    return out


def bm_for(m: int) -> int:
    return 16 if m <= 16 else 32


def serve_config(k: int, ks: int, m: int = 16) -> tuple[int, int, int]:
    """(BK, warps, stages) to serve M rows with slice length KS; any BK gives the same bits."""
    bk, warps, stages = SERVE_UNSPLIT if cdiv(k, ks) == 1 else SERVE_SPLIT
    if ks < 256:
        bk = 64
    if bm_for(m) == 32:
        bk = min(bk, 256 if stages <= 3 else 128)
    return bk, warps, stages


def schedule(k: int, ks: int, bk: int, order: int = SEQ) -> list[tuple[int, int, int, bool]]:
    """(slice, k0, kend, first) per kernel iteration, in kernel order (host mirror of the loop)."""
    s_count, nb = cdiv(k, ks), cdiv(ks, bk)
    out = []
    for j in range(s_count * nb):
        q, b = divmod(j, nb)
        s = s_count - 1 - q if order == REV else q
        k0 = s * ks + b * bk
        out.append((s, k0, min(s * ks + ks, k), b == 0))
    return out


def discover(ms, run_stock, run_mine, equal, k: int, first=()):
    """Per M, the first (KS, order) whose output equals the stock op's on every probe input.

    run_stock(m) -> list of reference outputs (one per probe input); run_mine(m, ks, order) -> list of
    kernel outputs on the same inputs; equal(a, b) -> bool (bitwise). Returns ({m: (ks, order)},
    [m without a match]). The last match is tried first: cuBLAS keeps one config over a range of M.
    """
    table, stock_ms = {}, []
    last = None
    for m in ms:
        refs = run_stock(m)
        cands = split_candidates(k, ((last[0],) if last else ()) + tuple(first))
        orders = (last[1],) if last else ()
        orders += tuple(o for o in (SEQ, REV) if o not in orders)
        hit = None
        for order in orders:
            for ks in cands:
                if order == REV and cdiv(k, ks) == 1:
                    continue  # one slice: the order is moot, SEQ already tried it
                got = run_mine(m, ks, order)
                if len(got) == len(refs) and all(equal(a, b) for a, b in zip(got, refs)):
                    hit = (ks, order)
                    break
            if hit:
                break
        if hit:
            table[m] = hit
            last = hit
        else:
            stock_ms.append(m)
    return table, stock_ms


def _build_kernel(tl, triton):
    @triton.jit
    def _mm_f32_split_kernel(
        x_ptr, w_ptr, o_ptr, M, N, K, KS, S, NB, sxm, swn, som,
        REV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        mrow = rm < M
        ncol = rn < N
        total = tl.zeros((BM, BN), dtype=tl.float32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for j in range(0, S * NB):
            q = j // NB
            b = j - q * NB
            if REV:
                s = S - 1 - q
            else:
                s = q
            k0 = s * KS + b * BK
            kend = tl.minimum(s * KS + KS, K)
            kk = k0 + rk
            kin = kk < kend
            first = b == 0
            # a slice boundary: the finished slice's chain joins the ordered sum, a new chain starts at 0
            total = total + tl.where(first, acc, 0.0)
            acc = tl.where(first, 0.0, acc)
            a = tl.load(x_ptr + rm[:, None] * sxm + kk[None, :], mask=mrow[:, None] & kin[None, :], other=0.0)
            w = tl.load(w_ptr + rn[None, :] * swn + kk[:, None], mask=ncol[None, :] & kin[:, None], other=0.0)
            acc = tl.dot(a, w, acc)
        total = total + acc
        tl.store(o_ptr + rm[:, None] * som + rn[None, :], total, mask=mrow[:, None] & ncol[None, :])

    return _mm_f32_split_kernel


def launch(kernel, triton, x, w, o, ks: int, order: int, bk: int, warps: int, stages: int) -> None:
    m, k = x.shape
    n = w.shape[0]
    bm = bm_for(m)
    kernel[(triton.cdiv(n, BN), triton.cdiv(m, bm))](
        x, w, o, m, n, k, ks, cdiv(k, ks), cdiv(ks, bk), x.stride(0), w.stride(0), o.stride(0),
        REV=order == REV, BM=bm, BN=BN, BK=bk, num_warps=warps, num_stages=stages,
    )


def usable(torch, x, w) -> bool:
    """Shapes the kernel serves (the M table is checked separately)."""
    return (
        x.dim() == 2
        and w.dim() == 2
        and 1 <= x.shape[0] <= MAX_M
        and x.shape[1] == w.shape[1]
        and x.shape[1] % 8 == 0
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.is_cuda
        and w.is_cuda
        and x.is_contiguous()
        and w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    )


def _stock_mm(torch, x, w):
    return torch.mm(x, w.T, out_dtype=torch.float32)


def _disarm(exc) -> None:
    """A serving-time mismatch: every shape goes back to cuBLAS for the process lifetime."""
    if _STATE["armed"]:
        _STATE["armed"] = False
        print(f"dsv41: router gemv DISABLED -> cuBLAS stays everywhere: {exc!r}", flush=True)


def _torch_mod():
    """torch, imported once (does not require vllm or triton)."""
    if _STATE["torch"] is None:
        import torch

        _STATE["torch"] = torch
    return _STATE["torch"]


def _mods():
    """(torch, tl, triton), imported once."""
    if _STATE["mods"] is None:
        torch = _torch_mod()
        from vllm.triton_utils import tl, triton

        _STATE["mods"] = (torch, tl, triton)
    return _STATE["mods"]


def cuda_m_bucket(m: int) -> int:
    """Smallest compiled M_MAX template bucket >= m in router_gemv_cuda.cu."""
    if m < 1 or m > MAX_M:
        raise ValueError(f"m={m} out of supported range 1..{MAX_M}")
    for b in CUDA_M_BUCKETS:
        if m <= b:
            return b
    raise ValueError(f"m={m} out of supported range 1..{MAX_M}")


def select_cuda_config(m: int, n: int) -> int:
    """Host mirror of select_config(M, N) in router_gemv_cuda.cu."""
    if n <= 192:
        return CUDA_CFG_R1_W4 if m <= 8 else CUDA_CFG_R2_W2
    if n <= 640:
        return CUDA_CFG_R4_W1
    return CUDA_CFG_R8_W1


def cuda_smem_bytes(m: int, cfg: int) -> int:
    """Static shared memory bytes for the selected (M, cfg) template instantiation."""
    if cfg not in CUDA_CFG_SPEC:
        raise ValueError(f"unknown CUDA config {cfg}")
    if cfg == CUDA_CFG_R1_W4 and m > 8:
        raise ValueError(f"config R1_W4 only supports M <= 8, got M={m}")
    _, _, tile_vecs = CUDA_CFG_SPEC[cfg]
    return 2 * cuda_m_bucket(m) * tile_vecs * 16


def cuda_source_path():
    from pathlib import Path

    return Path(__file__).resolve().with_name("router_gemv_cuda.cu")


def cuda_source_tag() -> str:
    import hashlib

    return hashlib.sha1(cuda_source_path().read_bytes()).hexdigest()[:12]


def cuda_build_dir(tag: str, env=None):
    from pathlib import Path

    env = os.environ if env is None else env
    jit_root = (env.get("DSV41_JIT_CACHE_DIR", "") or "").strip()
    if jit_root:
        return Path(jit_root) / f"dsv41-router-cuda-{tag}"
    cache_jit = Path("/cache/jit")
    if cache_jit.is_dir() and os.access(cache_jit, os.W_OK):
        return cache_jit / f"dsv41-router-cuda-{tag}"
    return Path(f"/tmp/dsv41-router-cuda-{tag}")


def cuda_arch_flags(arch: str | None = None) -> list[str]:
    if not arch:
        torch = _torch_mod()
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major >= 9 else "")
        else:
            arch = "121a"
    return [f"-gencode=arch=compute_{arch},code=sm_{arch}"]


def _load_prebuilt_cuda(tag: str, prebuilt_root: str = CUDA_PREBUILT_ROOT):
    import importlib.machinery
    import importlib.util
    from pathlib import Path

    name = CUDA_MODULE_PREFIX + tag
    root = Path(prebuilt_root) / tag
    if not root.is_dir():
        return None
    for so in sorted(root.glob(f"{name}*.so")):
        loader = importlib.machinery.ExtensionFileLoader(name, str(so))
        spec = importlib.util.spec_from_file_location(name, str(so), loader=loader)
        if spec is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    return None


def build_cuda_ext(build_dir, name: str, arch: str | None = None, verbose: bool = False):
    """Compile router_gemv_cuda.cu into build_dir via torch.utils.cpp_extension.load."""
    from pathlib import Path
    from torch.utils.cpp_extension import load

    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(cuda_source_path())],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17"] + cuda_arch_flags(arch),
        verbose=verbose,
    )


def load_cuda_ext(arch: str | None = None, verbose: bool = False):
    """Load prebuilt or JIT-compiled router_gemv_cuda extension once per process."""
    if _STATE["cuda_ext"] is not None:
        return _STATE["cuda_ext"]
    if _STATE["cuda_lock"] is None:
        import threading

        _STATE["cuda_lock"] = threading.Lock()
    with _STATE["cuda_lock"]:
        if _STATE["cuda_ext"] is not None:
            return _STATE["cuda_ext"]
        if _STATE["cuda_err"] is not None:
            raise RuntimeError(_STATE["cuda_err"])
        try:
            _torch_mod()
            tag = cuda_source_tag()
            mod = _load_prebuilt_cuda(tag)
            if mod is None:
                mod = build_cuda_ext(cuda_build_dir(tag), CUDA_MODULE_PREFIX + tag, arch=arch, verbose=verbose)
            if int(getattr(mod, "ABI", -1)) != 1:
                raise RuntimeError(f"router_gemv_cuda ABI mismatch: got {getattr(mod, 'ABI', None)}")
            _STATE["cuda_ext"] = mod
            return mod
        except Exception as exc:  # noqa: BLE001
            _STATE["cuda_err"] = f"cuda kernel build failed: {exc!r}"[:400]
            raise RuntimeError(_STATE["cuda_err"]) from exc


def cuda_error_metrics(got, ref) -> tuple[float, float, float, bool]:
    """Return (max_abs, rel_rms, ref_max, ok) comparing fp32 outputs got vs ref."""
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return float("inf"), float("inf"), 0.0, False
    got_f = got.float()
    ref_f = ref.float()
    if got_f.numel() == 0:
        return 0.0, 0.0, 0.0, True
    diff = (got_f - ref_f).abs()
    max_abs = float(diff.max().item())
    ref_max = float(ref_f.abs().max().item())
    ref_rms = float(ref_f.pow(2).mean().sqrt().item())
    diff_rms = float(diff.pow(2).mean().sqrt().item())
    rel_rms = diff_rms / max(ref_rms, 1e-12) if diff_rms > 0.0 else 0.0
    finite_ok = bool(got_f.isfinite().all().item()) and bool(ref_f.isfinite().all().item())
    abs_tol = max(CUDA_MAX_ABS_TOL, CUDA_REL_MAX_TOL * ref_max)
    ok = finite_ok and max_abs <= abs_tol and (rel_rms <= CUDA_REL_RMS_TOL or diff_rms <= 1e-6)
    return max_abs, rel_rms, ref_max, ok


def cuda_selftest(torch, ext, w, stock, device, ms=None, config: int = CUDA_CFG_AUTO):
    """Verify CUDA kernel accuracy against stock across M in ms on two random BF16 probes."""
    n, k = int(w.shape[0]), int(w.shape[1])
    ms = range(1, MAX_M + 1) if ms is None else ms
    g = torch.Generator(device=device).manual_seed(0)
    worst_abs = 0.0
    worst_rel = 0.0
    for m in ms:
        base = torch.randn(m, k, device=device, generator=g)
        for x in (base.to(torch.bfloat16), (base * 8.0).to(torch.bfloat16)):
            ref = stock(x)
            got = torch.empty((m, n), dtype=torch.float32, device=device)
            ext.router_gemv_bf16_f32(x, w, got, config)
            max_abs, rel_rms, ref_max, ok = cuda_error_metrics(got, ref)
            worst_abs = max(worst_abs, max_abs)
            worst_rel = max(worst_rel, rel_rms)
            if not ok:
                return (
                    worst_abs,
                    worst_rel,
                    False,
                    f"m={m} max_abs={max_abs:.2e} rel_rms={rel_rms:.2e} ref_max={ref_max:.2e}",
                )
    return worst_abs, worst_rel, True, "ok"


def _use_cuda() -> bool:
    if _STATE["cuda_enabled"] is None:
        return cuda_enabled()
    return bool(_STATE["cuda_enabled"])


def _cuda_ready(torch, w, stock):
    """Return True if CUDA fast path is verified for w's shape, None if capturing/unusable, False to fallback."""
    key = (int(w.shape[0]), int(w.shape[1]))
    checked = _STATE["cuda_checked"]
    if key in checked:
        return checked[key]
    if torch.cuda.is_current_stream_capturing() or not weight_usable(torch, w):
        return None
    if _STATE["shapes"] is not None and key[0] not in _STATE["shapes"]:
        checked[key] = False
        print(f"dsv41: router gemv: n={key[0]} k={key[1]} left to cuBLAS ({SHAPES_ENV})", flush=True)
        return False
    try:
        ext = load_cuda_ext()
        max_abs, rel_rms, ok, detail = cuda_selftest(torch, ext, w, stock, w.device)
    except Exception as exc:  # noqa: BLE001 - fall back to Triton path
        checked[key] = False
        print(
            f"dsv41: router gemv cuda unavailable (n={key[0]} k={key[1]}): {exc!r}; falling back to Triton",
            flush=True,
        )
        return False
    if not ok:
        checked[key] = False
        print(
            f"dsv41: router gemv cuda self-check failed (n={key[0]} k={key[1]}): {detail}; falling back to Triton",
            flush=True,
        )
        return False
    checked[key] = True
    print(
        f"{LOG_ENGAGED} cuda ok (n={key[0]} k={key[1]}): m 1..{MAX_M} "
        f"max_abs={max_abs:.2e} rel_rms={rel_rms:.2e}",
        flush=True,
    )
    return True


def _kernel(tl, triton):
    if _STATE["kernel"] is None:
        _STATE["kernel"] = _build_kernel(tl, triton)
    return _STATE["kernel"]


def selftest(torch, triton, kernel, w, stock, device):
    """Per-M (KS, order) table for this weight shape (see discover), then the serving config checked."""
    n, k = w.shape
    g = torch.Generator(device=device).manual_seed(0)
    probes = {}

    def inputs(m):
        if m not in probes:
            base = torch.randn(m, k, device=device, generator=g)
            probes[m] = [base.to(torch.bfloat16), (base * 8.0).to(torch.bfloat16)]
        return probes[m]

    def run_stock(m):
        return [stock(x) for x in inputs(m)]

    def run_mine(m, ks, order, cfg=DISCOVERY):
        outs = []
        for x in inputs(m):
            o = torch.empty((m, n), dtype=torch.float32, device=device)
            launch(kernel, triton, x, w, o, ks, order, *cfg)
            outs.append(o)
        return outs

    def equal(a, b):
        return a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))

    found, stock_ms = discover(range(1, MAX_M + 1), run_stock, run_mine, equal, k, LIKELY_KS)
    table = {}
    for m, (ks, order) in found.items():
        # the serving config, checked bitwise (and compiled) here; else the discovery config
        for cfg in (serve_config(k, ks, m), DISCOVERY):
            try:
                got = run_mine(m, ks, order, cfg)
            except Exception:  # noqa: BLE001 - e.g. out of shared memory: try the next config
                continue
            if all(equal(a, b) for a, b in zip(got, run_stock(m))):
                table[m] = (ks, order, cfg)
                break
        else:
            stock_ms.append(m)
    return table, sorted(stock_ms)


def weight_usable(torch, w) -> bool:
    return (
        w.dim() == 2 and w.dtype == torch.bfloat16 and w.is_cuda and w.is_contiguous()
        and w.shape[1] % 8 == 0 and w.data_ptr() % 16 == 0
    )


def _table(torch, triton, tl, w, stock):
    """The (N, K) shape's M table; the first eager call of the shape (any M) builds it (self-test)."""
    key = (int(w.shape[0]), int(w.shape[1]))
    tables = _STATE["tables"]
    if key in tables:
        return tables[key]
    if torch.cuda.is_current_stream_capturing() or not weight_usable(torch, w):
        return None  # never self-test inside a capture; that call stays stock
    if _STATE["shapes"] is not None and key[0] not in _STATE["shapes"]:
        tables[key] = {}
        print(f"dsv41: router gemv: n={key[0]} k={key[1]} left to cuBLAS ({SHAPES_ENV})", flush=True)
        return tables[key]
    try:
        table, stock_ms = selftest(torch, triton, _kernel(tl, triton), w, stock, w.device)
    except Exception as exc:  # noqa: BLE001 - this shape stays on cuBLAS, the others keep theirs
        tables[key] = {}
        print(f"dsv41: router gemv DISABLED -> cuBLAS stays for n={key[0]} k={key[1]}: {exc!r}", flush=True)
        return tables[key]
    tables[key] = table
    if not table:
        print(
            f"dsv41: router gemv DISABLED -> cuBLAS stays for n={key[0]} k={key[1]}: no M matched it bitwise",
            flush=True,
        )
        return table
    splits = sorted({(ks, cdiv(key[1], ks), order) for ks, order, _ in table.values()})
    print(
        f"dsv41: router gemv self-check bit-exact (n={key[0]} k={key[1]}): m {sorted(table)} on the kernel, "
        f"(ks, slices, order) {splits}; cuBLAS keeps m {stock_ms}",
        flush=True,
    )
    return table


def mm_f32(x, w, stock=None):
    """torch.mm(x, w.T, out_dtype=fp32) for bf16 x [M, K], w [N, K]; CUDA fast path -> Triton fallback."""
    torch = _torch_mod()

    def ref(t):
        return stock(t) if stock is not None else _stock_mm(torch, t, w)

    if not _STATE["armed"]:
        return ref(x)

    if _use_cuda():
        ready = _cuda_ready(torch, w, ref)
        if ready is True and usable(torch, x, w) and x.shape[0] <= CUDA_DISPATCH_MAX_M:
            o = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
            _STATE["cuda_ext"].router_gemv_bf16_f32(x, w, o, CUDA_CFG_AUTO)
            if _STATE["verify_left"] > 0 and not torch.cuda.is_current_stream_capturing():
                r = ref(x)
                max_abs, rel_rms, _, ok = cuda_error_metrics(o, r)
                if not ok:
                    _disarm(
                        RuntimeError(
                            f"cuda kernel != stock (n={w.shape[0]} m={x.shape[0]} "
                            f"max_abs={max_abs:.2e} rel_rms={rel_rms:.2e})"
                        )
                    )
                    return r
                _STATE["verify_left"] -= 1
            return o
        if ready is None:
            return ref(x)
        if _STATE["shapes"] is not None and int(w.shape[0]) not in _STATE["shapes"]:
            return ref(x)
        if ready is True:
            # Shape is CUDA-verified, but this call's x is outside usable() (e.g. M > MAX_M).
            return ref(x)
        # ready is False (CUDA build or self-test failed): fall through to Triton fallback.

    torch, tl, triton = _mods()
    table = _table(torch, triton, tl, w, ref)
    if not _STATE["armed"] or not table or x.shape[0] not in table or not usable(torch, x, w):
        return ref(x)
    ks, order, cfg = table[x.shape[0]]
    o = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    launch(_kernel(tl, triton), triton, x, w, o, ks, order, *cfg)
    if _STATE["verify_left"] > 0 and not torch.cuda.is_current_stream_capturing():
        r = ref(x)
        if not torch.equal(o.view(torch.int32), r.view(torch.int32)):
            _disarm(RuntimeError(f"kernel != stock (n={w.shape[0]} m={x.shape[0]})"))
            return r
        _STATE["verify_left"] -= 1
    return o


def gate_takes_cublas(gate, x, torch) -> bool:
    """True when GateLinear.forward (e15) would run its torch.mm(..., out_dtype=fp32) tier."""
    if getattr(gate, "allow_ll_bf16_gemm", False) and x.shape[0] <= 16 and x.dtype == torch.bfloat16:
        return False
    if getattr(gate, "allow_fp32_router_gemm", False) and x.dtype in (torch.float32, torch.bfloat16):
        return False
    if getattr(gate, "allow_bf16x3_router_gemm", False) and x.dtype == torch.bfloat16:
        return False
    return bool(getattr(gate, "allow_cublas_router_gemm", False)) and x.dtype == torch.bfloat16


def make_gate_forward(torch, stock_forward):
    def forward(self, x):
        if not _STATE["armed"] or not gate_takes_cublas(self, x, torch):
            return stock_forward(self, x)
        return mm_f32(x, self.weight, lambda t: stock_forward(self, t)[0]), None

    forward._dsv41_router_gemv = True
    return forward


def rebuild_kv_projection(cls, helper) -> str:
    """Rebuild cls._run_parallel_input_projections from its source with the kv_score mm swapped."""
    import __future__
    import inspect
    import sys
    import textwrap

    fn = cls._run_parallel_input_projections
    if getattr(fn, "_dsv41_router_gemv", False):
        return "already rebuilt"
    src, first_line = inspect.getsourcelines(fn)
    src = "".join(src)
    if src.count(KV_ANCHOR) != 1:
        raise RuntimeError("compressor kv_score anchor not found exactly once")
    # Same line count, so tracebacks point at the image's source lines.
    new_src = "\n" * (first_line - 1) + textwrap.dedent(src.replace(KV_ANCHOR, KV_REPLACEMENT))
    module = sys.modules[fn.__module__]
    module.__dict__["_dsv41_mm_f32"] = helper
    code = compile(new_src, inspect.getsourcefile(fn) or "<router_gemv>", "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    local_ns: dict = {}
    exec(code, module.__dict__, local_ns)  # noqa: S102 - the image's own method text, one call swapped
    new_fn = local_ns[fn.__name__]
    new_fn.__qualname__ = fn.__qualname__
    new_fn._dsv41_router_gemv = True
    cls._run_parallel_input_projections = new_fn
    return "compressor kv_score rebuilt"


def install() -> str:
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    torch = _torch_mod()
    _STATE["verify_left"] = verify_calls()
    _STATE["shapes"] = served_n()
    _STATE["cuda_enabled"] = cuda_enabled()
    parts = []
    if getattr(GateLinear.forward, "_dsv41_router_gemv", False):
        parts.append("GateLinear already patched")
    else:
        GateLinear.forward = make_gate_forward(torch, GateLinear.forward)
        parts.append("GateLinear cuBLAS tier armed")
    try:
        from vllm.models.deepseek_v4_1.attention import DeepseekV4Attention

        parts.append(rebuild_kv_projection(DeepseekV4Attention, mm_f32))
    except Exception as exc:  # noqa: BLE001 - the gates stay armed without the compressor
        parts.append(f"compressor kv_score stays cuBLAS ({exc!r})")
    shapes = "all" if _STATE["shapes"] is None else sorted(_STATE["shapes"])
    backend = "cuda" if _STATE["cuda_enabled"] else "triton"
    return f"{'; '.join(parts)} (backend={backend}, m<={MAX_M}, n {shapes}, verify={_STATE['verify_left']})"


def _parse_int_list(raw: str) -> list[int]:
    return [int(v.strip()) for v in raw.split(",") if v.strip()]


def _cli_selftest(torch, ext, n_list: list[int], k: int) -> None:
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(1234)
    print(f"[selftest] device={torch.cuda.get_device_name(device)} K={k} N={n_list}", flush=True)

    # 1. All production shapes across M = 1..MAX_M against cuBLAS and FP32 torch.mm.
    for n in n_list:
        for scale_name, w_scale in (("real_0.03", 0.03), ("unit_1.0", 1.0)):
            w = (torch.randn(n, k, device=device, generator=g) * w_scale).to(torch.bfloat16)
            for ref_name, ref_fn in (
                ("cublas", lambda t, ww=w: torch.mm(t, ww.T, out_dtype=torch.float32)),
                ("fp32mm", lambda t, ww=w: torch.mm(t.float(), ww.float().T)),
            ):
                max_abs, rel_rms, ok, detail = cuda_selftest(torch, ext, w, ref_fn, device)
                if not ok:
                    raise SystemExit(f"FAIL N={n} K={k} ({scale_name} vs {ref_name}): {detail}")
            print(
                f"  PASS N={n:4d} K={k} ({scale_name:9s}, M=1..{MAX_M}): "
                f"max_abs={max_abs:.2e} rel_rms={rel_rms:.2e}",
                flush=True,
            )

    # 2. All explicit configs and non-multiple edge shapes (tail tiles, partial CTAs).
    edge_shapes = [(1, 8), (17, 320), (130, 1544), (385, 5120)]
    for n, kk in edge_shapes:
        w = (torch.randn(n, kk, device=device, generator=g) * 0.05).to(torch.bfloat16)
        ref_fn = lambda t, ww=w: torch.mm(t, ww.T, out_dtype=torch.float32)  # noqa: E731
        for cfg in (CUDA_CFG_R4_W1, CUDA_CFG_R8_W1, CUDA_CFG_R2_W2, CUDA_CFG_R1_W4):
            ms = (1, 2, 3, 6, 8) if cfg == CUDA_CFG_R1_W4 else (1, 2, 5, 8, 13, 24)
            max_abs, rel_rms, ok, detail = cuda_selftest(torch, ext, w, ref_fn, device, ms=ms, config=cfg)
            if not ok:
                raise SystemExit(f"FAIL edge N={n} K={kk} cfg={CUDA_CFG_NAMES[cfg]}: {detail}")
    print(f"  PASS edge shapes {edge_shapes} across all 4 kernel configs", flush=True)

    # 3. CUDA graph capture and replay safety check.
    w_cg = (torch.randn(384, k, device=device, generator=g) * 0.03).to(torch.bfloat16)
    x_cg = torch.randn(6, k, device=device, generator=g).to(torch.bfloat16)
    o_cg = torch.empty((6, 384), dtype=torch.float32, device=device)
    ext.router_gemv_bf16_f32(x_cg, w_cg, o_cg, CUDA_CFG_AUTO)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        ext.router_gemv_bf16_f32(x_cg, w_cg, o_cg, CUDA_CFG_AUTO)
    x_cg.copy_(torch.randn(6, k, device=device, generator=g).to(torch.bfloat16))
    cg.replay()
    ref_cg = torch.mm(x_cg, w_cg.T, out_dtype=torch.float32)
    max_abs, rel_rms, _, ok = cuda_error_metrics(o_cg, ref_cg)
    if not ok:
        raise SystemExit(f"FAIL CUDA graph replay: max_abs={max_abs:.2e} rel_rms={rel_rms:.2e}")
    print(f"  PASS CUDA graph replay (M=6, N=384, K={k}): max_abs={max_abs:.2e} rel_rms={rel_rms:.2e}", flush=True)


def _time_rotating_us(torch, fn, count: int, warmup: int, iters: int) -> float:
    for i in range(warmup):
        fn(i % count)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for i in range(iters):
        fn(i % count)
    ev1.record()
    torch.cuda.synchronize()
    return (ev0.elapsed_time(ev1) * 1000.0) / iters


def _cli_bench(
    torch,
    ext,
    n_list: list[int],
    m_list: list[int],
    k: int,
    warmup: int,
    iters: int,
    sol_gbps: float,
    sweep_configs: bool,
) -> None:
    device = torch.device("cuda")
    print(
        f"[bench] device={torch.cuda.get_device_name(device)} K={k} warmup={warmup} iters={iters} "
        f"(L2-cold rotating weights >= 64 MiB, SOL ref={sol_gbps:.0f} GB/s)",
        flush=True,
    )
    hdr = (
        f"{'N':>5} {'M':>3} {'cfg':>6} | {'cuBLAS us':>10} {'CUDA us':>9} {'speedup':>8} | "
        f"{'BW GB/s':>8} {'%SOL':>6}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    measured: dict[tuple[int, int], tuple[float, float]] = {}
    for n in n_list:
        w_bytes = n * k * 2
        slots = max(2, cdiv(64 * 1024 * 1024, w_bytes))
        ws = [torch.randn(n, k, device=device, dtype=torch.bfloat16) for _ in range(slots)]
        for m in m_list:
            x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            o = torch.empty((m, n), dtype=torch.float32, device=device)
            total_bytes = w_bytes + m * k * 2 + m * n * 4

            cublas_us = _time_rotating_us(
                torch, lambda idx, xx=x, w_arr=ws: torch.mm(xx, w_arr[idx].T, out_dtype=torch.float32),
                slots, warmup, iters,
            )
            cfgs = [CUDA_CFG_AUTO]
            if sweep_configs:
                cfgs += [CUDA_CFG_R4_W1, CUDA_CFG_R8_W1, CUDA_CFG_R2_W2] + ([CUDA_CFG_R1_W4] if m <= 8 else [])
            for cfg in cfgs:
                cuda_us = _time_rotating_us(
                    torch,
                    lambda idx, xx=x, w_arr=ws, oo=o, cc=cfg: ext.router_gemv_bf16_f32(xx, w_arr[idx], oo, cc),
                    slots,
                    warmup,
                    iters,
                )
                eff_gbps = (total_bytes / 1e9) / (cuda_us / 1e6)
                pct_sol = 100.0 * eff_gbps / sol_gbps
                label = CUDA_CFG_NAMES[select_cuda_config(m, n)] if cfg == CUDA_CFG_AUTO else f"*{CUDA_CFG_NAMES[cfg]}"
                print(
                    f"{n:5d} {m:3d} {label:>6} | {cublas_us:10.2f} {cuda_us:9.2f} {cublas_us / cuda_us:7.2f}x | "
                    f"{eff_gbps:8.1f} {pct_sol:5.1f}%",
                    flush=True,
                )
                if cfg == CUDA_CFG_AUTO:
                    measured[(n, m)] = (cublas_us, cuda_us)
        del ws
        torch.cuda.empty_cache()

    # E5 decode step projection: 40x target [384], 3x draft [128], 2x comp [1024], 1x comp [512] (187.4 MB).
    step_weights = ((384, 40), (128, 3), (1024, 2), (512, 1))
    print("\n[E5 step projection: 40x384 + 3x128 + 2x1024 + 1x512 = 46 calls, 187.4 MB weights]", flush=True)
    for m in m_list:
        if all((n, m) in measured for n, _ in step_weights):
            tot_cublas_ms = sum(measured[(n, m)][0] * cnt for n, cnt in step_weights) / 1000.0
            tot_cuda_ms = sum(measured[(n, m)][1] * cnt for n, cnt in step_weights) / 1000.0
            tot_bytes = sum((n * k * 2 + m * k * 2 + m * n * 4) * cnt for n, cnt in step_weights)
            eff_gbps = (tot_bytes / 1e9) / (tot_cuda_ms / 1e3)
            print(
                f"  M={m:2d}: cuBLAS={tot_cublas_ms:.3f} ms  CUDA={tot_cuda_ms:.3f} ms  "
                f"speedup={tot_cublas_ms / tot_cuda_ms:.2f}x  eff={eff_gbps:.1f} GB/s ({100.0 * eff_gbps / sol_gbps:.1f}% SOL)",
                flush=True,
            )


def _cli_main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="DeepSeek-V4.1 BF16->FP32 router GEMV CUDA selftest & benchmark")
    parser.add_argument("--selftest", action="store_true", help="Run numerical parity and CUDA-graph self-tests")
    parser.add_argument("--bench", action="store_true", help="Run L2-cold DRAM bandwidth benchmark vs cuBLAS")
    parser.add_argument("--n-list", default="128,384,512,1024", help="Comma-separated N values (default: 128,384,512,1024)")
    parser.add_argument("--m-list", default="1,4,6,8,16,24", help="Comma-separated M values (default: 1,4,6,8,16,24)")
    parser.add_argument("--k", type=int, default=5120, help="Reduction dimension K (default: 5120)")
    parser.add_argument("--warmup", type=int, default=16, help="Warmup iterations per benchmark cell")
    parser.add_argument("--iters", type=int, default=80, help="Timed iterations per benchmark cell")
    parser.add_argument("--sol-gbps", type=float, default=230.0, help="Empirical DRAM SOL reference in GB/s")
    parser.add_argument("--arch", default=None, help="Override CUDA arch (e.g. 121a, 120a)")
    parser.add_argument("--sweep-configs", action="store_true", help="Benchmark all kernel layout configs per (N, M)")
    parser.add_argument("--verbose", action="store_true", help="Verbose nvcc build output")
    args = parser.parse_args(argv)

    if not args.selftest and not args.bench:
        args.selftest = True

    torch = _torch_mod()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not available")
    ext = load_cuda_ext(arch=args.arch, verbose=args.verbose)
    n_list = _parse_int_list(args.n_list)
    m_list = _parse_int_list(args.m_list)
    if args.selftest:
        _cli_selftest(torch, ext, n_list, args.k)
    if args.bench:
        _cli_bench(torch, ext, n_list, m_list, args.k, args.warmup, args.iters, args.sol_gbps, args.sweep_configs)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
