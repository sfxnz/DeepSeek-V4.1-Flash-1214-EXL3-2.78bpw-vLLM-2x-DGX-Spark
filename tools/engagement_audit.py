#!/usr/bin/env python3
"""Post-ready engagement audit: did the default-on patches engage on every rank?

run.sh saves `docker logs` of the head (and the worker over ssh) after
/v1/models is up and runs:

    env <FORWARD_ENVS values> python3 tools/engagement_audit.py --mode warn \
        head=.run-state/audit-head-<ts>.log worker=.run-state/audit-worker-<ts>.log

The marker strings are the LOG_ENGAGED / LOG_DISARMED constants next to each
patch in DSV41_PATCH_DIR (default docker/patch), read with ast. A marker is
expected only when its env gate is on. Any disarm line is reported.
--mode warn prints WARNING lines and exits 0; --mode strict exits 1.

API_GATEWAY=1: run.sh also passes gateway=.run-state/audit-gateway-<ts>.log,
the gateway container's log. Only gateway/dsv41_gateway.py's LOG_ENGAGED is
expected there, and the patch markers are not.

K-aware (1017 mixed-K packs): with --pack-config <snapshot>/config.json and
DSV41_P2B_COOP=2, every routed-expert (K_gu, K_d) of the pack (expert_bits,
else layer_bits/bits) must be one the image's p2b dataflow kernel takes:
DATAFLOW_K_BY_PATCH below (widen_p2b_kbits.py present: K 2/3/4, mixed), or
module constants DATAFLOW_K (tuple of K) / DATAFLOW_MIXED_K (bool) in a
docker/patch file; otherwise only K = 2 is covered (widen_p2b_dataflow.py). An uncovered pair is a
problem even without a log line (exl3_moe takes such layers silently). If a
patch declares LOG_ENGAGED_K (format keys {kgu} {kd}), its line is expected
on every rank for each covered uniform-layer pair. The 1214 per-expert
binding skips both uniform log sites. Require a native dispatch receipt
matching every such layer's ordered K tables on each rank instead.
A dataflow "lever is OFF" line stays a
disarm whatever its K: on an image that covers the pack's K it is genuine.
--coverage-only prints just the pack coverage problems (tools/disarm_scan.sh).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

PATCH_DIR = Path(__file__).resolve().parents[1] / "docker" / "patch"

# patch file -> env values that must all hold for LOG_ENGAGED to be expected.
PATCHES = {
    "lmhead_mxfp8.py": {"DSV41_LMHEAD_MXFP8": "1"},
    "engram_prefetch_v3.py": {"DSV41_ENGRAM_PREFETCH": "1"},
    "engram_gather_v2.py": {"DSV41_ENGRAM_GATHER_V2": "1"},
    "engram_native_stage.py": {"DSV41_ENGRAM_NATIVE_STAGE": "1"},
    "engram_cg_overlap.py": {"DSV41_ENGRAM_CG_OVERLAP": "1"},
    "engram_early_hash.py": {"DSV41_ENGRAM_NATIVE_STAGE": "1", "DSV41_ENGRAM_EARLY_HASH": "1"},
    "engram_native_poll.py": {"DSV41_ENGRAM_NATIVE_STAGE": "1", "DSV41_ENGRAM_NATIVE_POLL": "1"},
    "engram_prefill_ahead.py": {"DSV41_ENGRAM_PREFILL_AHEAD": "1"},
    "moe_prep_fused.py": {"DSV41_MOE_PREP_FUSED": "1"},
    "moe_prefill_tc.py": {"DSV41_MOE_PREFILL_TC": "1"},  # opt-in lever; self-check line expected when on
    "candidate_mask_bounded.py": {"DSV41_CANDIDATE_MASK_BOUNDED": "1"},
    "indexer_wp_gemv.py": {"DSV41_INDEXER_WP_GEMV": "1"},
    "swa_meta_fused.py": {"DSV41_SWA_META_FUSED": "1"},
    "swa_meta_batched.py": {"DSV41_SWA_META_FUSED": "1", "DSV41_SWA_META_BATCHED": "1"},
    "kv_packed_groups.py": {"DSV41_KV_PACKED_GROUPS": "1"},  # sitecustomize rewrite, every process
    "indexer_expanded_lazy.py": {"DSV41_INDEXER_EXPANDED_TABLE_LAZY": "1"},  # sitecustomize rewrite, every process
    "attn_t2r_dedup.py": {"DSV41_ATTN_T2R_DEDUP": "1"},
    "engram_wkv_tp.py": {"DSV41_ENGRAM_WKV_TP": "1"},
    "router_gemv.py": {"DSV41_ROUTER_GEMV": "1"},
    "main_proj_overlap.py": {"DSV41_MAIN_PROJ_OVERLAP": "1"},
    "fix_o_proj_woa_fp8.py": {},  # baked into the image at build time
    "drop_page_cache.py": {"DSV41_DROP_PAGE_CACHE": "1"},
    "prefill_empty_cache.py": {"DSV41_PREFILL_EMPTY_CACHE_TOKENS": "8192"},
    "fat_scratch_shared.py": {"DSV41_FAT_SCRATCH_SHARED": "1"},
    "model_loop_release.py": {"DSV41_MODEL_LOOP_RELEASE": "1"},  # sitecustomize rewrite, every process
    "attn_out_defer.py": {"DSV41_ATTN_OUT_DEFER": "1"},
    "engram_post_inplace.py": {"DSV41_ENGRAM_POST_INPLACE": "1"},
    "nccl_eager_twin.py": {"DSV41_NCCL_EAGER_TWIN": "1"},
    "pm_qos.py": {"DSV41_PM_QOS_US": "20"},  # any other value: disarm markers only
    "ar_l2_prefetch.py": {"DSV41_AR_L2_PREFETCH": "1"},
    "sitecustomize.py": None,  # disarm markers only
    "decode_levers.py": None,  # disarm markers only
    "dense_mxfp8_deepgemm.py": None,  # disarm markers only (opt-in lever)
    "widen_p2b_dataflow.py": {"DSV41_P2B_COOP": "2"},  # printed by the patched vllm_exl3_c
    "dense_gemv.py": {"DSV41_DENSE_GEMV": "1"},  # opt-in lever; armed line expected when on
    "mhc_det.py": {"DSV41_MHC_DET_SPLITS": "16"},
    "mhc_det_overlap.py": {"DSV41_MHC_DET_SPLITS": "16", "DSV41_MHC_DET_OVERLAP": "1"},
    "mhc_prefill.py": {"DSV41_MHC_PREFILL_FUSED": "1"},
    "indexer_workspace.py": {},  # packed K and per-chunk logits on both ranks
    "chat_encoder_1214.py": {},  # sitecustomize rewrite, every process
    "image_16bit_gray.py": {"DSV41_IMAGE_16BIT_GRAY": "1"},  # sitecustomize rewrite, every process
    "dspark_mxfp4_moe.py": {"DSV41_DSPARK_MXFP4_GEMV": "1"},
    "dspark_per_batch_draft.py": {"DSV41_DSPARK_PER_BATCH_DRAFT": "1"},
    "dspark_adaptive.py": {"DSV41_DSPARK_ADAPTIVE": "1"},  # opt-in; armed line per rank when on
    "decoder_replay.py": {"DSV41_DECODER_REPLAY_ROWS": "2670"},  # other W: disarm markers only
    "prefix_end_fallback.py": {"DSV41_PREFIX_END_FALLBACK": "1"},
    "prefix_reply_retain.py": {"DSV41_PREFIX_REPLY_RETAIN": "1"},
    "prefix_recycle.py": {"DSV41_PREFIX_RECYCLE_DUPLICATES": "1"},
    "fair_prefill.py": {"DSV41_SCHED_FAIR_PREFILL": "1"},
    "sched_prefill_cap.py": {"DSV41_SCHED_PREFILL_CAP": "2048"},  # every process; other caps: disarm markers only
    "asymmetric_embedding.py": {"DSV41_ASYM_EMBED": "1"},
    "rope_runtime.py": {"DSV41_ROPE_RUNTIME": "1"},
    "priority_graphs.py": {"DSV41_PRIORITY_GRAPHS": "1"},
    "startup_fast_load.py": {"DSV41_FAST_LOAD": "1"},
    "startup_kv_planner_fast.py": {"DSV41_FAST_KV_PLANNER": "1"},
    "startup_boot_cache.py": {"DSV41_BOOT_SELFTEST_CACHE": "1"},
    "startup_zygote.py": {"DSV41_STARTUP_ZYGOTE": "1"},
    "head_inproc.py": {"DSV41_HEAD_INPROC": "1"},
    "api_inproc.py": {"DSV41_API_INPROC": "1"},
    "uma_pool_pacing.py": {"DSV41_UMA_POOL_PACING": "1"},
    "startup_tp_guard.py": {"DSV41_STARTUP_TP_GUARD": "1"},
    "uma_headless_exec.py": {"DSV41_HEADLESS_INPROC": "1"},
    "vision_rank0_only.py": {
        "DSV41_VISION_RANK0_ONLY": "1",
        "LANGUAGE_MODEL_ONLY": "0",
        "MM_ENCODER_TP_MODE": "data",
    },
    "nvme_kv_odirect_connector.py": None,  # disarm markers only (opt-in NVMe KV offload)
    "prefill_mxfp8_cudnn.py": None,  # disarm markers only (engages on prefill calls)
    "mla_prefill_fused_f8.py": None,  # disarm markers only (engages on prefill >= 512)
    "prefill_dspark_slice.py": None,  # disarm markers only (engages on prefill calls)
    "ttft_early_token0.py": None,  # disarm markers only (engages on first-token requests)
    "dspark_fast_draft.py": None,  # disarm markers only (engages on first eager draft)
    "dspark_aux_only.py": {"DSV41_DSPARK_AUX_ONLY": "1"},
    "dspark_block2.py": {"DSV41_DSPARK_BLOCK2": "1"},
    "sam_draft_ext.py": None,  # disarm markers only (opt-in SAM extension)
}
# Scheduler/EngineCore-only patches run on head only (headless worker has no EngineCore).
HEAD_ONLY_PATCHES = frozenset({
    "api_inproc.py",
    "head_inproc.py",
    "prefix_end_fallback.py",
    "prefix_reply_retain.py",
    "prefix_recycle.py",
    "fair_prefill.py",
    "sched_prefill_cap.py",
    "startup_kv_planner_fast.py",
    "startup_zygote.py",
})
# Headless worker-only patches run on worker only (head runs full EngineCore + API server).
WORKER_ONLY_PATCHES = frozenset({
    "startup_tp_guard.py",
    "uma_headless_exec.py",
})
# K coverage of the p2b dataflow lever (see the module docstring).
DATAFLOW_GATE = {"DSV41_P2B_COOP": "2"}
DATAFLOW_K_DEFAULT = (2,)  # widen_p2b_dataflow.py: K = 2 MCG only
# Patch file present in docker/patch -> (K it adds to the dataflow kernel, K_gu != K_d support).
# widen_p2b_kbits.py (image e15-kbits) and widen_p2b_rmix.py (per-expert mixed-K):
# every MCG K in {2, 3, 4}, uniform or per projection / per expert.
DATAFLOW_K_BY_PATCH = {
    "widen_p2b_kbits.py": ((2, 3, 4), True),
    "widen_p2b_rmix.py": ((2, 3, 4), True),
}
BACKBONE_LAYERS = 40
# vLLM's own line (vllm/compilation/breakable_cudagraph.py:290 in the pinned image).
BREAKABLE_CUDAGRAPH = "Breakable CUDA graph enabled"
BREAKABLE_GATE = {"VLLM_USE_BREAKABLE_CUDAGRAPH": "1", "ENFORCE_EAGER": "0"}
# The worker announces READY before the executor binds its SHM endpoints.
# Both messages are needed to prove the low-latency in-process path.
HEAD_WAKEUP = "dsv41: rank-zero local SHM event wakeups engaged"
# The API gateway runs in its own container without the image's sitecustomize: its startup line
# (deepseek-recipe imported, tokenizer loaded) is expected in its log only.
GATEWAY_SRC = Path(__file__).resolve().parents[1] / "gateway" / "dsv41_gateway.py"
GATEWAY_RANK = "gateway"
GATEWAY_GATE = {"API_GATEWAY": "1"}


def _patch_dir(env) -> Path:
    """Use the launcher's mounted patch tree for markers, K coverage and module tags."""
    selected = env.get("DSV41_PATCH_DIR")
    return Path(selected).resolve() if selected else PATCH_DIR


def markers(path: Path) -> dict[str, tuple[str, ...]]:
    """Module-level LOG_ENGAGED / LOG_DISARMED string (or tuple) constants."""
    out: dict[str, tuple[str, ...]] = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", "")
            if name in ("LOG_ENGAGED", "LOG_DISARMED"):
                value = ast.literal_eval(node.value)
                out[name] = (value,) if isinstance(value, str) else tuple(value)
    return out


def constants(path: Path, names) -> dict:
    """Module-level literal constants of a patch file (ast, nothing imported)."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", "")
            if name in names:
                out[name] = ast.literal_eval(node.value)
    return out


def dataflow_support(patch_dir: Path | None = None) -> dict:
    """{"k": set of K, "mixed": bool, "engaged_k": [templates]} declared by the patch set."""
    patch_dir = PATCH_DIR if patch_dir is None else patch_dir
    ks, mixed, engaged = set(DATAFLOW_K_DEFAULT), False, []
    for name, (k, mx) in DATAFLOW_K_BY_PATCH.items():
        if (patch_dir / name).is_file():
            ks.update(k)
            mixed = mixed or mx
    for path in sorted(patch_dir.glob("*.py")):
        c = constants(path, ("DATAFLOW_K", "DATAFLOW_MIXED_K", "LOG_ENGAGED_K"))
        ks.update(int(k) for k in c.get("DATAFLOW_K", ()))
        mixed = mixed or bool(c.get("DATAFLOW_MIXED_K", False))
        if "LOG_ENGAGED_K" in c:
            engaged.append(c["LOG_ENGAGED_K"])
    return {"k": ks, "mixed": mixed, "engaged_k": engaged}


def _pack_layout(config: dict) -> tuple[dict[tuple[int, int], list[int]], dict[int, tuple[bytes, bytes]]]:
    """Routed K pairs and, for rmix layers, the exact ordered per-expert K tables."""
    q = config.get("quantization_config") or {}
    bits = int(q.get("bits", 2))
    lb = {int(k): int(v) for k, v in (q.get("layer_bits") or {}).items()}
    eb = {int(k): tuple(int(x) for x in v) for k, v in (q.get("expert_bits") or {}).items()}
    ebpe = {int(k): v for k, v in (q.get("expert_bits_per_expert") or {}).items()}
    count = (config.get("text_config") or config).get("n_routed_experts")
    out: dict[tuple[int, int], list[int]] = {}
    tables = {}
    for layer in range(BACKBONE_LAYERS):
        if layer in ebpe:
            gu = bytes(iter(ebpe[layer]["gu"]))
            down = bytes(iter(ebpe[layer]["d"]))
            if not gu or len(gu) != len(down) or (count is not None and len(gu) != int(count)):
                raise ValueError(f"layer {layer} invalid expert counts gu={len(gu)} d={len(down)} expected={count}")
            tables[layer] = (gu, down)
            for pair in sorted(set(zip(gu, down))):
                out.setdefault(pair, []).append(layer)
        else:
            pair = eb.get(layer, (lb.get(layer, bits),) * 2)
            if len(pair) != 2:
                raise ValueError(f"layer {layer} expected a pair of expert bits")
            out.setdefault(pair, []).append(layer)
    return out, tables


def pack_k_layers(config: dict) -> dict[tuple[int, int], list[int]]:
    """(K_gu, K_d) -> backbone layers, from expert_bits_per_expert / expert_bits / layer_bits / bits."""
    return _pack_layout(config)[0]


def _span(layers: list[int]) -> str:
    runs, start = [], None
    for i, x in enumerate(layers):
        if start is None:
            start = x
        if i + 1 == len(layers) or layers[i + 1] != x + 1:
            runs.append(f"{start}" if start == x else f"{start}-{x}")
            start = None
    return ",".join(runs)


def _tc_only(env) -> bool:
    """Explicit native opt-out on a pack that requires per-expert TC kernels."""
    return env.get("DSV41_RMIX_REQUIRED") == "1" and (
        env.get("VLLM_EXL3_MOE_KERNEL", "").strip().lower() == "exllamav3"
        or env.get("DSV41_P2B_COOP", "2") != "2"
    )


def _coverage(config: dict | None, env, patch_dir: Path):
    """Return problems, uniform-layer markers and per-expert dispatch markers."""
    tc = _tc_only(env)
    if config is None:
        return (["pack: per-expert TC audit requires --pack-config"] if tc else []), [], {}
    if not tc and not all(env.get(k, "") == v for k, v in DATAFLOW_GATE.items()):
        return [], [], {}
    try:
        pairs, tables = _pack_layout(config)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        return [f"pack: malformed routed-expert K layout ({exc})"], [], {}
    sup = dataflow_support(patch_dir)
    problems, expected, rmix = [], [], {}
    if tables:
        observer = patch_dir / "rmix_audit.py"
        if not tc and not (patch_dir / "widen_p2b_rmix.py").is_file():
            problems.append("pack: per-expert K requires the p2b rmix kernel (widen_p2b_rmix.py)")
        if not observer.is_file():
            problems.append("pack: missing per-expert K dispatch observer (rmix_audit.py)")
        else:
            if tc:
                prefix = constants(observer, ("LOG_TC",))["LOG_TC"]
            else:
                prefix, = markers(observer)["LOG_ENGAGED"]
            for layer, (gu, down) in tables.items():
                digest = hashlib.sha256(gu + down).hexdigest()
                rmix[layer] = f"{prefix} layer={layer} experts={len(gu)} layout={digest}"
    if tc:
        if not tables:
            problems.append("pack: missing per-expert K tables for TC audit")
        for (kgu, kd), layers in sorted(pairs.items()):
            if not {kgu, kd} <= {2, 3, 4}:
                problems.append(f"pack: unsupported TC K_gu/K_d={kgu}/{kd} (layers {_span(layers)})")
        return problems, [], rmix
    for (kgu, kd), layers in sorted(pairs.items()):
        ok = kgu in sup["k"] and kd in sup["k"] and (kgu == kd or sup["mixed"])
        if not ok:
            problems.append(f"pack: K_gu/K_d={kgu}/{kd} (layers {_span(layers)}) has no p2b dataflow kernel in this "
                            f"patch set (DATAFLOW_K={sorted(sup['k'])}, mixed={sup['mixed']}); those layers run the "
                            f"SORT=0 / exl3_moe fallback with DSV41_P2B_COOP=2")
        elif any(layer not in tables for layer in layers):
            expected += [("p2b dataflow K", t.format(kgu=kgu, kd=kd)) for t in sup["engaged_k"]]
    return problems, expected, rmix


def coverage(config: dict | None, env, patch_dir: Path | None = None) -> tuple[list[str], list[tuple[str, str]]]:
    """(problems, [(label, expected marker)]) for the pack's routed-expert K."""
    problems, expected, rmix = _coverage(config, env, patch_dir or _patch_dir(env))
    return problems, expected + [("rmix_audit.py", marker) for marker in rmix.values()]


def expectations(env) -> tuple[list[tuple[str, str]], list[str]]:
    """([(label, engaged marker)] expected under env, [disarm markers])."""
    patch_dir = _patch_dir(env)
    expected: list[tuple[str, str]] = []
    disarm: list[str] = []
    for name, gate in PATCHES.items():
        found = markers(patch_dir / name)
        disarm.extend(found.get("LOG_DISARMED", ()))
        if gate is not None and all(env.get(k, "") == v for k, v in gate.items()):
            expected.extend((name, m) for m in found["LOG_ENGAGED"])
            if name == "head_inproc.py":
                expected.append((name, HEAD_WAKEUP))
    if env.get("DSV41_TRANSIENT_LM_UNPACK") == "1":
        name = "dense_gemv_mxfp6.py"
        marker = "LOG_TRANSIENT_LM_ARMED"
        expected.append((name, constants(patch_dir / name, (marker,))[marker]))
    fixed = env.get("DSV41_MOE_RMIX_FIXED", "0") or "0"
    half = env.get("DSV41_MOE_RMIX_FP16_DN", "0") or "0"
    if "1" in (fixed, half):
        name = "moe_prefill_tc.py"
        marker, = markers(patch_dir / name)["LOG_ENGAGED"]
        expected.append((name, f"{marker} (rmix fixed={fixed} fp16_dn={half} backend=split "))
    if env.get("DSV41_DSPARK_RESIDENT", "0") not in ("", "0"):
        name = "dspark_resident.py"
        expected.extend((name, m) for m in markers(patch_dir / name)["LOG_ENGAGED"])
    if all(env.get(k, "") == v for k, v in BREAKABLE_GATE.items()):
        expected.append(("vllm", BREAKABLE_CUDAGRAPH))
    if _tc_only(env) and env.get("VLLM_EXL3_MOE_KERNEL", "").strip().lower() == "exllamav3":
        # This backend never enters the native prep function or dataflow kernel.
        expected = [(name, m) for name, m in expected if name not in {"widen_p2b_dataflow.py", "moe_prep_fused.py"}]
    return expected, disarm


def _check_rmix_prefill(logs: dict[str, str], env) -> list[str]:
    """Require one real eager self-check per rank, including after a boot cache hit."""
    fixed = env.get("DSV41_MOE_RMIX_FIXED") or "0"
    half = env.get("DSV41_MOE_RMIX_FP16_DN") or "0"
    if (fixed, half) == ("0", "0"):
        return [f"{rank}: unexpected mixed-K split self-check with both options off"
                for rank, text in logs.items() if rank != GATEWAY_RANK and "(rmix fixed=" in text]
    if fixed not in ("0", "1") or half not in ("0", "1"):
        return ["invalid mixed-K prefill policy"]
    patch_dir = _patch_dir(env)
    marker, = markers(patch_dir / "moe_prefill_tc.py")["LOG_ENGAGED"]
    policy = f"(rmix fixed={fixed} fp16_dn={half} backend=split tile="
    tile = r"[1-9][0-9]*" if fixed == "1" else "all"
    # Require the loaded extension, including a JIT hit, to match this patch tree.
    source = constants(patch_dir / "moe_prefill_tc.py", ("SOURCES", "MODULE_PREFIX"))
    digest = hashlib.sha1()
    for name in source["SOURCES"]:
        digest.update((patch_dir / name).read_bytes())
    module = source["MODULE_PREFIX"] + digest.hexdigest()[:12]
    gu = env.get("DSV41_MOE_PREFILL_GU128", "0")
    pattern = re.compile(re.escape(policy) + tile + re.escape(f" module={module} gu128={gu})"))
    required = ("head",) if env.get("NNODES") == "1" else ("head", "worker")
    problems = []
    observed = set()
    for rank in required:
        if rank not in logs:
            problems.append(f"{rank}: missing log for mixed-K prefill")
            continue
        checks = [line.partition(marker)[2].strip() for line in logs[rank].splitlines() if marker in line]
        if len(checks) != 1 or not pattern.fullmatch(checks[0]):
            problems.append(f"{rank}: expected one mixed-K split self-check for fixed={fixed} fp16_dn={half}")
        else:
            observed.add(checks[0])
    if len(observed) > 1:
        problems.append("mixed-K split tile mismatch across ranks")
    return problems


def _check_prefix_edit(logs: dict[str, str], env) -> list[str]:
    """Verify the scheduler and both draft workers after a real warmup admission."""
    flag = env.get("DSV41_PREFIX_EDIT_REPLAY") or "0"
    if flag == "0":
        return [f"{rank}: unexpected prefix edit replay with the option off"
                for rank, text in logs.items() if rank != GATEWAY_RANK and "dsv41: prefix edit " in text]
    if (flag != "1" or env.get("NNODES", "2") != "2" or env.get("TP", "2") != "2"
            or env.get("SPEC", "dspark") != "dspark" or env.get("BLOCK_SIZE", "64") != "64"
            or env.get("DSV41_KV_PACKED_GROUPS", "1") != "1"
            or any(env.get(k) != "1" for k in ("DSV41_PATCH_STRICT", "DSV41_PREFIX_END_FALLBACK",
                                                "DSV41_PREFILL_DSPARK_SLICE"))):
        return ["invalid prefix edit replay launch settings"]
    try:
        rows, interval, minimum = (int(env[k]) for k in (
            "DSV41_DECODER_REPLAY_ROWS", "PREFIX_CACHE_RETENTION_INTERVAL",
            "DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS",
        ))
    except (KeyError, TypeError, ValueError):
        return ["missing or invalid prefix edit replay configuration"]
    # Zero intentionally disables periodic checkpoints. A 128-token interval
    # would retain every block. Eighteen downstream SWA transitions cost 127 rows each.
    if rows <= 2670 or minimum < 1 or interval < 0 or interval == 128 or interval % 128:
        return ["unsupported prefix edit replay window, retention or draft slice minimum"]
    geometry = f"W={rows} exact_tail={rows - 18 * 127}"
    required = {
        "LOG_EDIT_ARMED": geometry,
        "LOG_EDIT_VALIDATED": f"{geometry} retention={interval} min_tokens={minimum}",
    }
    patch_dir = _patch_dir(env)
    problems = [f"{rank}: missing log for prefix edit replay" for rank in ("head", "worker") if rank not in logs]
    for name in ("prefix_end_fallback.py", "prefill_dspark_slice.py"):
        found = constants(patch_dir / name, required)
        if not all(isinstance(found.get(key), str) and found[key] for key in required):
            problems.append(f"{name}: missing prefix edit replay markers in the selected patch tree")
            continue
        for rank in ("head", "worker"):
            if rank not in logs:
                continue
            text = logs[rank]
            # The scheduler module may also be imported by a worker. Only
            # the head runs the scheduler and validates an admission.
            import_only = name in HEAD_ONLY_PATCHES and rank == "worker"
            for key, suffix in required.items():
                marker = found[key]
                receipts = [line.partition(marker)[2].strip() for line in text.splitlines() if marker in line]
                if import_only and key == "LOG_EDIT_VALIDATED":
                    if receipts:
                        problems.append(f"{rank}: unexpected scheduler validation for prefix edit replay")
                elif key == "LOG_EDIT_ARMED":
                    # Several processes can import the same patch on one host.
                    if (not receipts and not import_only) or any(r != suffix for r in receipts):
                        problems.append(f"{rank}: expected {marker} {suffix}")
                elif receipts != [suffix]:
                    problems.append(f"{rank}: expected one {marker} {suffix}")
            if not import_only and 0 <= text.find(found["LOG_EDIT_VALIDATED"]) < text.find(found["LOG_EDIT_ARMED"]):
                problems.append(f"{rank}: {name} validated before arming")
    return problems


def check_ordered_index(logs: dict[str, str], flag: str, patch_dir: Path = PATCH_DIR) -> list[str]:
    """Check complete model logs at startup and again after a workload."""
    prefix = "dsv41: ordered index49 "
    if flag in ("", "0"):
        return [f"{rank}: unexpected ordered index activity with the option off"
                for rank, text in logs.items() if prefix in text]
    if flag != "1":
        return ["DSV41_ORDERED_INDEX must be 0 or 1"]
    src = patch_dir / "ordered_index49.py"
    try:
        if (src.is_symlink() or not src.is_file()
                or hashlib.sha256(src.read_bytes()).hexdigest() != "320fa058949613e02d194f559e6f6eefa040d8f969088961ed94fcdd14d31d67"):
            return ["ordered index source mismatch"]
    except OSError:
        return ["cannot read ordered index source"]
    marks = constants(src, ("_ARMED", "_CAPTURE"))
    expected = [marks["_ARMED"], marks["_CAPTURE"]]
    problems = [f"{rank}: ordered index markers outside model ranks"
                for rank, text in logs.items() if rank not in ("head", "worker") and prefix in text]
    for rank in ("head", "worker"):
        text = logs.get(rank, "")
        # A later BYPASS, a fallback, a retry or an extra receipt invalidates the run.
        actual = [re.sub(r"\x1b\[[0-9;]*m", "", line[line.index(prefix):]).strip()
                  for line in text.splitlines() if prefix in line]
        if text.count(prefix) != 2 or actual != expected:
            problems.append(f"{rank}: expected one ordered index scratch pass followed by full source capture")
    return problems


def _check_compact_uma(logs: dict[str, str], env, patch_dir: Path) -> list[str]:
    """Verify the ordered DSpark and target pack receipts on both ranks."""
    if env.get("DSV41_COMPACT_UMA", "0") != "1":
        return []
    required = ("DSV41_TRANSIENT_LM_UNPACK", "DSV41_DSPARK_AUX_ONLY",
                "DSV41_DENSE_MXFP6", "DSV41_DENSE_MXFP6_FREE_FP8")
    problems = []
    if any(env.get(key) != "1" for key in required):
        problems.append("compact UMA requires the dense, transient and auxiliary settings")
    path = patch_dir / "dense_gemv_mxfp6.py"
    data = constants(path, ("LOG_WOA_STREAM", "LOG_TRANSIENT_LM_USED", "LOG_TRANSIENT_LM_ARMED"))
    aux, = markers(patch_dir / "dspark_aux_only.py")["LOG_ENGAGED"]
    marker = data["LOG_WOA_STREAM"]
    for rank, key in enumerate(("head", "worker")):
        text = logs.get(key, "")
        if not text:
            problems.append(f"{key}: missing compact UMA startup log")
            continue
        prefix = f"[dense-gemv-mxfp6] rank{rank} "
        # Fail closed if the model layout, boot order or stream assignment changed.
        start = prefix + marker
        actual = [line.partition(start)[2].strip() for line in text.splitlines() if marker in line]
        if actual != ["local"] * 3 + ["handoff"] * 40 or text.count(marker) != 43:
            problems.append(f"{key}: expected three local WO_A packs followed by forty stream handoffs")
        for label in ("LOG_TRANSIENT_LM_ARMED", "LOG_TRANSIENT_LM_USED"):
            if text.count(data[label]) != 1 or text.count(prefix + data[label]) != 1:
                problems.append(f"{key}: expected one {data[label]} receipt")
        amounts = re.findall(re.escape(aux + " taps=(37, 38, 39) released_bytes=") + r"([1-9][0-9]*)$", text, re.M)
        if text.count(aux) != 1 or len(amounts) != 1 or int(amounts[0]) % (5120 * 4 * 2):
            problems.append(f"{key}: expected one verified DSpark buffer release")
    return problems


def audit(logs: dict[str, str], env, pack_config: dict | None = None) -> list[str]:
    """Problems found in {rank: log text}; empty means every rank engaged."""
    expected, disarm = expectations(env)
    patch_dir = _patch_dir(env)
    problems, per_k, rmix = _coverage(pack_config, env, patch_dir)
    problems.extend(_check_rmix_prefill(logs, env))
    problems.extend(_check_prefix_edit(logs, env))
    problems.extend(_check_compact_uma(logs, env, patch_dir))
    problems.extend(check_ordered_index(logs, env.get("DSV41_ORDERED_INDEX", "0"), patch_dir))
    # Verify the selected worklist policy on each rank, including e23
    # images where a legacy binary could silently override hybrid mode.
    if (rmix and env.get("DSV41_MOE_PREFILL_TC") == "1"
            and "DSV41_MOE_PREFILL_GU128" in env
            and "1" not in (env.get("DSV41_MOE_RMIX_FIXED"), env.get("DSV41_MOE_RMIX_FP16_DN"))):
        gu = env["DSV41_MOE_PREFILL_GU128"]
        expected_gu = f"(rmix 3-bucket fp8=1 gu128={gu} finite check)"
        marker, = markers(patch_dir / "moe_prefill_tc.py")["LOG_ENGAGED"]
        for rank, text in logs.items():
            if rank != GATEWAY_RANK:
                checks = [line.partition(marker)[2].strip() for line in text.splitlines() if marker in line]
                if gu not in ("0", "1", "2") or checks != [expected_gu]:
                    problems.append(f"{rank}: expected one mixed-K prefill self-check with gu128={gu}")
    mask = env.get("DSV41_DSPARK_RESIDENT", "0")
    if mask not in ("", "0"):
        parts = mask.split(":")
        if len(parts) != 3 or any(not re.fullmatch(r"[0-9a-fA-F]{32}", p) or not int(p, 16) for p in parts):
            problems.append("invalid DSpark resident mask")
        else:
            counts = tuple(int(p, 16).bit_count() for p in parts)
            # Three TP2 MXFP4 matrices, block-32 scales, six writes per expert.
            saved = (384 - sum(counts)) * (5120 * 1152 * 3 // 32 * 17)
            marker, = markers(patch_dir / "dspark_resident.py")["LOG_ENGAGED"]
            for index, rank in enumerate(("head", "worker")):
                if rank not in logs:
                    problems.append(f"{rank}: missing log for DSpark residency")
                    continue
                required = (f"rank={index} keep={counts} payload_saved_bytes={saved} "
                            f"matrices={6 * sum(counts)}")
                receipts = [line.partition(marker)[2].strip() for line in logs[rank].splitlines() if marker in line]
                # The generic marker check below reports a missing line.
                if receipts and receipts != [required]:
                    problems.append(f"{rank}: expected one DSpark resident receipt with {required}")
    if env.get("DSV41_ASYM_EMBED") == "1":
        marker, = markers(patch_dir / "asymmetric_embedding.py")["LOG_ENGAGED"]
        for rank, expected_span in (
            ("head", "rank=0 rows=[0,64) bytes=655360"),
            ("worker", "rank=1 rows=[64,129280) bytes=1323171840"),
        ):
            if rank not in logs:
                problems.append(f"{rank}: missing log for asymmetric input embedding")
            elif any(line.partition(marker)[2].strip() != expected_span
                     for line in logs[rank].splitlines() if marker in line):
                problems.append(f"{rank}: expected asymmetric input embedding {expected_span}")
    if len(rmix) == BACKBONE_LAYERS:
        # Only the uniform binding emits the generic dataflow marker.
        expected = [(label, m) for label, m in expected if label != "widen_p2b_dataflow.py"]
    binding = "tc" if _tc_only(env) else "p2b"
    if rmix and env.get("NNODES", "2") == "2":
        for rank in ("head", "worker"):
            if rank not in logs:
                problems.append(f"{rank}: missing log for {binding} rmix audit")
    expected = expected + per_k
    if all(env.get(k, "") == v for k, v in GATEWAY_GATE.items()):
        # The parallel path falls back on changed artifacts. A strict launch
        # that explicitly requested workers must expose the effective count.
        requested = env.get("DSV41_GATEWAY_TOKEN_WORKERS", "1")
        if requested and requested != "1":
            log = logs.get(GATEWAY_RANK, "")
            found = re.findall(r"dsv41-gateway: parallel tokenizer armed workers=([0-9]+)[ \t]*$", log, re.M)
            if (not requested.isascii() or not requested.isdecimal() or len(found) != 1
                    or not 1 < int(found[0]) <= int(requested) or "parallel tokenizer disabled" in log):
                problems.append(f"{GATEWAY_RANK}: parallel tokenizer did not arm")
        for marker in markers(GATEWAY_SRC)["LOG_ENGAGED"]:
            if marker not in logs.get(GATEWAY_RANK, ""):
                problems.append(f"{GATEWAY_RANK}: missing {marker!r} (gateway/{GATEWAY_SRC.name})")
    for rank, text in logs.items():
        if rank == GATEWAY_RANK:
            continue
        missing = [layer for layer, marker in rmix.items() if marker not in text]
        if missing:
            problems.append(f"{rank}: missing {binding} rmix dispatch or K layout mismatch for layers {_span(missing)}")
        for label, marker in expected:
            if rank == "worker" and label in HEAD_ONLY_PATCHES:
                continue
            if rank == "head" and label in WORKER_ONLY_PATCHES:
                continue
            if marker not in text:
                problems.append(f"{rank}: missing {marker!r} ({label})")
        seen = set()
        for line in text.splitlines():
            if line not in seen and any(m in line for m in disarm):
                seen.add(line)
                problems.append(f"{rank}: {line.strip()[:240]}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("warn", "strict", "off"), default="warn")
    ap.add_argument("--pack-config", default=None, help="served snapshot's config.json (K-aware coverage)")
    ap.add_argument("--coverage-only", action="store_true", help="print pack K coverage problems only; exit 1 if any")
    ap.add_argument("logs", nargs="*", metavar="RANK=LOGFILE")
    args = ap.parse_args(argv)
    if args.mode == "off":
        return 0
    pack = None
    if args.pack_config:
        try:
            pack = json.loads(Path(args.pack_config).read_text())
        except (OSError, ValueError) as exc:
            print(f"WARNING audit pack: cannot read {args.pack_config}: {exc}", file=sys.stderr)
            if args.coverage_only or args.mode == "strict":
                return 1
    if args.coverage_only:
        problems, _ = coverage(pack, os.environ)
        for p in problems:
            print(p)
        return 1 if problems else 0
    if not args.logs:
        ap.error("need RANK=LOGFILE arguments")
    logs = {}
    for item in args.logs:
        rank, _, path = item.partition("=")
        try:
            logs[rank] = Path(path).read_text(errors="replace")
        except OSError as exc:
            logs[rank] = ""
            print(f"WARNING audit {rank}: cannot read {path}: {exc}", file=sys.stderr)
    problems = audit(logs, os.environ, pack)
    for p in problems:
        print(f"WARNING audit {p}", file=sys.stderr)
    if not problems:
        print(f"==> audit ok: every expected patch engaged on {', '.join(logs)}")
    return 1 if problems and args.mode == "strict" else 0


if __name__ == "__main__":
    sys.exit(main())
