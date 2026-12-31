#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import fcntl
import importlib.util
import json
import os
import re
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PINNED_FROM = (
    "vllm/vllm-openai:deepseekv41-flash-0909@"
    "sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58"
)


def _read(rel: str) -> str:
    return (ROOT / rel).read_text()


def _env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("FORCE_UNSAFE_CTX", None)
    env.pop("FORCE_UNSAFE_ENGRAM", None)
    env.pop("FORCE_UNSAFE_QUANT", None)
    env.pop("VALIDATE_ONLY", None)
    env.pop("RESOLVE_SNAPSHOT_ONLY", None)
    # Keep recipe operations away from real gateway names, even in dry runs.
    env["GATEWAY_CONTAINER_NAME"] = "dsv41-ops-test-gateway"
    env.update(extra)
    return env


def _script(rel: str) -> list[str]:
    return [str(ROOT / rel)]


def _run_sh(**extra: str) -> subprocess.CompletedProcess[str]:
    env = _env(**extra)
    env["VALIDATE_ONLY"] = "1"
    return subprocess.run(
        _script("run.sh"),
        check=False,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
    )


def _func_body(src: str, name: str) -> str:
    m = re.search(rf"^{name}\(\) \{{(.*?)^\}}", src, re.M | re.S)
    if m is None:
        raise AssertionError(f"missing function {name}")
    return m.group(1)


def _load_tool(rel: str, name: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HUB_MODEL = "sfxnz/DeepSeek-V4.1-Flash-1214-EXL3"
HUB_REV = "72eafca558ce82ae241ee81e9937a64e843ce26c"
SERVED_NAME = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
IMAGE_TAG = "dsv41-flash-exl3-sm121:e23-1214"
RELEASE_KV_CACHE_MEMORY = "3758096384"  # 3.50 GiB packed KV = 81,555 pages including the null block
HUB_DIRNAME = "models--sfxnz--DeepSeek-V4.1-Flash-1214-EXL3"
HUB_PACK_URL = "https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3"
DEFAULTS_BEGIN = (
    "<!-- BEGIN generated defaults from recipe.yaml - edit recipe.yaml and run kit/render.py -->"
)
DEFAULTS_END = "<!-- END generated defaults -->"


def _recipe() -> dict:
    return yaml.load((ROOT / "recipe.yaml").read_text(), Loader=yaml.BaseLoader)


def _generated_defaults() -> str:
    text = _read("README.md")
    start = text.find(DEFAULTS_BEGIN)
    stop = text.find(DEFAULTS_END)
    if start < 0 or stop < 0 or stop <= start:
        raise AssertionError("README.md is missing generated defaults markers")
    return text[start:stop]


def _defaults_row(setting: str) -> str:
    prefix = f"| {setting} |"
    for line in _generated_defaults().splitlines():
        if line.startswith(prefix):
            return line
    raise AssertionError(f"missing generated defaults row {setting!r}")


def _hub(cache: Path) -> Path:
    return cache / "hub" / HUB_DIRNAME


def _resolve(hf_cache: str, **extra: str) -> subprocess.CompletedProcess[str]:
    env = _env(**extra)
    env.pop("VALIDATE_ONLY", None)
    env["RESOLVE_SNAPSHOT_ONLY"] = "1"
    env["HF_CACHE"] = hf_cache
    env["MODEL"] = extra.get("MODEL", HUB_MODEL)
    env["SNAPSHOT_SHA"] = extra.get("SNAPSHOT_SHA", HUB_REV)
    return subprocess.run(
        _script("run.sh"),
        check=False,
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        env=env,
    )


def _bash_array(name: str) -> list[str]:
    run = _read("run.sh")
    m = re.search(rf"^\s*{name}=\((.*?)^\s*\)", run, re.M | re.S)
    if m is None:
        raise AssertionError(f"run.sh has no {name}=( ... ) array")
    return m.group(1).split()


def _forward_envs() -> dict[str, str]:
    """FORWARD_ENVS in run.sh as {NAME: default}."""
    return dict(item.split("=", 1) for item in _bash_array("FORWARD_ENVS"))


def _worker_config() -> list[str]:
    return _bash_array("worker_config")


def _gateway_envs() -> list[str]:
    """GATEWAY_ENVS in run.sh: the API gateway container's env names."""
    return _bash_array("GATEWAY_ENVS")


# Env names read under docker/patch/ that are deliberately NOT forwarded.
PATCH_ENV_NOT_FORWARDED = {
    "PYTORCH_CUDA_ALLOC_CONF": "set in the model container before importing torch",
    "PYTORCH_ALLOC_CONF": "read only to reject a conflicting allocator alias in the image",
    "VLLM_USE_SPINLOOP_EXT": "head_inproc rejects vLLM's native spinloop when present in the image",
    "DSV41_VL_MODEL_LOCK": "g8_stream_feed patch-installation lock inside the container",
    "DSV41_ASYNC_SCHEDULING": "uma_rank_env unit helper only. run.sh forwards ASYNC_SCHEDULING via argv",
    "DSV41_VL_MODEL_PATH": "g8_stream_feed install-time path override (offline tests), not a serve knob",
    "NCCL_GRAPH_MIXING_SUPPORT": "written by nccl_eager_twin only when its twin is armed; alone it is unsafe here",
    "DSV41_SKIP_SITECUSTOMIZE": "internal escape hatch for subprocesses/tools that must bypass sitecustomize",
}
# Forwarded names nothing under docker/patch/ reads: vLLM, vllm_exl3 or NCCL read them.
FORWARDED_ENGINE_ENVS = {
    "VLLM_EXL3_MOE_KERNEL",
    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
    "VLLM_MAX_STOP_STRINGS",
    "VLLM_USE_BREAKABLE_CUDAGRAPH",
    "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN",
    "MM_ENCODER_TP_MODE",
    "NCCL_MIN_NCHANNELS",
    "NCCL_MAX_NCHANNELS",
    "NCCL_NTHREADS",
    "NCCL_BUFFSIZE",
    "NCCL_LL128_BUFFSIZE",
    "NCCL_PROTO",
    "NCCL_LAUNCH_CACHE",
    "NCCL_CROSS_NIC",
    "NCCL_IB_MERGE_NICS",
    "DSV41_MOE_PREFILL_GU128_SLAB",
    "DSV41_MOE_PREFILL_RV17",
}
_ENV_READ = re.compile(
    r"""(?:environ\.get|getenv|env\.get)\(\s*\\?["']([A-Z][A-Z0-9_]*)\\?["']"""
    r"""|environ\[\s*\\?["']([A-Z][A-Z0-9_]*)"""
    r"""|\\?["']([A-Z][A-Z0-9_]*)\\?["']\s+(?:not\s+)?in\s+[\w.]*environ"""
    r"""|^\w*ENV\w*\s*=\s*["']([A-Z][A-Z0-9_]*)["']""",
    re.M,
)


def _patch_env_reads(subdir: str = "docker/patch") -> set[str]:
    names = set()
    for path in (ROOT / subdir).glob("*.py"):
        for m in _ENV_READ.finditer(path.read_text()):
            names.add(next(g for g in m.groups() if g))
    return names


def _harness():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run_sh_harness as h

    return h.container_env, h.dry_run, h.image_and_args


class EnvForwardingTests(unittest.TestCase):
    """Other packages extend FORWARD_ENVS in run.sh; these keep it honest."""

    def test_edit_replay_requires_an_exact_coordinated_layout(self) -> None:
        flag = "DSV41_PREFIX_EDIT_REPLAY"
        self.assertEqual(_forward_envs()[flag], "0")
        env = {flag: "1", "DSV41_DECODER_REPLAY_ROWS": "4334",
               "PREFIX_CACHE_RETENTION_INTERVAL": "0", "AUDIT": "strict", "WARMUP": "1"}
        self.assertTrue({"WARMUP", "AUDIT"} <= set(_worker_config()))
        for interval in ("0", "256", "4096"):
            res = _run_sh(**{**env, "PREFIX_CACHE_RETENTION_INTERVAL": interval})
            self.assertEqual(res.returncode, 0, res.stderr)
        for key, value in ((flag, "foo"), ("SPEC", "none"), ("TP", "1"), ("NNODES", "1"),
                           ("BLOCK_SIZE", "32"), ("DSV41_KV_PACKED_GROUPS", "0"),
                           ("DSV41_DECODER_REPLAY_ROWS", "2670"), ("DSV41_DECODER_REPLAY_ROWS", "-1"),
                           ("DSV41_PATCH_STRICT", "0"), ("DSV41_PREFIX_END_FALLBACK", "0"),
                           ("DSV41_PREFILL_DSPARK_SLICE", "0"), ("PREFIX_CACHE_RETENTION_INTERVAL", "128"),
                           ("PREFIX_CACHE_RETENTION_INTERVAL", "130"), ("PREFIX_CACHE_RETENTION_INTERVAL", "-1"),
                           ("AUDIT", "warn"), ("WARMUP", "0")):
            with self.subTest(key=key, value=value):
                res = _run_sh(**{**env, key: value})
                self.assertNotEqual(res.returncode, 0, res.stderr)
                self.assertRegex(res.stderr, "edit replay|PREFIX_EDIT_REPLAY")

    def test_dspark_aux_only_requires_the_paired_drafter(self) -> None:
        container_env, dry_run, _ = _harness()
        name = "DSV41_DSPARK_AUX_ONLY"
        self.assertEqual(_forward_envs()[name], "0")
        result = dry_run(**{name: "1"})
        self.assertEqual(result["returncode"], 0, result["stderr"])
        for rank in ("head", "worker"):
            self.assertEqual(container_env(result[rank])[name], "1")
        for bad in ({"SPEC": "none"}, {"TP": "1"}, {"NNODES": "1"},
                    {"DSV41_PATCH_STRICT": "0"}, {name: "2"}):
            invalid = dry_run(**{name: "1", **bad})
            self.assertNotEqual(invalid["returncode"], 0)
            self.assertIn(name, invalid["stderr"])

    def test_optional_prefill_paths_are_off_and_reach_both_ranks(self) -> None:
        container_env, dry_run, _ = _harness()
        keys = ("DSV41_TRANSIENT_LM_UNPACK", "DSV41_CED_CHUNK_WAVEFRONT")
        result = dry_run(**dict.fromkeys(keys, "1"))
        self.assertEqual(result["returncode"], 0, result["stderr"])
        for name in keys:
            self.assertEqual(_forward_envs()[name], "0")
            for rank in ("head", "worker"):
                self.assertEqual(container_env(result[rank])[name], "1")
            self.assertNotEqual(_run_sh(**{name: "2"}).returncode, 0)
        self.assertNotEqual(_run_sh(DSV41_TRANSIENT_LM_UNPACK="1", DSV41_DENSE_MXFP6="0").returncode, 0)
        self.assertNotEqual(_run_sh(DSV41_CED_CHUNK_WAVEFRONT="1", DSV41_DECODER_REPLAY_ROWS="0").returncode, 0)

    def test_packed_1214_cache_checks_one_window_before_start(self) -> None:
        args = dict(MAX_NUM_BATCHED_TOKENS="4096", MAX_MODEL_LEN="500000", ASYNC_SCHEDULING="1")
        needed = (25170 + 1) * 46080
        for pin in (1 << 30, needed - 1):
            result = _run_sh(**args, KV_CACHE_MEMORY=str(pin))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f"at least {needed} bytes", result.stderr)
        self.assertEqual(_run_sh(**args, KV_CACHE_MEMORY=str(needed)).returncode, 0)
        for overrides in ({"MAX_NUM_BATCHED_TOKENS": "2048"}, {"ASYNC_SCHEDULING": "0"},
                          {"IMAGE": "custom"}, {"DSV41_KV_PACKED_GROUPS": "0"}, {"EXTRA_ARGS": "--config test"}):
            proc = _run_sh(**{**args, **overrides}, KV_CACHE_MEMORY=str(1 << 30))
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_ordinary_defaults_and_custom_modes_reach_both_ranks(self) -> None:
        container_env, dry_run, _ = _harness()
        defaults = dict(DSV41_ENGRAM_CG_OVERLAP="0", DSV41_UMA_SOFT_GIB="4",
                        DSV41_MOE_PREFILL_GU128="0", DSV41_MOE_RMIX_FP16_DN="0")
        self.assertEqual(_recipe()["serve"]["env"]["DSV41_ENGRAM_CG_OVERLAP"], "0")
        self.assertEqual(_forward_envs()["DSV41_UMA_SOFT_GIB"], "4")
        for overrides in ({}, dict(DSV41_ENGRAM_CG_OVERLAP="1", DSV41_UMA_SOFT_GIB="4.5"),
                          dict(DSV41_MOE_PREFILL_GU128="1")):
            with self.subTest(overrides=overrides):
                result = dry_run(**overrides)
                self.assertEqual(result["returncode"], 0, result["stderr"])
                for rank in ("head", "worker"):
                    env = container_env(result[rank])
                    for key, value in {**defaults, **overrides}.items():
                        self.assertEqual(env[key], value)
                self.assertEqual("Experimental DSV41_ENGRAM_CG_OVERLAP" in result["stderr"],
                                 "DSV41_ENGRAM_CG_OVERLAP" in overrides)
                self.assertEqual("Experimental mixed-K precision" in result["stderr"],
                                 "DSV41_MOE_PREFILL_GU128" in overrides)

    def test_gu128_modes_match_the_requested_launch(self) -> None:
        container_env, dry_run, _ = _harness()
        name = "DSV41_MOE_PREFILL_GU128"
        self.assertEqual(_forward_envs()[name], "0")
        for value in ("0", "1", "2"):
            result = dry_run(**{name: value})
            self.assertEqual(result["returncode"], 0, result["stderr"])
            for rank in ("head", "worker"):
                self.assertEqual(container_env(result[rank])[name], value)
        invalid = dry_run(**{name: "3"})
        self.assertNotEqual(invalid["returncode"], 0)
        self.assertIn(name, invalid["stderr"])

    def test_prefix_duplicate_recycling_is_opt_in(self) -> None:
        container_env, dry_run, _ = _harness()
        name = "DSV41_PREFIX_RECYCLE_DUPLICATES"
        self.assertEqual(_forward_envs()[name], "0")
        result = dry_run(**{name: "1"})
        self.assertEqual(result["returncode"], 0, result["stderr"])
        for rank in ("head", "worker"):
            self.assertEqual(container_env(result[rank])[name], "1")
        invalid = dry_run(**{name: "9"})
        self.assertNotEqual(invalid["returncode"], 0)
        self.assertIn(name, invalid["stderr"])

    def test_resident_masks_forward_and_conflicts_fail_before_launch(self) -> None:
        container_env, dry_run, _ = _harness()
        mask = ":".join(["f" * 32] * 3)
        result = dry_run(DSV41_DSPARK_RESIDENT=mask)
        self.assertEqual(result["returncode"], 0, result["stderr"])
        for rank in ("head", "worker"):
            self.assertEqual(container_env(result[rank])["DSV41_DSPARK_RESIDENT"], mask)
        for bad in (dict(DSV41_DSPARK_RESIDENT="bad"), dict(DSV41_DSPARK_ROUTE_AUDIT="1"),
                    dict(TP="1"), dict(NNODES="1"), dict(DSV41_PATCH_STRICT="0"),
                    dict(ROLE="worker", HEAD_IP="192.0.2.1"), dict(ORCHESTRATE="0"), dict(ROLE="worker", ORCHESTRATE="0")):
            with self.subTest(env=bad):
                failed = dry_run(**{"DSV41_DSPARK_RESIDENT": mask, **bad})
                self.assertNotEqual(failed["returncode"], 0)
                self.assertIn("DSV41_DSPARK_RESIDENT", failed["stderr"])
                self.assertIsNone(failed["head"])
                self.assertIsNone(failed["worker"])

    @staticmethod
    def _per_expert_snapshot():
        key = f"hf/hub/{HUB_DIRNAME}/snapshots/{HUB_REV}/config.json"
        layout = {"0": {"gu": [3, 4], "d": [2, 4]}}
        q = {"quant_method": "exl3", "expert_bits_per_expert": layout}
        return {"make_snapshot": False, "home_files": {key: json.dumps({"quantization_config": q}).encode()}}

    def test_mixed_k_preflight_required_with_both_options_off(self) -> None:
        container_env, dry_run, _ = _harness()
        snap = self._per_expert_snapshot()
        for key, bad in (("DSV41_MOE_PREFILL_TC", "0"), ("DSV41_MOE_PREFILL_FP8", "0"),
                         ("DSV41_MOE_PREFILL_FP8", "2"), ("DSV41_PATCH_STRICT", "0"),
                         ("DSV41_FAST_LOAD", "0")):
            with self.subTest(key=key, value=bad):
                result = dry_run(**snap, **{key: bad})
                self.assertNotEqual(result["returncode"], 0)
                self.assertIn("Per-expert mixed-K requires", result["stderr"])
                self.assertIsNone(result["head"])
                self.assertIsNone(result["worker"])
        result = dry_run(**snap, DSV41_RMIX_REQUIRED="0", VLLM_EXL3_MOE_KERNEL="auto")
        self.assertEqual(result["returncode"], 0, result["stderr"])
        for rank in ("head", "worker"):
            self.assertEqual(container_env(result[rank])["DSV41_RMIX_REQUIRED"], "1")
        result = dry_run(DSV41_RMIX_REQUIRED="1", DSV41_MOE_PREFILL_TC="0", DSV41_MOE_PREFILL_FP8="0")
        self.assertEqual(result["returncode"], 0, result["stderr"])
        for rank in ("head", "worker"):
            self.assertEqual(container_env(result[rank])["DSV41_RMIX_REQUIRED"], "0")
        result = dry_run(DSV41_MOE_PREFILL_BF16_OUT="0", DSV41_MOE_RMIX_FIXED="1")
        self.assertNotEqual(result["returncode"], 0)
        self.assertIn("require an EXL3 per-expert", result["stderr"])
        self.assertIsNone(result["head"])
        self.assertIsNone(result["worker"])

    def test_mixed_k_generated_graphs_follow_native_dispatch_on_both_ranks(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        snap = self._per_expert_snapshot()
        for opts in (dict(DSV41_P2B_COOP="0"), dict(DSV41_P2B_COOP="1", ENFORCE_EAGER="1"),
                     dict(VLLM_EXL3_MOE_KERNEL="exllamav3")):
            with self.subTest(opts=opts):
                result = dry_run(**snap, **opts, DSV41_PRIORITY_GRAPHS="1", MAX_NUM_SEQS="16")
                self.assertEqual(result["returncode"], 0, result["stderr"])
                for rank in ("head", "worker"):
                    _, args = image_and_args(result[rank])
                    self.assertIn("--enforce-eager", args)
                    self.assertNotIn("--compilation-config", args)
                    self.assertEqual(args[args.index("--max-num-seqs") + 1], "16")
                    self.assertEqual(container_env(result[rank])["DSV41_PRIORITY_GRAPHS"], "0")
        renamed = {"MODEL": "local/copy", "make_snapshot": False,
                   "home_files": {key.replace(HUB_DIRNAME, "models--local--copy"): body
                                  for key, body in snap["home_files"].items()}}
        default = [1, 5, 6, 10, 12, 15, 18, 20, 24]
        custom = '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,8,17]}'
        for opts, sizes in ((dict(**snap, VLLM_EXL3_MOE_KERNEL="auto"), default),
                            (dict(**snap, DSV41_P2B_WIDE="0"), [1, 5, 6]),
                            (dict(**renamed, DSV41_P2B_WIDE="0"), [1, 5, 6]),
                            (dict(**snap, DSV41_P2B_WIDE="0", COMPILATION_CONFIG=custom), [1, 8, 17]),
                            (dict(DSV41_P2B_WIDE="0", DSV41_P2B_COOP="0"), default)):
            with self.subTest(sizes=sizes):
                result = dry_run(**opts)
                self.assertEqual(result["returncode"], 0, result["stderr"])
                for rank in ("head", "worker"):
                    _, args = image_and_args(result[rank])
                    self.assertNotIn("--enforce-eager", args)
                    config = args[args.index("--compilation-config") + 1]
                    self.assertEqual(json.loads(config)["cudagraph_capture_sizes"], sizes)
                    if "COMPILATION_CONFIG" in opts:
                        self.assertEqual(config, custom)

    def test_generated_exl3_plan_can_fall_back_without_losing_scheduler_slots(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        tiers = "1-2:5,3-4:3,5-8:2,9-16:1"
        for levels, wide, priority, schedule, expected in (
            ("8,16", "1", "1", "0", None),
            ("8,16", "1", "0", "0", None),
            ("4,8,16", "0", "1", "0", None),
            ("4,8,16", "0", "0", "0", None),
            ("6", "1", "1", "0", None),
            ("6", "1", "0", "0", [1, 30]),
            ("1,4,8", "0", "1", "0", [1, 5, 6]),
            ("8,16", "1", "1", tiers, [1, 16, 24, 32]),
        ):
            with self.subTest(levels=levels, wide=wide, priority=priority, schedule=schedule):
                result = dry_run(**self._per_expert_snapshot(), MAX_NUM_SEQS="16",
                                 DSV41_P2B_WIDE=wide, DSV41_GRAPH_CONCURRENCY=levels,
                                 DSV41_PRIORITY_GRAPHS=priority, NUM_SPECULATIVE_TOKENS_PER_BATCH=schedule)
                self.assertEqual(result["returncode"], 0, result["stderr"])
                for rank in ("head", "worker"):
                    _, args = image_and_args(result[rank])
                    self.assertEqual(args[args.index("--max-num-seqs") + 1], "16")
                    self.assertEqual(container_env(result[rank])["DSV41_PRIORITY_GRAPHS"],
                                     "0" if expected is None else priority)
                    if expected is None:
                        self.assertIn("--enforce-eager", args)
                        self.assertNotIn("--compilation-config", args)
                    else:
                        self.assertNotIn("--enforce-eager", args)
                        config = args[args.index("--compilation-config") + 1]
                        self.assertEqual(json.loads(config)["cudagraph_capture_sizes"], expected)

    def test_mixed_k_order_and_precision_on_each_rank(self) -> None:
        container_env, dry_run, _ = _harness()
        for fixed, dn in (("1", "0"), ("0", "1"), ("1", "1")):
            result = dry_run(**self._per_expert_snapshot(), DSV41_MOE_PREFILL_BF16_OUT="0",
                             DSV41_MOE_RMIX_FIXED=fixed, DSV41_MOE_RMIX_FP16_DN=dn)
            self.assertEqual(result["returncode"], 0, result["stderr"])
            for rank in ("head", "worker"):
                env = container_env(result[rank])
                self.assertEqual(env["DSV41_MOE_RMIX_FIXED"], fixed)
                self.assertEqual(env["DSV41_MOE_RMIX_FP16_DN"], dn)
        for bad in (dict(DSV41_PATCH_STRICT="0"), dict(DSV41_MOE_RMIX_FIXED="2"),
                    dict(DSV41_MOE_PREFILL_TC="0"),
                    dict(DSV41_MOE_PREFILL_BF16_OUT="1"), dict(DSV41_MOE_PREFILL_FP8="0")):
            env = dict(DSV41_MOE_PREFILL_BF16_OUT="0", DSV41_MOE_RMIX_FIXED="1")
            result = dry_run(**{**env, **bad})
            self.assertNotEqual(result["returncode"], 0)
            self.assertIn("DSV41_MOE_RMIX", result["stderr"])
            self.assertIsNone(result["head"])
            self.assertIsNone(result["worker"])

    def test_every_patch_env_read_is_forwarded(self) -> None:
        reads = _patch_env_reads()
        self.assertIn("DSV41_ENGRAM_WILLNEED", reads)
        self.assertIn("DSV41_ENGRAM_WILLNEED_MIN_ROWS", reads)
        self.assertIn("DSV41_ENGRAM_GATHER_V2_MAX_ROWS", reads)
        self.assertIn("LANGUAGE_MODEL_ONLY", reads)
        self.assertIn("DSV41_LMHEAD_MXFP8", reads)
        missing = sorted(reads - set(_forward_envs()) - set(PATCH_ENV_NOT_FORWARDED))
        self.assertEqual(missing, [], "add these to FORWARD_ENVS in run.sh")

    def test_forwarded_names_are_read_by_something(self) -> None:
        dead = sorted(set(_forward_envs()) - _patch_env_reads() - FORWARDED_ENGINE_ENVS)
        self.assertEqual(dead, [], "nothing reads these; drop them or name the reader")

    def test_engram_snapshot_envs_follow_max_num_seqs_and_verify_width(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        res = dry_run(MAX_NUM_SEQS="16", NUM_SPECULATIVE_TOKENS="5")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertEqual(env["DSV41_ENGRAM_RMAX"], "16", role)
            self.assertEqual(env["DSV41_ENGRAM_PREFETCH_CAP"], "96", role)
            _, args = image_and_args(res[role])
            self.assertEqual(args[args.index("--max-num-seqs") + 1], "16", role)
        res = dry_run(MAX_NUM_SEQS="8", NUM_SPECULATIVE_TOKENS="3")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        env = container_env(res["head"])
        self.assertEqual(env["DSV41_ENGRAM_RMAX"], "8")
        self.assertEqual(env["DSV41_ENGRAM_PREFETCH_CAP"], "32")

    def test_forward_envs_are_unique(self) -> None:
        names = [item.split("=", 1)[0] for item in _bash_array("FORWARD_ENVS")]
        self.assertEqual(len(names), len(set(names)))

    def test_gateway_envs_are_what_the_gateway_reads(self) -> None:
        """GATEWAY_ENVS lists every env gateway/*.py reads, and only those; they reach the gateway alone."""
        reads = _patch_env_reads("gateway")
        self.assertEqual(reads, {"DSV41_GATEWAY_UPSTREAM", "DSV41_GATEWAY_MAX_MODEL_LEN", "DSV41_GATEWAY_STRICT",
                                 "DSV41_GATEWAY_BLOCK_PRIVATE_URLS", "DSV41_GATEWAY_TOKEN_WORKERS"})
        self.assertEqual(sorted(_gateway_envs()), sorted(reads), "GATEWAY_ENVS in run.sh lists what gateway/*.py reads")
        self.assertEqual(reads & set(_forward_envs()), set(), "the vLLM ranks never get the gateway's env")
        container_env, dry_run, _ = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertEqual(set(container_env(res["gateway"])),
                         reads | {"PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "MALLOC_MMAP_THRESHOLD_"})
        for role in ("head", "worker"):
            self.assertEqual(reads & set(container_env(res[role])), set(), role)

    def test_every_recipe_knob_reaches_the_worker(self) -> None:
        # NUM_SPECULATIVE_TOKENS_PER_BATCH: the head turns it into SPEC_CONFIG and COMPILATION_CONFIG.
        head_only = {"WORKER_HOST", "ORCHESTRATE", "NUM_SPECULATIVE_TOKENS_PER_BATCH"}
        # The API gateway's container runs on the head only.
        head_only |= {"API_LOCAL_ONLY", "GATEWAY_CONTAINER_NAME", "GATEWAY_MEMORY", "GATEWAY_WHEEL_URL", "GATEWAY_WHEEL_SHA256"}
        head_only |= set(_gateway_envs())
        reach = set(_worker_config()) | set(_forward_envs())
        missing = sorted(set(_recipe()["serve"]["env"]) - reach - head_only)
        self.assertEqual(missing, [])

    def test_dry_run_head_and_worker_get_the_same_env(self) -> None:
        container_env, dry_run, image_and_args = _harness()

        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        head, worker = container_env(res["head"]), container_env(res["worker"])
        self.assertNotEqual(head.pop("VLLM_HOST_IP"), worker.pop("VLLM_HOST_IP"))
        for env in (head, worker):
            self.assertRegex(env["DSV41_BOOT_RUNTIME_ID"], r"^[0-9a-f]{64}$")
        self.assertNotEqual(head.pop("DSV41_BOOT_RUNTIME_ID"), worker.pop("DSV41_BOOT_RUNTIME_ID"))
        self.assertEqual(head, worker)
        for name, default in _forward_envs().items():
            if default:
                self.assertEqual(head.get(name), default, name)
        self.assertNotIn("HF_TOKEN", head)
        (_, head_args), (_, worker_args) = image_and_args(res["head"]), image_and_args(res["worker"])
        self.assertIn("--headless", worker_args)
        head_tail = list(head_args[head_args.index("--max-model-len") :])
        worker_tail = list(worker_args[worker_args.index("--max-model-len") :])
        # Headless worker sets --mm-processor-cache-gb 0 to reclaim unused processor RAM; all other serve args match.
        self.assertEqual(head_tail[head_tail.index("--mm-processor-cache-gb") + 1], "0.25")
        self.assertEqual(worker_tail[worker_tail.index("--mm-processor-cache-gb") + 1], "0")
        worker_tail[worker_tail.index("--mm-processor-cache-gb") + 1] = "0.25"
        self.assertEqual(head_tail, worker_tail)

    def test_inline_api_opt_in_and_incompatible_combinations(self) -> None:
        container_env, dry_run, _ = _harness()
        self.assertEqual(_forward_envs()["DSV41_API_INPROC"], "1")
        res = dry_run(DSV41_API_INPROC="1", API_GATEWAY="1")
        self.assertEqual(res["returncode"], 0, res["stderr"])
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertEqual(env["DSV41_API_INPROC"], "1")
            self.assertEqual(env["DSV41_HEAD_INPROC"], "1")
            self.assertEqual(env["DSV41_STARTUP_ZYGOTE"], "0")
        self.assertNotIn("DSV41_API_INPROC", container_env(res["gateway"]))
        for conflict in ({"DSV41_HEAD_INPROC": "0"}, {"DSV41_STARTUP_ZYGOTE": "1"}):
            res = dry_run(DSV41_API_INPROC="1", **conflict)
            self.assertEqual(res["returncode"], 2)
            self.assertIn("DSV41_API_INPROC=1 requires", res["stderr"])

    def test_1214_runtime_overrides_reach_both_ranks(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        switches = dict(DSV41_CED_WAVEFRONT="1", DSV41_VISION_STREAM_BLOCKS="1",
                        DSV41_ROPE_RUNTIME="1", DSV41_DSPARK_TIER_FAST="1", DSV41_HEAD_INPROC="1")
        res = dry_run(ASYNC_SCHEDULING="0", MAX_NUM_BATCHED_TOKENS="4096",
                      DSV41_PREFILL_EMPTY_CACHE_TOKENS="8192", **switches)
        self.assertEqual(res["returncode"], 0, res["stderr"])
        for role in ("head", "worker"):
            argv = res[role]
            env = container_env(argv)
            self.assertIn("--no-async-scheduling", image_and_args(argv)[1], role)
            self.assertEqual(argv[argv.index("--oom-score-adj") + 1], "500", role)
            self.assertEqual(env["DSV41_PREFILL_EMPTY_CACHE_TOKENS"], "0", role)
            self.assertEqual({k: env[k] for k in switches}, switches, role)

    def test_manual_worker_needs_the_head_address(self) -> None:
        _, dry_run, _ = _harness()
        result = dry_run(ROLE="worker", HEAD_IP="")
        self.assertNotEqual(result["returncode"], 0)
        self.assertIn("Set HEAD_IP", result["stderr"])
        self.assertIsNone(result["head"])
        self.assertIsNone(result["worker"])

    def test_asymmetric_embedding_requires_paired_tp2(self) -> None:
        container_env, dry_run, _ = _harness()
        self.assertEqual(_forward_envs()["DSV41_ASYM_EMBED"], "0")
        runs = dry_run(DSV41_ASYM_EMBED="1")
        self.assertEqual(runs["returncode"], 0, runs["stderr"])
        for role in ("head", "worker"):
            self.assertEqual(container_env(runs[role])["DSV41_ASYM_EMBED"], "1")
        for conflict in (dict(TP="1"), dict(NNODES="1"), dict(DSV41_PATCH_STRICT="0"),
                         dict(ROLE="worker", HEAD_IP="192.0.2.1"), dict(ORCHESTRATE="0"), dict(DSV41_ASYM_EMBED="yes")):
            with self.subTest(conflict=conflict):
                result = dry_run(**{"DSV41_ASYM_EMBED": "1", **conflict})
                self.assertNotEqual(result["returncode"], 0)
                self.assertIn("DSV41_ASYM_EMBED", result["stderr"])
                self.assertIsNone(result["head"])
                self.assertIsNone(result["worker"])

    def test_patch_strict_is_forwarded_to_both_ranks(self) -> None:
        container_env, dry_run, _ = _harness()
        self.assertEqual(_forward_envs()["DSV41_PATCH_STRICT"], "1")
        res = dry_run()
        for role in ("head", "worker"):
            self.assertEqual(container_env(res[role])["DSV41_PATCH_STRICT"], "1", role)
        res = dry_run(DSV41_PATCH_STRICT="0")
        for role in ("head", "worker"):
            self.assertEqual(container_env(res[role])["DSV41_PATCH_STRICT"], "0", role)

    def test_dry_run_forwards_overrides_and_quoted_values(self) -> None:
        container_env, dry_run, image_and_args = _harness()

        extra = '--override-generation-config {"note":"it\'s"} --enable-prompt-tokens-details'
        with tempfile.TemporaryDirectory() as patch_dir:
            for name in ("sitecustomize.py", "launch_drain.py"):
                (Path(patch_dir) / name).write_text(_read("docker/patch/" + name))
            (Path(patch_dir) / "a file with spaces").write_text("payload")
            res = dry_run(
                DSV41_PATCH_DIR=patch_dir,
                DSV41_ENGRAM_GATHER_V2_MAX_ROWS="256",
                NCCL_NTHREADS="128",
                EXTRA_ARGS=extra,
            )
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn(f"{patch_dir}:/opt/dsv41-patch:ro", res["head"])
        self.assertRegex(" ".join(res["worker"]), r"/patches/[a-f0-9]{64}:/opt/dsv41-patch:ro")
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertEqual(env["DSV41_ENGRAM_GATHER_V2_MAX_ROWS"], "256", role)
            self.assertEqual(env["DSV41_ENGRAM_WILLNEED"], "1", role)  # on since round 34 (s4 E1)
            self.assertEqual(env["DSV41_ENGRAM_WILLNEED_MIN_ROWS"], "512", role)
            self.assertEqual(env["NCCL_NTHREADS"], "128", role)
            _, args = image_and_args(res[role])
            self.assertEqual(
                args[-3:],
                ["--override-generation-config", '{"note":"it\'s"}', "--enable-prompt-tokens-details"],
                role,
            )

    def test_dual_rail_nccl_env_reaches_both_ranks(self) -> None:
        """dual-rail-nccl: rail-matched CROSS_NIC=0 and MERGE_NICS must match on both ranks."""
        container_env, dry_run, _ = _harness()

        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertEqual(env["NCCL_CROSS_NIC"], "0", role)
            self.assertNotIn("NCCL_IB_MERGE_NICS", env, role)
        res = dry_run(HCA="rocep1s0f1,roceP2p1s0f1", NCCL_CROSS_NIC="0", NCCL_IB_MERGE_NICS="0")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertEqual(env["NCCL_IB_HCA"], "rocep1s0f1,roceP2p1s0f1", role)
            self.assertEqual(env["NCCL_CROSS_NIC"], "0", role)
            self.assertEqual(env["NCCL_IB_MERGE_NICS"], "0", role)


def _docker(res: dict, role: str, verb: str) -> list[list[str]]:
    return [c["argv"] for c in res["calls"] if c["tool"] == "docker" and c["role"] == role and c["argv"][:1] == [verb]]


def _call_index(res: dict, pred) -> int:
    for i, c in enumerate(res["calls"]):
        if pred(c):
            return i
    return -1


def _is_run(role: str):
    return lambda c: c["tool"] == "docker" and c["role"] == role and c["argv"][:1] == ["run"]


def _worker_log(res: dict) -> str:
    logs = [text for name, text in res["run_state"].items() if name.startswith("worker-")]
    return logs[0] if len(logs) == 1 else f"expected one worker-*.log, got {sorted(res['run_state'])}"


ENGAGED_LOG = "\n".join(
    [
        "(Worker_TP0 pid=1) dsv41: lm_head mxfp8 enabled (b12x, (64640, 5120))",
        "(Worker_TP0 pid=1) dsv41: engram prefetch v3 armed (ngram=4)",
        "(Worker_TP0 pid=1) [dsv41-drop-page-cache] dropped page cache of 48 shard files",
        "(Worker_TP0 pid=1) [woa-requant] fp8 einsum engaged: (4, 1024, 4096)",
        "(Worker_TP0 pid=1) INFO [breakable_cudagraph.py:290] Breakable CUDA graph enabled",
        "(Worker_TP0 pid=1) dsv41: engram gather v2 self-check bit-exact (r=120)",
        # Round 35 defaults (k3 round-3 kernel bundle)
        "(Worker_TP0 pid=1) dsv41: p2b coop dataflow kernel engaged (DSV41_P2B_COOP=2)",
        "(Worker_TP0 pid=1) dsv41: dense GEMV armed: qkv_a",
        "(Worker_TP0 pid=1) dsv41: mhc det engaged: target: 81 fn packed",
        "(Worker_TP0 pid=1) dsv41: mhc prefill fused self-check bit-exact (T=64)",
        "(Worker_TP0 pid=1) dsv41: engram native stage self-check bit-exact",
        "(Worker_TP0 pid=1) dsv41: engram early hash matches the stock hash",
        "(Worker_TP0 pid=1) dsv41: attention t2r dedup reuse bit-exact",
        "(Worker_TP0 pid=1) dsv41: swa metadata fused self-check bit-exact",
        "(Worker_TP0 pid=1) dsv41: swa metadata batched self-check bit-exact (groups 43, decode tokens 4, valid tokens False)",
        "(Worker_TP0 pid=1) dsv41: moe prep fused self-check bit-exact",
        "(Worker_TP0 pid=1) dsv41: candidate mask bounded self-check bit-exact",
        "(Worker_TP0 pid=1) dsv41: indexer weights_proj GEMV self-check bit-exact",
        # widen_p2b_kbits.py plugin line, one per routed-expert layer (the stub pack is K 2/2)
        "(Worker_TP0 pid=1) dsv41: exl3 routed experts K_gu/K_d=2/2 layer 0 (bits)",
        # Require the packed gather, prompt logits release and loaded capture guard.
        "dsv41: packed indexer gather armed, prefill logits release armed, loaded capture guard verified (gather rewritten, logits rewritten)",
        # 1214 chat-encoder parity (sitecustomize, every process)
        "dsv41: chat encoder 1214 parity engaged (encoding rewritten, tokenizer rewritten)",
        # api-parity 16-bit grayscale images, DSV41_IMAGE_16BIT_GRAY=1 (sitecustomize, every process)
        "dsv41: image 16-bit gray engaged (image.py rewritten, mm_preprocess.py rewritten)",
        # PR #60996 packed KV groups and the lazy indexer table (sitecustomize, every process)
        "dsv41: kv packed groups engaged (kv_cache_utils rewritten)",
        "dsv41: indexer expanded block table lazy engaged (indexer rewritten)",
        # perf2 prefill-moe: tensor-core routed-MoE prefill kernel, DSV41_MOE_PREFILL_TC=1 (each worker)
        "(Worker_TP0 pid=1) dsv41: moe prefill tc self-check ok (synthetic 256 rows vs stock: max_rel 0.000474, "
        "rms_rel 0.000825; K_gu/K_d 2/2; min rows 9, verify 2)",
        # perf2 engram-io: Engram prefill read-ahead, DSV41_ENGRAM_PREFILL_AHEAD=1 (each worker)
        "(Worker_TP0 pid=1) dsv41: engram prefill ahead armed (2 tables, read-ahead 8192 tokens = 96.0 MiB pinned "
        "at first use, threads=8, cpus=any, verify=4, dontneed=1, above 64 tokens)",
        # decoder replay, DSV41_DECODER_REPLAY_ROWS=2670 (every worker's model state)
        "(Worker_TP0 pid=1) dsv41: decoder replay armed (W=2670 exact (exact from 2414), cut=20)",
        # perf2 prefill-mem: empty-cache hold and the shared vllm_exl3 fat scratch (every process)
        "[dsv41-prefill-empty-cache] armed (threshold 8192 tokens, release when MemAvailable < 4.0 GiB; "
        "hold mid-prefill, release there below 3.0 GiB or on 150 MiB of pool growth the step peaks do not explain)",
        "dsv41: fat scratch shared engaged (one scratch set of 2048 rows for every row bucket and K)",
        # prefix-end fallback, DSV41_PREFIX_END_FALLBACK=1 (every process)
        "(EngineCore pid=1) dsv41: prefix-end fallback armed (SWA prefix-cache tails at b and b-128 for every reachable boundary b)",
        # prefix reply retention, DSV41_PREFIX_REPLY_RETAIN=1 (every process)
        "(EngineCore pid=1) dsv41: prefix reply retain armed (SWA blocks at or past the prompt end are cached as they fill)",
        # perf2 prefill-mem round 2: prefill transient cuts (model.py rewrite in every process; runtime patches)
        "dsv41: model loop release engaged (model.py rewritten)",
        "dsv41: attention out defer engaged (o_padded after the indexer above 64 eager rows)",
        "dsv41: engram post engaged (in place on, wkv rows full, above 64 eager rows, self-check 2 calls)",
        # perf2 dspark-adaptive: DSV41_DSPARK_ADAPTIVE=1 at k=5, the per-batch tiers' largest k (each worker)
        "(Worker_TP0 pid=1) dsv41: dspark adaptive verify armed (tau=0.15 verify_max=5 k=5, masking; "
        "masked rows reuse their anchor's experts in 40 MoE layers)",
        # perf2 decode levers: round-35 KP add-ons on since perf2 (every process / each worker)
        "dsv41: pm qos engaged: /dev/cpu_dma_latency <= 20 us, held by pid 1",
        "(Worker_TP0 pid=1) dsv41: engram wkv column-parallel self-check bit-exact (language_model.model.layers.1.engram.wkv: "
        "12800 of 25600 rows per rank, M 1/4/8/64)",
        "(Worker_TP0 pid=1) dsv41: mhc det overlap engaged: target: layer_input right after the post; prenorm GEMM + "
        "sinkhorn forked under the next all-reduce; split path bitwise equal to stock (fork and in place, T 1/4/16/24)",
        # perf2 c4-sched: DSV41_SCHED_PREFILL_CAP=2048, DSV41_SCHED_DECODE_STEPS=1 (sitecustomize, every process)
        "dsv41: sched prefill cap armed (cap 2048 tokens per prefilling request while the scheduler holds > 1 request; "
        "1 decode-only step(s) after each step that carried prefill while a request decodes)",
        # perf5 defaults: split NCCL graph/eager communicators + Blackwell MXFP4 DSpark MoE GEMV
        "(Worker_TP0 pid=1) dsv41: nccl eager twin engaged (graph maxCTAs=4)",
        "(Worker_TP0 pid=1) dsv41: dspark mxfp4 moe gemv armed (verify=1)",
        # perf7 Wave 1/2 startup + UMA + decode defaults
        "(Worker_TP0 pid=1) dsv41: fast weight load armed (O(1) dispatch, async mcg/copy, lazy inners + strided ptrs)",
        "dsv41: boot self-test cache: miss (full self-tests armed) sig=0123456789abcdef",
        "(Worker_TP0 pid=1) dsv41: dspark block2 worker armed (tau_b1=0.80, tau_b2_tok=0.00)",
        "(Worker_TP0 pid=1) dsv41: vision lazy-both: rank 0 stubbed Vision+Aligner",
        "(Worker_TP0 pid=1) dsv41: engram cg overlap armed (tables=2, cap=32 tokens, row_bytes=6144)",
        "(Worker pid=1) dsv41: dspark per-batch draft armed (filter-only, uniform k=5, max_num_reqs=128)",
    ]
)
# The API gateway container's startup (gateway/dsv41_gateway.py LOG_ENGAGED, then uvicorn).
GATEWAY_LOG = (
    "dsv41-gateway: engaged deepseek-recipe 0.2.0 upstream=http://127.0.0.1:8001 model=deepseek-ai/DeepSeek-V4.1-Flash-1214\n"
    "INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)"
)


class OrchestrationTests(unittest.TestCase):
    """run.sh two-node flow with docker/ssh stubbed (tests/run_sh_harness.py)."""

    def test_missing_or_invalid_worker_refuses_before_ssh_or_launch(self) -> None:
        _, dry_run, _ = _harness()
        for host in ("", "-bad", "two hosts", "bad\nvalue"):
            with self.subTest(host=host):
                result = dry_run(WORKER_HOST=host)
                self.assertNotEqual(result["returncode"], 0)
                self.assertIn("Set WORKER_HOST", result["stderr"])
                self.assertIsNone(result["head"])
                self.assertIsNone(result["worker"])
                self.assertFalse(any(x["tool"] == "ssh" for x in result["calls"]))

    def test_fabric_ipv4_inferred_and_forwarded(self) -> None:
        container_env, dry_run, _ = _harness()
        for opts, head, worker in (({}, "192.0.2.1", "192.0.2.2"),
                                   (dict(HEAD_IP="192.0.2.9", STUB_NO_HEAD_IP="1", STUB_NO_ROUTE="1"),
                                    "192.0.2.9", "192.0.2.3")):
            with self.subTest(options=opts):
                result = dry_run(**opts)
                self.assertEqual(result["returncode"], 0, result["stderr"])
                for key, local in (("head", head), ("worker", worker)):
                    args = result[key]
                    self.assertEqual(container_env(args)["VLLM_HOST_IP"], local)
                    self.assertEqual(args[args.index("--master-addr") + 1], head)

    def test_fabric_preflight_refuses_missing_or_duplicate_addresses(self) -> None:
        _, dry_run, _ = _harness()
        for opts in (dict(STUB_NO_HEAD_IP="1"),
                     dict(STUB_NO_WORKER_IP="1", STUB_NO_ROUTE="1"),
                     dict(STUB_WORKER_IP="192.0.2.1")):
            with self.subTest(options=opts):
                result = dry_run(**opts)
                self.assertNotEqual(result["returncode"], 0)
                self.assertIn("HEAD_IP", result["stderr"])
                self.assertIsNone(result["head"])
                self.assertIsNone(result["worker"])

    def test_preflight_both_nodes_before_any_container(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        preflight = _call_index(res, lambda c: c["tool"] == "ssh" and "PREFLIGHT_ONLY=1" in " ".join(c["argv"]))
        head_image = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == "head" and c["argv"][:2] == ["image", "inspect"])
        worker_run, head_run = _call_index(res, _is_run("worker")), _call_index(res, _is_run("head"))
        self.assertTrue(0 <= head_image < preflight < worker_run < head_run, (head_image, preflight, worker_run, head_run))
        self.assertEqual(_docker(res, "worker", "rm"), [], "a good boot must not remove the worker")
        self.assertEqual(res["run_state"].get("worker_host", "").strip(), "dryrun-no-such-host")
        self.assertNotIn("sleep 25", _read("run.sh"))
        self.assertIn("connecting to", res["stdout"])
        launch_id = res["run_state"]["launch_id"].strip()
        self.assertRegex(launch_id, r"^[a-f0-9-]{36}$")
        for role in ("head", "worker", "gateway"):
            argv = res[role]
            self.assertEqual(argv[argv.index("--label") + 1], "dsv41.recipe.launch=" + launch_id)
        self.assertFalse(any(c["tool"] == "sudo" for c in res["calls"]))

    def test_name_collisions_after_preflight_never_stop_or_read_another_launch(self) -> None:
        _, dry_run, _ = _harness()
        for role in ("worker", "head", "gateway"):
            with self.subTest(role=role):
                res = dry_run(STUB_COLLISION=role)
                self.assertEqual(res["returncode"], 125, res["stderr"])
                node = "head" if role == "gateway" else role
                name = res["env"]["GATEWAY_CONTAINER_NAME" if role == "gateway" else "CONTAINER_NAME"]
                for verb in ("stop", "rm", "logs"):
                    for argv in _docker(res, node, verb):
                        self.assertNotEqual(argv[-1], f"{node}-{name}-id")
                if role != "worker":
                    self.assertEqual(_docker(res, "worker", "rm"), [["rm", "worker-dsv41-dryrun-harness-id"]])
                if role == "gateway":
                    self.assertEqual(_docker(res, "head", "rm"), [["rm", "head-dsv41-dryrun-harness-id"]])

    def test_preexisting_rank_refused_before_worker_patch_copy(self) -> None:
        _, dry_run, _ = _harness()
        import run_sh_harness as h

        for node in ("worker", "head"):
            with self.subTest(node=node):
                res = dry_run(running={node: [h.CONTAINER]})
                self.assertEqual(res["returncode"], 1, res["stderr"])
                self.assertIn("already exists", res["stderr"])
                self.assertFalse(any("publish_worker_patch" in " ".join(c["argv"]) for c in res["calls"]
                                     if c["tool"] == "ssh"))
                self.assertFalse(any(c["tool"] == "docker" and c["argv"][0] in {"run", "stop", "rm"}
                                     for c in res["calls"]))

    def test_manual_head_failure_drains_locally(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(ORCHESTRATE="0", API_GATEWAY="0", STUB_HEAD_EXITS="1", STUB_CURL_FAIL="1")
        self.assertEqual(res["returncode"], 1, res["stderr"])
        self.assertEqual(_docker(res, "head", "rm"), [["rm", "head-dsv41-dryrun-harness-id"]])
        self.assertFalse(any(c["tool"] == "ssh" for c in res["calls"]))

    def test_worker_preflight_failure_starts_nothing(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(STUB_WORKER_NO_IMAGE="1")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("Preflight failed on dryrun-no-such-host", res["stderr"])
        self.assertIsNone(res["head"])
        self.assertIsNone(res["worker"])

    def test_head_preflight_failure_starts_nothing(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(make_snapshot=False, SKIP_DOWNLOAD="1")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("Pinned snapshot missing", res["stderr"])
        self.assertIsNone(res["head"])
        self.assertIsNone(res["worker"])
        self.assertEqual(res["scp"], [])

    def test_unknown_worker_status_requires_confirmation_before_head_launch(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(STUB_WORKER_PS_ERRORS="1")
        self.assertEqual(res["returncode"], 0, res["stderr"])
        self.assertIn("Worker status unknown", res["stderr"])
        head_run = _call_index(res, _is_run("head"))
        probes = [c for c in res["calls"][:head_run] if c["tool"] == "docker"
                  and c["role"] == "worker" and "--filter" in c["argv"]]
        self.assertEqual(len(probes), 2)
        res = dry_run(STUB_WORKER_PS_ERRORS="2", WAIT_WORKER_MARK="1")
        self.assertEqual(res["returncode"], 1, res["stderr"])
        self.assertIn("Could not verify the worker", res["stderr"])
        self.assertIsNone(res["head"])
        self.assertIsNone(res["gateway"])
        self.assertEqual(_docker(res, "worker", "rm"), [["rm", "worker-dsv41-dryrun-harness-id"]])
        self.assertEqual(_docker(res, "head", "rm"), [])

    def test_worker_exit_before_launch_saves_logs_and_removes_it(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(STUB_WORKER_PS_OK="0", STUB_LOGS_WORKER="CUDA out of memory on rank 1")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIsNotNone(res["worker"])
        self.assertIsNone(res["head"], "head must not start after the worker died")
        self.assertIn("CUDA out of memory on rank 1", _worker_log(res))
        self.assertIn("CUDA out of memory on rank 1", res["stderr"])
        self.assertEqual(_docker(res, "worker", "rm"), [["rm", "worker-dsv41-dryrun-harness-id"]])
        self.assertEqual(_docker(res, "head", "rm"), [], "no head was started, none is removed")

    def test_worker_death_during_wait_ready_fails_fast(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(
            STUB_WORKER_PS_OK="1",
            STUB_CURL_FAIL="1",
            STUB_LOGS_WORKER="Launching vLLM headless multiproc executor\nworker died: NCCL error",
            STUB_LOGS_HEAD="head waiting on the rendezvous",
        )
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIsNotNone(res["head"])
        self.assertIn("is not running", res["stderr"])
        self.assertIn("NCCL error", _worker_log(res))
        self.assertNotIn("Timed out", res["stderr"], "worker death must not wait out the 1 h ready loop")
        # The loaded head rank goes too, after its logs are saved.
        head_logs = [text for name, text in res["run_state"].items() if name.startswith("head-")]
        self.assertEqual(head_logs, ["head waiting on the rendezvous\n"])
        head_id = "head-dsv41-dryrun-harness-id"
        logs = _call_index(res, lambda c: c["tool"] == "docker" and c["argv"] == ["logs", head_id])
        gateway = _call_index(res, lambda c: c["tool"] == "docker" and c["argv"] == ["rm", "head-dsv41-dryrun-gateway-id"])
        rm = _call_index(res, lambda c: c["tool"] == "docker" and c["argv"] == ["rm", head_id])
        self.assertTrue(0 <= logs < gateway < rm, (logs, gateway, rm))

    def test_another_api_cannot_impersonate_a_dead_rank(self) -> None:
        _, dry_run, _ = _harness()
        for opts in ({"STUB_HEAD_EXITS": "1"}, {"STUB_WORKER_PS_OK": "1"}):
            with self.subTest(opts=opts):
                res = dry_run(**opts)
                self.assertEqual(res["returncode"], 1, res["stderr"])
                self.assertIn("Could not verify", res["stderr"])
                self.assertNotIn("Ready ->", res["stdout"])
                self.assertIn(["rm", "worker-dsv41-dryrun-harness-id"], _docker(res, "worker", "rm"))
                self.assertIn(["rm", "head-dsv41-dryrun-harness-id"], _docker(res, "head", "rm"))

    def test_head_failure_trap_saves_worker_logs_then_removes_worker(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(
            STUB_CURL_FAIL="1",
            STUB_HEAD_EXITS="1",
            STUB_LOGS_WORKER="Launching vLLM headless multiproc executor\nworker stack trace",
        )
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("Container exited early", res["stderr"])
        self.assertIn("worker stack trace", _worker_log(res))
        logs = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == "worker" and c["argv"][:1] == ["logs"] and len(c["argv"]) == 2)
        rm = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == "worker" and c["argv"][:1] == ["rm"])
        self.assertTrue(0 <= logs < rm, (logs, rm))

    def test_container_gets_no_hub_token_and_runs_offline(self) -> None:
        container_env, dry_run, _ = _harness()
        res = dry_run(HF_TOKEN="hf_dummy_not_a_token")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            env = container_env(res[role])
            self.assertNotIn("HF_TOKEN", env, role)
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", env, role)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1", role)
            self.assertNotIn("hf_dummy_not_a_token", " ".join(res[role]), role)
        # The gateway mounts the HF hub only: the cache's token file stays out of it.
        self.assertNotIn("hf_dummy_not_a_token", " ".join(res["gateway"]))
        self.assertNotIn("HF_TOKEN", container_env(res["gateway"]))
        mounts = [v for f, v in zip(res["gateway"], res["gateway"][1:]) if f == "-v"]
        self.assertIn(f"{res['env']['HF_CACHE']}/hub:/cache/huggingface/hub:ro", mounts)
        self.assertFalse(any(m.startswith(f"{res['env']['HF_CACHE']}:") for m in mounts), mounts)
        self.assertNotIn("token_env", _read("run.sh"))

    def test_worker_script_is_streamed_and_patches_are_content_addressed(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stderr"])
        self.assertEqual(res["scp"], [])
        ssh_cmds = [c["argv"][-1] for c in res["calls"] if c["tool"] == "ssh"]
        self.assertFalse(any("rm -rf" in cmd or "/tmp/dsv41-exl3-run.sh" in cmd for cmd in ssh_cmds))
        starts = [c for c in ssh_cmds if c.startswith("ROLE=worker ") and c.endswith("bash -s")]
        self.assertEqual(len(starts), 2)
        self.assertIn("PREFLIGHT_ONLY=1", starts[0])
        self.assertIn("SKIP_LOCAL_PREFLIGHT=1", starts[1])
        patch = re.search(r"DSV41_PATCH_DIR=\$HOME/(\.cache/dsv41-1214/patches/([a-f0-9]{64})) ", starts[1])
        self.assertIsNotNone(patch)
        self.assertIn("DSV41_PATCH_SHA=" + patch[2], starts[0])
        self.assertIn(f"{res['env']['HOME']}/{patch[1]}:/opt/dsv41-patch:ro", res["worker"])

    def test_corrupt_worker_patch_tree_fails_before_docker_run(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(STUB_PATCH_CORRUPT="1")
        self.assertNotEqual(res["returncode"], 0)
        self.assertIn("Worker patch tree failed content verification", res["stderr"])
        self.assertEqual((res["head"], res["worker"], res["gateway"]), (None, None, None))

    def test_reuse_requires_the_actual_cached_bytes(self) -> None:
        _, dry_run, _ = _harness()
        with tempfile.TemporaryDirectory() as patch_dir:
            names = ("sitecustomize.py", "launch_drain.py")
            for name in names:
                (Path(patch_dir) / name).write_text(_read("docker/patch/" + name))
            first = dry_run(DSV41_PATCH_DIR=patch_dir)
            self.assertEqual(first["returncode"], 0, first["stderr"])
            dest = re.search(r"(\.cache/dsv41-1214/patches/[a-f0-9]{64}):/opt/dsv41-patch", " ".join(first["worker"]))
            self.assertIsNotNone(dest)
            cached = {f"{dest[1]}/{name}": (Path(patch_dir) / name).read_bytes() for name in names}
            ok = dry_run(DSV41_PATCH_DIR=patch_dir, home_files=cached)
            self.assertEqual(ok["returncode"], 0, ok["stderr"])
            self.assertIn("Reusing worker patch tree", ok["stdout"])
            self.assertFalse(any("publish_worker_patch" in " ".join(c["argv"]) for c in ok["calls"]
                                 if c["tool"] == "ssh"))
            cached[f"{dest[1]}/sitecustomize.py"] = b"changed"
            bad = dry_run(DSV41_PATCH_DIR=patch_dir, home_files=cached)
            self.assertNotEqual(bad["returncode"], 0)
            self.assertIn("Worker patch tree failed content verification", bad["stderr"])
            self.assertEqual((bad["worker"], bad["head"]), (None, None))

    def test_runtime_id_captures_requested_verify_counts_and_geometry(self) -> None:
        container_env, dry_run, _ = _harness()

        def key(**opts):
            res = dry_run(ORCHESTRATE="0", API_GATEWAY="0", **opts)
            self.assertEqual(res["returncode"], 0, res["stderr"])
            return container_env(res["head"])["DSV41_BOOT_RUNTIME_ID"]

        default = key()
        self.assertEqual(default, key(), "fresh launch IDs and temporary paths must not poison cache reuse")
        for override in ({"DSV41_MOE_PREP_VERIFY": "0"}, {"ASYNC_SCHEDULING": "0"},
                         {"KV_CACHE_MEMORY": "2147483648"}, {"EXTRA_ARGS": "--seed 77"}):
            with self.subTest(override=override):
                self.assertNotEqual(default, key(**override))

    def test_head_only_load_tracking_and_read_only_admission_file(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stderr"])
        marker = "admission-" + res["run_state"]["launch_id"].strip()
        self.assertEqual(res["run_state"][marker], "")
        self.assertIn("--enable-server-load-tracking", res["head"])
        self.assertIn("launch_drain.DrainGate", res["head"])
        mounts = [x for x in res["head"] if x.endswith(":/run/dsv41-admission:ro")]
        self.assertEqual(len(mounts), 1)
        self.assertIn(marker, mounts[0])
        for role in ("worker", "gateway"):
            self.assertNotIn("--enable-server-load-tracking", res[role])
            self.assertNotIn("launch_drain.DrainGate", res[role])
            self.assertNotIn(mounts[0], res[role])

    def test_refuse_busy_port_points_at_stop_sh(self) -> None:
        self.assertIn("./stop.sh", _func_body(_read("run.sh"), "refuse_busy_port"))

    def test_run_state_follows_the_script_not_cwd(self) -> None:
        self.assertIn('RUN_STATE="$SCRIPT_DIR/.run-state"', _read("run.sh"))
        self.assertNotIn("${PWD}", _read("run.sh"))
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "repo" / ".run-state").mkdir(parents=True)
            (tmp / "repo" / ".run-state" / "worker_host").write_text("state-host-xyz\n")
            stop = tmp / "repo" / "stop.sh"
            stop.write_text(_read("stop.sh"))
            stop.chmod(0o755)
            bindir = tmp / "bin"
            bindir.mkdir()
            for name, body in {"docker": "#!/bin/sh\nexit 0\n", "ssh": "#!/bin/sh\nexit 255\n", "hostname": "#!/bin/sh\necho head.invalid\n"}.items():
                (bindir / name).write_text(body)
                (bindir / name).chmod(0o755)
            env = _env(PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}", ORCHESTRATE="auto", CONTAINER_NAME="dsv41-ops-test-none")
            env.pop("WORKER_HOST", None)
            proc = subprocess.run([str(stop)], cwd=str(tmp), env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("state-host-xyz", proc.stderr)

    def test_validate_only_rejects_unknown_audit_mode(self) -> None:
        proc = _run_sh(AUDIT="loud")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("AUDIT=loud", proc.stderr)
        for mode in ("warn", "strict", "off"):
            self.assertEqual(_run_sh(AUDIT=mode).returncode, 0, mode)

    def test_failed_audit_never_skips_the_live_worker_fence(self) -> None:
        _, dry_run, _ = _harness()
        result = dry_run(AUDIT="strict", STUB_REJECT_WORKER_BARRIER="1")
        self.assertEqual(result["returncode"], 1)
        self.assertIn("AUDIT=strict", result["stderr"])
        self.assertIn("Worker synchronization unconfirmed", result["stderr"])
        self.assertIn("Graceful cleanup incomplete", result["stderr"])
        for verb in ("stop", "rm"):
            self.assertEqual(_docker(result, "worker", verb), [])
            local = _docker(result, "head", verb)
            self.assertEqual(len(local), 1)
            self.assertIn("gateway", local[0][-1])

    def test_post_ready_audit_warn_strict_and_clean(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(AUDIT="warn", STUB_LOGS_HEAD="dsv41: lm_head mxfp8 self-disarmed (no key)")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn("WARNING audit head: missing", res["stderr"])
        self.assertIn("WARNING audit head: dsv41: lm_head mxfp8 self-disarmed", res["stderr"])
        self.assertIn("WARNING audit worker: missing", res["stderr"])
        self.assertEqual(_docker(res, "worker", "rm"), [], "an audit warning must not tear down the serve")
        res = dry_run(AUDIT="strict")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("AUDIT=strict", res["stderr"])
        self.assertIn("Draining the failed launch", res["stderr"])
        for rank in ("head", "worker"):
            self.assertTrue(_docker(res, rank, "stop"), rank)
            self.assertTrue(_docker(res, rank, "rm"), rank)
        barrier = _call_index(res, lambda c: c["tool"] == "curl" and "--header" in c["argv"])
        self.assertGreaterEqual(barrier, 0)
        for rank in ("head", "worker"):
            stopped = _call_index(res, lambda c: c["tool"] == "docker" and c["role"] == rank
                                  and c["argv"][:1] == ["stop"] and "gateway" not in c["argv"][-1])
            self.assertGreater(stopped, barrier)
        clean = dict(
            AUDIT="strict",
            STUB_LOGS_HEAD=(
                ENGAGED_LOG
                + "\ndsv41: fast kv planner armed (memoized per-spec & split-plan memory search)"
                + "\ndsv41: router gemv self-check cuda ok"
                + "\ndsv41: head in-process worker engaged pid=1 rank=0"
                + "\ndsv41: rank-zero local SHM event wakeups engaged"
                + "\ndsv41: API in-process EngineCore engaged pid=1"
            ),
            STUB_LOGS_WORKER=(
                ENGAGED_LOG
                + "\nLaunching vLLM headless multiproc executor"
                + "\ndsv41: router gemv self-check cuda ok"
                + "\ndsv41: headless in-process worker: armed in pid=1 rank=1 (no child spawn, reclaims ~1.12 GiB PSS)"
            ),
        )
        res = dry_run(**clean, STUB_LOGS_GATEWAY=GATEWAY_LOG)
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn("audit ok", res["stdout"])
        self.assertTrue(any(n.startswith("audit-head-") for n in res["run_state"]))
        self.assertTrue(any(n.startswith("audit-worker-") for n in res["run_state"]))
        self.assertEqual([t for n, t in res["run_state"].items() if n.startswith("audit-gateway-")], [GATEWAY_LOG + "\n"])
        # API_GATEWAY=1: strict needs the gateway's startup line in the gateway's own log.
        res = dry_run(**clean, STUB_LOGS_GATEWAY="INFO:     Uvicorn running on http://0.0.0.0:8000")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("WARNING audit gateway: missing 'dsv41-gateway: engaged deepseek-recipe'", res["stderr"])
        res = dry_run(**clean, API_GATEWAY="0")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertFalse(any(n.startswith("audit-gateway-") for n in res["run_state"]))

    def test_strict_warmup_failure_drains_before_returning(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(AUDIT="strict", WARMUP="1")
        self.assertNotEqual(res["returncode"], 0)
        self.assertIn("Strict warmup failed. Draining this launch.", res["stderr"])
        for rank in ("head", "worker"):
            self.assertTrue(_docker(res, rank, "stop"), rank)
            self.assertTrue(_docker(res, rank, "rm"), rank)

    def test_warmup_failure_warns_but_keeps_the_serve(self) -> None:
        _, dry_run, _ = _harness()
        res = dry_run(WARMUP="1")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn("Warmup:", res["stdout"])
        self.assertIn("WARNING: warmup failed", res["stderr"])


GATEWAY_WHEEL = "deepseek_recipe-0.2.0-cp310-abi3-manylinux_2_28_aarch64.whl"
GATEWAY_WHEEL_SHA256 = "7c31fa6ed6ff8319670fa6efdf682e724f4e78f76218f6d08dfc4c0d6f47a071"
GATEWAY_SITE = "deepseek_recipe-0.2.0"  # under ~/.cache/dsv41-gateway/


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fake_wheel() -> tuple[bytes, str]:
    """A wheel-shaped zip and its sha256: the provisioning tests never fetch the real wheel."""
    import hashlib
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("deepseek_recipe/__init__.py", "__version__ = '0.2.0'\n")
        z.writestr("deepseek_recipe-0.2.0.dist-info/METADATA", "Name: deepseek-recipe\nVersion: 0.2.0\n")
    return buf.getvalue(), hashlib.sha256(buf.getvalue()).hexdigest()


def _is_gateway_run(res: dict):
    name = res["env"]["GATEWAY_CONTAINER_NAME"]
    return lambda c: c["tool"] == "docker" and c["argv"][:1] == ["run"] and name in c["argv"]


class ApiGatewayTests(unittest.TestCase):
    """API_GATEWAY=1 (default): the DeepSeek API gateway on PORT, in front of vLLM on 127.0.0.1:VLLM_PORT."""

    def test_wheel_pin_and_defaults_are_one_value_in_recipe_and_scripts(self) -> None:
        recipe, env = _recipe(), _recipe()["serve"]["env"]
        url, sha = recipe["gateway"]["wheel_url"], recipe["gateway"]["wheel_sha256"]
        self.assertEqual((env["GATEWAY_WHEEL_URL"], env["GATEWAY_WHEEL_SHA256"]), (url, sha))
        self.assertTrue(url.startswith("https://files.pythonhosted.org/packages/"), url)
        self.assertEqual(url.rsplit("/", 1)[1], GATEWAY_WHEEL)
        self.assertEqual(sha, GATEWAY_WHEEL_SHA256)
        run = _read("run.sh")
        self.assertIn(f'GATEWAY_WHEEL_URL="${{GATEWAY_WHEEL_URL:-{url}}}"', run)
        self.assertIn(f'GATEWAY_WHEEL_SHA256="${{GATEWAY_WHEEL_SHA256:-{sha}}}"', run)
        self.assertEqual([env[k] for k in ("API_GATEWAY", "PORT", "VLLM_PORT", "GATEWAY_CONTAINER_NAME", "GATEWAY_MEMORY")],
                         ["1", "8000", "8001", "dsv41-api-gateway", "3g"])
        self.assertEqual((env["DSV41_GATEWAY_STRICT"], env["DSV41_GATEWAY_BLOCK_PRIVATE_URLS"]), ("0", "0"))
        self.assertIn(f'GATEWAY_CONTAINER_NAME="${{GATEWAY_CONTAINER_NAME:-{env["GATEWAY_CONTAINER_NAME"]}}}"',
                      _read("stop.sh"))
        self.assertIn("(`API_GATEWAY=1`)", _defaults_row("API gateway"))

    def test_gateway_container_command(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        env = res["env"]
        repo = Path(env["STUB_RUN_SH"]).parent
        self.assertEqual(res["gateway"], [
            "run", "-d", "--name", env["GATEWAY_CONTAINER_NAME"],
            "--label", "dsv41.recipe.launch=" + res["run_state"]["launch_id"].strip(),
            "--restart", "on-failure:3", "--network", "host",
            "--memory", "3g", "--cpus", "4",
            "-v", "/dev/null:/usr/lib/python3.12/sitecustomize.py:ro",
            "-v", f"{env['HOME']}/.cache/dsv41-gateway/{GATEWAY_SITE}:/opt/dsr:ro",
            "-v", f"{repo}/gateway:/opt/dsv41-gateway:ro",
            "-v", f"{env['HF_CACHE']}/hub:/cache/huggingface/hub:ro",
            "-e", "PYTHONPATH=/opt/dsr", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "MALLOC_MMAP_THRESHOLD_=131072",
            "-e", f"DSV41_GATEWAY_UPSTREAM=http://127.0.0.1:{env['VLLM_PORT']}",
            "-e", "DSV41_GATEWAY_MAX_MODEL_LEN=500000",
            "-e", "DSV41_GATEWAY_STRICT=0", "-e", "DSV41_GATEWAY_BLOCK_PRIVATE_URLS=0",
            "-e", "DSV41_GATEWAY_TOKEN_WORKERS=1",
            "--entrypoint", "python3", IMAGE_TAG, "/opt/dsv41-gateway/dsv41_gateway.py",
            "--host", "0.0.0.0", "--port", env["PORT"],
            "--tokenizer", f"/cache/huggingface/hub/{HUB_DIRNAME}/snapshots/{HUB_REV}/tokenizer.json",
            "--vision-no-pad", "1",
            "--served-model-name", SERVED_NAME,
        ])
        # vLLM binds 127.0.0.1:VLLM_PORT. Both ranks get the token-in route and 21 logprobs, so they stay identical.
        _, args = image_and_args(res["head"])
        i = args.index("--host")
        self.assertEqual(args[i : i + 4], ["--host", "127.0.0.1", "--port", env["VLLM_PORT"]])
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            self.assertEqual(container_env(res[role])["DSV41_VISION_NO_PAD"], "1", role)
            self.assertEqual(container_env(res[role])["VLLM_ENABLE_SCALE_OUT_ENDPOINTS"], "1", role)
            self.assertEqual(args[args.index("--max-logprobs") + 1], "21", role)
        # The gateway container starts in parallel right after head launch; its readiness wait runs after vLLM is ready.
        curls = [(i, c["argv"][-1]) for i, c in enumerate(res["calls"]) if c["tool"] == "curl"]
        vllm_ready = min(i for i, url in curls if url == f"http://127.0.0.1:{env['VLLM_PORT']}/v1/models")
        gateway_polls = [i for i, url in curls if f"127.0.0.1:{env['PORT']}/" in url]
        head_run = _call_index(res, _is_run("head"))
        gw_run = _call_index(res, _is_gateway_run(res))
        self.assertTrue(head_run < gw_run < min(gateway_polls))
        self.assertTrue(vllm_ready < min(gateway_polls))
        self.assertIn(f"Ready -> http://127.0.0.1:{env['PORT']}/v1", res["stdout"])

    def test_legacy_image_layout_preserves_gateway_reservation(self) -> None:
        container_env, dry_run, _ = _harness()
        res = dry_run(DSV41_VISION_NO_PAD="0")
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            self.assertEqual(container_env(res[role])["DSV41_VISION_NO_PAD"], "0", role)
        argv = res["gateway"]
        self.assertEqual(argv[argv.index("--vision-no-pad") + 1], "0")

    def test_local_api_binds_only_the_head_http_servers(self) -> None:
        _, dry_run, image_and_args = _harness()
        for topology in ("0", "1"):
            with self.subTest(gateway=topology):
                result = dry_run(API_LOCAL_ONLY="1", API_GATEWAY=topology)
                self.assertEqual(result["returncode"], 0, result["stderr"])
                _, engine = image_and_args(result["head"])
                self.assertEqual(engine[engine.index("--host") + 1], "127.0.0.1")
                self.assertNotIn("--host", image_and_args(result["worker"])[1])
                gateway = result["gateway"]
                if topology == "1":
                    self.assertEqual(gateway[gateway.index("--host") + 1], "127.0.0.1")
                else:
                    self.assertIsNone(gateway)

    def test_api_gateway_0_is_the_legacy_topology(self) -> None:
        """API_GATEWAY=0: vLLM on 0.0.0.0:PORT, no gateway. =1 differs from it by the gateway's items only."""
        container_env, dry_run, image_and_args = _harness()
        ports = {"PORT": str(_free_port()), "VLLM_PORT": str(_free_port())}
        off, on = dry_run(API_GATEWAY="0", **ports), dry_run(**ports)
        self.assertEqual((off["returncode"], on["returncode"]), (0, 0), off["stderr"] + on["stderr"])
        self.assertIsNone(off["gateway"])
        self.assertFalse([c for c in off["calls"] if c["tool"] == "curl" and f":{ports['VLLM_PORT']}/" in c["argv"][-1]])
        _, args = image_and_args(off["head"])
        i = args.index("--host")
        self.assertEqual(args[i : i + 4], ["--host", "0.0.0.0", "--port", ports["PORT"]])

        def norm(res: dict, role: str) -> list[str]:
            launch_id = res["run_state"]["launch_id"].strip()
            return [
                re.sub(r"^dsv41\.recipe\.admission=\d+:\d+$", "dsv41.recipe.admission=<inode>",
                       a.replace(res["env"]["HOME"], "<home>").replace(launch_id, "<launch>"))
                for a in res[role]
            ]

        def without_gateway_items(argv: list[str], head: bool) -> list[str]:
            argv = list(argv)
            i = argv.index("VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1")
            del argv[i - 1 : i + 1]
            i = argv.index("--max-logprobs")
            del argv[i : i + 2]
            if head:
                argv[argv.index("--host") + 1] = "0.0.0.0"
                argv[argv.index("--port") + 1] = ports["PORT"]
            return argv

        for role in ("head", "worker"):
            legacy = norm(off, role)
            self.assertNotIn("VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1", legacy, role)
            self.assertNotIn("--max-logprobs", legacy, role)
            self.assertEqual(without_gateway_items(norm(on, role), role == "head"), legacy, role)

    def test_wheel_is_checked_before_it_is_unpacked(self) -> None:
        _, dry_run, _ = _harness()
        data, sha = _fake_wheel()
        placed = {f".cache/dsv41-gateway/{GATEWAY_WHEEL}": data}
        unpacked = {GATEWAY_WHEEL, f"{GATEWAY_SITE}/.sha256", f"{GATEWAY_SITE}/deepseek_recipe/__init__.py",
                    f"{GATEWAY_SITE}/deepseek_recipe-0.2.0.dist-info/METADATA"}
        # A wheel already in the cache: checked, unpacked, recorded and mounted; nothing fetched.
        res = dry_run(gateway_site=False, home_files=placed, GATEWAY_WHEEL_SHA256=sha)
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertEqual(set(res["gateway_cache"]), unpacked)
        self.assertEqual(res["gateway_cache"][f"{GATEWAY_SITE}/.sha256"], f"{sha}\n".encode())
        self.assertIn(f"{res['env']['HOME']}/.cache/dsv41-gateway/{GATEWAY_SITE}:/opt/dsr:ro", res["gateway"])
        self.assertFalse([c for c in res["calls"] if c["tool"] == "curl" and "-o" in c["argv"]])
        # Missing: fetched from GATEWAY_WHEEL_URL into a .part file, then checked and unpacked.
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / GATEWAY_WHEEL).write_bytes(data)
            res = dry_run(gateway_site=False, GATEWAY_WHEEL_SHA256=sha, STUB_CURL_FILE=str(Path(d) / GATEWAY_WHEEL))
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        part = f"{res['env']['HOME']}/.cache/dsv41-gateway/{GATEWAY_WHEEL}.part"
        self.assertEqual([c["argv"] for c in res["calls"] if c["tool"] == "curl" and "-o" in c["argv"]],
                         [["-fsSL", "--retry", "3", "-o", part, _recipe()["gateway"]["wheel_url"]]])
        self.assertEqual(set(res["gateway_cache"]), unpacked)
        # Not the pinned wheel: refused in the head's preflight, before any container or the worker copy.
        res = dry_run(gateway_site=False, home_files=placed)
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn(f"has sha256 {sha}, not the pinned {GATEWAY_WHEEL_SHA256}. Not unpacking it", res["stderr"])
        self.assertEqual(set(res["gateway_cache"]), {GATEWAY_WHEEL})
        self.assertEqual((res["head"], res["worker"], res["gateway"], res["scp"]), (None, None, None, []))
        # SKIP_DOWNLOAD=1 never fetches.
        res = dry_run(gateway_site=False, SKIP_DOWNLOAD="1")
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("SKIP_DOWNLOAD=1 and the gateway wheel", res["stderr"])
        self.assertFalse([c for c in res["calls"] if c["tool"] == "curl"])
        self.assertIsNone(res["head"])
        # A dir unpacked from another wheel is refused, not reused.
        stale = {f".cache/dsv41-gateway/{GATEWAY_SITE}/.sha256": b"0" * 64 + b"\n"}
        res = dry_run(gateway_site=False, home_files=stale)
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn(f"unpacked from a wheel with sha256 {'0' * 64}, not the pinned", res["stderr"])
        self.assertIsNone(res["head"])

    def test_gateway_failures_clean_up_like_the_head(self) -> None:
        _, dry_run, _ = _harness()
        port = str(_free_port())
        for stub, reason in (({"STUB_GATEWAY_EXITS": "1"}, "Container exited early: dsv41-dryrun-gateway"),
                             ({}, "Timed out waiting for API")):
            res = dry_run(PORT=port, STUB_CURL_FAIL_PORT=port, STUB_LOGS_GATEWAY="gateway traceback", **stub)
            self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
            self.assertIn(reason, res["stderr"])
            self.assertIn("gateway traceback", res["stderr"])
            self.assertEqual([t for n, t in res["run_state"].items() if n.startswith("gateway-")], ["gateway traceback\n"])
            self.assertTrue(any(n.startswith("head-") for n in res["run_state"]), sorted(res["run_state"]))
            for role, name in (("head", res["env"]["GATEWAY_CONTAINER_NAME"]), ("head", res["env"]["CONTAINER_NAME"]),
                               ("worker", res["env"]["CONTAINER_NAME"])):
                self.assertIn(["rm", f"{role}-{name}-id"], _docker(res, role, "rm"))
        # Never healthy: a minute (240 polls 0.25 s apart) after vLLM was ready.
        polls = [c for c in res["calls"] if c["tool"] == "curl" and c["argv"][-1] == f"http://127.0.0.1:{port}/health"]
        self.assertEqual(len(polls), 240)

    def test_busy_vllm_port_is_refused_before_anything_starts(self) -> None:
        _, dry_run, _ = _harness()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            busy = str(s.getsockname()[1])
            res = dry_run(VLLM_PORT=busy)
            self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
            self.assertIn(f"Port {busy} is already in use", res["stderr"])
            self.assertEqual((res["head"], res["worker"], res["gateway"]), (None, None, None))
            res = dry_run(VLLM_PORT=busy, API_GATEWAY="0")  # vLLM is on PORT then
            self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])

    def test_only_a_gateway_left_by_this_checkout_can_be_drained(self) -> None:
        _, dry_run, _ = _harness()
        import run_sh_harness as h

        inspect = 'null null ["NVIDIA_VISIBLE_DEVICES=all"]'
        res = dry_run(running={"head": [h.GATEWAY]}, STUB_INSPECT=inspect)
        self.assertEqual(res["returncode"], 1, res["stderr"])
        self.assertIn("Refusing to stop", res["stderr"])
        self.assertEqual(_docker(res, "head", "stop"), [])
        self.assertEqual(_docker(res, "head", "rm"), [])
        res = dry_run(running={"head": [h.GATEWAY]}, STUB_INSPECT=inspect,
                      STUB_ORPHAN_OWNER="previous", home_files={"repo/.run-state/launch_id": b"previous"})
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        self.assertIn(f"Stopping local {h.GATEWAY}", res["stdout"])
        rm = _call_index(res, lambda c: c["tool"] == "docker" and c["argv"] == ["rm", f"head-{h.GATEWAY}-id"])
        preflight = _call_index(res, lambda c: c["tool"] == "ssh" and "PREFLIGHT_ONLY=1" in " ".join(c["argv"]))
        self.assertTrue(0 <= rm < preflight < _call_index(res, _is_gateway_run(res)), (rm, preflight))
        res = dry_run(running={"head": [h.CONTAINER, h.GATEWAY]}, STUB_INSPECT=inspect,
                      STUB_ORPHAN_OWNER="previous", home_files={"repo/.run-state/launch_id": b"previous"})
        self.assertEqual(res["returncode"], 1, res["stderr"])
        self.assertEqual(_docker(res, "head", "rm"), [], "a live serve's gateway is not removed")
        res = dry_run(running={"head": ["someone-elses-vllm"]}, STUB_INSPECT=inspect)
        self.assertEqual(res["returncode"], 1, res["stdout"] + res["stderr"])
        self.assertIn("someone-elses-vllm is using GPUs", res["stderr"])

    def test_validate_only_checks_the_gateway_knobs(self) -> None:
        for workers in ("0", "-1", "one"):
            invalid = _run_sh(DSV41_GATEWAY_TOKEN_WORKERS=workers)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("DSV41_GATEWAY_TOKEN_WORKERS must be a positive integer", invalid.stderr)
        self.assertEqual(_run_sh(DSV41_GATEWAY_TOKEN_WORKERS="4").returncode, 0)
        invalid = _run_sh(API_LOCAL_ONLY="2")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("API_LOCAL_ONLY must be 0 or 1", invalid.stderr)
        proc = _run_sh(API_GATEWAY="2")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("API_GATEWAY=2 (want 1", proc.stderr)
        proc = _run_sh(PORT="8001", VLLM_PORT="8001")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("VLLM_PORT=8001 is PORT", proc.stderr)
        self.assertEqual(_run_sh(PORT="8001", VLLM_PORT="8001", API_GATEWAY="0").returncode, 0)


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    """Use real kernel locks on local temporary files, without serving HTTP."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.marker = Path(directory.name) / "admission"
        self.marker.touch()
        self.gate = _load_tool("docker/patch/launch_drain.py", "launch_drain").DrainGate
        self.gate.admission_file = self.marker
        self.sent = []

    async def send(self, message) -> None:
        self.sent.append(message)

    async def test_read_only_probes_and_lifespan_stay_live_during_drain(self) -> None:
        calls = []

        async def app(scope, receive, send):
            calls.append(scope.get("path", scope["type"]))

        gate = self.gate(app)
        self.marker.write_text("draining\n")
        await gate({"type": "lifespan"}, None, self.send)
        for path in ("/load", "/health", "/metrics", "/metrics/"):
            await gate({"type": "http", "method": "GET", "path": path}, None, self.send)
        await gate({"type": "http", "method": "POST", "path": "/load"}, None, self.send)
        await gate({"type": "websocket", "path": "/load"}, None, self.send)
        self.assertEqual(calls, ["lifespan", "/load", "/health", "/metrics", "/metrics/"])
        self.assertEqual(self.sent[0]["status"], 503)
        self.assertEqual(self.sent[-1], {"type": "websocket.close", "code": 1013})

    async def test_stream_finishes_while_late_arrivals_are_fenced(self) -> None:
        started, release = asyncio.Event(), asyncio.Event()

        async def app(scope, receive, send):
            self.assertFalse(started.is_set(), "a late request reached vLLM")
            await send({"type": "http.response.start", "status": 200})
            started.set()
            await release.wait()
            await send({"type": "http.response.body", "body": b"done"})

        gate = self.gate(app)
        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
        stream = asyncio.create_task(gate(scope, None, self.send))
        await asyncio.wait_for(started.wait(), 1)
        with self.marker.open("ab", buffering=0) as host:
            host.write(b"draining\n")
            with self.assertRaises(BlockingIOError):
                fcntl.flock(host, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await gate(scope, None, self.send)
            self.assertEqual(self.sent[1]["status"], 503)
            release.set()
            await asyncio.wait_for(stream, 1)
            self.assertEqual(self.sent[-1]["body"], b"done")
            fcntl.flock(host, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await gate(scope, None, self.send)
            self.assertEqual(self.sent[-2]["status"], 503)

    async def test_disconnect_releases_admission_and_lost_file_fails_closed(self) -> None:
        running = asyncio.Event()

        async def app(scope, receive, send):
            running.set()
            await asyncio.Future()

        gate = self.gate(app)
        scope = {"type": "http", "method": "POST", "path": "/inference/v1/generate"}
        task = asyncio.create_task(gate(scope, None, self.send))
        await asyncio.wait_for(running.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        with self.marker.open("ab") as host:
            fcntl.flock(host, fcntl.LOCK_EX | fcntl.LOCK_NB)
            await gate(scope, None, self.send)
            self.assertEqual(self.sent[0]["status"], 503)
        self.marker.unlink()
        await asyncio.wait_for(gate(scope, None, self.send), 1)
        self.assertEqual(self.sent[-2]["status"], 503)
        with self.assertRaises(FileNotFoundError):
            self.gate(app)


class StopTests(unittest.TestCase):
    """All Docker and SSH calls stay inside a temporary fake two-rank lab."""

    def stop(self, **options: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "events"
            log.touch()
            script = Path(d) / "stop.sh"
            script.write_text(_read("stop.sh"))
            script.chmod(0o755)
            state = Path(d) / ".run-state"
            state.mkdir()
            (state / "launch_id").write_text("ours\n")
            admission = state / "admission-ours"
            admission.touch()
            if options.get("PAIRED_STATE"):
                (state / "launch_config").write_text("ours\nmodel\ngw\nunused\nauto\nworker.invalid\n")
            if options.get("CUSTOM_STATE"):
                (state / "launch_config").write_text("ours\nrank-custom\nproxy-custom\nmodel-override\n0\nworker.invalid\n")
            stubs = {
                "hostname": 'echo "$STUB_HOST"',
                "curl": r"""
[ -s "$ADMISSION" ] || exit 22
case "$*" in
  *'--header @-'*127.0.0.1:12345/load)
    echo fence >>"$EVENTS"
    IFS= read -r header
    nonce=${header#X-DSV41-Drain: }
    [ "$header" != "$nonce" ]
    [ "${#nonce}" = 32 ]
    printf 'draining\nbarrier:%s\n' "$nonce" | cmp -s - "$ADMISSION"
    # An active ASGI writer or another shutdown must remain excluded.
    if flock -sn "$ADMISSION" true; then exit 22; fi
    case "$*" in *"$nonce"*) exit 22 ;; esac
    case "${FENCE:-ok}" in
      pending) exit 28 ;;
      wrong) printf 'dsv41-drained:stale:200'; exit 0 ;;
      unsupported) printf '{"server_load":0}:200'; exit 0 ;;
      partial) printf 'dsv41-drained:%s:200' "$nonce"; exit 18 ;;
      redirect) printf 'dsv41-drained:%s:302' "$nonce"; exit 0 ;;
      extra) printf 'dsv41-drained:%s\n:200' "$nonce"; exit 0 ;;
    esac
    echo synchronized >>"$EVENTS"
    printf 'dsv41-drained:%s:200' "$nonce"
    exit 0 ;;
  *127.0.0.1:12345/load)
    echo load >>"$EVENTS"
    case "${DRAIN:-idle}" in
      offline) exit 7 ;;
      bad-load) echo '{"server_load":false}'; exit 0 ;;
      negative|negative-busy) echo '{"server_load":-1}'; exit 0 ;;
      load-missing) echo '{}'; exit 0 ;;
      tokenizing)
        if [ ! -e "$EVENTS.tok" ]; then
          touch "$EVENTS.tok"
          echo '{"server_load":1}'
          exit 0
        fi ;;
    esac
    echo '{"server_load":0}'
    exit 0 ;;
  *127.0.0.1:12345/metrics) echo metrics >>"$EVENTS" ;;
  *) exit 22 ;;
esac
case "${DRAIN:-idle}" in
  offline) exit 7 ;;
  waiting)
    if [ ! -e "$EVENTS.busy" ]; then
      touch "$EVENTS.busy"
      echo 'vllm:num_requests_running{model_name="x"} 0.0'
      echo 'vllm:num_requests_waiting{model_name="x"} 1.0'
      exit 0
    fi ;;
  negative-busy)
    echo 'vllm:num_requests_running 1.0'
    echo 'vllm:num_requests_waiting 0.0'
    exit 0 ;;
  missing) echo 'vllm:num_requests_waiting 0.0'; exit 0 ;;
esac
echo 'vllm:num_requests_running{model_name="x"} 0.0'
echo 'vllm:num_requests_waiting{model_name="x"} 0.0'
""",
                "ssh": r"""
echo ssh >>"$EVENTS"
if [ "${SSH_FAIL:-}" = 1 ]; then exit 255; fi
export RANK=worker
exec bash -seuo pipefail
""",
                "docker": r"""
echo "$RANK $*" >>"$EVENTS"
case "$1" in
  ps)
    [ "${FAIL_PS:-}" != "$RANK" ] || exit 1
    [ "${EMPTY:-}" != 1 ] || exit 0
    echo "other unrelated"
    echo "old dsv41-flash-exl3-previous"
    if [ "${CUSTOM_STATE:-}" = 1 ]; then
      echo "model rank-custom"
      echo "gw proxy-custom"
    else
      echo "model dsv41-flash-exl3"
      if [ "$RANK" = head ]; then echo "gw dsv41-api-gateway"; fi
    fi
    ;;
  inspect)
    for id in "$@"; do :; done
    case "$*" in *State.Running*) echo "${RUNNING:-true}"; exit 0 ;; esac
    if [ "${OWNER_MISMATCH:-}" = "$id" ]; then echo theirs; else echo ours; fi
    if [ "${BAD_INODE:-}" = 1 ]; then echo 0:0; else stat -c '%d:%i' "$ADMISSION"; fi
    case "$id" in
      gw) echo /opt/dsv41-gateway/dsv41_gateway.py ;;
      model)
        echo --node-rank
        if [ "$RANK" = head ]; then echo 0; echo --port; echo 12345; else echo 1; echo --headless; fi
        ;;
      *) exit 2 ;;
    esac
    echo --served-model-name
    if [ "${CUSTOM_STATE:-}" = 1 ]; then
      echo model-override
    elif [ "${FOREIGN:-}" = "$id" ]; then
      echo deepseek-ai/DeepSeek-V4.1-Flash-1017
    else
      echo deepseek-ai/DeepSeek-V4.1-Flash-1214
    fi
    ;;
  stop)
    for id in "$@"; do :; done
    [ "${FAIL_STOP:-}" != "$RANK-$id" ] || exit 1
    if [ "${STALL:-}" = "$id" ]; then sleep 10; fi
    if [ "${BARRIER:-}" = 1 ] && [ "$id" = model ]; then
      touch "$EVENTS.$RANK"
      # Both stop commands must be in flight before either can return.
      tries=0
      while ! [ -e "$EVENTS.head" ] || ! [ -e "$EVENTS.worker" ]; do
        tries=$((tries+1))
        [ "$tries" -lt 200 ] || exit 3
        sleep 0.01
      done
    fi
    ;;
  rm) [ "${FAIL_RM:-}" != "$RANK-$2" ] || exit 1 ;;
  *) exit 2 ;;
esac
""",
            }
            for name, body in stubs.items():
                path = Path(d) / name
                path.write_text("#!/bin/sh\nset -eu\n" + body + "\n")
                path.chmod(0o755)
            env = dict(PATH=f"{d}{os.pathsep}{os.defpath}", EVENTS=str(log), RANK="head",
                       STUB_HOST="head.invalid", WORKER_HOST="worker.invalid")
            env.update(options)
            env["ADMISSION"] = str(admission)
            with admission.open("rb") as held:
                if options.get("IN_FLIGHT"):
                    fcntl.flock(held, fcntl.LOCK_SH)
                proc = subprocess.run([str(script)], capture_output=True, text=True,
                                      cwd=d, env=env, timeout=5)
            return proc, log.read_text().splitlines()

    def test_stop_sh_removes_the_gateway_then_the_head(self) -> None:
        proc, events = self.stop(ORCHESTRATE="0")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        calls = [x for x in events if x.startswith(("head stop ", "head rm "))]
        self.assertEqual(calls, [
            "head stop --signal SIGTERM --time -1 gw", "head rm gw",
            "head stop --signal SIGTERM --time -1 model", "head rm model",
        ])
        self.assertNotIn("ssh", events)

    def test_gateway_drains_before_concurrent_ranks(self) -> None:
        proc, events = self.stop(BARRIER="1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertLess(events.index("metrics"), events.index("fence"))
        self.assertLess(events.index("fence"), events.index("synchronized"))
        for rank in ("head", "worker"):
            stop = events.index(f"{rank} stop --signal SIGTERM --time -1 model")
            self.assertLess(events.index("head rm gw"), stop)
            self.assertLess(events.index("synchronized"), stop)
            self.assertLess(stop, events.index(f"{rank} rm model"))
        self.assertFalse(any("other" in line or "old" in line for line in events))

    def test_idle_gauges_do_not_prove_worker_completion(self) -> None:
        for mode in ("pending", "wrong", "unsupported", "partial", "redirect", "extra"):
            with self.subTest(mode=mode):
                proc, events = self.stop(FENCE=mode)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("Worker synchronization unconfirmed", proc.stderr)
                self.assertEqual(events.count("fence"), 1)
                self.assertLess(events.index("metrics"), events.index("fence"))
                self.assertNotIn("ssh", events)
                self.assertFalse(any(x.endswith(" model") and " stop " in x for x in events))

    def test_no_remove_after_stop_failure(self) -> None:
        for failed in ("head-gw", "head-model", "worker-model"):
            with self.subTest(failed=failed):
                proc, events = self.stop(FAIL_STOP=failed)
                self.assertNotEqual(proc.returncode, 0, events)
                rank, name = failed.split("-")
                self.assertNotIn(f"{rank} rm {name}", events)
                if name == "gw":
                    self.assertNotIn("ssh", events)
                    self.assertFalse(any(x.endswith(" model") for x in events))
                else:
                    other = "head" if rank == "worker" else "worker"
                    self.assertIn(f"{other} rm model", events)

    def test_docker_errors_are_not_reported_as_absent(self) -> None:
        for rank in ("head", "worker"):
            for opts in ({"FAIL_PS": rank}, {"FAIL_RM": rank + "-model"}):
                with self.subTest(opts=opts):
                    proc, _ = self.stop(**opts)
                    self.assertNotEqual(proc.returncode, 0)

    def test_foreign_release_with_same_name_is_left_alone(self) -> None:
        proc, events = self.stop(FOREIGN="model")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Refusing", proc.stderr)
        self.assertFalse(any(" stop " in x and x.endswith(" model") for x in events))
        self.assertFalse(any(" rm model" in x for x in events))

    def test_same_model_in_a_different_launch_is_left_alone(self) -> None:
        proc, events = self.stop(OWNER_MISMATCH="model")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Refusing", proc.stderr)
        self.assertFalse(any((" stop " in x or " rm " in x) and x.endswith(" model") for x in events))

    def test_drain_waits_for_the_direct_engine(self) -> None:
        proc, events = self.stop(DRAIN="waiting")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(events.count("metrics"), 2)
        self.assertLess(events.index("head rm gw"), events.index("metrics"))
        for rank in ("head", "worker"):
            stop = events.index(f"{rank} stop --signal SIGTERM --time -1 model")
            self.assertEqual(events[:stop].count("metrics"), 2)
        proc, events = self.stop(DRAIN="offline", RUNNING="false")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("head rm model", events)

    def test_a_live_rank_needs_valid_load_tracking_even_with_idle_metrics(self) -> None:
        for mode in ("offline", "bad-load", "load-missing"):
            with self.subTest(mode=mode):
                proc, events = self.stop(DRAIN=mode, STOP_TIMEOUT="1")
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("Could not confirm idle", proc.stderr)
                self.assertNotIn("head rm model", events)
                self.assertNotIn("ssh", events)
        proc, events = self.stop(DRAIN="tokenizing")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(events.count("load"), 2)
        self.assertLess(events.index("head rm gw"), events.index("load"))
        self.assertEqual(events[:events.index("metrics")].count("load"), 2)

    def test_negative_disconnect_drift_requires_the_fence_and_idle_scheduler(self) -> None:
        proc, events = self.stop(DRAIN="negative")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("negative vLLM /load", proc.stderr)
        self.assertIn("head rm model", events)
        proc, events = self.stop(DRAIN="negative-busy", STOP_TIMEOUT="1")
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("head rm model", events)
        self.assertNotIn("ssh", events)

    def test_fence_must_match_and_obtain_exclusive_ownership(self) -> None:
        for opts in ({"BAD_INODE": "1"}, {"IN_FLIGHT": "1"}):
            with self.subTest(opts=opts):
                proc, events = self.stop(**opts, STOP_TIMEOUT="1")
                self.assertNotEqual(proc.returncode, 0)
                self.assertNotIn("load", events)
                self.assertNotIn("head rm model", events)
                self.assertNotIn("ssh", events)

    def test_launch_record_rejects_embedded_control_characters(self) -> None:
        for name in ("CONTAINER_NAME", "GATEWAY_CONTAINER_NAME", "SERVED_NAME", "WORKER_HOST"):
            with self.subTest(name=name):
                proc = _run_sh(**{name: "stale\nreplacement"})
                self.assertEqual(proc.returncode, 2)
                self.assertIn("Set " + name, proc.stderr)
                self.assertNotIn("replacement", proc.stdout + proc.stderr)

    def test_ambient_names_or_scope_cannot_hide_recorded_services(self) -> None:
        for name, value in (("CONTAINER_NAME", "wrong"), ("GATEWAY_CONTAINER_NAME", "wrong"),
                            ("SERVED_NAME", "wrong"), ("ORCHESTRATE", "auto")):
            with self.subTest(name=name):
                proc, events = self.stop(CUSTOM_STATE="1", **{name: value})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("Launch settings conflict", proc.stderr)
                self.assertEqual(events, [])
        proc, events = self.stop(CUSTOM_STATE="1", CONTAINER_NAME="rank-custom",
                                 GATEWAY_CONTAINER_NAME="proxy-custom", SERVED_NAME="model-override",
                                 ORCHESTRATE="0")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("head rm model", events)
        self.assertIn("head rm gw", events)
        self.assertNotIn("ssh", events)

    def test_stop_restores_custom_names_and_local_mode(self) -> None:
        proc, events = self.stop(CUSTOM_STATE="1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("head rm model", events)
        self.assertIn("head rm gw", events)
        self.assertNotIn("ssh", events)

    def test_missing_metrics_never_pass_as_idle(self) -> None:
        proc, events = self.stop(DRAIN="missing", STOP_TIMEOUT="1")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Could not confirm idle", proc.stderr)
        self.assertFalse(any(x.endswith(" model") and " stop " in x for x in events))

    def test_stop_timeout_never_escalates_or_removes_a_stalled_container(self) -> None:
        proc, events = self.stop(STALL="gw", STOP_TIMEOUT="1")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Could not confirm graceful stop", proc.stderr)
        self.assertFalse(any(" rm " in line or " kill " in line or "SIGKILL" in line for line in events))

    def test_stop_refuses_invalid_or_conflicting_worker_before_drain(self) -> None:
        for options in (dict(WORKER_HOST=""), dict(WORKER_HOST="-bad"),
                        dict(WORKER_HOST="two hosts"), dict(PAIRED_STATE="1", WORKER_HOST="alternate.invalid"),
                        dict(PAIRED_STATE="1", ROLE="worker"), dict(PAIRED_STATE="1", ORCHESTRATE="0")):
            with self.subTest(options=options):
                proc, events = self.stop(**options)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("WORKER_HOST" if not options.get("PAIRED_STATE") else "active two-node", proc.stderr)
                self.assertEqual(events, [])

    def test_stop_sh_orchestrate_zero_or_explicit_worker_is_local_only(self) -> None:
        for opts in ({"ORCHESTRATE": "0"}, {"ROLE": "worker", "WORKER_HOST": ""}):
            proc, events = self.stop(EMPTY="1", **opts)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("ssh", events)
            self.assertFalse(any(" stop " in x or " rm " in x for x in events))

    def test_stop_sh_ssh_fails_loudly_and_reaps_head(self) -> None:
        proc, events = self.stop(SSH_FAIL="1")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("worker.invalid", proc.stderr)
        self.assertIn("head rm model", events)

    def test_stop_sh_reads_worker_host_state_before_validation(self) -> None:
        stop = _read("stop.sh")
        self.assertIn('RUN_STATE="$(cd "$(dirname "$0")" && pwd)/.run-state"', stop)
        self.assertIn('"$RUN_STATE/worker_host"', stop)
        self.assertNotIn("${PWD}", stop)
        self.assertLess(stop.index("$RUN_STATE/worker_host"), stop.index("Set WORKER_HOST"))


class RecipeOpsTests(unittest.TestCase):
    def test_run_sh_worker_ssh_forwards_snapshot_and_revision(self) -> None:
        run = _read("run.sh")
        config = _worker_config()
        for name in ("SNAPSHOT_SHA", "HF_CACHE", "MODEL", "QUANTIZATION", "EXTRA_ARGS", "COMPILATION_CONFIG"):
            self.assertIn(name, config)
        self.assertIn('worker_env="ROLE=worker ORCHESTRATE=0 DSV41_PATCH_DIR=\\$HOME/$WORKER_PATCH_DIR ', run)
        self.assertIn('worker_ssh "$worker_env SKIP_LOCAL_PREFLIGHT=1 bash -s" <<<"$worker_script"', run)
        self.assertIn('stage_worker_patch', run)
        self.assertNotIn('rm -rf', run)
        self.assertNotIn("/tmp/dsv41-exl3-run.sh", run)
        self.assertNotIn("/tmp/dsv41-patch", run)
        self.assertNotIn('scp -q -r "$SCRIPT_DIR/docker/patch"', run)
        self.assertIn("/opt/dsv41-patch:ro", run)
        self.assertIn("/usr/lib/python3.12/sitecustomize.py:ro", run)
        self.assertIn('--revision "$SNAPSHOT_SHA"', run)
        self.assertIn('"$RUN_STATE/worker_host"', run)
        self.assertNotIn("starting local rank only", run)

    def test_run_sh_does_not_default_disable_xet(self) -> None:
        run = _read("run.sh")
        self.assertNotIn('HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"', run)
        self.assertIn("unset HF_HUB_DISABLE_XET", run)
        self.assertIn("HF_XET_HIGH_PERFORMANCE", run)
        self.assertIn('HF_HUB_CACHE="${HF_CACHE}/hub"', run)
        self.assertIn('--revision "$SNAPSHOT_SHA"', run)
        body = _func_body(run, "resolve_snapshot")
        self.assertIn("/refs/", body)
        self.assertIn("/snapshots/", body)
        self.assertLess(body.find('-f "$refs"'), body.find('-d "$named"'))

    def test_resolve_model_does_not_fall_back_to_hub_id(self) -> None:
        body = _func_body(_read("run.sh"), "resolve_model")
        self.assertNotIn("$MODEL", body)
        self.assertIn("$SNAPSHOT_IN_CONTAINER", body)

    def test_dockerfile_from_is_digest_pinned(self) -> None:
        from_line = ""
        for line in _read("docker/Dockerfile").splitlines():
            if line.startswith("FROM "):
                from_line = line.split(None, 1)[1].strip()
                break
        self.assertEqual(from_line, PINNED_FROM)
        self.assertIn("@sha256:", from_line)
        df = _read("docker/Dockerfile")
        self.assertIn("EXLLAMAV3_REF=5be886578ec80324c2c715269387be2058724b6e", df)
        self.assertIn("patch_exllamav3_aarch64.py", df)
        self.assertIn("sitecustomize.py", df)
        self.assertIn('ENTRYPOINT ["vllm", "serve"]', df)
        self.assertIn("load_general_plugins", _read("docker/patch/sitecustomize.py"))
        self.assertIn(
            "deepseek_v4_sparse_mla_attention_warmup",
            _read("docker/patch/sitecustomize.py"),
        )
        self.assertIn("compile_or_warm_up_model", _read("docker/patch/sitecustomize.py"))
        site = _read("docker/patch/sitecustomize.py")
        self.assertIn("coerce_swa_block_size", site)
        self.assertIn("DeepseekV41Config", site)
        self.assertIn("from sm120_page import", site)
        self.assertTrue((ROOT / "docker/patch/sm120_page.py").is_file())
        self.assertIn("prefer_b12x_mxfp8", site)
        self.assertTrue((ROOT / "docker/patch/prefer_b12x_mxfp8.py").is_file())
        # The b12x pip package is deliberately NOT installed: with it,
        # vLLM routes dense MXFP8 through the package kernels and prose
        # decode measured 5-9% slower (2026-09-19 A/B).
        self.assertNotIn('b12x==1.3.0', df)
        self.assertIn('b12x package kernels', df)
        self.assertIn("libcusparse-dev-13-0", df)
        self.assertIn("VLLM_EXL3_MOE_KERNEL=native", df)
        self.assertIn("widen_p2b_shapes.py", df)
        self.assertIn("widen_p2b_mrow.py", df)
        self.assertIn("widen_p2b_cfg1.py", df)
        self.assertIn("widen_p2b_codebook.py", df)
        self.assertLess(df.find("widen_p2b_cfg1.py"), df.find("widen_p2b_codebook.py"))
        self.assertNotIn("widen_p2b_fma.py", df)
        self.assertNotIn("widen_p2b_pf4.py", df)
        self.assertNotIn("widen_p2b_nocoop.py", df)
        self.assertNotIn("widen_p2b_cpasync.py", df)
        self.assertNotIn("widen_p2b_ldg.py", df)
        self.assertNotIn("widen_p2b_cp16.py", df)
        self.assertIn("p2b_fused_moe", df)
        self.assertIn("exl3_moe", df)

    def test_readme_assembles_with_build_pack_1214(self) -> None:
        readme = _read("README.md")
        self.assertIn("python3 tools/build_pack_1214.py assemble", readme)
        self.assertNotIn("assemble_pack.sh", readme)
        self.assertTrue((ROOT / "tools/build_pack_1214.py").is_file())

    def test_head_preflight_before_worker_staging(self) -> None:
        run = _read("run.sh")
        idx = run.find('ORCHESTRATE" == "auto" && "$ROLE" == "head"')
        self.assertGreater(idx, 0)
        block = run[idx:]
        staging = block.find("stage_worker_patch")
        self.assertGreater(staging, 0)
        self.assertGreater(block.find("refuse_foreign_serve"), -1)
        self.assertGreater(block.find("refuse_busy_port"), -1)
        self.assertLess(block.find("refuse_foreign_serve"), staging)
        self.assertLess(block.find("refuse_busy_port"), staging)
        wait = _func_body(run, "wait_ready")
        self.assertIn("$SERVED_NAME", wait)
        self.assertIn("/health", wait)

    def test_run_sh_is_tracked_executable(self) -> None:
        proc = subprocess.run(
            ["git", "ls-files", "--stage", "--", "run.sh"],
            check=True,
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        self.assertTrue(proc.stdout.startswith("100755 "), proc.stdout)
        self.assertTrue(os.access(ROOT / "run.sh", os.X_OK))

    def test_validate_only_defaults_pass(self) -> None:
        proc = _run_sh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("validate-only", proc.stdout)
        self.assertIn("quant=exl3", proc.stdout)
        self.assertIn("engram_disk=1", proc.stdout)
        self.assertIn("spec=dspark", proc.stdout)
        k = _recipe()["serve"]["env"]["NUM_SPECULATIVE_TOKENS"]
        self.assertEqual(k, "5")  # uniform k=5 default (NUM_SPECULATIVE_TOKENS_PER_BATCH=0)
        self.assertEqual(_recipe()["serve"]["env"]["NUM_SPECULATIVE_TOKENS_PER_BATCH"], "0")
        self.assertIn("spec_tokens=5", proc.stdout)
        self.assertIn('"cudagraph_capture_sizes":[1,5,6,10,12,15,18,20,24]', proc.stdout)
        self.assertIn("seqs=4", proc.stdout)
        self.assertIn("eager=0", proc.stdout)
        self.assertIn("lm_only=0", proc.stdout)
        self.assertNotIn("--language-model-only", proc.stdout)

    def test_validate_only_refuses_max_num_seqs(self) -> None:
        # Sec 9 (No Arbitrary Limits): positive integer MAX_NUM_SEQS > 4 is allowed; non-positive/invalid fails.
        for bad in ("0", "-1", "abc"):
            proc = _run_sh(MAX_NUM_SEQS=bad, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertNotEqual(proc.returncode, 0, bad)
        for seqs in ("1", "4", "5", "8"):
            self.assertEqual(_run_sh(MAX_NUM_SEQS=seqs, NUM_SPECULATIVE_TOKENS_PER_BATCH="0").returncode, 0, seqs)
        self.assertEqual(_run_sh(MAX_NUM_SEQS="4").returncode, 0)

    def test_validate_only_refuses_spec_tokens_above_block(self) -> None:
        # Sec 9 (No Arbitrary Limits): k >= 1 is allowed (enabling Block-2/SAM > 5); 0 and non-integers fail.
        for bad in ("0", "-2", "3.5"):
            proc = _run_sh(SPEC="dspark", NUM_SPECULATIVE_TOKENS=bad, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertNotEqual(proc.returncode, 0, bad)
        for k in ("6", "10"):
            proc = _run_sh(SPEC="dspark", NUM_SPECULATIVE_TOKENS=k, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(f"spec_tokens={k}", proc.stdout)

    def test_validate_only_spec_tokens_in_block_pass(self) -> None:
        for k in ("1", "3", "5"):
            proc = _run_sh(SPEC="dspark", NUM_SPECULATIVE_TOKENS=k, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(f"spec_tokens={k}", proc.stdout)

    def test_validate_only_capture_sizes_follow_k_and_seqs(self) -> None:
        cases = {
            ("3", "4"): "[1,3,4,6,8,9,12,16]",
            ("3", "2"): "[1,3,4,6,8]",
            ("5", "2"): "[1,5,6,10,12]",
            ("2", "2"): "[1,2,3,4,6]",
            ("3", "1"): "[1,3,4]",
        }
        for (k, seqs), sizes in cases.items():
            proc = _run_sh(NUM_SPECULATIVE_TOKENS=k, MAX_NUM_SEQS=seqs, NUM_SPECULATIVE_TOKENS_PER_BATCH="0")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(f'"cudagraph_capture_sizes":{sizes}', proc.stdout, (k, seqs))
        # Turning on DSV41_SHORT_PROMPT_GRAPH_SIZE=32 adds the optional T=32 short-prompt graph.
        proc = _run_sh(NUM_SPECULATIVE_TOKENS="3", MAX_NUM_SEQS="4", NUM_SPECULATIVE_TOKENS_PER_BATCH="0",
                       DSV41_SHORT_PROMPT_GRAPH_SIZE="32")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"cudagraph_capture_sizes":[1,3,4,6,8,9,12,16,32]', proc.stdout)
        explicit = '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2]}'
        proc = _run_sh(COMPILATION_CONFIG=explicit)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(f"compilation_config={explicit}", proc.stdout)

    def test_targeted_graph_concurrency_keeps_c1_c4_c8_c16_without_a_cap(self) -> None:
        # Uniform k=5 uses eager execution at C8 and C16. MAX_NUM_SEQS remains independent.
        want = '"cudagraph_capture_sizes":[1,5,6,10,12,15,18,20,24]'
        for seqs in ("16", "32", "256", "1024"):
            proc = _run_sh(MAX_NUM_SEQS=seqs)
            self.assertEqual(proc.returncode, 0, (seqs, proc.stderr))
            self.assertIn(f"seqs={seqs}", proc.stdout)
            self.assertIn(want, proc.stdout, seqs)
        # The priority list is overridable; s beyond MAX_NUM_SEQS is ignored.
        proc = _run_sh(MAX_NUM_SEQS="16", DSV41_GRAPH_CONCURRENCY="1,4,8,16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"cudagraph_capture_sizes":[1,5,6,20,24]', proc.stdout)
        proc = _run_sh(MAX_NUM_SEQS="8")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"cudagraph_capture_sizes":[1,5,6,10,12,15,18,20,24]', proc.stdout)
        # Empty (unset) falls back to the recipe default; spaces are stripped, so a spaced
        # list is valid. Malformed entries are refused loudly.
        self.assertEqual(_run_sh(DSV41_GRAPH_CONCURRENCY="").returncode, 0)
        self.assertEqual(_run_sh(DSV41_GRAPH_CONCURRENCY="1-4,8,16 ").returncode, 0)
        for bad in (" ", "0", "abc", "4-2", "1,,4"):
            proc = _run_sh(DSV41_GRAPH_CONCURRENCY=bad)
            self.assertNotEqual(proc.returncode, 0, bad)
            self.assertTrue(proc.stderr.strip(), bad)
        # A priority list above MAX_NUM_SEQS leaves no graph targets.
        # Keep the requested scheduler slots and fall back on both ranks.
        container_env, dry_run, image_and_args = _harness()
        res = dry_run(MAX_NUM_SEQS="4", DSV41_GRAPH_CONCURRENCY="8,16", DSV41_PRIORITY_GRAPHS="1")
        self.assertEqual(res["returncode"], 0, res["stderr"])
        self.assertIn("Using eager execution", res["stderr"])
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            self.assertEqual(args[args.index("--max-num-seqs") + 1], "4")
            self.assertIn("--enforce-eager", args)
            self.assertNotIn("--compilation-config", args)
            self.assertEqual(container_env(res[role])["DSV41_PRIORITY_GRAPHS"], "0")

    def test_prefill_sharing_accepts_nonnegative_counts(self) -> None:
        self.assertEqual(_run_sh(DSV41_SCHED_PREFILL_CAP="100", DSV41_SCHED_DECODE_STEPS="9").returncode, 0)
        for knob in ("DSV41_SCHED_PREFILL_CAP", "DSV41_SCHED_DECODE_STEPS"):
            for bad in ("-1", "abc"):
                proc = _run_sh(**{knob: bad})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(knob, proc.stderr)

    def test_large_exl3_widths_are_eager_without_capping_concurrency(self) -> None:
        for seqs, k, targets in (("128", "5", "1-4,8,16"), ("1024", "1", "1,16,17,32,1024"),
                                 ("16", "5", "8,16"), ("256", "9", "1-4,16,128")):
            with self.subTest(seqs=seqs, k=k, targets=targets):
                proc = _run_sh(MAX_NUM_SEQS=seqs, NUM_SPECULATIVE_TOKENS=k,
                               DSV41_GRAPH_CONCURRENCY=targets, DSV41_SHORT_PROMPT_GRAPH_SIZE="33")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(f"seqs={seqs}", proc.stdout)
                self.assertIn("run eager", proc.stderr)
                raw = proc.stdout.split("compilation_config=", 1)[1].split(" spec_config=", 1)[0]
                sizes = json.loads(raw)["cudagraph_capture_sizes"]
                self.assertIn(1, sizes)
                self.assertLessEqual(max(sizes), 32)
                if k == "1":
                    self.assertIn(32, sizes)
                if targets == "8,16":
                    self.assertEqual(sizes, [1])

    def test_per_batch_tiers_keep_verify_width_inside_p2b_wide_rows(self) -> None:
        # Lead strategy: 1-2:5,3-4:3,5-8:2,9-16:1 with per-batch draft. Verify widths are
        # 6,16,24,32 at C1,C4,C8,C16 (all <= P2B_WIDE_ROWS=32); the tail above 16 carries k=1.
        tiers = "1-2:5,3-4:3,5-8:2,9-16:1"
        proc = _run_sh(MAX_NUM_SEQS="128", NUM_SPECULATIVE_TOKENS_PER_BATCH=tiers, DSV41_DSPARK_PER_BATCH_DRAFT="1",
                       DSV41_GRAPH_CONCURRENCY="1-4,8,16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("seqs=128", proc.stdout)
        self.assertIn('"cudagraph_capture_sizes":[1,2,3,4,5,6,8,9,10,12,16,24,32]', proc.stdout)
        self.assertIn('"num_speculative_tokens_per_batch_size":[[1,2,5],[3,4,3],[5,8,2],[9,16,1]]',
                      proc.stdout)
        proc = _run_sh(MAX_NUM_SEQS="128", NUM_SPECULATIVE_TOKENS_PER_BATCH=tiers, DSV41_DSPARK_PER_BATCH_DRAFT="1",
                       DSV41_GRAPH_CONCURRENCY="1,4,8,16")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"cudagraph_capture_sizes":[1,2,3,4,5,6,8,12,16,24,32]', proc.stdout)
        # A tier list may stop early: its last k holds through MAX_NUM_SEQS.
        short = _run_sh(NUM_SPECULATIVE_TOKENS_PER_BATCH="1-2:5,3-4:3", MAX_NUM_SEQS="16")
        long = _run_sh(NUM_SPECULATIVE_TOKENS_PER_BATCH="1-2:5,3-16:3", MAX_NUM_SEQS="16")
        self.assertEqual(short.returncode, 0, short.stderr)
        self.assertEqual(long.returncode, 0, long.stderr)
        want = '"cudagraph_capture_sizes":[1,4,5,6,8,9,10,12,16]'
        self.assertIn(want, short.stdout)
        self.assertIn(want, long.stdout)

    def test_kv_pin_and_util_aliases_stop_before_launch(self) -> None:
        # e23 accepts unique argparse prefixes and normalizes mixed spellings.
        for flag in ("--kv-cache-mem 6G", "--kv_cache-memory=6G",
                     "--kv-cache_memory-byte 6G", "--kv-cache-memory-bytes=6G",
                     "--gp 0.95", "--gpu_memory-utilization=0.95"):
            with self.subTest(flag=flag):
                result = _run_sh(KV_CACHE_MEMORY="402653184", EXTRA_ARGS="--disable-log-stats " + flag)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("EXTRA_ARGS", result.stderr)
        for pin, pre in (("0", "0"), ("-1", "0"), ("18446744073709551617", "0"),
                         ("402653184", "402653185"), ("402653184", "bogus")):
            with self.subTest(pin=pin, pre=pre):
                result = _run_sh(KV_CACHE_MEMORY=pin, DSV41_KV_PREALLOC_BYTES=pre)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("KV_CACHE_MEMORY", result.stderr)

    def test_kv_pin_reaches_both_ranks_with_unrelated_arguments(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        extras = "--kv-cache-metrics --kv_cache_metrics_sample=0.1 --num-gpu-blocks-override 8000"
        pin = "402653184"
        result = dry_run(KV_CACHE_MEMORY=pin, EXTRA_ARGS=extras)
        self.assertEqual(result["returncode"], 0, result["stderr"])
        for rank in ("head", "worker"):
            env = container_env(result[rank])
            args = image_and_args(result[rank])[1]
            self.assertEqual(env["KV_CACHE_MEMORY"], pin)
            self.assertEqual(args[args.index("--kv-cache-memory") + 1], pin)
            self.assertEqual(list(args[-len(extras.split()):]), extras.split())

    def test_early_kv_reservation_accounts_for_multimodal_ipc_before_allocating(self) -> None:
        import sys
        from types import SimpleNamespace as NS
        from unittest.mock import Mock, patch

        guard = _load_tool("docker/patch/kv_prealloc.py", "kv_prealloc")
        pin = 6 << 30
        remaining = pin - (1 << 30)
        ipc = Mock(return_value=remaining)
        zeros = Mock()

        class Worker:
            def load_model(self):
                return "loaded"

            def initialize_from_config(self, plan):
                raise AssertionError("the IPC test stops before initialization")

        w = Worker()
        w.cache_config = NS(kv_cache_memory_bytes=pin)
        w.model_config = NS(multimodal_config=object())
        w.parallel_config = NS(_api_process_count=2)
        w.device = "cuda"
        w.rank = 0
        modules = {"torch": NS(zeros=zeros, int8=object(), cuda=NS(current_stream=Mock())),
                   "vllm.v1.worker": NS(gpu_worker=NS(Worker=Worker)),
                   "vllm.multimodal.gpu_ipc_memory": NS(reserve_mm_ipc_gpu_memory=ipc)}
        with patch.object(guard, "_binding", return_value=object()), \
                patch.object(guard, "_weight_floor", return_value=95 << 30), \
                patch.object(guard, "_bind_admission"), \
                patch.object(guard, "_available", return_value=110 << 30), \
                patch.dict(sys.modules, modules), patch.dict(os.environ, {
            "KV_CACHE_MEMORY": str(pin), guard.ENV_BYTES: str(pin), "DSV41_UMA_SOFT_GIB": "4",
        }):
            self.assertEqual(guard.install(), "armed")
            with self.assertRaisesRegex(RuntimeError, "post-IPC"):
                w.load_model()
            ipc.assert_called_once_with(pin, w.model_config.multimodal_config, 2)
            with patch.object(w.cache_config, "kv_cache_memory_bytes", pin * 2):
                with self.assertRaisesRegex(RuntimeError, "differs from KV_CACHE_MEMORY"):
                    w.load_model()
            zeros.assert_not_called()
            os.environ[guard.ENV_BYTES] = str(remaining)
            self.assertEqual(w.load_model(), "loaded")
            zeros.assert_called_once_with(remaining, dtype=modules["torch"].int8, device="cuda")

    def test_stock_kv_budget_checks_actual_backing_per_rank(self) -> None:
        from types import SimpleNamespace as NS
        from unittest.mock import Mock, patch

        guard = _load_tool("docker/patch/kv_prealloc.py", "kv_prealloc")
        pin = 6 << 30
        cfg = NS(cache_config=NS(kv_cache_memory_bytes=pin))
        def plan(size):
            return NS(kv_cache_tensors=[NS(size=size)] * 54)

        def check(sizes, limits, pre=0):
            plans = [plan(size) for size in sizes]
            kvu = NS(get_kv_cache_configs=Mock(return_value=plans))
            guard.install_budget_guard(kvu, pin)
            with patch.dict(os.environ, {guard.ENV_BYTES: str(pre)}):
                self.assertIs(kvu.get_kv_cache_configs(cfg, [{}, {}], limits), plans)

        used = pin // 46080 * 46080
        check([used, used], [pin, pin], pin)
        check([used // 2] * 2, [pin, used // 2])  # valid smaller block override
        with self.assertRaisesRegex(RuntimeError, "rank 1"):
            check([used, used], [pin, used - 1])
        with self.assertRaisesRegex(RuntimeError, "rank 0"):
            check([used + 46080] * 2, [pin, pin])
        with self.assertRaisesRegex(RuntimeError, "cannot be reused"):
            check([used // 2] * 2, [pin, pin], pin)
        cfg.cache_config.kv_cache_memory_bytes = pin * 2
        with self.assertRaisesRegex(RuntimeError, "differs from KV_CACHE_MEMORY"):
            check([used, used], [pin, pin])

    def test_validate_only_does_not_charge_a_nominal_pin_with_a_smaller_override(self) -> None:
        # The engine prices the actual block count after any IPC reservation.
        proc = _run_sh(KV_CACHE_MEMORY="27917287424", DSV41_KV_PREALLOC_BYTES="0",
                       EXTRA_ARGS="--num-gpu-blocks-override 81555")
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_validate_only_refuses_window_above_1m(self) -> None:
        proc = _run_sh(MAX_MODEL_LEN="2097152")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot hold --max-model-len", proc.stderr)

    def test_validate_only_refuses_native_quant(self) -> None:
        proc = _run_sh(QUANTIZATION="fp8")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("EXL3", proc.stderr)

    def test_validate_only_refuses_engram_resident(self) -> None:
        proc = _run_sh(DSV41_ENGRAM_DISK="0")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Engram", proc.stderr)

    def test_image_default_is_the_readme_build_tag(self) -> None:
        env = _recipe()["serve"]["env"]
        self.assertEqual(env["IMAGE"], IMAGE_TAG)
        self.assertEqual(_recipe()["image"]["local_tag"], IMAGE_TAG)
        self.assertIn(f"docker build -f docker/Dockerfile -t {IMAGE_TAG} docker", _read("README.md"))
        self.assertIn('LABEL dsv41.recipe.patches="', _read("docker/Dockerfile"))
        self.assertIn('"dsv41.recipe.patches"', _func_body(_read("run.sh"), "ensure_image"))

    def test_image_without_recipe_label_warns_but_boots(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stderr"])
        self.assertIn("WARNING", res["stderr"])
        self.assertIn("dsv41.recipe.patches", res["stderr"])
        res = dry_run(STUB_IMAGE_LABELS='{"dsv41.recipe.patches":"x"}')
        self.assertEqual(res["returncode"], 0, res["stderr"])
        self.assertNotIn("dsv41.recipe.patches", res["stderr"])

    def test_defaults_match_pinned_1214_recipe(self) -> None:
        """Check the actual docker argv and env against the 1214 source of truth."""
        boot = _recipe()["serve"]["env"]
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        image, args = image_and_args(res["head"])
        effective = container_env(res["head"])
        # The API gateway: its container's env, and whether run.sh started it.
        effective.update(container_env(res["gateway"] or []), API_GATEWAY="1" if res["gateway"] else "0")
        effective.update(
            IMAGE=image,
            SNAPSHOT_SHA=Path(args[1]).name,
            MAX_NUM_BATCHED_TOKENS=args[args.index("--max-num-batched-tokens") + 1],
            KV_CACHE_MEMORY=args[args.index("--kv-cache-memory") + 1],
            MAX_MODEL_LEN=args[args.index("--max-model-len") + 1],
            MAX_NUM_SEQS=args[args.index("--max-num-seqs") + 1],
            MM_PROCESSOR_CACHE_GB=args[args.index("--mm-processor-cache-gb") + 1],
            PREFIX_CACHE_RETENTION_INTERVAL=args[args.index("--prefix-cache-retention-interval") + 1],
            UTIL=args[args.index("--gpu-memory-utilization") + 1],
            COMPILATION_CONFIG=args[args.index("--compilation-config") + 1],
            NUM_SPECULATIVE_TOKENS=str(
                json.loads(args[args.index("--speculative-config") + 1])["num_speculative_tokens"]
            ),
            NUM_SPECULATIVE_TOKENS_PER_BATCH=",".join(
                f"{lo}-{hi}:{k}" for lo, hi, k in json.loads(args[args.index("--speculative-config") + 1]).get(
                    "num_speculative_tokens_per_batch_size", [])
            ) or "0",
        )
        tested = {
            "IMAGE", "SNAPSHOT_SHA", "API_GATEWAY", "MAX_NUM_BATCHED_TOKENS", "KV_CACHE_MEMORY",
            "MAX_MODEL_LEN", "MAX_NUM_SEQS", "MM_PROCESSOR_CACHE_GB", "PREFIX_CACHE_RETENTION_INTERVAL",
            "UTIL", "NUM_SPECULATIVE_TOKENS", "NUM_SPECULATIVE_TOKENS_PER_BATCH",
        }
        tested.update(name for name in boot if name.startswith(("DSV41_", "NCCL_")))
        # The short-prompt override is consumed while constructing COMPILATION_CONFIG.
        tested.remove("DSV41_SHORT_PROMPT_GRAPH_SIZE")
        self.assertEqual(boot["DSV41_SHORT_PROMPT_GRAPH_SIZE"], "0")
        self.assertEqual(json.loads(effective["COMPILATION_CONFIG"])["cudagraph_capture_sizes"],
                         [1, 5, 6, 10, 12, 15, 18, 20, 24])
        for name in sorted(tested):
            self.assertEqual(effective.get(name), boot[name], name)

    def test_force_unsafe_defaults_are_off(self) -> None:
        env = _recipe()["serve"]["env"]
        for name in ("FORCE_UNSAFE_CTX", "FORCE_UNSAFE_ENGRAM", "FORCE_UNSAFE_QUANT"):
            self.assertEqual(env[name], "0", name)

    def test_patch_sources_compile_without_warnings(self) -> None:
        import warnings

        for path in sorted((ROOT / "docker/patch").glob("*.py")):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                compile(path.read_text(), str(path), "exec")

    def test_gitignore_run_state(self) -> None:
        self.assertIn(".run-state/", _read(".gitignore"))

    def test_smoke_requires_content(self) -> None:
        smoke = _read("smoke_chat.py")
        self.assertIn("choices", smoke)
        self.assertIn("content", smoke)
        self.assertIn("thinking", smoke)

    def test_smoke_vision_uses_image_url(self) -> None:
        smoke = _read("smoke_vision.py")
        self.assertIn("image_url", smoke)
        self.assertIn(SERVED_NAME, smoke)
        self.assertIn("is not a multimodal model", smoke)
        self.assertNotIn("from PIL", smoke)
        self.assertNotIn("import PIL", smoke)

    def test_parsers_are_v41(self) -> None:
        run = _read("run.sh")
        self.assertIn("--tokenizer-mode deepseek_v41", run)
        self.assertIn("--tool-call-parser deepseek_v41", run)
        self.assertIn("--reasoning-parser deepseek_v41", run)
        self.assertIn('"thinking":false', run)
        self.assertIn('VLLM_PLUGINS=vllm_exl3', run)
        self.assertIn("--quantization", run)
        self.assertIn("--entrypoint vllm", run)
        serve_idx = run.find("--entrypoint vllm")
        self.assertIn("serve", run[serve_idx : serve_idx + 400])
        self.assertIn('BLOCK_SIZE="${BLOCK_SIZE:-64}"', run)
        spec = _recipe()["serve"]["env"]["SPEC"]
        self.assertIn(f'SPEC="${{SPEC:-{spec}}}"', run)
        self.assertEqual(spec, "dspark")
        k = _recipe()["serve"]["env"]["NUM_SPECULATIVE_TOKENS"]
        self.assertEqual(k, "5")
        self.assertIn(f'NUM_SPECULATIVE_TOKENS="${{NUM_SPECULATIVE_TOKENS:-{k}}}"', run)
        self.assertIn('ENFORCE_EAGER="${ENFORCE_EAGER:-0}"', run)
        self.assertIn('LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"', run)
        self.assertIn("enable_flashinfer_autotune", run)
        self.assertIn("enable_jit_warmup", run)

    def test_dspark_default_draft_sample_method_is_greedy(self) -> None:
        run = _read("run.sh")
        self.assertIn('"draft_sample_method":"greedy"', run)
        self.assertNotIn('"draft_sample_method":"probabilistic"', run)

    def test_dspark_refuses_greedy_proposals_verified_as_softmax(self) -> None:
        for value in ("1", "01"):
            proc = _run_sh(DSV41_DSPARK_SOFTMAX_VERIFY=value)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("DSV41_DSPARK_SOFTMAX_VERIFY", proc.stderr)
            self.assertIn("biases sampled output", proc.stderr)
        self.assertNotIn("DSV41_DSPARK_SOFTMAX_VERIFY", _forward_envs())
        for value in ("", "0"):
            proc = _run_sh(DSV41_DSPARK_SOFTMAX_VERIFY=value)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('"draft_sample_method":"greedy"', proc.stdout)

    def test_default_language_model_only_is_off(self) -> None:
        self.assertEqual(_recipe()["serve"]["env"]["LANGUAGE_MODEL_ONLY"], "0")
        run = _read("run.sh")
        body = _func_body(run, "start_local")
        self.assertIn('lm_args+=(--language-model-only)', body)
        self.assertIn('LANGUAGE_MODEL_ONLY" == "1"', body)
        self.assertIn("LANGUAGE_MODEL_ONLY", _forward_envs())
        self.assertIn('--mm-encoder-tp-mode', body)
        self.assertIn('MM_ENCODER_TP_MODE', body)
        proc = _run_sh()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("lm_only=0", proc.stdout)
        self.assertNotIn("--language-model-only", proc.stdout)

    def test_default_prefill_batch_is_6144_and_hub_rev_is_mcg_1214(self) -> None:
        env = _recipe()["serve"]["env"]
        self.assertEqual(env["MAX_NUM_BATCHED_TOKENS"], "6144")
        self.assertEqual(env["MM_ENCODER_TP_MODE"], "data")
        self.assertEqual(env["SNAPSHOT_SHA"], HUB_REV)
        self.assertEqual(env["MODEL"], HUB_MODEL)
        self.assertEqual(env["SERVED_NAME"], SERVED_NAME)
        self.assertRegex(HUB_REV, r"^[0-9a-f]{40}$")
        self.assertIn("MCG", _recipe()["model"]["quant"])
        self.assertNotIn("MUL1", _recipe()["model"]["quant"])
        run = _read("run.sh")
        self.assertIn('MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-6144}"', run)
        self.assertIn('MM_ENCODER_TP_MODE="${MM_ENCODER_TP_MODE:-data}"', run)
        row = _defaults_row("`--max-num-batched-tokens`")
        self.assertIn("6144", row)
        self.assertIn("data", _defaults_row("`--mm-encoder-tp-mode`"))
        readme = _read("README.md")
        self.assertIn("`2048` is the override", readme)
        self.assertIn(f"hf download {HUB_MODEL} --revision {HUB_REV}", readme)

    def test_concurrency_defaults(self) -> None:
        """Keep scheduler slots distinct from residency and graph targets."""
        env = _recipe()["serve"]["env"]
        self.assertEqual(env["MAX_NUM_SEQS"], "4")
        self.assertEqual(env["DSV41_GRAPH_CONCURRENCY"], "1-4")
        self.assertEqual(env["MAX_MODEL_LEN"], "500000")
        self.assertEqual(env["MAX_NUM_BATCHED_TOKENS"], "6144")
        self.assertEqual(env["DSV41_KV_PACKED_GROUPS"], "1")
        self.assertEqual(env["DSV41_INDEXER_EXPANDED_TABLE_LAZY"], "1")
        self.assertEqual(env["DSV41_SWA_META_BATCHED"], "1")
        self.assertEqual(env["DSV41_SWA_META_FUSED"], "1")  # the batched path rides on it
        self.assertEqual(env["MM_PROCESSOR_CACHE_GB"], "0.25")
        self.assertEqual(env["PREFIX_CACHE_RETENTION_INTERVAL"], "4096")
        self.assertEqual(int(env["PREFIX_CACHE_RETENTION_INTERVAL"]) % 128, 0)  # scheduler block 128
        self.assertEqual(_defaults_row("`--max-num-seqs`"), "| `--max-num-seqs` | 4 |")
        self.assertEqual(_defaults_row("`--max-model-len`"), "| `--max-model-len` | 500000 |")
        self.assertIn("DSV41_KV_PACKED_GROUPS=1", _defaults_row("KV cache groups"))

    def test_four_long_windows_and_explicit_wider_scheduler_on_both_ranks(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        for slots in (None, 8, 16, 128):
            with self.subTest(slots=slots):
                result = dry_run(**({} if slots is None else {"MAX_NUM_SEQS": str(slots)}))
                self.assertEqual(result["returncode"], 0, result["stderr"])
                for rank in ("head", "worker"):
                    _, args = image_and_args(result[rank])
                    for flag, value in (("--max-num-seqs", slots or 4), ("--max-model-len", 500000),
                                        ("--max-num-batched-tokens", 6144), ("--kv-cache-memory", int(RELEASE_KV_CACHE_MEMORY))):
                        self.assertEqual(args[args.index(flag) + 1], str(value))
                    env = container_env(result[rank])
                    self.assertEqual(env["DSV41_ENGRAM_RMAX"], str(slots or 4))
                    self.assertEqual(env["DSV41_ENGRAM_PREFETCH_CAP"], str((slots or 4) * 6))

    def test_mm_cache_and_prefix_retention_flags_reach_both_ranks(self) -> None:
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            want_mm_cache = "0.25" if role == "head" else "0"
            self.assertEqual(args[args.index("--mm-processor-cache-gb") + 1], want_mm_cache, role)
            self.assertEqual(args[args.index("--prefix-cache-retention-interval") + 1], "4096", role)
            env = container_env(res[role])
            self.assertEqual(env["DSV41_KV_PACKED_GROUPS"], "1", role)
            self.assertEqual(env["DSV41_SWA_META_BATCHED"], "1", role)
        res = dry_run(MM_PROCESSOR_CACHE_GB="2", PREFIX_CACHE_RETENTION_INTERVAL="8192")
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            want_mm_cache = "2" if role == "head" else "0"
            self.assertEqual(args[args.index("--mm-processor-cache-gb") + 1], want_mm_cache, role)
            self.assertEqual(args[args.index("--prefix-cache-retention-interval") + 1], "8192", role)
        # An empty value keeps the default (generated block); 0 is vLLM's own default policy.
        res = dry_run(LANGUAGE_MODEL_ONLY="1", PREFIX_CACHE_RETENTION_INTERVAL="0")
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            self.assertNotIn("--mm-processor-cache-gb", args, role)
            self.assertEqual(args[args.index("--prefix-cache-retention-interval") + 1], "0", role)
        self.assertIn("MM_PROCESSOR_CACHE_GB", _worker_config())
        self.assertIn("PREFIX_CACHE_RETENTION_INTERVAL", _worker_config())

    def test_api_parity_serve_defaults_reach_both_ranks(self) -> None:
        """api-parity 2/5: serve defaults that move toward the DeepSeek API, the same on both ranks.

        No default effort (thinking on without one gets the encoder's high, 75, the API default),
        tool_choice "none" renders no tools, xgrammar pinned (under auto, a first json_schema that falls
        back to guidance breaks every later required or named tool_choice until restart), cached-token
        usage, and the API's 16 stop strings (vLLM's default is 4).
        """
        self.assertEqual(_recipe()["serve"]["env"]["VLLM_MAX_STOP_STRINGS"], "16")
        container_env, dry_run, image_and_args = _harness()
        res = dry_run()
        self.assertEqual(res["returncode"], 0, res["stdout"] + res["stderr"])
        for role in ("head", "worker"):
            _, args = image_and_args(res[role])
            self.assertEqual(json.loads(args[args.index("--default-chat-template-kwargs") + 1]), {"thinking": False}, role)
            self.assertEqual(json.loads(args[args.index("--structured-outputs-config") + 1]), {"backend": "xgrammar"}, role)
            self.assertIn("--exclude-tools-when-tool-choice-none", args, role)
            self.assertIn("--enable-prompt-tokens-details", args, role)
            self.assertEqual(container_env(res[role])["VLLM_MAX_STOP_STRINGS"], "16", role)
        res = dry_run(VLLM_MAX_STOP_STRINGS="4")
        for role in ("head", "worker"):
            self.assertEqual(container_env(res[role])["VLLM_MAX_STOP_STRINGS"], "4", role)
        self.assertIn("`high` (75)", _defaults_row("Default thinking"))
        self.assertIn("`VLLM_MAX_STOP_STRINGS=16`", _defaults_row("Stop strings"))

    def test_default_kv_cache_memory_is_the_release_pool(self) -> None:
        self.assertEqual(_recipe()["serve"]["env"]["KV_CACHE_MEMORY"], RELEASE_KV_CACHE_MEMORY)
        self.assertIn(
            f'KV_CACHE_MEMORY="${{KV_CACHE_MEMORY:-{RELEASE_KV_CACHE_MEMORY}}}"', _read("run.sh")
        )
        self.assertIn(RELEASE_KV_CACHE_MEMORY, _defaults_row("`--kv-cache-memory`"))

    def test_locator_prefers_refs_commit_over_named_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            hub = _hub(cache)
            commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            (hub / "refs").mkdir(parents=True)
            (hub / "refs" / HUB_REV).write_text(commit + "\n")
            named = hub / "snapshots" / HUB_REV
            named.mkdir(parents=True)
            (named / "config.json").write_text("{}")
            snap = hub / "snapshots" / commit
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}")
            proc = _resolve(str(cache))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), str(snap))

    def test_locator_falls_back_to_named_snapshot_when_refs_absent(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            hub = _hub(cache)
            named = hub / "snapshots" / HUB_REV
            named.mkdir(parents=True)
            (named / "config.json").write_text("{}")
            proc = _resolve(str(cache))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), str(named))

    def test_locator_falls_back_to_named_snapshot_when_commit_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            hub = _hub(cache)
            (hub / "refs").mkdir(parents=True)
            (hub / "refs" / HUB_REV).write_text("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n")
            named = hub / "snapshots" / HUB_REV
            named.mkdir(parents=True)
            (named / "config.json").write_text("{}")
            proc = _resolve(str(cache))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), str(named))

    def test_resolve_snapshot_only_exits_1_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            proc = _resolve(d)
            self.assertEqual(proc.returncode, 1)
            self.assertTrue(proc.stderr.strip())
            self.assertFalse(proc.stdout.strip())


class PublishPackTests(unittest.TestCase):
    def test_allow_keeps_1214_encoding_and_omits_non_serve_trees(self) -> None:
        pub = _load_tool("tools/publish_pack.py", "publish_pack")
        for bad in ("inference/", "evaluation/", "assets/", "README.md"):
            self.assertNotIn(bad, pub.ALLOW)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            (src / "config.json").write_text("{}")
            (src / "LICENSE").write_text("MIT")
            (src / "tokenizer.json").write_text("{}")
            (src / "model-00001-of-00048.safetensors").write_bytes(b"x")
            for rel in (
                "README.md",
                "inference/run.py",
                "encoding/encoding.py",
                "build-1214-manifest.json",
                "evaluation/eval.py",
                "assets/logo.png",
            ):
                path = src / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("official")
            allowed = {p.relative_to(src).as_posix() for p in pub.iter_allowed(src)}
        self.assertEqual(
            allowed,
            {"config.json", "LICENSE", "tokenizer.json", "model-00001-of-00048.safetensors",
             "encoding/encoding.py", "build-1214-manifest.json"},
        )


class ReadmeHowToTests(unittest.TestCase):
    def test_readme_stranger_serve_path(self) -> None:
        readme = _read("README.md")
        pack = _recipe()["links"]["pack"]
        self.assertEqual(pack, HUB_PACK_URL)
        self.assertIn(pack, readme)
        self.assertIn("git clone", readme)
        self.assertIn("hf download", readme)
        self.assertIn("docker build", readme)
        self.assertIn("./run.sh", readme)
        self.assertIn("python3 smoke_chat.py", readme)
        self.assertIn("python3 smoke_vision.py", readme)
        self.assertIn("python3 bench_decode.py", readme)
        self.assertIn("./stop.sh", readme)
        self.assertIn(f"hf download {HUB_MODEL} --revision {HUB_REV}", readme)
        self.assertIn(f"docker build -f docker/Dockerfile -t {IMAGE_TAG} docker", readme)
        self.assertIn("tools/build_pack_1214.py plan", readme)
        self.assertIn("alloc_expert_2.780.json", readme)
        self.assertIn("--hessian-mode real", readme)
        for sept in ("--codebook mul1", "2.0bpw-mul1", "assemble_pack.sh"):
            self.assertNotIn(sept, readme)
        self.assertNotIn("once published", readme)
        self.assertNotIn("docker exec dsv41-quant", readme)

    def test_readme_clone_uses_github_default_main(self) -> None:
        readme = _read("README.md")
        clones = [
            line.strip()
            for line in readme.splitlines()
            if line.strip().startswith("git clone")
        ]
        repo = _recipe()["links"]["repo"]
        self.assertEqual(clones, [f"git clone {repo}.git"])
        self.assertIn(f"cd {repo.rsplit('/', 1)[1]}", readme)
        self.assertIn("The default branch is `main`.", readme)
        self.assertNotIn("recipe/dsv41-flash-exl3", readme)

    def test_measured_prose_c1_is_a_number_with_evidence(self) -> None:
        rows = _recipe()["measured"]["decode"]["rows"]
        row = next(
            r
            for r in rows
            if r["phase"] == "prose" and str(r["concurrency"]) == "1"
        )
        decode = float(row["decode"])
        self.assertGreater(decode, 0.0)
        evidence = row.get("evidence") or ""
        self.assertTrue(evidence, "measured prose c=1 needs an evidence path")
        self.assertTrue((ROOT / evidence).is_file(), evidence)

    def test_decode_rows_must_match_successful_sampled_prose(self) -> None:
        spec = importlib.util.spec_from_file_location("render", ROOT / "kit/render.py")
        render = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(render)
        recipe = _recipe()
        self.assertEqual([r["concurrency"] for r in recipe["measured"]["decode"]["rows"]], ["1", "2", "3", "4"])
        render.check_decode(recipe, ROOT)
        render.check_decode({"measured": {"decode": {"rows": []}}}, ROOT)
        for key, value in (("domain", "code"), ("phase", "structured"), ("temperature", "0"),
                           ("thinking", "false"), ("aggregate", "inf"), ("decode", "100000"),
                           ("ttft_p50", "0"), ("run_id", "mismatch"), ("evidence", "../missing.json")):
            invalid = _recipe()
            invalid["measured"]["decode"]["rows"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                render.check_decode(invalid, ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            row = recipe["measured"]["decode"]["rows"][0]
            payload = json.loads((ROOT / row["evidence"]).read_text())
            row["evidence"] = "sample.json"
            for key, value in (("status", "failed"), ("domain", "tools"), ("temperature", 0.2),
                               ("thinking", "true"), ("thinking", False), ("levels", [])):
                (fake / row["evidence"]).write_text(json.dumps({**payload, key: value}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    render.check_decode({"measured": {"decode": {"rows": [row]}}}, fake)

    def test_generated_speculative_row_matches_recipe(self) -> None:
        spec = _recipe()["serve"]["env"]["SPEC"]
        tokens = _recipe()["serve"]["env"]["NUM_SPECULATIVE_TOKENS"]
        row = _defaults_row("Speculative")
        self.assertIn(f"`SPEC={spec}`", row)
        if spec == "none":
            self.assertNotIn("DSpark", row)
        elif spec == "dspark":
            self.assertIn("DSpark", row)
            self.assertIn(tokens, row)
        else:
            self.fail(f"unexpected SPEC={spec!r}")


if __name__ == "__main__":
    unittest.main()
