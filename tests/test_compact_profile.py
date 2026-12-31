# SPDX-License-Identifier: MIT
"""Exercise the profile and native offline validation without a GPU, SSH or Docker."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
MASK = "59286523b0e021a02b00ae12312881bd:0206200604055cc425ba60411d240008:84d000e7603a40040409008008381440"
TIERS = "1-2:5,3-4:3,5-8:2,9-16:1"


class CompactProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.copy = self.home / "checkout with spaces"
        self.profile = self.copy / "serve-compact.sh"
        (self.copy / "tools").mkdir(parents=True)
        for name in ("serve-compact.sh", "serve.sh", "run.sh",
                     "tools/kv_preflight.py", "tools/kv_capacity_model.py"):
            shutil.copy(ROOT / name, self.copy / name)
        commands = self.home / "bin"
        commands.mkdir()
        # Only the utilities used by the offline path. No service or network clients.
        for tool in ("bash", "dirname", "awk", "sort", "paste", "tr"):
            (commands / tool).symlink_to(shutil.which(tool))
        (commands / "python3").symlink_to(sys.executable)
        self.env = dict(PATH=str(commands), HOME=str(self.home), VALIDATE_ONLY="1",
                        PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")

    def invoke(self, *args, **settings):
        return subprocess.run([str(self.profile), *args], cwd=self.home,
                              env={**self.env, **settings}, capture_output=True,
                              text=True, timeout=30)

    def settings(self):
        proc = self.invoke("--settings")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.splitlines()
        for line in lines:
            self.assertRegex(line, r"^[A-Z][A-Z0-9_]*=[a-zA-Z0-9_:,.-]+$")
        mapping = dict(line.split("=", 1) for line in lines)
        self.assertEqual(len(mapping), len(lines))
        return mapping

    def validate(self, **updates):
        proc = self.invoke(**updates)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("preflight unavailable", proc.stderr)
        self.assertIn("validate-only spec=dspark", proc.stdout)
        self.assertIn("quant=exl3 engram_disk=1 eager=0 lm_only=0", proc.stdout)
        self.assertNotIn("DSV41_PREFILL_EMPTY_CACHE_TOKENS", proc.stderr)
        self.assertFalse((self.copy / ".run-state").exists())
        line = proc.stdout.split(" compilation_config=", 1)[1]
        graph, spec = map(json.loads, line.split(" spec_config=", 1))
        self.assertEqual(graph["cudagraph_mode"], "FULL_AND_PIECEWISE")
        return proc.stdout, graph["cudagraph_capture_sizes"], spec

    def test_default_profile_and_paired_forwarding(self):
        values = self.settings()
        self.assertEqual(values["DSV41_DSPARK_RESIDENT"], MASK)
        self.assertEqual([int(v, 16).bit_count() for v in MASK.split(":")], [47, 35, 30])
        for key in ("DSV41_COMPACT_UMA", "DSV41_SCHED_FAIR_PREFILL", "DSV41_PRIORITY_GRAPHS",
                    "DSV41_TRANSIENT_LM_UNPACK", "DSV41_DSPARK_AUX_ONLY", "DSV41_ASYM_EMBED",
                    "DSV41_MOE_RMIX_FIXED", "DSV41_UMA_POOL_PACING", "WARMUP", "SKIP_DOWNLOAD",
                    "API_GATEWAY", "API_LOCAL_ONLY"):
            self.assertEqual(values[key], "1", key)
        for key in ("DSV41_ENGRAM_CG_OVERLAP", "DSV41_MOE_PREFILL_FUSE_SHARED",
                    "DSV41_MOE_PREFILL_BF16_OUT", "DSV41_PREFILL_EMPTY_CACHE_TOKENS",
                    "DSV41_MOE_PREFILL_GU128", "DSV41_MOE_RMIX_FP16_DN",
                    "LANGUAGE_MODEL_ONLY", "AUTO_BUILD_IMAGE"):
            self.assertEqual(values[key], "0", key)
        self.assertEqual(values["MAX_NUM_BATCHED_TOKENS"], "2048")
        self.assertEqual(values["DSV41_UMA_SOFT_GIB"], "4")
        self.assertEqual(values["DSV41_GRAPH_CONCURRENCY"], "1,4")
        self.assertEqual(values["AUDIT"], "strict")
        self.assertTrue(set(values).isdisjoint({"DSV41_IMAGE_ID", "MAX_NUM_SEQS", "MAX_MODEL_LEN",
                                                "KV_CACHE_MEMORY", "EXTRA_ARGS", "DSV41_PATCH_DIR"}))
        run = (self.copy / "run.sh").read_text()
        shared = run.split("\nFORWARD_ENVS=(\n", 1)[1].split("\n)", 1)[0]
        shared_names = set(re.findall(r"^\s+([A-Z][A-Z0-9_]*)=", shared, re.M))
        worker = run.split("\n    worker_config=(\n", 1)[1].split("\n    )", 1)[0]
        self.assertLessEqual(set(values) - {"API_LOCAL_ONLY", "AUTO_BUILD_IMAGE"},
                             shared_names | set(worker.split()))
        self.assertIn('for name in "${worker_config[@]}" "${FORWARD_ENVS[@]%%=*}";', run)
        self.assertIn('for fwd_name in "${FORWARD_ENVS[@]%%=*}";', run)

    def test_reaches_original_launcher_and_preserves_status(self):
        values = self.settings()
        extra = dict(MAX_NUM_SEQS="16", MAX_MODEL_LEN="65536", KV_CACHE_MEMORY="402653184",
                     DSV41_GRAPH_CONCURRENCY="1-4,8,16", NUM_SPECULATIVE_TOKENS_PER_BATCH=TIERS,
                     HEAD_IP="192.0.2.7", VALIDATE_ONLY="1")
        keys = sorted(set(values) | set(extra))
        # Replace only run.sh, the final program in the chain, for this one test.
        (self.copy / "run.sh").write_text(
            '#!/usr/bin/env bash\nfor k in ' + ' '.join(keys) +
            '; do printf "%s=%s\\n" "$k" "${!k:-}"; done\nexit 37\n')
        proc = self.invoke(**extra)
        self.assertEqual(proc.returncode, 37, proc.stderr)
        self.assertEqual(dict(x.split("=", 1) for x in proc.stdout.splitlines()), {**values, **extra})

    def test_original_defaults_and_graph_fallback(self):
        text, sizes, _ = self.validate()
        self.assertIn("seqs=4 ", text)
        self.assertEqual(sizes, [1, 5, 6, 20, 24])
        for n in (1, 3, 8, 16, 17):
            text, sizes, _ = self.validate(MAX_NUM_SEQS=str(n))
            self.assertIn(f"seqs={n} ", text)
            self.assertEqual(sizes, [1, 5, 6] if n < 4 else [1, 5, 6, 20, 24])

    def test_tiered_graph_override(self):
        text, sizes, spec = self.validate(MAX_NUM_SEQS="16", NUM_SPECULATIVE_TOKENS_PER_BATCH=TIERS,
                                          DSV41_GRAPH_CONCURRENCY="1-4,8,16")
        self.assertIn("seqs=16 ", text)
        self.assertEqual(max(sizes), 32)
        self.assertEqual(spec["num_speculative_tokens_per_batch_size"],
                         [[1, 2, 5], [3, 4, 3], [5, 8, 2], [9, 16, 1]])

    def test_context_and_kv_reach_native_admission(self):
        self.validate(KV_CACHE_MEMORY="402653184", MAX_MODEL_LEN="65536")
        proc = self.invoke(KV_CACHE_MEMORY="402653184", MAX_MODEL_LEN="500000")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot admit one request", proc.stderr)

    def test_no_implicit_eager_or_override_of_safety_controls(self):
        for changes in (dict(DSV41_GRAPH_CONCURRENCY="16", MAX_NUM_SEQS="16"),
                        dict(ENFORCE_EAGER="1"), dict(DSV41_PATCH_STRICT="0"),
                        dict(ASYNC_SCHEDULING="0"), dict(FORCE_UNSAFE_CTX="1")):
            with self.subTest(changes):
                proc = self.invoke(**changes)
                self.assertNotEqual(proc.returncode, 0)
                self.assertNotIn("validate-only", proc.stdout)

    def test_explicit_tile_and_precision_conflicts_fail_before_launch(self):
        self.validate(DSV41_MOE_PREFILL_GU128="0", DSV41_MOE_RMIX_FP16_DN="0")
        for name, value in (("DSV41_MOE_PREFILL_GU128", "1"),
                            ("DSV41_MOE_PREFILL_GU128", "2"),
                            ("DSV41_MOE_RMIX_FP16_DN", "1")):
            with self.subTest(name=name, value=value):
                proc = self.invoke(**{name: value})
                self.assertEqual(proc.returncode, 2)
                self.assertIn("Conflicting " + name, proc.stderr)
                self.assertNotIn("validate-only", proc.stdout)
                self.assertFalse((self.copy / ".run-state").exists())

    def test_conflicts_and_unknown_arguments(self):
        for key in ("DSV41_DSPARK_RESIDENT", "WARMUP", "AUDIT", "API_GATEWAY", "API_LOCAL_ONLY",
                    "DSV41_UMA_SOFT_GIB", "DSV41_COMPACT_UMA", "SKIP_DOWNLOAD"):
            with self.subTest(key):
                proc = self.invoke(**{key: "private-fixture-value"})
                self.assertEqual(proc.returncode, 2)
                self.assertIn(key, proc.stderr)
                self.assertNotIn("private-fixture-value", proc.stdout + proc.stderr)
        for args in (("--unknown",), ("--settings", "--extra")):
            self.assertEqual(self.invoke(*args).returncode, 2)

    def test_sourcing_leaves_the_parent_environment_alone(self):
        proc = subprocess.run(
            ["bash", "-c", 'source "$1"; rc=$?; [[ $rc == 2 && -z ${DSV41_COMPACT_UMA+x} ]]',
             "--", str(self.profile)], env=self.env, cwd=self.home, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
