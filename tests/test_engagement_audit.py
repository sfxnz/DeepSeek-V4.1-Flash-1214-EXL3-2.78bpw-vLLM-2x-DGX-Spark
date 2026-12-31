#!/usr/bin/env python3
"""tools/engagement_audit.py on canned boot logs (CPU only)."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import engagement_audit as ea  # noqa: E402

sys.path.insert(0, str(ea.PATCH_DIR))
import dspark_per_batch_draft as tiers  # noqa: E402
import moe_prefill_tc  # noqa: E402
import rmix_audit  # noqa: E402

DEFAULT_ENV = {
    "DSV41_LMHEAD_MXFP8": "1",
    "DSV41_ENGRAM_PREFETCH": "1",
    "DSV41_ENGRAM_GATHER_V2": "1",
    "DSV41_DROP_PAGE_CACHE": "1",
    "VLLM_USE_BREAKABLE_CUDAGRAPH": "1",
    "ENFORCE_EAGER": "0",
}
# Representative lines from both ranks, including the packed gather check.
ENGAGED = """\
(Worker_TP0 pid=618) dsv41: lm_head mxfp8 enabled (b12x, (64640, 5120))
(Worker_TP0 pid=618) dsv41: engram prefetch v3 armed (ngram=4 heads=8 depth=3 layers=[0, 1])
(Worker_TP0 pid=618) [dsv41-drop-page-cache] dropped page cache of 48 shard files: MemFree 15.78GiB -> 37.55GiB
(Worker_TP0 pid=618) [woa-requant] fp8 einsum engaged: (4, 1024, 4096)
(Worker_TP0 pid=618) [woa-requant] fp8 einsum engaged: (4, 1024, 4096)
(Worker_TP0 pid=618) INFO 09-22 12:03:56 [breakable_cudagraph.py:290] Breakable CUDA graph enabled
(Worker_TP0 pid=618) dsv41: engram gather v2 self-check bit-exact (r=120)
[dsv41-prefill-empty-cache] skipped #1 (longest seq 9000, MemAvailable 3.1 GiB)
dsv41: packed indexer gather armed, prefill logits release armed, loaded capture guard verified (gather rewritten, logits rewritten)
dsv41: chat encoder 1214 parity engaged (encoding rewritten, tokenizer rewritten)
"""


class PrefixEditAuditTests(unittest.TestCase):
    def setUp(self):
        self.env = dict(DEFAULT_ENV, NNODES="2", DSV41_PREFIX_EDIT_REPLAY="1", DSV41_PATCH_STRICT="1",
                        DSV41_PREFIX_END_FALLBACK="1", DSV41_PREFILL_DSPARK_SLICE="1",
                        DSV41_DECODER_REPLAY_ROWS="4334", PREFIX_CACHE_RETENTION_INTERVAL="0",
                        DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS="256")
        self.head = ("dsv41: prefix-end fallback armed\n"
                     "(EngineCore pid=123) dsv41: prefix edit replay armed W=4334 exact_tail=2048\n"
                     "(EngineCore pid=123) dsv41: prefix edit replay validated W=4334 exact_tail=2048 "
                     "retention=0 min_tokens=256\n")
        self.draft = ("dsv41: prefix edit draft armed W=4334 exact_tail=2048\n"
                      "dsv41: prefix edit draft validated W=4334 exact_tail=2048 retention=0 min_tokens=256\n")
        self.logs = {"head": ENGAGED + self.head + self.draft, "worker": ENGAGED + self.draft}

    def test_zero_and_periodic_retention(self):
        self.assertEqual(ea.audit(self.logs, self.env), [])
        # A worker importer can arm the scheduler class but has no scheduler.
        copies = self.head.splitlines()[1] + "\n" + self.draft.splitlines()[0] + "\n"
        logs = dict(self.logs, worker=copies + self.logs["worker"])
        self.assertEqual(ea._check_prefix_edit(logs, self.env), [])
        cfg = dict(self.env, DSV41_DECODER_REPLAY_ROWS="6638", PREFIX_CACHE_RETENTION_INTERVAL="4096")
        logs = {rank: text.replace("retention=0", "retention=4096").replace("4334", "6638").replace("2048", "4352")
                for rank, text in logs.items()}
        self.assertEqual(ea._check_prefix_edit(logs, cfg), [])
        self.assertTrue(ea._check_prefix_edit(logs, self.env))

    def test_both_draft_workers_and_one_scheduler(self):
        problems = ea.audit(dict(self.logs, worker=self.logs["worker"].replace("min_tokens=256", "min_tokens=64")),
                            self.env)
        self.assertTrue(any("worker: expected one dsv41: prefix edit draft validated" in p for p in problems))
        for rank in ("head", "worker"):
            self.assertTrue(ea._check_prefix_edit({rank: self.logs[rank]}, self.env))
            for line in self.logs[rank].splitlines():
                if "dsv41: prefix edit " in line:
                    changed = dict(self.logs, **{rank: self.logs[rank].replace(line, "")})
                    self.assertTrue(ea._check_prefix_edit(changed, self.env), (rank, line))
        self.assertTrue(ea._check_prefix_edit(dict(self.logs, worker=self.logs["head"]), self.env))
        self.assertTrue(ea._check_prefix_edit(dict(self.logs, head=self.logs["worker"]), self.env))
        self.assertTrue(ea._check_prefix_edit(dict(self.logs, worker=ENGAGED, gateway=self.draft), self.env))
        self.assertTrue(ea._check_prefix_edit(self.logs, DEFAULT_ENV))
        self.assertEqual(ea._check_prefix_edit({"head": ENGAGED, "worker": ENGAGED}, DEFAULT_ENV), [])

    def test_reject_mismatched_or_ambiguous_receipts(self):
        for rank, text in self.logs.items():
            for key, bad in (("W=4334", "W=43340"), ("exact_tail=2048", "exact_tail=2049"),
                             ("retention=0", "retention=128"), ("min_tokens=256", "min_tokens=2560")):
                logs = dict(self.logs, **{rank: text.replace(key, bad, 1)})
                self.assertTrue(ea._check_prefix_edit(logs, self.env), (rank, key))
            for line in text.splitlines():
                if "dsv41: prefix edit " in line:
                    extra = line if "validated" in line else line.replace("4334", "2670")
                    self.assertTrue(ea._check_prefix_edit(dict(self.logs, **{rank: text + extra}), self.env))
        backwards = "\n".join(reversed(self.draft.splitlines()))
        self.assertTrue(ea._check_prefix_edit(dict(self.logs, worker=backwards), self.env))

    def test_reject_bad_launch_settings_and_stale_patch_tree(self):
        for key, value in (("DSV41_PREFIX_EDIT_REPLAY", "2"), ("DSV41_PATCH_STRICT", "0"),
                           ("DSV41_PREFIX_END_FALLBACK", "0"), ("DSV41_PREFILL_DSPARK_SLICE", "0"),
                           ("DSV41_DECODER_REPLAY_ROWS", "2670"), ("DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS", "0"),
                           ("PREFIX_CACHE_RETENTION_INTERVAL", "128"), ("PREFIX_CACHE_RETENTION_INTERVAL", "-128"),
                           ("PREFIX_CACHE_RETENTION_INTERVAL", "257"), ("NNODES", "1"),
                           ("DSV41_KV_PACKED_GROUPS", "0"), ("BLOCK_SIZE", "128")):
            self.assertTrue(ea._check_prefix_edit(self.logs, dict(self.env, **{key: value})))
        for key in ("DSV41_DECODER_REPLAY_ROWS", "PREFIX_CACHE_RETENTION_INTERVAL",
                    "DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS"):
            self.assertTrue(ea._check_prefix_edit(self.logs, {k: v for k, v in self.env.items() if k != key}))
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("prefix_end_fallback.py", "prefill_dspark_slice.py"):
                (Path(tmp) / name).write_text('LOG_ENGAGED = "old patch"\n')
            self.assertTrue(ea._check_prefix_edit(self.logs, dict(self.env, DSV41_PATCH_DIR=tmp)))


class MarkerSourceTests(unittest.TestCase):
    def test_prefix_duplicate_recycling_requires_the_head_pool(self):
        marks = ea.markers(ea.PATCH_DIR / "prefix_recycle.py")
        armed = marks["LOG_ENGAGED"][0] + "\n"
        refused = marks["LOG_DISARMED"][0] + "\n"
        env = dict(DEFAULT_ENV, DSV41_PREFIX_RECYCLE_DUPLICATES="1")
        logs = {"head": ENGAGED, "worker": ENGAGED}
        self.assertFalse(ea.audit(logs, DEFAULT_ENV))
        self.assertTrue(ea.audit(logs, env))
        self.assertTrue(ea.audit(dict(logs, worker=ENGAGED + armed), env))
        self.assertTrue(ea.audit(dict(logs, head=ENGAGED + refused), env))
        self.assertFalse(ea.audit(dict(logs, head=ENGAGED + armed), env))

    def test_fair_prefill_requires_the_scheduler_process(self):
        markers = ea.markers(ea.PATCH_DIR / "fair_prefill.py")
        armed = markers["LOG_ENGAGED"][0] + "\n"
        refused = markers["LOG_DISARMED"][0] + " (unrecognized schedule source)\n"
        enabled = dict(DEFAULT_ENV, DSV41_SCHED_FAIR_PREFILL="1")
        plain = {"head": ENGAGED, "worker": ENGAGED}
        correct = dict(plain, head=ENGAGED + armed)
        self.assertEqual(ea.audit(plain, DEFAULT_ENV), [])
        self.assertEqual(ea.audit(correct, enabled), [])
        self.assertTrue(ea.audit(plain, enabled))
        self.assertTrue(ea.audit(dict(plain, worker=ENGAGED + armed), enabled))
        self.assertTrue(ea.audit(dict(plain, head=ENGAGED + armed + refused), enabled))

    def test_resident_receipt_required_only_when_configured(self) -> None:
        name = "dspark_resident.py"
        marker = ea.markers(ea.PATCH_DIR / name)["LOG_ENGAGED"][0]
        expected, _ = ea.expectations({"DSV41_DSPARK_RESIDENT": "0"})
        self.assertNotIn((name, marker), expected)
        expected, _ = ea.expectations({"DSV41_DSPARK_RESIDENT": ":".join(["f" * 32] * 3)})
        self.assertIn((name, marker), expected)

    def test_resident_receipts_bound_to_both_tp_ranks_and_mask_counts(self) -> None:
        mask = ":".join(f"{(1 << n) - 1:032x}" for n in (96, 64, 48))
        env = dict(DEFAULT_ENV, DSV41_DSPARK_RESIDENT=mask)
        good = {name: ENGAGED + f"dsv41: DSpark direct resident rank={rank} keep=(96, 64, 48) "
                "payload_saved_bytes=1654456320 matrices=1248\n"
                for rank, name in enumerate(("head", "worker"))}
        self.assertEqual(ea.audit(good, env), [])
        self.assertTrue(ea.audit({"head": good["head"]}, env))
        for bad in (good["head"], good["worker"] * 2, good["worker"].replace("96, 64", "64, 96"),
                    good["worker"].replace("1654456320", "0"), good["worker"].replace("1248", "1247")):
            self.assertTrue(ea.audit(dict(good, worker=bad), env))

    def test_every_marker_is_printed_by_its_patch(self) -> None:
        for name in ea.PATCHES:
            src = (ea.PATCH_DIR / name).read_text()
            found = ea.markers(ea.PATCH_DIR / name)
            self.assertIn("LOG_DISARMED", found, name)
            for key, values in found.items():
                for marker in values:
                    # Either repeat the literal or interpolate the constant directly.
                    interpolated = len(values) == 1 and "{" + key + "}" in src
                    self.assertTrue(src.count(marker) >= 2 or interpolated, f"{name}: {marker!r}")

    def test_gated_patches_define_an_engaged_marker(self) -> None:
        for name, gate in ea.PATCHES.items():
            if gate is not None:
                self.assertIn("LOG_ENGAGED", ea.markers(ea.PATCH_DIR / name), name)

    def test_gates_are_forwarded_env_names(self) -> None:
        run = (ROOT / "run.sh").read_text()
        for gate in list(ea.PATCHES.values()) + [ea.BREAKABLE_GATE, ea.GATEWAY_GATE]:
            for env in gate or {}:
                self.assertIn(f"{env}=", run, env)


GATEWAY_ENGAGED = ("dsv41-gateway: engaged deepseek-recipe 0.2.0 upstream=http://127.0.0.1:8001 "
                   "model=deepseek-ai/DeepSeek-V4.1-Flash-1214\n")


class GatewayAuditTests(unittest.TestCase):
    """API_GATEWAY=1: the gateway's own log holds its startup line; no patch marker is expected there."""

    def test_the_marker_is_the_gateways_startup_line(self) -> None:
        self.assertEqual(ea.markers(ea.GATEWAY_SRC)["LOG_ENGAGED"], ("dsv41-gateway: engaged deepseek-recipe",))
        self.assertIn('print(f"{LOG_ENGAGED} {d.__version__} upstream=', ea.GATEWAY_SRC.read_text())
        self.assertIn('logs+=("gateway=$RUN_STATE/audit-gateway-$ts.log")', (ROOT / "run.sh").read_text())

    def test_gate_on_needs_the_line_in_the_gateway_log_only(self) -> None:
        env = dict(DEFAULT_ENV, API_GATEWAY="1")
        ranks = {"head": ENGAGED, "worker": ENGAGED}
        self.assertEqual(ea.audit({**ranks, "gateway": GATEWAY_ENGAGED}, env), [])
        missing = ["gateway: missing 'dsv41-gateway: engaged deepseek-recipe' (gateway/dsv41_gateway.py)"]
        self.assertEqual(ea.audit({**ranks, "gateway": "INFO:     Uvicorn running on http://0.0.0.0:8000\n"}, env), missing)
        self.assertEqual(ea.audit(ranks, env), missing)  # no gateway log at all
        # A vLLM rank needs no gateway line, and the gateway log needs no patch marker.
        self.assertEqual(ea.audit({"head": ENGAGED, "gateway": GATEWAY_ENGAGED}, env), [])

    def test_parallel_tokenizer_requires_the_gateway_receipt(self) -> None:
        armed = "\ndsv41-gateway: parallel tokenizer armed workers="
        env = dict(DEFAULT_ENV, API_GATEWAY="1", DSV41_GATEWAY_TOKEN_WORKERS="4")
        for receipt, ok in (("", False), ("4", True), ("2", True), ("5", False),
                            ("1", False), ("3.5", False), ("4\nparallel tokenizer disabled", False)):
            logs = {"head": ENGAGED + armed + "4", "gateway": GATEWAY_ENGAGED + armed + receipt}
            self.assertEqual(not ea.audit(logs, env), ok, receipt)

    def test_gate_off_expects_no_gateway(self) -> None:
        for env in (DEFAULT_ENV, dict(DEFAULT_ENV, API_GATEWAY="0")):
            self.assertEqual(ea.audit({"head": ENGAGED}, env), [])
            self.assertEqual(ea.audit({"head": ENGAGED, "gateway": ""}, env), [])

    def test_cli_strict_fails_without_the_line(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            head, gateway = Path(d) / "head.log", Path(d) / "gateway.log"
            head.write_text(ENGAGED)
            gateway.write_text(GATEWAY_ENGAGED)
            argv = [sys.executable, str(ROOT / "tools/engagement_audit.py"), "--mode", "strict",
                    f"head={head}", f"gateway={gateway}"]
            env = dict(DEFAULT_ENV, API_GATEWAY="1", PATH="/usr/bin:/bin")
            proc = subprocess.run(argv, env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("audit ok: every expected patch engaged on head, gateway", proc.stdout)
            gateway.write_text("ModuleNotFoundError: No module named 'deepseek_recipe'\n")
            proc = subprocess.run(argv, env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertIn("WARNING audit gateway: missing 'dsv41-gateway: engaged deepseek-recipe'", proc.stderr)


class AuditTests(unittest.TestCase):
    def test_live_like_logs_pass_on_both_ranks(self) -> None:
        self.assertEqual(ea.audit({"head": ENGAGED, "worker": ENGAGED}, DEFAULT_ENV), [])

    def test_benign_prefill_skip_is_not_a_disarm(self) -> None:
        self.assertEqual(ea.audit({"head": ENGAGED}, DEFAULT_ENV), [])

    def test_transient_unpack_armed_on_both_ranks(self):
        env = dict(DEFAULT_ENV, DSV41_TRANSIENT_LM_UNPACK="1")
        armed = ENGAGED + "transient MXFP6 lm_head unpack armed\n"
        logs = {"head": armed, "worker": armed}
        self.assertEqual(ea.audit(logs, env), [])
        for rank in logs:
            problems = ea.audit({**logs, rank: ENGAGED}, env)
            self.assertEqual(len(problems), 1, problems)
            self.assertTrue(problems[0].startswith(rank))
            self.assertIn("transient MXFP6 lm_head unpack armed", problems[0])

    def test_packed_gather_requires_both_ranks(self):
        missing = ENGAGED.replace("dsv41: packed indexer gather armed", "")
        stale = ENGAGED.replace(", prefill logits release armed", "")
        for rank in ("head", "worker"):
            for text in (missing, stale, ENGAGED + "dsv41: packed indexer gather FAILED (ValueError)\n"):
                logs = {"head": ENGAGED, "worker": ENGAGED, rank: text}
                problems = ea.audit(logs, DEFAULT_ENV)
                self.assertEqual(len(problems), 1, problems)
                self.assertTrue(problems[0].startswith(rank))
                self.assertIn("packed indexer gather", problems[0])

    def test_indexer_capture_guard_receipt_cannot_move_between_ranks(self):
        marker, = ea.markers(ea.PATCH_DIR / "indexer_workspace.py")["LOG_ENGAGED"]
        old = ENGAGED.replace(", loaded capture guard verified", "")
        self.assertNotIn(marker, old)
        for stale, other in (("head", "worker"), ("worker", "head")):
            logs = {stale: old, other: ENGAGED + marker + "\n"}
            self.assertEqual(ea.audit(logs, DEFAULT_ENV),
                             [f"{stale}: missing {marker!r} (indexer_workspace.py)"])

    def test_indexer_capture_guard_uses_the_selected_patch_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            selected = Path(tmp) / "patch"
            shutil.copytree(ea.PATCH_DIR, selected, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            file = selected / "indexer_workspace.py"
            marker, = ea.markers(file)["LOG_ENGAGED"]
            override = marker + ", selected tree"
            file.write_text(file.read_text().replace(marker, override))
            env = dict(DEFAULT_ENV, DSV41_PATCH_DIR=str(selected))
            selected_log = ENGAGED.replace(marker, override)
            logs = {"head": selected_log, "worker": ENGAGED}
            self.assertEqual(ea.audit(logs, env),
                             [f"worker: missing {override!r} (indexer_workspace.py)"])
            self.assertEqual(ea.audit(dict(logs, worker=selected_log), env), [])

    def test_missing_marker_names_rank_and_patch(self) -> None:
        log = ENGAGED.replace("dsv41: lm_head mxfp8 enabled", "")
        problems = ea.audit({"head": ENGAGED, "worker": log}, DEFAULT_ENV)
        self.assertEqual(len(problems), 1, problems)
        self.assertTrue(problems[0].startswith("worker: missing"))
        self.assertIn("lmhead_mxfp8.py", problems[0])

    def test_disarm_lines_are_reported_once(self) -> None:
        bad = ENGAGED + (
            "dsv41: lm_head mxfp8 self-disarmed (no lm_head.weight_scale under /snap)\n"
            "(Worker_TP1 pid=1) dsv41: engram prefetch disabled after 3 errors: IndexError()\n"
            "dsv41: engram gather v2 DISABLED -> stock path: OSError()\n"
            "dsv41-patch FAIL swa_page_coerce: ImportError()\n"
            "dsv41-patch FAIL swa_page_coerce: ImportError()\n"
            "dsv41: drop-page-cache install skipped: ImportError()\n"
        )
        problems = ea.audit({"head": bad}, DEFAULT_ENV)
        self.assertEqual(len(problems), 5, problems)

    def test_decode_lever_off_lines_are_disarms(self) -> None:
        # Printed by docker/patch/decode_levers.py (image dry-run, scenario B).
        bad = ENGAGED + (
            "dsv41: decode lever sparse-markov FAILED, lever is OFF: ValueError('x')\n"
            "dsv41: WARNING DSV41_WOA_PREPACK=1 but this image's o_proj.py has no "
            "prepack stage; the lever is OFF. Build docker/Dockerfile.woa-prepack.\n"
        )
        problems = ea.audit({"head": bad}, DEFAULT_ENV)
        self.assertEqual(len(problems), 2, problems)

    def test_opt_in_lever_self_rejects_are_disarms(self) -> None:
        # A lever whose load self-test rejects every layer must not read "audit ok".
        bad = ENGAGED + (
            "[woa-prepack] REJECTED (ValueError('self-test not bitwise equal')); this layer "
            "keeps the fp32 scale (per-call repack)\n"
            "[dense-dg] rank0 K1024xN1792 rejected (RuntimeError('DeepGEMM E8M0 not in use')); b12x stays\n"
            "[dense-dg] rank1 K4096xN2304 armed but got QuantizedActivation input; b12x runs\n"
            "[dense-dg] rank0 K1024xN1792 armed (M<=8 via deep_gemm fp8_gemm_nt; graph capture ok at M=4)\n"
        )
        problems = ea.audit({"head": bad}, DEFAULT_ENV)
        self.assertEqual(len(problems), 3, problems)
        self.assertFalse(any("graph capture ok" in p for p in problems))

    def test_gates_off_expect_nothing(self) -> None:
        env = dict(DEFAULT_ENV, DSV41_LMHEAD_MXFP8="0", ENFORCE_EAGER="1")
        log = ENGAGED.replace("dsv41: lm_head mxfp8 enabled", "").replace("Breakable CUDA graph enabled", "")
        self.assertEqual(ea.audit({"head": log}, env), [])
        expected, _ = ea.expectations({})
        self.assertEqual([label for label, _ in expected], ["fix_o_proj_woa_fp8.py", "indexer_workspace.py", "chat_encoder_1214.py"])

    def test_schedule_failure_reports_disarm_despite_filter_only_engagement(self) -> None:
        def bad_lookup(*args, **kwargs):
            raise ValueError("invalid schedule")

        spec = SimpleNamespace(uses_dynamic_speculative_decoding=lambda: True,
                               num_speculative_tokens_per_batch_size=[])
        with redirect_stdout(io.StringIO()) as output, self.assertRaisesRegex(ValueError, "invalid schedule"):
            tiers.draft_lookup_plan(
                spec, max_num_reqs=16, k_max=5, num_query_per_req=5,
                sample_from_anchor=True, build_lookup=bad_lookup,
            )
        env = dict(DEFAULT_ENV, DSV41_DSPARK_PER_BATCH_DRAFT="1")
        log = ENGAGED + tiers.LOG_ENGAGED + " (filter-only, uniform k=5, max_num_reqs=16)\n"
        self.assertEqual(ea.audit({"head": log}, env), [])
        problems = ea.audit({"head": log + output.getvalue()}, env)
        self.assertEqual(len(problems), 1)
        self.assertIn(tiers.LOG_DISARMED, problems[0])

    def test_asymmetric_embedding_needs_complementary_rank_ownership(self) -> None:
        env = dict(DEFAULT_ENV, DSV41_ASYM_EMBED="1")
        marker = "dsv41: asymmetric input embedding verified"
        head = ENGAGED + f"{marker} rank=0 rows=[0,64) bytes=655360\n"
        worker = ENGAGED + f"{marker} rank=1 rows=[64,129280) bytes=1323171840\n"
        self.assertEqual(ea.audit({"head": head, "worker": worker}, env), [])
        for bad in ({"head": head}, {"worker": worker}, {"head": worker, "worker": head},
                    {"head": head, "worker": ENGAGED}, {"head": head + worker, "worker": worker},
                    {"head": head, "worker": worker.replace("64,129280", "65,129280")},
                    {"head": head.replace("655360", "6553600"), "worker": worker}):
            self.assertTrue(ea.audit(bad, env))

    def test_runtime_rope_needs_both_tables_on_both_ranks(self) -> None:
        env = dict(DEFAULT_ENV, DSV41_ROPE_RUNTIME="1")
        lines = [f"dsv41: runtime RoPE engaged {kind} rows=65536 native=1048576\n"
                 for kind in ("main", "compressed")]
        good = ENGAGED + "".join(lines)
        self.assertEqual(ea.audit({"head": good, "worker": good}, env), [])
        for role in ("head", "worker"):
            for missing in lines:
                logs = {"head": good, "worker": good}
                logs[role] = good.replace(missing, "")
                marker = missing.split(" rows=")[0]
                self.assertEqual(ea.audit(logs, env), [f"{role}: missing {marker!r} (rope_runtime.py)"])
        disabled = "dsv41: runtime RoPE DISABLED unsupported configuration, using native table"
        self.assertEqual(ea.audit({"head": good + disabled}, env), ["head: " + disabled])
        self.assertEqual(ea.audit({"head": ENGAGED, "worker": ENGAGED}, DEFAULT_ENV), [])

    def test_priority_graphs_need_engagement_on_each_rank(self) -> None:
        env = dict(DEFAULT_ENV, DSV41_PRIORITY_GRAPHS="1")
        good = ENGAGED + "dsv41: priority graphs engaged (target FULL 16 to 2, draft FULL 6 to 2)\n"
        self.assertEqual(ea.audit({"head": good, "worker": good}, env), [])
        bad = ENGAGED + "dsv41: priority graphs DISABLED -> no per-batch DSpark lookup\n"
        self.assertEqual(ea.audit({"head": good, "worker": bad}, env), [
            "worker: missing 'dsv41: priority graphs engaged' (priority_graphs.py)",
            "worker: dsv41: priority graphs DISABLED -> no per-batch DSpark lookup",
        ])

    def test_inproc_requires_worker_and_event_binding_on_head_only(self) -> None:
        env = dict(DEFAULT_ENV, DSV41_HEAD_INPROC="1")
        started = "dsv41: head in-process worker engaged"
        self.assertIn(ea.HEAD_WAKEUP, (ea.PATCH_DIR / "head_inproc.py").read_text())
        good = ENGAGED + started + "\n" + ea.HEAD_WAKEUP + "\n"
        self.assertEqual(ea.audit({"head": good, "worker": ENGAGED}, env), [])
        for marker in (started, ea.HEAD_WAKEUP):
            partial = good.replace(marker, "")
            self.assertEqual(ea.audit({"head": partial, "worker": good}, env), [
                f"head: missing {marker!r} (head_inproc.py)",
            ])
        disabled = "dsv41: head in-process worker DISABLED (unsupported head configuration)"
        self.assertEqual(ea.audit({"head": good + disabled}, env), ["head: " + disabled])

    def test_inline_api_requires_engine_and_worker_markers_only_on_head(self):
        env = dict(DEFAULT_ENV, DSV41_HEAD_INPROC="1", DSV41_API_INPROC="1", API_GATEWAY="1")
        engine = "dsv41: API in-process EngineCore engaged"
        worker = "dsv41: head in-process worker engaged"
        good = ENGAGED + f"{worker} pid=1 rank=0\n{ea.HEAD_WAKEUP}\n{engine} pid=1\n"
        logs = {"head": good, "worker": ENGAGED, "gateway": GATEWAY_ENGAGED}
        self.assertEqual(ea.audit(logs, env), [])
        for marker, source in ((engine, "api_inproc.py"), (worker, "head_inproc.py"),
                               (ea.HEAD_WAKEUP, "head_inproc.py")):
            partial = dict(logs, head=good.replace(marker, ""), worker=good)
            self.assertEqual(ea.audit(partial, env), [f"head: missing {marker!r} ({source})"])
        disabled = "dsv41: API in-process EngineCore DISABLED (unsupported configuration)"
        self.assertEqual(ea.audit(dict(logs, head=good + disabled), env), ["head: " + disabled])

    def test_pinned_startup_guard_requires_worker_dispatch_and_restore(self):
        env = dict(DEFAULT_ENV, DSV41_STARTUP_TP_GUARD="1")
        active = "dsv41: startup TP1 guard active for pinned KV profile"
        restored = "dsv41: startup TP1 guard restored, checked "
        worker = ENGAGED + active + "\n" + restored + "90 eager operations\n"
        self.assertEqual(ea.audit({"head": ENGAGED, "worker": worker}, env), [])
        for marker in (active, restored):
            self.assertEqual(ea.audit({"head": worker, "worker": worker.replace(marker, "")}, env), [
                f"worker: missing {marker!r} (startup_tp_guard.py)",
            ])
        empty = worker.replace("90 eager", "0 eager")
        self.assertTrue(ea.audit({"head": ENGAGED, "worker": empty}, env))

    def test_pacing_meters_both_target_ranks(self) -> None:
        env = dict(DEFAULT_ENV, DSV41_UMA_POOL_PACING="1")
        marker = "dsv41: UMA EXL3 pool metering active"
        good = ENGAGED + marker + "\n"
        self.assertEqual(ea.audit({"head": good, "worker": good}, env), [])
        for rank in ("head", "worker"):
            logs = {"head": good, "worker": good, rank: ENGAGED}
            self.assertEqual(ea.audit(logs, env), [
                f"{rank}: missing {marker!r} (uma_pool_pacing.py)",
            ])

    def test_cli_warn_exits_0_strict_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "head.log"
            log.write_text("dsv41: lm_head mxfp8 self-disarmed (no key)\n")
            argv = [sys.executable, str(ROOT / "tools/engagement_audit.py")]
            env = dict(DEFAULT_ENV, PATH="/usr/bin:/bin")
            for mode, rc in (("warn", 0), ("strict", 1), ("off", 0)):
                proc = subprocess.run(argv + ["--mode", mode, f"head={log}"], env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode, rc, (mode, proc.stderr))
                if mode != "off":
                    self.assertIn("WARNING audit head: dsv41: lm_head mxfp8 self-disarmed", proc.stderr)
            log.write_text(ENGAGED)
            proc = subprocess.run(argv + ["--mode", "strict", f"head={log}"], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("audit ok", proc.stdout)
            proc = subprocess.run(argv + ["--mode", "strict", f"worker={d}/missing.log"], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertIn("cannot read", proc.stderr)


def _pack(**q) -> dict:
    return {"quantization_config": {"quant_method": "exl3", "bits": 2, **q}}


K3_PACK = _pack(expert_bits={str(n): ([3, 3] if n < 28 else [2, 2]) for n in range(40)})
COOP = dict(DEFAULT_ENV, DSV41_P2B_COOP="2")
KBITS_PATCH = (
    'DATAFLOW_K = (2, 3, 4)\n'
    'DATAFLOW_MIXED_K = False\n'
    'LOG_ENGAGED_K = "dsv41: p2b dataflow engaged K={kgu}/{kd}"\n'
)


class KAwareTests(unittest.TestCase):
    """1017 mixed-K packs: the dataflow lever must cover every routed (K_gu, K_d) of the pack."""

    def test_pack_k_layers_prefers_expert_bits_then_layer_bits_then_bits(self) -> None:
        self.assertEqual(ea.pack_k_layers(_pack()), {(2, 2): list(range(40))})
        lb = ea.pack_k_layers(_pack(layer_bits={"0": 3, "1": 4}))
        self.assertEqual(lb[(3, 3)], [0])
        self.assertEqual(lb[(4, 4)], [1])
        self.assertEqual(len(lb[(2, 2)]), 38)
        eb = ea.pack_k_layers(_pack(layer_bits={"0": 4}, expert_bits={str(n): [3, 2] for n in range(40)}))
        self.assertEqual(eb, {(3, 2): list(range(40))})

    def test_pack_k_layers_supports_expert_bits_per_expert(self) -> None:
        ebpe = ea.pack_k_layers(_pack(expert_bits_per_expert={
            "0": {"gu": [2, 3, 4], "d": [2, 2, 3]},
        }))
        self.assertIn(0, ebpe[(2, 2)])
        self.assertIn(0, ebpe[(3, 2)])
        self.assertIn(0, ebpe[(4, 3)])
        self.assertEqual(ebpe[(2, 2)], list(range(40)))

    def test_k2_pack_on_the_k2_patch_set_is_covered(self) -> None:
        # widen_p2b_kbits.py's per-layer plugin line (LOG_ENGAGED_K) is the only per-K expectation.
        boot = [("p2b dataflow K", t.format(kgu=2, kd=2)) for t in ea.dataflow_support()["engaged_k"]]
        self.assertEqual(ea.coverage(_pack(), COOP), ([], boot))
        self.assertEqual(ea.audit({"head": ENGAGED}, COOP | {"DSV41_P2B_COOP": "0"}, K3_PACK), [])

    def test_k3_pack_without_a_k3_kernel_fails_even_with_clean_logs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "widen_p2b_dataflow.py").write_text("x = 1\n")
            problems, _ = ea.coverage(K3_PACK, COOP, Path(d))
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("K_gu/K_d=3/3 (layers 0-27)", problems[0])

    def test_the_kbits_patch_file_declares_k234_and_mixed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "widen_p2b_kbits.py").write_text("x = 1\n")
            sup = ea.dataflow_support(Path(d))
        self.assertEqual((sup["k"], sup["mixed"]), ({2, 3, 4}, True))
        mixed = _pack(expert_bits={str(n): [3, 2] for n in range(40)})
        if (ea.PATCH_DIR / "widen_p2b_kbits.py").is_file():
            self.assertEqual(ea.coverage(mixed, COOP)[0], [], "this tree's patch set covers the 1017 pack")

    def test_declared_constants_cover_k3_and_expect_per_k_lines(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "some_kernel_patch.py").write_text(KBITS_PATCH)
            sup = ea.dataflow_support(Path(d))
            self.assertEqual(sup["k"], {2, 3, 4})
            problems, expected = ea.coverage(K3_PACK, COOP, Path(d))
            self.assertEqual(problems, [])
            self.assertEqual(sorted(m for _, m in expected),
                             ["dsv41: p2b dataflow engaged K=2/2", "dsv41: p2b dataflow engaged K=3/3"])
            mixed, _ = ea.coverage(_pack(expert_bits={str(n): [3, 2] for n in range(40)}), COOP, Path(d))
            self.assertEqual(len(mixed), 1)
            self.assertIn("3/2", mixed[0])
            (Path(d) / "some_kernel_patch.py").write_text(KBITS_PATCH.replace("False", "True"))
            self.assertEqual(ea.coverage(_pack(expert_bits={str(n): [3, 2] for n in range(40)}), COOP, Path(d))[0], [])

    def test_strict_boot_on_the_kbits_kernel_passes_and_a_real_disarm_still_fails(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "widen_p2b_kbits.py").write_text(KBITS_PATCH)
            orig = ea.PATCH_DIR
            try:
                for name in list(ea.PATCHES) + ["widen_p2b_kbits.py"]:
                    src = orig / name
                    if src.is_file():
                        (Path(d) / name).write_text(src.read_text())
                (Path(d) / "widen_p2b_kbits.py").write_text(KBITS_PATCH)
                ea.PATCH_DIR = Path(d)
                env = dict(COOP, DSV41_DENSE_GEMV="0", DSV41_MHC_DET_SPLITS="0")
                good = ENGAGED + (
                    "dsv41: p2b coop dataflow kernel engaged (DSV41_P2B_COOP=2)\n"
                    "dsv41: p2b dataflow engaged K=3/3\n"
                    "dsv41: p2b dataflow engaged K=2/2\n")
                self.assertEqual(ea.audit({"head": good, "worker": good}, env, K3_PACK), [])
                off = good + "dsv41: p2b coop dataflow lever is OFF for this call (K=3 mcg=1 m=4 top_k=6)\n"
                problems = ea.audit({"head": good, "worker": off}, env, K3_PACK)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn("worker: dsv41: p2b coop dataflow lever is OFF", problems[0])
                missing = good.replace("dsv41: p2b dataflow engaged K=3/3\n", "")
                problems = ea.audit({"head": missing}, env, K3_PACK)
                self.assertEqual(problems, ["head: missing 'dsv41: p2b dataflow engaged K=3/3' (p2b dataflow K)"])
            finally:
                ea.PATCH_DIR = orig

    def test_cli_coverage_only_and_pack_config(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "config.json"
            k5 = _pack(expert_bits={str(n): ([5, 5] if n < 28 else [2, 2]) for n in range(40)})  # no kernel takes K=5
            cfg.write_text(json.dumps(k5))
            argv = [sys.executable, str(ROOT / "tools/engagement_audit.py")]
            env = dict(COOP, PATH="/usr/bin:/bin")
            proc = subprocess.run(argv + ["--coverage-only", "--pack-config", str(cfg)], env=env,
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertTrue(proc.stdout.startswith("pack: K_gu/K_d=5/5 (layers 0-27)"), proc.stdout)
            log = Path(d) / "head.log"
            log.write_text(ENGAGED + "dsv41: p2b coop dataflow kernel engaged (DSV41_P2B_COOP=2)\n")
            env = dict(env, DSV41_DENSE_GEMV="0", DSV41_MHC_DET_SPLITS="0")
            proc = subprocess.run(argv + ["--mode", "strict", "--pack-config", str(cfg), f"head={log}"], env=env,
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("WARNING audit pack: K_gu/K_d=5/5", proc.stderr)
            cfg.write_text(json.dumps(_pack()))
            log.write_text(log.read_text() + "dsv41: exl3 routed experts K_gu/K_d=2/2 layer 0 (bits)\n")
            proc = subprocess.run(argv + ["--mode", "strict", "--pack-config", str(cfg), f"head={log}"], env=env,
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)


class RmixAuditTests(unittest.TestCase):
    """Exercise the actual observer with CPU stand-ins for the native ABI."""

    @staticmethod
    def layer(index, gu=(2, 3, 4), down=(2, 2, 3)):
        return SimpleNamespace(
            layer_name=f"language_model.model.layers.{index}.ffn.experts",
            _exl3_k_gu_list=gu, _exl3_k_d_list=down,
            _exl3_k_gu_arr=object(), _exl3_k_d_arr=object(),
        )

    @staticmethod
    def args(layer):
        return (object(),) * 11 + (layer._exl3_k_gu_arr, layer._exl3_k_d_arr) + (object(),) * 4

    def test_observe_after_native_return_and_restore_after_last_layer(self) -> None:
        a, b = self.layer(0), self.layer(1)
        output = io.StringIO()
        result = object()

        def native(*args):
            if args[0] == "fail":
                raise RuntimeError("native dispatch failed")
            if args[0] is None:
                return None
            return result

        module = SimpleNamespace(p2b_fused_moe_rmix=native)
        with redirect_stdout(output):
            rmix_audit.observe(module, a)
            rmix_audit.observe(module, b)
            with self.assertRaisesRegex(RuntimeError, "native dispatch failed"):
                module.p2b_fused_moe_rmix("fail", *self.args(a)[1:])
            self.assertIsNone(module.p2b_fused_moe_rmix(None, *self.args(a)[1:]))
            module.p2b_fused_moe_rmix(*self.args(a)[:12], *self.args(b)[12:])
            module.p2b_fused_moe_rmix(*self.args(a)[:-1])
            self.assertEqual(output.getvalue(), "")
            self.assertIs(module.p2b_fused_moe_rmix(*self.args(a)), result)
            module.p2b_fused_moe_rmix(*self.args(a))
            self.assertIsNot(module.p2b_fused_moe_rmix, native)
            module.p2b_fused_moe_rmix(*self.args(b))
            self.assertIs(module.p2b_fused_moe_rmix, native)
        self.assertEqual(len(output.getvalue().splitlines()), 2)
        old_image = SimpleNamespace()
        rmix_audit.observe(old_image, a)
        self.assertFalse(hasattr(old_image, "p2b_fused_moe_rmix"))

    def receipts(self, count=40):
        module = SimpleNamespace(p2b_fused_moe_rmix=lambda *args: args[1])
        layers = [self.layer(i) for i in range(count)]
        cfg = _pack(expert_bits_per_expert={
            str(i): {"gu": list(layer._exl3_k_gu_list), "d": list(layer._exl3_k_d_list)}
            for i, layer in enumerate(layers)
        })
        cfg["text_config"] = {"n_routed_experts": 3}
        output = io.StringIO()
        with redirect_stdout(output):
            for layer in layers:
                rmix_audit.observe(module, layer)
            for layer in layers:
                module.p2b_fused_moe_rmix(*self.args(layer))
        return cfg, output.getvalue()

    def test_eager_native_opt_out_requires_tc_receipts_for_every_layer_and_rank(self) -> None:
        cfg, native = self.receipts()
        output = io.StringIO()

        def run(*args):
            return args[0]

        mod = SimpleNamespace(run=run)
        layers = [self.layer(i) for i in range(40)]
        with redirect_stdout(output):
            for layer in layers:
                rmix_audit.observe(mod, layer, tc=True)
            mod.run(None, 1, 2, 3, layers[0], 5, 6, 7, 8)
            mod.run(0, 1, 2, 3, layers[0])
            self.assertEqual(output.getvalue(), "")
            for i, layer in enumerate(layers):
                self.assertEqual(mod.run(i, 1, 2, 3, layer, 5, 6, 7, 8), i)
        self.assertIs(mod.run, run)
        self.assertEqual(output.getvalue(), native.replace(rmix_audit.LOG_ENGAGED, rmix_audit.LOG_TC))
        env = dict(COOP, DSV41_RMIX_REQUIRED="1", DSV41_MOE_PREFILL_TC="1", DSV41_MOE_PREP_FUSED="1",
                   VLLM_EXL3_MOE_KERNEL=" ExLlamaV3 ", ENFORCE_EAGER="1")
        head = ENGAGED + "dsv41: moe prefill tc self-check ok (rmix 3-bucket fp8=1 finite check)\n"
        logs = dict(head=head + output.getvalue(), worker=head + output.getvalue())
        self.assertEqual(ea.audit(logs, env, cfg), [])
        self.assertTrue(ea.audit(dict(logs, worker=head + native), env, cfg))
        self.assertTrue(ea.audit(logs, env, None))
        self.assertTrue(ea.audit({"head": logs["head"]}, env, cfg))
        self.assertTrue(ea.audit(logs, dict(env, VLLM_EXL3_MOE_KERNEL="auto"), cfg))
        self.assertTrue(ea.audit(logs, dict(env, VLLM_EXL3_MOE_KERNEL="native"), cfg))
        coop = dict(env, VLLM_EXL3_MOE_KERNEL="native", DSV41_P2B_COOP="0", DSV41_MOE_PREP_FUSED="0")
        self.assertEqual(ea.audit(logs, coop, cfg), [])
        cfg["quantization_config"]["expert_bits_per_expert"]["4"]["gu"] = [3, 2, 4]
        self.assertTrue(ea.audit(logs, env, cfg))

    def test_mixed_worklist_policy_matches_each_rank(self) -> None:
        cfg, dispatch = self.receipts()
        env = dict(COOP, NNODES="2", DSV41_MOE_PREFILL_TC="1", DSV41_MOE_PREFILL_GU128="1")
        receipt = f"{moe_prefill_tc.LOG_ENGAGED} (rmix 3-bucket fp8=1 gu128=1 finite check)\n"
        logs = dict.fromkeys(("head", "worker"), ENGAGED + dispatch + receipt)
        self.assertEqual(ea.audit(logs, env, cfg), [])
        for rank in logs:
            for bad in (receipt.replace("gu128=1", "gu128=0"), receipt + receipt, ""):
                stale = {**logs, rank: ENGAGED + dispatch + bad}
                self.assertIn(f"{rank}: expected one mixed-K prefill self-check with gu128=1",
                              ea.audit(stale, env, cfg))

    def test_split_receipts_match_the_staged_kernel_on_both_ranks(self) -> None:
        cfg, dispatch = self.receipts()
        with tempfile.TemporaryDirectory() as d:
            staged = Path(d) / "alternate patches"
            shutil.copytree(ea.PATCH_DIR, staged, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            source = staged / "moe_prefill_tc.cu"
            source.write_bytes(source.read_bytes() + b"\n")
            old, new = moe_prefill_tc.source_tag(), moe_prefill_tc.source_tag(staged)
            self.assertNotEqual(old, new)
            env = dict(COOP, NNODES="2", DSV41_PATCH_DIR=str(staged), DSV41_MOE_PREFILL_TC="1",
                       DSV41_MOE_RMIX_FP16_DN="1")
            receipt = (f"{moe_prefill_tc.LOG_ENGAGED} (rmix fixed=0 fp16_dn=1 backend=split "
                       f"tile=all module={moe_prefill_tc.MODULE_PREFIX}{new} gu128=0)\n")
            logs = dict.fromkeys(("head", "worker"), ENGAGED + dispatch + receipt)
            self.assertEqual(ea.audit(logs, env, cfg), [])
            for rank in logs:
                stale = {**logs, rank: logs[rank].replace(new, old)}
                self.assertEqual(ea.audit(stale, env, cfg), [
                    f"{rank}: expected one mixed-K split self-check for fixed=0 fp16_dn=1"
                ])

    def test_require_exact_ordered_k_tables_for_every_layer_and_rank(self) -> None:
        cfg, receipts = self.receipts()
        good = ENGAGED + receipts
        self.assertEqual(ea.audit({"head": good, "worker": good}, COOP, cfg), [])
        self.assertEqual(ea.audit({"head": good}, COOP, cfg), ["worker: missing log for p2b rmix audit"])
        wrong = cfg["quantization_config"]["expert_bits_per_expert"]["11"]
        wrong["gu"] = [3, 2, 4]  # same set of K pairs, wrong expert order
        worker = ENGAGED + "\n".join(receipts.splitlines()[1:])
        self.assertEqual(ea.audit({"head": good, "worker": worker}, COOP, cfg), [
            "head: missing p2b rmix dispatch or K layout mismatch for layers 11",
            "worker: missing p2b rmix dispatch or K layout mismatch for layers 0,11",
        ])

    def test_prefill_and_uniform_markers_do_not_prove_rmix_dispatch(self) -> None:
        cfg, receipts = self.receipts()
        worker = ENGAGED + (
            "dsv41: moe prefill tc self-check ok (rmix 3-bucket fp8=1 finite check)\n"
            "EXL3 MCG trellis engaged for routed experts: bits=3 experts_local=384\n"
            "dsv41: p2b coop dataflow kernel engaged (DSV41_P2B_COOP=2)\n"
            "dsv41: exl3 routed experts K_gu/K_d=2/2 layer 0 (bits)\n"
        )
        problems = ea.audit({"head": ENGAGED + receipts, "worker": worker}, COOP, cfg)
        self.assertEqual(problems, ["worker: missing p2b rmix dispatch or K layout mismatch for layers 0-39"])
        off = "dsv41: p2b coop dataflow lever is OFF for this call\n"
        problems = ea.audit({"head": ENGAGED + receipts + off, "worker": ENGAGED + receipts}, COOP, cfg)
        self.assertEqual(problems, ["head: " + off.strip()])

    def test_hybrid_pack_needs_both_bindings(self) -> None:
        cfg, receipts = self.receipts(1)
        good = ENGAGED + receipts + (
            "dsv41: p2b coop dataflow kernel engaged (DSV41_P2B_COOP=2)\n"
            "dsv41: exl3 routed experts K_gu/K_d=2/2 layer 1 (bits)\n"
        )
        self.assertEqual(ea.audit({"head": good, "worker": good}, COOP, cfg), [])
        problems = ea.audit({"head": good, "worker": ENGAGED + receipts}, COOP, cfg)
        self.assertEqual(len(problems), 2)
        self.assertIn("widen_p2b_dataflow.py", problems[0])
        self.assertIn("K_gu/K_d=2/2", problems[1])

    def test_malformed_layout_and_missing_rmix_kernel_fail_coverage(self) -> None:
        cfg, _ = self.receipts(1)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "widen_p2b_kbits.py").write_text(KBITS_PATCH)
            problems, _ = ea.coverage(cfg, COOP, Path(d))
            self.assertIn("requires the p2b rmix kernel", problems[0])
        entry = cfg["quantization_config"]["expert_bits_per_expert"]["0"]
        for gu, down in (([], []), ([2], [2, 3]), ([2], [2]), (2, 2)):
            entry.update(gu=gu, d=down)
            problems, _ = ea.coverage(cfg, COOP)
            self.assertIn("malformed routed-expert K layout", problems[0])


if __name__ == "__main__":
    unittest.main()
