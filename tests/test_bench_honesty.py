#!/usr/bin/env python3
"""CPU-only tests for the bench-honesty tooling: novel corpus, micro phases,
four-numbers provenance parsing, warm-prefix math, e2e exit status."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "benches"))


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summary(text: str):
    return json.loads(text[text.rindex("SUMMARY ") + 8:])


class NovelCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = _load("tools/corpus.py", "corpus_t")

    def test_novel_doc_is_deterministic_and_seeded(self) -> None:
        a = self.corpus.build_doc(2000, 0.25, seed=11, novel=True)
        self.assertEqual(a, self.corpus.build_doc(2000, 0.25, seed=11, novel=True))
        self.assertNotEqual(a, self.corpus.build_doc(2000, 0.25, seed=12, novel=True))
        self.assertGreaterEqual(len(a), 2000 / 0.25)

    def test_novel_doc_is_not_repo_text(self) -> None:
        doc = self.corpus.build_doc(4000, 0.25, seed=3, novel=True)
        repo = set(self.corpus._repo_segments())
        self.assertFalse(set(doc.split("\n\n")) & repo)
        for marker in ("DSV41", "run.sh", "FORCE_UNSAFE", "```"):
            self.assertNotIn(marker, doc)

    def test_novel_seeds_share_few_word_trigrams(self) -> None:
        def trigrams(text):
            w = text.split()
            return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}

        a = trigrams(self.corpus.build_doc(4000, 0.25, seed=1, novel=True))
        b = trigrams(self.corpus.build_doc(4000, 0.25, seed=2, novel=True))
        self.assertLess(len(a & b) / len(a), 0.02)

    def test_default_mode_unchanged_repo_text(self) -> None:
        doc = self.corpus.build_doc(1000, 0.25, seed=7)
        segs = set(self.corpus._repo_segments())
        self.assertTrue(set(doc.split("\n\n")) & segs)

    def test_char_ratio_novel_uses_novel_sample(self) -> None:
        seen = []
        self.corpus.char_ratio(lambda t: seen.append(t) or len(t) // 4, novel=True)
        self.assertNotIn("DSV41", seen[0])


class MicroPhaseTests(unittest.TestCase):
    def test_micro_reports_pp_warm_and_pp_novel(self) -> None:
        micro = _load("benches/micro.py", "micro_t")
        docs = []

        def fake_stream(url, model, prompt, max_tokens, timeout):
            self.assertEqual(max_tokens, 1)
            docs.append(prompt)
            return {"ttft_s": 2.0, "wall_s": 3.0, "prompt_tokens": 1000,
                    "cached_tokens": 0, "completion_tokens": max_tokens, "decode_s": 1.0}

        argv = ["micro.py", "--contexts", "1024", "--runs", "1"]
        out = io.StringIO()
        with mock.patch.object(micro, "make_tokenizer", lambda *a: lambda t: len(t) // 4), \
                mock.patch.object(micro, "stream_once", fake_stream), \
                mock.patch.object(micro, "spec_counters", lambda u: None), \
                mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            self.assertEqual(micro.main(), 0)
        rows = _summary(out.getvalue())
        self.assertEqual([r["phase"] for r in rows], ["pp_warm", "pp_novel"])
        self.assertTrue(all(r["cache_miss_verified"] for r in rows))
        self.assertEqual(len(docs), 2)
        self.assertEqual(rows[0]["median_rate_tok_s"], 500.0)
        self.assertNotIn("DSV41", docs[1])  # pp_novel doc is not repo text

    def test_micro_rejects_legacy_decode_before_contacting_a_server(self) -> None:
        micro = _load("benches/micro.py", "micro_t_cli")
        err = io.StringIO()
        with mock.patch.object(micro.urllib.request, "urlopen") as send, \
                mock.patch.object(sys, "argv", ["micro.py", "--tg-tokens", "32"]), \
                contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as exc:
                micro.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("bench_decode.py", err.getvalue())
            with self.assertRaises(ValueError):
                micro.stream_once("unused", "m", "test", 33, 5)
            send.assert_not_called()

    def test_micro_requires_complete_prefill_and_reads_gateway_and_vllm_cache_counts(self):
        micro = _load("benches/micro.py", "micro_t_wire")
        for usage, cached in (
            ({"prompt_cache_hit_tokens": 64}, 64),
            ({"prompt_tokens_details": {"cached_tokens": 0}}, 0),
            ({}, None),
        ):
            event = {"choices": [{"delta": {"content": "abc"}}],
                     "usage": {"prompt_tokens": 256, "completion_tokens": 1, **usage}}
            wire = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
            with mock.patch.object(micro.urllib.request, "urlopen", return_value=io.BytesIO(wire)) as send:
                row = micro.stream_once("http://example.invalid", "m", "test", 1, 5)
            self.assertEqual(json.loads(send.call_args.args[0].data)["max_tokens"], 1)
            self.assertEqual(row["cached_tokens"], cached)
            self.assertNotIn("decode_s", row)
            with mock.patch.object(micro.urllib.request, "urlopen",
                                   return_value=io.BytesIO(wire.split(b"data: [DONE]")[0])), \
                    self.assertRaises(RuntimeError):
                micro.stream_once("http://example.invalid", "m", "test", 1, 5)

    def test_micro_does_not_label_persistent_hits_as_cold(self):
        micro = _load("benches/micro.py", "micro_t_cache")
        out = io.StringIO()
        with mock.patch.object(micro, "make_tokenizer", return_value=len), \
                mock.patch.object(micro, "char_ratio", return_value=1), \
                mock.patch.object(micro, "fresh_doc", return_value=("test", 256)), \
                mock.patch.object(micro, "stream_once", return_value={"cached_tokens": 64}), \
                mock.patch.object(micro, "spec_counters", return_value=None), \
                mock.patch.object(sys, "argv", ["micro.py", "--runs", "1"]), \
                contextlib.redirect_stdout(out), self.assertRaisesRegex(RuntimeError, "persisted"):
            micro.main()
        self.assertNotIn("SUMMARY", out.getvalue())

    def test_fresh_doc_tops_up_when_build_undershoots(self) -> None:
        # Live s0 baseline: pp_warm@32768 docs landed at 30.8k (0.94x) because
        # the calibrated ratio overestimates tokens/char and nothing topped
        # the doc back up. A ratio of 0.3 against a len//4 tokenizer makes
        # build_doc land ~0.875x; fresh_doc must still hit [0.97, 1.0]x.
        # The repo-text path uses fixed 20-174-token segments, not the live
        # README/flags.md paragraphs: with those, a doc edit reshuffles the
        # seed-13 draw, and a multi-thousand-token table segment can exhaust
        # the top-up pool (a separate, known miss, not what this test checks).
        micro = _load("benches/micro.py", "micro_t2")
        tok = lambda t: len(t) // 4  # noqa: E731
        segs = [f"Segment {i}: " + " ".join(f"w{(i * 7 + j) % 97}" for j in range(20 + (i * 37) % 160))
                for i in range(120)]
        corpus = sys.modules[micro.build_doc.__module__]
        with mock.patch.object(corpus, "_segments_cache", segs):
            for novel in (False, True):
                for target in (8192, 32768):
                    _, ntok = micro.fresh_doc(target, 0.3, tok, seed=13, novel=novel)
                    self.assertGreaterEqual(ntok, 0.97 * target, (novel, target))
                    self.assertLessEqual(ntok, target, (novel, target))

    def test_trim_never_returns_over_target_when_pool_runs_out(self) -> None:
        # Exhausting more_segs used to return right after the append, unmeasured
        # (live /tokenize: 9595 tokens for an 8192 target).
        corpus = _load("tools/corpus.py", "corpus_t2")
        tok = lambda t: len(t) // 4  # noqa: E731
        out = corpus.trim_to_tokens("a" * 400, 1000, tok, ratio=0.25,
                                    more_segs=["b" * 400, "c" * 8000])
        self.assertLessEqual(tok(out), 1000)


class FourNumbersParseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fn = _load("tools/four_numbers_parse.py", "four_numbers_parse_t")

    def test_filter_env_keeps_levers_and_drops_secrets(self) -> None:
        env = ["HF_TOKEN=hidden", "PATH=/bin", "VLLM_API_KEY=hidden", "NCCL_IB_HCA=adapter",
               "DSV41_LMHEAD_MXFP8=1", "VLLM_HOST_IP=hidden", "DSV41_ARBITRARY=1",
               "DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192", "DSV41_DSPARK_REFINE_PASS=0",
               "VLLM_X_SECRET=hidden", "DSV41_PROXY_TOKEN_FILE=hidden", "NCCL_X_PASSWORD=hidden"]
        got = self.fn.filter_env(env)
        self.assertEqual(got, ["DSV41_DSPARK_REFINE_PASS=0", "DSV41_LMHEAD_MXFP8=1",
                               "DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192"])
        self.assertEqual(self.fn.env_digest(got), self.fn.env_digest(list(reversed(got))))

    def test_filter_env_cli(self) -> None:
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["x", "filter-env"]), \
                mock.patch.object(sys, "stdin", io.StringIO('["HF_TOKEN=a","DSV41_ODIRECT_LOAD=1"]')), \
                contextlib.redirect_stdout(out):
            self.assertEqual(self.fn.main(), 0)
        self.assertEqual(json.loads(out.getvalue()), ["DSV41_ODIRECT_LOAD=1"])

    def test_env_rank_diff_ignores_host_ip(self) -> None:
        a = ["VLLM_HOST_IP=one", "DSV41_ODIRECT_LOAD=1", "DSV41_WOA_PREPACK=1"]
        b = ["VLLM_HOST_IP=two", "DSV41_ODIRECT_LOAD=1", "DSV41_WOA_PREPACK=1"]
        self.assertEqual(self.fn.env_rank_diff(a, b), [])
        self.assertEqual(self.fn.env_rank_diff(a, b[:2]), ["DSV41_WOA_PREPACK"])
        self.assertEqual(self.fn.env_rank_diff(a, ["DSV41_ODIRECT_LOAD=0", "DSV41_WOA_PREPACK=1"]),
                         ["DSV41_ODIRECT_LOAD"])

    def test_parse_time_docker_ns(self) -> None:
        t = self.fn.parse_time("2026-09-22T11:55:54.283742277Z\n")
        self.assertEqual(t.isoformat(), "2026-09-22T11:55:54.283742+00:00")
        self.assertIsNotNone(self.fn.parse_time("2026-09-24T12:00:00Z"))
        self.assertIsNone(self.fn.parse_time(""))

    def test_parse_host_state(self) -> None:
        text = ("== head ==\nuptime_s 422127.47\nMemAvailable:   22322360 kB\n"
                "Cached:         19599248 kB\nInactive(file): 19459948 kB\n"
                "== worker ==\nuptime_s 9.5\nCached: 1048576 kB\n")
        got = self.fn.parse_host_state(text)
        self.assertEqual(got["head"]["uptime_s"], 422127.47)
        self.assertEqual(got["head"]["Cached_gib"], 18.69)
        self.assertIn("Inactive_file_gib", got["head"])
        self.assertEqual(got["worker"], {"uptime_s": 9.5, "Cached_gib": 1.0})

    def test_parse_full_capture_with_canned_logs(self) -> None:
        protocol = {"temperature": 1.0, "requested_temperature": 0.8, "effective_temperature": 1.0,
                    "temperature_source": "gateway_render", "thinking": True, "domain": "prose", "ignore_eos": False,
                    "reasoning_chunks": 3, "post_eos_fraction": 0.0}
        prose_row = {**protocol, "phase": "prose", "concurrency": 1, "median_decode_tok_s": 12.0,
                     "per_stream_decode_tok_s": [12.0], "n": 1,
                     "acceptance_len": 2.5, "median_ms_per_step": 20.0}
        long_rows = [{**protocol, "phase": "prose_long", "concurrency": c, "n": c,
                      "median_decode_tok_s": 10.0, "per_stream_decode_tok_s": [10.0] * c}
                     for c in (1, 2)]
        sampled = {**protocol, "phase": "sampled_prose", "concurrency": 1}
        sample_run = {**sampled, "sampled_prose_tok_s": 14.0, "reasoning_only": False,
                      "flags": [], "collapsed": False}
        sample_summary = {**sampled, "median_sampled_prose_tok_s": 14.0, "n": 1}
        micro = [{"ctx": 8192, "phase": "pp", "median_rate_tok_s": 690.0},
                 {"ctx": 8192, "phase": "pp_novel", "median_rate_tok_s": 250.0},
                 {"ctx": 32768, "phase": "pp_warm", "median_rate_tok_s": 600.0},
                 {"ctx": 32768, "phase": "pp_novel", "median_rate_tok_s": 240.0},
                 {"ctx": 8192, "phase": "tg", "median_rate_tok_s": 30.0}]
        warm = {"cell": "warm_prefix", "prompt_tokens": 2050, "hits_warm": 1920,
                "expected_hits": 1920, "hit_fraction_of_expected": 1.0}
        files = {
            "00-header.log": "arm=x ts=2026-09-24T12:00:00Z host=head out=o\n",
            "serve_env_head.json": json.dumps(["DSV41_LMHEAD_MXFP8=1", "VLLM_HOST_IP=withheld"]),
            "serve_env_worker.json": json.dumps(["DSV41_LMHEAD_MXFP8=1", "VLLM_HOST_IP=withheld"]),
            "serve_started_head.txt": "2026-09-24T11:00:00.5Z\n",
            "serve_started_worker.txt": "2026-09-24T10:59:30Z\n",
            "00-host-state.log": "== head ==\nuptime_s 100.0\nCached: 2097152 kB\n",
            "08-disarm.log": json.dumps({"head": 0, "worker": 0}),
            "08-disarm.status": "passed\n",
            "01-prose.log": f"SUMMARY {json.dumps([prose_row], indent=2)}\n",
            "02-micro.log": f"SUMMARY {json.dumps(micro, indent=1)}\n",
            "04-sampled-prose.log": f"run=1 {json.dumps(sample_run)}\nSUMMARY {json.dumps(sample_summary)}\n",
            "06-prose-long.log": f"SUMMARY {json.dumps(long_rows)}\n",
            "07-warm-prefix.log": f"cold ttft=1\nSUMMARY {json.dumps(warm, indent=1)}\n",
        }
        with tempfile.TemporaryDirectory() as d:
            for name, text in files.items():
                (Path(d) / name).write_text(text)
            res = self.fn.parse("x", "2026-09-24T12:00:00Z", Path(d), "complete")
        self.assertEqual(res["rejected_decode"], [])
        self.assertEqual(res["prose_median_tok_s"], 12.0)
        self.assertEqual(res["prose_runs"], [12.0])
        self.assertEqual(res["prose_post_eos_fraction"], 0)
        self.assertEqual(res["prose_median_ms_per_step"], 20.0)
        self.assertEqual(res["sampled_prose_cell"]["domain"], "prose")
        self.assertEqual(res["sampled_prose_cell"]["temperature"], 1.0)
        self.assertEqual(res["sampled_prose_cell"]["requested_temperature"], 0.8)
        self.assertEqual(res["sampled_prose_cell"]["temperature_source"], "gateway_render")
        self.assertEqual(res["prefill_8k_tok_s"], 690.0)   # legacy "pp" name
        self.assertEqual(res["prefill_32k_tok_s"], 600.0)  # pp_warm
        self.assertEqual(res["prefill_novel_8k_tok_s"], 250.0)
        self.assertEqual(res["prefill_novel_32k_tok_s"], 240.0)
        self.assertEqual(res["sampled_prose_runs"], [14.0])
        self.assertEqual(res["sampled_prose_post_eos_fraction"], 0.0)
        self.assertEqual(len(res["prose_long_cells"]), 2)
        self.assertEqual(res["warm_prefix"]["hits_warm"], 1920)
        self.assertTrue(res["serve_env_ranks_match"])
        self.assertEqual(set(res["serve_env_digest"]), {"head", "worker"})
        self.assertEqual(res["serve_uptime_s"], 3599.5)
        self.assertEqual(res["host_state"]["head"]["Cached_gib"], 2.0)
        self.assertFalse(res["partial"])

    def test_unverified_logs_preserve_prefill_and_suppress_decode(self):
        base = {"phase": "prose", "concurrency": 1, "temperature": 0.8,
                "requested_temperature": 0.8, "effective_temperature": 0.8, "temperature_source": "gateway_render",
                "thinking": True, "domain": "prose", "ignore_eos": False, "n": 1,
                "reasoning_chunks": 1, "post_eos_fraction": 0.0,
                "per_stream_decode_tok_s": [12.0], "median_decode_tok_s": 12.0}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pp = {"phase": "pp_novel", "ctx": 8192, "median_rate_tok_s": 250}
            (root / "02-micro.log").write_text("SUMMARY " + json.dumps([pp]))
            (root / "04-sampled-prose.log").write_text("SUMMARY {}")
            (root / "06-prose-long.log").write_text("SUMMARY []")
            for field, value in (
                ("temperature", 0.2), ("temperature", True), ("thinking", False),
                ("temperature_source", "direct_request"), ("requested_temperature", 0.2),
                ("effective_temperature", 1.0), ("effective_temperature", None),
                ("thinking", 1), ("domain", "code"), ("reasoning_chunks", 0),
                ("phase", "structured"), ("ignore_eos", True), ("temperature", None),
                ("output_flags", {"loop": 1}), ("median_decode_tok_s", 13.0),
            ):
                with self.subTest(field=field, value=value):
                    invalid = {**base, field: value}
                    (root / "01-prose.log").write_text(
                        "phase=prose c=1 run=1 per_stream=[12]\nSUMMARY " + json.dumps([invalid]))
                    result = self.fn.parse("x", "2026-09-24T12:00:00Z", root, "complete")
                    self.assertEqual(result["prefill_novel_8k_tok_s"], 250)
                    self.assertTrue(result["partial"])
                    self.assertEqual(result["rejected_decode"], ["prose", "sampled_prose", "prose_long"])
                    self.assertIsNone(result["prose_median_tok_s"])
                    self.assertEqual(result["prose_runs"], [])
                    self.assertIsNone(result["sampled_prose_cell"])

    def test_parse_sampled_checks_each_run_and_its_median(self):
        protocol = {"phase": "sampled_prose", "temperature": 1.0, "thinking": True,
                    "requested_temperature": 0.8, "effective_temperature": 1.0, "temperature_source": "gateway_render",
                    "domain": "prose", "ignore_eos": False, "reasoning_chunks": 1,
                    "concurrency": 1, "post_eos_fraction": 0.0}
        row = {**protocol, "sampled_prose_tok_s": 12.0, "flags": [],
               "collapsed": False, "reasoning_only": False}
        summary = {**protocol, "n": 1, "median_sampled_prose_tok_s": 12.0}
        self.assertTrue(self.fn.verified_cell(summary, "sampled_prose", 1, [row]))
        for field, value in (("temperature", 0.9), ("requested_temperature", 0.9),
                             ("thinking", False), ("reasoning_chunks", 0),
                             ("collapsed", True), ("sampled_prose_tok_s", 18.0), ("flags", ["loop"])):
            with self.subTest(field=field):
                self.assertFalse(self.fn.verified_cell(summary, "sampled_prose", 1, [{**row, field: value}]))
        direct = {"temperature": 0.8, "temperature_source": "direct_request", "effective_temperature": None}
        self.assertTrue(self.fn.verified_cell({**summary, **direct}, "sampled_prose", 1, [{**row, **direct}]))
        self.assertFalse(self.fn.verified_cell(summary, "sampled_prose", 1, [{**row, **direct}]))
        legacy = {k: v for k, v in summary.items() if k not in {
            "requested_temperature", "effective_temperature", "temperature_source"
        }}
        self.assertFalse(self.fn.verified_cell(legacy, "sampled_prose", 1, [row]))

    def test_parse_empty_dir_is_partial_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            res = self.fn.parse("x", "2026-09-24T12:00:00Z", Path(d), "partial")
        self.assertIsNone(res["serve_env_ranks_match"])
        self.assertIsNone(res["warm_prefix"])
        self.assertEqual(res["host_state"], {})
        self.assertIsNone(res["lever_disarmed"], "no scan ran: unknown, not clean")

    def test_parse_disarm_scan(self) -> None:
        counts = self.fn.count_disarms(["== a ==", "== b ==", "error with hidden details"])
        self.assertEqual(counts, {"head": 0, "worker": 1})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "08-disarm.status").write_text("passed")
            (root / "08-disarm.log").write_text(json.dumps(counts))
            res = self.fn.parse("x", "2026-09-24T12:00:00Z", root, "complete")
            self.assertEqual(res["disarm_counts"], counts)
            self.assertTrue(res["lever_disarmed"])
            (root / "08-disarm.log").write_text(json.dumps({"head": 0, "worker": 0}))
            res = self.fn.parse("x", "2026-09-24T12:00:00Z", root, "complete")
        self.assertIs(res["lever_disarmed"], False)

    def test_four_numbers_sh_runs_new_cells_and_filters_env(self) -> None:
        sh = (ROOT / "tools/four_numbers.sh").read_text()
        self.assertIn("four_numbers_parse.py filter-env", sh)
        self.assertNotIn("serve_env_raw", sh)
        self.assertIn("--phase prose_long --concurrency 1 2", sh)
        self.assertIn("tools/warm_prefix.py", sh)
        self.assertIn("00-host-state.log", sh)
        self.assertIn('tools/disarm_scan.sh 2>&1 | python3 tools/four_numbers_parse.py count-disarms', sh)
        self.assertEqual(sh.count("--temperature 0.8"), 3)
        self.assertIn("bench_decode.py --phase prose --concurrency 1 --max-tokens 200", sh)


class CaptureCellsTests(unittest.TestCase):
    def test_capture_keeps_all_checks_before_speed_measurements(self):
        script = (ROOT / "tools/capture_cells.sh").read_text()
        stages = ["benches/micro.sh", "tests/correctness.sh --full", "python3 benches/e2e.py",
                  "tools/measure_sampled_prose.py", "python3 bench_decode.py"]
        positions = [script.index(cmd) for cmd in stages]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("set -euo pipefail", script)
        self.assertNotIn("measure_lail_prose.py", script)
        self.assertNotIn("--with-sampled-prose", script)


class DisarmScanTests(unittest.TestCase):
    """tools/disarm_scan.sh with docker/ssh shims (no serve)."""

    DOCKER = '#!/usr/bin/env bash\n[[ "$1" == logs ]] && printf "%s\\n" "$STUB_LOGS"\nexit 0\n'
    SSH = '#!/usr/bin/env bash\n[[ -n "$STUB_SSH_RC" ]] && exit "$STUB_SSH_RC"\nSTUB_LOGS="$STUB_LOGS_WORKER" exec bash -c "${@: -1}"\n'

    def _run(self, head: str, worker: str, ssh_rc: str = "") -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as d:
            for name, body in (("docker", self.DOCKER), ("ssh", self.SSH)):
                (Path(d) / name).write_text(body)
                (Path(d) / name).chmod(0o755)
            env = dict(os.environ, PATH=f"{d}:{os.environ['PATH']}", WORKER_HOST="worker.invalid", STUB_LOGS=head,
                       STUB_LOGS_WORKER=worker, STUB_SSH_RC=ssh_rc)
            return subprocess.run(["bash", str(ROOT / "tools/disarm_scan.sh")], env=env,
                                  capture_output=True, text=True, timeout=60)

    def test_runtime_disarm_on_one_rank_is_reported(self) -> None:
        bad = "(Worker_TP1 pid=464) dsv41: engram prefetch disabled after 3 errors: IndexError('x')"
        r = self._run("INFO boot\ndsv41: engram prefetch v3 armed", f"INFO step\n{bad}\nINFO step")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertEqual(r.stdout, f"== head ==\n== worker ==\n{bad}\n")

    def test_clean_ranks_exit_zero(self) -> None:
        r = self._run("[dsv41-prefill-empty-cache] skipped #1", "dsv41-patch skip step_census: off")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, "== head ==\n== worker ==\n")

    def test_uncovered_pack_k_is_a_head_disarm(self) -> None:
        docker = (
            '#!/usr/bin/env bash\n'
            'case "$1 $3" in\n'
            '  "logs "*) printf "%s\\n" "$STUB_LOGS" ;;\n'
            '  "inspect {{json .Args}}") echo \'["serve","/cache/snap","--tensor-parallel-size","2"]\' ;;\n'
            '  "inspect "*) printf "A=1\\nDSV41_P2B_COOP=2\\n" ;;\n'
            '  "exec "*) printf "%s" "$STUB_CONFIG" ;;\n'
            'esac\nexit 0\n')
        k3 = {"quantization_config": {"bits": 2, "expert_bits": {str(n): [5, 5] for n in range(40)}}}  # no K=5 kernel
        with tempfile.TemporaryDirectory() as d:
            for name, body in (("docker", docker), ("ssh", self.SSH)):
                (Path(d) / name).write_text(body)
                (Path(d) / name).chmod(0o755)
            env = dict(os.environ, PATH=f"{d}:{os.environ['PATH']}", WORKER_HOST="worker.invalid", STUB_LOGS="", STUB_LOGS_WORKER="",
                       STUB_SSH_RC="", STUB_CONFIG=json.dumps(k3))
            r = subprocess.run(["bash", str(ROOT / "tools/disarm_scan.sh")], env=env, capture_output=True,
                               text=True, timeout=60)
            self.assertEqual(r.returncode, 1, r.stderr)
            lines = r.stdout.splitlines()
            self.assertEqual(lines[0], "== head ==")
            self.assertTrue(lines[1].startswith("pack: K_gu/K_d=5/5 (layers 0-39)"), r.stdout)
            self.assertEqual(lines[2:], ["== worker =="])
            env["STUB_CONFIG"] = json.dumps({"quantization_config": {"bits": 2}})
            r = subprocess.run(["bash", str(ROOT / "tools/disarm_scan.sh")], env=env, capture_output=True,
                               text=True, timeout=60)
            self.assertEqual((r.returncode, r.stdout), (0, "== head ==\n== worker ==\n"), r.stderr)

    def test_unreachable_worker_is_not_clean(self) -> None:
        r = self._run("", "", ssh_rc="255")
        self.assertEqual(r.returncode, 1)
        self.assertIn("disarm scan failed (rc=255)", r.stdout)


class WarmPrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wp = _load("tools/warm_prefix.py", "warm_prefix_t")

    def test_expected_hits_whole_blocks_minus_last_token(self) -> None:
        self.assertEqual(self.wp.expected_hits(2050, 128), 2048)
        self.assertEqual(self.wp.expected_hits(2049, 128), 2048)
        self.assertEqual(self.wp.expected_hits(2048, 128), 1920)
        self.assertEqual(self.wp.expected_hits(100, 128), 0)

    def test_tail_splits_s13_misses_from_hits(self) -> None:
        # Round 34 s13 (N, hits): the repeat hits all of P or nothing.
        for n, hit in ((2058, 0), (2062, 0), (2201, 0), (3002, 0), (5943, 0),
                       (1791, 1664), (2372, 2304), (2017, 1920), (4086, 3968), (8035, 7936)):
            tail = self.wp.tail_tokens(n, 128)
            self.assertEqual(n - tail, self.wp.expected_hits(n, 128))
            if hit:
                self.assertEqual(hit, self.wp.expected_hits(n, 128))
            else:
                self.assertLess(tail, self.wp.MIN_TAIL, (n, tail))  # every s13 miss is below the floor

    def test_pad_prompt_moves_the_tail_past_min_tail(self) -> None:
        count = lambda text: len(text.split())  # one token per word
        for words in (2048, 2058, 2100, 2175, 2176, 2180):
            doc = " ".join(["w"] * (words - 6))
            prompt, n = self.wp.pad_prompt(doc, " Reference abc. Reply with one word.", count, 128)
            self.assertEqual(n, count(prompt))
            self.assertGreaterEqual(self.wp.tail_tokens(n, 128), self.wp.MIN_TAIL, words)
            self.assertTrue(prompt.endswith("Reference abc. Reply with one word."))
            self.assertTrue(prompt.startswith(doc))

    def test_parse_prefix_counters_ignores_external(self) -> None:
        text = (
            '# HELP x\n'
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 588514.0\n'
            'vllm:prefix_cache_queries_created{engine="0",model_name="m"} 1.79e+09\n'
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 2688.0\n'
            'vllm:external_prefix_cache_hits_total{engine="0",model_name="m"} 5.0\n'
        )
        self.assertEqual(self.wp.parse_prefix_counters(text),
                         {"queries": 588514.0, "hits": 2688.0})
        self.assertIsNone(self.wp.parse_prefix_counters("vllm:other 1\n"))
        self.assertEqual(self.wp.hits_delta({"hits": 1.0}, {"hits": 1921.0}), 1920.0)
        self.assertIsNone(self.wp.hits_delta(None, {"hits": 1.0}))


class E2eExitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.e2e = _load("benches/e2e.py", "e2e_t")

    def _run(self, tool_ok: bool, *options):
        seen = {}

        def fake_post(url, model, messages, *, max_tokens, tools=None, stream=True,
                      timeout=900, ignore_eos=True):
            text = messages[-1]["content"]
            if tools:
                seen["tool_ignore_eos"] = ignore_eos
                name = "get_weather" if tool_ok else "nope"
                calls = [{"id": "1", "function": {"name": name,
                                                  "arguments": '{"city": "Paris"}'}}]
                content = ""
            elif "passcode" in text:
                seen["recall_ignore_eos"] = ignore_eos
                calls, content = [], "VERDIGRIS-4200"
            else:
                seen["coding_ignore_eos"] = ignore_eos
                calls = []
                content = "```bash\nif UTIL -gt 0.90 FORCE_UNSAFE_UTIL\n```"
            return {"ttft_s": 0.1, "wall_s": 1.0, "decode_s": 0.9, "content": content,
                    "tool_calls": calls, "prompt_tokens": 10, "completion_tokens": 20}

        out = io.StringIO()
        with mock.patch.object(self.e2e, "post_chat", fake_post), \
                mock.patch.object(self.e2e, "make_tokenizer", lambda *a: lambda t: 1), \
                mock.patch.object(self.e2e, "needle_prompt", lambda *a, **k: ("doc", 1)), \
                mock.patch.object(sys, "argv", ["e2e.py", *options]), contextlib.redirect_stdout(out):
            rc = self.e2e.main()
        return rc, seen, out.getvalue()

    def test_all_pass_exits_zero(self) -> None:
        rc, seen, text = self._run(True)
        self.assertEqual(rc, 0)
        self.assertNotIn("tok_s", text)
        self.assertNotIn("tok/s", text)
        self.assertNotIn("decode=", text)
        result = _summary(text)
        self.assertEqual(result["purpose"], "quality")
        self.assertEqual(result["pass_rate"], "3/3")
        self.assertEqual([r["phase"] for r in result["phases"]], ["coding_agent", "doc_recall", "tool_json"])
        self.assertFalse(seen["tool_ignore_eos"])
        self.assertTrue(seen["recall_ignore_eos"])
        self.assertTrue(seen["coding_ignore_eos"])

    def test_any_failed_phase_exits_one(self) -> None:
        rc, _, _ = self._run(False)
        self.assertEqual(rc, 1)

    def test_verified_sampled_helper_runs_only_after_success_and_uses_same_server(self):
        launcher = (ROOT / "benches/e2e.sh").read_text()
        self.assertIn('exec python3 benches/e2e.py --with-sampled-prose "$@"', launcher)
        self.assertNotIn("tools/measure_sampled_prose.py", launcher)
        target = ["--url", "http://example.invalid/v1/chat/completions", "--model", "test-model"]
        helper = mock.Mock()
        helper.main.return_value = 2
        with mock.patch.dict(sys.modules, {"measure_sampled_prose": helper}):
            rc, _, _ = self._run(False, "--with-sampled-prose", *target)
            self.assertEqual(rc, 1)
            helper.main.assert_not_called()
            rc, _, _ = self._run(True, "--with-sampled-prose", *target)
            self.assertEqual(rc, 2)
            helper.main.assert_called_once_with(target)
        with mock.patch.object(self.e2e, "make_tokenizer") as tok, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(sys, "argv", ["e2e.py", "--with-sampled-prose", "--help"]), \
                self.assertRaises(SystemExit) as exc:
            self.e2e.main()
        self.assertEqual(exc.exception.code, 0)
        tok.assert_not_called()


if __name__ == "__main__":
    unittest.main()
