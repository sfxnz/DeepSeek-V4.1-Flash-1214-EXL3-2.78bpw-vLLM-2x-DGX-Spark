# SPDX-License-Identifier: MIT
"""CPU-only privacy checks with synthetic receipts and an isolated command path."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("private_capture_parser", ROOT / "tools/four_numbers_parse.py")
parser = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(parser)

SENTINEL = "withhold-marker"
CMD = ["serve", "/private/withhold-marker", "--api-key", SENTINEL]
SAFE = "DSV41_LMHEAD_MXFP8=1"


def write_program(path, body):
    path.write_text("#!/bin/bash\nset -eu\n" + body)
    path.chmod(0o700)


def synthetic_cells():
    meta = dict(temperature=1.0, requested_temperature=0.8, effective_temperature=1.0,
                temperature_source="gateway_render", thinking=True, domain="prose",
                ignore_eos=False, reasoning_chunks=4, post_eos_fraction=0.0)

    def row(phase, c):
        return dict(meta, phase=phase, concurrency=c, n=c, median_decode_tok_s=1.0,
                    per_stream_decode_tok_s=[1.0] * c)

    essay = dict(meta, phase="sampled_prose", concurrency=1)
    sample = dict(essay, sampled_prose_tok_s=1.0, flags=[], collapsed=False, reasoning_only=False)
    return {
        "PROSE": "SUMMARY " + json.dumps([row("prose", 1)]),
        "LONG": "SUMMARY " + json.dumps([row("prose_long", c) for c in (1, 2)]),
        "SAMPLED": "run=1 " + json.dumps(sample) + "\nSUMMARY " + json.dumps(
            dict(essay, n=1, median_sampled_prose_tok_s=1.0)),
    }


class CapturePrivacyTests(unittest.TestCase):
    def test_strict_filters_and_legacy_reparse(self):
        for env in ([SAFE, SAFE], [SAFE, "DSV41_WOA_PREPACK=1\nhidden"],
                    [SAFE, "DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192/hidden"],
                    {"name": SAFE}, [SAFE, None], [SAFE, "DSV41_WOA_PREPACK=2"]):
            self.assertEqual(parser.filter_env(env), [])
        for argv in (None, {}, SENTINEL, [], [None], [1], [CMD]):
            self.assertEqual(parser.command_digest(argv), "")
        for scan in ([], ["== x =="], ["== x ==", "== x =="], ["bad", "== x ==", "== y =="]):
            self.assertEqual(parser.count_disarms(scan), {})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("serve_image.txt", "serve_cmd.sha256", "00-header.log", "08-disarm.log"):
                (root / name).write_text("host=" + SENTINEL)
            (root / "serve_cmd.json").write_text(json.dumps(CMD))
            (root / "serve_env_head.json").write_text(json.dumps([SAFE, "VLLM_CUSTOM=" + SENTINEL]))
            (root / "serve_env_worker.json").write_text(json.dumps({"wrong": SENTINEL}))
            for mode in ("partial", "complete"):
                result = parser.parse("demo", "2026-01-01T00:00:00Z", root, mode)
                self.assertNotIn(SENTINEL, json.dumps(result))
                self.assertEqual(result["serve_env"], {"head": [SAFE]})
                self.assertIsNone(result["serve_env_ranks_match"])
                self.assertIsNone(result["serve_image"])
                self.assertIsNone(result["serve_cmd_digest"])
                self.assertIs(result["lever_disarmed"], True)

    def run_capture(self, mode):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tools, bindir, state = (root / sub for sub in ("tools", "bin", ".run-state"))
            for path in (tools, bindir, state):
                path.mkdir()
            # Only local utilities are reachable. No real SSH, Docker or benchmark processes.
            for name in ("dirname", "head", "grep", "date", "mkdir", "tee"):
                (bindir / name).symlink_to(shutil.which(name))
            for name in ("four_numbers.sh", "four_numbers_parse.py"):
                shutil.copyfile(ROOT / "tools" / name, tools / name)
            shutil.copyfile(sys.modules["bench_decode"].__file__, root / "bench_decode.py")
            (state / "launch_config").write_text("id\ncontainer\ngateway\nmodel\nauto\n" + SENTINEL + "\n")
            shim = r'''
echo "$SECRET" >&2
case "$*" in
  *".Image"*) printf 'sha256:%064d\n' 1 ;;
  *".Config.Cmd"*) echo "$ARGS" ;;
  *".Config.Env"*) echo "$SETTINGS" ;;
  *".State.StartedAt"*) echo 2026-01-01T00:00:00.123Z ;;
  *uptime_s*) printf '%s\nuptime_s 2.5\nMemAvailable: 1048576 kB\n' "$SECRET" ;;
  *"free -b"*) printf '%s\nMem: 0 0 0 0 0 1073741824\n' "$SECRET" ;;
  *) exit 91 ;;
esac
'''
            for name in ("docker", "ssh", "bash"):
                write_program(bindir / name, shim)
            write_program(bindir / "python3", r'''
if [[ "$1" == tools/four_numbers_parse.py ]]; then exec "$PY" -BS "$@"; fi
echo "$SECRET" >&2
case "$*" in
  *"prose_long"*) echo "$LONG" ;;
  *bench_decode*) echo "$PROSE" ;;
  *sampled_prose*) echo "$SAMPLED" ;;
  *micro.py*) if [[ "$MODE" == partial ]]; then exit 4; fi; echo 'SUMMARY []' ;;
  *warm_prefix*) echo 'SUMMARY {}' ;;
  *) exit 92 ;;
esac
''')
            write_program(tools / "disarm_scan.sh", r'''
echo "== $SECRET-a =="
echo "== $SECRET-b =="
if [[ "$MODE" == dirty ]]; then echo "failure $SECRET" >&2; exit 1; fi
if [[ "$MODE" == failed ]]; then exit 1; fi
''')
            dest = root / SENTINEL
            raw = [SAFE, "NCCL_SOCKET_IFNAME=" + SENTINEL, "VLLM_CONFIG=" + json.dumps(CMD),
                   "DSV41_SECRET_FILE=" + SENTINEL, "VLLM_UNREVIEWED=" + SENTINEL]
            env = dict(synthetic_cells(), PY=sys.executable, PATH=str(bindir), MODE=mode,
                       ARGS=json.dumps(CMD), SETTINGS=json.dumps(raw), SECRET=SENTINEL)
            result = subprocess.run(["/bin/bash", "tools/four_numbers.sh", "--arm", "demo", "--out", str(dest)],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode == 0, mode == "complete")
            for text in (result.stdout, result.stderr):
                self.assertNotIn(SENTINEL, text)
                self.assertNotIn(str(root), text)
            self.assertFalse((dest / "serve_cmd.json").exists())
            for path in dest.iterdir():
                self.assertNotIn(SENTINEL, path.name)
                self.assertNotIn(SENTINEL, path.read_text())
                self.assertNotIn(str(root), path.read_text())
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            receipt = json.loads((dest / "four_numbers.json").read_text())
            self.assertEqual(receipt["serve_cmd_digest"], hashlib.sha256(json.dumps(CMD).encode()).hexdigest())
            self.assertEqual(receipt["serve_env"], {"head": [SAFE], "worker": [SAFE]})
            self.assertEqual(receipt["partial"], mode != "complete")
            self.assertEqual(receipt["host"], "head")
            self.assertEqual(receipt["lever_disarmed"], None if mode == "partial" else mode != "complete")
            if mode != "partial":
                self.assertEqual(receipt["disarm_counts"], {"head": 0, "worker": int(mode == "dirty")})
                self.assertEqual(receipt["memavail_after_prefill_gib_worker"], 1.0)
                self.assertEqual(receipt["memavail_after_prefill_gib_head"], 1.0)
                self.assertEqual(receipt["rejected_decode"], [])

    def test_complete_partial_and_disarm(self):
        for mode in ("complete", "partial", "dirty", "failed"):
            with self.subTest(mode=mode):
                self.run_capture(mode)


if __name__ == "__main__":
    unittest.main()
