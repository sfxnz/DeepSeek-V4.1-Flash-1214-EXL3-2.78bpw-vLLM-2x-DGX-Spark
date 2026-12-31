# SPDX-License-Identifier: MIT
"""CPU-only checks for the host preflight streamed to the e23 worker."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

RUN = (Path(__file__).resolve().parents[1] / "run.sh").read_text()
SOURCE = RUN.split("<<'PY_UMA'\n", 1)[1].split("\nPY_UMA\n", 1)[0]
guard = {"__name__": "uma_check"}
exec(compile(SOURCE, "run.sh/uma", "exec"), guard)
GIB = 1 << 30
POOL = 7 * GIB // 2
FULL = 102_549_442_560
SPEC = '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy"}'
MASK = ":".join(f"{(1 << n) - 1:032x}" for n in (47, 35, 30))


def memory(available, total=128 * GIB):
    return (f"MemTotal: {total // 1024} kB\nMemAvailable: {available // 1024} kB\n"
            "MemFree: 0 kB\nSwapFree: 999999999 kB\nCached: 999999999 kB\n")


def inspect(**overrides):
    kw = dict(text=memory(110 * GIB), phase="launch", rank=0, modeled=True,
              pin=POOL, pre=POOL, soft="4", asym="0", mask="0", spec=SPEC)
    with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
        guard["check"](**{**kw, **overrides})
    return out.getvalue(), err.getvalue()


class AutoBuild(unittest.TestCase):
    def selected_build(self, planner, image_cached=False):
        body = RUN.split("ensure_image() {", 1)[1].split("\n}\n", 1)[0]
        shell = r"""
set -euo pipefail
log() { :; }
docker() {
    case "$1 $2" in
        'image inspect')
            case "$3" in
                --format)
                    [[ "$4" == '{{index .Config.Labels "dsv41.recipe.kv_planner"}}' &&
                       "$5" == dsv41-flash-exl3-sm121:e22-perf7 && "$PLANNER" != missing ]] || return 1
                    printf '%s\n' "$PLANNER" ;;
                -f) printf '%s\n' '{"dsv41.recipe.patches":"installed"}' ;;
                "$IMAGE") [[ "$CACHED" == 1 ]] ;;
                *) return 1 ;;
            esac ;;
        'build '*)
            while [[ "$1" != -f ]]; do shift; done
            printf '%s\n' "$2" ;;
        *) return 1 ;;
    esac
}
ensure_image() {""" + body + "\n}\nensure_image\n"
        root = Path(__file__).resolve().parents[1]
        env = dict(PATH=os.defpath, SCRIPT_DIR=str(root), ROLE="head", PLANNER=planner,
                   IMAGE="dsv41-flash-exl3-sm121:e23-1214", CACHED=str(int(image_cached)))
        return subprocess.check_output(["bash", "-c", shell], env=env, text=True).strip()

    def test_auto_build_checks_parent_layout(self):
        root = Path(__file__).resolve().parents[1] / "docker"
        for label in ("missing", "", "<no value>", "different-layout"):
            with self.subTest(label=label):
                self.assertEqual(self.selected_build(label), str(root / "Dockerfile"))
        self.assertEqual(self.selected_build("179dd0fa9-packed-v1"), str(root / "Dockerfile.e23"))
        self.assertEqual(self.selected_build("missing", image_cached=True), "")


class HostBudget(unittest.TestCase):
    def test_distinct_payloads_and_draft_slots(self):
        resident = guard["resident"]
        for rank in (0, 1):
            self.assertEqual(resident(rank, "0", "0"), FULL)
            self.assertEqual(resident(rank, "0", MASK), FULL - 2_556_887_040)
            self.assertEqual(resident(rank, "0", ":".join(["f" * 32] * 3)), FULL)
        self.assertEqual(resident(0, "1", MASK), 99_331_297_280)
        self.assertEqual(resident(1, "1", MASK), 100_653_813_760)
        inspect(text=memory(101 * GIB), rank=0, mask=MASK, asym="1")
        with self.assertRaisesRegex(SystemExit, "rank=1"):
            inspect(text=memory(101 * GIB), rank=1, mask=MASK, asym="1")

    def test_single_backing_and_explicit_reserve(self):
        floor = FULL + POOL + 4 * GIB
        with self.assertRaisesRegex(SystemExit, "soft reserve"):
            inspect(text=memory(floor))
        out, err = inspect(text=memory(floor + 1024))
        self.assertIn(f"kv_min={POOL}", out)
        self.assertEqual(err, "")
        with self.assertRaisesRegex(SystemExit, "soft reserve"):
            inspect(text=memory(floor + 1024), soft="4.5")
        # Explicit preallocation off. Never claim a whole nominal pin is allocated.
        out, _ = inspect(text=memory(floor), pre=0)
        self.assertIn(f"kv_min={POOL - 43*46080 + 1}", out)
        with self.assertRaisesRegex(SystemExit, "soft reserve"):
            inspect(text=memory(floor - 2 * (1 << 20)), pre=0)

    def test_incompatible_partial_reservation_cannot_cover_the_actual_allocation(self):
        with self.assertRaisesRegex(SystemExit, "cannot cover the shared backing"):
            inspect(pre=GIB)
        # A non-default block count can reduce the backing and allow the smaller reservation.
        inspect(pre=GIB, modeled=False)
        inspect(pre=POOL // 46080 * 46080)

    def test_total_can_reject_unfit_reservations_before_a_switch(self):
        with self.assertRaisesRegex(SystemExit, "physical UMA"):
            inspect(text=memory(0, 120 * GIB), phase="static", pin=26 * GIB, pre=26 * GIB)
        # The same budget can fit the lower bound on a larger machine.
        inspect(text=memory(0), phase="static", pin=26 * GIB, pre=26 * GIB)
        inspect(text=f"MemTotal: {128 * GIB // 1024} kB\n", phase="static")
        with self.assertRaisesRegex(SystemExit, "soft reserve"):
            inspect(text=memory(0))
        # No synthetic 8 GiB allowance on a smaller host.
        with self.assertRaisesRegex(SystemExit, "physical UMA"):
            inspect(text=memory(96 * GIB, 96 * GIB))

    def test_unknown_layout_does_not_charge_an_override_or_imaginary_weights(self):
        for variants in (dict(modeled=False), dict(spec="{}"), dict(spec='{"method":"mtp"}'),
                         dict(spec=json.dumps(dict(json.loads(SPEC), model="custom")))):
            out, err = inspect(pin=26 * GIB, pre=0, text=memory(6 * GIB), **variants)
            self.assertIn("weights_min=0 kv_min=0", out)
            self.assertIn("Unverified", err)
            with self.assertRaisesRegex(SystemExit, "soft reserve"):
                inspect(text=memory(6 * GIB), **variants)
        with self.assertRaisesRegex(SystemExit, "physical UMA"):
            inspect(pin=1 << 66, pre=1 << 66, modeled=False)

    def test_unusable_counters_fail_cleanly(self):
        normal = memory(110 * GIB)
        for text in ("", normal + normal, normal + "MemAvailable: 4 kB\n",
                     normal.replace(" kB", " MB"), memory(129 * GIB)):
            with self.assertRaisesRegex(SystemExit, "Linux"):
                inspect(text=text)
        for soft in ("nan", "-1", "inf", "4GiB"):
            with self.assertRaisesRegex(SystemExit, "DSV41_UMA_SOFT_GIB"):
                inspect(soft=soft)

    def test_embedded_shell_checks_both_launch_phases(self):
        # No Docker, network or /proc. Execute only the guarded function with
        # a synthetic image receipt, snapshot check and memory counters.
        body = RUN.split("check_uma_headroom() {", 1)[1].split("\nPY_UMA\n}", 1)[0]
        body = body.replace('Path("/proc/meminfo").read_text()', repr(memory(101 * GIB)))
        self.assertNotIn('/proc/', body)
        shell = r"""
set -euo pipefail
known_1214_layout() { [[ "$KNOWN_PACK" == 1 ]]; }
timeout() { [[ "$IMAGE_RECEIPT" != error ]] || return 1; printf '%s\n' "$IMAGE_RECEIPT"; }
check_uma_headroom() {""" + body + "\nPY_UMA\n}\ncheck_uma_headroom launch\n"
        env = dict(PATH=str(Path(sys.executable).parent) + os.pathsep + os.defpath,
                   KNOWN_PACK="1", IMAGE_RECEIPT="sha256:abc 179dd0fa9-packed-v1",
                   ROLE="worker", SCRIPT_DIR="/unused", PATCH_DIR="/staged",
                   DSV41_LAUNCH_REFERENCE="1", DSV41_PATCH_SHA="abc", TP="2", NNODES="2",
                   FORCE_UNSAFE_CTX="0", EXTRA_ARGS="", BLOCK_SIZE="64", KV_CACHE_DTYPE="fp8",
                   IMAGE="dsv41-flash-exl3-sm121:e23-1214", MODEL="sfxnz/DeepSeek-V4.1-Flash-1214-EXL3",
                   LOAD_FORMAT="auto", SPEC="dspark", QUANTIZATION="exl3", DSV41_PATCH_STRICT="1",
                   DSV41_ENGRAM_DISK="1", DSV41_ENGRAM_WKV_TP="1", DSV41_DENSE_MXFP6="1",
                   DSV41_DRAFT_MXFP4="1", DSV41_DENSE_MXFP6_SHAPES="", DSV41_DENSE_MXFP4_SHAPES="",
                   DSV41_KV_PACKED_GROUPS="1", DSV41_NVME_KV_OFFLOAD="0", DSV41_SAM_DRAFT_EXT="0",
                   KV_CACHE_MEMORY=str(POOL), DSV41_KV_PREALLOC_BYTES=str(POOL),
                   DSV41_UMA_SOFT_GIB="4", DSV41_ASYM_EMBED="1", DSV41_DSPARK_RESIDENT=MASK,
                   SPEC_CONFIG=SPEC)

        def invoke(**updates):
            return subprocess.run(["bash", "-c", shell], text=True, capture_output=True,
                                  env={**env, **updates})

        result = invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("rank=1", result.stderr)
        head = invoke(ROLE="head", PATCH_DIR="/unused/docker/patch")
        self.assertEqual(head.returncode, 0, head.stderr)
        self.assertIn("rank=0", head.stdout)
        receipt = invoke(IMAGE_RECEIPT="error")
        self.assertNotEqual(receipt.returncode, 0)
        self.assertIn("Unable to verify the local image", receipt.stderr)
        for setting in (dict(EXTRA_ARGS="--config settings.yaml"), dict(KNOWN_PACK="0"),
                        dict(IMAGE_RECEIPT="sha256:abc unknown"), dict(DSV41_LAUNCH_REFERENCE="0")):
            result = invoke(**setting)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Unverified", result.stderr)
        self.assertIn("check_uma_headroom launch", RUN.split("check_routed_pack() {", 1)[1].split("\n}", 1)[0])
        self.assertIn('worker_env+=" DSV41_LAUNCH_REFERENCE=1"', RUN)


if __name__ == "__main__":
    unittest.main()
