# SPDX-License-Identifier: MIT
"""CPU-only checks for one-request admission on the e23 TP2 packed layout."""
from __future__ import annotations

from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import kv_preflight as check  # noqa: E402

GIB = 1 << 30
SPEC = {"method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "greedy"}


def args(memory=GIB, length=500000, batch=4096, scheduling=1, spec=SPEC):
    return [str(memory), str(length), str(batch), str(scheduling), json.dumps(spec)]


class AdmissionTests(unittest.TestCase):
    def test_live_guard_defers_unverified_images(self):
        guard = ["--guard", "local:test"]
        with patch.object(check.subprocess, "check_output") as inspect, redirect_stderr(StringIO()):
            self.assertEqual(check.main(guard + args(2 * GIB)), 0)
            self.assertEqual(check.main(["--guard", ""] + args()), 78)
            inspect.assert_not_called()
            for receipt in (check.REFERENCE_IMAGE, "sha256:abc " + check.PLANNER_LABEL):
                inspect.return_value = receipt + "\n"
                self.assertEqual(check.main(guard + args()), 78)
            inspect.return_value = "sha256:other unsupported"
            self.assertEqual(check.main(guard + args()), 0)
            inspect.side_effect = FileNotFoundError
            self.assertEqual(check.main(guard + args()), 0)

    def test_failed_launch_matches_engine(self):
        # vLLM 179dd0fa9 reported 1.08 GiB required and 452160 tokens feasible.
        plan = check.launch_plan(*args())
        self.assertEqual((plan.pages_per_request, plan.bytes_per_block), (25170, 46080))
        self.assertEqual(plan.minimum_memory_bytes, 1159879680)
        self.assertLessEqual(check.launch_plan(*args(length=452160)).minimum_memory_bytes, GIB)
        self.assertGreater(check.launch_plan(*args(length=452161)).minimum_memory_bytes, GIB)
        result = subprocess.run([sys.executable, "-B", str(TOOLS / "kv_preflight.py"), *args()],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        for want in ("KV_CACHE_MEMORY=1073741824", "MAX_MODEL_LEN=500000", "MAX_NUM_BATCHED_TOKENS=4096",
                     "1159879680 bytes", "1 reserved block"):
            self.assertIn(want, result.stderr)

    def test_exact_boundaries_include_the_null_block(self):
        # Pinned _get_packed_kv_cache_groups + _max_memory_usage_bytes_from_groups,
        # with the null block reserved in get_kv_cache_configs.
        for length, batch, scheduling, groups, width, minimum in (
            (500000, 2048, 1, 50, 46080, 1033067520),
            (500000, 2049, 1, 50, 46080, 1035048960),
            (500000, 4096, 1, 50, 46080, 1159879680),
            (500000, 8192, 0, 50, 46080, 1159879680),
            (500000, 6144, 1, 50, 46080, 1286691840),
            (1048576, 4096, 1, 50, 46080, 2147189760),
            (4096, 2048, 1, 14, 149760, 121754880),
            (500000, 131072, 1, 14, 149760, 8508015360),
        ):
            with self.subTest(length=length, batch=batch, scheduling=scheduling):
                inputs = args(minimum, length, batch, scheduling)
                plan = check.launch_plan(*inputs)
                self.assertEqual((len(plan.groups), plan.bytes_per_block), (groups, width))
                self.assertEqual(plan.minimum_memory_bytes, minimum)
                self.assertEqual(check.main(inputs), 0)
                inputs[0] = str(minimum - 1)
                with redirect_stderr(StringIO()):
                    self.assertEqual(check.main(inputs), 1)
                # The reported capacity includes the null block. It cannot decide admission.
                self.assertEqual(check.launch_plan(*inputs).tokens, length)

    def test_one_slot_and_tiered_schedules_preserve_full_context(self):
        tiered = dict(SPEC, num_speculative_tokens_per_batch_size=[[1, 2, 5], [3, 4, 3], [5, 128, 1]])
        for spec in (SPEC, tiered, dict(SPEC, num_speculative_tokens=6)):
            with self.subTest(spec=spec):
                plan = check.launch_plan(*args(batch=2048, spec=spec))
                self.assertEqual(plan.tokens, 519693)
                self.assertEqual(plan.params.max_model_len, 500000)
                self.assertEqual(check.main(args(batch=2048, spec=spec)), 0)
                self.assertEqual(check.main(args(batch=4096, scheduling=0, spec=spec)), 0)
        self.assertEqual(check.launch_plan(*args(memory=3 * GIB // 2)).tokens, 694318)
        self.assertEqual(check.launch_plan(*args(memory=7 * GIB // 2, batch=6144)).tokens, 1460407)

    def test_unmodeled_inputs_defer_to_engine(self):
        unknown = [args(length=-1), args(length="auto"), args(length="500k"), args(batch="auto"),
                   args(scheduling="default"), [*args()[:-1], "{"]]
        for variant in (None, {}, dict(SPEC, method="mtp"), dict(SPEC, num_speculative_tokens=7),
                        dict(SPEC, disable_padded_drafter_batch=True), dict(SPEC, num_speculative_tokens=True),
                        dict(SPEC, num_speculative_tokens_per_batch_size=[[1, 2, 7]])):
            unknown.append(args(spec=variant))
        for inputs in unknown:
            with self.subTest(inputs=inputs):
                self.assertIsNone(check.launch_plan(*inputs))
                self.assertEqual(check.main(inputs), 0)


if __name__ == "__main__":
    unittest.main()
