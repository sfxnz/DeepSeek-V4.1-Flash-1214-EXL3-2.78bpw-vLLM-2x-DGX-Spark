"""CPU tests for the DeepSeek-V4.1-Flash-1214 pooled KV capacity model.

The model mirrors the installed vLLM planner (e23-1214, FlashInfer 0.6.18).
The base numbers are pinned to the boot log: 2,278,965 tokens at 6.0 GiB and
2,468,866 at 6.5 GiB.  Record variants are the expected capacity if the
FlashInfer >= 0.7.1 / vLLM PR #59846 backport were applied to this recipe.
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kv_capacity_model as kv  # noqa: E402

GIB = 1 << 30


class BasePlanTests(unittest.TestCase):
    def test_current_plan_matches_measured_boot_log(self) -> None:
        plan = kv.plan_capacity("v4_584", memory_bytes=6442450944)
        self.assertEqual(len(plan.groups), 50)
        self.assertEqual(plan.bytes_per_block, 46080)
        self.assertEqual(plan.pages_per_request, 30674)
        self.assertAlmostEqual(plan.bytes_per_token, 2826.92, places=2)
        self.assertEqual(plan.tokens, 2278965)
        self.assertEqual(plan.tokens_per_gib, 379816)
        # 6.5 GiB is the rejected swap run in PLAN.md (2,468,866 tokens).
        self.assertEqual(kv.plan_capacity("v4_584", memory_bytes=6979321856).tokens, 2468866)
        # 8.0 GiB is the 1017 e22-perf7 ceiling reused by README (3,038,615 tokens).
        self.assertEqual(kv.plan_capacity("v4_584", memory_bytes=8589934592).tokens, 3038615)

    def test_group_composition(self) -> None:
        plan = kv.plan_capacity("v4_584")
        counts: dict[tuple[str, int, int], int] = {}
        for g in plan.groups:
            key = (g.kind, g.page_bytes, g.pages_per_request)
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(
            counts,
            {
                ("swa", 37440, 259): 43,
                ("ratio2_mla_indexer", 46080, 3907): 3,
                ("ratio1_mla_indexer", 46080, 7813): 1,
                ("compressor_ring", 32768, 1): 3,
            },
        )

    def test_swa_reservation_tracks_max_num_batched_tokens(self) -> None:
        # max_in_flight_tokens = 2 * max_num_batched_tokens with async scheduling.
        self.assertEqual(
            kv.plan_capacity("v4_584", kv.PlannerParams(max_num_batched_tokens=8192)).groups[0].pages_per_request,
            259,
        )
        self.assertEqual(
            kv.plan_capacity("v4_584", kv.PlannerParams(max_num_batched_tokens=4096)).groups[0].pages_per_request,
            131,
        )
        self.assertEqual(
            kv.plan_capacity("v4_584", kv.PlannerParams(max_num_batched_tokens=2048)).groups[0].pages_per_request,
            67,
        )


class CapacityKnobTests(unittest.TestCase):
    def test_max_num_batched_tokens_4096_and_2048(self) -> None:
        p4096 = kv.plan_capacity(
            "v4_584", kv.PlannerParams(max_num_batched_tokens=4096), 6442450944
        )
        self.assertEqual(p4096.pages_per_request, 25170)
        self.assertAlmostEqual(p4096.bytes_per_token, 2319.67, places=2)
        self.assertEqual(p4096.tokens, 2777314)
        p2048 = kv.plan_capacity(
            "v4_584", kv.PlannerParams(max_num_batched_tokens=2048), 6442450944
        )
        self.assertEqual(p2048.pages_per_request, 22418)
        self.assertAlmostEqual(p2048.bytes_per_token, 2066.04, places=2)
        self.assertEqual(p2048.tokens, 3118253)

    def test_sync_scheduling_halves_swa_reservation_like_4096(self) -> None:
        sync = kv.plan_capacity(
            "v4_584",
            kv.PlannerParams(max_num_batched_tokens=8192, async_scheduling=False),
            6442450944,
        )
        self.assertEqual(sync.params.max_in_flight_tokens, 8192)
        self.assertEqual(sync.pages_per_request, 25170)
        self.assertEqual(sync.tokens, 2777314)


class CompactRecordTests(unittest.TestCase):
    def test_fp8_dsv41_528(self) -> None:
        plan = kv.plan_capacity("fp8_dsv41", memory_bytes=6442450944)
        self.assertEqual(plan.bytes_per_block, 42496)  # 33,792 MLA + 8,704 indexer
        self.assertEqual(plan.pages_per_request, 30674)
        self.assertAlmostEqual(plan.bytes_per_token, 2607.04, places=2)
        self.assertEqual(plan.tokens, 2471164)
        self.assertEqual(plan.tokens_per_gib, 411847)
        self.assertEqual(
            kv.plan_capacity("fp8_dsv41", memory_bytes=8589934592).tokens, 3294891
        )
        base = kv.plan_capacity("v4_584", memory_bytes=6442450944)
        self.assertAlmostEqual(plan.tokens / base.tokens - 1.0, 0.08434, places=4)

    def test_nvfp4_ds_mla_uses_288_byte_compressed_record(self) -> None:
        # 384 B/token is Dsv4Nvfp4Layout (SM100 DSv4); DSv4.1's FP4 compressed
        # cache is 256 data + 32 E4M3 scale bytes = 288 B/token.
        self.assertEqual(kv.RECORD_MODELS["nvfp4_ds_mla"].compressed_bytes_per_token, 288)
        plan = kv.plan_capacity("nvfp4_ds_mla", memory_bytes=6442450944)
        self.assertEqual(plan.bytes_per_block, 33792)  # SWA now sets block width
        self.assertAlmostEqual(plan.bytes_per_token, 2073.07, places=2)
        self.assertEqual(plan.tokens, 3107680)
        self.assertEqual(plan.tokens_per_gib, 517946)
        self.assertEqual(
            kv.plan_capacity("nvfp4_ds_mla", memory_bytes=8589934592).tokens, 4143574
        )
        base = kv.plan_capacity("v4_584", memory_bytes=6442450944)
        self.assertAlmostEqual(plan.tokens / base.tokens - 1.0, 0.36364, places=3)

    def test_compact_record_plus_4096_chunk(self) -> None:
        params = kv.PlannerParams(max_num_batched_tokens=4096)
        fp8 = kv.plan_capacity("fp8_dsv41", params, 6442450944)
        self.assertEqual(fp8.tokens, 3011541)
        nv = kv.plan_capacity("nvfp4_ds_mla", params, 6442450944)
        self.assertEqual(nv.tokens, 3787246)


class CliTests(unittest.TestCase):
    def test_cli_json_contains_plan(self) -> None:
        out = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "tools" / "kv_capacity_model.py"),
                "--model",
                "v4_584",
                "--kv-cache-memory",
                "6.0",
                "--json",
            ],
            text=True,
        )
        data = json.loads(out)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["tokens"], 2278965)
        self.assertEqual(data[0]["bytes_per_block"], 46080)

    def test_parse_memory_accepts_gib_and_bytes(self) -> None:
        self.assertEqual(kv.parse_memory("6"), 6 * GIB)
        self.assertEqual(kv.parse_memory("6.0"), 6 * GIB)
        self.assertEqual(kv.parse_memory("6GiB"), 6 * GIB)
        self.assertEqual(kv.parse_memory("6442450944"), 6442450944)


if __name__ == "__main__":
    unittest.main()
