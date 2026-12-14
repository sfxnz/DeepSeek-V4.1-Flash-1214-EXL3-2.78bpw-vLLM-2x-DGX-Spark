# SPDX-License-Identifier: MIT
"""CPU-only unit tests for e23-1214 kernel, loader, and UMA patches."""

from __future__ import annotations

import ctypes
import py_compile
import sys
import unittest
from pathlib import Path

PATCH_DIR = Path(__file__).resolve().parents[1] / "docker" / "patch"
sys.path.insert(0, str(PATCH_DIR))

import engram_cg_overlap
import nccl_eager_twin
import pool_loader_patch
import uma_rank_env
import widen_p2b_rmix


class TestE23Patches(unittest.TestCase):
    def test_zero_em_dashes_and_compile(self) -> None:
        files = [
            PATCH_DIR / "widen_p2b_rmix.py",
            PATCH_DIR / "moe_prefill_tc_rmix_buckets.cuh",
            PATCH_DIR / "pool_loader_patch.py",
            PATCH_DIR / "engram_cg_wait.cu",
            PATCH_DIR / "engram_cg_overlap.py",
            PATCH_DIR / "nccl_eager_twin.py",
            PATCH_DIR / "uma_rank_env.py",
            PATCH_DIR / "lmhead_mxfp8.py",
            PATCH_DIR.parent / "Dockerfile.e23",
        ]
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Em dash found in {path.name}")
            if path.suffix == ".py":
                py_compile.compile(str(path), doraise=True)

    def test_per_expert_k_and_pool_loader(self) -> None:
        raw = {"gu": [4, 3, 2, 2], "d": [3, 2, 2, 4]}
        k_gu, k_d = widen_p2b_rmix.parse_layer_expert_k(raw, 2, 2, 2, tp_rank=0)
        self.assertEqual(k_gu, (4, 3))
        self.assertEqual(k_d, (3, 2))
        layout = widen_p2b_rmix.compute_pool_layout(k_gu, k_d, hidden_tiles=320, inter_tiles=72)
        slot = pool_loader_patch.map_expert_trellis_to_pool_slot(layout, 10, 11, 1, "down", 320, 72)
        self.assertEqual(slot.dst_param_id, 11)
        self.assertEqual(slot.dst_byte_off, 3 * 320 * 72 * 16 * 2)
        self.assertEqual(slot.expected_nbytes, 2 * 320 * 72 * 16 * 2)

    def test_nccl_and_uma_env(self) -> None:
        self.assertIn("2.31.2", nccl_eager_twin.VALIDATED_NCCL)
        self.assertEqual(nccl_eager_twin.ENV, "DSV41_NCCL_EAGER_TWIN")
        self.assertGreater(ctypes.sizeof(nccl_eager_twin._NcclConfig23100), 64)
        self.assertEqual(
            uma_rank_env.rank_uma_and_ttft_args(1, {"DSV41_ASYNC_SCHEDULING": "0"}),
            ["--mm-processor-cache-gb", "0", "--no-async-scheduling"],
        )
        slot = engram_cg_overlap.MappedEngramSlot.create(32, 2560)
        self.assertEqual(slot.total_bytes, 64 + 32 * 2560)


if __name__ == "__main__":
    unittest.main()
