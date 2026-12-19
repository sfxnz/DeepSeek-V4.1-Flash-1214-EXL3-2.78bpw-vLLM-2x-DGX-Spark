# SPDX-License-Identifier: MIT
"""CPU-only tests for targeted CUDA graph capture and batch-scaling snapshots."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = ROOT / "docker" / "patch"
sys.path.insert(0, str(PATCH_DIR))

import dspark_per_batch_draft  # noqa: E402
import engram_cpu_hash  # noqa: E402
import engram_defer  # noqa: E402
import engram_prefetch_v3  # noqa: E402


def _lookup(tiers, max_reqs, k_max):
    """Dense batch_size -> k lookup, with the last tier's k carried through the tail."""
    out = [0] * (max_reqs + 1)
    for lo, hi, k in tiers:
        for s in range(lo, min(hi, max_reqs) + 1):
            out[s] = min(k, k_max)
    last = min(tiers[-1][2], k_max)
    for s in range(1, max_reqs + 1):
        if out[s] == 0:
            out[s] = last
    return out


class PerBatchDraftCaptureTests(unittest.TestCase):
    def test_tiers_keep_only_captured_draft_widths(self) -> None:
        tiers = ((1, 2, 5), (3, 4, 3), (5, 8, 2), (9, 16, 1))
        capture = [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 24, 32]
        lookup16 = _lookup(tiers, 16, 5)
        # s*k_s in capture: 1*5, 2*10, 3*9, 4*12, 5*10, 6*12, 8*16, 9*9, 10*10,
        # 12*12, 16*16. s=7 (14), 11 (11), 13 (13), 14 (14), 15 (15) are not captured.
        self.assertEqual(
            dspark_per_batch_draft.captured_concurrency(lookup16, capture, 16),
            [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16],
        )
        # With MAX_NUM_SEQS=128 the tail k=1 also matches captured widths 24 and 32.
        lookup128 = _lookup(tiers, 128, 5)
        self.assertEqual(
            dspark_per_batch_draft.captured_concurrency(lookup128, capture, 128),
            [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 24, 32],
        )

    def test_priority_levels_are_not_one_graph_per_request_slot(self) -> None:
        # Uniform k=5 with the exact {1,4,8,16} priority list: only those four draft
        # widths are in the capture list, never all 128 request slots.
        lookup = _lookup(((1, 128, 5),), 128, 5)
        capture = [1, 5, 6, 20, 24, 40, 48, 80, 96]
        self.assertEqual(
            dspark_per_batch_draft.captured_concurrency(lookup, capture, 128),
            [1, 4, 8, 16],
        )
        self.assertEqual(dspark_per_batch_draft.captured_concurrency(lookup, [], 128), [])


class EngramSnapshotSizingTests(unittest.TestCase):
    def test_request_and_token_bounds_are_env_sized(self) -> None:
        prefetch = engram_prefetch_v3.STAGER_METHODS
        self.assertIn('DSV41_ENGRAM_RMAX', prefetch)
        self.assertIn('DSV41_ENGRAM_PREFETCH_CAP', prefetch)
        self.assertIn('self._pf_pin_out = _torch.zeros(\n            self._pf_rmax * (cap + 1)',
                      prefetch)
        self.assertIn('self._pf_pin_win = _torch.zeros(\n            self._pf_rmax * self._pf_depth',
                      prefetch)
        self.assertNotIn('self._pf_rmax = 8', prefetch)
        # The dormant host paths use the same request bound instead of a fixed 8.
        self.assertIn('DSV41_ENGRAM_RMAX', engram_cpu_hash.STAGER_METHODS)
        self.assertIn('DSV41_ENGRAM_RMAX', engram_defer.STAGER_METHODS)
        self.assertNotIn('self._ch_rmax = 8', engram_cpu_hash.STAGER_METHODS)
        self.assertNotIn('self._df_rmax = 8', engram_defer.STAGER_METHODS)


if __name__ == "__main__":
    unittest.main()
