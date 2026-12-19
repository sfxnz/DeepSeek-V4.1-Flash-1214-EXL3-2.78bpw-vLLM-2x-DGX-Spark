# SPDX-License-Identifier: MIT
"""CPU-only tests for targeted CUDA graph capture and batch-scaling snapshots."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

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


class DraftLookupPlanTests(unittest.TestCase):
    def test_uniform_k_uses_filter_only_lookup(self) -> None:
        spec = SimpleNamespace(uses_dynamic_speculative_decoding=lambda: False)
        lookup, filter_only = dspark_per_batch_draft.draft_lookup_plan(
            spec,
            max_num_reqs=16,
            k_max=5,
            num_query_per_req=5,
            sample_from_anchor=True,
            build_lookup=lambda *a, **k: self.fail("uniform drafting must not build a tier lookup"),
        )
        self.assertTrue(filter_only)
        self.assertEqual(lookup, [0] + [5] * 16)

    def test_dynamic_varying_tiers_keep_per_batch_execution(self) -> None:
        spec = SimpleNamespace(
            uses_dynamic_speculative_decoding=lambda: True,
            num_speculative_tokens_per_batch_size=[[1, 2, 5], [3, 4, 3]],
        )
        calls = []

        def build(tiers, **kwargs):
            calls.append((tiers, kwargs))
            return [0] + [5, 5, 3, 3] + [5] * 12

        lookup, filter_only = dspark_per_batch_draft.draft_lookup_plan(
            spec,
            max_num_reqs=16,
            k_max=5,
            num_query_per_req=5,
            sample_from_anchor=True,
            build_lookup=build,
        )
        self.assertFalse(filter_only)
        self.assertEqual(lookup[1:5], [5, 5, 3, 3])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["vllm_max_batch_size"], 16)
        self.assertEqual(calls[0][1]["vllm_num_speculative_tokens"], 5)

    def test_dynamic_constant_or_failed_lookup_falls_back_to_filter_only(self) -> None:
        spec = SimpleNamespace(
            uses_dynamic_speculative_decoding=lambda: True,
            num_speculative_tokens_per_batch_size=[[1, 4, 5]],
        )
        lookup, filter_only = dspark_per_batch_draft.draft_lookup_plan(
            spec,
            max_num_reqs=8,
            k_max=5,
            num_query_per_req=5,
            sample_from_anchor=True,
            build_lookup=lambda *a, **k: [0] + [5] * 8,
        )
        self.assertTrue(filter_only)
        self.assertEqual(lookup, [0] + [5] * 8)

        def broken(*a, **k):
            raise RuntimeError("bad schedule")

        lookup, filter_only = dspark_per_batch_draft.draft_lookup_plan(
            spec,
            max_num_reqs=8,
            k_max=5,
            num_query_per_req=5,
            sample_from_anchor=True,
            build_lookup=broken,
        )
        self.assertTrue(filter_only)
        self.assertEqual(lookup, [0] + [5] * 8)

    def test_anchor_sampling_disabled_never_builds_dynamic_lookup(self) -> None:
        spec = SimpleNamespace(
            uses_dynamic_speculative_decoding=lambda: True,
            num_speculative_tokens_per_batch_size=[[1, 2, 5], [3, 4, 3]],
        )
        lookup, filter_only = dspark_per_batch_draft.draft_lookup_plan(
            spec,
            max_num_reqs=16,
            k_max=5,
            num_query_per_req=5,
            sample_from_anchor=False,
            build_lookup=lambda *a, **k: self.fail("anchor sampling disabled must stay stock"),
        )
        self.assertTrue(filter_only)
        self.assertEqual(lookup, [0] + [5] * 16)


class RunShGraphDefaultTests(unittest.TestCase):
    def test_defaults_are_safe_for_uniform_k_and_draft_graphs(self) -> None:
        run_sh = (ROOT / "run.sh").read_text()
        recipe = (ROOT / "recipe.yaml").read_text()
        self.assertIn('DSV41_GRAPH_CONCURRENCY="${DSV41_GRAPH_CONCURRENCY:-1-4}"', run_sh)
        self.assertIn('DSV41_DSPARK_PER_BATCH_DRAFT="${DSV41_DSPARK_PER_BATCH_DRAFT:-1}"', run_sh)
        self.assertIn("DSV41_GRAPH_CONCURRENCY: 1-4\n", recipe)
        self.assertIn("DSV41_DSPARK_PER_BATCH_DRAFT: 1\n", recipe)
        # Uniform k=5 at C8/C16 would need verify rows 48/96, above the p2b width.
        self.assertIn("Uniform k=5 at C8/C16 has verify widths 48/96", run_sh)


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
