# SPDX-License-Identifier: MIT
"""CPU checks for sparse FULL capture on the 1214 target and DSpark draft."""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import priority_graphs as pg  # noqa: E402

FULL = "full"
PW = "pw"


@dataclass(frozen=True)
class Desc:
    cg_mode: str
    num_reqs: int | None
    uniform_token_count: int | None
    num_tokens: int
    num_active_loras: int = 0


def manager(full, pw=()):
    descs = {FULL: full}
    if pw:
        descs[PW] = list(pw)
    # Keep one exact dispatch bucket per token count and adapter case.
    buckets = {}
    for group in descs.values():
        for d in group:
            buckets.setdefault((d.num_tokens, d.num_active_loras), []).append(d)
    return SimpleNamespace(_capture_descs=descs, _candidates=buckets, _graphs_captured=False)


def make_runner():
    # C4, C6, C12 all draft 12 rows. C4, C8 both have 16-row target
    # descriptors, but only C4 actually uses its 16-row target steadily.
    target = manager(
        [Desc(FULL, 16, 2, 32), Desc(FULL, 8, 3, 24), Desc(FULL, 8, 2, 16),
         Desc(FULL, 4, 4, 16), Desc(FULL, 4, 4, 16, 1), Desc(FULL, 3, 4, 12),
         Desc(FULL, 2, 6, 12), Desc(FULL, 1, 6, 6)],
        [Desc(PW, None, None, n) for n in (32, 24, 16, 12, 10, 6, 1)],
    )
    query = manager(
        [Desc(FULL, 16, 1, 16), Desc(FULL, 8, 2, 16), Desc(FULL, 12, 1, 12),
         Desc(FULL, 6, 2, 12), Desc(FULL, 4, 3, 12), Desc(FULL, 2, 5, 10),
         Desc(FULL, 1, 5, 5)]
    )
    draft = SimpleNamespace(
        _dsv41_pbd_lookup=[0, 5, 5, 3, 3] + [2] * 4 + [1] * 8,
        query_cudagraph_manager=query,
    )
    return SimpleNamespace(cudagraph_manager=target, speculator=draft)


class PriorityGraphTests(unittest.TestCase):
    def test_parse_levels_matches_shell(self):
        self.assertEqual(pg.priority_levels(" 1-4, 2, 8, 16-32, 99", 16), {1, 2, 3, 4, 8, 16})
        for invalid in ("", "0", "3-2", "2,,4", "17-24", "1:4"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                pg.priority_levels(invalid, 16)

    def test_keeps_exact_pairs_in_order_across_tiers_and_adapter_cases(self):
        runner = make_runner()
        t = runner.cudagraph_manager
        q = runner.speculator.query_cudagraph_manager
        original_pw = t._capture_descs[PW]
        log = pg.select_graphs(runner, FULL, "1,4,8,16")
        self.assertIn("target FULL 8 to 5, draft FULL 7 to 4", log)
        self.assertIs(t._capture_descs[PW], original_pw)
        self.assertEqual([d.num_reqs for d in t._capture_descs[FULL]], [16, 8, 4, 4, 1])
        self.assertEqual([d.num_reqs for d in q._capture_descs[FULL]], [16, 8, 4, 1])
        self.assertEqual(t._candidates[16, 1], [Desc(FULL, 4, 4, 16, 1)])
        self.assertEqual(q._candidates[12, 0], [Desc(FULL, 4, 3, 12)])

    def test_tail_mixed_and_block2_keep_only_preexisting_fallbacks(self):
        runner = make_runner()
        t = runner.cudagraph_manager
        q = runner.speculator.query_cudagraph_manager
        # C15 can already use padded C16 graphs on both paths.
        t._candidates[30, 0] = t._candidates[32, 0].copy()
        q._candidates[15, 0] = q._candidates[16, 0].copy()
        prev = [(mgr, dict(mgr._candidates)) for mgr in (t, q)]
        pg.select_graphs(runner, FULL, "1,4,8,16")
        self.assertEqual(t._candidates[12, 0], [Desc(PW, None, None, 12)])
        self.assertEqual(t._candidates[10, 0], [Desc(PW, None, None, 10)])
        self.assertEqual(q._candidates[10, 0], [])  # C2 falls back to eager.
        self.assertEqual(t._candidates[30, 0][0], Desc(FULL, 16, 2, 32))
        self.assertIn(Desc(FULL, 16, 1, 16), q._candidates[15, 0])
        for mgr, before in prev:
            kept = {d for descs in mgr._capture_descs.values() for d in descs}
            self.assertEqual(mgr._candidates.keys(), before.keys())
            for key, old in before.items():
                self.assertEqual(mgr._candidates[key], [d for d in old if d in kept])

    def test_tier_tail_above_sixteen_falls_back_on_both_paths(self):
        runner = make_runner()
        draft = runner.speculator
        draft._dsv41_pbd_lookup.extend([1] * (128 - 16))
        # C24 and C32 at k=1 coincide with requested target widths.
        # Their draft-only FULL descriptors do not make C17+ priorities.
        q = draft.query_cudagraph_manager
        for n in (24, 32):
            desc = Desc(FULL, n, 1, n)
            q._capture_descs[FULL].append(desc)
            for width in range(17 if n == 24 else 25, n + 1):
                q._candidates[width, 0] = [desc]
        log = pg.select_graphs(runner, FULL, "1,4,8,16")
        self.assertIn(pg.LOG_ENGAGED, log)
        t = runner.cudagraph_manager
        for n in range(17, 129):
            # The manager dispatches eagerly for absent or empty buckets.
            self.assertFalse(t._candidates.get((2 * n, 0)), n)
            self.assertFalse(q._candidates.get((n, 0)), n)
        self.assertEqual(draft._dsv41_pbd_lookup[17:], [1] * (128 - 16))
        self.assertIn(Desc(FULL, 16, 2, 32), t._candidates[32, 0])
        self.assertIn(Desc(FULL, 16, 1, 16), q._candidates[16, 0])

    def test_ineligible_managers_leave_both_paths_untouched(self):
        for case in ("missing_lookup", "varlen", "already_captured", "no_query", "missing_query", "eager"):
            with self.subTest(case=case):
                runner = make_runner()
                t = runner.cudagraph_manager
                q = runner.speculator.query_cudagraph_manager
                if case == "missing_lookup":
                    del runner.speculator._dsv41_pbd_lookup
                elif case == "varlen":
                    t._capture_descs[FULL] = [Desc(FULL, 16, None, 32)]
                elif case == "already_captured":
                    q._graphs_captured = True
                elif case == "no_query":
                    runner.speculator.query_cudagraph_manager = None
                elif case == "missing_query":
                    del runner.speculator.query_cudagraph_manager
                else:
                    q._capture_descs.clear()
                graphs = t._capture_descs, q._capture_descs
                msg = pg.select_graphs(runner, FULL, "1,4")
                self.assertIn(pg.LOG_DISARMED, msg)
                self.assertIs(t._capture_descs, graphs[0])
                self.assertIs(q._capture_descs, graphs[1])

    def test_install_after_tier_resolution_runs_once_before_capture(self):
        class Runner:
            def capture_model(self, suffix):
                return len(self.cudagraph_manager._capture_descs[FULL]), suffix

        modules = {
            "vllm.config.compilation": SimpleNamespace(CUDAGraphMode=SimpleNamespace(FULL=FULL)),
            "vllm.v1.worker.gpu.model_runner": SimpleNamespace(GPUModelRunner=Runner),
        }
        r = Runner()
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {pg.ENV_LEVELS: "1,4,8,16"}):
            self.assertEqual(pg.install(), "armed")
            self.assertEqual(pg.install(), "already installed")
            vars(r).update(vars(make_runner()))
            self.assertEqual(r.capture_model("ok"), (5, "ok"))
            del os.environ[pg.ENV_LEVELS]
            vars(r).update(vars(make_runner()))
            self.assertEqual(r.capture_model("default"), (5, "default"))
            full = r.cudagraph_manager._capture_descs[FULL]
            self.assertEqual({d.num_reqs for d in full}, {1, 2, 3, 4})


if __name__ == "__main__":
    unittest.main()
