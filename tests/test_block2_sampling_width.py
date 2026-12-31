# SPDX-License-Identifier: MIT
"""Check the launch predicate and V2 shape metadata without a server or GPU."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = (ROOT / "run.sh").read_text()
PREDICATE = LAUNCH.split("<<'PY_BLOCK2'\n", 1)[1].split("\nPY_BLOCK2\n", 1)[0]
WORKER = ast.parse((ROOT / "docker/patch/dspark_block2.py").read_text())
WIDTH = next(node for node in WORKER.body if getattr(node, "name", "") == "_widen_samplers_for_block2")
CHECK = {}
exec(compile(ast.Module(body=[WIDTH], type_ignores=[]), "<width>", "exec"), CHECK)


class SamplingWidthTest(unittest.TestCase):
    def test_launch_config(self):
        for raw, depth, ok in [
            ("None", "1-2:4", True),
            ('{"method":"dspark"}', "1-2:4", True),
            (json.dumps(dict(draft_sample_method="greedy", rejection_sample_method="block")), "1-2:4", True),
            ('{"draft-sample-method":"probabilistic"}', "1-2:4", False),
            ('{"draft_sample_method":"probabilistic"}', "1:0, 2:4", False),
            ('{"rejection-sample-method":"synthetic"}', "1-2:4", False),
            ('{"draft_sample_method":"probabilistic"}', "1-2:0", True),
            ('{"rejection_sample_method":"synthetic"}', "1:0, 2:0", True),
        ]:
            with self.subTest(raw=raw, depth=depth), patch.object(sys, "argv", ["-", raw, depth]):
                if ok:
                    exec(PREDICATE, {})
                else:
                    with self.assertRaisesRegex(SystemExit, "DSV41_DSPARK_BLOCK2=0"):
                        exec(PREDICATE, {})

    def test_sampler_metadata(self):
        for width, logits, rates, shard, error in [
            (9, 0, 0, 0, ""), (5, 5, 0, 8, ""), (7, 0, 0, 8, ""),
            (9, 5, 0, 0, "draft logits"), (9, 0, 5, 0, "synthetic rate"),
            (9, 0, 0, 8, "batch sharder"), (9, 0, 0, 16, ""),
        ]:
            with self.subTest(width=width, logits=logits, rates=rates, shard=shard):
                runner = Record(
                    _dsv41_b2_k_base=5, _dsv41_b2_k_wide=width,
                    speculator=Record(draft_logits=Record(shape=(4, logits, 129280)) if logits else None),
                    rejection_sampler=Record(num_speculative_steps=5,
                                             synthetic_conditional_rates=Record(shape=(rates,)) if rates else None),
                    batch_sharder=Record(_padded_num_logits_per_req=shard) if shard else None,
                    sampler=Record(num_speculative_tokens=6),
                )
                check = CHECK["_widen_samplers_for_block2"]
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        check(runner)
                else:
                    check(runner)
                expected = 5 if error else width
                self.assertEqual(runner.rejection_sampler.num_speculative_steps, expected)
                self.assertEqual(runner.sampler.num_speculative_tokens, expected + 1)


if __name__ == "__main__":
    unittest.main()
