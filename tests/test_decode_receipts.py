"""Require the usage and sampling settings shown in a recipe to match the raw capture."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("render", ROOT / "kit/render.py")
render = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render)


class DecodeReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        recipe = yaml.load((ROOT / "recipe.yaml").read_text(), Loader=yaml.BaseLoader)
        self.row = next(row for row in recipe["measured"]["decode"]["rows"] if row["concurrency"] == "1")
        self.raw = json.loads((ROOT / self.row["evidence"]).read_text())
        self.row["evidence"] = "run.json"
        self.level = next(x for x in self.raw["levels"] if x["level"] == 1)
        self.check()

    def check(self, data=None):
        (self.root / self.row["evidence"]).write_text(data if data is not None else json.dumps(self.raw))
        render.check_decode({"measured": {"decode": {"rows": [self.row]}}}, self.root)

    def reject_values(self, obj, key, values):
        original = obj[key]
        for value in values:
            obj[key] = value
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                self.check()
        obj[key] = original

    def test_empty_results_replace_old_rates_with_pending_notice(self):
        recipe = yaml.load((ROOT / "recipe.yaml").read_text(), Loader=yaml.BaseLoader)
        original = (ROOT / "README.md").read_text()
        for decode in ({}, {"rows": []}, {"rows": None}):
            with self.subTest(decode=decode):
                recipe["measured"]["decode"] = decode
                render.check_decode(recipe, self.root)
                updated = render.render_readme(original, recipe)
                self.assertIn("pending re-measurement", updated)
                self.assertNotIn(render.MEASURED_HEADER[0], updated)
                self.assertNotIn("| prose | 1 |", updated)

    def test_output_settings(self):
        self.reject_values(self.raw, "max_tokens", (True, -1, 1.0, 0, self.raw["max_tokens"] + 1))
        self.reject_values(self.raw, "fill_to_max", (None, 0, "false", not self.raw["fill_to_max"]))
        self.reject_values(self.row, "fill_to_max", ("", "unknown", None))

    def test_output_usage(self):
        self.reject_values(self.level, "completion_tokens", (True, 1, 1.75, self.raw["max_tokens"] + 1))
        for key in ("level", "streams_ok", "streams_total"):
            self.reject_values(self.level, key, (False, True, 1.0, "1"))
        self.level["completion_tokens"] = self.raw["max_tokens"] - 1
        self.check()

    def test_protocol_numbers(self):
        for key in ("ttft_ms", "aggregate_tok_s", "stream_tok_s"):
            self.reject_values(self.level, key, (True, "1", None, float("inf")))
        self.raw["effective_temperature"] = 1.0
        self.check()
        self.reject_values(self.raw, "effective_temperature", (True, 0, 0.2, 1.1, None))

    def test_ambiguous_evidence(self):
        with self.assertRaises(ValueError):
            self.check('{"thinking":false,' + json.dumps(self.raw)[1:])
        self.raw["levels"].append(self.level)
        with self.assertRaises(ValueError):
            self.check()


if __name__ == "__main__":
    unittest.main()
