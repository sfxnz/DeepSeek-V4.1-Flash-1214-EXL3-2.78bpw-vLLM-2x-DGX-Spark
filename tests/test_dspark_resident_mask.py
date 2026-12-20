# SPDX-License-Identifier: MIT
"""Synthetic calibration tests, with no model or accelerator dependency."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import dspark_resident_mask as masks


def report(count, start=1000, rank=0):
    layers = []
    for i in range(3):
        values = [0] * 128
        values[i], values[i + 3], values[i + 6] = [count] * 3
        mass = [0.0] * 128
        mass[i], mass[i + 3], mass[i + 6] = count * 0.1, count * 0.4, count * 0.2
        layers.append({
            "layer": i, "stock": {"calls": 0, "rows": 0, "invalid": 0,
                                  "counts": [0] * 128, "weight_squared": [0.0] * 128},
            "mxfp4_gemv": {"counts": values, "weight_squared": mass, "invalid": 0,
                           "calls": count, "rows": count},
        })
    return dict(layers=layers, rank=rank, started_ns=start, all_layers_fast=True, top_k=3)


class MaskTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def save(self, name, obj):
        target = Path(self.tmp.name, name)
        target.write_text(json.dumps(obj))
        return target

    def test_intervals(self):
        a = self.save("first", report(3))
        b = self.save("second", report(4))
        c = self.save("new", report(5, start=1200))
        observed = masks.intervals([a, b, c])
        self.assertEqual([sum(layer[0][0]) for layer in observed], [9, 3, 15])
        self.assertEqual(masks.intervals([b, c], baseline=a), observed[1:])
        d = self.save("other-rank", report(6, rank=1))
        for files in ([b, a], [a, a], [a, d], [c, b]):
            with self.subTest(files=files), self.assertRaises(ValueError):
                masks.intervals(files)
        with self.assertRaises(ValueError):
            masks.intervals([c], baseline=a)

    def test_bad_counters(self):
        for field, bad in (("invalid", 1), ("counts", [1]), ("rows", 12),
                           ("weight_squared", [float("nan")] * 128)):
            doc = report(2)
            doc["layers"][0]["mxfp4_gemv"][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                masks.snapshot(self.save("invalid", doc))

    def test_stock_fallback(self):
        doc = report(4)
        data = report(2)
        for layer, source in zip(doc["layers"], data["layers"], strict=True):
            layer["stock"] = source["mxfp4_gemv"]
        doc["all_layers_fast"] = False
        path = self.save("combined", doc)
        self.assertEqual(masks.snapshot(path), masks.snapshot(self.save("equivalent", report(6))))
        doc["layers"][0]["stock"]["invalid"] = 1
        with self.assertRaises(ValueError):
            masks.snapshot(self.save("invalid", doc))
        doc["layers"][0]["stock"]["invalid"] = 0
        doc["layers"][1]["mxfp4_gemv"]["live_traffic"] = {"pairs": 1}
        with self.assertRaises(ValueError):
            masks.snapshot(self.save("incomplete", doc))

    def test_fit_and_eval(self):
        path = self.save("train", report(2))
        stream = io.StringIO()
        with redirect_stdout(stream):
            masks.main(["--keep", "1,2,3", str(path)])
        mask = stream.getvalue().strip()
        self.assertEqual(masks.parse_masks(mask), ((3,), (4, 7), (2, 5, 8)))
        nxt = self.save("later", report(10))
        stream = io.StringIO()
        with redirect_stdout(stream):
            masks.main(["--baseline", str(path), "--evaluate", mask, str(nxt)])
        summary = json.loads(stream.getvalue())
        self.assertEqual(summary["mode"], "evaluate")
        self.assertEqual(summary["parameter_bytes_saved_per_rank"], 378 * 9_400_320)
        self.assertEqual(summary["intervals"][0]["rows"], 8)
        self.assertEqual(summary["intervals"][0]["missing_routes_per_layer"], [16, 8, 0])

    def test_allocation(self):
        waves = masks.intervals([self.save("small", report(1))])
        scores = masks.score(waves)
        for bad in ("NaN", "-1", "inf", "4"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                masks.allocate(scores, Decimal(bad))
        for sizes in ((1, 2), (1, 2, 129), (0, 1, 2)):
            with self.assertRaises(ValueError):
                masks.select(scores, sizes)
        self.assertEqual(masks.allocate(scores, Decimal(0)), [128] * 3)
        sizes = masks.allocate(scores, Decimal("1.5"))
        self.assertEqual(sum(sizes), 212)
        self.assertGreaterEqual(min(sizes), 1)
        self.assertLessEqual(max(sizes), 128)


if __name__ == "__main__":
    unittest.main()
