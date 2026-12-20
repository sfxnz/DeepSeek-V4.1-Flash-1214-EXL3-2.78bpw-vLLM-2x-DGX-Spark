# SPDX-License-Identifier: MIT
"""Host tests for the bounded first-use MLA self-check.

The optional torch test covers the complete encoding table with real
float8_e4m3fn tensors on CPU. No GPU or model load is required.
"""
import importlib.util
from pathlib import Path
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
from mla_prefill_fused_f8 import _check_fused_bytes  # noqa: E402

NP = types.SimpleNamespace(
    float8_e4m3fn=np.uint8, uint8=np.uint8, int32=np.int32, int64=np.int64, stack=np.stack,
)


class FusedCheckTests(unittest.TestCase):
    def test_all_encodings_and_no_input_mutation(self):
        scale = np.array([0, 127, 254, 255], dtype=np.uint8)
        for byte in range(256):
            f8 = np.array([byte], dtype=np.uint8)
            eq, sf, finite = _check_fused_bytes(NP, f8, f8, scale, scale)
            self.assertEqual((eq, sf, finite), (1.0, 1.0, byte not in (127, 255)))
            self.assertEqual(int(f8[0]), byte)

    def test_compare_every_byte_across_tile_edges(self):
        n = 4 * 128 * 4096
        values = np.zeros(n + 3, dtype=np.uint8)
        ref = values.copy()
        scales = np.zeros(n + 3, dtype=np.uint8)
        sf_ref = scales.copy()
        for i in (0, n-1, n, n+2):
            ref[i] = 0x80  # -0 and +0 disagree as bytes
        sf_ref[-1] = 255  # scale bytes are not E4M3FN data
        self.assertEqual(_check_fused_bytes(NP, values, ref, scales, sf_ref),
                         (1 - 4/(n+3), 1 - 1/(n+3), True))
        values[-1] = 255
        self.assertFalse(_check_fused_bytes(NP, values, ref, scales, sf_ref)[2])

    def test_malformed_reference_fails_closed(self):
        values = np.zeros(10, dtype=np.uint8)
        with self.assertRaises(ValueError):
            _check_fused_bytes(NP, values, values[:-1], values, values)
        with self.assertRaises(ValueError):
            _check_fused_bytes(NP, values, values, values, values.astype(np.int32))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs CPU torch in the image")
    def test_torch_reference_all_encodings(self):
        import torch

        sf = torch.arange(256, dtype=torch.uint8)
        for val in range(256):
            data = torch.tensor([val], dtype=torch.uint8).view(torch.float8_e4m3fn)
            eq, eq_sf, finite = _check_fused_bytes(torch, data, data, sf, sf)
            self.assertEqual((eq, eq_sf), (1.0, 1.0))
            self.assertEqual(finite, torch.isfinite(data.float()).all().item())


if __name__ == "__main__":
    unittest.main()
