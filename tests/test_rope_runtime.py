# SPDX-License-Identifier: MIT
"""Small CPU comparisons for the runtime RoPE table, with no CUDA imports."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "rope_runtime.py").is_file() else HERE.parent / "docker/patch"))
import rope_runtime as runtime  # noqa: E402


class Array(np.ndarray):
    device = "cpu"

    def numel(self):
        return self.size

    def element_size(self):
        return self.itemsize

    def cos(self):
        return np.cos(self)

    def sin(self):
        return np.sin(self)

    def copy_(self, data):
        self[...] = data


class Torch:
    float32 = np.float32

    @staticmethod
    def arange(*args, dtype, device):
        return np.arange(*args, dtype=dtype).view(Array)

    @staticmethod
    def empty(shape, *, dtype, device):
        return np.empty(shape, dtype=dtype).view(Array)

    @staticmethod
    def einsum(*args):
        return np.einsum(*args).view(Array)

    @staticmethod
    def cat(values, dim):
        return np.concatenate(values, axis=dim).view(Array)

    @staticmethod
    def get_default_dtype():
        return np.float32


def params(compressed=True):
    return dict(is_deepseek_v4=True, rope_dim=64, rope_type="deepseek_yarn",
                original_max_position_embeddings=16 if compressed else 256,
                factor=16 if compressed else 1, rope_theta=160000 if compressed else 10000)


class Layer:
    def __init__(self, head, dim, original, base, neox, scale, dtype, **kwargs):
        self.max_position_embeddings = original
        self.base = base
        self.scaling_factor = scale
        self.mscale = 0.9375
        self.cos_sin_cache = self._compute_cos_sin_cache()

    def _compute_inv_freq(self, factor):
        # A deterministic stub sensitive to both max_position_embeddings and
        # factor, so using a truncated input to YaRN would fail the test.
        denominator = self.max_position_embeddings + factor + self.base / 1e4
        return (np.arange(1, 33, dtype=np.float32) / denominator).view(Array)

    def _compute_cos_sin_cache(self):
        extent = self.max_position_embeddings * self.scaling_factor
        angles = np.outer(np.arange(extent, dtype=np.float32),
                          self._compute_inv_freq(self.scaling_factor))
        return (np.concatenate((np.cos(angles), np.sin(angles)), axis=1) * self.mscale).view(Array)


class TestRuntime(unittest.TestCase):
    def setUp(self):
        self.config = NS(model_config=NS(max_model_len=71))
        self.cls = type("TestLayer", (Layer,), {})
        store = {}

        def get(*args, max_position, rope_parameters, **kwargs):
            p = rope_parameters
            key = (max_position, tuple(p.items()))
            if key not in store:
                store[key] = self.cls(512, p["rope_dim"], p["original_max_position_embeddings"],
                                      p["rope_theta"], False, p["factor"], np.float32)
            return store[key]

        self.original = get
        self.common = NS(get_rope=get)
        runtime._bind(self.common, self.cls, lambda: self.config, Torch)

    def request(self, **updates):
        p = {**params(), **updates}
        return self.common.get_rope(512, max_position=256, rope_parameters=p)

    def test_target_geometry(self):
        self.config.model_config.max_model_len = 65536
        for compressed in (True, False):
            p = params(compressed)
            p["original_max_position_embeddings"] = 1048576 // p["factor"]
            for length in (65536, 500001, 1048576):
                self.config.model_config.max_model_len = length
                self.assertEqual(runtime._rows(self.config, p, 1048576), length)
            self.config.model_config.max_model_len = 1048577
            self.assertIsNone(runtime._rows(self.config, p, 1048576))

    def test_chunked_prefix_and_final_position(self):
        with patch.object(runtime, "_PHASE_BYTES", 32 * 4 * 13):
            for compressed in (True, False):
                p = params(compressed)
                before = p.copy()
                reference = self.original(512, max_position=256, rope_parameters=p)
                for length in (1, 12, 13, 14, 71, 256):
                    self.config.model_config.max_model_len = length
                    got = self.common.get_rope(512, max_position=256, rope_parameters=p)
                    self.assertEqual(got.max_position_embeddings, p["original_max_position_embeddings"])
                    np.testing.assert_array_equal(got.cos_sin_cache, reference.cos_sin_cache[:length])
                    self.assertTrue(got.cos_sin_cache.flags.c_contiguous)
                self.assertEqual(before, p)

    def test_cache_keys(self):
        first = self.request()
        self.assertIs(first, self.request())
        other_theta = self.request(**params(False))
        self.assertIsNot(first, other_theta)
        self.config.model_config.max_model_len = 120
        self.assertEqual(self.request().cos_sin_cache.shape[0], 120)
        unscoped = self.original(512, max_position=256, rope_parameters=params())
        self.assertEqual(unscoped.cos_sin_cache.shape[0], 256)
        self.config.model_config.max_model_len = 71
        self.assertIs(first, self.request())

    def test_fallback(self):
        for kwargs in ({"rope_dim": 32}, {"is_deepseek_v4": False}, {"rope_type": "other"}):
            self.assertEqual(self.request(**kwargs).cos_sin_cache.shape[0], 256)
        self.assertEqual(self.request(factor=8).cos_sin_cache.shape[0], 128)
        for invalid in (0, -1, None, "auto", 257):
            self.config.model_config.max_model_len = invalid
            self.assertEqual(self.request().cos_sin_cache.shape[0], 256)
        self.config = None
        self.assertEqual(self.request().cos_sin_cache.shape[0], 256)

    def test_scope_reset_after_error(self):
        with patch.object(runtime, "_build_cache", side_effect=ValueError("test")):
            with self.assertRaisesRegex(ValueError, "test"):
                self.request()
        self.assertIsNone(runtime._ROWS.get())
        self.assertEqual(self.request().cos_sin_cache.shape[0], 71)

    def test_marker_off_and_idempotence(self):
        self.assertEqual(runtime._bind(self.common, self.cls, lambda: self.config, Torch),
                         "already installed")
        with patch.dict(os.environ, {runtime.ENV_FLAG: "0"}):
            self.assertEqual(runtime.install(), "off")
        with redirect_stdout(StringIO()) as text:
            self.request()
            self.request()
        self.assertEqual(text.getvalue().count(runtime.LOG_ENGAGED[1]), 1)
        self.assertIn(f"saved_bytes={(256 - 71) * 64 * 4}", text.getvalue())


if __name__ == "__main__":
    unittest.main()
