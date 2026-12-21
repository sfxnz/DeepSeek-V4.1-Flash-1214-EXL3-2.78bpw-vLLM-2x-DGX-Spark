# SPDX-License-Identifier: MIT
"""CPU unit tests for power-of-2 M-subtiling in prefill_mxfp8_cudnn and prefill_cudnn_fast."""

from __future__ import annotations

import pathlib
import sys
import types
import unittest

import numpy as np

PATCH_DIR = pathlib.Path(__file__).resolve().parents[1] / "docker" / "patch"
if str(PATCH_DIR) not in sys.path:
    sys.path.insert(0, str(PATCH_DIR))

import prefill_mxfp8_cudnn as pmc  # noqa: E402


def _swizzle_f8_128x4_np(sf_2d: np.ndarray, m: int, k: int) -> np.ndarray:
    """Exact numpy reference of F8_128x4 swizzle for [m, k // 32] uint8 UE8M0 scales."""
    num_m_tiles = (m + 127) // 128
    num_k_tiles = (k + 127) // 128
    m_pad = num_m_tiles * 128
    k_pad = num_k_tiles * 4
    padded = np.zeros((m_pad, k_pad), dtype=np.uint8)
    padded[:m, : k // 32] = sf_2d
    return (
        padded.reshape(num_m_tiles, 4, 32, num_k_tiles, 4)
        .transpose(0, 3, 2, 1, 4)
        .reshape(-1)
    )


class CudnnPower2SubtileTests(unittest.TestCase):
    def test_env_default_on_and_toggle(self) -> None:
        self.assertTrue(pmc.subtile_enabled({}))
        self.assertTrue(pmc.subtile_enabled({pmc.ENV_SUBTILE: "1"}))
        self.assertFalse(pmc.subtile_enabled({pmc.ENV_SUBTILE: "0"}))

    def test_should_subtile_m_only_targets_slow_shapes_and_non_pow2_buckets(self) -> None:
        # Target shapes: engram_wkv (6144, 12800) and wo_b (4096, 5120)
        for k, n in ((6144, 12800), (4096, 5120)):
            # All buckets > 2048 MUST subtile (GB10 L2-optimal tile is 2048 even at 4096/8192)
            for m, mb in ((2670, 2688), (4096, 4096), (4108, 4352), (6144, 6144), (6000, 6144), (8192, 8192), (10000, 10240)):
                self.assertTrue(pmc.should_subtile_m(m, mb, k, n, is_enabled=True))
                self.assertFalse(pmc.should_subtile_m(m, mb, k, n, is_enabled=False))
            # m <= 2048 MUST NOT subtile
            for m, mb in ((512, 512), (1024, 1024), (2048, 2048)):
                self.assertFalse(pmc.should_subtile_m(m, mb, k, n, is_enabled=True))

        # Other fast shapes MUST NOT subtile even at M=6144
        for k, n in (
            (5120, 2112),   # qkv_a
            (1536, 12288),  # wq_b
            (5120, 4096),   # shared_gu
            (2048, 5120),   # shared_dn
            (1536, 8192),   # idx_wqb
        ):
            self.assertFalse(pmc.should_subtile_m(6144, 6144, k, n, is_enabled=True))

    def test_plan_m_subtiles_exact_coverage_and_pow2_buckets(self) -> None:
        self.assertEqual(
            pmc.plan_m_subtiles(6144),
            [(0, 2048, 2048), (2048, 4096, 2048), (4096, 6144, 2048)],
        )
        self.assertEqual(
            pmc.plan_m_subtiles(4108),
            [(0, 2048, 2048), (2048, 4096, 2048), (4096, 4108, 512)],
        )
        self.assertEqual(
            pmc.plan_m_subtiles(2670),
            [(0, 2048, 2048), (2048, 2670, 1024)],
        )
        self.assertEqual(
            pmc.plan_m_subtiles(6000),
            [(0, 2048, 2048), (2048, 4096, 2048), (4096, 6000, 2048)],
        )
        for m in (2670, 3072, 4108, 6000, 6144, 10000):
            plan = pmc.plan_m_subtiles(m)
            self.assertEqual(plan[0][0], 0)
            self.assertEqual(plan[-1][1], m)
            for idx, (r0, r1, cb) in enumerate(plan):
                self.assertEqual(r0 % 128, 0)
                self.assertGreater(r1, r0)
                self.assertIn(cb, pmc.SUBTILE_POW2_BUCKETS)
                self.assertGreaterEqual(cb, r1 - r0)
                if idx > 0:
                    self.assertEqual(r0, plan[idx - 1][1])

    def test_f8_128x4_scale_slice_bit_exact_and_zero_copy_at_6144(self) -> None:
        """Prove slicing [6144, 4096] F8_128x4 scales on 2048-row boundaries is bit-exact and zero-copy."""
        rng = np.random.default_rng(1214)
        m = 6144
        k = 4096
        a_full = rng.integers(0, 256, size=(m, k), dtype=np.uint8)
        sf_linear = rng.integers(1, 255, size=(m, k // 32), dtype=np.uint8)
        sf_full = _swizzle_f8_128x4_np(sf_linear, m, k)

        for r0, r1, cb in pmc.plan_m_subtiles(m):
            a_chunk, sf_chunk = pmc.slice_mxfp8_subtile(a_full, sf_full, r0, r1, cb, m, k)
            self.assertEqual(a_chunk.shape, (cb, k))
            self.assertTrue(np.shares_memory(a_chunk, a_full))
            self.assertTrue(np.shares_memory(sf_chunk, sf_full))
            np.testing.assert_array_equal(a_chunk, a_full[r0:r1])
            ref_sf = _swizzle_f8_128x4_np(sf_linear[r0:r1], r1 - r0, k)
            np.testing.assert_array_equal(sf_chunk, ref_sf)

    def test_f8_128x4_scale_slice_tail_padding_bit_exact(self) -> None:
        """Verify tail chunk whose pow2 bucket exceeds m_bucket (2670 -> 2688, tail 622 -> 1024)."""
        rng = np.random.default_rng(2670)
        m = 2670
        m_bucket = 2688
        k = 4096
        a_full = np.zeros((m_bucket, k), dtype=np.uint8)
        a_full[:m] = rng.integers(0, 256, size=(m, k), dtype=np.uint8)
        sf_linear = np.zeros((m_bucket, k // 32), dtype=np.uint8)
        sf_linear[:m] = rng.integers(1, 255, size=(m, k // 32), dtype=np.uint8)
        sf_full = _swizzle_f8_128x4_np(sf_linear, m_bucket, k)

        def np_pad(a_rem, sf_rem, avail, target_m, k_dim):
            a_out = np.zeros((target_m, k_dim), dtype=a_rem.dtype)
            a_out[:avail] = a_rem
            k_pad = ((k_dim // 32 + 3) // 4) * 4
            sf_out = np.zeros((target_m * k_pad,), dtype=sf_rem.dtype)
            sf_out[: sf_rem.size] = sf_rem
            return a_out, sf_out

        plan = pmc.plan_m_subtiles(m)
        # Chunk 0: zero-copy 0..2048
        a0, sf0 = pmc.slice_mxfp8_subtile(a_full, sf_full, *plan[0], m_bucket, k, pad_fn=np_pad)
        self.assertTrue(np.shares_memory(a0, a_full))
        self.assertTrue(np.shares_memory(sf0, sf_full))
        np.testing.assert_array_equal(sf0, _swizzle_f8_128x4_np(sf_linear[:2048], 2048, k))

        # Chunk 1: tail 2048..2670 padded to 1024
        a1, sf1 = pmc.slice_mxfp8_subtile(a_full, sf_full, *plan[1], m_bucket, k, pad_fn=np_pad)
        self.assertEqual(a1.shape, (1024, k))
        np.testing.assert_array_equal(a1[: 2670 - 2048], a_full[2048:2670])
        self.assertTrue(np.all(a1[2670 - 2048 :] == 0))
        ref_sf1_lin = np.zeros((1024, k // 32), dtype=np.uint8)
        ref_sf1_lin[: 2670 - 2048] = sf_linear[2048:2670]
        np.testing.assert_array_equal(sf1, _swizzle_f8_128x4_np(ref_sf1_lin, 1024, k))

    def test_prewarm_buckets_always_include_subtile_pow2_buckets(self) -> None:
        runner = types.SimpleNamespace(
            scheduler_config=types.SimpleNamespace(max_num_batched_tokens=6144)
        )
        old_min = pmc.os.environ.get(pmc.ENV_MIN_M)
        old_sub = pmc.os.environ.get(pmc.ENV_SUBTILE)
        try:
            pmc.os.environ[pmc.ENV_MIN_M] = "2048"
            pmc.os.environ[pmc.ENV_SUBTILE] = "1"
            buckets = pmc.prewarm_buckets(runner)
            for b in (512, 1024, 2048):
                self.assertIn(b, buckets)
        finally:
            if old_min is None:
                pmc.os.environ.pop(pmc.ENV_MIN_M, None)
            else:
                pmc.os.environ[pmc.ENV_MIN_M] = old_min
            if old_sub is None:
                pmc.os.environ.pop(pmc.ENV_SUBTILE, None)
            else:
                pmc.os.environ[pmc.ENV_SUBTILE] = old_sub


if __name__ == "__main__":
    unittest.main()
