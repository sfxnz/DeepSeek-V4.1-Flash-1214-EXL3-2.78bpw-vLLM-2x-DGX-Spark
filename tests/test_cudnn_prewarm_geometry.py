# SPDX-License-Identifier: MIT
"""Check cuDNN plan selection and scratch lifetimes without CUDA, torch, or cuDNN."""

from __future__ import annotations

import sys
import unittest
import weakref
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from math import prod
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import prefill_mxfp8_cudnn as pmc  # noqa: E402


def runner(limit):
    return NS(scheduler_config=NS(max_num_batched_tokens=limit))


class PrewarmGeometryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(pmc.os.environ, {pmc.ENV_MIN_M: "512"}))

    def test_only_reachable_static_buckets(self):
        for limit, expected in (
            (256, ()), (512, (512,)), (2048, (512, 1024, 2048)),
            (2670, (512, 1024, 2048, 2688)), (4096, pmc.CUDNN_M_BUCKETS[:5]),
            (4097, pmc.CUDNN_M_BUCKETS[:6]), (8192, pmc.CUDNN_M_BUCKETS),
            (10000, pmc.CUDNN_M_BUCKETS),
        ):
            self.assertEqual(pmc.prewarm_buckets(runner(limit)), expected)
        pmc.os.environ[pmc.ENV_MIN_M] = "513"
        self.assertEqual(pmc.prewarm_buckets(runner(1024)), (1024,))

    def test_unknown_scheduler_keeps_legacy_prewarm(self):
        for model in (NS(), runner(None), runner(-1), runner(0), runner("4096"), runner(True)):
            self.assertEqual(pmc.prewarm_buckets(model), pmc.CUDNN_M_BUCKETS)

    def test_unexpected_live_shape_still_routes_normally(self):
        warm = pmc.prewarm_buckets(runner(2048))
        for rows, padded in ((2670, 2688), (4097, 4352), (8193, 8704), (65536, 65536)):
            self.assertNotIn(padded, warm)
            self.assertEqual(pmc.select_cudnn_bucket(rows), padded)
            self.assertEqual(pmc.select_mm_backend(rows, 1280, 16384), "cudnn")

    def test_capture_passes_effective_geometry_and_retains_result(self):
        class Runner:
            model, main_stream, device = "model", "stream", "device"
            scheduler_config = NS(max_num_batched_tokens=4096)

            def capture_model(self):
                return 42

        self.enterContext(mock.patch.dict(pmc._STATE, prewarm_done=False))
        self.enterContext(mock.patch.dict(pmc.os.environ, {pmc.ENV: "1", pmc.ENV_PREWARM: "1"}))
        self.enterContext(mock.patch.dict(sys.modules, {
            "vllm.v1.worker.gpu.model_runner": NS(GPUModelRunner=Runner)
        }))
        with mock.patch.object(pmc, "prewarm_model_cudnn_plans") as prewarm:
            pmc.install_prewarm()
            self.assertEqual(Runner().capture_model(), 42)
            self.assertEqual(Runner().capture_model(), 42)
            prewarm.assert_called_once_with(
                "model", "device", buckets=(512, 1024, 2048, 2688, 4096), stream="stream",
            )


class Tensor:
    """A small tensor view that holds its storage owner alive."""

    def __init__(self, shape, owner=None):
        self.shape, self.owner = shape, owner

    def __getitem__(self, key):
        if key.stop > prod(self.shape):
            raise AssertionError("scratch pool too small")
        return Tensor((key.stop,), self)

    def view(self, *shape):
        if prod(shape) != prod(self.shape):
            raise AssertionError("size mismatch")
        return Tensor(shape, self)

    def transpose(self, _i, _j):
        return Tensor(self.shape[::-1], self)


class PrewarmScratchTests(unittest.TestCase):
    def setUp(self):
        self.allocations, self.refs, self.events = [], [], []

        def pool(shape, *args, **kwargs):
            tensor = Tensor(shape)
            self.allocations.append(shape[0])
            self.refs.append(weakref.ref(tensor))
            return tensor

        def trim():
            self.events.append(("trim", sum(ref() is not None for ref in self.refs)))

        def gemm(a, b, a_sf, b_sf, *, out, **kwargs):
            m, k = a.shape
            kb, n = b.shape
            self.assertEqual(k, kb)
            self.assertEqual(out.shape, (m, n))
            kp = ((k // 32 + 3) // 4) * 4
            self.assertEqual(a_sf.shape, (m * kp,))
            self.assertEqual(b_sf.shape, (((n + 127) // 128) * 128 * kp,))
            self.events.append(("gemm", m, k, n))

        cuda = NS(empty_cache=trim, synchronize=lambda device: self.events.append(("sync", device)),
                  stream=lambda _: nullcontext())
        torch = NS(zeros=pool, full=pool, empty=pool, uint8=1, float8_e4m3fn=2, bfloat16=3, cuda=cuda)
        self.flash = NS(mm_mxfp8=gemm)
        self.enterContext(mock.patch.dict(sys.modules, {"torch": torch, "flashinfer": self.flash}))
        self.enterContext(mock.patch.object(pmc, "collect_prewarm_shapes", return_value=[(1280, 16384), (5120, 1056)]))

    def test_actual_weight_extents_and_all_views_dead_at_trim(self):
        with redirect_stdout(StringIO()):
            count = pmc.prewarm_model_cudnn_plans(None, "device", buckets=(512, 4096), stream="stream")
        self.assertEqual(count, 4)
        self.assertEqual(self.allocations, [
            4096 * 5120, 1280 * 16384, 4096 * 160, 40 * 16384, 4096 * 16384,
        ])
        self.assertEqual(self.events[-2:], [("sync", "device"), ("trim", 0)])

    def test_failed_plan_does_not_retain_views_during_trim(self):
        def fail(*args, **kwargs):
            raise RuntimeError("failed plan")

        self.flash.mm_mxfp8 = fail
        with self.assertRaisesRegex(RuntimeError, "failed plan"):
            pmc.prewarm_model_cudnn_plans(None, "device", buckets=(1024,))
        self.assertEqual(self.events, [("trim", 0)])

    def test_empty_selection_avoids_scratch_allocation(self):
        self.assertEqual(pmc.prewarm_model_cudnn_plans(None, "device", buckets=()), 0)
        self.assertFalse(self.allocations)


if __name__ == "__main__":
    unittest.main()
