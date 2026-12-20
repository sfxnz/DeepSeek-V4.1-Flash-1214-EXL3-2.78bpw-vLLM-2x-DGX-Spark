# SPDX-License-Identifier: Apache-2.0
"""CPU source replay and opt-in CUDA rollback parity for the ratio-2 rings.

DSV41_VLLM_SRC points at a pinned vllm/ package directory. In the patched
image DSV41_RING_GPU=1 also runs the actual Triton operations.
"""

import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))

import compression_ring as ring

SOURCE = Path(os.getenv("DSV41_VLLM_SRC", "/usr/local/lib/python3.12/dist-packages/vllm"))
BLOCK2 = {"DSV41_DSPARK_BLOCK2": "1", "DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH": "1-2:4"}
SAM = {"DSV41_SAM_DRAFT_EXT": "1", "DSV41_SAM_MAX_EXTRA": "10"}


class CapacityTests(unittest.TestCase):
    def test_grow_only_when_needed(self):
        self.assertFalse(ring.enabled({}))
        self.assertFalse(ring.enabled({**BLOCK2, "DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH": "1-2:0"}))
        self.assertFalse(ring.enabled({**SAM, "DSV41_SAM_MAX_EXTRA": "0"}))
        self.assertEqual(ring.capacity(5, {}), 8)
        self.assertEqual(ring.capacity(5, BLOCK2), 8)
        self.assertEqual(ring.capacity(5, SAM), 8)
        self.assertEqual(ring.capacity(5, {**BLOCK2, **SAM}), 8)
        for base in (1, 5, 7, 16):
            for extra in (0, 1, 10, 11, 26, 27, 70):
                cap = ring.capacity(base, {**SAM, "DSV41_SAM_MAX_EXTRA": str(extra)})
                self.assertEqual(cap & (cap - 1), 0)
                self.assertGreaterEqual(cap, max(8, base + 2))
                self.assertGreaterEqual(2 * cap, base + extra + 1)
                for start in (100, 101):
                    slots = [(p // 2) % cap for p in range(start, start + base + extra + 1) if p % 2 == 0]
                    self.assertEqual(len(set(slots)), len(slots))

    def test_kernel_edits_are_complete_or_refused(self):
        source = "\n".join(old for old, _ in ring._KERNEL)
        packed = ring.patch_kernel(source)
        self.assertEqual(ring.patch_kernel(packed), packed)
        self.assertEqual(ring.patch_kernel(packed, False), source)
        for old, new in ring._KERNEL:
            for broken in (source.replace(old, ""), source + old, packed.replace(new, "")):
                with self.assertRaises(ValueError):
                    ring.patch_kernel(broken)


def _request_program(src, mem, output):
    """Execute the pinned request-program body. Only erase Triton type casts."""
    class HostCasts(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
                return node.func.value
            return node

    fn = next(node for node in ast.parse(src).body
              if isinstance(node, ast.FunctionDef) and node.name == "_fused_save_compress_norm_kernel")
    fn.decorator_list.clear()
    tl = SimpleNamespace(
        constexpr=int, arange=np.arange, program_id=lambda _: 0, load=mem.__getitem__,
        store=mem.__setitem__, minimum=np.minimum, maximum=np.maximum,
        range=range, exp=np.exp, debug_barrier=lambda: None,
    )
    ns = {"tl": tl, "_store_latent": lambda pooled, *args: output.append(pooled.copy())}
    tree = ast.Module(body=[HostCasts().visit(fn)], type_ignores=[])
    exec(compile(tree, ring.OPS, "exec"), ns)
    return ns[fn.name]


@unittest.skipUnless((SOURCE / ring.OPS).is_file(), "set DSV41_VLLM_SRC to the pinned vllm/ package")
class PinnedSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = ring.patch_kernel((SOURCE / ring.OPS).read_text(), False)
        cls.allocation = ring.patch_allocation((SOURCE / ring.COMPRESSOR).read_text(), False)

    @patch.dict(sys.modules)
    def test_source_install_restore_and_preflight(self):
        def rewrite(path, transform):
            path.write_text(transform(path.read_text()))

        # A preceding CUDA case may have imported the live modules. Exercise
        # boot-time installation against independent temporary copies here.
        for rel in (ring.OPS, ring.COMPRESSOR):
            sys.modules.pop("vllm." + rel[:-3].replace("/", "."), None)
        with tempfile.TemporaryDirectory() as tmp:
            ops = Path(tmp, ring.OPS)
            allocation = Path(tmp, ring.COMPRESSOR)
            ops.parent.mkdir(parents=True)
            ops.write_text(self.stock)
            allocation.write_text("unrecognized allocator")
            with patch.dict(os.environ, BLOCK2):
                with self.assertRaises(ValueError):
                    ring.install(tmp, rewrite)
                self.assertEqual(ops.read_text(), self.stock)
                allocation.write_text(self.allocation)
                for _ in range(2):
                    ring.install(tmp, rewrite)
                    for path in (ops, allocation):
                        self.assertIn(ring.MARK, path.read_text())
                        compile(path.read_text(), str(path), "exec")
            with patch.dict(os.environ, {"DSV41_DSPARK_BLOCK2": "0", "DSV41_SAM_DRAFT_EXT": "0"}):
                ring.install(tmp, rewrite)
                self.assertEqual(ops.read_text(), self.stock)
                self.assertEqual(allocation.read_text(), self.allocation)

    def _rollback_errors(self, source, cap, width, *, prefill=False):
        # Each row stores its absolute position in every KV channel, zero
        # score. Pooling an odd row q with the correct predecessor gives q-0.5.
        mem = np.zeros(256_000, dtype=np.int64)
        positions, slots, qsl, raw, state = 128, 512, 16, 1024, 150_000
        output = []
        program = _request_program(source, mem, output)

        def step(first, count):
            mem[qsl:qsl+2] = [2, 2 + count]
            rows = np.arange(2, 2 + count)
            pos = first + rows - 2
            mem[positions + rows] = pos
            mem[slots + rows] = cap + pos % cap
            mem[raw + rows[:, None] * 1024 + np.arange(512)] = pos[:, None]
            program(raw, positions, state, slots, qsl, 0, 0, 0, count, 1,
                    1024, cap * 1024, 1024, cap, 2, 1e-6, False)

        errors = []
        for first in (100, 101):
            mem[state:] = -1
            step(first, width)
            after = mem[state:].copy()
            for accepted in range(width - 1 if prefill else 0, width):
                mem[state:] = after
                q = first + accepted + 1
                step(q, 1)
                if q % 2 and not np.all(output[-1] == q - 0.5):
                    errors.append((q, float(output[-1][0])))
        return errors

    def test_real_kernel_reproduces_rejected_tail_and_preserves_all_boundaries(self):
        self.assertEqual(self._rollback_errors(self.stock, 8, 6), [])
        self.assertIn((101, 104.5), self._rollback_errors(self.stock, 8, 10))
        packed = ring.patch_kernel(self.stock)
        for width in range(1, 18):
            cap = 8 if width <= 16 else 16
            self.assertEqual(self._rollback_errors(packed, cap, width), [], width)
        self.assertEqual(self._rollback_errors(packed, 8, 127, prefill=True), [])


@unittest.skipUnless(os.environ.get("DSV41_RING_GPU") == "1", "set DSV41_RING_GPU=1 under the GPU lock")
class CudaRollbackParityTests(unittest.TestCase):
    def test_rejected_suffix_matches_fresh_committed_predecessor(self):
        import torch
        from vllm.models.deepseek_v4_1.common.ops import fused_compress_quant_cache as ops

        self.assertIn(ring.MARK, Path(ops.__file__).read_text())
        generator = torch.Generator(device="cuda").manual_seed(1214)
        norm = torch.ones(512, device="cuda", dtype=torch.bfloat16)
        for width, cap in ((6, 8), (10, 8), (16, 8), (17, 16)):
            # Each request rolls back at a different boundary. An even last
            # committed position forces the next call to consume its ring.
            cases = [(p, i) for p in (100, 101) for i in range(width) if (p + i) % 2 == 0]
            n = len(cases)
            first, last = torch.tensor(cases, device="cuda", dtype=torch.int64).unbind(1)
            reqs = torch.arange(n, device="cuda")
            blocks = (n - reqs)  # nonidentity request -> block map, leaving block 0 unused
            cache = torch.zeros((n + 1, cap, 1024), device="cuda", dtype=torch.float32)
            reference = torch.zeros_like(cache)

            def step(state, raw, pos):
                k = pos.size(1)
                latent = torch.empty((n * k, 512), device="cuda", dtype=torch.bfloat16)
                slots = blocks[:, None] * cap + pos % cap
                offsets = torch.arange(n + 1, device="cuda", dtype=torch.int32) * k
                ids = reqs.to(torch.int32).repeat_interleave(k, output_size=n * k)
                ops.fused_save_compress_norm(
                    raw.reshape(-1, 1024), pos.reshape(-1), state, slots.reshape(-1),
                    offsets, ids, norm, 1e-6, 2, latent,
                )
                return latent

            raw = torch.randn((n, width, 1024), device="cuda", generator=generator, dtype=torch.float32)
            step(cache, raw, first[:, None] + torch.arange(width, device="cuda"))
            prev = first + last
            committed = raw[reqs, last]
            torch.testing.assert_close(cache[blocks, prev // 2 % cap], committed, rtol=0, atol=0)
            self.assertEqual(cache[0].count_nonzero().item(), 0)
            step(reference, committed, prev[:, None])
            current = torch.randn((n, 1024), device="cuda", generator=generator, dtype=torch.float32)
            expected = step(reference, current, prev[:, None] + 1)
            got = step(cache, current, prev[:, None] + 1)
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
            self.assertTrue(torch.isfinite(got).all().item())


if __name__ == "__main__":
    unittest.main()
