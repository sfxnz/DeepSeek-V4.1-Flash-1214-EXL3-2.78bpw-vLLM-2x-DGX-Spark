# SPDX-License-Identifier: MIT
"""Exercise the actual Block-2 kernel bodies with a CPU memory buffer."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))

import dspark_block2 as block2


class Block2ConfidenceTests(unittest.TestCase):
    def test_skipped_replay_clears_inactive_rows_before_batch_regrows(self):
        class Tensor(np.ndarray):
            def dim(self):
                return self.ndim

            def copy_(self, src):
                self[:] = src

            def zero_(self):
                self[:] = 0

        class Speculator:
            num_speculative_steps = 5

            def propose(self, batch_size, *args, **kwargs):
                return np.full((batch_size, 5), 17, dtype=np.int32).view(Tensor)

        spec = Speculator()
        # A completed two-row replay leaves the wide staging buffer dirty.
        spec._dsv41_b2_wide_buf = np.full((2, 9), 77, dtype=np.int32).view(Tensor)
        spec._dsv41_b2_tail_dirty = True
        cfg = block2.Block2Config(enabled=True)
        self.assertTrue(block2._wrap_speculator_propose_block2(spec, cfg, 4))
        with patch.dict(sys.modules, {"torch": SimpleNamespace()}):
            for size in (1, 2):
                out = spec.propose(size, *([None] * 10))
                self.assertEqual(out.tolist(), [[17] * 5 + [0] * 4] * size)

    def test_shorter_tier_ignores_previous_block2_placeholders(self):
        cfg = block2.Block2Config(enabled=True)
        prev = {"r0": [-1] * 9}
        for width in (1, 2, 3, 4):
            self.assertEqual(
                block2.resolve_worker_block2_depths(["r0"], prev, None, cfg, 5, False, next_spec_tokens=width),
                (False, [0]),
            )
        self.assertEqual(block2.resolve_worker_block2_depths(["r0"], prev, None, cfg, 5, False), (True, [4]))

        spec = SimpleNamespace(_dsv41_pbd_lookup=[0, 5, 5, 3, 3])
        runner = SimpleNamespace(speculator=spec, decode_query_len=6, _dsv41_b2_k_base=5)
        schedule = SimpleNamespace(scheduled_spec_decode_tokens=prev)
        batch = SimpleNamespace(req_ids=["r0", "r1", "r2", "r3"], num_reqs=4)

        def prepare(worker, _):
            self.assertEqual(worker.decode_query_len, 10)
            return batch

        # The previous wide verify still needs all ten rows. The next
        # three-row proposal must never replay at stride five, even with
        # a missing or inconsistent scheduler signal.
        for width in (None, 3, 5, 9):
            with self.subTest(width=width):
                schedule.num_spec_tokens_to_schedule = width
                spec._dsv41_b2_pending = (True, [4])
                self.assertIs(block2._prepare_with_block2(runner, cfg, prepare, schedule), batch)
                self.assertEqual(runner.decode_query_len, 6)
                self.assertEqual(spec._dsv41_b2_pending, (False, [0, 0, 0, 0]))
        batch.num_reqs = 1
        schedule.num_spec_tokens_to_schedule = 9
        block2._prepare_with_block2(runner, cfg, prepare, schedule)
        self.assertEqual(spec._dsv41_b2_pending, (True, [4]))

    def test_allocation_guard_uses_state_index_and_checks_every_query(self):
        mem = np.zeros(128, dtype=np.int64)
        accessed = set()

        def load(addr, mask=None, other=0):
            if mask is None:
                return mem[addr]
            out = np.full_like(addr, other)
            accessed.update(addr[mask].tolist())
            out[mask] = mem[addr[mask]]
            return out

        def store(addr, value, mask=None):
            if mask is None:
                mem[addr] = value
            else:
                mem[addr[mask]] = value[mask]

        tl = SimpleNamespace(
            program_id=lambda _: 1, arange=np.arange, load=load, store=store, sum=np.sum, minimum=np.minimum,
            where=np.where, zeros=np.zeros, int8=np.int8, constexpr=int,
        )
        stub = SimpleNamespace(tl=tl, triton=SimpleNamespace(jit=lambda fn: fn))
        with patch.dict(sys.modules, {"vllm.triton_utils": stub}), patch.object(block2, "_TRITON_KERNELS", None):
            _, slots, _ = block2.get_block2_triton_kernels()

        # Batch row 1 belongs to request-state slot 0. Only active columns
        # of a gathered row are overwritten. Positive ID 91 can be stale.
        mem[33], mem[48:50] = 0, [1, 2]
        for start, owned, bid, k_req, gate, expected in (
            (64, 1, 91, 4, 1, None),  # All of the proposed slots cross the allocation.
            (60, 1, 91, 4, 1, None),  # Only the last noise row is unowned.
            (60, 2, 91, 4, 1, [1084, 1085, 1086, 1087, 5824]),
            (60, 2, 0, 4, 1, None),   # Null slot in an allocated table.
            (59, 1, 91, 4, 1, [1083, 1084, 1085, 1086, 1087]),
            (59, 1, 91, 0, 0, None),  # SAM owns the row.
            (59, 1, 91, 4, 0, None),  # Block-1 confidence gate missed.
        ):
            with self.subTest(start=start, owned=owned, bid=bid, k_req=k_req, gate=gate):
                accessed.clear()
                mem[5:10] = np.arange(start, start + 5)
                mem[18:20] = [16, bid]
                mem[48] = owned
                mem[64:80] = -99
                mem[81], mem[97] = k_req, gate
                slots(0, 16, 2, 64, 80, 96, 2, 64, 4096, 32, 48, PAD_SLOT_ID=-1, k_base=5, K_BLOCK=8)
                self.assertEqual(mem[69:74].tolist(), expected or [-1] * 5)
                self.assertEqual(mem[97], int(expected is not None))
                self.assertEqual(mem[[68, 74]].tolist(), [-99, -99])
                if owned == 1:
                    self.assertNotIn(19, accessed)

    def test_in_place_threshold_precedes_block1_restore(self):
        # Addresses are offsets into one flat buffer. The 2nd request's
        # confidence row starts at stride 7, with guard elements on each side.
        mem = np.full(128, -7.0)

        def load(addr, mask=None, other=0):
            if mask is None:
                return mem[addr]
            return np.where(mask, mem[addr], other)

        def store(addr, value, mask=None):
            if mask is None:
                mem[addr] = value
            else:
                mem[addr[mask]] = value[mask]

        tl = SimpleNamespace(
            program_id=lambda _: 1, arange=np.arange, load=load,
            store=store, min=np.min, where=np.where, constexpr=int,
        )
        stub = SimpleNamespace(tl=tl, triton=SimpleNamespace(jit=lambda fn: fn))
        with patch.dict(sys.modules, {"vllm.triton_utils": stub}), patch.object(block2, "_TRITON_KERNELS", None):
            _, _, commit = block2.get_block2_triton_kernels()

        mem[5:10] = [11, 12, 13, 14, 15]
        mem[21:26] = [0.99, 0.97, 0.98, 0.98, 0.95]
        mem[37:42] = [21, 22, 23, 24, 25]
        mem[65] = 4
        mem[69] = 1
        for threshold, expected in [(0.0, [21, 22, 23, 24]), (0.5, [21, 22, 0, 0]), (0.95, [0, 0, 0, 0])]:
            with self.subTest(threshold=threshold):
                mem[55:60] = [0.90, 0.50, 0.30, 0.80, 0.90]
                commit(0, 16, 32, 5, 48, 7, 64, 68, 80, 9, threshold, k_base=5, k_wide=9, K_BLOCK=8)
                np.testing.assert_array_equal(mem[89:94], mem[5:10])
                np.testing.assert_array_equal(mem[94:98], expected)
                np.testing.assert_array_equal(mem[55:60], mem[21:26])
                np.testing.assert_array_equal(mem[[54, 60, 88, 98]], [-7] * 4)


if __name__ == "__main__":
    unittest.main()
