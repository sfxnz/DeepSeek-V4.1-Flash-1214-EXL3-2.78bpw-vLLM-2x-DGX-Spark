# SPDX-License-Identifier: MIT
"""CPU-only tests for the in-CUDA-graph Engram overlap wiring (no torch/GPU).

The GPU proof (kernel round-trip self-test and the first mapped-gather
bit-exact check) runs on the serving host inside CgController; these tests
cover the layout, the host release helper, gating rules, fallback publishing,
hook points and decode_levers wiring.
"""

from __future__ import annotations

import ast
import ctypes
import shutil
import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "docker" / "patch"
sys.path.insert(0, str(PATCH))

import engram_cg_overlap as cg  # noqa: E402


class LayoutTests(unittest.TestCase):
    def test_slot_layout_matches_kernel_copy_alignment(self) -> None:
        slot = cg.MappedEngramSlot.create(32, 12 * 256 * 2)
        self.assertEqual(slot.flag_offset, 0)
        self.assertEqual(slot.data_offset, 64)
        self.assertEqual(slot.data_offset % 16, 0)
        self.assertEqual(slot.total_bytes, 64 + 32 * 6144)
        self.assertEqual(slot.max_tokens, 32)
        self.assertEqual(slot.row_bytes, 6144)

    def test_bad_geometry_refuses(self) -> None:
        with self.assertRaises(ValueError):
            cg.MappedEngramSlot.create(0, 6144)
        with self.assertRaises(ValueError):
            cg.MappedEngramSlot.create(32, 0)

    def test_env(self) -> None:
        self.assertFalse(cg.enabled({}))
        self.assertFalse(cg.enabled({cg.ENV_ENGRAM_CG_OVERLAP: "0"}))
        self.assertTrue(cg.enabled({cg.ENV_ENGRAM_CG_OVERLAP: "1"}))


class HostHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        if shutil.which("gcc") is None:
            raise unittest.SkipTest("gcc not on PATH")

    def test_build_and_release_publish(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so = cg.build_host_lib(cg.HOST_SRC, Path(td))
            self.assertTrue(so.is_file())
            self.assertEqual(cg.build_host_lib(cg.HOST_SRC, Path(td)), so)
            lib = ctypes.CDLL(str(so))
            lib.eng_cg_host_abi_version.restype = ctypes.c_int
            self.assertEqual(lib.eng_cg_host_abi_version(), cg.ABI_VERSION)
            lib.eng_cg_publish.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            lib.eng_cg_load.argtypes = [ctypes.c_void_p]
            lib.eng_cg_load.restype = ctypes.c_int32
            flag = ctypes.c_int32(0)
            addr = ctypes.addressof(flag)
            lib.eng_cg_publish(ctypes.c_void_p(addr), 1)
            self.assertEqual(lib.eng_cg_load(ctypes.c_void_p(addr)), 1)
            lib.eng_cg_publish(ctypes.c_void_p(addr), 0)
            self.assertEqual(lib.eng_cg_load(ctypes.c_void_p(addr)), 0)

    def test_cached_helper_release_api(self) -> None:
        flag = ctypes.c_int32(0)
        addr = ctypes.addressof(flag)
        cg.host_publish_flag_release(addr, 1)
        self.assertEqual(cg.flag_acquire(addr), 1)
        cg.flag_release(addr, 0)
        self.assertEqual(cg.flag_acquire(addr), 0)


class ShortPrefillTests(unittest.TestCase):
    def _stager(self, qsl, num_reqs=1, key="_early_cur"):
        batch = types.SimpleNamespace(query_start_loc_np=qsl, num_reqs=num_reqs)
        st = types.SimpleNamespace()
        if key == "_early_cur":
            st._early_cur = batch
            st._pa_cur = None
        else:
            st._early_cur = None
            st._pa_cur = (batch, None)
        return st

    def test_decode_batch_is_eligible(self) -> None:
        # C1 k=5: 6 tokens, C4 k=5: 4 requests x 6 tokens = 24.
        self.assertFalse(cg._is_short_prefill(self._stager([0, 6]), 6))
        self.assertFalse(cg._is_short_prefill(self._stager([0, 6, 12, 18, 24], 4), 24))

    def test_short_prefill_and_mixed_batches_skip(self) -> None:
        self.assertTrue(cg._is_short_prefill(self._stager([0, 14]), 14))
        self.assertTrue(cg._is_short_prefill(self._stager([0, 20, 26], 2), 26))
        self.assertFalse(cg._is_short_prefill(self._stager([0, 7]), 7))

    def test_prefill_ahead_batch_key_is_also_checked(self) -> None:
        self.assertTrue(cg._is_short_prefill(self._stager([0, 14], key="_pa_cur"), 14))

    def test_missing_batch_does_not_block(self) -> None:
        st = types.SimpleNamespace(_early_cur=None, _pa_cur=None)
        self.assertFalse(cg._is_short_prefill(st, 6))


class FakeBuf:
    def __init__(self, tag):
        self.tag = tag
        self.copies = []
        self.keys = []
        self.zeros = []
        self.shape = (32, 12, 256)

    def __getitem__(self, key):
        self.keys.append(key)
        return self

    def copy_(self, other):
        key = self.keys[-1] if self.keys else None
        self.copies.append((key, other.tag if isinstance(other, FakeBuf) else other))

    def data_ptr(self):
        return 0x1000

    def zero_(self):
        self.zeros.append(self.keys[-1])


class FakeSlot:
    def __init__(self, tag):
        self.tag = tag
        self.index = int(tag) if str(tag).isdigit() else 0
        self.pending = False
        self.pending_n = 0
        self.flags = []
        self.mapped_tensor = FakeBuf("mapped-" + tag)

    def set_flag(self, value):
        self.flags.append(value)


class FakeTensor:
    def __init__(self, ptr=0x2000, nbytes=1 << 20):
        self._ptr = ptr
        self._nbytes = nbytes

    def data_ptr(self):
        return self._ptr

    def numel(self):
        return self._nbytes

    def element_size(self):
        return 1

    def is_contiguous(self):
        return True


class FakeCuda:
    capturing = False

    def is_current_stream_capturing(self):
        return self.capturing

    def current_stream(self):
        return types.SimpleNamespace(cuda_stream=0x1234)

    def synchronize(self):
        pass


class FakeTorch:
    cuda = FakeCuda()


class FakeLib:
    def __init__(self):
        self.calls = []

    def eng_gather_bf16(self, *args):
        self.calls.append(args)
        return 0


class FakeSlot2(FakeSlot):
    def __init__(self, tag):
        super().__init__(tag)
        self.layer = 1
        self.w_fd, self.w_off, self.s_fd, self.s_off = 10, 20, 30, 40
        self.dim, self.sb, self.v0, self.v1 = 256, 8, 0, 1000
        self.heads_valid = 12
        self.local_heads = 12
        self.data_host = 0x3000
        self.ids_buf = FakeBuf("ids")
        self.sw = types.SimpleNamespace(data_ptr=lambda: 0x4000)
        self.ss = types.SimpleNamespace(data_ptr=lambda: 0x5000)
        self.stats = ctypes.c_int64 * 5
        self.launches = []

    def launch_kernel(self, n):
        self.launches.append(n)


class FakeStager:
    def __init__(self, slots):
        self.rows_host = [FakeBuf("rows-" + s.tag) for s in slots]


class FallbackPublishTests(unittest.TestCase):
    def setUp(self) -> None:
        cg._STATE["armed"] = True
        self.slots = [FakeSlot("0"), FakeSlot("1")]
        self.ctrl = cg.CgController(None, None, None, None, self.slots, 8)
        self.stager = FakeStager(self.slots)

    def test_begin_step_clears_pending(self) -> None:
        self.slots[0].pending = True
        self.slots[0].pending_n = 6
        self.ctrl.engaged_step = True
        self.ctrl.begin_step()
        self.assertFalse(self.slots[0].pending)
        self.assertEqual(self.slots[0].pending_n, 0)
        self.assertFalse(self.ctrl.engaged_step)

    def test_after_stage_publishes_rows_when_cg_not_engaged(self) -> None:
        self.ctrl.after_stage(self.stager, 6)
        for slot in self.slots:
            self.assertEqual(slot.flags, [0, 1])
            self.assertEqual(len(slot.mapped_tensor.copies), 1)
            self.assertEqual(slot.mapped_tensor.copies[0][0], slice(None, 6, None))
        self.assertEqual(self.slots[0].mapped_tensor.copies, [(slice(None, 6, None), "rows-0")])
        self.assertEqual(self.slots[1].mapped_tensor.copies, [(slice(None, 6, None), "rows-1")])

    def test_after_stage_skips_when_cg_engaged_or_out_of_range(self) -> None:
        self.ctrl.engaged_step = True
        self.ctrl.after_stage(self.stager, 6)
        for slot in self.slots:
            self.assertEqual(slot.flags, [])
            self.assertEqual(slot.mapped_tensor.copies, [])
        self.ctrl.engaged_step = False
        self.ctrl.after_stage(self.stager, 0)
        self.ctrl.after_stage(self.stager, 9)  # above cap
        for slot in self.slots:
            self.assertEqual(slot.flags, [])
            self.assertEqual(slot.mapped_tensor.copies, [])

    def test_publish_failure_aborts_before_either_table_is_ready(self) -> None:
        class BadBuf(FakeBuf):
            def copy_(self, other):
                raise RuntimeError("copy failed")

        self.slots[1].mapped_tensor = BadBuf("bad")
        with redirect_stdout(StringIO()) as out:
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                self.ctrl.after_stage(self.stager, 6)
        self.assertEqual([s.flags for s in self.slots], [[0], [0]])
        self.assertIn(cg.LOG_DISARMED, out.getvalue())
        self.assertFalse(cg._STATE["armed"])

    def test_incomplete_refill_never_publishes(self) -> None:
        with redirect_stdout(StringIO()):
            self.stager.rows_host[1].shape = (1, 12, 256)
            with self.assertRaisesRegex(RuntimeError, "too few rows"):
                self.ctrl.after_stage(self.stager, 6)
            self.stager.rows_host.pop()
            with self.assertRaisesRegex(RuntimeError, "table count"):
                self.ctrl.after_stage(self.stager, 6)
        for slot in self.slots:
            self.assertNotIn(1, slot.flags)

    def test_native_disarm_is_not_a_refill(self) -> None:
        with redirect_stdout(StringIO()):
            self.ctrl.disarm(RuntimeError("gather failed"), publish_flags=True)
        self.assertEqual([s.flags for s in self.slots], [[], []])
        self.ctrl.after_stage(self.stager, 6)
        self.assertEqual([s.flags for s in self.slots], [[0, 1], [0, 1]])


def _stub_module(case, module):
    # Restore only our entry. A sys.modules snapshot also removes libraries
    # first imported during the test, which is unsafe for native extensions.
    name = module.__name__
    if name in sys.modules:
        case.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
    else:
        case.addCleanup(sys.modules.pop, name, None)
    sys.modules[name] = module


def _stage_fakes(case):
    native = types.ModuleType("engram_native_stage")
    native._STATE = {"armed": True, "engaged": True, "verify_left": 0}
    _stub_module(case, native)
    # The real capture probe also checks vLLM when Torch reports no capture.
    # Keep the probe under test without importing either native runtime.
    breakable = types.ModuleType("vllm.compilation.breakable_cudagraph")
    capture = types.SimpleNamespace(current=mock.Mock(return_value=None))
    breakable.BreakableCUDAGraphCapture = capture
    _stub_module(case, breakable)
    return native, capture


class GateTests(unittest.TestCase):
    def setUp(self) -> None:
        cg._STATE["armed"] = True
        self.slots = [FakeSlot("0")]
        self.ctrl = cg.CgController(None, types.SimpleNamespace(poll=None), None, None, self.slots, 32)
        self.ctrl.full_replay = True
        self.stager = types.SimpleNamespace(
            hash_host=None,
            rows_host=[FakeBuf("rows")],
            _early_cur=None,
            _pa_cur=None,
        )
        self.ens, self.capture = _stage_fakes(self)

    def tearDown(self) -> None:
        cg._STATE["armed"] = True

    def test_disabled_or_bad_n(self) -> None:
        cg._STATE["armed"] = False
        self.assertFalse(self.ctrl.try_launch(self.stager, 6))
        cg._STATE["armed"] = True
        self.assertFalse(self.ctrl.try_launch(self.stager, 0))
        self.assertFalse(self.ctrl.try_launch(self.stager, 33))

    def test_native_stage_must_be_verified(self) -> None:
        for state in (
            {"armed": False, "engaged": True, "verify_left": 0},
            {"armed": True, "engaged": False, "verify_left": 8},
            {"armed": True, "engaged": True, "verify_left": 1},
        ):
            self.ens._STATE = state
            self.assertFalse(self.ctrl.try_launch(self.stager, 6), state)

    def test_poll_path_is_unsupported(self) -> None:
        self.ctrl.nat = types.SimpleNamespace(poll=object())
        self.assertFalse(self.ctrl.try_launch(self.stager, 6))

    def test_short_prefill_skips_overlap(self) -> None:
        batch = types.SimpleNamespace(query_start_loc_np=[0, 14], num_reqs=1)
        self.stager._early_cur = batch
        self.assertFalse(self.ctrl.try_launch(self.stager, 14))

    def test_engaged_step_is_single_shot(self) -> None:
        self.ctrl.engaged_step = True
        self.assertFalse(self.ctrl.try_launch(self.stager, 6))


class StateFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        cg._STATE["armed"] = True
        self.ens, self.capture = _stage_fakes(self)
        self.lib = FakeLib()
        self.nat = types.SimpleNamespace(
            poll=None, lib=self.lib, lut=types.SimpleNamespace(data_ptr=lambda: 0x55)
        )
        self.slot = FakeSlot2("0")
        self.stager = types.SimpleNamespace(
            hash_host=FakeBuf("hash"),
            rows_host=[FakeBuf("rows-0")],
            _early_cur=None,
            _pa_cur=None,
        )
        self.ctrl = cg.CgController(
            self.stager, self.nat, FakeTorch(), None, [self.slot], 32
        )
        self.ctrl.kernel_verified = True
        self.ctrl.data_verified = True

    def tearDown(self) -> None:
        cg._STATE["armed"] = True
        FakeCuda.capturing = False

    def test_breakable_capture_blocks_mapped_gather_without_torch_capture(self):
        self.ctrl.full_replay = True
        self.capture.current.return_value = types.SimpleNamespace(_capturing=True)
        self.assertFalse(self.ctrl.try_launch(self.stager, 6))
        self.capture.current.assert_called_once_with()
        self.assertTrue(cg._STATE["armed"])
        self.assertFalse(self.lib.calls)
        self.assertFalse(self.slot.flags)
        self.assertFalse(self.slot.pending)

    def test_launch_publishes_flag_and_next_step_clears(self) -> None:
        self.ctrl.full_replay = True
        with redirect_stdout(StringIO()) as out:
            self.assertTrue(self.ctrl.try_launch(self.stager, 6))
        self.assertIn("dsv41: engram cg overlap engaged", out.getvalue())
        self.assertEqual(self.slot.flags, [0, 1])
        self.assertTrue(self.slot.pending)
        self.assertEqual(self.slot.pending_n, 6)
        self.assertTrue(self.ctrl.engaged_step)
        self.assertEqual(len(self.lib.calls), 1)
        args = self.lib.calls[0]
        self.assertEqual(len(args), 19)
        self.assertEqual(args[4:6], (256, 8))
        self.assertEqual(args[10:13], (6, 12, 12))  # n, heads_valid, local_heads
        self.assertEqual(args[17], 1)  # flags
        self.assertEqual(self.slot.ids_buf.copies, [(slice(None, 6, None), "hash")])
        self.ctrl.begin_step()
        self.assertFalse(self.slot.pending)
        self.assertFalse(self.ctrl.engaged_step)
        self.assertEqual(self.slot.flags, [0, 1])  # no extra publish on begin

    def test_after_stage_publish_after_disarm_keeps_captured_kernel_safe(self) -> None:
        self.slot.mapped_tensor = FakeBuf("mapped")
        self.ctrl.after_stage(self.stager, 6)
        self.assertEqual(self.slot.flags, [0, 1])
        self.assertEqual(self.slot.mapped_tensor.copies[0][1], "rows-0")

    def _two_tables(self):
        peer = FakeSlot2("1")
        peer.controller = self.ctrl
        self.ctrl.slots.append(peer)
        self.stager.rows_host.append(FakeBuf("rows-1"))
        self.nat.pool = self.enterContext(ThreadPoolExecutor(max_workers=2))
        self.ctrl.full_replay = True
        self.enterContext(redirect_stdout(StringIO()))
        return peer

    def test_both_workers_finish_before_either_flag_is_released(self):
        self._two_tables()
        gate = threading.Barrier(2)
        order = []

        def gather(slot, n):
            gate.wait(timeout=2)  # Both table reads can run concurrently.
            order.append(("read", slot.index))

        for slot in self.ctrl.slots:
            slot.set_flag = lambda value, i=slot.index: order.append((value, i))
        with mock.patch.object(self.ctrl, "_gather_slot", gather):
            self.assertTrue(self.ctrl.try_launch(self.stager, 6))
        self.assertEqual(order[:2], [(0, 0), (0, 1)])
        self.assertCountEqual(order[2:4], [("read", 0), ("read", 1)])
        self.assertEqual(order[4:], [(1, 0), (1, 1)])
        self.assertTrue(all(s.pending for s in self.ctrl.slots))

    def test_worker_failure_drains_peer_before_retry(self):
        self._two_tables()
        gate = threading.Barrier(2)
        release = threading.Event()
        done = threading.Event()

        def gather(slot, n):
            gate.wait(timeout=2)
            if slot.index == 0:
                raise OSError("read failed")
            if release.wait(timeout=2):
                done.set()

        def drain(jobs):
            self.assertEqual(len(jobs), 2)
            release.set()
            return wait(jobs)

        with mock.patch.object(self.ctrl, "_gather_slot", gather), \
                mock.patch("concurrent.futures.wait", drain):
            self.assertFalse(self.ctrl.try_launch(self.stager, 6))
        self.assertTrue(done.is_set())
        self.assertFalse(cg._STATE["armed"])
        for slot in self.ctrl.slots:
            self.assertFalse(slot.pending)
            self.assertEqual(slot.flags, [0])
        self.ctrl.after_stage(self.stager, 6)
        for slot in self.ctrl.slots:
            self.assertEqual(slot.flags, [0, 0, 1])
            self.assertEqual(slot.mapped_tensor.copies, [(slice(None, 6), "rows-" + slot.tag)])

    def test_failed_submit_drains_even_a_writer_without_a_returned_future(self):
        self._two_tables()
        pool = self.nat.pool
        submit, shutdown = pool.submit, pool.shutdown
        gate = threading.Barrier(3)
        release = threading.Event()
        done = []

        def gather(slot, n):
            gate.wait(timeout=2)
            if release.wait(timeout=2):
                done.append(slot.index)

        def enqueue(fn, slot, n):
            future = submit(fn, slot, n)
            if slot.index:
                gate.wait(timeout=2)
                raise RuntimeError("second submit failed after enqueue")
            return future

        def drain(**kwargs):
            release.set()
            return shutdown(**kwargs)

        with mock.patch.object(self.ctrl, "_gather_slot", gather), \
                mock.patch.object(pool, "submit", enqueue), \
                mock.patch.object(pool, "shutdown", side_effect=drain) as stop:
            self.assertFalse(self.ctrl.try_launch(self.stager, 6))
        stop.assert_called_once_with(wait=True, cancel_futures=True)
        self.assertIsNone(self.nat.pool)
        self.assertCountEqual(done, [0, 1])
        self.assertEqual([s.flags for s in self.ctrl.slots], [[0], [0]])
        self.ctrl.after_stage(self.stager, 6)
        self.assertEqual([s.flags for s in self.ctrl.slots], [[0, 0, 1], [0, 0, 1]])

    def test_padded_graph_tail_is_cleared_for_mapped_and_native_steps(self):
        self.ctrl.full_replay = True
        self.ctrl.expected_tokens, self.ctrl.padded_tokens = 6, 24
        with redirect_stdout(StringIO()):
            self.assertTrue(self.ctrl.try_launch(self.stager, 6))
        self.assertEqual(self.slot.mapped_tensor.zeros, [slice(6, 24)])
        self.ctrl.begin_step()
        self.ctrl.after_stage(self.stager, 6)
        self.assertEqual(self.slot.mapped_tensor.zeros, [slice(6, 24)] * 2)

    def test_large_padded_graph_needs_native_h2d_even_for_few_live_tokens(self):
        self.ctrl.full_replay = True
        self.ctrl.expected_tokens, self.ctrl.padded_tokens = 6, 48
        self.assertFalse(self.ctrl.try_launch(self.stager, 6))
        self.assertFalse(self.lib.calls)
        self.assertTrue(cg._STATE["armed"])
        self.assertFalse(self.slot.pending)

    def test_full_replay_refuses_an_incomplete_native_stage(self):
        self.ctrl.full_replay = True
        self.ctrl.expected_tokens, self.ctrl.padded_tokens = 6, 8
        for n in (0, 5):
            self.assertFalse(self.ctrl.try_launch(self.stager, n))
            with self.assertRaisesRegex(RuntimeError, "expected 6 staged tokens"):
                self.ctrl.after_stage(self.stager, n)
        self.assertFalse(self.slot.flags)

    def test_bad_mapped_verification_cannot_publish(self):
        self.ctrl.full_replay = True
        self.ctrl.data_verified = False
        with mock.patch.object(self.ctrl, "_check_slots", side_effect=RuntimeError("not bit exact")), \
                redirect_stdout(StringIO()):
            self.assertFalse(self.ctrl.try_launch(self.stager, 6))
        self.assertFalse(self.ctrl.data_verified)
        self.assertFalse(self.slot.pending)
        self.assertEqual(self.slot.flags, [0])

    def test_selftest_requires_a_ready_flag_before_any_gpu_wait(self):
        self.ctrl.kernel_verified = False
        self.ctrl.torch = mock.MagicMock()
        self.ctrl.driver = mock.Mock()
        self.slot.row_bytes = 16
        self.slot.flag_host, self.slot.flag_dev, self.slot.data_dev = 101, 102, 103
        self.slot.mapped_u8 = mock.MagicMock()
        with mock.patch.object(cg, "flag_acquire", side_effect=[0, 1]):
            with self.assertRaisesRegex(RuntimeError, "host flag"):
                self.ctrl._kernel_selftest()
            self.ctrl.driver.launch.assert_not_called()
            self.ctrl.torch.cuda.synchronize.assert_not_called()
            self.ctrl.driver.launch.side_effect = lambda *args: self.assertEqual(self.slot.flags[-1], 1)
            self.ctrl._kernel_selftest()
        self.assertTrue(self.ctrl.kernel_verified)
        self.ctrl.driver.launch.assert_called_once()

    def test_before_embed_launches_pending_kernel(self) -> None:
        self.ctrl.full_replay = True
        with redirect_stdout(StringIO()):
            self.assertTrue(self.ctrl.try_launch(self.stager, 6))

        class Engram:
            _dsv41_cg_slot = self.slot

            def __init__(self):
                self.embed_tokens = types.SimpleNamespace(_disk_lookup=lambda *a: None)

        engram = Engram()
        original = self.slot.launch_kernel

        def launch(n):
            self.assertEqual(self.slot.flags, [0, 1])
            original(n)

        with mock.patch.object(self.slot, "launch_kernel", launch):
            self.ctrl.before_embed(engram, types.SimpleNamespace(shape=(6, 24)))
        self.assertEqual(self.slot.launches, [6])
        self.assertFalse(self.slot.pending)

    def test_before_embed_mismatch_falls_back_eager(self) -> None:
        self.slot.pending = True
        self.slot.pending_n = 6
        calls = []

        class Emb:
            def _disk_lookup(self, *args):
                calls.append(args)

        class Engram:
            _dsv41_cg_slot = self.slot

            def __init__(self):
                self.embed_tokens = Emb()

            def _staged_rows_for_ubatch(self):
                return "staged"

        engram = Engram()
        with redirect_stdout(StringIO()) as out:
            self.ctrl.before_embed(engram, types.SimpleNamespace(shape=(7, 24)))
        self.assertEqual(self.slot.launches, [])
        self.assertEqual(len(calls), 1)
        self.assertIn(cg.LOG_DISARMED, out.getvalue())

    def test_eager_launch_failure_preserves_the_other_completed_table(self):
        peer = self._two_tables()
        self.assertTrue(self.ctrl.try_launch(self.stager, 6))
        eng = mock.Mock(_dsv41_cg_slot=self.slot)
        ids = types.SimpleNamespace(shape=(6, 24))
        with mock.patch.object(self.slot, "launch_kernel", side_effect=RuntimeError("launch failed")):
            self.ctrl.before_embed(eng, ids)
        eng.embed_tokens._disk_lookup.assert_called_once_with(ids, eng._staged_rows_for_ubatch())
        self.assertFalse(cg._STATE["armed"])
        self.assertTrue(peer.pending)
        self.ctrl.before_embed(types.SimpleNamespace(_dsv41_cg_slot=peer), ids)
        self.assertEqual(peer.launches, [6])

    def test_failed_eager_refill_stops_before_embedding_stale_rows(self):
        self.slot.pending = True
        self.slot.pending_n = 6
        eng = mock.Mock(_dsv41_cg_slot=self.slot)
        eng.embed_tokens._disk_lookup.side_effect = OSError("disk failed")
        with self.assertRaisesRegex(OSError, "disk failed"), redirect_stdout(StringIO()):
            self.ctrl.before_embed(eng, types.SimpleNamespace(shape=(7, 24)))
        self.assertEqual(self.slot.launches, [])

    def test_capture_records_wait_copy(self) -> None:
        FakeCuda.capturing = True

        class Engram:
            _dsv41_cg_slot = self.slot

            def __init__(self):
                self.embed_tokens = types.SimpleNamespace(_disk_lookup=lambda *a: None)

        self.ctrl.before_embed(Engram(), types.SimpleNamespace(shape=(6, 24)))
        self.assertEqual(self.slot.launches, [6])

    def test_capture_over_cap_is_not_recorded(self) -> None:
        FakeCuda.capturing = True

        class Engram:
            _dsv41_cg_slot = self.slot

            def __init__(self):
                self.embed_tokens = types.SimpleNamespace(_disk_lookup=lambda *a: None)

        self.ctrl.before_embed(Engram(), types.SimpleNamespace(shape=(33, 24)))
        self.assertEqual(self.slot.launches, [])


class DispatchTests(unittest.TestCase):
    class Batch:
        num_tokens = 6
        num_tokens_after_padding = 24

    def setUp(self):
        self.enterContext(mock.patch.dict(cg._STATE, armed=True))
        self.enterContext(redirect_stdout(StringIO()))
        self.full = object()
        self.slot = FakeSlot("0")
        self.ctrl = cg.CgController(None, types.SimpleNamespace(poll=None), None, None, [self.slot], 32)
        self.stager = types.SimpleNamespace(_cg_controller=self.ctrl, rows_host=[FakeBuf("rows")])

        class ModelState:
            def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                             attn_groups, kv_cache_config, for_capture=False):
                if block_tables == "fail":
                    raise RuntimeError("metadata failed")
                return "metadata"

            def prepare_inputs(self, input_batch, req_states):
                ctrl = self.engram_stager._cg_controller
                if req_states == "fail":
                    raise RuntimeError("inputs failed")
                return ctrl.full_replay

        cg._bind_full_replay(ModelState, self.full)
        cg._bind_full_replay(ModelState, self.full)
        self.state = ModelState()
        self.state.engram_stager = self.stager
        self.batch = self.Batch()

    def prepare(self, mode, batch=None, capture=False, fail=False):
        return self.state.prepare_attn(
            self.batch if batch is None else batch, mode, "fail" if fail else None,
            None, None, None, for_capture=capture,
        )

    def test_full_only_once_for_matching_input(self):
        self.assertEqual(self.prepare(self.full), "metadata")
        self.assertTrue(self.state.prepare_inputs(self.batch, None))
        self.assertFalse(self.ctrl.full_replay)
        self.assertEqual((self.ctrl.expected_tokens, self.ctrl.padded_tokens), (0, 0))
        self.assertFalse(self.state.prepare_inputs(self.batch, None))
        self.prepare(self.full)
        self.assertFalse(self.state.prepare_inputs(self.Batch(), None))
        self.assertFalse(self.state.prepare_inputs(self.batch, None))

    def test_unknown_graph_width_keeps_native_stage(self):
        for width in (None, 0, 5):
            self.batch.num_tokens_after_padding = width
            self.prepare(self.full)
            self.assertFalse(self.state.prepare_inputs(self.batch, None))

    def test_eager_piecewise_capture_and_unknown_never_start_a_worker(self):
        for mode, capture in (("NONE", False), ("PIECEWISE", False), (None, False),
                              (self.full, True), ("FULL", False)):
            self.prepare(mode, capture=capture)
            self.assertFalse(self.state.prepare_inputs(self.batch, None))
        unknown = object()
        self.prepare(self.full, batch=unknown)
        self.assertFalse(self.state.prepare_inputs(unknown, None))
        with mock.patch.object(self.ctrl, "native_verified", side_effect=AssertionError("unsafe dispatch")):
            for n in (1, 2, 5, 7, 24):
                self.assertFalse(self.ctrl.try_launch(self.stager, n))
        self.assertEqual(self.slot.flags, [])
        # A previously captured piecewise kernel must see the new rows.
        self.ctrl.after_stage(self.stager, 1)
        self.assertEqual(self.slot.flags, [0, 1])
        self.assertEqual(self.slot.mapped_tensor.copies, [(slice(None, 1), "rows")])

    def test_failed_stage_or_metadata_cannot_leak_full_decision(self):
        self.prepare(self.full)
        with self.assertRaisesRegex(RuntimeError, "metadata failed"):
            self.prepare(self.full, fail=True)
        self.assertFalse(self.state.prepare_inputs(self.batch, None))
        self.prepare(self.full)
        with self.assertRaisesRegex(RuntimeError, "inputs failed"):
            self.state.prepare_inputs(self.batch, "fail")
        self.assertFalse(self.ctrl.full_replay)
        self.assertFalse(self.state.prepare_inputs(self.batch, None))


class ContractTests(unittest.TestCase):
    def test_source_markers_and_no_em_dash(self) -> None:
        for path in (PATCH / "engram_cg_overlap.py", PATCH / "engram_cg_host.c", PATCH / "engram_cg_wait.cu"):
            text = path.read_text()
            self.assertNotIn("\u2014", text, path.name)
        src = (PATCH / "engram_cg_overlap.py").read_text()
        self.assertEqual(src.count(cg.LOG_ENGAGED), 2)
        self.assertEqual(src.count(cg.LOG_DISARMED), 2)
        self.assertIn("ld.acquire.sys", (PATCH / "engram_cg_wait.cu").read_text())
        self.assertIn("__nanosleep", (PATCH / "engram_cg_wait.cu").read_text())
        self.assertIn("engram_wait_copy_kernel", (PATCH / "engram_cg_wait.cu").read_text())
        self.assertIn("__ATOMIC_RELEASE", (PATCH / "engram_cg_host.c").read_text())

    def test_top_level_imports_are_stdlib_only(self) -> None:
        tree = ast.parse((PATCH / "engram_cg_overlap.py").read_text())
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        mods = {a.name for n in top if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module for n in top if isinstance(n, ast.ImportFrom)}
        self.assertEqual(
            mods,
            {"__future__", "ctypes", "hashlib", "os", "subprocess", "dataclasses", "pathlib"},
        )

    def test_hook_points_are_wired(self) -> None:
        native = (PATCH / "engram_native_stage.py").read_text()
        self.assertIn('cg = getattr(self, "_cg_controller", None)', native)
        self.assertIn('if cg is not None and _STATE["verify_left"] == 0:', native)
        self.assertIn("if cg.try_launch(self, n):", native)
        levers = (PATCH / "decode_levers.py").read_text()
        self.assertIn('("engram-cg-overlap", _install_engram_cg_overlap)', levers)
        self.assertIn("DSV41_ENGRAM_CG_OVERLAP", levers)
        cg_src = (PATCH / "engram_cg_overlap.py").read_text()
        self.assertIn('getattr(cls.stage, "_dsv41_native", False)', cg_src)
        self.assertIn("def embed(self, hash_ids):", cg_src)
        self.assertIn("engram._dsv41_cg_slot = slot", cg_src)
        self.assertIn("engram.embed_tokens._disk_lookup(hash_ids, engram._staged_rows_for_ubatch())", cg_src)

    def test_install_env_off_is_noop(self) -> None:
        self.assertEqual(cg.install({}), "off")


class MappedPointerTests(unittest.TestCase):
    def setUp(self):
        # Record ownership without mapping real memory or loading a driver.
        self.lib = mock.Mock()
        self.driver = object.__new__(cg.CudaDriver)
        self.driver.lib = self.lib
        self.lib.cuMemHostAlloc.side_effect = self.put_address(413)
        self.lib.cuMemHostGetDevicePointer_v2.side_effect = self.put_address(711)

    @staticmethod
    def put_address(address):
        def set_ptr(ptr, *_):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0] = address
            return 0

        return set_ptr

    def test_failed_allocation_owns_nothing(self):
        self.lib.cuMemHostAlloc.side_effect = None
        self.lib.cuMemHostAlloc.return_value = 2
        with self.assertRaises(cg.CudaDriverError):
            self.driver.host_alloc_mapped(80)
        self.lib.cuMemHostGetDevicePointer_v2.assert_not_called()
        self.lib.cuMemFreeHost.assert_not_called()

    def test_interrupted_mapping_releases_host(self):
        self.lib.cuMemHostGetDevicePointer_v2.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.driver.host_alloc_mapped(80)
        self.lib.cuMemFreeHost.assert_called_once()
        self.assertEqual(self.lib.cuMemFreeHost.call_args.args[0].value, 413)

    def test_missing_device_pointer_releases_host(self):
        self.lib.cuMemHostGetDevicePointer_v2.side_effect = self.put_address(0)
        with self.assertRaisesRegex(cg.CudaDriverError, "null"):
            self.driver.host_alloc_mapped(80)
        self.lib.cuMemFreeHost.assert_called_once()
        self.assertEqual(self.lib.cuMemFreeHost.call_args.args[0].value, 413)

    def test_mapping_error_releases_host(self):
        self.lib.cuMemHostGetDevicePointer_v2.side_effect = None
        self.lib.cuMemHostGetDevicePointer_v2.return_value = 1
        with self.assertRaises(cg.CudaDriverError):
            self.driver.host_alloc_mapped(80)
        self.lib.cuMemFreeHost.assert_called_once()
        self.assertEqual(self.lib.cuMemFreeHost.call_args.args[0].value, 413)

    def test_mapped_pair_transfers_ownership_to_caller(self):
        self.assertEqual(self.driver.host_alloc_mapped(80), (413, 711))
        self.lib.cuMemFreeHost.assert_not_called()


class AllocationTests(unittest.TestCase):
    def setUp(self):
        rows = types.SimpleNamespace(shape=(32, 12, 256), is_contiguous=lambda: True)
        emb = types.SimpleNamespace(part_n_hash_cols=12)
        eng = types.SimpleNamespace(prestage=True, staged_rows=rows, embed_tokens=emb)
        table = (0, 0, 0, 0, 256)
        nat = types.SimpleNamespace(
            tables=[table, table], max_tokens=32, heads_valid=12, local_heads=12
        )
        self.torch = types.SimpleNamespace(int32=object())
        self.stager = types.SimpleNamespace(
            _eng_native=nat, engrams=[eng, eng], rows_host=[rows, rows], max_tokens=32,
            hash_host=types.SimpleNamespace(shape=(32, 2, 12), dtype=self.torch.int32),
        )
        self.driver = self.enterContext(mock.patch.object(cg, "CudaDriver")).return_value
        self.driver.host_alloc_mapped.side_effect = [(101, 201), (102, 202)]
        self.slot = self.enterContext(mock.patch.object(cg, "CgSlot"))
        self.slot.side_effect = [
            types.SimpleNamespace(allocation_host=101),
            types.SimpleNamespace(allocation_host=102),
        ]

    def test_partial_slot_cleanup_includes_current_allocation(self):
        self.slot.side_effect = [types.SimpleNamespace(allocation_host=101), MemoryError()]
        with self.assertRaises(MemoryError):
            cg._build_controller(self.stager, self.torch)
        self.assertCountEqual(self.driver.free_host.call_args_list, [mock.call(101), mock.call(102)])

    def test_failed_second_alloc_releases_only_the_first(self):
        self.driver.host_alloc_mapped.side_effect = [(101, 201), MemoryError()]
        with self.assertRaises(MemoryError):
            cg._build_controller(self.stager, self.torch)
        self.driver.free_host.assert_called_once_with(101)

    def test_failed_controller_construction_releases_both_allocations(self):
        with mock.patch.object(cg, "CgController", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                cg._build_controller(self.stager, self.torch)
        self.assertCountEqual(self.driver.free_host.call_args_list, [mock.call(101), mock.call(102)])

    def test_controller_owns_allocations_after_success(self):
        controller = cg._build_controller(self.stager, self.torch)
        self.assertEqual([s.allocation_host for s in controller.slots], [101, 102])
        self.driver.free_host.assert_not_called()


class InstallTests(unittest.TestCase):
    def setUp(self) -> None:
        cg._STATE["armed"] = True

    def tearDown(self) -> None:
        cg._STATE["armed"] = True

    def _fake_vllm(self, native=True):
        class Engram:
            def embed(self, hash_ids):
                return ("embed", hash_ids)

            def _staged_rows_for_ubatch(self):
                return "rows"

            def __init__(self):
                self.embed_tokens = types.SimpleNamespace(_disk_lookup=lambda *a: None)

        class Stager:
            def __init__(self, hash_state, engrams):
                self._eng_native = None
                self.calls = []

            def stage(self, *args, **kwargs):
                return 7

        if native:
            Stager.stage._dsv41_native = True

        eng = types.ModuleType("vllm.models.deepseek_v4_1.common.engram")
        eng.EngramDiskStager = Stager
        eng.Engram = Engram
        names = [
            "vllm",
            "vllm.models",
            "vllm.models.deepseek_v4_1",
            "vllm.models.deepseek_v4_1.common",
        ]
        mods = {n: types.ModuleType(n) for n in names}
        mods["vllm.config.compilation"] = types.SimpleNamespace(
            CUDAGraphMode=types.SimpleNamespace(FULL=object())
        )
        mods["vllm.models.deepseek_v4_1.nvidia.model_state"] = types.SimpleNamespace(
            DeepseekV41ModelState=type("ModelState", (), {
                "prepare_attn": lambda *args, **kwargs: None,
                "prepare_inputs": lambda *args, **kwargs: None,
            })
        )
        mods.update({eng.__name__: eng, "torch": types.ModuleType("torch")})
        return mods, Stager, Engram

    def test_install_requires_native_stage(self) -> None:
        mods, Stager, Engram = self._fake_vllm(native=False)
        with mock.patch.dict(sys.modules, mods), redirect_stdout(StringIO()) as out:
            status = cg.install({cg.ENV_ENGRAM_CG_OVERLAP: "1"})
        self.assertIn("not installed", status)
        self.assertIn(cg.LOG_DISARMED, out.getvalue())
        self.assertFalse(getattr(Stager.stage, "_dsv41_cg", False))
        self.assertFalse(getattr(Engram.embed, "_dsv41_cg", False))

    def test_install_wraps_and_source_mismatch_disarms(self) -> None:
        mods, Stager, Engram = self._fake_vllm(native=True)
        with mock.patch.dict(sys.modules, mods), redirect_stdout(StringIO()) as out:
            status = cg.install({cg.ENV_ENGRAM_CG_OVERLAP: "1"})
            self.assertEqual(cg.install({cg.ENV_ENGRAM_CG_OVERLAP: "1"}), "already installed")
        self.assertIn("installed", status)
        self.assertTrue(getattr(Stager.stage, "_dsv41_cg", False))
        self.assertTrue(getattr(Engram.embed, "_dsv41_cg", False))
        # init wrapper falls back cleanly when the native stage is absent.
        with redirect_stdout(StringIO()) as out:
            st = Stager(None, [])
        self.assertIsNone(st._cg_controller)
        self.assertIn(cg.LOG_DISARMED, out.getvalue())
        # stage wrapper with no controller keeps the stock return value.
        self.assertEqual(st.stage(), 7)

    def test_stage_and_embed_wrappers_call_controller(self) -> None:
        mods, Stager, Engram = self._fake_vllm(native=True)
        with mock.patch.dict(sys.modules, mods), redirect_stdout(StringIO()):
            cg.install({cg.ENV_ENGRAM_CG_OVERLAP: "1"})
        order = []

        class Ctrl:
            def begin_step(self):
                order.append("begin")

            def after_stage(self, stager, ret):
                order.append(("after", ret))

        class Slot:
            def __init__(self):
                self.controller = self

            def before_embed(self, engram, hash_ids):
                order.append(("before_embed", hash_ids))

        st = Stager.__new__(Stager)
        st._cg_controller = Ctrl()
        self.assertEqual(st.stage("x"), 7)
        self.assertEqual(order, ["begin", ("after", 7)])

        order.clear()
        engram = Engram()
        engram._dsv41_cg_slot = Slot()
        self.assertEqual(engram.embed("ids"), ("embed", "ids"))
        self.assertEqual(order, [("before_embed", "ids")])


class DecodeLeverWiringTests(unittest.TestCase):
    def test_lever_gate_and_order(self) -> None:
        import decode_levers as dl

        src = (PATCH / "decode_levers.py").read_text()
        self.assertLess(
            src.index('("engram-native-stage", _install_engram_native_stage)'),
            src.index('("engram-cg-overlap", _install_engram_cg_overlap)'),
        )
        calls = []
        fake = types.ModuleType("engram_cg_overlap")
        fake.install = lambda: calls.append(1) or "installed"
        saved = sys.modules.get("engram_cg_overlap")
        sys.modules["engram_cg_overlap"] = fake
        try:
            with redirect_stdout(StringIO()):
                dl._install_engram_cg_overlap({})
                dl._install_engram_cg_overlap({"DSV41_ENGRAM_CG_OVERLAP": "0"})
                self.assertEqual(calls, [])
                dl._install_engram_cg_overlap({"DSV41_ENGRAM_CG_OVERLAP": "1"})
                self.assertEqual(calls, [1])
        finally:
            if saved is None:
                sys.modules.pop("engram_cg_overlap", None)
            else:
                sys.modules["engram_cg_overlap"] = saved


if __name__ == "__main__":
    unittest.main()
