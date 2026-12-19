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
import types
import unittest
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

    def __getitem__(self, key):
        self.keys.append(key)
        return self

    def copy_(self, other):
        key = self.keys[-1] if self.keys else None
        self.copies.append((key, other.tag if isinstance(other, FakeBuf) else other))

    def data_ptr(self):
        return 0x1000


class FakeThread:
    def __init__(self):
        self.joined = 0

    def join(self):
        self.joined += 1


class FakeSlot:
    def __init__(self, tag):
        self.tag = tag
        self.index = int(tag) if str(tag).isdigit() else 0
        self.pending = False
        self.pending_n = 0
        self.thread = None
        self.error = None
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

    def test_begin_step_joins_previous_thread_and_clears_pending(self) -> None:
        th = FakeThread()
        self.slots[0].thread = th
        self.slots[0].pending = True
        self.slots[0].pending_n = 6
        self.slots[0].error = "old"
        self.ctrl.engaged_step = True
        self.ctrl.begin_step()
        self.assertEqual(th.joined, 1)
        self.assertIsNone(self.slots[0].thread)
        self.assertFalse(self.slots[0].pending)
        self.assertEqual(self.slots[0].pending_n, 0)
        self.assertIsNone(self.slots[0].error)
        self.assertFalse(self.ctrl.engaged_step)

    def test_after_stage_publishes_rows_when_cg_not_engaged(self) -> None:
        self.ctrl.after_stage(self.stager, 6)
        for slot in self.slots:
            self.assertEqual(slot.flags, [1])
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

    def test_publish_failure_still_sets_flag(self) -> None:
        class BadBuf(FakeBuf):
            def copy_(self, other):
                raise RuntimeError("copy failed")

        self.slots[0].mapped_tensor = BadBuf("bad")
        with redirect_stdout(StringIO()) as out:
            self.ctrl.after_stage(self.stager, 6)
        self.assertEqual(self.slots[0].flags, [1])
        self.assertEqual(self.slots[1].flags, [1])
        self.assertIn(cg.LOG_DISARMED, out.getvalue())
        self.assertFalse(cg._STATE["armed"])


class GateTests(unittest.TestCase):
    def setUp(self) -> None:
        cg._STATE["armed"] = True
        self.slots = [FakeSlot("0")]
        self.ctrl = cg.CgController(None, types.SimpleNamespace(poll=None), None, None, self.slots, 32)
        self.stager = types.SimpleNamespace(
            hash_host=None,
            rows_host=[FakeBuf("rows")],
            _early_cur=None,
            _pa_cur=None,
        )
        self.ens = types.ModuleType("engram_native_stage")
        self.ens._STATE = {"armed": True, "engaged": True, "verify_left": 0}
        self.mods = mock.patch.dict(sys.modules, {"engram_native_stage": self.ens})
        self.mods.start()

    def tearDown(self) -> None:
        self.mods.stop()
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
        self.ens = types.ModuleType("engram_native_stage")
        self.ens._STATE = {"armed": True, "engaged": True, "verify_left": 0}
        self.mods = mock.patch.dict(sys.modules, {"engram_native_stage": self.ens})
        self.mods.start()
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
        self.mods.stop()
        cg._STATE["armed"] = True
        FakeCuda.capturing = False

    def test_background_launch_publishes_flag_and_next_step_clears(self) -> None:
        with redirect_stdout(StringIO()) as out:
            self.assertTrue(self.ctrl.try_launch(self.stager, 6))
        self.assertIn("dsv41: engram cg overlap engaged", out.getvalue())
        self.ctrl._join_slot(self.slot)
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
        self.assertEqual(self.slot.flags, [1])
        self.assertEqual(self.slot.mapped_tensor.copies[0][1], "rows-0")

    def test_before_embed_launches_pending_kernel(self) -> None:
        self.slot.pending = True
        self.slot.pending_n = 6

        class Engram:
            _dsv41_cg_slot = self.slot

            def __init__(self):
                self.embed_tokens = types.SimpleNamespace(_disk_lookup=lambda *a: None)

        engram = Engram()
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
            {"__future__", "ctypes", "hashlib", "os", "subprocess", "threading", "time", "dataclasses", "pathlib"},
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
