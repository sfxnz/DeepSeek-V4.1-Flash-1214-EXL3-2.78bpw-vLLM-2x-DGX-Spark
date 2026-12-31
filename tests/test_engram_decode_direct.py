# SPDX-License-Identifier: MIT
"""Exercise direct Engram decode dispatch with stub queues, no device or build."""

from __future__ import annotations

import os
import sys
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import engram_cg_overlap as cg  # noqa: E402
import engram_native_stage as ens  # noqa: E402


def buf(ptr):
    return NS(data_ptr=lambda: ptr)


class DecodeDirectTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(ens._STATE, armed=True, verify_left=8))
        self.enterContext(mock.patch.dict(cg._STATE, armed=True))
        self.os = self.enterContext(mock.patch.object(ens, "os", wraps=os))
        self.os.environ = {ens.ENV_DECODE_DIRECT: "1"}
        self.os.O_DIRECT, self.os.O_RDONLY = 16384, 0
        self.os.open.side_effect = [110, 111, 120, 121]
        self.os.close.return_value = None
        self.exit_hook = self.enterContext(mock.patch("atexit.register"))
        self.lib = self.enterContext(mock.patch.object(ens, "_lib")).return_value
        self.lib.eng_dio_align.return_value = 512
        self.lib.eng_aio_create.side_effect = [51, 52]
        self.lib.eng_gather_bf16.return_value = 0
        self.lib.eng_gather_bf16_aio.return_value = 0
        self.torch = mock.Mock()
        values = self.torch.arange.return_value.to.return_value.view.return_value
        values.to.return_value.contiguous.return_value = buf(22)
        self.torch.empty.side_effect = [buf(i) for i in (50, 51, 60, 61)]
        h = NS(dim=lambda: 3, dtype=self.torch.int32, is_contiguous=lambda: True,
               data_ptr=lambda: 100, shape=(32, 2, 12))
        self.stager = NS(hash_host=h, head_start=0, head_end=12, local_heads=12, dim=256,
                         max_tokens=32, engrams=[], rows_host=[])
        for i, fd in enumerate((10, 20)):
            disk = NS(w_fd=fd, s_fd=fd + 1, w_off=1000, s_off=2000, dim=256, sb=8)
            emb = NS(disk=disk, vocab_start_idx=101, vocab_end_idx=201)
            self.stager.engrams.append(NS(embed_tokens=emb, layer_hash_index=i))
            self.stager.rows_host.append(NS(dtype=self.torch.bfloat16, shape=(32, 12, 256),
                                             is_contiguous=lambda: True, data_ptr=lambda p=i: 40 + p))

    def prepare(self):
        with redirect_stdout(StringIO()) as out:
            nat = ens._NativeStager(self.stager, self.torch)
        self.addCleanup(nat.pool.shutdown)
        if nat._dio_ready:
            self.addCleanup(nat._close_short_direct)
        self.log = out.getvalue()
        return nat

    def test_default_decode_stays_buffered(self):
        self.assertFalse(ens.decode_direct_enabled({}))
        self.assertTrue(ens.decode_direct_enabled({ens.ENV_DECODE_DIRECT: "1"}))
        self.os.environ.clear()
        nat = self.prepare()
        self.assertTrue(nat._dio_ready)  # short prefill still has its queues
        nat.gather(self.stager, 6)
        self.lib.eng_gather_bf16_aio.assert_not_called()
        self.assertEqual(self.lib.eng_gather_bf16.call_count, 2)

    def test_concurrent_queue_per_table_and_interleaved_hash_stride(self):
        nat = self.prepare()
        self.assertIn("decode direct armed", self.log)
        self.assertEqual(self.os.open.call_args_list[0], mock.call("/proc/self/fd/10", 16384))
        gate = threading.Barrier(2)

        def concurrent(*args):
            gate.wait(timeout=2)
            return 0

        self.lib.eng_gather_bf16_aio.side_effect = concurrent
        for c, n in ((1, 6), (4, 16), (8, 24), (16, 32)):
            self.stager._early_cur = NS(num_reqs=c, query_start_loc_np=list(range(0, n+1, n//c)))
            nat.gather(self.stager, n)
            self.assertTrue(nat.check_direct)
            calls = sorted(x.args for x in self.lib.eng_gather_bf16_aio.call_args_list[-2:])
            self.assertEqual(calls[0][:-1], (51, 512, 110, 1000, 111, 2000, 256, 8, 101, 201,
                                             100, 24, n, 12, 12, 22, 40, 50, 60))
            self.assertEqual(calls[1][:-1], (52, 512, 120, 1000, 121, 2000, 256, 8, 101, 201,
                                             148, 24, n, 12, 12, 22, 41, 51, 61))
        self.lib.eng_gather_bf16.assert_not_called()
        self.assertEqual(self.lib.eng_aio_create.call_count, 2)

    def test_independent_short_prefill_switch(self):
        self.os.environ[ens.ENV_SHORT_DIRECT] = "0"
        nat = self.prepare()
        self.stager._early_cur = NS(num_reqs=1, query_start_loc_np=[0, 14])
        nat.gather(self.stager, 14)
        self.lib.eng_gather_bf16_aio.assert_not_called()
        self.assertEqual(self.lib.eng_gather_bf16.call_count, 2)
        self.assertFalse(nat.check_direct)
        nat.gather(self.stager, 6)
        self.assertEqual(self.lib.eng_gather_bf16_aio.call_count, 2)

    def test_incomplete_setup_closes_every_resource_and_disarms(self):
        self.lib.eng_aio_create.side_effect = [51, 0]
        nat = self.prepare()
        self.assertFalse(nat.decode_direct)
        self.assertIn("decode direct DISABLED", self.log)
        self.lib.eng_aio_destroy.assert_called_once_with(51)
        self.assertEqual(self.os.close.call_count, 4)
        self.exit_hook.assert_not_called()
        nat.gather(self.stager, 6)
        self.lib.eng_gather_bf16_aio.assert_not_called()

    def test_unsupported_direct_io_falls_back_before_gather(self):
        self.lib.eng_dio_align.return_value = 0
        nat = self.prepare()
        self.assertFalse(nat.decode_direct)
        self.lib.eng_aio_create.assert_not_called()
        self.os.close.assert_called_once_with(110)

    @staticmethod
    def slot():
        return NS(index=1, ids_buf=buf(33), heads_valid=12, local_heads=12, data_host=77,
                  sw=buf(88), ss=buf(99), stats=[0]*5, w_fd=20, s_fd=21, w_off=1000,
                  s_off=2000, dim=256, sb=8, v0=101, v1=201, layer=1, set_flag=mock.Mock())

    def mapped_step(self, ctrl, n):
        ctrl.begin_step()
        ctrl.full_replay = ctrl.kernel_verified = ctrl.data_verified = True
        with mock.patch.object(ctrl, "_prepare_ids"), mock.patch.object(ctrl, "native_verified", return_value=True), \
                mock.patch.object(cg, "_capturing", return_value=False):
            self.assertTrue(ctrl.try_launch(self.stager, n))

    def test_mapped_gather_uses_contiguous_ids_and_mapped_output(self):
        slot = self.slot()
        ctrl = cg.CgController(self.stager, self.prepare(), self.torch, None, [slot], 32)
        with redirect_stdout(StringIO()):
            self.mapped_step(ctrl, 32)
        self.lib.eng_gather_bf16_aio.assert_called_once_with(
            52, 512, 120, 1000, 121, 2000, 256, 8, 101, 201, 33, 12, 32, 12, 12, 22,
            77, 88, 99, slot.stats,
        )
        self.lib.eng_gather_bf16.assert_not_called()
        self.assertEqual(slot.set_flag.call_args_list, [mock.call(0), mock.call(1)])

    def test_overlapped_direct_error_refills_before_publishing(self):
        slot, nat = self.slot(), self.prepare()
        ctrl = cg.CgController(self.stager, nat, self.torch, None, [slot], 32)
        self.lib.eng_gather_bf16_aio.return_value = -5
        timeline = []
        self.lib.eng_gather_bf16.side_effect = lambda *args: timeline.append(("retry", args[14])) or 0
        slot.set_flag.side_effect = lambda value: timeline.append(("publish", value))
        with redirect_stdout(StringIO()) as out:
            self.mapped_step(ctrl, 6)
        self.assertIn("DISABLED -> buffered", out.getvalue())
        self.assertEqual(timeline, [("publish", 0), ("retry", 77), ("publish", 1)])
        self.assertFalse(nat.decode_direct)
        self.mapped_step(ctrl, 6)
        self.lib.eng_gather_bf16_aio.assert_called_once()
        self.assertTrue(cg._STATE["armed"])

    def test_shutdown_destroys_queues_once_and_blocks_further_reads(self):
        nat = self.prepare()
        nat._close_short_direct()
        nat._close_short_direct()
        self.assertEqual(self.lib.eng_aio_destroy.call_args_list, [mock.call(51), mock.call(52)])
        self.assertEqual(self.os.close.call_count, 4)
        self.assertFalse(nat._direct_gather(1, 0, 12, 6, 0, 0, 0, None))
        self.lib.eng_gather_bf16_aio.assert_not_called()


if __name__ == "__main__":
    unittest.main()
