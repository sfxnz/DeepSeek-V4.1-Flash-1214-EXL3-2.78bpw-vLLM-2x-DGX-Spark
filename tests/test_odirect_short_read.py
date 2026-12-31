# SPDX-License-Identifier: MIT
"""Synthetic I/O only. No model files, CUDA imports, direct I/O or process groups."""
import concurrent.futures
import ctypes
import errno
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "guarded_loader", ROOT / "docker" / "patch" / "odirect_loader.py"
)
loader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(loader)
A = loader.ALIGN


class Reads:
    """Script libc results, using negative errno values to request failures."""

    def __init__(self, *steps):
        self.steps = iter(steps)
        self.calls = []

    def pread(self, fd, addr, size, offset):
        self.calls.append((addr.value, size.value, offset.value))
        result = next(self.steps)
        if result < 0:
            ctypes.set_errno(-result)
            return -1
        return result

    def installed(self):
        return patch.object(loader, "_get_libc", return_value=self)


class WindowTests(unittest.TestCase):
    def test_exact_clipped_tail_and_zero_length(self):
        io = Reads(A, 311)
        with io.installed():
            self.assertEqual(loader._pread_all(1, A, A, A, 4 * A), A)
            self.assertEqual(loader._pread_all(1, A, A, A, A + 311), 311)
            self.assertEqual(loader._pread_all(1, A, 0, A, A), 0)
        self.assertEqual(io.calls, [(A, A, A), (A, A, A)])

    def test_progress_and_interrupts_stay_within_the_original_window(self):
        io = Reads(-errno.EINTR, A, -errno.EINTR, A, 49)
        with io.installed():
            self.assertEqual(loader._pread_all(1, A, 3 * A, 2 * A, 4 * A + 49), 2 * A + 49)
        self.assertEqual(io.calls, [
            (A, 3 * A, 2 * A), (A, 3 * A, 2 * A),
            (2 * A, 2 * A, 3 * A), (2 * A, 2 * A, 3 * A),
            (3 * A, A, 4 * A),
        ])

    def test_large_window_without_allocating_its_payload(self):
        size = 1 << 32
        step = (1 << 31) - A
        io = Reads(step, step, 2 * A)
        with io.installed():
            self.assertEqual(loader._pread_all(1, A, size, size, 2 * size), size)
        self.assertEqual(io.calls[-1], (A + 2 * step, 2 * A, size + 2 * step))

    def test_short_intermediate_or_over_return_is_fatal_without_a_retry(self):
        for steps in ((0,), (1,), (512,), (A, 0), (A, 50), (A, 52), (2 * A + 1,)):
            io = Reads(*steps)
            with self.subTest(steps=steps), io.installed(), self.assertRaises(OSError) as caught:
                loader._pread_all(1, A, 2 * A, 0, A + 51)
            self.assertEqual(caught.exception.errno, errno.EIO)
            self.assertEqual(len(io.calls), len(steps))

    def test_invalid_windows_never_call_libc(self):
        io = Reads()
        for count, offset in ((A, 2 * A), (A, A), (2 * A, 0), (0, 2 * A)):
            with self.subTest(count=count, offset=offset), io.installed(), self.assertRaises(OSError):
                loader._pread_all(1, A, count, offset, A)
        for count, offset in ((-A, 0), (A - 1, 0), (A, 1), (A, -A)):
            with io.installed(), self.assertRaises(ValueError):
                loader._pread_all(1, A, count, offset, A)
        self.assertEqual(io.calls, [])

    def test_capability_error_after_progress_cannot_trigger_buffered_retry(self):
        io = Reads(A, -errno.EINVAL)
        with io.installed(), self.assertRaises(OSError) as caught:
            loader._pread_all(1, A, 2 * A, 0, 2 * A)
        self.assertNotIsInstance(caught.exception, loader._DirectUnavailable)
        self.assertEqual(caught.exception.errno, errno.EINVAL)


def shard(path, *lengths):
    header = {}
    offset = 0
    for i, length in enumerate(lengths):
        header[f"layers.{i}.a"] = {
            "dtype": "U8", "shape": [length], "data_offsets": [offset, offset + length],
        }
        offset += length
    data = json.dumps(header).encode().ljust(A - 8, b" ")
    path.write_bytes(struct.pack("<Q", len(data)) + data + bytes(offset))
    return str(path)


class ShardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = shard(self.root / "a", A, 37)
        self.b = shard(self.root / "b", A, 37)
        self.opts = dict(engram_disk=False, local_expert_ids=None, dtype_map={"U8": object()},
                         should_skip=lambda *args: False)
        self.tp = types.SimpleNamespace(
            world_size=2, device_communicator=types.SimpleNamespace(
                pynccl_comm=types.SimpleNamespace(disabled=False)
            )
        )
        tensor = type("Tensor", (), {})
        torch = types.SimpleNamespace(
            Tensor=tensor,
            cuda=types.SimpleNamespace(is_available=lambda: False, current_stream=lambda _: object(),
                                       Event=object),
        )
        modules = {
            "torch": torch,
            "vllm.distributed.parallel_state": types.SimpleNamespace(get_tp_group=lambda: self.tp),
            "vision_rank0_only": types.SimpleNamespace(enabled=lambda: False),
        }
        self.buffers = [tensor(), tensor()]
        self.addrs = [3 * A, 4 * A]
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.dict(os.environ, {loader.ENV_COLOAD: "1"}))
        self.enterContext(patch.object(os, "O_DIRECT", getattr(os, "O_DIRECT", 1), create=True))
        regular_open = os.open

        def direct_stub(path, flags):
            self.assertTrue(flags & os.O_DIRECT)
            return regular_open(path, flags & ~os.O_DIRECT)

        self.direct = self.enterContext(patch.object(os, "open", side_effect=direct_stub))
        self.vote = self.enterContext(patch.object(loader, "_coload_agree", return_value=False))
        self.yield_chunk = self.enterContext(patch.object(
            loader, "_yield_chunk_from_u8",
            side_effect=lambda buf, base, start, entries, dtypes: iter(e[0] for e in entries),
        ))
        self.addCleanup(self.pool.shutdown)

    def local(self, path=None):
        return loader.iter_shard_odirect(
            path or self.a, self.buffers, self.addrs, self.pool, win_size=A, **self.opts
        )

    def probe(self):
        return loader._try_setup_coload([self.a, self.b], **self.opts)

    def test_local_selected_range_and_final_padded_window(self):
        io = Reads(A, 37)
        with io.installed():
            self.assertEqual(list(self.local()), ["layers.0.a", "layers.1.a"])
        self.assertEqual(io.calls, [(3 * A, A, A), (4 * A, A, 2 * A)])
        self.opts["should_skip"] = lambda name, _: name == "layers.0.a"
        io = Reads(37)
        with io.installed():
            self.assertEqual(list(self.local()), ["layers.1.a"])
        self.assertEqual(io.calls, [(3 * A, A, 2 * A)])

    def test_local_refuses_truncation_or_growth_between_header_and_open(self):
        read_header = loader._read_safetensors_header
        for delta in (-1, 1):
            def changed(path):
                parsed = read_header(path)
                os.truncate(path, parsed[3] + delta)
                return parsed

            shard(Path(self.a), A, 37)
            io = Reads()
            with (self.subTest(delta=delta), io.installed(),
                  patch.object(loader, "_read_safetensors_header", side_effect=changed),
                  self.assertRaisesRegex(OSError, "size changed")):
                list(self.local())
            self.assertEqual(io.calls, [])
        self.yield_chunk.assert_not_called()

    def test_local_open_fallback_is_capability_only(self):
        for number, expected in ((errno.EINVAL, loader._ODirectUnsupported),
                                 (errno.EOPNOTSUPP, loader._ODirectUnsupported),
                                 (errno.EIO, OSError), (errno.EACCES, OSError),
                                 (errno.EMFILE, OSError), (errno.ENOENT, OSError)):
            self.direct.side_effect = OSError(number, "injected")
            with self.subTest(number=number), self.assertRaises(expected):
                list(self.local())
        self.yield_chunk.assert_not_called()

    def test_local_read_only_falls_back_before_progress_on_capability_errors(self):
        for result, expected in ((0, OSError), (31, OSError), (-errno.ENOMEM, OSError),
                                 (-errno.EIO, OSError), (-errno.EINVAL, loader._ODirectUnsupported)):
            with self.subTest(result=result), Reads(result).installed(), self.assertRaises(expected):
                list(self.local())
        self.yield_chunk.assert_not_called()

    def test_prefetch_fault_never_replays_or_yields_the_bad_buffer(self):
        for result in (0, 36, -errno.EIO, -errno.EINVAL):
            io = Reads(A, result)
            with self.subTest(result=result), io.installed():
                it = self.local()
                self.assertEqual(next(it), "layers.0.a")
                with self.assertRaises(OSError):
                    next(it)
                self.assertEqual(list(it), [])
            self.assertEqual(len(io.calls), 2)
        self.assertEqual(self.yield_chunk.call_count, 4)
        self.vote.assert_not_called()

    def test_oversized_mapping_closed_on_fault(self):
        mappings = []

        class Mapping(loader.mmap.mmap):
            def __new__(cls, *args):
                buf = super().__new__(cls, *args)
                mappings.append(buf)
                return buf

        path = shard(self.root / "large", A + 17)
        for result in (0, -errno.EINVAL):
            with (patch.object(loader.mmap, "mmap", Mapping), Reads(A, result).installed(),
                  self.assertRaises(OSError)):
                list(self.local(path))
            self.assertTrue(mappings[-1].closed)
        self.yield_chunk.assert_not_called()

    def test_failed_probe_uses_one_fatal_vote(self):
        for result in (0, A - 1, -errno.EIO, -errno.ENOMEM):
            self.vote.reset_mock()
            with self.subTest(result=result), Reads(result).installed(), self.assertRaises(OSError):
                self.probe()
            self.vote.assert_called_once_with(self.tp, [], None)
        self.vote.reset_mock()
        with patch.object(loader.mmap, "mmap", side_effect=OSError(errno.EINVAL, "mapping")):
            with self.assertRaises(OSError):
                self.probe()
        self.vote.assert_called_once_with(self.tp, [], None)

    def test_probe_reports_capability_failure_or_success_in_one_vote(self):
        for result, status in ((-errno.EINVAL, False), (-errno.EOPNOTSUPP, False), (A, True)):
            self.vote.reset_mock()
            self.vote.return_value = status
            with self.subTest(result=result), Reads(result).installed():
                self.assertEqual(self.probe() is not None, status)
            self.vote.assert_called_once()
            group, eligible, ok = self.vote.call_args.args
            self.assertIs(group, self.tp)
            self.assertEqual(len(eligible), 2)
            self.assertIs(ok, status)

    def test_probe_open_distinguishes_unavailable_and_fatal(self):
        self.direct.side_effect = OSError(errno.EOPNOTSUPP, "unavailable")
        self.assertIsNone(self.probe())
        self.vote.assert_called_once()
        self.assertIs(self.vote.call_args.args[-1], False)
        self.vote.reset_mock()
        self.direct.side_effect = OSError(errno.EIO, "hard fault")
        with self.assertRaises(OSError):
            self.probe()
        self.vote.assert_called_once_with(self.tp, [], None)

    def test_probe_detects_truncation_of_a_different_shard_before_exchange(self):
        plan = loader._plan_coload_shard

        def changed(path, **kwargs):
            meta = plan(path, **kwargs)
            if path == self.b:
                os.truncate(path, meta["file_size"] - 1)
            return meta

        with (patch.object(loader, "_plan_coload_shard", side_effect=changed),
              self.assertRaisesRegex(OSError, "size changed")):
            self.probe()
        self.vote.assert_called_once_with(self.tp, [], None)

    def test_post_vote_fault_does_not_transfer_fallback_or_vote_again(self):
        for rank in (0, 1):
            for cause in ("truncate", "short", "capability"):
                with self.subTest(rank=rank, cause=cause):
                    paths = [shard(self.root / name, A, 37) for name in ("a", "b")]
                    metas = [loader._plan_coload_shard(path, **self.opts) for path in paths]
                    if cause == "truncate":
                        os.truncate(paths[rank], metas[rank]["file_size"] - 1)
                    io = Reads(A, 0) if cause == "short" else Reads(-errno.EINVAL)
                    comm, tx, rx = Mock(), MagicMock(), MagicMock()
                    with io.installed(), self.assertRaises(OSError):
                        list(loader._iter_pair_coload(
                            *metas, rank, comm, object(), self.buffers, self.addrs, tx, rx,
                            self.pool, self.opts["dtype_map"],
                        ))
                    self.assertEqual(len(io.calls), {"truncate": 0, "short": 2, "capability": 1}[cause])
                    self.assertEqual(comm.mock_calls + tx.mock_calls + rx.mock_calls, [])
                    self.yield_chunk.assert_not_called()
                    self.vote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
