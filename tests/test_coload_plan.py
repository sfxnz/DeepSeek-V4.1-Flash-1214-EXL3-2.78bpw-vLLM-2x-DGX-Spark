"""TP plan agreement with tiny synthetic shard headers and a CPU Gloo stub."""

import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import odirect_loader as loader  # noqa: E402
import vision_rank0_only as vision  # noqa: E402


def shard(path, names):
    header = {
        name: {"dtype": "U8", "shape": [8], "data_offsets": [8 * i, 8 * (i + 1)]}
        for i, name in enumerate(names)
    }
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(8 * len(names)))
    return str(path)


def options(skip=()):
    return dict(
        engram_disk=True,
        should_skip=lambda name, ids: name in skip,
        local_expert_ids=None,
        dtype_map={"U8": object()},
    )


class ColoadPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = shard(self.root / "a.safetensors", ["layers.0.a", "layers.0.b"])
        self.b = shard(self.root / "b.safetensors", ["layers.1.a"])
        self.tp = types.SimpleNamespace(
            cpu_group=object(), world_size=2,
            device_communicator=types.SimpleNamespace(pynccl_comm=types.SimpleNamespace(disabled=False)),
        )

    def agree(self, local, peer, local_ok=True, peer_ok=1):
        def gather(out, state, *, group):
            self.assertIs(group, self.tp.cpu_group)
            self.assertEqual(len(state), 2)
            out[:] = [state, [peer_ok, loader._coload_signature(peer)]]

        torch = types.ModuleType("torch")
        torch.int64 = int
        torch.tensor = lambda data, *, dtype, device: data if device == "cpu" else self.fail()
        torch.zeros_like = lambda data: [0] * len(data)
        torch.distributed = types.ModuleType("torch.distributed")
        torch.distributed.all_gather = gather
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": torch.distributed}):
            return loader._coload_agree(self.tp, local, local_ok)

    def test_order_sizes_base_and_windows_must_match(self):
        a = loader._plan_coload_shard(self.a, **options())
        b = loader._plan_coload_shard(self.b, **options())
        self.assertTrue(self.agree([a, b], [dict(a, path="/other/node/a.safetensors"), b]))
        self.assertFalse(self.agree([a, b], [b, a]))
        first, last, entries = a["chunks"][0]
        for changed in (
            dict(a, file_size=a["file_size"] + 1),
            dict(a, data_base=a["data_base"] + 1),
            dict(a, chunks=[(first + 1, last, entries)]),
            dict(a, chunks=[(first, last - 1, entries)]),
        ):
            self.assertFalse(self.agree([a, b], [changed, b]))
        chunks = [(0, 4096, entries[:1]), (4096, 8192, entries[1:])]
        self.assertFalse(self.agree([dict(a, chunks=chunks)], [dict(a, chunks=chunks[::-1])]))

    def test_equal_size_and_bounds_cannot_hide_changed_header_or_filter(self):
        a = loader._plan_coload_shard(self.a, **options(skip={"layers.0.b"}))
        b = loader._plan_coload_shard(self.a, **options(skip={"layers.0.a"}))
        self.assertFalse(self.agree([a], [b]))
        shard(Path(self.a), ["layers.0.c", "layers.0.b"])
        c = loader._plan_coload_shard(self.a, **options(skip={"layers.0.b"}))
        self.assertEqual(a["file_size"], c["file_size"])
        self.assertEqual(a["chunks"][0][:2], c["chunks"][0][:2])
        self.assertFalse(self.agree([a], [c]))

    def test_probe_failure_falls_back_and_invalid_plan_aborts_both_peers(self):
        self.assertFalse(self.agree([], [], local_ok=False))
        self.assertFalse(self.agree([], [], peer_ok=0))
        with self.assertRaisesRegex(RuntimeError, "Invalid safetensors plan"):
            self.agree([], [], local_ok=None)
        with self.assertRaisesRegex(RuntimeError, "Invalid safetensors plan"):
            self.agree([], [], peer_ok=-1)

    def setup_coload(self, paths, **kwargs):
        ps = types.ModuleType("vllm.distributed.parallel_state")
        ps.get_tp_group = lambda: self.tp
        env = {loader.ENV_COLOAD: "1"}
        with (
            patch.dict(sys.modules, {ps.__name__: ps}),
            patch.dict(os.environ, env),
            patch.object(vision, "vision_boot_split_enabled", return_value=True),
            patch.object(vision, "is_pure_vision_shard", side_effect=AssertionError("second header read")),
            patch.object(loader.os, "O_DIRECT", 1, create=True),
            patch.object(loader.os, "open", return_value=123),
            patch.object(loader.os, "close"),
            patch.object(loader, "_pread_all", return_value=loader.ALIGN),
        ):
            return loader._try_setup_coload(paths, **kwargs)

    def test_one_header_read_per_shard_and_mixed_shards_stay_eligible(self):
        pure = shard(self.root / "v", ["vision.w", "aligner.x"])
        mixed = shard(self.root / "m", ["vision.w", "layers.1.z"])
        paths = [self.a, pure, mixed]
        with (
            patch.object(loader, "_coload_agree", return_value=True),
            patch.object(loader, "open", wraps=open, create=True) as reads,
        ):
            _, _, pairs, local = self.setup_coload(paths, **options())
        self.assertEqual([call.args for call in reads.call_args_list], [(path, "rb") for path in paths])
        self.assertEqual(local, [pure])
        self.assertEqual({meta["path"] for meta in pairs[0]}, {self.a, mixed})

    def test_insufficient_eligible_shards_do_not_leave_peer_waiting(self):
        for paths in ([self.a], [self.a, self.b]):
            with patch.object(loader, "_coload_agree", return_value=False) as agree:
                self.assertIsNone(self.setup_coload(paths, **options(skip={"layers.1.a"})))
                agree.assert_called_once_with(self.tp, [], False)

    def test_truncated_header_or_payload_signals_failure_to_peer(self):
        original = Path(self.a).read_bytes()
        for truncated in (original[:4], original[:9], original[:-1]):
            Path(self.a).write_bytes(truncated)
            with patch.object(loader, "_coload_agree", return_value=False) as agree:
                with self.assertRaises(ValueError):
                    self.setup_coload([self.a, self.b], **options())
                agree.assert_called_once_with(self.tp, [], None)


if __name__ == "__main__":
    unittest.main()
