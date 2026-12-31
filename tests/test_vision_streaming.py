"""CPU tests for lazy vision checkpoint handling and one-block ViT replay."""

from __future__ import annotations

import contextlib
import ctypes
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import vision_rank0_only as vision  # noqa: E402

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None


def _one_tensor(path, name):
    header = {name: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + struct.pack("<f", 2.0))


def _mixed_shard(path, base):
    header = {"layers.0.text": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
              "vision.norm.weight": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}
    raw = json.dumps(header).encode().ljust(base - 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + struct.pack("<ff", 1.0, 2.0))


class VisionIndexTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "preadv"), "preadv required")
    def test_headers_cover_short_exact_and_split_windows(self):
        real_open = os.open
        chunk = vision._ALIGN
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.safetensors"
            for base in (256, chunk, chunk + 1, 2 * chunk + 17):
                _mixed_shard(path, base)
                with (
                    self.subTest(base=base),
                    mock.patch.object(os, "O_DIRECT", 1 << 29, create=True),
                    mock.patch.object(os, "open", side_effect=lambda p, flags: real_open(p, os.O_RDONLY)) as direct,
                    mock.patch.object(vision, "open", side_effect=AssertionError("buffered read"), create=True),
                    mock.patch.object(vision, "_read_direct_window", wraps=vision._read_direct_window) as read,
                ):
                    entry, = vision._vision_plan(folder)
                    self.assertEqual((entry.name, entry.start, entry.end), ("vision.norm.weight", base + 4, base + 8))
                    direct.assert_called_once_with(path, os.O_RDONLY | os.O_DIRECT)
                    windows = [(0, min(base + 8, chunk))]
                    if base > chunk:
                        windows.append((chunk, base))
                    self.assertEqual([c.args[1:] for c in read.call_args_list], windows)

    @unittest.skipUnless(hasattr(os, "preadv"), "preadv required")
    def test_direct_header_io_failure_retries_complete_buffered_read(self):
        real_open, real_read = os.open, os.preadv
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.safetensors"
            base = vision._ALIGN + 257
            _mixed_shard(path, base)
            for failure in ("open", "first", "tail"):
                def direct(p, flags):
                    if failure == "open":
                        raise OSError("direct I/O unavailable")
                    return real_open(p, os.O_RDONLY)

                def read(fd, buffers, offset):
                    if failure == "first" or offset:
                        return 8  # Too short even though the length field could fit.
                    return real_read(fd, buffers, offset)

                with (
                    self.subTest(failure=failure),
                    mock.patch.object(os, "O_DIRECT", 1 << 29, create=True),
                    mock.patch.object(os, "open", side_effect=direct),
                    mock.patch.object(os, "preadv", side_effect=read),
                    mock.patch.object(os, "posix_fadvise", side_effect=OSError, create=True) as advise,
                ):
                    entry, = vision._vision_plan(folder)
                    self.assertEqual((entry.start, entry.end), (base + 4, base + 8))
                    if hasattr(os, "POSIX_FADV_RANDOM"):
                        advise.assert_called_once_with(mock.ANY, 0, 0, os.POSIX_FADV_RANDOM)

    @unittest.skipUnless(sys.platform == "linux" and hasattr(os, "O_DIRECT"), "Linux direct I/O required")
    def test_direct_scan_neither_populates_nor_evicts_header_pages(self):
        page = mmap.PAGESIZE
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)

        def resident(fd):
            vec = (ctypes.c_ubyte * 16)()
            with mmap.mmap(fd, len(vec) * page, access=mmap.ACCESS_COPY) as mapping:
                addr = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping))
                self.assertEqual(libc.mincore(addr, len(mapping), vec), 0)
            return [flag & 1 for flag in vec]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.safetensors"
            _mixed_shard(path, 16 * page)
            with path.open("rb") as fh:
                fd = fh.fileno()
                try:
                    direct = os.open(path, os.O_RDONLY | os.O_DIRECT)
                    try:
                        vision._read_direct_window(direct, 0, 8).close()
                    finally:
                        os.close(direct)
                    # Only this synthetic fixture is cold-started. Leave two warm pages.
                    os.fsync(fd)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                    for index in (0, 7):
                        os.pread(fd, 1, index * page)
                except OSError:
                    self.skipTest("test filesystem lacks direct I/O or advisory cache control")
                before = resident(fd)
                if not any(before) or all(before):
                    self.skipTest("test filesystem cannot prepare a partially cached fixture")
                entry, = vision._vision_plan(folder)
                self.assertEqual(entry.name, "vision.norm.weight")
                self.assertEqual(resident(fd), before)

    def test_bad_mixed_shard_does_not_silently_disappear(self):
        with tempfile.TemporaryDirectory() as folder:
            _one_tensor(Path(folder) / "a.safetensors", "vision.norm.weight")
            (Path(folder) / "b.safetensors").write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "Truncated header"):
                vision.resolve_vision_shards(folder)

    def test_duplicate_tensor_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("first", "second"):
                _one_tensor(Path(folder) / (name + ".safetensors"), "vision.blocks.2.weight")
            with self.assertRaisesRegex(ValueError, "Duplicate vision tensor"):
                vision._vision_plan(folder)

    def test_incomplete_payload_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.safetensors"
            _one_tensor(path, "vision.norm.weight")
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "truncated vision data"):
                vision._vision_plan(folder)

    def test_model_directory_never_inherits_other_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            active = Path(folder) / "a.safetensors"
            _one_tensor(active, "vision.norm.weight")
            with mock.patch.object(vision, "_LAZY_VISION_SHARDS", ["other.safetensors"]):
                self.assertEqual(vision.resolve_vision_shards(folder), [str(active)])

    def test_short_direct_read_never_zero_pads_missing_weights(self):
        with mock.patch.object(os, "preadv", return_value=127, create=True):
            with self.assertRaisesRegex(OSError, "short O_DIRECT read"):
                vision._read_direct_window(42, 0, 128)


@unittest.skipUnless(torch is not None, "torch and safetensors required for tensor tests")
class VisionStreamingTests(unittest.TestCase):
    def setUp(self):
        from torch import nn

        class Tower(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.patch_embed = nn.Linear(2, 2, bias=False)
                self.blocks = nn.ModuleList(
                    nn.Linear(2, 2, bias=False) for _ in range(cfg.vision_n_layers)
                )
                self.norm = nn.Linear(2, 2, bias=False)

            def forward(self, x):
                x = self.patch_embed(x)
                for layer in self.blocks:
                    x = x + layer(x)
                return self.norm(x)

        class FakeLoader:
            # AutoWeightsLoader in the pinned image returns loaded names, without
            # requiring coverage of all the module's parameters.
            def __init__(self, model):
                self.model = model

            def load_weights(self, weights):
                params = dict(self.model.named_parameters())
                names = set()
                for name, value in weights:
                    if name in names:
                        raise AssertionError(f"loaded twice: {name}")
                    params[name].copy_(value)
                    names.add(name)
                return names

        fake_modules = {
            "vllm.model_executor.models.utils": SimpleNamespace(AutoWeightsLoader=FakeLoader),
            "vllm.config": SimpleNamespace(set_current_vllm_config=lambda _: contextlib.nullcontext()),
            "vllm.utils.torch_utils": SimpleNamespace(set_default_torch_dtype=lambda _: contextlib.nullcontext()),
        }
        self.enterContext(mock.patch.dict(sys.modules, fake_modules))
        self.enterContext(torch.no_grad())
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = SimpleNamespace(vision_n_layers=3)
        self.ctx = {
            "vllm_config": object(),
            "dtype": torch.bfloat16,
            "model_dir": self.folder,
            "vit_cls": Tower,
            "aligner_cls": lambda _: nn.Linear(2, 2, bias=False),
        }
        self.eye = torch.eye(2, dtype=torch.bfloat16)
        save_file({
            "vision.patch_embed.weight": self.eye.clone(),
            "vision.norm.weight": self.eye.clone(),
            "aligner.weight": 2 * self.eye,
        }, str(self.folder / "base.safetensors"))
        for i in range(self.config.vision_n_layers):
            save_file({
                f"vision.blocks.{i}.weight": torch.tensor(
                    [[1, i], [i + 1, 1]], dtype=torch.bfloat16,
                ),
                "other.text": self.eye.clone(),
            }, str(self.folder / f"mixed{i}.safetensors"))

    def _tower(self, stream):
        mapper = SimpleNamespace(apply=lambda weights: iter(weights))
        return vision._make_tower(self.ctx, self.config, torch.device("cpu"), mapper, stream)

    def test_one_slot_matches_resident_for_multiple_images(self):
        full = self._tower(False)
        with mock.patch.object(vision, "_vision_plan", side_effect=AssertionError("metadata rescan")):
            streamed = self._tower(True)
        self.assertEqual(self.config.vision_n_layers, 3)
        self.assertEqual(len(list(streamed.vision.blocks.parameters())), 1)
        self.assertEqual(len(list(full.vision.blocks.parameters())), 3)
        self.assertFalse(streamed.vision.training)
        for x in (self.eye, self.eye.flip(0), self.eye):
            reference = full.aligner(full.vision(x))
            actual = streamed.aligner(streamed.vision(x))
            self.assertTrue(torch.equal(reference, actual))
        self.assertTrue(torch.equal(reference, torch.tensor([[44, 54], [24, 28]], dtype=torch.bfloat16)))

    def test_missing_block_fails_for_both_lazy_modes(self):
        (self.folder / "mixed1.safetensors").unlink()
        with self.assertRaisesRegex(RuntimeError, "vision.blocks.1.weight"):
            self._tower(False)
        with self.assertRaisesRegex(ValueError, "vision block 1"):
            self._tower(True)

    def test_missing_projector_detected_before_use(self):
        save_file({"vision.norm.weight": self.eye}, str(self.folder / "base.safetensors"))
        for stream in (True, False):
            with self.assertRaisesRegex(RuntimeError, "aligner.weight"):
                self._tower(stream)

    def test_installed_wrapper_restores_stubs_after_error_and_each_success(self):
        nn = torch.nn
        vl = SimpleNamespace(
            DeepseekV4ViT=self.ctx["vit_cls"],
            DeepseekV4Aligner=self.ctx["aligner_cls"],
            is_vit_use_data_parallel=lambda _: True,
        )

        class FakeModel(nn.Module):
            def __init__(self, *, vllm_config):
                super().__init__()
                self.config = vllm_config.model_config.hf_config
                self.language_model = nn.Linear(2, 2)
                self.vision = vl.DeepseekV4ViT(self.config)
                self.aligner = vl.DeepseekV4Aligner(self.config)

            def load_weights(self, weights):
                return [name for name, _ in weights]

            def _parse_and_validate_image_input(self, **kwargs):
                return kwargs.get("image")

            def embed_multimodal(self, **kwargs):
                return []

            def _process_image_input(self, image):
                if image.numel() == 0:
                    raise ValueError("bad pixels")
                return (self.aligner(self.vision(image)),)

        vl.DeepseekV41ForCausalLM = FakeModel
        self.config.vision_n_heads = 2
        model_config = SimpleNamespace(
            hf_config=self.config, dtype=torch.bfloat16, model=str(self.folder),
        )
        modules = {
            "vllm.models.deepseek_v4_1.nvidia": SimpleNamespace(vl_model=vl),
            "vllm.distributed": SimpleNamespace(
                get_tensor_model_parallel_rank=lambda: 0,
                get_tensor_model_parallel_world_size=lambda: 2,
                get_tp_group=lambda: None,
            ),
        }
        env = {
            "LANGUAGE_MODEL_ONLY": "0", "MM_ENCODER_TP_MODE": "data",
            vision.ENV_FLAG: "0", vision.ENV_LAZY_FLAG: "1", vision.ENV_STREAM_FLAG: "1",
        }
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict(os.environ, env),
            mock.patch.object(torch.cuda, "is_available", return_value=False),
        ):
            self.assertEqual(vision.install(), "armed")
            self.assertEqual(vision.install(), "already armed")
            model = FakeModel(vllm_config=SimpleNamespace(model_config=model_config))
            stubs = (model.vision, model.aligner)
            keys = ["image_start", "vision.norm.weight", "aligner.weight", "layers.1"]
            self.assertEqual(model.load_weights((k, 0) for k in keys), ["image_start", "layers.1"])
            self.assertEqual(model.embed_multimodal(), [])
            with self.assertRaisesRegex(ValueError, "bad pixels"):
                model.embed_multimodal(image=torch.empty(0))
            self.assertEqual((model.vision, model.aligner), stubs)
            reference = self._tower(False)
            for image in (self.eye, self.eye.flip(0)):
                actual, = model.embed_multimodal(image=image)
                self.assertTrue(torch.equal(actual, reference.aligner(reference.vision(image))))
                self.assertEqual((model.vision, model.aligner), stubs)

    @unittest.skipUnless(hasattr(os, "preadv"), "preadv required")
    def test_late_direct_failure_does_not_replay_first_window(self):
        path = self.folder / "base.safetensors"
        entries = vision._vision_entries([str(path)])
        real_open = os.open
        real_read = vision._read_direct_window
        calls = []

        def read(fd, start, end):
            calls.append(start)
            if len(calls) > 1:
                raise OSError("direct I/O interrupted")
            return real_read(fd, start, end)

        # Simulate a supported first read even on filesystems without O_DIRECT.
        with (
            mock.patch.object(vision, "_ODIR_WIN", 1),
            mock.patch.object(vision, "_read_direct_window", side_effect=read),
            mock.patch.object(os, "O_DIRECT", 1 << 29, create=True),
            mock.patch.object(os, "open", side_effect=lambda p, flags: real_open(p, os.O_RDONLY)),
        ):
            rows = list(vision._iter_vision_weights(entries))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(dict(rows)), 3)
        self.assertTrue(torch.equal(dict(rows)["aligner.weight"], 2 * self.eye))


if __name__ == "__main__":
    unittest.main()
