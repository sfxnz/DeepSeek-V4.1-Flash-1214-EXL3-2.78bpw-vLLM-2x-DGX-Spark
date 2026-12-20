# SPDX-License-Identifier: MIT
"""Exercise the post-draft allocator hook without CUDA, vLLM or model files."""
from __future__ import annotations

import io
import os
import sys
import unittest
import weakref
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "patch"))
import odirect_loader as loader  # noqa: E402


class DSparkDeepseekV4ForCausalLM:
    pass


class Window:
    def data_ptr(self):
        return loader.ALIGN


class PinnedTrimTests(unittest.TestCase):
    def setUp(self):
        self.log = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, {
            loader.ENV_FLAG: "1", loader.ENV_PINNED_TRIM: "1", loader.ENV_COLOAD: "0",
        }))
        self.trim = Mock()
        self.stats = Mock(side_effect=[
            {"allocated_bytes.current": 300, "active_bytes.current": 44},
            {"allocated_bytes.current": 44, "active_bytes.current": 44},
        ])
        self.torch = Obj(
            accelerator=Obj(memory=Obj(empty_host_cache=self.trim)),
            cuda=Obj(
                is_available=lambda: True, is_current_stream_capturing=lambda: False,
                empty_cache=Mock(), memory=Obj(host_memory_stats=self.stats),
            ),
            uint8="u8", empty=lambda *args, **kwargs: Window(),
        )
        self.enterContext(patch.dict(sys.modules, {"torch": self.torch}))

    def setup_loader(self, load_weights):
        default = Obj(DefaultModelLoader=type("Loader", (), {
            "load_weights": load_weights, "_prepare_weights": lambda self: None,
        }))
        utils = Obj(
            safetensors_weights_iterator=lambda *args, **kwargs: iter(()),
            DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS=1,
            DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE=1,
            _natural_sort_key=str, enable_tqdm=lambda _: False, _BAR_FORMAT="",
            should_skip_weight=lambda *args: False,
        )
        self.enterContext(patch.dict(sys.modules, {
            "vllm.model_executor.model_loader": Obj(default_loader=default, weight_utils=utils),
            "tqdm.auto": Obj(tqdm=lambda it, **kwargs: it),
            "vision_rank0_only": Obj(should_skip_local_shard=lambda path: False),
        }))
        self.assertEqual(loader.install(), "armed")
        self.assertEqual(loader.install(), "already armed")
        return default.DefaultModelLoader(), utils

    def test_trim_after_last_view_expires_and_only_on_draft(self):
        windows = []
        during_trim = []

        def shard(path, bufs, *args, **kwargs):
            windows.extend(weakref.ref(buf) for buf in bufs)
            yield "weight", bufs[0]

        def consume(self, model, config):
            for _, view in utils.safetensors_weights_iterator(["shard"], False):
                assert view is windows[-2]()
            # The consumer retains its last view after iterator exhaustion.
            assert view is windows[-2]()
            return "loaded"

        self.enterContext(patch.object(loader, "iter_shard_odirect", shard))
        self.enterContext(patch.object(loader, "_dtype_map", return_value={}))
        self.enterContext(patch.object(loader, "_trim_heap"))
        self.trim.side_effect = lambda: during_trim.append([ref() for ref in windows])
        default, utils = self.setup_loader(consume)
        default.load_weights(object(), None)
        self.trim.assert_not_called()
        self.assertEqual(default.load_weights(DSparkDeepseekV4ForCausalLM(), None), "loaded")
        self.assertEqual(during_trim, [[None] * 4])
        self.assertEqual(self.torch.cuda.empty_cache.call_count, 2)
        self.assertIn("owned_bytes=300->44 active_bytes=44->44 released_bytes=256", self.log.getvalue())

    def test_disabled_or_failed_load_does_not_trim(self):
        def load(self, model, fail):
            if fail:
                raise ValueError("weights")
        default, _ = self.setup_loader(load)
        with patch.dict(os.environ, {loader.ENV_PINNED_TRIM: "0"}):
            default.load_weights(DSparkDeepseekV4ForCausalLM(), False)
        with self.assertRaisesRegex(ValueError, "weights"):
            default.load_weights(DSparkDeepseekV4ForCausalLM(), True)
        self.trim.assert_not_called()
        self.assertIsNone(loader._TLS.model)

    def test_unavailable_allocator_or_capture_skips_trim(self):
        self.torch.cuda.is_current_stream_capturing = lambda: True
        loader._trim_pinned_after_draft()
        self.torch.cuda.is_current_stream_capturing = lambda: False
        self.torch.cuda.is_available = lambda: False
        loader._trim_pinned_after_draft()
        self.torch.cuda.is_available = lambda: True
        del self.torch.accelerator
        loader._trim_pinned_after_draft()
        self.assertIn("API unavailable", self.log.getvalue())
        self.trim.assert_not_called()
        self.stats.assert_not_called()

    def test_fallbacks_and_unknown_stats_do_not_claim_reclaimed_bytes(self):
        self.torch.accelerator = Obj(empty_host_cache=self.trim)
        self.stats.side_effect = RuntimeError("stats unavailable")
        loader._trim_pinned_after_draft()
        self.assertIn("released_bytes=None", self.log.getvalue())
        del self.torch.accelerator
        self.torch._C = Obj(_host_emptyCache=self.trim)
        self.trim.side_effect = RuntimeError("unsupported")
        loader._trim_pinned_after_draft()
        self.assertEqual(self.trim.call_count, 2)
        self.assertIn("unavailable (RuntimeError)", self.log.getvalue())

    def test_fallback_iterator_can_still_release_target_cache(self):
        def load(self, model, _):
            return list(utils.safetensors_weights_iterator([], False, safetensors_load_strategy="stock"))
        default, utils = self.setup_loader(load)
        self.assertEqual(default.load_weights(DSparkDeepseekV4ForCausalLM(), None), [])
        self.trim.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
