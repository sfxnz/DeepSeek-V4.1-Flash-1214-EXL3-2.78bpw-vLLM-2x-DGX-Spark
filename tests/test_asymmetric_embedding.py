# SPDX-License-Identifier: MIT
"""Check the exact 1214 input layout, loader contract and failure modes on CPU."""
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "asymmetric_embedding.py").is_file() else HERE.parent / "docker/patch"))
import asymmetric_embedding as asym  # noqa: E402


@dataclass
class Indices:
    org_vocab_start_index: int
    org_vocab_end_index: int
    padded_org_vocab_start_index: int
    padded_org_vocab_end_index: int
    added_vocab_start_index: int = 129280
    added_vocab_end_index: int = 129280
    padded_added_vocab_start_index: int = 129280
    padded_added_vocab_end_index: int = 129280

    @property
    def num_org_vocab_padding(self):
        return self.padded_org_vocab_end_index - self.org_vocab_end_index


class Plain:
    def create_weights(self, layer, dim, sizes, *args, params_dtype, weight_loader):
        layer.weight = NS(shape=(sum(sizes), dim), dtype=params_dtype, output_dim=0,
                          weight_loader=weight_loader, is_contiguous=lambda: True)


def factory(rank, dtype="bf16", **overrides):
    def constructor(n, d, *, quant_config, prefix, quant_method):
        lo, hi = rank * (n // 2), (rank + 1) * (n // 2)

        def copy(param, source):
            indices = layer.shard_indices
            param.rows = range(indices.org_vocab_start_index, indices.org_vocab_end_index)

        layer = NS(
            num_embeddings=n, num_embeddings_padded=n, org_vocab_size=n, embedding_dim=d,
            org_vocab_size_padded=n, num_added_embeddings=0, padding_size=64,
            num_added_embeddings_per_partition=0, tp_rank=rank, tp_size=2, use_fused_embedding=True,
            shard_indices=Indices(lo, hi, lo, hi), weight_loader=copy,
        )
        vars(layer).update(overrides)
        quant_method.create_weights(
            layer, d, [n // 2], d, n, params_dtype=dtype, weight_loader=layer.weight_loader,
        )
        return layer

    return asym._factory(constructor, Plain, "bf16")


def build(rank, config=None, prefix="language_model.model.embed_tokens", **kwargs):
    return factory(rank, **kwargs)(129280, 5120, quant_config=config, prefix=prefix)


def mock_runner(shard, vision=True, draft=True):
    lang = NS(model=NS(embed_tokens=shard), lm_head=NS(weight=NS(shape=(64640, 5120))))
    spec = NS(model=NS(model=NS(embed_tokens=shard))) if draft else None
    return NS(
        model_config=NS(hf_config=NS(model_type="deepseek_v41", vocab_size=129280,
                                     hidden_size=5120, tie_word_embeddings=False)),
        model=NS(language_model=lang) if vision else lang, speculator=spec,
        speculative_config=NS(method="dspark") if draft else None,
        lora_config=None, use_pp=False,
    )


def load_shard(shard):
    shard.weight.weight_loader(shard.weight, NS(shape=(129280, 5120), dtype="bf16"))


def packed_runner(rank, released=True):
    import dense_gemv_mxfp6 as mx6

    shard = build(rank)
    load_shard(shard)
    shard.weight.device = "cuda:0"
    shard.weight.data_ptr = lambda: 16
    runner = mock_runner(shard)
    head = runner.model.language_model.lm_head
    lo, hi = rank * 64640, (rank + 1) * 64640
    head.tp_rank, head.tp_size = rank, 2
    head.num_embeddings_per_partition = 64640
    head.shard_indices = Indices(lo, hi, lo, hi)
    head.weight = NS(shape=(0,) if released else (64640, 5120), dtype="fp8", device="cuda:0")
    head.weight_scale = NS(shape=(0,) if released else (64640 * 160,), dtype="u8", device="cuda:0")
    tile = NS(shape=(4040, 10, 6400), dtype="u8", device="cuda:0",
              is_cuda=True, is_contiguous=lambda: True, data_ptr=lambda: 32)
    head._dsv41_mxfp6 = mx6._ArmedMx6(
        (5120, 64640), "lm_head", 64640, 5120, 512, False, tile, [], [], freed_fp8=released,
    )
    return runner


class TestAsymmetric(unittest.TestCase):
    def test_off_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            for value in (None, "0"):
                if value is not None:
                    os.environ[asym.ENV_FLAG] = value
                self.assertEqual(asym.install(), "off")
                self.assertEqual(asym.install_verifier(), "off")

    def test_loader_and_order_cover_entire_vocabulary(self):
        q = NS(get_quant_method=lambda *a, **kw: Plain())
        layers = [build(0), build(1, config=q, prefix="model.embed_tokens")]
        for layer in layers:
            load_shard(layer)
            self.assertIs(type(layer.quant_method), Plain)
            self.assertEqual(layer.weight.shape[0], len(layer.weight.rows))
            self.assertEqual(layer.num_embeddings_per_partition, layer.weight.shape[0])
            self.assertEqual(layer.num_org_embeddings_per_partition, layer.weight.shape[0])
            self.assertEqual(layer.get_sharded_to_full_mapping(), list(range(129280)))
        self.assertEqual(layers[0].weight.rows, range(0, 64))
        self.assertEqual(layers[1].weight.rows, range(64, 129280))
        delta = [(s.weight.shape[0] - 64640) * 5120 * 2 for s in layers]
        self.assertEqual(delta, [-661258240, 661258240])

    def test_verify_requires_correct_rows_and_shared_draft(self):
        for rank, row_range, size in ((0, "[0,64)", 655360), (1, "[64,129280)", 1323171840)):
            for vision in (True, False):
                for draft in (True, False):
                    shard = build(rank)
                    runner = mock_runner(shard, vision=vision, draft=draft)

                    def load(self, arg):
                        load_shard(shard)
                        return arg

                    with redirect_stdout(StringIO()) as output:
                        self.assertEqual(asym._loader(load, "bf16")(runner, 7), 7)
                    self.assertEqual(output.getvalue().strip(),
                                     f"{asym.LOG_ENGAGED} rank={rank} rows={row_range} bytes={size}")

    def test_mxfp6_head_with_released_or_retained_fp8(self):
        with patch.dict(sys.modules, torch=NS(uint8="u8", float8_e4m3fn="fp8")):
            for rank in (0, 1):
                for released in (False, True):
                    runner = packed_runner(rank, released)
                    with redirect_stdout(StringIO()) as output:
                        asym._verify(runner, "bf16")
                    self.assertIn(f"{asym.LOG_ENGAGED} rank={rank}", output.getvalue())

    def test_bad_packed_head_cannot_verify(self):
        cases = (
            ("head", "_dsv41_mxfp6", None), ("head", "_dsv41_mxfp6", NS()),
            ("head", "tp_rank", 0), ("head", "tp_size", 1),
            ("head", "num_embeddings_per_partition", 129216),
            ("head", "shard_indices", Indices(64, 129280, 64, 129280)),
            ("state", "is_mx4", True), ("state", "name", "wq_b"),
            ("state", "key", (5120, 129280)), ("state", "n", 129280),
            ("state", "k", 2560), ("state", "kc", 256), ("state", "w_tile", None),
            ("state", "freed_fp8", False),
            ("tile", "shape", (4040, 10, 4352)), ("tile", "shape", (4040, 20, 3200)),
            ("tile", "is_cuda", False), ("tile", "device", "cuda:1"), ("tile", "dtype", "bf16"),
            ("tile", "is_contiguous", lambda: False), ("tile", "data_ptr", lambda: 16),
            ("weight", "shape", (1,)), ("weight", "dtype", "bf16"), ("weight", "device", "cpu"),
            ("scale", "shape", (1,)), ("scale", "dtype", "fp8"), ("scale", "device", "cpu"),
        )
        with patch.dict(sys.modules, torch=NS(uint8="u8", float8_e4m3fn="fp8")):
            for part, field, value in cases:
                with self.subTest(part=part, field=field, value=value):
                    runner = packed_runner(1)
                    head = runner.model.language_model.lm_head
                    state = head._dsv41_mxfp6
                    parts = dict(head=head, state=state, tile=state.w_tile,
                                 weight=head.weight, scale=head.weight_scale)
                    setattr(parts[part], field, value)
                    with self.assertRaisesRegex(RuntimeError, asym.LOG_DISARMED):
                        asym._verify(runner, "bf16")

    def test_bad_shard_and_quantization_raise(self):
        for field, value in (
            ("use_fused_embedding", False), ("tp_size", 1), ("num_added_embeddings", 1),
            ("org_vocab_size", 129279), ("padding_size", 128), ("dtype", "fp32"),
            ("shard_indices", Indices(0, 64640, 0, 64640, added_vocab_start_index=129279)),
            ("prefix", "draft.embed_tokens"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, asym.LOG_DISARMED):
                build(0, **{field: value})
        with self.assertRaisesRegex(RuntimeError, "quantization"):
            build(0, config=NS(get_quant_method=lambda *a, **kw: object()))
        with self.assertRaisesRegex(RuntimeError, "rank"):
            build(2)
        with self.assertRaisesRegex(RuntimeError, "unexpected target"):
            factory(1)(129280, 4096, quant_config=None, prefix="model.embed_tokens")

    def test_wrong_or_missing_checkpoint_cannot_verify(self):
        shard = build(1)
        for shape, dt in (((64640, 5120), "bf16"), ((129280, 5120), "fp16")):
            with self.assertRaisesRegex(RuntimeError, "full unsharded"):
                shard.weight.weight_loader(shard.weight, NS(shape=shape, dtype=dt))
        with self.assertRaisesRegex(RuntimeError, "loaded input"):
            asym._verify(mock_runner(shard), "bf16")
        load_shard(shard)
        runner = mock_runner(shard)
        runner.speculator.model.model.embed_tokens = build(1)
        with self.assertRaisesRegex(RuntimeError, "DSpark"):
            asym._verify(runner, "bf16")
        runner.model.language_model.lm_head.weight = shard.weight
        with self.assertRaisesRegex(RuntimeError, "loaded input"):
            asym._verify(runner, "bf16")

    def test_unsupported_runner_rejected_before_load(self):
        for field, value in (("lora_config", True), ("use_pp", True),
                             ("speculative_config", NS(method="mtp")), ("tied", True)):
            runner = mock_runner(build(0))
            if field == "tied":
                runner.model_config.hf_config.tie_word_embeddings = value
            else:
                setattr(runner, field, value)
            with self.assertRaisesRegex(RuntimeError, "untied"):
                asym._loader(lambda _: self.fail("invoked native loader"), "bf16")(runner)


if __name__ == "__main__":
    unittest.main()
