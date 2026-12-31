# SPDX-License-Identifier: MIT
"""Shift BF16 input rows from the head to the worker on the 1214 TP2 pack.

Uses the vLLM 179dd0fa9 embedding allocation interface, Apache-2.0,
https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/model_executor/layers.
Only the target constructor changes. Its native loader, local lookup and
TP sum still use shard_indices. DSpark must share the exact target module.
"""

from __future__ import annotations

from dataclasses import replace
from functools import wraps
import os


ENV_FLAG = "DSV41_ASYM_EMBED"
LOG_ENGAGED = "dsv41: asymmetric input embedding verified"
LOG_DISARMED = "dsv41: asymmetric input embedding FAILED"
VOCAB = 129280
WIDTH = 5120
ALIGNMENT = 64


def _require(ok, reason):
    if not ok:
        raise RuntimeError(f"{LOG_DISARMED} {reason}")


def _bounds(rank):
    _require(rank in (0, 1), "invalid TP rank")
    return (0, ALIGNMENT) if rank == 0 else (ALIGNMENT, VOCAB)


def _partition(layer, sizes):
    rank = layer.tp_rank
    start, end = _bounds(rank)
    old = layer.shard_indices
    half = VOCAB // 2
    _require(
        layer.tp_size == 2 and layer.use_fused_embedding
        and layer.num_embeddings == layer.num_embeddings_padded == VOCAB
        and layer.org_vocab_size == layer.org_vocab_size_padded == VOCAB
        and layer.embedding_dim == WIDTH and layer.padding_size == ALIGNMENT
        and layer.num_added_embeddings == layer.num_added_embeddings_per_partition == 0
        and sizes == [half]
        and old.org_vocab_start_index == old.padded_org_vocab_start_index == rank * half
        and old.org_vocab_end_index == old.padded_org_vocab_end_index == (rank + 1) * half
        and old.added_vocab_start_index == old.padded_added_vocab_start_index == VOCAB
        and old.added_vocab_end_index == old.padded_added_vocab_end_index == VOCAB,
        "expected the unpadded 1214 fused TP2 input embedding",
    )
    layer.shard_indices = replace(
        old, org_vocab_start_index=start, org_vocab_end_index=end,
        padded_org_vocab_start_index=start, padded_org_vocab_end_index=end,
    )
    layer.num_embeddings_per_partition = end - start
    layer.num_org_embeddings_per_partition = end - start
    return end - start


def _identity_order():
    # The native helper assumes equal shard widths. Our unpadded contiguous
    # ranges concatenate in token order. The separate LM head is unchanged.
    return list(range(VOCAB))


def _factory(original, plain, bf16):
    @wraps(original)
    def build(num_embeddings, embedding_dim, *, quant_config, prefix):
        _require(prefix in ("model.embed_tokens", "language_model.model.embed_tokens")
                 and (num_embeddings, embedding_dim) == (VOCAB, WIDTH),
                 "unexpected target input module")

        class Allocate(plain):
            def create_weights(
                self, layer, input_size_per_partition, output_partition_sizes,
                input_size, output_size, params_dtype, **attrs,
            ):
                if quant_config is not None:
                    chosen = quant_config.get_quant_method(layer, prefix=prefix)
                    _require(chosen is None or type(chosen) is plain,
                             "unsupported input embedding quantization")
                _require(params_dtype == bf16 and input_size_per_partition == input_size == WIDTH
                         and output_size == VOCAB, "expected a BF16 input table")
                local = _partition(layer, output_partition_sizes)
                native_load = attrs["weight_loader"]
                _require(native_load == layer.weight_loader, "unexpected loader")

                @wraps(native_load)
                def load(param, loaded_weight):
                    _require(param is layer.weight and param.output_dim == 0
                             and getattr(param, "packed_dim", None) is None
                             and loaded_weight.shape == (VOCAB, WIDTH)
                             and loaded_weight.dtype == bf16,
                             "expected full unsharded BF16 input weights")
                    native_load(param, loaded_weight)
                    layer._dsv41_input_loaded = True

                attrs["weight_loader"] = load
                return super().create_weights(
                    layer, input_size_per_partition, [local], input_size,
                    output_size, params_dtype=params_dtype, **attrs,
                )

        layer = original(
            num_embeddings, embedding_dim, quant_config=quant_config,
            prefix=prefix, quant_method=Allocate(),
        )
        layer.quant_method = plain()
        layer.get_sharded_to_full_mapping = _identity_order
        return layer

    build._dsv41_asymmetric = True
    return build


def _check_config(runner):
    # DeepseekV41Config flattens text_config into the top-level model.
    cfg = runner.model_config.hf_config
    method = getattr(runner.speculative_config, "method", None)
    _require(cfg.model_type == "deepseek_v41" and (cfg.vocab_size, cfg.hidden_size) == (VOCAB, WIDTH)
             and not getattr(cfg, "tie_word_embeddings", False) and not runner.lora_config
             and not runner.use_pp and (runner.speculative_config is None or method == "dspark"),
             "requires the untied 1214 target without adapters and DSpark or no draft")


def _verify_head(head, layer):
    """The output projection keeps equal TP2 shards after the input moves."""
    rows = VOCAB // 2
    state = getattr(head, "_dsv41_mxfp6", None)
    if state is None:
        _require(head.weight.shape == (rows, WIDTH), "unexpected output head shape")
        return

    # The MXFP6 loader can release both FP8 parameters after packing. Check
    # the live projection itself before accepting those empty placeholders.
    import dense_gemv_mxfp6 as mx6
    import torch

    name, kc, _ = mx6.CONFIGS[WIDTH, rows]
    _require(isinstance(state, mx6._ArmedMx6) and state.is_mx4 is False
             and state.key == (WIDTH, rows) and state.name == name == "lm_head"
             and (state.n, state.k, state.kc) == (rows, WIDTH, kc),
             "unexpected MXFP6 output head")
    idx = head.shard_indices
    start = layer.tp_rank * rows
    _require(head.tp_size == 2 and head.tp_rank == layer.tp_rank
             and head.num_embeddings_per_partition == rows
             and idx.org_vocab_start_index == start and idx.org_vocab_end_index == start + rows
             and idx.num_org_vocab_padding == 0, "unexpected MXFP6 output shard")
    tile = state.w_tile
    _require(tile is not None and tile.shape == (rows // 16, WIDTH // kc, mx6.tile_bytes_mx6(kc))
             and tile.is_cuda and tile.device == layer.weight.device == head.weight.device
             and tile.dtype == torch.uint8 and tile.is_contiguous()
             and tile.data_ptr() != layer.weight.data_ptr(), "unexpected MXFP6 output tile")
    if state.freed_fp8:
        scale = getattr(head, "weight_scale", None)
        _require(scale is not None and scale.shape == head.weight.shape == (0,)
                 and head.weight.dtype == torch.float8_e4m3fn and scale.dtype == torch.uint8
                 and scale.device == tile.device, "unexpected released FP8 output parameters")
    else:
        _require(head.weight.shape == (rows, WIDTH), "unexpected retained FP8 output head")


def _verify(runner, bf16):
    target = getattr(runner.model, "language_model", runner.model)
    layer = target.model.embed_tokens
    lo, hi = _bounds(layer.tp_rank)
    idx = layer.shard_indices
    _require(getattr(layer, "_dsv41_input_loaded", False)
             and idx.org_vocab_start_index == lo and idx.org_vocab_end_index == hi
             and idx.num_org_vocab_padding == 0 and layer.weight.shape == (hi - lo, WIDTH)
             and layer.weight.dtype == bf16 and layer.weight.is_contiguous()
             and target.lm_head.weight is not layer.weight, "unexpected loaded input table")
    _verify_head(target.lm_head, layer)
    if runner.speculative_config is not None:
        _require(runner.speculator.model.model.embed_tokens is layer,
                 "DSpark does not share the target input table")
    print(f"{LOG_ENGAGED} rank={layer.tp_rank} rows=[{lo},{hi}) bytes={(hi - lo) * WIDTH * 2}",
          flush=True)


def _loader(original, bf16):
    @wraps(original)
    def load(self, *args, **kwargs):
        _check_config(self)
        result = original(self, *args, **kwargs)
        _verify(self, bf16)
        return result

    load._dsv41_asymmetric = True
    return load


def install():
    if os.environ.get(ENV_FLAG, "0") != "1":
        return "off"
    import torch
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.models.deepseek_v4_1.nvidia import model

    if getattr(model.VocabParallelEmbedding, "_dsv41_asymmetric", False):
        return "already installed"
    model.VocabParallelEmbedding = _factory(
        model.VocabParallelEmbedding, UnquantizedEmbeddingMethod, torch.bfloat16,
    )
    return "armed"


def install_verifier():
    if os.environ.get(ENV_FLAG, "0") != "1":
        return "off"
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner.load_model, "_dsv41_asymmetric", False):
        return "already installed"
    GPUModelRunner.load_model = _loader(GPUModelRunner.load_model, torch.bfloat16)
    return "armed"
