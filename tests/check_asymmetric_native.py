# SPDX-License-Identifier: MIT
"""Check the pinned vLLM input embedding using tiny CPU row signatures.

Run only against trusted local vLLM source at 179dd0fa9, Apache-2.0,
https://github.com/vllm-project/vllm. This script executes selected methods
from the package source. CUDA lookup and collective operations are simulated.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np

from test_asymmetric_embedding import asym, mock_runner


class Tensor:
    """Carry exact BF16-friendly vocabulary IDs in three small channels."""
    dtype = "bf16"
    ndim = 2

    def __init__(self, rows, width, dtype=None):
        self.shape = (rows, width)
        self.data = self
        self.values = np.zeros((rows, 3), dtype=np.float32)

    def __getitem__(self, key):
        item = Tensor(0, self.shape[1])
        item.values = self.values[key]
        item.shape = (len(item.values), self.shape[1])
        return item

    def narrow(self, dim, start, length):
        assert dim == 0
        return self[start:start + length]

    def copy_(self, other):
        assert self.shape == other.shape
        self.values[:] = other.values

    def fill_(self, val):
        self.values.fill(val)

    def is_contiguous(self):
        return self.values.flags.c_contiguous


class Module:
    def register_parameter(self, name, value):
        setattr(self, name, value)

    def parameters(self):
        return [self.weight]


def native(root, rank):
    layer = root / "model_executor/layers"
    filename = layer / "vocab_parallel_embedding.py"
    env = dict(
        __name__=__name__, dataclass=dataclass, inspect=inspect,
        PluggableLayer=Module, QuantizeMethodBase=object, DEFAULT_VOCAB_PADDING_SIZE=64,
        Parameter=lambda t, requires_grad: t, BasevLLMParameter=type("Base", (), {}),
        ParallelLMHead=type("Head", (), {}), divide=lambda x, y: x // y,
        set_weight_attrs=lambda param, attrs: vars(param).update(attrs),
        torch=NS(empty=Tensor, get_default_dtype=lambda: "bf16"),
        current_platform=NS(is_cuda=lambda: True),
        get_tensor_model_parallel_rank=lambda: rank,
        get_tensor_model_parallel_world_size=lambda: 2,
        tensor_model_parallel_all_reduce=lambda x: x,
    )
    names = {
        "UnquantizedEmbeddingMethod", "pad_vocab_size", "vocab_range_from_per_partition_vocab_size",
        "vocab_range_from_global_vocab_size", "VocabParallelEmbeddingShardIndices",
        "get_masked_input_and_mask", "VocabParallelEmbedding", "method_has_implemented_embedding",
    }
    for path in (layer / "quantization/base_config.py", filename):
        for node in ast.parse(path.read_text()).body:
            if getattr(node, "name", None) not in names:
                continue
            if node.name in ("VocabParallelEmbedding", "get_masked_input_and_mask"):
                node.decorator_list = []
            exec(compile(ast.Module([node], []), str(path), "exec"), env)

    def lookup(ids, table, *bounds):
        index, masked = env["get_masked_input_and_mask"](ids, *bounds)
        result = table.values[index]
        result[masked] = 0
        return result

    env["ops"] = NS(vocab_parallel_embedding=lookup)
    return env["VocabParallelEmbedding"], env["UnquantizedEmbeddingMethod"]


def main(root):
    source = Tensor(129280, 5120)
    ids = np.arange(source.shape[0], dtype=np.int64)
    for col, shift in enumerate((0, 7, 14)):
        source.values[:, col] = 1 + ((ids >> shift) & 127)
    pairs = []
    for rank in (0, 1):
        layer_cls, method = native(root, rank)
        build = asym._factory(layer_cls, method, "bf16")
        original = layer_cls(129280, 5120, prefix="language_model.model.embed_tokens")
        candidate = build(129280, 5120, quant_config=None, prefix="language_model.model.embed_tokens")
        for layer in (original, candidate):
            layer.weight.weight_loader(layer.weight, source)
        assert candidate.get_sharded_to_full_mapping() == original.get_sharded_to_full_mapping()
        asym._verify(mock_runner(candidate), "bf16")
        pairs.append((original, candidate))
    for dtype in (np.int32, np.int64):
        inputs = np.concatenate([ids, [63, 64, 64639, 64640, 129279, 0, 64, 64, -1, 129280]]).astype(dtype)
        expected = source.values[inputs.clip(0, 129279)]
        expected[-2:] = 0
        sums = []
        for left, right in zip(*pairs):
            a, b = left.forward(inputs), right.forward(inputs)
            assert not np.any((a != 0) & (b != 0))
            sums.append(a + b)
        np.testing.assert_array_equal(sums[0], expected)
        np.testing.assert_array_equal(sums[1], sums[0])
    print("All 129280 symbolic rows match for both int32 and int64 token IDs")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
