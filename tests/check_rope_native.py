# SPDX-License-Identifier: MIT
"""Exercise the pinned vLLM builder, key and native cache body on a CPU shim.

Pass the root of the vllm package as argv[1]. Methods are extracted by AST
from the local vLLM 179dd0fa9 source, Apache-2.0, github.com/vllm-project/vllm.
"""
from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import SimpleNamespace as NS

from test_rope_runtime import Layer, Torch, np, runtime


def load(path, name, space, parent=None):
    body = ast.parse(path.read_text()).body
    if parent:
        body = next(node.body for node in body if getattr(node, "name", "") == parent)
    fn = next(node for node in body if getattr(node, "name", "") == name)
    exec(compile(ast.Module([fn], []), str(path), "exec"), space)
    return space[name]


def main(root):
    layers = root / "model_executor/layers/rotary_embedding"
    cls = type("DeepseekV4ScalingRotaryEmbedding", (Layer,), {})
    space = {"torch": Torch, "_ROPE_DICT": {}, cls.__name__: cls}
    native = load(layers / "deepseek_scaling_rope.py", "_compute_cos_sin_cache",
                  space, cls.__name__)
    cls._compute_cos_sin_cache = native
    original = load(layers / "__init__.py", "get_rope", space)
    build = load(root / "models/deepseek_v4_1/common/rope.py", "build_deepseek_v4_rope", space)
    common = NS(get_rope=original)
    config = NS(model_config=NS(max_model_len=128))
    hf = NS(rope_parameters={"rope_type": "yarn", "factor": 16,
                             "original_max_position_embeddings": 16},
            rope_theta=10000, compress_rope_theta=160000)

    def run(ratio):
        return build(hf, head_dim=512, rope_head_dim=64,
                     max_position_embeddings=256, compress_ratio=ratio)

    reference = {c: run(c).cos_sin_cache for c in (0, 1, 4)}
    runtime._bind(common, cls, lambda: config, Torch)
    space["get_rope"] = common.get_rope
    runtime._PHASE_BYTES = 32 * 4 * 11
    for length in (1, 11, 49, 128, 256):
        config.model_config.max_model_len = length
        for ratio in (0, 1, 4):
            got = run(ratio).cos_sin_cache
            np.testing.assert_array_equal(got, reference[ratio][:length])
        assert run(0) is not run(1)
        assert run(1) is run(4)
    print("Pinned builder, native cache and key integration checks passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
