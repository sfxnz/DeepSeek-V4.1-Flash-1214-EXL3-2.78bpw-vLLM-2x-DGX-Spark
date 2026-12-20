# SPDX-License-Identifier: MIT
"""Avoid allocating throwaway draft vocab tensors during DSpark construction.

Pinned vLLM 179dd0fa9 builds two BF16 vocab projections in the DSpark
namespace, skips their checkpoint keys, then substitutes the target modules
in load_dspark_model. Let that utility perform its normal aliasing on None
instead. Only activate inside that loader and verify identity before use.
"""
from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import os

_loading = ContextVar("dsv41_shared_vocab", default=False)


def _defer(factory):
    @wraps(factory)
    def build(*args, **kwargs):
        if _loading.get():
            return None
        return factory(*args, **kwargs)
    return build


def _wrap(load, draft_cls, get_target_lm_head):
    @wraps(load)
    def shared_vocab(target_model, vllm_config):
        target = getattr(target_model, "get_language_model", lambda: target_model)()
        embed = getattr(getattr(target, "model", None), "embed_tokens", None)
        head = get_target_lm_head(target_model, target)
        spec = vllm_config.speculative_config
        config = spec.draft_model_config
        n = vllm_config.model_config.get_vocab_size()
        if (embed is None or head is None or config.get_vocab_size() != n
                or (getattr(config.hf_config, "draft_vocab_size", None) or n) != n
                or getattr(draft_cls, "has_own_embed_tokens", True)
                or getattr(draft_cls, "has_own_lm_head", True)):
            return load(target_model, vllm_config)
        token = _loading.set(True)
        try:
            model = load(target_model, vllm_config)
        finally:
            _loading.reset(token)
        if model.model.embed_tokens is not embed or model.lm_head is not head:
            raise RuntimeError("DSpark failed to alias target vocab weights")
        print("dsv41: DSpark shared vocab verified", flush=True)
        return model
    shared_vocab._dsv41_shared = True
    return shared_vocab


def install():
    if os.environ.get("DSV41_DSPARK_DEFER_VOCAB", "0") != "1":
        return "off"
    from vllm.models.deepseek_v4_1.nvidia import dspark
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
    load = speculator.load_dspark_model
    if getattr(load, "_dsv41_shared", False):
        return "already installed"
    dspark.VocabParallelEmbedding = _defer(dspark.VocabParallelEmbedding)
    dspark.ParallelLMHead = _defer(dspark.ParallelLMHead)
    speculator.load_dspark_model = _wrap(
        load, dspark.DSparkDeepseekV4ForCausalLM, get_target_lm_head)
    return "armed"
