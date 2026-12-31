# SPDX-License-Identifier: MIT
"""Release the unused pre-collapse MTP residual for the 1214 DSpark drafter.

Uses the NVIDIA DeepSeek V4.1 model, V2 GPUModelRunner and DSpark/DFlash
interfaces from vLLM 179dd0fa9 (Apache-2.0).
https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm
"""

from __future__ import annotations

from functools import wraps
import os


ENV_FLAG = "DSV41_DSPARK_AUX_ONLY"
LOG_ENGAGED = "dsv41: DSpark auxiliary-only verified"
LOG_DISARMED = "dsv41: DSpark auxiliary-only FAILED"
TAPS = (37, 38, 39)
WIDTH = 5120


def _require(ok, message):
    if not ok:
        raise RuntimeError(f"{LOG_DISARMED} {message}")


class _MtpHook:
    """Make the optional V2 hook absent only for a verified DSpark target."""

    def __init__(self, original):
        self.original = original

    def __get__(self, instance, owner):
        # V2 dummy and sample paths both slice the result after hasattr().
        # Returning None from the method would make the first warmup fail.
        if instance is not None and vars(instance).get("_dsv41_dspark_aux_only"):
            raise AttributeError("get_mtp_target_hidden_states")
        return self.original.__get__(instance, owner)


def _checked_propose(original):
    @wraps(original)
    def propose(*args, **kwargs):
        # V2 uses keywords during profiling and positional arguments in serving.
        # Reject missing taps before DFlash could fall back to last_hidden_states.
        hidden = args[3] if len(args) > 3 else kwargs.get("last_hidden_states")
        aux = args[4] if len(args) > 4 else kwargs.get("aux_hidden_states")
        _require(isinstance(aux, (list, tuple)) and len(aux) == len(TAPS)
                 and hidden is not None and hidden.ndim == 2 and hidden.shape[1] == WIDTH
                 and all(t is not None and t.shape == hidden.shape and t.device == hidden.device
                         and t.dtype == hidden.dtype for t in aux),
                 "expected three matching target activations")
        return original(*args, **kwargs)

    return propose


def _check_config(runner, bf16):
    cfg = runner.model_config.hf_config
    pc = runner.parallel_config
    _require(runner.vllm_config.use_v2_model_runner and runner.use_aux_hidden_state_outputs
             and getattr(runner.speculative_config, "method", None) == "dspark"
             and not runner.lora_config and not runner.use_pp
             and pc.tensor_parallel_size == 2 and pc.pipeline_parallel_size == 1
             and pc.data_parallel_size == 1 and not pc.enable_expert_parallel
             and pc.decode_context_parallel_size == pc.prefill_context_parallel_size == 1,
             "requires DSpark with V2 TP2 and no adapters or other parallelism")
    _require(cfg.model_type == "deepseek_v41" and runner.model_config.dtype == bf16
             and (cfg.num_hidden_layers, cfg.hidden_size, cfg.hc_mult, cfg.vocab_size)
             == (40, WIDTH, 4, 129280), "expected the 1214 BF16 target layout")


def _release(runner, bf16):
    from vllm.models.deepseek_v4_1.nvidia.dspark import DSparkDeepseekV4ForCausalLM
    from vllm.models.deepseek_v4_1.nvidia.model import DeepseekV4Model, DeepseekV41LLMForCausalLM
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    target = runner.model
    text = getattr(target, "language_model", target)
    if text is not target:
        from vllm.models.deepseek_v4_1.nvidia.vl_model import DeepseekV41ForCausalLM

        _require(type(target) is DeepseekV41ForCausalLM, "unexpected vision wrapper")
    spec = runner.speculator
    _require(type(text) is DeepseekV41LLMForCausalLM and type(text.model) is DeepseekV4Model
             and type(spec) is DSparkSpeculator and type(spec.model) is DSparkDeepseekV4ForCausalLM,
             "unexpected target or drafter")
    core, draft = text.model, spec.model.model
    _require(not core.use_sequence_parallel and not draft.use_sequence_parallel
             and (core.start_layer, core.end_layer) == (0, 40)
             and tuple(core.aux_hidden_state_layers) == tuple(draft.target_layer_ids) == TAPS
             and (draft.main_proj.input_size, draft.main_proj.output_size) == (WIDTH * len(TAPS), WIDTH)
             and callable(spec.model.combine_hidden_states) and callable(spec.propose),
             "expected DSpark taps 37,38,39 and the matching projection")
    buf = core._mtp_hidden_buffer
    _require(buf is not None and target.get_mtp_target_hidden_states() is buf
             and buf.shape == (runner.max_num_tokens, WIDTH * 4)
             and buf.is_cuda and buf.device == runner.device and buf.dtype == bf16
             and buf.is_contiguous() and buf.storage_offset() == 0
             and buf.untyped_storage().nbytes() == buf.numel() * 2,
             "unexpected MTP buffer")
    released = buf.numel() * 2
    cls = type(target)
    hook = vars(cls).get("get_mtp_target_hidden_states")
    _require("get_mtp_target_hidden_states" not in vars(target)
             and (isinstance(hook, _MtpHook) or callable(hook)), "unexpected MTP getter")
    if not isinstance(hook, _MtpHook):
        cls.get_mtp_target_hidden_states = _MtpHook(hook)
    target._dsv41_dspark_aux_only = True
    _require(not hasattr(target, "get_mtp_target_hidden_states"), "MTP getter remained visible")
    spec.propose = _checked_propose(spec.propose)
    core._mtp_hidden_buffer = None
    del buf
    print(f"{LOG_ENGAGED} taps={TAPS} released_bytes={released}", flush=True)


def install():
    flag = os.environ.get(ENV_FLAG, "0")
    if flag == "0":
        return "off"
    _require(flag == "1", f"{ENV_FLAG} must be 0 or 1")
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    original = GPUModelRunner.load_model
    if getattr(original, "_dsv41_aux_only", False):
        return "already installed"

    @wraps(original)
    def load(self, *args, **kwargs):
        _check_config(self, torch.bfloat16)
        result = original(self, *args, **kwargs)
        _release(self, torch.bfloat16)
        return result

    load._dsv41_aux_only = True
    GPUModelRunner.load_model = load
    return "armed"
