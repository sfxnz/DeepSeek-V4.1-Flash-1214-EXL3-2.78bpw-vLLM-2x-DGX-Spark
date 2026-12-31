# SPDX-License-Identifier: MIT
"""CPU checks for the V2 DSpark path using the recipe's pinned vLLM fixtures."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docker/patch"))
import dspark_aux_only as aux


class Buffer:
    is_cuda = True
    device = "cuda:0"
    dtype = "bf16"
    shape = (2048, 20480)

    def is_contiguous(self):
        return True

    def storage_offset(self):
        return 0

    def untyped_storage(self):
        return NS(nbytes=lambda: 80 << 20)

    def numel(self):
        return self.shape[0] * self.shape[1]

    def __getitem__(self, key):
        return self


def native_mtp_branches():
    """Execute both optional-hook checks from the pinned runner without torch."""
    tree = ast.parse((ROOT / "tests/fixtures/gpu_model_runner_e12.pin.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and ast.unparse(node.test) == "hasattr(self.model, 'get_mtp_target_hidden_states')":
            yield compile(ast.Module([node], type_ignores=[]), "vllm_runner", "exec")


def activation(rows=24, width=5120):
    return NS(ndim=2, shape=(rows, width), device="cuda:0", dtype="bf16")


class AuxOnlyTests(unittest.TestCase):
    def setUp(self):
        class Core(NS):
            pass

        class Text(NS):
            def get_mtp_target_hidden_states(self):
                return self.model._mtp_hidden_buffer

        class Vision(NS):
            def get_mtp_target_hidden_states(self):
                return self.language_model.get_mtp_target_hidden_states()

        class Draft(NS):
            def combine_hidden_states(self, taps):
                return tuple(taps)

        class Spec(NS):
            def propose(self, input_batch, attn_metadata, slot_mappings,
                        last_hidden_states, aux_hidden_states, **kw):
                return self.model.combine_hidden_states(aux_hidden_states), kw

        class Runner(NS):
            def load_model(self, *args, **kwargs):
                self.loaded = True
                return args, kwargs

        prefix = "vllm.models.deepseek_v4_1.nvidia"
        modules = {
            "torch": NS(bfloat16="bf16"),
            "vllm.v1.worker.gpu.model_runner": NS(GPUModelRunner=Runner),
            "vllm.v1.worker.gpu.spec_decode.dspark.speculator": NS(DSparkSpeculator=Spec),
            f"{prefix}.model": NS(DeepseekV4Model=Core, DeepseekV41LLMForCausalLM=Text),
            f"{prefix}.vl_model": NS(DeepseekV41ForCausalLM=Vision),
            f"{prefix}.dspark": NS(DSparkDeepseekV4ForCausalLM=Draft),
        }
        for context in (patch.dict(sys.modules, modules), patch.dict(os.environ, {aux.ENV_FLAG: "1"})):
            context.start()
            self.addCleanup(context.stop)

        def build(vision=True):
            config = NS(model_type="deepseek_v41", num_hidden_layers=40, hidden_size=5120,
                        hc_mult=4, vocab_size=129280)
            pc = NS(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1,
                    enable_expert_parallel=False, decode_context_parallel_size=1,
                    prefill_context_parallel_size=1)
            core = Core(_mtp_hidden_buffer=Buffer(), use_sequence_parallel=False,
                        start_layer=0, end_layer=40, aux_hidden_state_layers=(37, 38, 39))
            text = Text(model=core)
            draft = NS(use_sequence_parallel=False, target_layer_ids=(37, 38, 39),
                       main_proj=NS(input_size=15360, output_size=5120))
            runner = Runner(
                model=Vision(language_model=text) if vision else text,
                vllm_config=NS(use_v2_model_runner=True), parallel_config=pc,
                model_config=NS(hf_config=config, dtype="bf16"), use_aux_hidden_state_outputs=True,
                speculative_config=NS(method="dspark"), lora_config=None, use_pp=False,
                speculator=Spec(model=Draft(model=draft)), max_num_tokens=2048, device="cuda:0",
            )
            return runner, core

        self.build = build

    def test_opt_in_and_idempotence(self):
        runner, core = self.build()
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(aux.install(), "off")
            runner.load_model()
            self.assertIs(runner.model.get_mtp_target_hidden_states(), core._mtp_hidden_buffer)
        with patch.dict(os.environ, {aux.ENV_FLAG: "2"}):
            with self.assertRaisesRegex(RuntimeError, aux.LOG_DISARMED):
                aux.install()
        self.assertEqual(aux.install(), "armed")
        self.assertEqual(aux.install(), "already installed")

    def test_release_and_native_dummy_and_sample_paths(self):
        checks = list(native_mtp_branches())
        self.assertEqual(len(checks), 2)
        aux.install()
        for vision in (True, False, True):
            runner, core = self.build(vision)
            peer, other = self.build(vision)
            hook = type(peer.model).get_mtp_target_hidden_states
            ref = weakref.ref(core._mtp_hidden_buffer)
            with redirect_stdout(StringIO()) as out:
                self.assertEqual(runner.load_model(7, extra=2), ((7,), {"extra": 2}))
            self.assertIn(aux.LOG_ENGAGED, out.getvalue())
            self.assertIn("released_bytes=83886080", out.getvalue())
            self.assertIsNone(ref())
            self.assertIsNone(core._mtp_hidden_buffer)
            self.assertIs(type(runner.model).get_mtp_target_hidden_states, hook)
            for check in checks:
                hidden = activation()
                for instance, expected in ((peer, other._mtp_hidden_buffer), (runner, hidden)):
                    scope = dict(self=instance, hidden_states=hidden, spec_hidden_states=hidden)
                    exec(check, scope)
                    self.assertIs(scope["spec_hidden_states"], expected)
            for rows in (6, 24, 2048):
                inputs = dict(input_batch=NS(num_tokens=rows), attn_metadata={}, slot_mappings={},
                              last_hidden_states=activation(rows), aux_hidden_states=[activation(rows)] * 3)
                expected = tuple(inputs["aux_hidden_states"])
                self.assertEqual(runner.speculator.propose(**inputs, dummy_run=True), (expected, {"dummy_run": True}))
                self.assertEqual(runner.speculator.propose(*inputs.values()), (expected, {}))

    def test_unsupported_configs_and_layouts_never_release(self):
        aux.install()
        for path, value in (
            ("vllm_config.use_v2_model_runner", False), ("use_aux_hidden_state_outputs", False),
            ("speculative_config.method", "mtp"), ("lora_config", True), ("use_pp", True),
            ("parallel_config.tensor_parallel_size", 1), ("parallel_config.enable_expert_parallel", True),
            ("parallel_config.data_parallel_size", 2), ("parallel_config.prefill_context_parallel_size", 2),
            ("model_config.dtype", "fp16"), ("model_config.hf_config.model_type", "deepseek_v4"),
            ("model_config.hf_config.num_hidden_layers", 41), ("model_config.hf_config.hc_mult", 3),
            ("model.language_model.model.use_sequence_parallel", True),
            ("model.language_model.model.aux_hidden_state_layers", (36, 37, 38)),
            ("speculator.model.model.target_layer_ids", (37, 38)), ("speculator.model.model.use_sequence_parallel", True),
            ("speculator.model.model.main_proj.input_size", 10240),
            ("model.language_model.model._mtp_hidden_buffer.dtype", "fp16"),
            ("model.language_model.model._mtp_hidden_buffer.device", "cuda:1"),
            ("model.language_model.model._mtp_hidden_buffer.shape", (2048, 5120)),
            ("model.language_model.model._mtp_hidden_buffer.storage_offset", lambda: 16),
            ("model.language_model.model._mtp_hidden_buffer.is_contiguous", lambda: False),
            ("model.get_mtp_target_hidden_states", lambda: Buffer()),
            ("speculator", NS()),
        ):
            with self.subTest(path=path):
                runner, core = self.build()
                storage = core._mtp_hidden_buffer
                obj = runner
                *fields, field = path.split(".")
                for part in fields:
                    obj = getattr(obj, part)
                setattr(obj, field, value)
                with self.assertRaisesRegex(RuntimeError, aux.LOG_DISARMED):
                    runner.load_model()
                self.assertIs(core._mtp_hidden_buffer, storage)
                self.assertTrue(hasattr(runner.model, "get_mtp_target_hidden_states"))

    def test_missing_taps_fail_before_drafter_fallback(self):
        aux.install()
        runner, _ = self.build()
        with redirect_stdout(StringIO()):
            runner.load_model()
        h = activation()
        for taps in (None, [], [h, h], [h, h, None], [h, h, activation(6)], [h, h, activation(width=20480)]):
            with self.assertRaisesRegex(RuntimeError, aux.LOG_DISARMED):
                runner.speculator.propose(None, {}, {}, h, taps)


if __name__ == "__main__":
    unittest.main()
