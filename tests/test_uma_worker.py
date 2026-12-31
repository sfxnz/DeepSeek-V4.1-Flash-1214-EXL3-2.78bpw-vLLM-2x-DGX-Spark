# SPDX-License-Identifier: MIT
"""Exercise the assembled adapter with a tiny CPU stand-in and no torch import.

Optionally exercise the exact local vLLM 179dd0fa9 allocation function body,
Apache-2.0, https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/v1/worker.
Only the digest-verified function is executed, with fake modules and metadata.
"""
import argparse
import ast
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import linecache
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

ADAPTER = Path(__file__).resolve().parents[1] / "docker/patch/kv_prealloc.py"

MIB = 1 << 20
PIN = 3584 * MIB
SIZE = PIN // 46080 * 46080
SYNTHETIC = '''def allocate_kv_cache(kv_cache_config, device, layout, kernel_block_sizes=None):
    size = kv_cache_config.kv_cache_tensors[0].size
    raw = torch.zeros(size, dtype=torch.int8, device=device)
    return {d.layers[0]: create_kv_cache_views(raw)[0] for d in kv_cache_config.kv_cache_tensors}
'''


stock_src = SYNTHETIC


def plan(size=SIZE):
    names = ["layer" + str(i) for i in range(54)]
    group = NS(layer_names=names, kv_cache_spec=object())
    return NS(kv_cache_tensors=[NS(size=size, layers=[n]) for n in names],
              kv_cache_groups=[group], num_blocks=size // 46080)


@contextmanager
def simulation(pre=PIN, paced=False, unsupported=None):
    module = ModuleType("kv_prealloc")
    exec(compile(ADAPTER.read_text(), str(ADAPTER), "exec"), vars(module))
    if stock_src == SYNTHETIC:
        module._ALLOCATOR_SHA256 = sha256(stock_src.encode()).hexdigest()
    else:
        if sha256(stock_src.encode()).hexdigest() != module._ALLOCATOR_SHA256:
            raise ValueError("unexpected worker allocation source")
    filename = "<matched allocation>"
    events = []
    cuda = NS(current_stream=Mock(return_value=object()), synchronize=Mock())
    device = NS(type="cuda", index=0)
    int8 = object()
    flags = NS(slice=False, view=False, duplicate=False, missing=False, bad_copy=False, loader=False)

    class Buffer:
        def __init__(self, n, *, dtype, device):
            self.size = n
            self.dtype = dtype
            self.device = device
            self.root = self

        def __getitem__(self, item):
            if flags.slice:
                raise ValueError("slice fault")
            part = Buffer(item.stop - (item.start or 0), dtype=self.dtype, device=self.device)
            part.root = self
            return part

        def numel(self):
            return self.size

        def is_contiguous(self):
            return True

        def zero_(self):
            events.append(self.size)
            return self

    torch = NS(zeros=Mock(side_effect=Buffer), empty=Mock(side_effect=Buffer), cuda=cuda, int8=int8)
    original_zeros = torch.zeros

    def views(buf, *args, **kwargs):
        if flags.view:
            raise RuntimeError("view fault")
        return [buf]

    utils = ModuleType("vllm.v1.worker.utils")
    vars(utils).update(torch=torch, current_platform=NS(is_rocm=lambda: False),
                       UniformTypeKVCacheSpecs=type("Uniform", (), {}),
                       MLAAttentionSpec=type("MLA", (), {}), create_kv_cache_views=views)
    exec(compile("from __future__ import annotations\n" + stock_src, filename, "exec"), vars(utils))
    attn = ModuleType("vllm.v1.worker.gpu.attn_utils")
    attn.allocate_kv_cache = saved = utils.allocate_kv_cache
    exec("def init_kv_cache(config, device):\n    return allocate_kv_cache(config, device, None)", vars(attn))

    class GPUModelRunner:
        pass

    class Worker:
        def __init__(self):
            self.device = device
            self.parallel_config = NS(_api_process_count=1, enable_elastic_ep=False)
            self.model_config = NS(enable_sleep_mode=False, enable_cumem_allocator=False,
                                   multimodal_config=object())
            self.cache_config = NS(kv_cache_memory_bytes=PIN)
            self.use_v2_model_runner = True
            self.vllm_config = NS(model_config=self.model_config, is_mm_encoder_only=False,
                                  parallel_config=self.parallel_config, kv_transfer_config=None)
            self.model_runner = GPUModelRunner()
            if unsupported == "sleep":
                self.model_config.enable_sleep_mode = True
            elif unsupported == "custom":
                self.model_runner = NS()
            elif unsupported == "transfer":
                self.vllm_config.kv_transfer_config = object()
            elif unsupported == "v1":
                self.use_v2_model_runner = False

        def load_model(self, *, load_dummy_weights=False):
            if flags.loader:
                raise RuntimeError("loader fault")
            return ("loader", load_dummy_weights)

        def initialize_from_config(self, kv_cache_config):
            if flags.missing:
                return {}
            self.model_runner.kv_cache_config = copied = deepcopy(kv_cache_config)
            if flags.bad_copy:
                copied.kv_cache_tensors[0].size -= 1
            # A call outside the allocator has the exact same signature.
            if torch.zeros is not original_zeros:
                raise AssertionError("torch.zeros was replaced")
            self.unrelated = torch.zeros(SIZE, dtype=int8, device=self.device)
            result = attn.init_kv_cache(copied, self.device)
            if flags.duplicate:
                attn.init_kv_cache(copied, self.device)
            return result

    worker = Worker()
    worker.rank = 0
    floor = module._weight_floor
    module._weight_floor = Mock(return_value=100 << 30)
    module._available = Mock(return_value=112 << 30)
    ipc = Mock(return_value=PIN)
    mods = {"torch": torch, "vllm.v1.worker": NS(gpu_worker=NS(Worker=Worker), utils=utils),
            "vllm.v1.worker.gpu": NS(attn_utils=attn, model_runner=NS(
                GPUModelRunner=GPUModelRunner, init_kv_cache=attn.init_kv_cache)),
            "vllm.multimodal.gpu_ipc_memory": NS(reserve_mm_ipc_gpu_memory=ipc)}
    env = {"KV_CACHE_MEMORY": str(PIN), module.ENV_BYTES: str(pre),
           module.ENV_PACED_ZERO: str(int(paced)), "DSV41_UMA_SOFT_GIB": "4"}
    lines = ("from __future__ import annotations\n" + stock_src).splitlines(True)
    with patch.dict(sys.modules, mods), patch.dict(os.environ, env), \
            patch.dict(linecache.cache, {filename: (0, None, lines, filename)}), \
            patch.object(module.time, "sleep") as sleep, redirect_stdout(io.StringIO()) as logs:
        with patch.object(module, '_bind_admission'):
            mode = module.install()
        try:
            yield NS(module=module, floor=floor, w=worker, torch=torch, mode=mode, events=events, sleep=sleep,
                     logs=logs, flags=flags, ipc=ipc, attn=attn, original=original_zeros, saved=saved)
        finally:
            if torch.zeros is not original_zeros or attn.allocate_kv_cache is not saved:
                raise AssertionError("allocation binding leaked")


class HandoffTests(unittest.TestCase):
    def test_one_reservation_and_only_exact_backing_consumes_it(self):
        with simulation(paced=True) as s:
            self.assertEqual((s.mode, s.module.install()), ("armed", "already installed"))
            self.assertEqual(s.w.load_model(load_dummy_weights=True), ("loader", True))
            self.assertEqual(s.torch.zeros.call_count, 1)
            buf = getattr(s.w, s.module._ATTR).buf
            # A profiling allocation before the final initialization cannot
            # take the worker's reservation even for an identical backing size.
            self.assertIsNot(s.attn.init_kv_cache(plan(), s.w.device)["layer0"].root, buf)
            result = s.w.initialize_from_config(plan())
            self.assertEqual(len(result), 54)
            self.assertIsNot(s.w.unrelated.root, buf)
            self.assertTrue(all(view.root is buf and view.numel() == SIZE for view in result.values()))
            self.assertEqual(s.torch.zeros.call_count, 3)
            self.assertEqual(s.logs.getvalue().count(s.module.LOG_REUSED), 1)
            self.assertEqual(s.torch.empty.call_count, 0)
            self.assertEqual(s.torch.cuda.synchronize.call_count, 0)
            with self.assertRaisesRegex(RuntimeError, "spent"):
                s.w.initialize_from_config(plan())
            self.assertEqual(s.torch.zeros.call_count, 3)

    def test_pin_and_ipc_checked_before_allocation(self):
        with simulation() as s:
            s.ipc.return_value = PIN - 1
            with self.assertRaisesRegex(RuntimeError, "post-IPC"):
                s.w.load_model()
            s.w.cache_config.kv_cache_memory_bytes += 1
            with self.assertRaisesRegex(RuntimeError, "differs"):
                s.w.load_model()
            s.torch.zeros.assert_not_called()

    def test_no_retry_after_failure(self):
        for key in ("allocation", "loader", "slice", "view", "duplicate", "missing",
                    "bad_copy", "stream", "device", "pin", "size", "dtype", "log"):
            with self.subTest(fault=key), simulation() as s:
                if key in ("allocation", "loader"):
                    if key == "allocation":
                        s.torch.zeros.side_effect = MemoryError("allocation fault")
                    else:
                        s.flags.loader = True
                    with self.assertRaises((RuntimeError, MemoryError)):
                        s.w.load_model()
                    self.assertEqual(s.torch.zeros.call_count, 1)
                else:
                    s.w.load_model()
                    requested = plan()
                    if key == "stream":
                        s.torch.cuda.current_stream.return_value = object()
                    elif key == "device":
                        s.w.device = NS(type="cuda", index=1)
                    elif key == "pin":
                        s.w.cache_config.kv_cache_memory_bytes += 1
                    elif key == "size":
                        requested = plan(PIN // 2)
                    elif key == "dtype":
                        getattr(s.w, s.module._ATTR).buf.dtype = object()
                    elif key == "log":
                        s.module.print = Mock(side_effect=BrokenPipeError("log fault"))
                    else:
                        setattr(s.flags, key, True)
                    with self.assertRaises((ValueError, RuntimeError, OSError)):
                        s.w.initialize_from_config(requested)
                    # One early allocation, at most one deliberate unrelated call.
                    self.assertLessEqual(s.torch.zeros.call_count, 2)
                before = s.torch.zeros.call_count
                with self.assertRaisesRegex(RuntimeError, "duplicate"):
                    s.w.load_model()
                with self.assertRaisesRegex(RuntimeError, "spent"):
                    s.w.initialize_from_config(plan())
                self.assertEqual(s.torch.zeros.call_count, before)
                s.torch.empty.assert_not_called()

    def test_paced_only_applies_to_real_backing(self):
        for n in (403 * MIB, 515 * MIB):
            with self.subTest(n=n), simulation(pre=0, paced=True) as s:
                self.assertEqual(s.mode, "paced-zero armed")
                s.w.load_model()
                s.torch.zeros.assert_not_called()
                result = s.w.initialize_from_config(plan(n))
                self.assertEqual(result["layer0"].numel(), n)
                if n < 512 * MIB:
                    s.torch.empty.assert_not_called()
                    self.assertEqual(s.torch.zeros.call_count, 2)
                else:
                    self.assertEqual(s.torch.empty.call_count, 1)
                    self.assertEqual(s.torch.zeros.call_count, 1)
                    self.assertEqual(s.events, [256 * MIB, 256 * MIB, 3 * MIB])
                    self.assertEqual(s.torch.cuda.synchronize.call_count, 3)
                    self.assertEqual(s.sleep.call_count, 2)

    def test_stock_and_mandatory_drift(self):
        with simulation(pre=0) as s:
            self.assertEqual(s.mode, "direct KV guard armed")
            s.w.load_model()
            s.torch.zeros.assert_not_called()
            s.w.initialize_from_config(plan())
            self.assertEqual(s.torch.zeros.call_count, 2)
            self.assertIn("phase=allocate", s.logs.getvalue())
        for reason in ("sleep", "custom", "transfer", "v1"):
            with self.subTest(reason=reason), simulation(unsupported=reason) as s:
                s.w.load_model()
                s.torch.zeros.assert_not_called()
                s.w.initialize_from_config(plan())
                self.assertEqual(s.torch.zeros.call_count, 2)
                self.assertIn(s.module.LOG_DISABLED, s.logs.getvalue())
        with simulation() as s:
            s.module._ALLOCATOR_SHA256 = "0" * 64
            with self.assertRaisesRegex(RuntimeError, "allocation site changed"):
                s.w.load_model()
            s.torch.zeros.assert_not_called()


class MemoryAdmissionTests(unittest.TestCase):
    @staticmethod
    def effective(s):
        matrices = {i: {"gu": [3] * 384,
                        "d": [3 if 384*i+j < 5222 else 2 for j in range(384)]}
                    for i in range(40)}
        hf = NS(hidden_size=5120, moe_intermediate_size=2304, num_hidden_layers=40,
                n_routed_experts=384, vocab_size=129280, model_type="deepseek_v41",
                num_attention_heads=64, q_lora_rank=1280, o_lora_rank=1024, head_dim=512,
                o_groups=8, n_shared_experts=1, tie_word_embeddings=False)
        draft = NS(n_mtp_layers=3, dspark_n_routed_experts=128, hidden_size=5120,
                   moe_intermediate_size=2304)
        cfg = s.w.vllm_config
        cfg.quant_config = NS(expert_bits_per_expert=matrices)
        cfg.model_config.hf_config = hf
        cfg.model_config.quantization = "exl3"
        s.torch.bfloat16 = cfg.model_config.dtype = object()
        cfg.speculative_config = NS(method="dspark", draft_model_config=NS(hf_config=draft))
        cfg.offload_config = NS(uva=NS(cpu_offload_gb=0), prefetch=NS(offload_group_size=0))
        cfg.parallel_config = NS(world_size=2, tensor_parallel_size=2, data_parallel_size=1,
                                 pipeline_parallel_size=1, enable_expert_parallel=False,
                                 enable_eplb=False, enable_elastic_ep=False)
        return cfg

    def test_effective_model_including_partial_draft_and_offload(self):
        with simulation() as s:
            cfg = self.effective(s)
            self.assertEqual(s.module._routed_payload(s.w), 95_025_070_080)
            with patch.dict(os.environ, DSV41_DSPARK_RESIDENT="0", DSV41_ASYM_EMBED="0",
                            DSV41_DENSE_MXFP4_SHAPES=""):
                full = s.floor(s.w, s.torch)
                # Gate and Engram weights are deliberately omitted from this lower bound.
                self.assertEqual(full, 102_549_442_560 - 40 * 384 * 5120 * 2 - 2 * 6144 * 12800 * 33 // 32)
                os.environ["DSV41_DSPARK_RESIDENT"] = ":".join(f"{(1 << n)-1:032x}" for n in (47, 35, 30))
                os.environ["DSV41_ASYM_EMBED"] = "1"
                self.assertEqual(s.floor(s.w, s.torch), full - 2_556_887_040 - 661_258_240)
                s.w.rank = 1
                self.assertEqual(s.floor(s.w, s.torch), full - 2_556_887_040 + 661_258_240)
                cfg.quant_config.expert_bits_per_expert[0]["d"][0] = 2
                self.assertEqual(s.module._routed_payload(s.w), 95_025_070_080 - 5120 * 1152 // 8)
                cfg.offload_config.uva.cpu_offload_gb = 1
                self.assertEqual(s.floor(s.w, s.torch), 0)

    def test_unverified_early_allocation_fails_before_loader(self):
        with simulation() as s:
            s.module._weight_floor.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "DSV41_KV_PREALLOC_BYTES=0"):
                s.w.load_model()
            s.torch.zeros.assert_not_called()
        with simulation(pre=0) as s:
            s.module._weight_floor.return_value = 0
            s.w.load_model()
            self.assertEqual(s.w.initialize_from_config(plan())["layer0"].numel(), SIZE)

    def test_default_reserve_survives_missing_environment(self):
        with simulation() as s:
            del os.environ["DSV41_UMA_SOFT_GIB"]
            s.module._available.return_value = (104 << 30) + PIN
            with self.assertRaisesRegex(RuntimeError, "phase=before-load .*reserve=4294967296 "):
                s.w.load_model()
            s.torch.zeros.assert_not_called()

    def test_failure_during_preparation_and_at_reservation(self):
        for phase in ("before-load", "reserve"):
            with self.subTest(phase=phase), simulation() as s:
                threshold = 104 * (1 << 30) + PIN
                s.module._available.side_effect = ([threshold] if phase == "before-load"
                                                  else [threshold + 1, threshold])
                with self.assertRaisesRegex(RuntimeError, f"phase={phase}"):
                    s.w.load_model()
                s.torch.zeros.assert_not_called()

    def test_live_backing_is_not_charged_twice(self):
        with simulation() as s:
            s.w.load_model()
            s.module._available.return_value = (4 << 30) + 1024
            s.w.initialize_from_config(plan())
            report = s.logs.getvalue()
            self.assertIn("phase=handoff", report)
            self.assertIn("phase=before-compile", report)
            self.assertEqual(report.count(s.module.LOG_REUSED), 1)
            self.assertEqual(s.torch.zeros.call_count, 2)  # early and unrelated

    def test_late_direct_and_paced_reread_after_tables(self):
        for paced in (False, True):
            with self.subTest(paced=paced), simulation(pre=0, paced=paced) as s:
                s.w.load_model()
                floor = (4 << 30) + SIZE
                s.module._available.side_effect = [floor + 1, floor]
                with self.assertRaisesRegex(RuntimeError, "phase=allocate"):
                    s.w.initialize_from_config(plan())
                s.torch.empty.assert_not_called()
                self.assertEqual(s.torch.zeros.call_count, 1)  # unrelated
                with self.assertRaisesRegex(RuntimeError, "spent"):
                    s.w.initialize_from_config(plan())

    def test_actual_smaller_plan_and_unsupported_worker(self):
        for runner in (None, "custom"):
            with self.subTest(runner=runner), simulation(pre=0, unsupported=runner) as s:
                s.w.load_model()
                s.module._available.return_value = (4 << 30) + SIZE // 2 + 1024
                result = s.w.initialize_from_config(plan(SIZE // 2))
                self.assertEqual(result["layer0"].numel(), SIZE // 2)
            with simulation(pre=0, unsupported=runner) as s:
                s.w.load_model()
                s.module._available.return_value = (4 << 30) + SIZE // 2
                with self.assertRaisesRegex(RuntimeError, "insufficient UMA"):
                    s.w.initialize_from_config(plan(SIZE // 2))
                s.torch.zeros.assert_not_called()

    def test_tp2_has_no_dependency_on_a_peer_rendezvous(self):
        for rank in (0, 1):
            with self.subTest(rank=rank), simulation() as s:
                s.w.rank = rank
                s.w.parallel_config = self.effective(s).parallel_config
                s.w.parallel_config._api_process_count = 1
                # No distributed module, process group, device or remote worker.
                with patch.dict(sys.modules, {"vllm.distributed": None}):
                    s.w.load_model()
                    s.w.initialize_from_config(plan())
                self.assertIn("phase=handoff", s.logs.getvalue())
                s.sleep.assert_not_called()

    def test_cancellation_before_and_during_the_early_buffer(self):
        for phase in ("entry", "measurement", "reserve"):
            with self.subTest(phase=phase), simulation() as s:
                owner = threading.current_thread()
                api, stop = threading.Event(), threading.Event()
                s.flags.loader = True
                if phase == "entry":
                    stop.set()
                elif phase == "measurement":
                    def available():
                        api.set()
                        return 112 << 30
                    s.module._available.side_effect = available
                else:
                    allocate = s.torch.zeros.side_effect

                    def cancel(*args, **kwargs):
                        result = allocate(*args, **kwargs)
                        api.set()
                        return result
                    s.torch.zeros.side_effect = cancel
                with patch.object(owner, "_dsv41_api_stop", api, create=True), \
                        patch.object(owner, "_stop_requested", stop, create=True), \
                        self.assertRaisesRegex(RuntimeError, "^cancelled$"):
                    s.w.load_model()
                self.assertTrue(stop.is_set())
                self.assertEqual(s.torch.zeros.call_count, int(phase == "reserve"))
                if phase == "reserve":
                    self.assertIs(getattr(s.w, s.module._ATTR), s.module._SPENT)
                    self.assertNotIn(s.module.LOG_ARMED, s.logs.getvalue())

    def test_partial_reservation_stays_spent_on_worker_termination(self):
        with simulation() as s:
            s.torch.zeros.side_effect = SystemExit(0)
            with self.assertRaises(SystemExit):
                s.w.load_model()
            self.assertIs(getattr(s.w, s.module._ATTR), s.module._SPENT)
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                s.w.load_model()
            self.assertEqual(s.torch.zeros.call_count, 1)

    def test_admission_drain_or_replacement_blocks_handoff(self):
        for event in ("drain", "replace", "missing"):
            with self.subTest(event=event), simulation() as s, tempfile.TemporaryDirectory() as tmp:
                marker = Path(tmp) / "admission"
                marker.touch()
                s.module._ADMISSION_FILE = marker
                s.module._bind_admission()
                s.w.load_model()
                slot = getattr(s.w, s.module._ATTR)
                if event == "drain":
                    marker.write_bytes(b"draining\n")
                elif event == "replace":
                    marker.rename(marker.with_name("old"))
                    marker.touch()
                else:
                    marker.unlink()
                with self.assertRaises((RuntimeError, FileNotFoundError)):
                    s.w.initialize_from_config(plan())
                self.assertIsNone(slot.buf)
                self.assertIs(getattr(s.w, s.module._ATTR), s.module._SPENT)
                self.assertEqual(s.torch.zeros.call_count, 1)
                self.assertNotIn(s.module.LOG_REUSED, s.logs.getvalue())

    def test_cancellation_during_late_allocation_aborts_before_views(self):
        for paced in (False, True):
            with self.subTest(paced=paced), simulation(pre=0, paced=paced) as s:
                s.w.load_model()
                cancel = threading.Event()
                if paced:
                    s.torch.cuda.synchronize.side_effect = cancel.set
                else:
                    allocate = s.torch.zeros.side_effect

                    def second(*args, **kwargs):
                        result = allocate(*args, **kwargs)
                        if s.torch.zeros.call_count == 2:  # first one is unrelated
                            cancel.set()
                        return result
                    s.torch.zeros.side_effect = second
                s.flags.view = True  # a missed cancellation raises a distinct fault
                with patch.object(threading.current_thread(), "_dsv41_api_stop", cancel, create=True), \
                        self.assertRaisesRegex(RuntimeError, "^cancelled$"):
                    s.w.initialize_from_config(plan())
                self.assertIs(s.attn.allocate_kv_cache, s.saved)
                self.assertIs(getattr(s.w, s.module._ATTR), s.module._SPENT)
                self.assertEqual(len(s.events), int(paced))
                s.sleep.assert_not_called()


def main():
    global stock_src
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-utils", type=Path, help="local pinned vllm/v1/worker/utils.py")
    args = parser.parse_args()
    stock_src = SYNTHETIC
    if args.worker_utils:
        text = args.worker_utils.read_text()
        target, = [node for node in ast.parse(text).body
                   if isinstance(node, ast.FunctionDef) and node.name == "allocate_kv_cache"]
        stock_src = "".join(text.splitlines(True)[target.lineno-1:target.end_lineno])
        print("local verified allocator fixture", sha256(stock_src.encode()).hexdigest())
    else:
        print("synthetic allocator fixture")
    unittest.main(argv=[sys.argv[0]])


if __name__ == "__main__":
    main()
