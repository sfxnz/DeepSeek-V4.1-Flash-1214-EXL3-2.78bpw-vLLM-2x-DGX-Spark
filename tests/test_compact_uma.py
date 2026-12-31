#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU checks for the optional e23 TP2 memory profile. No model imports."""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUN = (ROOT / "run.sh").read_text()
IMAGE = "sha256:484fd1cf7bd7c22b3acfe6f661e17cd03c2bc8996c95aebb870323bfa167c2ae"
LABEL = "179dd0fa9-packed-v1"
COMPACT = dict(DSV41_COMPACT_UMA="1", DSV41_TRANSIENT_LM_UNPACK="1", DSV41_DSPARK_AUX_ONLY="1",
               DSV41_ENGRAM_CG_OVERLAP="0", AUDIT="strict", WARMUP="1",
               DSV41_DENSE_MXFP6="1", DSV41_DENSE_MXFP6_FREE_FP8="1")


def source(module, path):
    spec = importlib.util.spec_from_file_location(module, ROOT / path)
    instance = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {module: instance}):
        spec.loader.exec_module(instance)
    return instance


mx = source("compact_mxfp6", "docker/patch/dense_gemv_mxfp6.py")
ea = source("compact_audit", "tools/engagement_audit.py")


class StreamFixture:
    def __init__(self):
        self.events = []
        self.device = NS(type="cuda", index=0)
        self.owner, self.consumer = (self.stream(s) for s in ("load", "serve"))
        self.current, self.capture = self.owner, None
        self.cuda = NS(current_device=lambda: 0, current_stream=lambda: self.current,
                       get_device_capability=lambda: (12, 1), stream=self.context,
                       is_current_stream_capturing=lambda: self.current is self.capture)
        self.torch = NS(cuda=self.cuda, float32="f32", float8_e4m3fn="f8", __version__="2.13.0+cu130")
        self.weight = self.tensor("weight", (4096, 4096), "f8")
        self.scale = self.tensor("scale", (4096, 128), "f32")
        self.tile = self.tensor("tile", (256, 8, 6400), "u8")

    def stream(self, name):
        return NS(device=self.device, name=name,
                  wait_stream=lambda peer: self.events.append((name, "wait", peer.name)))

    @contextmanager
    def context(self, stream):
        before, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = before

    def tensor(self, name, shape, dtype):
        return NS(device=self.device, shape=shape, dtype=dtype, is_contiguous=lambda: True,
                  record_stream=lambda stream: self.events.append((name, "record", stream.name)))

    def pack(self, weight, scale, kc):
        if weight is not self.weight or scale is not self.scale or kc != 512:
            raise AssertionError("unexpected weight copy, scale or KC")
        self.events.append(("pack", self.current.name))
        return self.tile, {}


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.f = StreamFixture()
        self.s = mx._WoaPackingStream()
        env = dict(COMPACT, DSV41_IMAGE_ID=IMAGE[7:19], PYTORCH_CUDA_ALLOC_CONF=mx.COMPACT_ALLOCATOR)
        context = patch.dict(os.environ, env, clear=True)
        context.start()
        self.addCleanup(context.stop)

    def pack(self):
        f = self.f
        with patch.object(mx, "pack_mxfp6", f.pack):
            return self.s.pack(f.torch, f.weight, f.scale, 512)

    def test_local_and_cross_stream_order_and_lifetimes(self):
        f = self.f
        for _ in range(3):
            tile, tag = self.pack()
            self.assertIs(tile, f.tile)
            self.assertEqual(tag, "local")
        self.assertEqual(f.events, [("pack", "load")] * 3)
        f.events.clear()
        f.current = f.consumer
        for _ in range(40):
            tile, tag = self.pack()
            self.assertIs(tile, f.tile)
            self.assertEqual(tag, "handoff")
            self.assertIs(f.current, f.consumer)
        self.assertEqual(f.events, [("load", "wait", "serve"), ("weight", "record", "load"),
                                    ("scale", "record", "load"), ("pack", "load"),
                                    ("tile", "record", "serve"), ("serve", "wait", "load")] * 40)
        self.assertEqual(set(vars(self.s)), {"stream", "thread", "lock"})

    def test_image_alias_device_and_tensor_contract(self):
        f = self.f
        for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "DSV41_IMAGE_ID",
                    "DSV41_DENSE_MXFP6_FREE_FP8"):
            with self.subTest(key=key), patch.dict(os.environ, {key:"bad"}), self.assertRaises(RuntimeError):
                self.pack()
        for target, name, value in ((f.cuda, "current_device", lambda: 1),
                                    (f.cuda, "get_device_capability", lambda: (12, 0)),
                                    (f.torch, "__version__", "other"), (f.scale, "dtype", "f16"),
                                    (f.weight, "shape", (4096, 128)), (f.scale, "is_contiguous", lambda: False)):
            with self.subTest(name=name), patch.object(target,name,value), self.assertRaises(RuntimeError):
                self.pack()
        self.assertIsNone(self.s.stream)
        self.assertFalse(f.events)

    def test_capture_thread_and_exception_restore(self):
        f = self.f
        self.pack()
        f.current = f.consumer
        f.events.clear()
        for stream in (f.consumer, f.owner):
            f.capture = stream
            with self.assertRaises(RuntimeError):
                self.pack()
            self.assertIs(f.current, f.consumer)
        f.capture = None
        with patch.object(self.s,"thread",-1), self.assertRaises(RuntimeError):
            self.pack()
        self.assertFalse(f.events)
        with patch.object(f,"pack",side_effect=RuntimeError("injected")), self.assertRaises(RuntimeError):
            self.pack()
        self.assertIs(f.current, f.consumer)

    def test_unarmed_cache_and_disabled_fallback(self):
        f = self.f
        layer = NS(weight=NS(shape=(4,1024,4096), dtype="f8", view=lambda *args: f.weight),
                   weight_scale=NS(view=lambda *args: f.scale))
        def apply():
            return mx.woa_apply(layer, NS(shape=(6,)), None, None, None, (1,1,32))
        with patch.dict(sys.modules, {"torch":f.torch}), patch.object(mx, "_woa_packing_stream", self.s), \
             patch.object(mx, "pack_mxfp6", side_effect=RuntimeError("injected")) as native, \
             patch.object(mx,"_log"):
            f.capture = f.owner
            self.assertFalse(apply())
            f.capture = None
            self.assertFalse(mx.woa_apply(layer, NS(shape=(25,)), None, None, None, (1,1,32)))
            native.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "compact WO_A"):
                apply()
            self.assertFalse(hasattr(layer, "_dsv41_mxfp6"))
            with patch.dict(os.environ, {"DSV41_COMPACT_UMA":"0"}), \
                 patch.object(self.s, "pack", side_effect=AssertionError("unexpected compact path")) as wrapped:
                self.assertFalse(apply())
                wrapped.assert_not_called()
                self.assertIs(layer._dsv41_mxfp6, False)
            self.assertEqual(native.call_count, 2)


def validate(**changes):
    with TemporaryDirectory() as tmp:
        env = dict(COMPACT, PATH=os.defpath, HOME=tmp, VALIDATE_ONLY="1", SKIP_DOWNLOAD="1",
                   SNAPSHOT_SHA="main", MAX_NUM_BATCHED_TOKENS="2048")
        env.update(changes)
        return subprocess.run(["bash",str(ROOT/"run.sh")], env=env, capture_output=True,
                              text=True, timeout=30)


class LauncherTests(unittest.TestCase):
    def test_explicit_head_and_staged_worker(self):
        for role in ({}, dict(ROLE="worker", ORCHESTRATE="0", DSV41_LAUNCH_ID="mock",
                              DSV41_PATCH_SHA="a"*64, DSV41_LAUNCH_REFERENCE="1")):
            reply = validate(**role)
            self.assertEqual(reply.returncode, 0, reply.stderr)
        ordinary = validate(DSV41_COMPACT_UMA="0", DSV41_TRANSIENT_LM_UNPACK="0",
                            DSV41_DSPARK_AUX_ONLY="0", AUDIT="off", WARMUP="0", IMAGE="alternate")
        self.assertEqual(ordinary.returncode, 0, ordinary.stderr)
        self.assertIn("  DSV41_COMPACT_UMA=0\n", RUN)
        self.assertIn('verify_args+=("DSV41_COMPACT_UMA=1" "PYTORCH_CUDA_ALLOC_CONF=$allocator")', RUN)
        self.assertIn('    -e "PYTORCH_CUDA_ALLOC_CONF=$allocator"', RUN)
        self.assertIn('    "$model_image" ', RUN)
        self.assertIn("compact_image="+IMAGE+"\n", RUN)
        self.assertIn('allocator+=,large_segment_size_mb:12', RUN)

    def test_incompatible_requested_profile(self):
        for key,value in (("DSV41_COMPACT_UMA","3"), ("AUDIT","warn"), ("WARMUP","0"),
                          ("ENFORCE_EAGER","1"), ("ASYNC_SCHEDULING","0"), ("IMAGE","alternate"),
                          ("DSV41_ENGRAM_CG_OVERLAP","1"), ("DSV41_DENSE_MXFP6_SHAPES","wo_a"),
                          ("DSV41_TRANSIENT_LM_UNPACK","0"), ("DSV41_DSPARK_AUX_ONLY","0"),
                          ("DSV41_IMAGE_ID","unexpected"), ("FORCE_UNSAFE_CTX","1"),
                          ("EXTRA_ARGS","--seed 7"), ("ROLE","worker"), ("DSV41_PATCH_DIR","/absent")):
            with self.subTest(key=key):
                response = validate(**{key:value})
                self.assertNotEqual(response.returncode, 0)
                self.assertIn("DSV41_COMPACT_UMA", response.stderr)

    def test_exact_image_and_reference_required_before_allocation(self):
        # Only the shell preflight with synthetic fixtures. Never call Docker.
        body = RUN.split("check_uma_headroom() {",1)[1].split("\nPY_UMA\n}",1)[0]
        memory = "MemTotal: 132120576 kB\nMemAvailable: 122683392 kB\n"
        body = body.replace('Path("/proc/meminfo").read_text()', repr(memory))
        self.assertNotIn("/proc/",body)
        shell = r"""
set -euo pipefail
known_1214_layout() { [[ "$KNOWN" == 1 ]]; }
timeout() { printf '%s\n' "$STAMP"; }
check_uma_headroom() {""" + body + "\nPY_UMA\n}\ncheck_uma_headroom launch\n"
        spec = {"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"greedy"}
        env = dict(COMPACT, PATH=os.defpath, STAMP=IMAGE+" "+LABEL, compact_image=IMAGE,
                   KNOWN="1", ROLE="head", SCRIPT_DIR="/unused", PATCH_DIR="/unused/docker/patch",
                   TP="2", NNODES="2", FORCE_UNSAFE_CTX="0", EXTRA_ARGS="", BLOCK_SIZE="64",
                   KV_CACHE_DTYPE="fp8", IMAGE="dsv41-flash-exl3-sm121:e23-1214",
                   MODEL="sfxnz/DeepSeek-V4.1-Flash-1214-EXL3",LOAD_FORMAT="auto",SPEC="dspark",
                   QUANTIZATION="exl3",DSV41_PATCH_STRICT="1",ENFORCE_EAGER="0",
                   DSV41_ENGRAM_DISK="1",DSV41_ENGRAM_WKV_TP="1",DSV41_DRAFT_MXFP4="1",
                   DSV41_DENSE_MXFP6_SHAPES="",DSV41_DENSE_MXFP4_SHAPES="",DSV41_KV_PACKED_GROUPS="1",
                   DSV41_NVME_KV_OFFLOAD="0",DSV41_SAM_DRAFT_EXT="0",KV_CACHE_MEMORY="3758096384",
                   DSV41_KV_PREALLOC_BYTES="3758096384",DSV41_UMA_SOFT_GIB="4",DSV41_ASYM_EMBED="1",
                   DSV41_DSPARK_RESIDENT="0",SPEC_CONFIG=json.dumps(spec))
        def check(**change):
            return subprocess.run(["bash","-c",shell],capture_output=True,text=True,
                                  timeout=10, env={**env, **change})
        for updates in ({}, dict(ROLE="worker", PATCH_DIR="/copy", DSV41_LAUNCH_REFERENCE="1", DSV41_PATCH_SHA="b"*64)):
            res = check(**updates)
            self.assertEqual(res.returncode,0,res.stderr)
            self.assertRegex(res.stdout,r"weights_min=[1-9]\d+")
        for updates in (dict(KNOWN="0"),dict(ENFORCE_EAGER="1"),dict(PATCH_DIR="/alternate"),
                        dict(STAMP="sha256:"+("0"*64)+" "+LABEL),
                        dict(SPEC_CONFIG=json.dumps(dict(spec, model="unexpected")))):
            with self.subTest(updates=updates):
                res = check(**updates)
                self.assertNotEqual(res.returncode,0)
                self.assertIn("DSV41_COMPACT_UMA",res.stderr)


class AuditTests(unittest.TestCase):
    @staticmethod
    def transcript(i):
        prefix = f"[dense-gemv-mxfp6] rank{i} "
        receipts = [mx.LOG_TRANSIENT_LM_ARMED, mx.LOG_TRANSIENT_LM_USED]
        receipts += [mx.LOG_WOA_STREAM+s for s in ["local"]*3 + ["handoff"]*40]
        return "\n".join(prefix+s for s in receipts) + (
            "\ndsv41: DSpark auxiliary-only verified taps=(37, 38, 39) released_bytes=83886080\n")

    def test_both_ranks_and_order(self):
        head, worker = (self.transcript(i) for i in range(2))
        logs = dict(head=head, worker=worker)
        self.assertEqual(ea._check_compact_uma(logs, COMPACT, ea.PATCH_DIR), [])
        self.assertEqual(ea._check_compact_uma({}, {}, ea.PATCH_DIR), [])
        altered = worker.replace("handoff","other",1).replace("local","handoff",1).replace("other","local",1)
        for bad in ("",head,altered,worker+worker,worker.replace("handoff","local",1),
                    worker.replace(mx.LOG_TRANSIENT_LM_USED,"absent"),worker.replace("83886080","0")):
            with self.subTest(case=bad[:24]):
                failures = ea._check_compact_uma(dict(logs,worker=bad),COMPACT,ea.PATCH_DIR)
                self.assertTrue(failures)


if __name__ == "__main__":
    unittest.main()
