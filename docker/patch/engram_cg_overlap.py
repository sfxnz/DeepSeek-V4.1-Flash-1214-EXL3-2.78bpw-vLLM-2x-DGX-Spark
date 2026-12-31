# SPDX-License-Identifier: MIT
"""Parallel mapped Engram staging for DeepSeek-V4.1-1214 CUDA graphs.

Adapted from sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark
(kernels/ple_aio_offload.py, 2243eea5069657af8cadf374a39fd8982c4da78d, MIT).
DeepSeek-V4.1 has 2 Engram tables (Layer 1 and Layer 14) indexed by the same input tokens.

How it engages (DSV41_ENGRAM_CG_OVERLAP=1, needs DSV41_ENGRAM_NATIVE_STAGE=1):
  * EngramDiskStager.__init__ allocates one cudaHostAllocMapped slot per
    Engram table (64-byte flag followed by bf16 rows) and loads the prebuilt
    engram_wait_copy_kernel cubin through the CUDA driver API.
  * Only a confirmed FULL replay can gather directly into the mapped rows.
    The native stage's pool reads the tables in parallel after the hash and
    DtoH sync. The caller joins both reads before publishing either flag.
    DSV41_ENGRAM_DECODE_DIRECT=1 reuses one Linux AIO queue per table, with
    full buffered retries before publishing any slot on direct I/O failure.
  * The captured FULL CUDA graph runs engram_wait_copy_kernel inside each
    Engram.embed(). The GPU reads the ready flag with ld.acquire.sys and
    copies the mapped rows into staged_rows at Layer 1 and Layer 14. The
    kernel cannot report a failed read, so replay requires a complete gather.

Why this is safe to fall back:
  * DSV41_ENGRAM_CG_OVERLAP=0, a missing native stage, missing cubin, gcc or
    libcuda, a non-default DP/ubatch layout, or the poll gather path disarms
    cleanly and keeps the stock native stage.
  * The native stage's first DSV41_ENGRAM_NATIVE_VERIFY calls must pass before
    any overlap is attempted.
  * The first CG-eligible step runs a GPU kernel round-trip self-test and a
    bit-exact check of the mapped gather against the stock Python gather.
  * A failed gather disarms mapped staging and retries the synchronous stage.
    Graphs captured earlier can still contain a wait-copy kernel. Publish
    the synchronous rows only after every copy succeeds. A failed refill
    must stop the step before it reaches any captured kernel.

Ordering invariant used for the single mapped slot per table: stage() runs
after the previous step's stream work (the early-hash DtoH event sync, or the
late hash + sync) has completed, so the previous graph's wait-copy has already
finished reading the mapped buffer before a new gather writes it.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

ENV_ENGRAM_CG_OVERLAP = "DSV41_ENGRAM_CG_OVERLAP"
MAX_CG_TOKENS = 32  # Covers target FULL CUDA graphs (M <= 24..32)
CUBIN_PATH = Path("/opt/dsv41-engram-cg/engram_cg_wait.cubin")
HOST_SRC = Path(__file__).with_name("engram_cg_host.c")
CACHE_DIR = Path("/tmp/dsv41-native")
KERNEL_NAME = "engram_wait_copy_kernel"
ABI_VERSION = 1
SHORT_PREFILL_MIN_QLEN = 8
HOST_FLAG_LIB = "libcuda.so.1"
CU_MEMHOSTALLOC_DEVICEMAP = 0x02

# Boot-log markers for tools/engagement_audit.py.
LOG_ENGAGED = "dsv41: engram cg overlap armed"
LOG_DISARMED = "dsv41: engram cg overlap DISABLED ->"

_STATE = {"armed": True}
_HOST_LIB = None


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_ENGRAM_CG_OVERLAP, "0") or "0") == "1"


def _disarm(exc: BaseException) -> None:
    if _STATE["armed"]:
        _STATE["armed"] = False
        print("dsv41: engram cg overlap DISABLED -> stock stage: %r" % (exc,), flush=True)


@dataclass
class MappedEngramSlot:
    """Layout of a cudaHostAllocMapped buffer for one Engram table."""
    flag_offset: int
    data_offset: int
    total_bytes: int
    max_tokens: int = 0
    row_bytes: int = 0

    @classmethod
    def create(cls, max_tokens: int, row_bytes: int) -> "MappedEngramSlot":
        max_tokens = int(max_tokens)
        row_bytes = int(row_bytes)
        if max_tokens <= 0 or row_bytes <= 0:
            raise ValueError(f"bad slot geometry max_tokens={max_tokens} row_bytes={row_bytes}")
        # 64-byte aligned flag followed by a 16-byte aligned bf16 row buffer
        flag_offset = 0
        data_offset = 64
        total_bytes = data_offset + max_tokens * row_bytes
        return cls(
            flag_offset=flag_offset,
            data_offset=data_offset,
            total_bytes=total_bytes,
            max_tokens=max_tokens,
            row_bytes=row_bytes,
        )


def so_name(src: bytes) -> str:
    return "engram-cg-host-%s.so" % hashlib.sha256(src).hexdigest()[:16]


def build_host_lib(src: Path = HOST_SRC, cache_dir: Path | None = None) -> Path:
    """Compile engram_cg_host.c once per content hash (gcc is in the image)."""
    src = Path(src)
    cache_dir = Path(cache_dir or CACHE_DIR)
    so = cache_dir / so_name(src.read_bytes())
    if so.is_file():
        return so
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = so.with_name(".%s.%d.tmp" % (so.name, os.getpid()))
    try:
        res = subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", "-o", str(tmp), str(src)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError("gcc failed: %s" % res.stderr.strip()[-400:])
        os.replace(tmp, so)
    finally:
        tmp.unlink(missing_ok=True)
    return so


def _host_lib():
    global _HOST_LIB
    if _HOST_LIB is None:
        lib = ctypes.CDLL(str(build_host_lib()))
        lib.eng_cg_host_abi_version.restype = ctypes.c_int
        if lib.eng_cg_host_abi_version() != ABI_VERSION:
            raise RuntimeError("engram_cg_host ABI %d != %d" % (lib.eng_cg_host_abi_version(), ABI_VERSION))
        lib.eng_cg_publish.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.eng_cg_publish.restype = None
        lib.eng_cg_load.argtypes = [ctypes.c_void_p]
        lib.eng_cg_load.restype = ctypes.c_int32
        _HOST_LIB = lib
    return _HOST_LIB


def flag_release(flag_addr: int, value: int = 1) -> None:
    """Release-store a value into a mapped host flag (paired with ld.acquire.sys)."""
    _host_lib().eng_cg_publish(ctypes.c_void_p(int(flag_addr)), int(value))


def flag_acquire(flag_addr: int) -> int:
    return int(_host_lib().eng_cg_load(ctypes.c_void_p(int(flag_addr))))


def host_publish_flag_release(flag_addr: int, value: int = 1) -> None:
    """Publish completion from the CPU gather thread (paired with ld.acquire.sys on GPU)."""
    flag_release(flag_addr, value)


class CudaDriverError(RuntimeError):
    pass


class CudaDriver:
    """Minimal CUDA driver API wrapper: mapped host memory + prebuilt cubin launch."""

    def __init__(self, torch_mod, cubin_path: Path = CUBIN_PATH, lib_name: str = HOST_FLAG_LIB):
        self.torch = torch_mod
        self.cubin_path = Path(cubin_path)
        if not self.cubin_path.is_file():
            raise CudaDriverError(f"cubin missing: {self.cubin_path}")
        self.lib = ctypes.CDLL(lib_name)
        self._bind()
        self._ensure_context()
        self.module = ctypes.c_void_p()
        self.func = ctypes.c_void_p()
        self._check(
            self.lib.cuModuleLoad(ctypes.byref(self.module), str(self.cubin_path).encode("utf-8")),
            "cuModuleLoad",
        )
        self._check(
            self.lib.cuModuleGetFunction(
                ctypes.byref(self.func), self.module, KERNEL_NAME.encode("ascii")
            ),
            "cuModuleGetFunction",
        )

    def _bind(self) -> None:
        lib = self.lib
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        lib.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cuCtxGetCurrent.restype = ctypes.c_int
        lib.cuModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        lib.cuModuleLoad.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.cuLaunchKernel.restype = ctypes.c_int
        lib.cuMemHostAlloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.c_uint,
        ]
        lib.cuMemHostAlloc.restype = ctypes.c_int
        lib.cuMemHostGetDevicePointer_v2.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        lib.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
        lib.cuMemFreeHost.argtypes = [ctypes.c_void_p]
        lib.cuMemFreeHost.restype = ctypes.c_int
        lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuGetErrorString.restype = ctypes.c_int

    def _check(self, rc: int, what: str) -> None:
        if rc == 0:
            return
        msg = ctypes.c_char_p()
        text = ""
        try:
            if self.lib.cuGetErrorString(rc, ctypes.byref(msg)) == 0 and msg.value:
                text = msg.value.decode("utf-8", "replace")
        except Exception:
            pass
        raise CudaDriverError("%s failed rc=%d %s" % (what, rc, text))

    def _ensure_context(self) -> None:
        try:
            self.lib.cuInit(0)
        except Exception:
            pass
        ctx = ctypes.c_void_p()
        rc = self.lib.cuCtxGetCurrent(ctypes.byref(ctx))
        if rc != 0 or not ctx.value:
            torch_mod = self.torch
            try:
                if hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "init"):
                    torch_mod.cuda.init()
                if hasattr(torch_mod, "empty"):
                    torch_mod.empty(1, device="cuda")
            except Exception:
                pass
            rc = self.lib.cuCtxGetCurrent(ctypes.byref(ctx))
        if rc != 0 or not ctx.value:
            self._check(rc if rc != 0 else 1, "cuCtxGetCurrent (no current CUDA context)")

    def host_alloc_mapped(self, nbytes: int) -> tuple[int, int]:
        host = ctypes.c_void_p()
        dev = ctypes.c_void_p()
        rc = self.lib.cuMemHostAlloc(
            ctypes.byref(host), ctypes.c_size_t(int(nbytes)), ctypes.c_uint(CU_MEMHOSTALLOC_DEVICEMAP)
        )
        self._check(rc, "cuMemHostAlloc")
        try:
            rc = self.lib.cuMemHostGetDevicePointer_v2(
                ctypes.byref(dev), host, ctypes.c_uint(0)
            )
            self._check(rc, "cuMemHostGetDevicePointer_v2")
            if not host.value or not dev.value:
                raise CudaDriverError("mapped memory returned a null pointer")
            return int(host.value), int(dev.value)
        except BaseException:
            if host.value:
                self.lib.cuMemFreeHost(host)
            raise

    def free_host(self, host_addr: int) -> None:
        try:
            self.lib.cuMemFreeHost(ctypes.c_void_p(int(host_addr)))
        except Exception:
            pass

    def launch(
        self,
        stream_ptr: int,
        flag_dev: int,
        src_dev: int,
        dst_dev: int,
        nbytes: int,
        block: int = 256,
    ) -> None:
        a0 = ctypes.c_void_p(int(flag_dev))
        a1 = ctypes.c_void_p(int(src_dev))
        a2 = ctypes.c_void_p(int(dst_dev))
        a3 = ctypes.c_int64(int(nbytes))
        params = (ctypes.c_void_p * 4)(
            ctypes.cast(ctypes.byref(a0), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a1), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a2), ctypes.c_void_p),
            ctypes.cast(ctypes.byref(a3), ctypes.c_void_p),
        )
        rc = self.lib.cuLaunchKernel(
            self.func,
            1,
            1,
            1,
            int(block),
            1,
            1,
            0,
            ctypes.c_void_p(int(stream_ptr)),
            params,
            None,
        )
        self._check(rc, "cuLaunchKernel")


def _capturing(torch_mod) -> bool:
    try:
        if torch_mod is not None and bool(torch_mod.cuda.is_current_stream_capturing()):
            return True
    except Exception:
        pass
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        cap = BreakableCUDAGraphCapture.current()
        return cap is not None and bool(getattr(cap, "_capturing", False))
    except Exception:
        return False


def _batch_from_stager(stager):
    batch = getattr(stager, "_early_cur", None)
    if batch is not None:
        return batch
    cur = getattr(stager, "_pa_cur", None)
    if isinstance(cur, (tuple, list)) and cur:
        return cur[0]
    return None


def _bind_full_replay(state_cls, full_mode) -> None:
    """Pass V2's dispatch decision to the stage of exactly that input batch.

    Eager ops can synchronize CUDA while holding the GIL. A GPU wait on
    a flag which a Python gather thread must publish can then deadlock.
    PIECEWISE replay can also run eager ops between captured segments.
    """
    import functools
    import weakref

    attn = state_cls.prepare_attn
    inputs = state_cls.prepare_inputs
    if getattr(attn, "_dsv41_engram_dispatch", False):
        return

    @functools.wraps(attn)
    def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                     attn_groups, kv_cache_config, for_capture=False):
        self._dsv41_full_batch = None
        result = attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                      attn_groups, kv_cache_config, for_capture=for_capture)
        if cudagraph_mode is full_mode and not for_capture:
            try:
                self._dsv41_full_batch = weakref.ref(input_batch)
            except TypeError:
                pass  # An unfamiliar batch stays synchronous.
        return result

    @functools.wraps(inputs)
    def prepare_inputs(self, input_batch, req_states):
        batch = getattr(self, "_dsv41_full_batch", None)
        self._dsv41_full_batch = None
        stager = getattr(self, "engram_stager", None)
        ctrl = getattr(stager, "_cg_controller", None)
        if ctrl is None:
            return inputs(self, input_batch, req_states)
        live = getattr(input_batch, "num_tokens", None)
        padded = getattr(input_batch, "num_tokens_after_padding", None)
        known = isinstance(live, int) and isinstance(padded, int) and 0 < live <= padded
        ctrl.full_replay = known and batch is not None and batch() is input_batch
        ctrl.expected_tokens = live if ctrl.full_replay else 0
        ctrl.padded_tokens = padded if known else 0
        try:
            return inputs(self, input_batch, req_states)
        finally:
            ctrl.full_replay = False
            ctrl.expected_tokens = ctrl.padded_tokens = 0

    prepare_attn._dsv41_engram_dispatch = True
    state_cls.prepare_attn = prepare_attn
    state_cls.prepare_inputs = prepare_inputs


def _is_short_prefill(stager, n: int) -> bool:
    """True when the batch carries a prefill request of >= 8 tokens.

    Decode steps at C1/C4 schedule at most k+1 = 6 tokens per request, so their
    batch is eligible. Cold short prompts and mixed prefill batches stay on the
    existing synchronous stage path.
    """
    if int(n) < SHORT_PREFILL_MIN_QLEN:
        return False
    batch = _batch_from_stager(stager)
    if batch is None:
        return False
    qsl = getattr(batch, "query_start_loc_np", None)
    num_reqs = int(getattr(batch, "num_reqs", 0) or 0)
    if qsl is None or num_reqs <= 0 or len(qsl) <= num_reqs:
        return False
    for r in range(num_reqs):
        if int(qsl[r + 1]) - int(qsl[r]) >= SHORT_PREFILL_MIN_QLEN:
            return True
    return False


class CgSlot:
    """Mapped host buffer, flag and device views for one Engram table."""

    def __init__(self, index, engram, nat_table, cap, heads_valid, torch_mod, driver, host_ptr, dev_ptr):
        (
            w_fd,
            w_off,
            s_fd,
            s_off,
            dim,
            sb,
            vocab_start,
            vocab_end,
            layer,
            buf,
        ) = nat_table
        self.controller = None
        self.index = int(index)
        self.engram = engram
        self.layer = int(layer)
        self.w_fd = int(w_fd)
        self.w_off = int(w_off)
        self.s_fd = int(s_fd)
        self.s_off = int(s_off)
        self.dim = int(dim)
        self.sb = int(sb)
        self.v0 = int(vocab_start)
        self.v1 = int(vocab_end)
        self.heads_valid = int(heads_valid)
        self.local_heads = int(engram.embed_tokens.part_n_hash_cols)
        self.cap = int(cap)
        self.row_bytes = self.local_heads * self.dim * 2
        self.allocation_host = int(host_ptr)
        self.layout = MappedEngramSlot.create(self.cap, self.row_bytes)
        self.flag_host = int(host_ptr) + self.layout.flag_offset
        self.flag_dev = int(dev_ptr) + self.layout.flag_offset
        self.data_host = int(host_ptr) + self.layout.data_offset
        self.data_dev = int(dev_ptr) + self.layout.data_offset
        self.data_bytes = self.layout.total_bytes - self.layout.data_offset
        self.torch = torch_mod
        self.driver = driver
        self.pending = False
        self.pending_n = 0
        self.stats = (ctypes.c_int64 * 5)()
        self._host_arr = (ctypes.c_uint8 * self.data_bytes).from_address(self.data_host)
        self.mapped_u8 = torch_mod.frombuffer(self._host_arr, dtype=torch_mod.uint8)
        self.mapped_u8.zero_()
        # Dummy graph capture can precede the first stage. Initialize its rows first.
        flag_release(self.flag_host, 1)
        self.mapped_tensor = self.mapped_u8.view(torch_mod.bfloat16).view(
            self.cap, self.local_heads, self.dim
        )
        self.ids_buf = torch_mod.zeros((self.cap, self.heads_valid), dtype=torch_mod.int32)
        rows = self.cap * self.local_heads
        self.sw = torch_mod.empty((rows, self.dim), dtype=torch_mod.uint8)
        self.ss = torch_mod.empty((rows, self.sb), dtype=torch_mod.uint8)

    def set_flag(self, value: int) -> None:
        flag_release(self.flag_host, int(value))

    def launch_kernel(self, n: int) -> None:
        torch_mod = self.torch
        n = int(n)
        if n <= 0 or n > self.cap:
            raise RuntimeError("engram cg launch n=%d outside cap=%d" % (n, self.cap))
        dst = self.engram._staged_rows_for_ubatch()
        if not dst.is_contiguous():
            raise RuntimeError("engram cg staged_rows is not contiguous")
        if tuple(dst.shape[1:]) != (self.local_heads, self.dim):
            raise RuntimeError(
                "engram cg staged_rows shape %r != (%d, %d)"
                % (tuple(dst.shape), self.local_heads, self.dim)
            )
        nbytes = n * self.row_bytes
        if nbytes > int(dst.numel()) * int(dst.element_size()):
            raise RuntimeError("engram cg staged_rows too small for n=%d" % n)
        stream = int(torch_mod.cuda.current_stream().cuda_stream)
        self.driver.launch(stream, self.flag_dev, self.data_dev, int(dst.data_ptr()), nbytes)


class CgController:
    """State machine for the per-step mapped gather and in-graph wait-copy."""

    def __init__(self, stager, nat, torch_mod, driver, slots, cap):
        self.stager = stager
        self.nat = nat
        self.torch = torch_mod
        self.driver = driver
        self.slots = slots
        self.cap = int(cap)
        self.engaged_step = False
        self.engaged_once = False
        self.full_replay = False
        self.expected_tokens = self.padded_tokens = 0
        self.sync_logged = False
        self.kernel_verified = False
        self.data_verified = False
        for slot in slots:
            slot.controller = self

    def disarm(self, exc: BaseException, publish_flags: bool = False) -> None:
        # Keep the native stage's publish_flags keyword for compatibility.
        # Only after_stage can publish a successful replacement on failure.
        # An eager fallback can still need other tables from this step.
        _disarm(exc)

    def native_verified(self) -> bool:
        try:
            import engram_native_stage as ens
        except Exception:
            return False
        state = getattr(ens, "_STATE", {})
        return bool(
            state.get("armed", False)
            and state.get("engaged", False)
            and int(state.get("verify_left", 1)) == 0
        )

    def begin_step(self) -> None:
        """Clear replay bookkeeping. Workers never outlive the staging call."""
        self.engaged_step = False
        for slot in self.slots:
            slot.pending = False
            slot.pending_n = 0

    def after_stage(self, stager, ret) -> None:
        """Publish stock rows to the mapped buffers when CG did not engage."""
        n = int(ret) if ret is not None else 0
        if self.expected_tokens and n != self.expected_tokens:
            raise RuntimeError(f"engram FULL replay expected {self.expected_tokens} staged tokens, got {n}")
        if self.engaged_step or n <= 0 or n > self.cap:
            return
        self.publish_rows(stager, n)

    def _publish_slots(self, n: int) -> None:
        # A captured copy covers the padded graph, even though stage() gets
        # only live tokens. Its tail must never expose a previous request.
        if n < self.padded_tokens <= self.cap:
            for slot in self.slots:
                slot.mapped_tensor[n:self.padded_tokens].zero_()
        for slot in self.slots:
            slot.set_flag(1)

    def publish_rows(self, stager, n: int) -> None:
        try:
            rows = getattr(stager, "rows_host", None)
            if rows is None or len(rows) != len(self.slots):
                raise RuntimeError("engram cg fallback table count mismatch")
            for slot in self.slots:
                slot.set_flag(0)
            for slot, buf in zip(self.slots, rows):
                if buf.shape[0] < n:
                    raise RuntimeError("engram cg fallback has too few rows")
                slot.mapped_tensor[:n].copy_(buf[:n])
            self._publish_slots(n)
        except Exception as exc:
            self.disarm(exc)
            raise

    def _prepare_ids(self, stager, n: int) -> None:
        host = stager.hash_host
        for slot in self.slots:
            slot.ids_buf[:n].copy_(host[:n, slot.layer, :])

    def _gather_slot(self, slot: CgSlot, n: int) -> None:
        # The native retry only begins after every mapped gather has joined.
        if getattr(self.nat, "decode_direct", False) and self.nat._direct_gather(
            slot.index, int(slot.ids_buf.data_ptr()), slot.heads_valid, int(n),
            slot.data_host, int(slot.sw.data_ptr()), int(slot.ss.data_ptr()), slot.stats,
        ):
            return
        rc = self.nat.lib.eng_gather_bf16(
            slot.w_fd,
            slot.w_off,
            slot.s_fd,
            slot.s_off,
            slot.dim,
            slot.sb,
            slot.v0,
            slot.v1,
            int(slot.ids_buf.data_ptr()),
            slot.heads_valid,
            int(n),
            slot.heads_valid,
            slot.local_heads,
            int(self.nat.lut.data_ptr()),
            slot.data_host,
            int(slot.sw.data_ptr()),
            int(slot.ss.data_ptr()),
            1,
            slot.stats,
        )
        if rc:
            raise OSError(-int(rc), "eng_gather_bf16 layer %d: %s" % (slot.layer, os.strerror(-int(rc))))

    def _stock_rows(self, slot: CgSlot, n: int):
        torch_mod = self.torch
        local = slot.ids_buf[:n].to(torch_mod.int64)
        file_rows, owned = slot.engram.embed_tokens.disk_file_rows_owned(local)
        rows = slot.engram.embed_tokens.disk.gather_dequant(file_rows, owned)
        return rows.view(n, slot.local_heads, slot.dim)

    def _check_slots(self, stager, n: int) -> None:
        torch_mod = self.torch
        for slot in self.slots:
            ref = self._stock_rows(slot, n)
            if not torch_mod.equal(
                slot.mapped_tensor[:n].view(torch_mod.int16),
                ref.view(torch_mod.int16),
            ):
                raise RuntimeError(
                    "engram cg mapped gather != stock gather (layer %d, n=%d)"
                    % (slot.layer, n)
                )

    def _kernel_selftest(self) -> None:
        """Verify the same pre-published, bit-exact copy used by FULL replay."""
        torch_mod = self.torch
        slot = self.slots[0]
        test_n = min(self.cap, 2)
        nbytes = test_n * slot.row_bytes
        pattern = (torch_mod.arange(nbytes, dtype=torch_mod.int64) % 251).to(torch_mod.uint8)
        dst = torch_mod.empty(nbytes, dtype=torch_mod.uint8, device="cuda")
        slot.set_flag(0)
        slot.mapped_u8[:nbytes].copy_(pattern)
        slot.set_flag(1)
        if flag_acquire(slot.flag_host) != 1:
            raise RuntimeError("engram cg host flag self-test failed")
        stream = int(torch_mod.cuda.current_stream().cuda_stream)
        self.driver.launch(stream, slot.flag_dev, slot.data_dev, int(dst.data_ptr()), nbytes)
        torch_mod.cuda.synchronize()
        got = dst.cpu()
        if not torch_mod.equal(got, pattern):
            raise RuntimeError("engram cg wait-copy kernel self-test mismatch")
        slot.mapped_u8.zero_()
        self.kernel_verified = True

    def _note_engaged(self, n: int) -> None:
        if not self.engaged_once:
            self.engaged_once = True
            print(
                "dsv41: engram cg overlap engaged (tables=%d, n=%d, cap=%d)"
                % (len(self.slots), n, self.cap),
                flush=True,
            )

    def _gather_slots(self, n: int) -> None:
        """Run both reads in the native pool and drain all writers before any retry."""
        if len(self.slots) == 1:
            self._gather_slot(self.slots[0], n)
            return
        pool = self.nat.pool
        try:
            jobs = [pool.submit(self._gather_slot, slot, n) for slot in self.slots]
        except BaseException:
            # CPython can enqueue before Thread.start raises. A future that
            # never reached the caller can still write to a mapped slot.
            pool.shutdown(wait=True, cancel_futures=True)
            self.nat.pool = None
            raise
        try:
            for job in jobs:
                job.result()
        except BaseException:
            from concurrent.futures import wait

            wait(jobs)
            raise

    def try_launch(self, stager, n: int) -> bool:
        if not _STATE["armed"]:
            return False
        n = int(n)
        if self.engaged_step or n <= 0 or n > self.cap:
            return False
        if not self.full_replay:
            if not self.sync_logged:
                print(f"dsv41: engram synchronous stage outside FULL replay (n={n})", flush=True)
                self.sync_logged = True
            return False
        # before_embed only records a wait-copy for a graph that fits the
        # mapped allocation. Larger captures require the native H2D copies.
        if self.padded_tokens > self.cap or (self.expected_tokens and self.expected_tokens != n):
            return False
        if not self.native_verified():
            return False
        if _capturing(self.torch):
            return False
        if getattr(self.nat, "poll", None) is not None:
            return False
        if _is_short_prefill(stager, n):
            return False
        try:
            if not self.kernel_verified:
                self._kernel_selftest()
            self._prepare_ids(stager, n)
            for slot in self.slots:
                slot.set_flag(0)
            self._gather_slots(n)
            if not self.data_verified:
                self._check_slots(stager, n)
                self.data_verified = True
                if getattr(self.nat, "decode_direct", False):
                    print(f"dsv41: engram decode direct CG self-check bit-exact (n={n})", flush=True)
            self._publish_slots(n)
            for slot in self.slots:
                slot.pending = True
                slot.pending_n = n
            self.engaged_step = True
            self._note_engaged(n)
            return True
        except Exception as exc:
            self.begin_step()
            self.disarm(exc)
            return False

    def _eager_fill(self, engram, hash_ids) -> None:
        engram.embed_tokens._disk_lookup(hash_ids, engram._staged_rows_for_ubatch())

    def before_embed(self, engram, hash_ids) -> None:
        slot = getattr(engram, "_dsv41_cg_slot", None)
        if slot is None or slot.controller is not self:
            return
        try:
            t = int(hash_ids.shape[0])
        except Exception:
            if slot.pending:
                raise
            return
        if t <= 0:
            return
        capturing = _capturing(self.torch)
        if slot.pending:
            pending_n = slot.pending_n
            slot.pending = False
            # Pending is set only after the staging barrier. A dispatch that
            # falls back to eager can safely consume these completed rows.
            if t != pending_n or t > self.cap:
                exc = RuntimeError(
                    "engram cg embed shape mismatch t=%d pending=%d cap=%d"
                    % (t, pending_n, self.cap)
                )
                self.disarm(exc)
                if capturing:
                    raise exc
                self._eager_fill(engram, hash_ids)
                return
            try:
                slot.launch_kernel(t)
            except Exception as exc:
                self.disarm(exc)
                if capturing:
                    raise
                self._eager_fill(engram, hash_ids)
            return
        if capturing and _STATE["armed"] and t <= self.cap:
            try:
                slot.launch_kernel(t)
            except Exception as exc:
                _disarm(exc)


def _build_controller(stager, torch_mod):
    nat = getattr(stager, "_eng_native", None)
    if nat is None:
        raise RuntimeError("engram native stage is not armed (DSV41_ENGRAM_NATIVE_STAGE=0?)")
    if getattr(nat, "poll", None) is not None:
        raise RuntimeError("DSV41_ENGRAM_NATIVE_POLL gather path is active")
    engrams = list(stager.engrams)
    tables = list(nat.tables)
    if not engrams or len(engrams) != len(tables):
        raise RuntimeError("engram tables mismatch engrams=%d tables=%d" % (len(engrams), len(tables)))
    if getattr(stager.hash_host, "dtype", None) != torch_mod.int32:
        raise RuntimeError("engram hash_host dtype is not int32")
    if tuple(stager.hash_host.shape[1:]) != (len(tables), int(nat.heads_valid)):
        raise RuntimeError(
            "engram hash_host shape %r != (rows, %d layers, %d heads)"
            % (tuple(stager.hash_host.shape), len(tables), int(nat.heads_valid))
        )
    for engram, tab, buf in zip(engrams, tables, stager.rows_host):
        emb = engram.embed_tokens
        if int(getattr(emb, "dp_size", 1)) != 1:
            raise RuntimeError("DP-sharded Engram table (dp_size=%d) is not supported" % int(emb.dp_size))
        if getattr(engram, "_extra_staged_rows", None):
            raise RuntimeError("DBO extra staged_rows are not supported")
        if not bool(getattr(engram, "prestage", False)):
            raise RuntimeError("Engram is not in prestage mode")
        if int(getattr(emb, "part_n_hash_cols", 0)) != int(nat.local_heads):
            raise RuntimeError("Engram local heads mismatch")
        if tuple(engram.staged_rows.shape[1:]) != (int(nat.local_heads), int(tab[4])):
            raise RuntimeError("Engram staged_rows shape %r mismatch" % (tuple(engram.staged_rows.shape),))
        if not engram.staged_rows.is_contiguous():
            raise RuntimeError("Engram staged_rows is not contiguous")
        if tuple(buf.shape[1:]) != (int(nat.local_heads), int(tab[4])):
            raise RuntimeError("Engram rows_host shape %r mismatch" % (tuple(buf.shape),))
    cap = min(MAX_CG_TOKENS, int(nat.max_tokens), int(stager.max_tokens))
    if cap < 1:
        raise RuntimeError("engram cg token cap is zero")
    driver = CudaDriver(torch_mod)
    slots = []
    # Reserve bookkeeping before the first allocation. CgSlot can fail
    # while creating its tensor views or scratch, before slots.append.
    allocations = [None] * len(tables)
    try:
        for i, (engram, tab) in enumerate(zip(engrams, tables)):
            host_ptr, dev_ptr = driver.host_alloc_mapped(
                MappedEngramSlot.create(cap, int(nat.local_heads) * int(tab[4]) * 2).total_bytes
            )
            allocations[i] = host_ptr
            slots.append(
                CgSlot(
                    i,
                    engram,
                    tab,
                    cap,
                    int(nat.heads_valid),
                    torch_mod,
                    driver,
                    host_ptr,
                    dev_ptr,
                )
            )
        return CgController(stager, nat, torch_mod, driver, slots, cap)
    except BaseException:
        for ptr in allocations:
            if ptr is not None:
                driver.free_host(ptr)
        raise


def install(env=None) -> str:
    """Wrap EngramDiskStager's init/stage and Engram.embed (idempotent)."""
    env = os.environ if env is None else env
    if not enabled(env):
        return "off"
    import torch
    from vllm.models.deepseek_v4_1.common import engram as eng

    cls = eng.EngramDiskStager
    if getattr(cls.stage, "_dsv41_cg", False):
        return "already installed"
    if not getattr(cls.stage, "_dsv41_native", False):
        _disarm(RuntimeError("DSV41_ENGRAM_NATIVE_STAGE is not armed; engram cg overlap skipped"))
        return "not installed (DSV41_ENGRAM_NATIVE_STAGE is not armed)"

    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.deepseek_v4_1.nvidia.model_state import DeepseekV41ModelState

    _bind_full_replay(DeepseekV41ModelState, CUDAGraphMode.FULL)
    orig_init, orig_stage, orig_embed = cls.__init__, cls.stage, eng.Engram.embed

    def __init__(self, hash_state, engrams):
        orig_init(self, hash_state, engrams)
        self._cg_controller = None
        if not _STATE["armed"]:
            return
        try:
            ctrl = _build_controller(self, torch)
            self._cg_controller = ctrl
            for slot in ctrl.slots:
                slot.engram._dsv41_cg_slot = slot
            print(
                "dsv41: engram cg overlap armed (tables=%d, cap=%d tokens, row_bytes=%d, cubin=%s)"
                % (len(ctrl.slots), ctrl.cap, ctrl.slots[0].row_bytes, CUBIN_PATH),
                flush=True,
            )
        except Exception as exc:
            _disarm(exc)

    def stage(self, *args, **kwargs):
        cg = getattr(self, "_cg_controller", None)
        if cg is None:
            return orig_stage(self, *args, **kwargs)
        cg.begin_step()
        ret = orig_stage(self, *args, **kwargs)
        cg.after_stage(self, ret)
        return ret

    def embed(self, hash_ids):
        slot = getattr(self, "_dsv41_cg_slot", None)
        if slot is not None:
            slot.controller.before_embed(self, hash_ids)
        return orig_embed(self, hash_ids)

    stage._dsv41_cg = True
    embed._dsv41_cg = True
    cls.__init__ = __init__
    cls.stage = stage
    eng.Engram.embed = embed
    return "installed (DSV41_ENGRAM_CG_OVERLAP=1)"
