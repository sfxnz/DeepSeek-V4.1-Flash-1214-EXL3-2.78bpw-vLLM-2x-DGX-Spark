# SPDX-License-Identifier: MIT
"""Reserve KV before weight loading and hand it to the exact V2 backing call.

DSV41_KV_PREALLOC_BYTES selects the early int8 allocation. The scheduler
checks each worker plan, the worker accounts for multimodal IPC, and a
worker can spend its reservation only once. A fault aborts startup.
With early reservation off, DSV41_KV_PACED_ZERO paces the same V2 call.
Custom allocators and unsupported runners retain their stock allocation
and are checked at the worker plan boundary. A pinned direct V2 allocation
gets the same physical check at the actual backing call, with no pacing.
Each worker checks local storage without adding a peer rendezvous.

Original adapter for the Apache-2.0 vLLM 179dd0fa9 worker API.
https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/v1/worker
"""

from __future__ import annotations

from functools import wraps
import os
import hashlib
import inspect
import stat
import threading
import time
from types import FunctionType, SimpleNamespace


ENV_BYTES = "DSV41_KV_PREALLOC_BYTES"
ENV_PACED_ZERO = "DSV41_KV_PACED_ZERO"
LOG_ARMED = "dsv41: kv prealloc armed"
LOG_REUSED = "dsv41: kv prealloc reused"
LOG_DISABLED = "dsv41: kv prealloc DISABLED ->"
MAX_SLACK = 256 * 1024 * 1024

def enabled(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get(ENV_BYTES, "") or "").strip()
    if not raw or raw == "0":
        return 0
    try:
        n = int(raw)
    except ValueError:
        return 0
    return n if n > 0 else 0


def install_budget_guard(kvu, pin: int) -> str:
    """Check the e23 allocation before EngineCore sends plans to workers.

    vLLM 179dd0fa9 can replace available_memory when num_gpu_blocks_override
    is set, including via --config. The allocator uses one shared backing
    per worker, so all descriptors name the same size.
    """
    original = kvu.get_kv_cache_configs

    @wraps(original)
    def checked(vllm_config, kv_cache_specs, available_memory):
        if pin <= 0 or vllm_config.cache_config.kv_cache_memory_bytes != pin:
            raise RuntimeError("effective vLLM KV budget differs from KV_CACHE_MEMORY")
        limits = tuple(min(pin, n) for n in available_memory)
        plans = original(vllm_config, kv_cache_specs, available_memory)
        pre = enabled()
        for rank, (plan, limit) in enumerate(zip(plans, limits, strict=True)):
            sizes = {t.size for t in plan.kv_cache_tensors}
            if len(sizes) != 1:
                raise RuntimeError(f"rank {rank} expected a single KV backing size")
            size = sizes.pop()
            if not 0 < size <= limit:
                raise RuntimeError(f"rank {rank} KV backing {size} exceeds or conflicts with {limit} bytes")
            if pre and not (size <= pre <= min(limit, size + MAX_SLACK)):
                raise RuntimeError(f"rank {rank} KV preallocation cannot be reused within its byte budget")
        return plans

    kvu.get_kv_cache_configs = checked
    return "checking per-worker KV backing sizes"


def _check_reservation(worker, nbytes: int, pin: int) -> None:
    """Apply the same IPC allowance as e23 before allocating the early buffer."""
    from vllm.multimodal.gpu_ipc_memory import reserve_mm_ipc_gpu_memory

    if worker.cache_config.kv_cache_memory_bytes != pin:
        raise RuntimeError("effective vLLM KV budget differs from KV_CACHE_MEMORY")
    remaining = reserve_mm_ipc_gpu_memory(
        pin, worker.model_config.multimodal_config,
        getattr(worker.parallel_config, "_api_process_count", 1),
    )
    if nbytes > remaining:
        raise RuntimeError("early KV preallocation exceeds the post-IPC worker budget")


_ALLOCATOR_SHA256 = "9c3aae9e215c2e49d04e1f0ec773644d77d9cfc14058cb434168838d1bc455d0"
_ATTR = "_dsv41_kv_handoff"
_STOCK = object()
_SPENT = object()
_BIND = threading.Lock()


def _require(ok, reason):
    if not ok:
        raise RuntimeError("KV handoff: " + reason)


def _plan_size(plan):
    sizes = [tensor.size for tensor in plan.kv_cache_tensors]
    _require(sizes and all(type(n) is int and n == sizes[0] > 0 for n in sizes),
             "expected one shared backing")
    return sizes[0]


def _binding(worker, torch):
    """Only the synchronous, non-sleeping V2 worker owns this reservation."""
    cfg = worker.vllm_config
    if (not worker.use_v2_model_runner or worker.device.type != "cuda"
            or cfg.is_mm_encoder_only or cfg.model_config.enable_sleep_mode
            or cfg.model_config.enable_cumem_allocator or cfg.parallel_config.enable_elastic_ep
            or cfg.kv_transfer_config is not None):
        return None
    from vllm.v1.worker import utils
    from vllm.v1.worker.gpu import attn_utils, model_runner

    if type(worker.model_runner) is not model_runner.GPUModelRunner:
        return None
    stock = utils.allocate_kv_cache
    entry = attn_utils.init_kv_cache
    _require(attn_utils.allocate_kv_cache is stock and model_runner.init_kv_cache is entry
             and entry.__globals__ is vars(attn_utils)
             and isinstance(stock, FunctionType) and stock.__globals__.get("torch") is torch
             and hashlib.sha256(inspect.getsource(stock).encode()).hexdigest() == _ALLOCATOR_SHA256,
             "pinned V2 allocation site changed")
    return attn_utils, stock


def _late(torch, nbytes, device):
    # Existing pacing for large backing allocations. Smaller ones use stock zeros.
    if nbytes < 512 * 1024 * 1024:
        return torch.zeros(nbytes, dtype=torch.int8, device=device)
    step = 256 * 1024 * 1024
    buf = torch.empty(nbytes, dtype=torch.int8, device=device)
    for start in range(0, nbytes, step):
        _check_cancelled()
        end = min(start + step, nbytes)
        buf[start:end].zero_()
        torch.cuda.synchronize()
        _check_cancelled()
        if end < nbytes:
            time.sleep(0.20)
    print(f"dsv41: kv paced zero done ({nbytes} B in {(nbytes + step - 1) // step} slices)",
          flush=True)
    return buf


def _initialize(worker, slot, plan, run, torch):
    """Scope a private torch binding to one call of the stock V2 allocator."""
    size = _plan_size(plan)
    _require(worker.device == slot.device and enabled() == slot.pre
             and os.environ.get("KV_CACHE_MEMORY") == slot.pin, "configuration changed")
    if slot.pin is not None:
        _check_reservation(worker, slot.pre or size, int(slot.pin))
    if slot.pre:
        _require(size <= slot.pre <= size + MAX_SLACK, "early buffer cannot serve plan")

    module, stock = slot.binding
    owner = threading.get_ident()
    calls = 0
    used = completed = False

    def zeros(nbytes, *, dtype, device):
        nonlocal used
        _require(not used, "duplicate backing request")
        used = True
        _require(type(nbytes) is int and nbytes == size and dtype is torch.int8
                 and device == slot.device, "unexpected backing request")
        if not slot.pre:
            _budget(worker, "allocate", backing=nbytes)
            if slot.paced:
                out = _late(torch, nbytes, device)
            else:
                out = torch.zeros(nbytes, dtype=torch.int8, device=device)
            _check_cancelled()
            return out
        # The early zero and this handoff must be ordered on the same stream.
        # Do not silently move storage between streams or add a device wait.
        buf = slot.buf
        slot.buf = None
        _require(buf is not None and buf.device == device and buf.dtype is dtype
                 and buf.numel() == slot.pre and buf.is_contiguous()
                 and torch.cuda.current_stream(device) == slot.stream, "early buffer changed")
        _budget(worker, "handoff")
        out = buf[:nbytes]
        print(f"{LOG_REUSED} ({nbytes} B of {slot.pre} B at {device.index})", flush=True)
        return out

    # The pinned allocator uses torch only for this int8 backing. Its original
    # globals and every view helper keep the live torch module. No global
    # replacement of torch.zeros, including on the paced path.
    private = FunctionType(stock.__code__, dict(stock.__globals__, torch=SimpleNamespace(
        zeros=zeros, int8=torch.int8)), stock.__name__, stock.__defaults__, stock.__closure__)
    private.__kwdefaults__ = stock.__kwdefaults__

    def allocate(kv_cache_config, device, *args, **kwargs):
        nonlocal calls, completed
        # V2 deep-copies the worker plan and records that copy on the runner.
        active = kv_cache_config is getattr(worker.model_runner, "kv_cache_config", None)
        if threading.get_ident() != owner:
            _require(not active, "unexpected thread for worker backing")
            return stock(kv_cache_config, device, *args, **kwargs)
        calls += 1
        _require(calls == 1 and active and device == slot.device
                 and _plan_size(kv_cache_config) == size, "unexpected V2 allocation")
        result = private(kv_cache_config, device, *args, **kwargs)
        completed = True
        return result

    _require(_BIND.acquire(blocking=False), "overlapping V2 initializations")
    try:
        _require(module.allocate_kv_cache is stock, "V2 allocator changed during load")
        module.allocate_kv_cache = allocate
        try:
            _check_cancelled()
            result = run()
            _check_cancelled()
            _require(calls == 1 and used and completed and module.allocate_kv_cache is allocate,
                     "V2 backing handoff was bypassed")
            return result
        finally:
            module.allocate_kv_cache = stock
    finally:
        _BIND.release()


def _available():
    # Raw MemAvailable already includes the kernel reclaim estimate. The
    # driver and live KV buffer are already charged. Do not add swap or PCP.
    with open("/proc/meminfo", encoding="ascii") as src:
        rows = [line.split() for line in src if line.startswith("MemAvailable:")]
    _require(len(rows) == 1 and len(rows[0]) == 3 and rows[0][1].isdecimal()
             and rows[0][2] == "kB", "unusable MemAvailable")
    return int(rows[0][1]) * 1024


def _budget(worker, phase, *, weights=0, backing=0):
    """Require the configured soft reserve even after pending allocations."""
    _check_cancelled()
    try:
        reserve = int(float(os.environ.get("DSV41_UMA_SOFT_GIB", "4")) * (1 << 30))
    except (ValueError, OverflowError):
        raise RuntimeError("KV handoff: invalid UMA reserve") from None
    _require(reserve >= 0 and type(weights) is int and weights >= 0
             and type(backing) is int and backing >= 0, "invalid pending memory")
    available = _available()
    info = (f"rank={worker.rank} phase={phase} MemAvailable={available} "
            f"reserve={reserve} pending_weights_min={weights} pending_kv={backing}")
    # Inactive bytes can be on another stream or in split or graph pools.
    # Only a live reservation handed to this exact allocator earns credit.
    _require(available > reserve + weights + backing, "insufficient UMA " + info)
    print("dsv41: worker UMA " + info, flush=True)
    _check_cancelled()


def _routed_payload(worker):
    """Calculate a floor from effective runtime metadata, even with --config.

    Restrict the count to verified local resident tensors. Unknown, offloaded
    or repartitioned layouts can still use late allocation with an actual plan.
    """
    cfg = worker.vllm_config
    pc = cfg.parallel_config
    hf = cfg.model_config.hf_config
    offload = cfg.offload_config
    if (cfg.model_config.quantization != "exl3" or hf.model_type != "deepseek_v41"
            or pc.tensor_parallel_size != 2 or pc.world_size != 2
            or pc.pipeline_parallel_size != 1 or pc.data_parallel_size != 1
            or pc.enable_expert_parallel or pc.enable_elastic_ep or pc.enable_eplb
            or offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size
            or worker.rank not in (0, 1)):
        return 0
    if (hf.hidden_size, hf.moe_intermediate_size, hf.num_hidden_layers,
            hf.n_routed_experts, hf.vocab_size) != (5120, 2304, 40, 384, 129280):
        return 0
    widths = cfg.quant_config.expert_bits_per_expert
    if type(widths) is not dict or set(widths) != set(range(40)):
        return 0
    bits = 0
    for layer in widths.values():
        gu, down = layer["gu"], layer["d"]
        if len(gu) != 384 or len(down) != 384 or any(
                type(k) is not int or k not in (2, 3, 4) for ks in (gu, down) for k in ks):
            return 0
        bits += 2 * sum(gu) + sum(down)
    # Three packed matrices and their FP16 scale vectors. TP splits width.
    h, local = 5120, 1152
    return bits * h * local // 8 + 40 * 384 * 6 * (h + local)


def _weight_floor(worker, torch):
    try:
        routed = _routed_payload(worker)
    except (AttributeError, KeyError, TypeError):
        return 0
    if not routed:
        return 0
    cfg = worker.vllm_config
    hf = cfg.model_config.hf_config
    h, local = 5120, 1152
    # Count independent dense projections only for this exact target shape.
    # Ignore Engram, caches, optional modules, unverified layouts and scratch.
    dims = ("num_attention_heads", "q_lora_rank", "o_lora_rank", "head_dim", "o_groups")
    if tuple(getattr(hf, key, None) for key in dims) == (64, 1280, 1024, 512, 8):
        shapes = [(h, 1792), (1280, 16384), (4096, 4096), (4096, h)]
        if getattr(hf, "n_shared_experts", None) == 1:
            shapes.extend(((h, 2304), (local, h)))
        tiles = 40 * sum(k * n for k, n in shapes) // 512
        if not getattr(hf, "tie_word_embeddings", True):
            tiles += h * (129280 // 2) // 512
        # The smaller supported format is 272 B/tile. The e23 default is
        # 400 B/tile. The original MXFP8 payload is larger in both cases.
        routed += tiles * (272 if os.environ.get("DSV41_DENSE_MXFP4_SHAPES") else 400)
    if cfg.model_config.dtype is torch.bfloat16 and not getattr(hf, "tie_word_embeddings", True):
        rows = 129280 // 2
        if os.environ.get("DSV41_ASYM_EMBED") == "1":
            rows = (64, 129280 - 64)[worker.rank]
        routed += rows * h * 2
    spec = cfg.speculative_config
    if getattr(spec, "method", None) == "dspark":
        draft = spec.draft_model_config.hf_config
        layers = getattr(draft, "n_mtp_layers", None) or getattr(draft, "num_nextn_predict_layers", None) or 3
        experts = getattr(draft, "dspark_n_routed_experts", 0) or draft.n_routed_experts
        if (layers, experts, draft.hidden_size, draft.moe_intermediate_size) == (3, 128, h, 2304):
            mask = os.environ.get("DSV41_DSPARK_RESIDENT", "0")
            if mask == "0":
                slots = 384
            else:
                words = [int(w, 16) for w in mask.split(":")]
                _require(len(words) == 3 and all(0 < w < 1 << 128 for w in words), "invalid mask")
                slots = sum(w.bit_count() for w in words)
            routed += slots * (h * local * 51 // 32)
    return routed


# The launcher mounts this read-only regular file on the API head only.
# stop.sh writes a permanent nonempty marker before it signals the ranks.
_ADMISSION_FILE = "/run/dsv41-admission"
_admission = None


def _bind_admission():
    global _admission
    try:
        marker = os.stat(_ADMISSION_FILE, follow_symlinks=False)
    except FileNotFoundError:
        # Headless workers have no ASGI admission file.
        return
    _require(stat.S_ISREG(marker.st_mode), "invalid launch admission file")
    _admission = marker.st_dev, marker.st_ino


def _check_cancelled():
    """Check the same stop signals as the existing rank-zero READY path."""
    owner = threading.current_thread()
    stop = getattr(owner, "_stop_requested", None)
    api = getattr(owner, "_dsv41_api_stop", None)
    if (stop is not None and stop.is_set()) or (api is not None and api.is_set()):
        if stop is not None:
            stop.set()
        raise RuntimeError("cancelled")
    if _admission is not None:
        marker = os.stat(_ADMISSION_FILE, follow_symlinks=False)
        _require((marker.st_dev, marker.st_ino) == _admission and marker.st_size == 0,
                 "launch draining or admission file changed")


def install() -> str:
    early = bool(enabled())
    paced = os.environ.get(ENV_PACED_ZERO, "0").strip() == "1"
    pin = os.environ.get("KV_CACHE_MEMORY")
    if not early and not paced and pin is None:
        return "off"
    import torch
    from vllm.v1.worker import gpu_worker

    Worker = gpu_worker.Worker
    if getattr(Worker.load_model, "_dsv41_kv_handoff", False):
        return "already installed"
    _bind_admission()
    load = Worker.load_model
    initialize = Worker.initialize_from_config

    @wraps(load)
    def load_model(self, *args, **kwargs):
        _check_cancelled()
        if getattr(self, _ATTR, None) is _STOCK:
            result = load(self, *args, **kwargs)
            _check_cancelled()
            return result

        def prepare():
            _require(not hasattr(self, _ATTR), "duplicate or failed worker load")
            _require(os.environ.get("KV_CACHE_MEMORY") == pin, "KV pin changed")
            binding = _binding(self, torch)
            if binding is None:
                # A connector, sleep mode or custom runner owns the allocation.
                # No early storage. Check its complete plan at initialization.
                _budget(self, "stock-load")
                return _STOCK
            pre = enabled()
            _require(bool(pre) == early, "preallocation mode changed")
            if pre and pin is not None:
                _check_reservation(self, pre, int(pin))
            weights = _weight_floor(self, torch)
            if pre and not weights:
                raise RuntimeError("KV handoff: cannot verify resident weights for early KV. "
                                   "Set DSV41_KV_PREALLOC_BYTES=0 to check the actual plan at allocation.")
            _budget(self, "before-load", weights=weights, backing=pre)
            return SimpleNamespace(binding=binding, pre=pre, device=self.device, pin=pin,
                                   weights=weights, paced=paced, buf=None)

        slot = prepare()
        setattr(self, _ATTR, _SPENT)

        def reserve():
            if slot is _STOCK:
                print(f"{LOG_DISABLED} unsupported worker, checking stock plan at initialization", flush=True)
                return
            if slot.pre:
                # Re-read just before taking physical storage.
                _budget(self, "reserve", weights=slot.weights, backing=slot.pre)
                slot.stream = torch.cuda.current_stream(self.device)
                _check_cancelled()
                slot.buf = torch.zeros(slot.pre, dtype=torch.int8, device=self.device)
                _check_cancelled()
                print(f"{LOG_ARMED} ({slot.pre} B at {self.device})", flush=True)
            _budget(self, "before-weights", weights=slot.weights)

        try:
            _check_cancelled()
            reserve()
            _check_cancelled()
            result = load(self, *args, **kwargs)
            _check_cancelled()
        except BaseException:
            if slot is not _STOCK:
                slot.buf = None
            raise
        setattr(self, _ATTR, slot)
        return result

    @wraps(initialize)
    def initialize_from_config(self, kv_cache_config, *args, **kwargs):
        slot = getattr(self, _ATTR, None)
        if slot is _STOCK:
            _check_cancelled()
            size = _plan_size(kv_cache_config)
            _require(os.environ.get("KV_CACHE_MEMORY") == pin, "KV pin changed")
            if pin is not None:
                _check_reservation(self, size, int(pin))
            _budget(self, "stock-plan", backing=size)
            setattr(self, _ATTR, _SPENT)
            result = initialize(self, kv_cache_config, *args, **kwargs)
            _budget(self, "stock-complete")
            setattr(self, _ATTR, _STOCK)
            return result
        _require(slot is not None and slot is not _SPENT, "missing or spent reservation")
        setattr(self, _ATTR, _SPENT)
        try:
            _check_cancelled()
            size = _plan_size(kv_cache_config)
            _budget(self, "worker-plan", backing=0 if slot.pre else size)
            result = _initialize(self, slot, kv_cache_config,
                                 lambda: initialize(self, kv_cache_config, *args, **kwargs), torch)
            _budget(self, "before-compile")
            return result
        finally:
            slot.buf = None

    load_model._dsv41_kv_handoff = True
    Worker.load_model = load_model
    Worker.initialize_from_config = initialize_from_config
    return "armed" if early else ("paced-zero armed" if paced else "direct KV guard armed")
