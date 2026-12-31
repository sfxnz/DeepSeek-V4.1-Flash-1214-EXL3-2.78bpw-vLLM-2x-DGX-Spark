# SPDX-License-Identifier: MIT
"""Checked dense and sparse v4.1 index order for SM120 V2. Instance hooks only."""
import functools
import inspect

import torch
import triton
import triton.language as tl


_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
_ARMED = "dsv41: ordered index49 armed sources=8 k=512 ratios=1,2 scratch=pass"
_CAPTURE = "dsv41: ordered index49 capture sources=8"
_DISABLED = "dsv41: ordered index49 DISABLED"
_BYPASS = "dsv41: ordered index49 BYPASS"


@triton.jit(
    do_not_specialize=["nreq"],
    do_not_specialize_on_alignment=["pos", "valid", "masked", "req", "seq", "qsl", "slots"],
)
def _order(ids, pos, valid, masked, req, seq, qsl, slots, nreq, report,
           RATIO: tl.constexpr, TRACE: tl.constexpr):
    # TRACE is for startup scratch and synthetic tests. It is false for the model.
    row = tl.program_id(0)
    if (tl.load(valid + row) == 0) | (tl.load(slots + row) < 0):
        if TRACE:
            tl.store(report + row, 0)
        return
    if tl.load(masked + row) != 0:
        if TRACE:
            tl.store(report + row, 1)
        return
    p = tl.load(pos + row)
    if p < 0:
        if TRACE:
            tl.store(report + row, 2)
        return
    # Empty compressed prefix. Form p+1 only after proving p < int32 seq length.
    if p < RATIO - 1:
        if TRACE:
            tl.store(report + row, 3)
        return
    # Metadata is GPU resident. Bound the one indirect request read before use.
    owner = tl.load(req + row)
    if (owner < 0) | (owner >= nreq):
        if TRACE:
            tl.store(report + row, 2)
        return
    lo = tl.load(qsl + owner).to(tl.int64)
    hi = tl.load(qsl + owner + 1).to(tl.int64)
    length = tl.load(seq + owner).to(tl.int64)
    if ((lo < 0) | (lo > row) | (row >= hi) | (hi > tl.num_programs(0))
            | (length < hi - lo) | (length - hi + row != p)):
        if TRACE:
            tl.store(report + row, 2)
        return
    n = ((p + 1) // RATIO).to(tl.int32)
    j = tl.arange(0, 512)
    base = ids + row.to(tl.int64) * 512
    src = tl.load(base + j)
    if n > 512:
        # Sort the existing signed IDs in one CTA. A lane number supplies the
        # only indirect read. Even malformed IDs never form a memory address.
        ordered = tl.sort(src)
        prior = tl.gather(ordered, (j - 1) & 511, axis=0)
        bad_wide = (ordered < 0) | (ordered >= n) | ((j != 0) & (prior >= ordered))
        # Encode validation and change detection in one bounded reduction.
        # At most 512 valid lanes can differ. Any one error contributes 1024.
        change = (src != ordered).to(tl.int32)
        flags = tl.sum(tl.where(bad_wide, 1024, change), 0)
        if flags >= 1024:
            if TRACE:
                tl.store(report + row, 4)
            return
        if flags == 0:
            if TRACE:
                tl.store(report + row, 5)
            return
        tl.store(base + j, ordered)
        if TRACE:
            tl.store(report + row, 6)
        return
    active = j < n
    # Skip histogram and stores when eager short-context fill is already ordered.
    differs = tl.sum((src != tl.where(active, j, -1)).to(tl.int32), 0)
    if differs == 0:
        if TRACE:
            tl.store(report + row, 5)
        return
    safe = active & (src >= 0) & (src < n)
    # Redirect every non-member to a safe bin. Independently check its raw value.
    counts = tl.histogram(tl.where(safe, src, 0), 512)
    want = active.to(tl.int32) + tl.where(j == 0, 512 - n, 0)
    bad = ((counts != want) | (active & (safe == 0)) | ((j >= n) & (src != -1)))
    if tl.sum(bad.to(tl.int32), 0) != 0:
        if TRACE:
            tl.store(report + row, 4)
        return
    tl.store(base + j, j, mask=active)
    if TRACE:
        tl.store(report + row, 6)


def _launch(rows, tensors, nreq, ratio, report=None):
    _order[(rows,)](*tensors, nreq, report, ratio, report is not None, num_warps=4)


def _sample(ratio):
    """Synthetic rows. Targets follow from the construction, independent of histogram math."""
    cases = []
    def put(p, status, kind=""):
        visible = (p + 1) // ratio
        n = max(0, min(512, visible))
        logical = (list(range(n)) if visible <= 512 else
                   [i * (visible - 1) // 511 for i in range(512)])
        row = logical[::-1] + [-1] * (512 - n)
        if status == 5:
            row[:n] = logical
        if kind == "hole":
            row[2] = -1
        if kind == "dup":
            row[3] = row[2]
        if kind == "moments":
            row[:8] = [0, 0, 3, 3, 5, 5, 6, 6]
        if kind == "future":
            row[0] = visible
        if kind == "tail":
            row[-1] = 0
        if kind == "negative":
            row[-1] = -2
        if kind == "extreme":
            row[1:3] = [-2147483648, 2147483647]
        if kind == "far-dup":
            row[-1] = row[0]
        if kind == "high-hole":
            row[256] = -1
        out = logical + [-1] * (512 - n) if status == 6 else row[:]
        cases.append((row, p, status, kind, out))

    for n in (2, 7, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512):
        put(n * ratio - 1, 6)
    put(513 * ratio - 2, 6)
    put(513 * ratio - 1, 6)
    put(499999, 6)
    put(2147483646, 6)
    put(4096 * ratio - 1, 5)
    for name in ("far-dup", "high-hole", "future", "extreme"):
        put(60000 * ratio - 1, 4, name)
    put(4096 * ratio - 1, 1, "mask")
    put(4096 * ratio - 1, 0, "slot")
    put(0, 5 if ratio == 1 else 3)
    put(ratio - 1, 5)
    put(512 * ratio - 1, 5)
    put(-1, 2)
    for name in ("hole", "dup", "moments", "future", "tail", "negative", "extreme"):
        put(8 * ratio - 1, 4, name)
    for name, status in (("pad", 0), ("slot", 0), ("mask", 1), ("req", 2), ("position", 2)):
        put(32 * ratio - 1, status, name)
    rows, pos, status, kinds, expected = map(list, zip(*cases))
    total = len(rows)
    data = (
        rows, pos, [k != "pad" for k in kinds], [k == "mask" for k in kinds],
        [total if k == "req" else i for i, k in enumerate(kinds)],
        [p + (2 if k == "position" else 1) for p, k in zip(pos, kinds)],
        list(range(total + 1)), [-1 if k == "slot" else 64 + p % 64 for k, p in zip(kinds, pos)],
    )
    return data, expected, status


def _device(data, device):
    types = (torch.int32, torch.int64, torch.bool, torch.bool, torch.int32,
             torch.int32, torch.int32, torch.int64)
    return tuple(torch.tensor(x, device=device, dtype=t) for x, t in zip(data, types, strict=True))


def _scratch(device):
    # No model buffers. Warm every specialization before installing any hooks.
    for ratio in (1, 2):
        data, expected, status = _sample(ratio)
        rows = len(status)
        tensors = _device(data, device)
        report = torch.full((rows,), -1, dtype=torch.int32, device=device)
        plain = (tensors[0].clone(), *tensors[1:])
        _launch(rows, tensors, rows, ratio, report)
        _launch(rows, plain, rows, ratio)
        if report.tolist() != status or tensors[0].tolist() != expected or plain[0].tolist() != expected:
            return False
    return True


def _require(condition):
    if not condition:
        raise ValueError("ordered index49 contract")


def _layout(sm, q, pos, ids, masked):
    """Validate only host-visible geometry. No device value, including request length, is read."""
    rows = sm.num_decode_tokens + sm.num_prefill_tokens
    nreq = sm.num_decodes + sm.num_prefills
    _require(type(rows) is int and type(nreq) is int and sm.block_size == 64)
    _require(0 < rows <= ids.shape[0] and rows <= q.shape[0] and nreq > 0)
    tensors = (ids, pos, sm.is_valid_token, masked, sm.token_to_req_indices,
               sm.seq_lens, sm.query_start_loc, sm.slot_mapping)
    types = (torch.int64, torch.bool, torch.bool, torch.int32,
             torch.int32, torch.int32, torch.int64)
    minimum = (rows, rows, rows, rows, nreq, nreq + 1, rows)
    for value, dtype, count in zip(tensors[1:], types, minimum, strict=True):
        _require(value.dtype == dtype and value.device == ids.device and value.ndim == 1
                 and value.shape[0] >= count and value.is_contiguous())
    return rows, tensors, nreq


class _Order:
    def __init__(self, get_context, ids, masked):
        self.context = get_context
        self.ids = ids
        self.masked = masked
        self.pending = set(_SOURCES)
        self.bypass = False

    def wrap(self, layer):
        previous = layer.forward_mqa
        ratio = layer.compress_ratio
        prefix = layer.swa_cache_layer.prefix
        i = layer.layer_id

        @functools.wraps(previous)
        def forward_mqa(q, kv, positions, output):
            meta = self.context().attn_metadata
            # The empty workspace reservation has no attention rows.
            if meta is not None:
                try:
                    _require(isinstance(meta, dict) and layer.topk_indices_buffer is self.ids)
                    rows, tensors, nreq = _layout(meta[prefix], q, positions, self.ids, self.masked)
                except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                    if not self.bypass:
                        self.bypass = True
                        print(_BYPASS, flush=True)
                else:
                    # No exception fallback once a device launch has been attempted.
                    _launch(rows, tensors, nreq, ratio)
                    if self.pending and i in self.pending and torch.cuda.is_current_stream_capturing():
                        self.pending.remove(i)
                        if not self.pending:
                            print(_CAPTURE, flush=True)
            return previous(q, kv, positions, output)

        return forward_mqa


def _targets(runner, state, cls):
    par = runner.parallel_config
    _require(par.tensor_parallel_size == 2 and par.pipeline_parallel_size == 1
             and par.data_parallel_size == 1 and not par.enable_expert_parallel
             and getattr(par, "prefill_context_parallel_size", 1) == 1
             and getattr(par, "decode_context_parallel_size", 1) == 1
             and not getattr(par, "use_ubatching", False))
    target = {}
    for layer in runner.model.modules():
        if isinstance(layer, cls) and layer.layer_id < 40:
            _require(type(layer) is cls and layer.layer_id not in target)
            target[layer.layer_id] = layer
    _require(set(target) == set(range(40)))
    ids = target[2].topk_indices_buffer
    masked = state.masked
    _require(ids.is_cuda and ids.is_contiguous() and ids.dtype == torch.int32
             and ids.shape == (runner.max_num_tokens, 512) and ids.data_ptr() % 16 == 0)
    _require(masked.device == ids.device and masked.dtype == torch.bool
             and masked.shape == (runner.max_num_tokens,) and masked.is_contiguous())
    _require(tuple(inspect.signature(cls.forward_mqa).parameters) ==
             ("self", "q", "kv", "positions", "output"))
    sources = []
    source = None
    for i in range(40):
        layer = target[i]
        ratio = 0 if i < 2 else (2 if i < 20 else 1)
        if i in _SOURCES:
            source = i
        _require(layer.compress_ratio == ratio and layer.index_source_layer_id == source
                 and bool(layer.is_index_source) == (i in _SOURCES)
                 and (layer.indexer is not None) == (i in _SOURCES))
        if ratio:
            _require(layer.topk_indices_buffer is ids)
        if i in _SOURCES:
            indexer = layer.indexer
            _require(indexer.topk_tokens == 512 and indexer.compress_ratio == ratio
                     and indexer.topk_indices_buffer is ids and indexer.indexer_op.topk_indices_buffer is ids)
            _require("forward_mqa" not in vars(layer) and layer.forward_mqa.__func__ is cls.forward_mqa
                     and isinstance(layer.swa_cache_layer.prefix, str) and layer.window_size == 128)
            sources.append(layer)
    return sources, ids, masked


def arm(runner, state):
    """Validate all target layers before exercising scratch or binding the first instance."""
    try:
        from vllm.forward_context import get_forward_context
        from vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse import DeepseekV4FlashInferSM120Attention
        _require(triton.__version__ == "3.7.1" and callable(tl.histogram)
                 and callable(tl.sort) and callable(tl.gather))
        _require(not torch.cuda.is_current_stream_capturing())
        layers, ids, masked = _targets(runner, state, DeepseekV4FlashInferSM120Attention)
        order = _Order(get_forward_context, ids, masked)
        hooks = [(layer, order.wrap(layer)) for layer in layers]
    except (ImportError, AttributeError, IndexError, KeyError, TypeError, ValueError):
        print(_DISABLED + " api", flush=True)
        return False

    if not _scratch(ids.device):
        print(_DISABLED + " scratch", flush=True)
        return False
    bound = []
    try:
        for layer, fn in hooks:
            layer.forward_mqa = fn
            bound.append(layer)
            _require(layer.forward_mqa is fn)
    except (AttributeError, TypeError, ValueError):
        for layer in reversed(bound):
            del layer.forward_mqa
        print(_DISABLED + " bind", flush=True)
        return False
    print(_ARMED, flush=True)
    return True
