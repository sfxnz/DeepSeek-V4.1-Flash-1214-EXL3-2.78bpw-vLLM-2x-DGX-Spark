#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1214 pooled KV capacity model (CPU only, no vLLM import).

Reproduces the installed vLLM planner on this recipe's 43-layer topology:
- 43 sliding-window MLA caches (one per layer, window 128, block 64)
- 3 ratio-2 compressed-KV caches (layers 2, 8, 14; manager block 128 so the
  FlashInfer extra page stays 64 tokens)
- 1 ratio-1 compressed-KV cache (layer 20; block 64)
- 3 compressor rings (layers 2, 8, 14; one 32,768-byte page each)
- 4 indexer K caches (layers 2, 8, 14, 20; 132 bytes/token, sharing the
  compressed-KV source page)

Each compressed-KV source packs one MLA cache plus its indexer K cache. The
planner shares one pool block width across all groups (50 at the default
context). The reported token capacity is:

  tokens = int((KV_CACHE_MEMORY // bytes_per_block) / pages_per_request
               * max_model_len)

where pages_per_request is the sum over all groups of the pages one
max-length request draws. Validated against the installed vLLM planner in
e23-1214: 2,278,965 tokens at 6.0 GiB and 2,468,866 at 6.5 GiB.
Admission also reserves the null block that BlockPool holds permanently.

Record widths:
- v4_584: 584 B/token V4 record (448 FP8 NoPE + 128 B BF16 RoPE + 8 B footer
  scales), 576 B page alignment. This is what e23-1214 uses today.
- fp8_dsv41: 528 B/token V4.1 record (512 FP8 dims including RoPE + 16 UE8M0
  scales), 512 B page alignment. Needs FlashInfer >= 0.7.1 (PR #5197) and the
  vLLM PR #59846 backport; not present in e23-1214 (FlashInfer 0.6.18).
- nvfp4_ds_mla: 528 B V4.1 sliding-window records plus 288 B/token NVFP4
  compressed-cache records (256 B data + 32 B E4M3 scales); lossy, same
  backport. 384 B is Dsv4Nvfp4Layout (the SM100 DSv4 NVFP4 record), NOT the
  DSv4.1 compressed record.

Env/flag inputs that move the planner:
- MAX_NUM_BATCHED_TOKENS: max_in_flight_tokens = 2 * max_num_batched_tokens
  with async scheduling (1 batch without), and the 43 SWA groups reserve
  window-1 + max_in_flight_tokens per request.
- PREFIX_CACHE_RETENTION_INTERVAL: NOT a planner input. It changes SWA
  checkpoint retention and prefix-hit granularity at runtime, not the pool
  bytes or the boot-log token count.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from typing import Iterable

GIB = 1 << 30
# Reproduce the 6 GiB reference measurement by default. Launch preflight supplies
# the actual pool, context, scheduler and prefill batch selected in run.sh.
DEFAULT_KV_CACHE_MEMORY = 6442450944
MAX_MODEL_LEN = 500000
MAX_NUM_BATCHED_TOKENS = 8192
ASYNC_SCHEDULING = True

# Model topology from sfxnz/DeepSeek-V4.1-Flash-1214-EXL3 config.json.
SWA_LAYERS = 43
SLIDING_WINDOW = 128
SWA_BLOCK_SIZE = 64
KV_SOURCE_LAYERS = ((2, 2), (8, 2), (14, 2), (20, 1))
RATIO2_MANAGER_BLOCK = 128  # sm120_page.manager_block_for_flashinfer_extra
RATIO1_MANAGER_BLOCK = 64
COMPRESSOR_RING_LAYERS = (2, 8, 14)
COMPRESSOR_RING_ROWS = 8
COMPRESSOR_RING_PAGE_BYTES = COMPRESSOR_RING_ROWS * 1024 * 4  # float32 [kv+score] rows
INDEXER_ROW_BYTES = 132  # 128 FP8 + 4 FP32 scale bytes, indexer_kv_dtype=fp8


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def align_up(value: int, alignment: int) -> int:
    return cdiv(value, alignment) * alignment


@dataclass(frozen=True)
class RecordModel:
    name: str
    swa_bytes_per_token: int
    compressed_bytes_per_token: int
    page_alignment: int
    indexer_alignment: int
    available: bool
    note: str


RECORD_MODELS: dict[str, RecordModel] = {
    "v4_584": RecordModel(
        name="v4_584",
        swa_bytes_per_token=584,
        compressed_bytes_per_token=584,
        page_alignment=576,
        indexer_alignment=576,
        available=True,
        note="Current e23-1214: V4 record (FlashInfer 0.6.18 hardcodes 584 B/token).",
    ),
    "fp8_dsv41": RecordModel(
        name="fp8_dsv41",
        swa_bytes_per_token=528,
        compressed_bytes_per_token=528,
        page_alignment=512,
        indexer_alignment=512,
        available=False,
        note=(
            "V4.1 record (512 FP8 + 16 UE8M0 scales). Lossless at parity GSM8K in "
            "vLLM PR #59846; needs FlashInfer >= 0.7.1 and the vLLM backport, plus "
            "528 B writers for SWA/compressor/decoder replay."
        ),
    ),
    "nvfp4_ds_mla": RecordModel(
        name="nvfp4_ds_mla",
        swa_bytes_per_token=528,
        compressed_bytes_per_token=288,
        page_alignment=512,
        indexer_alignment=512,
        available=False,
        note=(
            "V4.1 528 B sliding window + 288 B NVFP4 compressed cache "
            "(fp8_dsv41_fp4_ca). Lossy quality trade (upstream GSM8K 0.948 vs "
            "0.951; HeNryous KV-KLD 0.028). Same backport."
        ),
    ),
}
DEFAULT_MODEL = "v4_584"


@dataclass(frozen=True)
class PlannerParams:
    max_model_len: int = MAX_MODEL_LEN
    max_num_batched_tokens: int = MAX_NUM_BATCHED_TOKENS
    async_scheduling: bool = ASYNC_SCHEDULING
    max_concurrent_batches_override: int | None = None

    @property
    def max_concurrent_batches(self) -> int:
        if self.max_concurrent_batches_override is not None:
            return int(self.max_concurrent_batches_override)
        # VllmConfig.max_concurrent_batches: PP=1, async scheduling needs 2.
        return 2 if self.async_scheduling else 1

    @property
    def max_in_flight_tokens(self) -> int:
        return self.max_concurrent_batches * self.max_num_batched_tokens


@dataclass(frozen=True)
class Group:
    kind: str
    layers: int
    page_bytes: int
    pages_per_request: int


@dataclass(frozen=True)
class CapacityPlan:
    record: str
    params: PlannerParams
    groups: tuple[Group, ...]
    bytes_per_block: int
    pages_per_request: int
    bytes_per_token: float
    tokens_per_gib: int
    memory_bytes: int
    tokens: int
    max_concurrency: float

    @property
    def minimum_memory_bytes(self) -> int:
        """Per-rank pool for one full request including vLLM's reserved null block."""
        return self.bytes_per_block * (self.pages_per_request + 1)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["record_model"] = asdict(RECORD_MODELS[self.record])
        d["minimum_memory_bytes"] = self.minimum_memory_bytes
        return d


def swa_pages_per_group(params: PlannerParams) -> int:
    tokens = min(
        SLIDING_WINDOW - 1 + params.max_in_flight_tokens,
        params.max_model_len,
    )
    return cdiv(tokens, SWA_BLOCK_SIZE) + 1


def _pack_groups(units: list[Group]) -> tuple[Group, ...]:
    """Search the repeat counts in docker/patch/kv_packed_groups.py (vLLM PR #60996).

    All four buckets are balanced on this topology. A short context or a large
    prefill can favor several layers per group instead of one. The planner
    prices each split before reserving the null block and favors more repeats
    on a tie.
    """
    counts = Counter(units)
    ring = next(group for group in counts if group.kind == "compressor_ring")

    def split(repeats: int):
        sizes = {group: cdiv(n, repeats) for group, n in counts.items()}
        width = max(
            group.page_bytes * (1 if group == ring else cdiv(n, sizes[group]))
            for group, n in counts.items()
        )
        # A compressor group cannot widen a block already sized for attention.
        sizes[ring] = max(sizes[ring], cdiv(counts[ring], width // ring.page_bytes))
        pages = sum(n * group.pages_per_request for group, n in sizes.items())
        return width * pages, -repeats, sizes

    _, _, sizes = min(split(r) for r in range(1, max(counts.values()) + 1))
    groups = []
    for group, count in counts.items():
        for slot in range(sizes[group]):
            repeats = cdiv(count - slot, sizes[group])
            groups.append(replace(group, layers=group.layers * repeats, page_bytes=group.page_bytes * repeats))
    return tuple(groups)


def build_groups(record: RecordModel, params: PlannerParams) -> tuple[Group, ...]:
    groups: list[Group] = []
    swa_page = align_up(SWA_BLOCK_SIZE * record.swa_bytes_per_token, record.page_alignment)
    swa_pages = swa_pages_per_group(params)
    groups.extend(Group("swa", 1, swa_page, swa_pages) for _ in range(SWA_LAYERS))
    for _layer, ratio in KV_SOURCE_LAYERS:
        block = RATIO2_MANAGER_BLOCK if ratio == 2 else RATIO1_MANAGER_BLOCK
        states = block // ratio
        mla_page = align_up(states * record.compressed_bytes_per_token, record.page_alignment)
        idx_page = align_up(states * INDEXER_ROW_BYTES, record.indexer_alignment)
        groups.append(
            Group(
                kind=f"ratio{ratio}_mla_indexer",
                layers=2,
                page_bytes=mla_page + idx_page,
                pages_per_request=cdiv(params.max_model_len, block),
            )
        )
    groups.extend(
        Group("compressor_ring", 1, COMPRESSOR_RING_PAGE_BYTES, 1)
        for _ in COMPRESSOR_RING_LAYERS
    )
    return _pack_groups(groups)


def tokens_for_memory(
    memory_bytes: int,
    bytes_per_block: int,
    pages_per_request: int,
    max_model_len: int = MAX_MODEL_LEN,
) -> int:
    """Mirror vLLM get_kv_cache_config_from_groups + get_kv_cache_capacity."""
    if memory_bytes <= 0:
        return 0
    num_blocks = memory_bytes // bytes_per_block
    max_concurrency = num_blocks / pages_per_request
    return int(max_concurrency * max_model_len)


def plan_capacity(
    record: RecordModel | str = DEFAULT_MODEL,
    params: PlannerParams | None = None,
    memory_bytes: int = DEFAULT_KV_CACHE_MEMORY,
) -> CapacityPlan:
    if isinstance(record, str):
        record = RECORD_MODELS[record]
    params = params or PlannerParams()
    groups = build_groups(record, params)
    bytes_per_block = max(g.page_bytes for g in groups)
    pages_per_request = sum(g.pages_per_request for g in groups)
    bytes_per_token = bytes_per_block * pages_per_request / params.max_model_len
    num_blocks = memory_bytes // bytes_per_block
    max_concurrency = num_blocks / pages_per_request
    tokens = int(max_concurrency * params.max_model_len)
    tokens_per_gib = tokens_for_memory(
        GIB, bytes_per_block, pages_per_request, params.max_model_len
    )
    return CapacityPlan(
        record=record.name,
        params=params,
        groups=groups,
        bytes_per_block=bytes_per_block,
        pages_per_request=pages_per_request,
        bytes_per_token=bytes_per_token,
        tokens_per_gib=tokens_per_gib,
        memory_bytes=memory_bytes,
        tokens=tokens,
        max_concurrency=max_concurrency,
    )


def parse_memory(text: str) -> int:
    """Accept exact bytes or a GiB suffix ('6', '6.0', '6GiB', '6442450944')."""
    raw = str(text).strip().lower()
    scale = GIB
    for suffix in ("gib", "gb", "g"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)].strip()
            break
    else:
        if raw.isdigit() and len(raw) > 8:
            return int(raw)
    return int(math.floor(float(raw) * scale))


def sweep(records: Iterable[str], params_list: Iterable[PlannerParams], memories: Iterable[int]):
    rows = []
    for record in records:
        for params in params_list:
            for memory in memories:
                plan = plan_capacity(record, params, memory)
                rows.append(plan)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--model",
        default="all",
        help=f"record model: all or one of {', '.join(RECORD_MODELS)}",
    )
    ap.add_argument(
        "--kv-cache-memory",
        nargs="+",
        default=["6.0"],
        help="pool size(s) in GiB (accepts 6, 6.0, 6GiB) or bytes (Integer > 8 digits)",
    )
    ap.add_argument("--max-num-batched-tokens", type=int, default=MAX_NUM_BATCHED_TOKENS)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    ap.add_argument(
        "--no-async-scheduling",
        action="store_true",
        help="model max_concurrent_batches=1 (ASYNC_SCHEDULING=0)",
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    record_names = list(RECORD_MODELS) if args.model == "all" else [args.model]
    for name in record_names:
        if name not in RECORD_MODELS:
            ap.error(f"unknown model {name!r}; choose from {list(RECORD_MODELS)}")
    params = PlannerParams(
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        async_scheduling=not args.no_async_scheduling,
    )
    memories = [parse_memory(m) for m in args.kv_cache_memory]
    plans = sweep(record_names, [params], memories)
    if args.json:
        print(json.dumps([p.as_dict() for p in plans], indent=2))
        return 0

    print(
        f"planner: max_num_batched_tokens={params.max_num_batched_tokens} "
        f"max_in_flight_tokens={params.max_in_flight_tokens} "
        f"max_model_len={params.max_model_len} "
        f"max_concurrent_batches={params.max_concurrent_batches}"
    )
    for p in plans:
        print(
            f"{p.record:13s} mem={p.memory_bytes / GIB:6.2f} GiB "
            f"groups={len(p.groups)} block={p.bytes_per_block} "
            f"pages/req={p.pages_per_request} B/tok={p.bytes_per_token:.2f} "
            f"tok/GiB={p.tokens_per_gib} tokens={p.tokens} "
            f"conc@500K={p.max_concurrency:.3f}x"
        )
    print("\nGroup composition (base params):")
    base = plan_capacity(record_names[0], params, memories[0])
    counts: dict[tuple[str, int, int], int] = {}
    for g in base.groups:
        key = (g.kind, g.page_bytes, g.pages_per_request)
        counts[key] = counts.get(key, 0) + 1
    for (kind, page, pages), count in sorted(counts.items()):
        print(f"  {count:2d} x {kind} page={page} pages/request={pages}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
