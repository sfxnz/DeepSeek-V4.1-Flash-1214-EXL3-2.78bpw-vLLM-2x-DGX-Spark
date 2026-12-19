# KV Capacity and UMA Audit (DSV41-1214, e23-1214)

Date: 2026-12-19
Scope: task-4, KV-cache and UMA investigation. All evidence here was collected
CPU-only from the built image, the cached pack, the worktree code, and recorded
1214 boot logs. No GPU job, model server, or benchmark was started by this task.

## 1. Bottom line

- The e23-1214 image (`sha256:484fd1cf7bd7c22b3acfe6f661e17cd03c2bc8996c95aebb870323bfa167c2ae`)
  has **FlashInfer 0.6.18** and **vLLM 0.1.dev20904+g179dd0fa9** (also true for
  `dsv41-quant174:latest`). It does **not** contain the native compact DSV41
  records. `fp8_dsv41`, `fp8_dsv41_fp4_ca`, `nvfp4_ds_mla` on SM12, and the
  FlashInfer `kv_cache_format` argument are absent. The current FP8 KV format is
  the 584 B V4 record (`fp8_ds_mla`), not the 528 B V4.1 record.
- 64-page sparse-MLA/indexer alignment is **already active** in this image via
  `docker/patch/sm120_page.py` (SWA 32 to 64, ratio-2 manager 64 to 128, sparse
  and indexer kernel blocks `(64, 128)`, `BLOCK_SIZE=64`). There is no remaining
  "64-page" capacity win to port from upstream PRs #60762/#65356.
- Exact current pooled KV math (validated against the installed vLLM planner):
  **50 groups, 46,080 B blocks, 30,674 pages/request, 2,826.92 B/token,
  379,816 tokens/GiB**, so `KV_CACHE_MEMORY=6442450944` (6.0 GiB) gives
  **2,278,965 tokens**, matching the boot log. The 6.5 GiB pool gives
  **2,468,866 tokens**, matching the rejected soak.
- The only lossless capacity increase available **without an image change** is
  `MAX_NUM_BATCHED_TOKENS=4096`, which shrinks the 43 SWA groups' in-flight
  reservation: **2,777,314 tokens at 6.0 GiB (+21.87%)**. At 2048 it is
  **3,118,253 (+36.83%)**. Decode batches (<= 24 rows) are unaffected, but this
  is a prefill-chunk tradeoff and needs a GPU A/B (1017 evidence: 2048 cost
  -28% prefill at 16K; 8192 was the measured local optimum).
- Native compact-record upside if the required backport were done:
  - `fp8_dsv41` (528 B V4.1 record, 512 B page alignment): **2,471,164 tokens at
    6.0 GiB (+8.43%)**, 2,607.04 B/token, 411,847 tokens/GiB. Low quality risk
    (native MXFP8 record; upstream GSM8K parity), but not bit-identical to the
    V4 record because all 512 dims including RoPE are FP8 with 16 UE8M0 scales.
  - `nvfp4_ds_mla` (528 B SWA + **288 B** NVFP4 compressed cache): **3,107,680
    tokens at 6.0 GiB (+36.36%)**, 2,073.07 B/token, 517,946 tokens/GiB. Lossy;
    see Section 4. The 384 B figure in SCOUT_R3 is the SM100 DSv4 NVFP4 record
    (`Dsv4Nvfp4Layout`), not the DSv4.1 compressed record (`Dsv41Fp4Layout`).
- UMA: Vision+Aligner (0.90385 GiB/rank) is resident on both ranks today because
  `DSV41_VISION_RANK0_ONLY=0` disables the vision patch and `lazy_enabled()`
  requires rank0-only, so `DSV41_VISION_LAZY_LOAD=1` is a no-op. The 1214 pack
  also spreads vision weights over mixed shards (only model-00001 is pure), so
  the old lazy shard resolver loaded ~141 MiB of the 925.55 MiB and produced
  gibberish. This branch fixes the shard scan and adds a stock-quality
  lazy-both path. This reclaims ~0.904 GiB/rank at boot. With that reclaim,
  6.5 to 7.0 GiB is the plausible next KV target; 8.0 GiB (+2.0 GiB/rank over
  today's 6.0 GiB) is not safely reachable from the identified reclaim items.

## 2. Image evidence

Direct CPU-only inspection of `dsv41-flash-exl3-sm121:e23-1214`:

- `flashinfer-python 0.6.18`, `vllm 0.1.dev20904+g179dd0fa9` (image created
  2026-12-15T12:02:55Z). `ECOSYSTEM_RECON.md` item 3 states "our image's
  FlashInfer 0.7.4"; that is contradicted by `importlib.metadata` in both
  `dsv41-flash-exl3-sm121:e23-1214` and `dsv41-quant174:latest`, which both
  report 0.6.18.
- vLLM `vllm/models/deepseek_v4_1/nvidia/model.py` selects
  `DeepseekV4FlashInferSM120Attention` on capability major 12. That class uses
  `DeepseekV4FlashInferMLASparseBackend` (`FLASHINFER_MLA_SPARSE_DSV41`) and
  `use_fp8_ds_mla_layout = True`.
- `DeepseekV4FlashInferMLASparseBackend.supported_kv_cache_dtypes` lists
  `auto`, `bfloat16`, `fp8`, `fp8_e4m3`, `fp8_ds_mla`. Its
  `supports_combination` for major 12 accepts only `fp8`, `fp8_e4m3`,
  `fp8_ds_mla` and calls `has_flashinfer_sparse_mla_sm120()`. `nvfp4_ds_mla` is
  not accepted. The generic SM100 `nvfp4_ds_mla` path in
  `vllm/v1/attention/backends/mla/flashmla_sparse.py` explicitly rejects
  `major != 10`.
- `_resolve_dsv4_kv_cache_dtype(use_fp8_ds_mla_layout=True, "fp8", ...)` maps
  `--kv-cache-dtype fp8` to `fp8_ds_mla` and returns `torch.uint8`.
- `DeepseekV4SWACache.get_kv_cache_spec` hardcodes
  `state_content_bytes=584` and `alignment=576` for `fp8_ds_mla`;
  `DeepseekV4Attention.get_kv_cache_spec` and
  `DeepseekV4IndexerCache.get_kv_cache_spec` match. There is no `kv_mxfp8`
  record-width switch in this vLLM tree.
- FlashInfer `flashinfer/mla/_sparse_mla_sm120.py` hardcodes `_BPT_DSV4 = 584`
  and `_DECODE_DSV4_PAGE_BLOCK_SIZE = 64`; `_bytes_per_token_for_model_type`
  only knows 656 B DSV3_2/GLM_NSA and 584 B DSV4. It has no DSV4_1 model type
  and no 528/288 record. `flashinfer.decode.trtllm_batch_decode_sparse_mla_dsv4`
  has no `kv_cache_format` parameter; its accepted `backend` values are
  `auto`, `trtllm-gen`, `cute-dsl`, `sparse`.
- Upstream state, from GitHub API and raw files on 2026-12-19:
  - `flashinfer-ai/flashinfer#5197` is **merged** (merge commit
    `eb5f05be1f8e3ef8aa017a66dcbd5d80119b1095`, 2026-09-18). It adds DSV4_1
    formats and `Dsv41Fp8Layout` (528 B) and `Dsv41Fp4Layout` (288 B).
  - `vllm-project/vllm#59846` is **open** (head
    `d91684f122f2e904bad9006664592485a3833b78`, created 2026-10-03) and says it
    depends on FlashInfer >= 0.7.1 (`fp8_dsv41` formats are in 0.7.1rc2).
  - `vllm-project/vllm#60762` is merged (2026-11-05); `#65356` is closed
    unmerged. Both describe the SM12x 64-token kernel-block issue. This image's
    `sm120_page.py` already implements the equivalent pins, and the boot log
    confirms the 50-group/block-64 layout. `FLASHINFER_MLA_SPARSE_DSV41` stock
    `[128]` and `DEEPSEEK_V41_INDEXER` stock `[128]` are overridden at runtime
    to `(64, 128)`; the ratio-2 manager block is 128 so the FlashInfer extra
    page stays 64.

## 3. Exact current KV plan

`KV_CACHE_MEMORY=6442450944` is the recipe default. vLLM skips memory profiling
when `kv_cache_memory_bytes` is set, so this is the exact per-rank pool
allocation. The installed planner builds these 50 groups:

| Group | Count | Page bytes | Pages per 500K request | Notes |
|---|---:|---:|---:|---|
| SWA MLA (one layer) | 43 | 37,440 | 259 | 64-token page, 584 B/token, aligned to 576; window 128 + 2 x 8192 in-flight tokens |
| ratio-2 MLA + indexer | 3 | 46,080 | 3,907 | manager block 128; 64 states x (584 + 132) B; layers 2, 8, 14 |
| ratio-1 MLA + indexer | 1 | 46,080 | 7,813 | manager block 64; layer 20 |
| compressor ring | 3 | 32,768 | 1 | 8 x 1024 fp32 state rows; layers 2, 8, 14 |

The shared pool block is the widest group: **46,080 B**. One 500K request draws
`43*259 + 3*3907 + 7813 + 3 = 30,674` pages. Thus:

```
bytes_per_token = bytes_per_block * pages_per_request / max_model_len
                = 46080 * 30674 / 500000 = 2826.92 B/token
num_blocks      = floor(KV_CACHE_MEMORY / 46080)
tokens          = int((num_blocks / 30674) * 500000)
```

This reproduces the boot log exactly: 6.0 GiB -> 2,278,965 tokens; 6.5 GiB ->
2,468,866 tokens; 8.0 GiB -> 3,038,615 tokens.

### Flag mapping

- `DSV41_KV_PACKED_GROUPS=1` (default, required): rewrites the planner to the
  50-group/46,080 B layout. Without it the image's stock grouping uses 18
  groups of 138,240 B blocks; the 1017 measurements show 3.875 GiB holds
  964,308 tokens stock versus 1,471,832 packed (1.53x). Looking at it another
  way, 6.0 GiB is about 1.49M tokens stock versus 2.28M packed. Keep it on.
- `PREFIX_CACHE_RETENTION_INTERVAL=4096`: not a planner input. The installed
  planner returned identical 2,278,965 tokens for retention 0, 4096, and 8192.
  It controls SWA prefix-cache checkpoint density and prefix-hit granularity
  (retained blocks are evictable freed blocks), not reserved pool bytes. The
  README's "retention 8192 -> 3.67M, 0 -> 4.61M tokens" needs a runtime soak
  before being treated as capacity; it is not a boot-log fact.
- `BLOCK_SIZE=64`: keep it. Manager blocks are 64 for SWA/ratio-1 and 128 for
  ratio-2. `BLOCK_SIZE=128` would hit the FlashInfer `block_kv == 32 or 64`
  assertion / layout guard documented in vLLM #60762.
- `KV_CACHE_DTYPE=fp8`: maps to `fp8_ds_mla` on this backend. There is no
  supported SM12 packed alternative in the installed stack.

### Record-format and batch-size capacity table

All values use the installed planner's 500K request geometry. `v4_584` is the
current image. `fp8_dsv41` and `nvfp4_ds_mla` are hypothetical until the
FlashInfer >= 0.7.1 and vLLM #59846 backport lands.

| Record | B/token | tok/GiB | 6.0 GiB | 6.5 GiB | 7.0 GiB | 8.0 GiB |
|---|---:|---:|---:|---:|---:|---:|
| `v4_584` (current) | 2,826.92 | 379,816 | 2,278,965 | 2,468,866 | 2,658,782 | 3,038,615 |
| `fp8_dsv41` (528, align 512) | 2,607.04 | 411,847 | 2,471,164 (+8.43%) | 2,677,088 | 2,883,027 | 3,294,891 |
| `nvfp4_ds_mla` (528 SWA + 288 compressed) | 2,073.07 | 517,946 | 3,107,680 (+36.36%) | 3,366,646 | 3,625,627 | 4,143,574 |

`MAX_NUM_BATCHED_TOKENS` changes only the SWA groups (the 43 groups reserve
`window - 1 + max_in_flight_tokens`, where `max_in_flight_tokens =
max_concurrent_batches * max_num_batched_tokens` and `max_concurrent_batches`
is 2 with async scheduling):

| `MAX_NUM_BATCHED_TOKENS` | SWA pages/group | Pages/request | B/token | 6.0 GiB tokens |
|---:|---:|---:|---:|---:|
| 8192 (current) | 259 | 30,674 | 2,826.92 | 2,278,965 |
| 6144 | 195 | 27,922 | 2,573.30 | 2,503,581 |
| 4096 | 131 | 25,170 | 2,319.67 | 2,777,314 (+21.87%) |
| 2048 | 67 | 22,418 | 2,066.04 | 3,118,253 (+36.83%) |

The same knob stacks with a compact record: `fp8_dsv41` at 4096 is 3,011,541
tokens at 6.0 GiB; `nvfp4_ds_mla` at 4096 is 3,787,246.

## 4. Quality risk and gates

### `fp8_dsv41`

The 528 B record stores all 512 dimensions (NoPE and RoPE) as FP8 E4M3 with 16
UE8M0 scales (one per 32 dims), with the 16 scale bytes after the 512 data
bytes. The current V4 record stores 448 FP8 NoPE dims plus 64 BF16 RoPE dims
with 7 UE8M0 scales and a pad byte (584 B). So `fp8_dsv41` is not bit-identical
to the current cache; it is the model's native MXFP8 record. Upstream #59846
reports GSM8K 0.945 versus 0.951 (within one-run noise) and fixed-shape output
throughput within 2%. Treat it as low risk, not "lossless" without measurement.

### `nvfp4_ds_mla`

The SWA cache stays the 528 B MXFP8 record; the compressed cache is NVFP4:
256 data bytes plus 32 E4M3 scale bytes = **288 B** per compressed state
(`Dsv41Fp4Layout`). The 384 B value is `Dsv4Nvfp4Layout` (352 data + 32 scales)
from the SM100 DSv4 path and must not be used for DSv4.1 capacity math.
Upstream #59846 reports GSM8K 0.948 versus 0.951, but this is a lossy compressed
cache. HeNryous (1214 2.75 bpw recipe) measured KV-KLD 0.028 / top-1 95.0% for
NVFP4 records and 0.0146 KLD for an NVFP4 compressed cache, both above this
recipe's `< 0.01` served-KL floor. Do not adopt without a full KLD/needle gate,
and label it lossy if adopted.

### Gates (in order)

1. CPU capacity/planner check: `python3 -m unittest -v tests.test_kv_capacity_model`
   (this repository; 10 tests, no torch/vLLM needed).
2. GPU boot: check `Model loading took` and `GPU KV cache size` in the rank logs;
   confirm 2,278,965 at 6.0 GiB (or the expected value for the chosen knob).
3. `tests/test_smoke_chat.py` and `tests/test_smoke_vision.py`; vision must
   answer `Red` for the smoke image.
4. `tests/quality_eval.py --api` and `--full`; served KL/NLL against the panel.
   The current 1214 baseline already has `served_kl=0.018067` (quality task);
   measure the candidate delta against that baseline, not only the absolute
   floor. For a compact record require delta KL < 0.002 and no needle loss.
5. Needles at 50% and ~100% context; `9/9` exact retrieval, plus the C2 and
   multi-turn prefix-resume checks.
6. `tools/resident_soak.py` 4 x 256K (or 4 x 500K as configured), 0 preemptions,
   0 B `spark2` swap-out, and post-soak `MemAvailable` on both nodes.
7. Only then C1/C4 decode, cold 4K/16K/64K prefill, and TTFT bracket
   `control -> candidate -> control`.

## 5. Implementation steps and diff for compact records

No run.sh or recipe.yaml flag can enable these records in the current image.
The minimum viable backport is:

1. **FlashInfer**: move the image to >= 0.7.1 (or a newer wheel such as 0.7.8)
   containing #5197. Rebuild/revalidate the custom `mla_prefill_fused_f8`,
   `b12x` dense, cudnn MXFP8, and EXL3 kernels. The 0.6.18 pin cannot be patched
   by a flag: `_BPT_DSV4=584` and the absence of `kv_cache_format` are code
   facts in `flashinfer/mla/_sparse_mla_sm120.py` and `flashinfer/decode.py`.
2. **vLLM (PR #59846, open)**: backport the 5-file change to this fork's
   `deepseek_v4_1` tree (upstream uses `deepseek_v41`):
   - `_use_v41_mxfp8_kv_record()` returns True for capability family 120.
   - `DeepseekV4SWACache` takes `packed_bytes_per_token` and
     `packed_page_alignment`; `528`/`512` replaces the hardcoded `584`/`576`.
   - `DeepseekV4Attention.get_kv_cache_spec` and
     `DeepseekV4IndexerCache.get_kv_cache_spec` use the 528 B record and 512 B
     alignment (or 288 B compressed + 512 B alignment for `nvfp4_ds_mla`).
   - **Writers**: the fused `qnorm_rope_kv_rope_quant_insert` and the compressor
     insert must write the 512-byte data + 16-byte inline-scale record. The
     installed Python call has no `kv_mxfp8`/`apply_q_rope`/`is_q_interleaved`
     parameters and the installed C++/CUDA writer path has no 528 B mode; the
     Python-only part of #59846 is not enough.
   - `decoder_replay.py` and `mla_prefill_fused_f8.py` currently assert or gate
     on the 584 B layout (`swa_kv_last_dim == 584`); update those with the
     writers.
   - **Inline addressing**: FlashInfer's V4.1 inline formats address rows of the
     whole cache. Our packed blocks contain multiple layers' pages, so the
     backport needs `block_span`/`packed_block_span`, `_slots_to_inline_rows`,
     `_swa_inline_rows`, and `compute_global_topk_indices_and_lens(block_span=...)`
     from #59846. Without these, the kernel reads the wrong rows.
   - **Backend selection**: accept `nvfp4_ds_mla` on SM12 only, and pass
     `kv_cache_format` based on the caches a call reads. The PR description
     names the formats `fp8_dsv41` / `fp8_dsv41_fp4_ca`; the current PR diff
     passes `fp8_dsv41_inline` / `fp8_dsv41_inline_fp4_ca` (SWA-only calls use
     `fp8_dsv41_inline`, compressed calls use `fp8_dsv41_inline_fp4_ca`, and
     the old V4 record uses `fp8`). Check the exact string accepted by the
     chosen FlashInfer wheel before pinning the backport.
   - Add a capability check for the `fp8_dsv41` inline formats in
     `vllm/utils/flashinfer.py` (the installed tree only has the SM120 sparse
     MLA check).
3. **Pins and attribution**: FlashInfer #5197 (merge
   `eb5f05be1f8e3ef8aa017a66dcbd5d80119b1095`, Apache-2.0), vLLM #59846 (head
   `d91684f122f2e904bad9006664592485a3833b78`, Apache-2.0), vLLM #60762 (merge
   `7ecc83a9877552a5f4be31c133ab8502dd40f50e`, Apache-2.0). Record them in
   NOTICE/README if the backport is adopted.

Expected effect if the backport is completed: `fp8_dsv41` raises the 6.0 GiB
pool from 2,278,965 to 2,471,164 tokens (+8.43%) with no UMA cost; at 8.0 GiB
it would be 3,294,891. `nvfp4_ds_mla` raises 6.0 GiB to 3,107,680 (+36.36%)
but is lossy. Neither changes the memory reclaimed; they change tokens per GiB.

## 6. UMA budget and reclaimable memory

From the 1214 boot logs (`audit-head-20261215-130651.log`,
`audit-worker-20261215-130651.log`) and the pack headers:

- `Model loading took 100.08 GiB memory` before the `lm_head` MXFP8 fix and
  `99.79 GiB` after (the fix saves ~0.305 GiB/rank). This includes Vision +
  Aligner because both ranks are in stock vision mode today.
- Pack tensor sizes: Vision + Aligner = **0.903854 GiB/rank** (925.55 MiB);
  `embed.weight` = 1,262.5 MiB total (TP-sharded to ~631 MiB/rank);
  `head.weight` = 1,262.5 MiB total and already converted online to MXFP8;
  Engram tables are on NVMe; `W_kv` collapse is on.
- CUDA graph capture: `0.17 GiB` on spark1, `0.66 GiB` on spark2 (same
  `cudagraph_capture_sizes=[1,5,6,10,12,15,18,20,24]`). Worker RSS after
  capture: `2469.1 MiB` spark1 / `4107.3 MiB` spark2. `DSV41_HEADLESS_INPROC=1`,
  `DSV41_STARTUP_ZYGOTE=1`, `DSV41_POST_LOAD_TRIM=1`, and
  `DSV41_POST_CAPTURE_TRIM=1` are already on; the post-capture trim changed RSS
  by less than 1 MiB and MemAvailable by 0 in the log.
- At 6.0 GiB KV the boot log's post-capture `MemAvailable` is **5.00 GiB spark1
  / 3.88 GiB spark2**. The 4x256K soak at 6.0 reported a 4.6/4.8 GiB minimum;
  at 6.5 GiB the soak saw 4.9/4.1 GiB and +482 spark2 swap pages. Spark2 is the
  binding node.
- 1017 `e22-perf7` ran 8.0 GiB swap-free with 97.73 GiB/rank loaded. 1214 is
  99.79 GiB/rank after the lm_head fix, about 2.06 GiB/rank heavier, which is
  why its swap-free point is 6.0 GiB rather than 8.0 GiB.

Reclaim inventory:

| Item | Per-rank amount | Status / safety |
|---|---:|---|
| Vision + Aligner (current stock mode) | 0.904 GiB | **Reclaimable**; patch in this branch stubs both ranks at boot when `DSV41_VISION_LAZY_LOAD=1` and `DSV41_VISION_RANK0_ONLY=0`. First image request transients 0.904 GiB/rank. |
| `lm_head` BF16 -> MXFP8 | already ~0.305 GiB saved | On (`DSV41_LMHEAD_MXFP8=1`). No further action. |
| `embed.weight` BF16 -> FP8/MXFP8 | ~0.31 GiB (estimate) | Candidate only; would need a new lookup/dequant path and a quality gate. Not implemented. |
| MM processor cache | up to ~0.25 to 0.50 GiB on head only | `MM_PROCESSOR_CACHE_GB=0`; vLLM mirrors the cache in APIServer and EngineCore, both on spark1. Spark2 already gets 0. Vision latency/caching tradeoff. |
| CUDA graph pool | 0.17 GiB spark1 / 0.66 GiB spark2 | Measured; not safe to shrink blindly because capture sizes cover C1/C4/DSpark. Needs its own perf A/B. |
| Process RSS / runtime | ~2.5 GiB spark1 / ~4.1 GiB spark2 | Already trimmed; headless inproc, zygote, post-load/capture trim on. No safe further trim identified. |
| Engram tables / W_kv | on NVMe / collapsed | Already `DSV41_ENGRAM_DISK=1` and `DSV41_ENGRAM_WKV_COLLAPSE=1`. |
| `KV_CACHE_MEMORY=6.5 GiB` until vision reclaim | +0.5 GiB | Rejected on 1214 today (+482 spark2 swap pages). Retry only after a reclaim. |

What this means for 6.0 -> 8.0 GiB: the delta is +2.0 GiB/rank. Vision lazy
load is ~0.9 GiB/rank, MM cache is head-only ~0.25 to 0.5 GiB, and the embed
candidate is ~0.31 GiB/rank and unverified. Those together do not reliably
give 2.0 GiB on spark2, and a first vision request at 8.0 GiB would transiently
need 0.9 GiB/rank while spark2 already has the least headroom. **7.0 GiB is the
plausible next target after vision reclaim; 8.0 GiB should be considered
blocked unless the pack/weights or a larger, hardware-backed reclaim changes.**
The compact records increase tokens in the existing pool and are a better
capacity lever than pushing the pool into swap.

## 7. Changes in this branch

- `docker/patch/vision_rank0_only.py`
  - Fixes `resolve_vision_shards()` to scan every safetensors shard for
    `vision.`/`aligner.` tensors (pure and mixed), instead of returning only
    the boot-skipped pure shard. This is the probable root cause of the
    documented 1214 `DSV41_VISION_RANK0_ONLY=1` gibberish: the 1214 pack has
    only 141 MiB in the pure shard and ~783 MiB in mixed shards.
  - Adds a lazy-both mode: with `DSV41_VISION_LAZY_LOAD=1` and
    `DSV41_VISION_RANK0_ONLY=0`, both ranks stub Vision + Aligner at boot,
    filter their weights, load their own copy on the first image, use the
    stock per-rank data-parallel encode path, and free the weights afterward.
    Rank-0-only keeps precedence when both are set. Setting
    `DSV41_VISION_LAZY_LOAD=0` restores the current resident behavior.
- `docker/patch/odirect_loader.py`: routes pure vision shards symmetrically
  for lazy-both (using `vision_boot_split_enabled()`), so both ranks skip the
  same pure shard during the boot co-load.
- `docker/patch/sitecustomize.py`: no new env var; the existing
  `_p_vision_rank0_only` gate now arms whenever `install()` returns a state
  (rank-0-only or lazy-both).
- `tools/kv_capacity_model.py` and `tests/test_kv_capacity_model.py`: CPU-only
  capacity model and 10 tests. They reproduce 2,278,965 (6.0 GiB),
  2,468,866 (6.5 GiB), 3,038,615 (8.0 GiB), 2,471,164 (`fp8_dsv41`), and
  3,107,680 (`nvfp4_ds_mla`), plus the `MAX_NUM_BATCHED_TOKENS` sweep.
- `tools/kv_planner_probe_image.py`: the container-side cross-check that runs
  the image's real vLLM planner for the same topologies. It was run against
  e23-1214 during this audit and produced the baseline and variant numbers in
  Section 3. Run it inside the image only when no GPU benchmark is active.
- `tests/test_perf7_startup_uma.py`: tests for mixed-shard resolution and
  lazy-both gating/skip behavior.

Engagement audit note: `tools/engagement_audit.py` gates the vision
`LOG_ENGAGED` marker on `DSV41_VISION_RANK0_ONLY=1`. With rank-0-only off, the
lazy-both boot line (`dsv41: vision lazy-both: ...`) is informational and is
not required by that gate; any `LOG_DISARMED` line is still reported. The
rank-0-only path retains the existing `dsv41: vision rank0-only` marker.

No changes were made to `run.sh` or `recipe.yaml`. `run.sh` already forwards
`DSV41_VISION_LAZY_LOAD` and defaults it to 1, so the lazy-both path activates
on the next boot with the updated patch directory. No new env var or run.sh
snippet is required for it. If you want it off, launch with
`DSV41_VISION_LAZY_LOAD=0`.

### Exact launch snippets for the safe levers

```bash
# Lossless capacity via SWA reservation (requires no image change; test prefill):
MAX_NUM_BATCHED_TOKENS=4096 ./run.sh
# Or 2048 for more capacity, at a larger prefill cost:
MAX_NUM_BATCHED_TOKENS=2048 ./run.sh

# Reclaim vision headroom (already the default once the patch is mounted):
# DSV41_VISION_RANK0_ONLY=0, DSV41_VISION_LAZY_LOAD=1
# Disable lazy vision if a vision request at a high KV budget is too tight:
DSV41_VISION_LAZY_LOAD=0 ./run.sh
# Retest rank-0-only after the shard fix (spark2 holds no vision weights):
DSV41_VISION_RANK0_ONLY=1 ./run.sh

# Head-only MM cache reclaim:
MM_PROCESSOR_CACHE_GB=0 ./run.sh

# KV budget candidates after measuring the vision reclaim:
KV_CACHE_MEMORY=6979321856 ./run.sh   # 6.5 GiB, 2,468,866 tokens at 8192
KV_CACHE_MEMORY=7516192768 ./run.sh   # 7.0 GiB, 2,658,782 tokens at 8192
```

Do not raise `KV_CACHE_MEMORY` to 8.0 GiB yet. Do not set `BLOCK_SIZE=128`.
Do not enable `nvfp4_ds_mla` on the strength of the upstream GSM8K number; the
local served-KL floor and the HeNryous KLD measurements come first.

## 8. Falsification and test plan

CPU tests run for this branch:

```bash
python3 -m unittest -v tests.test_kv_capacity_model
python3 -m unittest -v tests.test_perf7_startup_uma.Wave2StartupUmaKvTests.test_resolve_vision_shards_includes_mixed_1214_shards
python3 -m unittest -v tests.test_perf7_startup_uma.Wave2StartupUmaKvTests.test_vision_lazy_both_gate_and_skip_both_ranks
python3 -m unittest -v tests.test_perf7_startup_uma.Wave2StartupUmaKvTests.test_vision_lazy_load_skips_rank0_shard_and_records_path
```

Result: 10/10 capacity tests pass; the four vision tests pass. The broader
`tests.test_perf7_startup_uma` module has a pre-existing host failure in
`test_direct_exl3_chunk_scatter_plan_entry` (`_ParamSlot` has no `param`), and
`tests.test_recipe_ops` has pre-existing 1017-expectation failures plus a
missing `DSV41_ASYNC_SCHEDULING` forwarding; none is caused by these changes.
The env-forwarding test specifically does not report a new env var because the
lazy-both path reuses `DSV41_VISION_LAZY_LOAD`.

GPU checks for the lead (not run here):

1. **Vision lazy-both**: boot the default with the updated `docker/patch`; look
   for `dsv41: vision lazy-both: rank ...` in both rank logs, a ~0.9 GiB
   reduction in `Model loading took`, `Red` from `test_smoke_vision.py`, and
   the image warmup succeeding. Then run `quality_eval.py --api`, the
   `4x256K` soak, and a vision request at the chosen KV budget. If a vision
   request at 7.0 GiB or higher causes swap, lower KV or keep
   `DSV41_VISION_LAZY_LOAD=0`.
2. **Rank-0-only retest**: with the shard fix, set
   `DSV41_VISION_RANK0_ONLY=1` (default lazy on). Confirm the same vision
   smoke, `Model loading took` on sparks, and that spark2 has no vision
   allocation. If quality passes, this is the better steady-state option than
   lazy-both because only spark1 ever transients the vision weights.
3. **`MAX_NUM_BATCHED_TOKENS=4096`**: bracket `control -> 4096 -> control`.
   Confirm the boot log reports 2,777,314 tokens at 6.0 GiB. Measure 4K/16K/64K
   cold prefill and short TTFT. Accept only if prefill loss is acceptable
   (1017 measured 2048 at -28% at 16K; 4096 is unmeasured on 1214) and C1/C4
   decode is unchanged within noise.
4. **KV 7.0 GiB with vision reclaim**: soak at 4 x 256K or 4 x 500K; require
   `pswpout` delta 0 on both nodes and `MemAvailable` >= the host's safe floor.
   If it swaps, step back to 6.5 GiB and compare against the vision-reclaim
   baseline.
5. **Compact records**: only after an image rebuild. First rerun the CPU planner
   probe against the new image (the installed planner should report
   2,471,164 at 6.0 GiB for 528 B). Then run GSM8K, served KL/NLL, needles,
   `4x256K` soak, C1/C4, and 4K/16K/64K prefill. For `nvfp4_ds_mla`, require
   the lossy label and the full KLD gate before any deployment.

## 9. Sources and credits

- `vllm-project/vllm` #59846 (Apache-2.0), head
  `d91684f122f2e904bad9006664592485a3833b78`, by lucifer1004, open. The
  `fp8_dsv41` / `fp8_dsv41_fp4_ca` format mapping, 528 B and 288 B records,
  and `nvfp4_ds_mla` SM12 gate are from its diff.
- `flashinfer-ai/flashinfer` #5197 (Apache-2.0), merge
  `eb5f05be1f8e3ef8aa017a66dcbd5d80119b1095`, by lucifer1004, merged
  2026-09-18. `Dsv41Fp8Layout` (528 B), `Dsv41Fp4Layout` (288 B), and
  `Dsv4Nvfp4Layout` (384 B) are from its source.
- `vllm-project/vllm` #60762 (Apache-2.0), merge
  `7ecc83a9877552a5f4be31c133ab8502dd40f50e`, and #65356 (closed unmerged):
  SM12x 64-token sparse/indexer block background.
- HeNryous `deepseek-v41-1017-dgx-spark` (Apache-2.0 repo) and SCOUT_R3 /
  ECOSYSTEM_RECON for the external quality observations and the correction
  that the image is FlashInfer 0.6.18, not 0.7.4.
- Local evidence: `docker/patch/sm120_page.py`, `docker/patch/kv_packed_groups.py`,
  `tests/fixtures/kv_cache_utils_packing_{e15,pr60996}.pin.py`,
  `runs/deepseek-v4.1-flash-1214-exl3-vllm-2x-spark/{PLAN.md,THEORY.md,SCOUT_R3.md}`,
  and the 2026-12-15 head/worker boot logs in the 1214 workspace `.run-state`.


## Addendum: 2026-12-19 GPU follow-up (4.0 GiB / 4096)

- The 4.0 GiB / 4096 boot reported 1,851,529 tokens.
- With the mid-prefill empty-cache release enabled, the 64K `pp_novel` request
  hit `cudaErrorIllegalAddress` in the `dsv41-prefill-empty-cache` hook after
  15 mid-prefill `empty_cache` releases (longest seq 20,460). The just-in-time
  `_fused_save_compress_norm_kernel`,
  `_indexer_k_norm_rope_quant_store_kernel`, and `_rope_quant_insert_kernel`
  compiled just before the hook error, but they were not the cause: rerunning
  the same 64K request with `DSV41_PREFILL_EMPTY_CACHE_TOKENS=0` completed.
  The head worker died with EngineDeadError; no kernel OOM or earlyoom kill
  was logged.
- With `DSV41_PREFILL_EMPTY_CACHE_TOKENS=0` at 4.0 GiB / 4096 / max4, the
  clean 4K/16K/64K `pp_novel` results were 2,801 / 4,012 / 4,463 tok/s
  (+3.3% / +7.8% / +4.4% vs the 6.0 GiB / 8192 baseline). The 64K `tg` was
  51.4 tok/s. The 64K `pp_warm` runs were 4,038 / 4,057 tok/s.
- Do not enable 4096 with the mid-prefill empty-cache release at 64K.
  `run.sh` now warns when `MAX_NUM_BATCHED_TOKENS` is at most 4096 and
  `DSV41_PREFILL_EMPTY_CACHE_TOKENS` is still positive. The 4.0 GiB / 4096 /
  empty-cache-off point is a valid prefill Pareto option; the 6.0 GiB / 4096
  point still needs host memory. The 6.0 GiB / 8192 default remains the
  verified baseline.
