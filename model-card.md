---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
library_name: vllm
tags:
  - exl3
  - quantized
  - vllm
pipeline_tag: image-text-to-text
---

# DeepSeek-V4.1-Flash-1214 EXL3 2.780 bpw MCG (per-expert mixed-K)

EXL3 pack of [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `8108c1f477ea07125394e8be834696f6f9b13cfe`. Only the routed MoE experts (backbone layers 0-39, 384 experts/layer) are re-encoded: EXL3 MCG (`cb=1`) trellis with per-expert integer `K in {2, 3, 4}` for `[K_gu(L,e), K_d(L,e)]`, averaging `2.779991 bpw` (`routed_bpw=2.780`), encoded with ExLlamaV3 `v1.7.4` (`scaled_hessian=True`, `sigma_reg=0.010`) using 2-stage on-manifold activation Hessians (Stage 2 layers 20-39 captured through Stage 1 quantized layers 0-19) on 534,456 calibration tokens. The checkpoint preserves BF16 `head.weight` (`lm_head`) on disk. DSpark/MTP drafter experts and all non-routed tensors keep their source MXFP8/MXFP4/BF16 dtypes, and Engram tables stay on NVMe at serve time.

This pack lets two NVIDIA DGX Spark (GB10) systems serve DeepSeek-V4.1-Flash-1214 at tensor parallelism 2. Native MXFP4/MXFP8 is ~510.3 GB and does not fit 2x Spark UMA.

## Download

```bash
hf download sfxnz/DeepSeek-V4.1-Flash-1214-EXL3 --revision 72eafca558ce82ae241ee81e9937a64e843ce26c
```

The two Engram shards are ~95 GiB each. Keep Hugging Face xet enabled (`HF_XET_HIGH_PERFORMANCE=1`); do not set `HF_HUB_DISABLE_XET`.

## Serve

The 2x DGX Spark recipe is [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark). Follow the [two-node setup](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark#quick-start). On the head node, export `WORKER_HOST` with the worker’s SSH destination before running `./run.sh`. Before upgrading, run `./stop.sh` from the checkout that started both nodes. `run.sh` builds the `dsv41-flash-exl3-sm121:e23-1214` image (`docker/Dockerfile`), downloads this pack on both nodes, and launches TP=2 vLLM + the DeepSeek API gateway. Stock vLLM and ExLlamaV3 wheels do not load per-expert mixed-K EXL3 packs. Each node needs ~450 GB free disk.

## Historical results (2x DGX Spark, `e23-1214`)

Sparkline run `0my1qry287mk` records sampled prose with thinking enabled and up to 256 output tokens per client. It records the requested temperature of 0.8. The original run did not record the effective temperature. A later render check with `deepseek-recipe` 0.2.0 and thinking enabled returned 1.0.

The earlier checks below used a different configuration. They do not qualify the current serving defaults, paired source NLL or four simultaneous 500K windows.

The `e23-1214` build at `9d043e7` used `AUDIT=strict WARMUP=1 SKIP_DOWNLOAD=1 ./run.sh`, steady GPU clocks of 2,177-2,184 MHz, `KV_CACHE_MEMORY=6442450944` (6.0 GiB), `DSV41_LMHEAD_MXFP8=1` and `DSV41_VISION_RANK0_ONLY=0`.

| Metric | `e23-1214` (2.780 bpw per-expert MCG) |
|---|---|
| **Cold Prefill** (`WARMUP=1`, `pp_novel`, 4K / 16K / 64K) | **2,711.1 / 3,721.0 / 4,272.8 tok/s** (64K peak **4,407.1 tok/s**) |
| **Short-Prompt Cold TTFT** (`:8000` gateway / `:8001` vLLM) | **80.1 ms / 83.5 ms** |
| **KV Cache Capacity** (500K window, batch 8192) | **2,278,965 tokens** estimated with 6.0 GiB FP8 KV. A 4x256K soak passed in 305.6 s with 0 B worker swap and 4.6 / 4.8 GiB available. |
| **Cold Startup** (`DROP_HOST_CACHES=1`) | **95.5 s** (`WARMUP=0`) / **100.1 s** (`WARMUP=1`; `20/20` O_DIRECT+RoCE co-load) |
| **Quality & Smoke** | **9/9 smoke OK**, `--api` **PASS** (`0` violations), **MMLU 94.74%**, **GSM8K 97%**, **tools 24/24** (incl. parallel), **needle 9/9**, **vision Red** |
| **Historical top-20 diagnostic** | Missing terms were imputed and the tail was grouped. This estimate cannot establish full-vocabulary KL or a passing paired serving NLL result. |

### AIPerf first-token latency (`512 -> 256`, 20 requests, `:8000` gateway)

| Concurrency | TTFT p50 / p95 / p99 |
|---:|---|
| **c=1** | 530.7 ms / 559.9 ms / 561.7 ms |
| **c=4** | 696.2 ms / 1515.5 ms / 1515.6 ms |
| **c=8** | 14152.5 ms / 16822.6 ms / 17717.8 ms |

## Pack Layout

- `quantization_config.quant_method`: `"exl3"`, `codebook`: `"mcg"`, `routed_bpw`: `2.779991`, `expert_bits_per_expert`: `{"0": {"gu": [384 ints in {2,3,4}], "d": [384 ints in {2,3,4}]}, ..., "39": ...}`.
- The recipe can convert BF16 `head.weight` to MXFP8 at load and then pack it as MXFP6.
- The pack adds quantization metadata to the source configuration. The tokenizer, chat template and `encoding/` come from `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f477ea07125394e8be834696f6f9b13cfe`.

## License & Attribution

- Model weights & pack: **MIT License** (source `deepseek-ai/DeepSeek-V4.1-Flash-1214` Copyright (c) DeepSeek; EXL3 quantization via `turboderp-org/exllamav3` v1.7.4 MIT).
- Serving stack: **Apache-2.0** (`vllm-project/vllm`) + **AGPL-3.0-only** (`vcruz305/vllm-exl3` plugin and `p2b` kernels, patched in the recipe's `docker/patch/`; AGPL-3.0 source disclosure obligations apply when serving patched `vllm-exl3` over a network).
