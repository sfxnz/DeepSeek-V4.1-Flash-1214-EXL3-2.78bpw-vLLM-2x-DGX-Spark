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

EXL3 pack of [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `8108c1f477ea07125394e8be34696f6f9b13cfe`. Only the routed MoE experts (backbone layers 0-39, 384 experts/layer) are re-encoded: EXL3 MCG (`cb=1`) trellis with per-expert integer `K in {2, 3, 4}` for `[K_gu(L,e), K_d(L,e)]`, averaging `2.779991 bpw` (`routed_bpw=2.780`), encoded with ExLlamaV3 `v1.7.4` (`scaled_hessian=True`, `sigma_reg=0.010`) using 2-stage on-manifold activation Hessians (Stage 2 layers 20-39 captured through Stage 1 quantized layers 0-19) on 534,456 calibration tokens. Source BF16 `head.weight` (`lm_head`) is preserved on disk (served as online-quantized MXFP8 by default via `DSV41_LMHEAD_MXFP8=1`, or lossless BF16 via `DSV41_LMHEAD_MXFP8=0`). DSpark/MTP drafter experts and all non-routed tensors keep their source MXFP8/MXFP4/BF16 dtypes, and Engram tables stay on NVMe at serve time.

This pack exists so 2x NVIDIA DGX Spark (GB10) can serve DeepSeek-V4.1-Flash-1214 at tensor-parallel 2 with over 2.27M lossless FP8 KV cache tokens. Native MXFP4/MXFP8 is ~510.3 GB and does not fit 2x Spark UMA.

## Download

```bash
hf download sfxnz/DeepSeek-V4.1-Flash-1214-EXL3
```

The two Engram shards are ~95 GiB each. Keep Hugging Face xet enabled (`HF_XET_HIGH_PERFORMANCE=1`); do not set `HF_HUB_DISABLE_XET`.

## Serve

The 2x DGX Spark recipe is [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark). Clone it, then run `./run.sh` on the head node (`spark1`; `./stop.sh` stops both nodes). `run.sh` builds the `dsv41-flash-exl3-sm121:e23-1214` image (`docker/Dockerfile`), downloads this pack on both nodes, and launches TP=2 vLLM + the DeepSeek API gateway. Stock vLLM and ExLlamaV3 wheels do not load per-expert mixed-K EXL3 packs. Each node needs ~450 GB free disk.

## Results (2x DGX Spark, `e23-1214`)

Measured on `e23-1214` (`9d043e7`, `AUDIT=strict WARMUP=1 SKIP_DOWNLOAD=1 ./run.sh`, steady `2,177-2,184 MHz` host GPU clock lock, `KV_CACHE_MEMORY=6442450944` = `6.0 GiB`, `DSV41_LMHEAD_MXFP8=1`, `DSV41_VISION_RANK0_ONLY=0`):

| Metric | `e23-1214` (2.780 bpw per-expert MCG) |
|---|---|
| **C1 Prose Decode** (sampled prose t=0.2 512 tok / greedy prose / prose_long) | **42.74 / 49.28 / 41.63 tok/s** (56.9 / 52.6 ms/step) |
| **C1 Code / Structured** (`bench_decode.py`) | **67.19 / 122.84 tok/s** |
| **C4 Aggregate** (4 distinct streams: prose / prose_long / code / structured) | **100.41 / 92.80 / 135.60 / 288.71 tok/s** (peaks 113.17 / 177.02) |
| **Cold Prefill** (`WARMUP=1`, `pp_novel`, 4K / 16K / 64K) | **2,711.1 / 3,721.0 / 4,272.8 tok/s** (64K peak **4,407.1 tok/s**) |
| **Short-Prompt Cold TTFT** (`:8000` gateway / `:8001` vLLM) | **80.1 ms / 83.5 ms** |
| **KV Cache Capacity** (500K window, batch 8192) | **2,278,965 tokens** (`6.0 GiB` lossless FP8, `4.56x` @ 500K; `4x256K` soak PASS in `305.6 s`, `0 B` `spark2` swap, `MemAvailable` `4.6 / 4.8 GiB`) |
| **Cold Startup** (`DROP_HOST_CACHES=1`) | **95.5 s** (`WARMUP=0`) / **100.1 s** (`WARMUP=1`; `20/20` O_DIRECT+RoCE co-load) |
| **Quality & Smoke** | **9/9 smoke OK**, `--api` **PASS** (`0` violations), **MMLU 94.74%**, **GSM8K 97%**, **tools 24/24** (incl. parallel), **needle 9/9**, **vision Red** |
| **Served KL vs native 1214** (`n=102,503`) | **0.018067 nats/token**, `dnll=+0.003078`, `top1=0.9598` (math `0.00611`, code `0.00698`, tool `0.00586`, struct `0.00136`) |

### AIPerf SLO Curves (`512 -> 256`, 20 requests, `:8000` gateway)

| Concurrency | TTFT p50 / p95 / p99 | ITL p50 / p95 | Output Throughput | Request Rate |
|---:|---|---|---:|---:|
| **c=1** | 530.7 ms / 559.9 ms / 561.7 ms | 24.2 ms / 27.1 ms | 39.2 tok/s | 0.15 req/s |
| **c=4** | 696.2 ms / 1515.5 ms / 1515.6 ms | 48.3 ms / 59.9 ms | 71.6 tok/s | 0.31 req/s |
| **c=8** | 14152.5 ms / 16822.6 ms / 17717.8 ms | 50.7 ms / 66.1 ms | 71.1 tok/s | 0.30 req/s |

## Pack Layout

- `quantization_config.quant_method`: `"exl3"`, `codebook`: `"mcg"`, `routed_bpw`: `2.779991`, `expert_bits_per_expert`: `{"0": {"gu": [384 ints in {2,3,4}], "d": [384 ints in {2,3,4}]}, ..., "39": ...}`.
- `head.weight`: source BF16 preserved on disk (served as online MXFP8 by default, or BF16 with `DSV41_LMHEAD_MXFP8=0`).
- `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `encoding/`: copied from `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f477ea07125394e8be34696f6f9b13cfe`.

## License & Attribution

- Model weights & pack: **MIT License** (source `deepseek-ai/DeepSeek-V4.1-Flash-1214` Copyright (c) DeepSeek; EXL3 quantization via `turboderp-org/exllamav3` v1.7.4 MIT).
- Serving stack: **Apache-2.0** (`vllm-project/vllm`) + **AGPL-3.0-only** (`vcruz305/vllm-exl3` plugin and `p2b` kernels, patched in the recipe's `docker/patch/`; AGPL-3.0 source disclosure obligations apply when serving patched `vllm-exl3` over a network).
