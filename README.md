# DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Spark

Serve [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) across two NVIDIA DGX Spark (GB10) nodes at tensor-parallel 2 using vLLM, DSpark speculative decoding, and the full DeepSeek API gateway (Chat Completions, Anthropic Messages, OpenAI Responses, tool calls, vision, reasoning).

- **Weight pack:** [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3) @ `72eafca558ce82ae241ee81e9937a64e843ce26c` (`main`, 2.780 bpw per-expert mixed-K {2,3,4} EXL3 MCG routed experts via ExLlamaV3 v1.7.4 `scaled_hessian=True` + on-manifold L10..39 Hessians, source BF16 `lm_head` with online MXFP8 toggle, NVMe Engram)
- **Image:** `dsv41-flash-exl3-sm121:e23-1214` | **Served model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214`
- **Headline (`e23-1214`):** **2.28M lossless FP8 KV tokens** (`6.0 GiB`, `4.56x` @ 500K, `4x256K` soak PASS, `0 B` `spark2` swap) | **2,711 / 3,721 / 4,273-4,407 tok/s** cold prefill (4K / 16K / 64K) | **49.28 / 122.84 tok/s** C1 greedy (**42.74** L.A.I.L, **67.19** code) | **100.41 / 288.71 tok/s** C4 aggregate (prose / structured) | **80.1 ms** short TTFT (`:8000`) | **95.5 s / 100.1 s** cold startup | **9/9 smoke / 0 API violations / served_kl 0.0181 (top1 95.98%)**

## Quick Start

Clone on the head node (`spark1`) and run `./run.sh`. The default branch is `main`.

```bash
git clone https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark
./run.sh
```

That is all you need to run. On first launch, `./run.sh` automatically:
1. Builds `dsv41-flash-exl3-sm121:e23-1214` on the head node (`docker/Dockerfile.e23`, layered on `e22-perf7`) and streams it to the worker (`spark2`). Set `AUTO_BUILD_IMAGE=0` to disable auto-build/sync.
2. Downloads the `2.780 bpw` per-expert mixed-K weight pack on both nodes via `hf` with xet enabled (`SKIP_DOWNLOAD=1` skips downloads).
3. Downloads and sha256-verifies the pinned `deepseek-recipe` 0.2.0 API gateway wheel on the head node.
4. Launches TP=2 vLLM (on `127.0.0.1:8001`) + the DeepSeek API gateway (on `0.0.0.0:8000`), audits every patch, and runs warmup.

### Prerequisites
- Two DGX Spark nodes with exclusive GPUs, Docker, and `hf` (or `huggingface-cli`) installed on both nodes.
- Passwordless SSH from head to worker (`WORKER_HOST=spark2`) and ~450 GB free disk per node.
- Direct ConnectX link up between the two nodes. Defaults assume `HEAD_IP=10.100.8.1`, `WORKER_HOST=spark2`, `IFACE=enp1s0f1np1`, and dual-rail RoCE `HCA=rocep1s0f1,roceP2p1s0f1` (`NCCL_CROSS_NIC=0`). Export those variables before `./run.sh` if your fabric differs (check active `(Up)` devices with `ibdev2netdev`).

### Verify and Stop

```bash
python3 smoke_chat.py
python3 smoke_vision.py
python3 bench_decode.py --phase prose --concurrency 1
python3 tools/measure_lail_prose.py
```

Stop both nodes and the gateway from the head node:

```bash
./stop.sh
```

## Performance (2x DGX Spark)

Measured on `e23-1214` (`9d043e7`, `AUDIT=strict WARMUP=1 SKIP_DOWNLOAD=1 ./run.sh`, steady `2,177-2,184 MHz` host GPU clock lock, `KV_CACHE_MEMORY=6442450944`, `DSV41_LMHEAD_MXFP8=1`, `DSV41_VISION_RANK0_ONLY=0`):

| Metric | `e23-1214` (2.780 bpw per-expert MCG) |
|---|---|
| **C1 Prose Decode** (L.A.I.L 512 tok / greedy prose / prose_long) | **42.74 / 49.28 / 41.63 tok/s** (56.9 / 52.6 ms/step) |
| **C1 Code / Structured** (`bench_decode.py`) | **67.19 / 122.84 tok/s** |
| **C4 Aggregate** (4 distinct streams: prose / prose_long / code / structured) | **100.41 / 92.80 / 135.60 / 288.71 tok/s** (peaks 113.17 / 177.02) |
| **Cold Prefill** (`WARMUP=1`, `pp_novel`, 4K / 16K / 64K) | **2,711.1 / 3,721.0 / 4,272.8 tok/s** (64K peak **4,407.1 tok/s**) |
| **Short-Prompt Cold TTFT** (`:8000` gateway / `:8001` vLLM) | **80.1 ms / 83.5 ms** |
| **KV Cache Capacity** (500K window, batch 8192) | **2,278,965 tokens** (`6.0 GiB` lossless FP8, `4.56x` @ 500K; `4x256K` soak PASS in `305.6 s`, `0 B` `spark2` swap, `MemAvailable` `4.6 / 4.8 GiB`) |
| **Cold Startup** (`DROP_HOST_CACHES=1`) | **95.5 s** (`WARMUP=0`) / **100.1 s** (`WARMUP=1`; `20/20` O_DIRECT+RoCE co-load) |
| **Quality & Smoke** (`--api`, smoke, `served_kl.py`) | **9/9 smoke OK**, `--api` **PASS** (`0` violations), `served_kl=0.018067` (`top1=0.9598`; math `0.00611`, code `0.00698`, tool `0.00586`, struct `0.00136`) |

### AIPerf SLO Curves (`512 -> 256`, 20 requests, `:8000` gateway)

| Concurrency | TTFT p50 / p95 / p99 | ITL p50 / p95 | Output Throughput | Request Rate |
|---:|---|---|---:|---:|
| **c=1** | 530.7 ms / 559.9 ms / 561.7 ms | 24.2 ms / 27.1 ms | 39.2 tok/s | 0.15 req/s |
| **c=4** | 696.2 ms / 1515.5 ms / 1515.6 ms | 48.3 ms / 59.9 ms | 71.6 tok/s | 0.31 req/s |
| **c=8** | 14152.5 ms / 16822.6 ms / 17717.8 ms | 50.7 ms / 66.1 ms | 71.1 tok/s | 0.30 req/s |

<!-- BEGIN generated measured from recipe.yaml - edit recipe.yaml and run kit/render.py -->
| Phase | Concurrency | Decode tok/s (median per stream) | Aggregate tok/s | TTFT p50 |
|---|---|---:|---:|---:|
| prose | 1 | 49.28 | 49.28 | 0.080 s |
| prose_long | 1 | 41.63 | 41.63 | 0.080 s |
| lail_prose | 1 | 42.74 | 42.74 | 0.080 s |
| code | 1 | 67.19 | 67.19 | 0.080 s |
| structured | 1 | 122.84 | 122.84 | 0.080 s |
| prose | 4 | 25.10 | 100.41 | 0.696 s |
| code | 4 | 33.90 | 135.60 | 0.696 s |
| structured | 4 | 72.18 | 288.71 | 0.696 s |
<!-- END generated measured -->

## API & Thinking

Port `8000` serves the DeepSeek API via `dsv41-api-gateway` (`deepseek-recipe` 0.2.0) in front of vLLM on `127.0.0.1:8001`. Set `API_GATEWAY=0` to expose vLLM directly on port `8000`.

| Route | Protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/responses` | OpenAI Responses |

- **Thinking:** Off by default. Enable per request with `"thinking": {"type": "enabled"}` (or `chat_template_kwargs`).
- **Reasoning effort:** `minimal`/`low` = 50, `medium`/`high`/`xhigh` = 75 (default when thinking is on), `ultra`/`max` = 100.
- **Fallback:** vLLM-only fields (`structured_outputs`, `guided_*`, `prompt_logprobs`, etc.) pass through to vLLM automatically (`x-dsv41-gateway: fallback`; set `DSV41_GATEWAY_STRICT=1` to disallow fallback).
- **Concurrency:** `MAX_NUM_SEQS=128` (vLLM's `SchedulerConfig.DEFAULT_MAX_NUM_SEQS`; override it to shrink the per-request buffers), `MAX_MODEL_LEN=500000`, `MAX_NUM_BATCHED_TOKENS=8192` (`2048` is the override for long-prompt-heavy workloads). Targeted CUDA graphs default to `DSV41_GRAPH_CONCURRENCY=1-4`; C8 and C16 are served with no concurrency cap and run eager by default. To capture exact C8/C16 graphs, use the tiered draft schedule that keeps the verify width at or below 32 rows and set `DSV41_GRAPH_CONCURRENCY=1-4,8,16`. Other batch sizes bucket to the next captured size or run eager. Read unified memory with `free -h` (never `nvidia-smi`).

## Memory & KV Cache

Model weights take `96.38 GiB` resident per rank (Engram tables stay on NVMe via `DSV41_ENGRAM_DISK=1`, Vision + Aligner `925.55 MiB` load on demand via `DSV41_VISION_LAZY_LOAD=1` and free immediately after encoding, and Engram `W_kv` collapses 5x via `DSV41_ENGRAM_WKV_COLLAPSE=1`). Combined with packed KV groups (`DSV41_KV_PACKED_GROUPS=1`), in-process headless worker (`DSV41_HEADLESS_INPROC=1`, reclaiming `1.12 GiB` on `spark2`), CUDA-clean Zygote CoW fork (`DSV41_STARTUP_ZYGOTE=1`), `MM_PROCESSOR_CACHE_GB=0.25`, and post-load/post-capture memory trimming, **`6.0 GiB`** (`KV_CACHE_MEMORY=6442450944`) is the default verified swap-free lossless FP8 KV budget:

| `KV_CACHE_MEMORY` | KV Tokens (500K ctx) | 500K Concurrency | Min `MemAvailable` (`spark1 / spark2`) | Soak Result |
|---|---:|---:|---|---|
| **`6.00 GiB` (`6442450944`, default)** | **`2,278,965`** | **`4.56×`** | **`4.28 / 3.85 GiB`** | **PASS (4x256K soak, 0 preemptions, 0 B `spark2` swap-out)** |

The earlier `8.0 GiB` default and its `3,038,615`-token row came from the 1017-era `e22-perf7` pack, which was about `2.6 GiB` lighter per rank. The 1214 pack is heavier, and the exact planner plus the `e23-1214` boot evidence in `docs/KV_CAPACITY_AUDIT.md` put the 1214 swap-free point at `6.0 GiB`; `8.0 GiB` is not safely reachable in this image, and `6.5` to `7.0 GiB` remains a plausible next target only after the lazy-vision reclaim is soaked. The only lossless capacity increase available without an image change is `MAX_NUM_BATCHED_TOKENS=4096` (`2,777,314` tokens at `6.0 GiB`, `+21.87%`, exact planner; boot-confirmed), or `2048` (`3,118,253`, `+36.83%`), at the cost of prefill chunking. A 4.0 GiB / 4096 run (2026-12-19) measured 4K/16K/64K `pp_novel` at 2,801/4,012/4,463 tok/s (+3.3%/+7.8%/+4.4% vs the 6.0 GiB / 8192 baseline) when the mid-prefill empty-cache release was disabled with `DSV41_PREFILL_EMPTY_CACHE_TOKENS=0`. With the default empty-cache release enabled, the same 64K request crashed after 15 mid-prefill `empty_cache` releases, not because of the just-in-time indexer/rope kernels. The 4096 option must therefore be paired with `DSV41_PREFILL_EMPTY_CACHE_TOKENS=0` at low memory; `run.sh` prints a warning when `MAX_NUM_BATCHED_TOKENS` is at most 4096 and the mid-prefill empty cache is still enabled. The 6.0 GiB / 8192 default with the default empty-cache behavior remains the verified baseline, and the 1017 evidence put 2048 at -28% prefill at 16K.

At the same 4.0 GiB / 4096 point with `MAX_NUM_SEQS=16`, the API gateway, `DSV41_DSPARK_PER_BATCH_DRAFT=0`, and the empty-cache release off, the c23 200-token benchmark (3 runs, all four phases, concurrency 1/4/8/16) measured C1 greedy prose 50.76 tok/s (+3.0% vs 49.28), C1 structured 124.57, C1 prose_long 45.29, C1 code 72.65; C4 prose 91.17 (-9.2%), C4 structured 303.17 (+5.0%), C4 prose_long 100.90 (+8.7%), C4 code 155.08 (+14.4%); C8/C16 prose 121.53/189.56, structured 402.00/758.68, prose_long 123.10/195.90, code 191.09/300.43. The C4 four-phase sum is 650.32 vs 617.52 (+5.3%). The c19/c20 C1 cells (42.66-43.59) ran 128 tokens, not the 200-token baseline cell; the 200-token C1 is above. The C4 prose and C1 L.A.I.L cells (40.46 vs 42.74, -5.3%) remain below. A focused 5-run repeat (c24) gave C1 prose 53.63 (+8.8% vs 49.28) and C4 prose 95.71 (-4.7% vs 100.41); L.A.I.L 41.81 (-2.2% vs 42.74). The C1 prose is robustly above; C4 prose and L.A.I.L remain below. At `MAX_NUM_SEQS=4` the same 5-run point gave C4 prose 100.55 (+0.1% vs 100.41) and C1 L.A.I.L 44.63 (+4.4% vs 42.74), but C1 prose 47.57 (-3.5% vs 49.28); the C8/C16 cells require max16, where C4 prose and L.A.I.L remain below. At max16 with `DSV41_DSPARK_PER_BATCH_DRAFT=1` (c26), C1 prose 45.49 (-7.7%), C4 prose 98.81 (-1.6%), L.A.I.L 42.72 (-0.05%): per-batch 1 improves C4 prose and L.A.I.L but drops C1 prose below baseline, while per-batch 0 keeps C1 prose at 53.63 and leaves C4 prose and L.A.I.L below. At 3.0 GiB / 4096 / max16 with the tiered schedule (1-2:5,3-4:3,5-8:2,9-16:1), `DSV41_GRAPH_CONCURRENCY=1-4,8,16`, per-batch 1 and direct (no gateway), the c27 200-token prose run (3 runs) measured C1 52.10 (+5.7% vs 49.28), C4 121.43 (+20.9% vs 100.41), C8 151.54 (+24.7% vs the c23 eager 121.53), C16 194.98 (+2.9% vs 189.56). The C8/C16 graphs captured (51 graphs, 1.71 GiB, 6 s); the tiered C4 k=3 closes the C4 prose cell. C1, C4, C8/C16 and the C1 L.A.I.L were above at this point: the same tiered 3.0 GiB c28 run measured L.A.I.L 43.90 (+2.7% vs 42.74). All decode cells are above at the tiered 3.0 GiB point. KV at 3.0 GiB is 1,388,657 tokens. At 5.0 GiB / 4096 with max16, per-batch0, 17 C1/C4 graphs, C8/C16 eager, no gateway and no image, the c29 validation reports 2,314,421 tokens (+1.6% vs 6.0 GiB 2,278,965) and 93 s startup. C1 prose 52.03 (+5.6%), structured 122.25 (-0.5% vs 122.84), prose_long 44.97 (+8.0%), code 67.68 (+0.7%), L.A.I.L 44.16 (+3.3%); C4 prose 120.58 (+20.1%), structured 302.31 (+4.7%), prose_long 102.00 (+9.9%), code 158.52 (+16.9%); C8 prose 111.34 and C16 prose 180.44, lower than the c23 eager 121.53/189.56; C8/C16 structured 395.20/759.27, prose_long 122.76/197.18, code 187.29/306.80. 4K/16K prefill was 2,789/4,005 tok/s (+2.9%/+7.6%). The 16K prefill left 116 MiB available; 64K was not run; 5.0 GiB is the current-host KV ceiling, not the 6.0 GiB target. A second 5.0 GiB run (c30) measured C1 prose 48.32 (-1.9%), C4 prose 95.02 (-5.4%), C1 structured 123.70 (+0.7%), C1 code 73.37 (+9.2%), C1 prose_long 44.80 (+7.6%); C4 structured 301.35 (+4.4%), C4 prose_long 98.72 (+6.4%), C4 code 149.81 (+10.5%); C8 prose 118.88, C8 structured 405.30 (+0.8%), C16 prose 186.61, C16 code 324.53 (+8.0%). The 5.0 GiB C1/C4 prose cells vary widely between c29, c30 and c31 (C1 52.03 / 48.32 / 53.80; C4 120.58 / 95.02 / 102.48); 5.0 GiB is the current-host KV ceiling, not a stable decode point. The c31 5-run medians were C1 53.80 (+9.2%) and C4 102.48 (+2.1%), both above baseline. A 6.0 GiB / 4096 eager run (c32, no CUDA graphs, no image, no gateway) reports 2,777,314 tokens (+21.9% vs the 6.0 GiB / 8192 baseline 2,278,965), with 939 MiB MemAvailable, but C1/C4 fall below baseline: C1 prose 45.57 (-7.5%), structured 112.75 (-8.2%), prose_long 40.69 (-2.3%), code 58.24 (-13.3%); C4 prose 86.23 (-14.1%), structured 254.69 (-11.8%), prose_long 90.01 (-3.0%), code 145.10 (+7.0%). C8 prose 120.54, structured 405.92, prose_long 116.60, code 182.94; C16 prose 200.30, structured 759.47, prose_long 190.19, code 310.28. The 6.0 GiB run did not test 64K prefill, vision or the gateway. A 6.0 GiB / 4096 graph 1-2 run (c33, no image, no gateway) raises C1/C4 but remains mixed: C1 prose 49.07 (-0.4%), structured 128.43 (+4.6%), prose_long 44.29 (+6.4%), code 66.76 (-0.6%); C4 prose 105.65 (+5.2%), structured 265.81 (-7.9%), prose_long 90.04 (-3.0%), code 162.35 (+19.8%); C8 prose 120.39, structured 410.74, prose_long 117.78, code 191.54; C16 prose 183.61, structured 751.70, prose_long 191.75, code 286.50. MemAvailable was 641 MiB; 64K, vision and gateway were not tested. A 5-run c34 repeat at the same 6.0 GiB graph 1-2 point gave C1 prose median 53.10 (+7.7%) and C4 prose median 95.71 (-4.7%): C1 prose is above baseline, C4 prose is still below. The c33/c34 6.0 GiB C1/C4 cells vary across runs. A 6.0 GiB / 4096 graph 1-2 prefill run (c35, no image, no gateway) measured 4K `pp_novel` 2,814.5 tok/s (+3.8% vs 2,711) and 16K `pp_novel` 4,000.0 tok/s (+7.5% vs 3,721), with 2.1 GiB available at 4K. 64K was not tested in c35; the 6.0 GiB 4K/16K prefill is above baseline. A 6.0 GiB / 4096 graph 1-2 run with DSV41_PREFILL_EMPTY_CACHE_TOKENS=0 (c36) tested 4K/16K/64K: 4K 2,773.2 (+2.3%), 16K 4,010.75 (+7.8%), 64K 4,433.35 (+3.8%), with 1.8 GiB available at 64K; 64K is now tested at 6.0 GiB. A 6.0 GiB / 4096 graph 1-2 vision smoke (c37, solid red 64x64) returned `Red` with 417 MiB available; the 6.0 GiB vision path works. The 6.0 GiB gateway remains untested. A 6.0 GiB / 4096 graph 1-2 gateway run (c38) completed 4K/16K/64K prefill: 2,806.3 / 3,995.55 / 4,408.85 tok/s (+3.5% / +7.4% / +3.2%), with 1.8 GiB available after the benches. The 6.0 GiB vision and gateway are now validated; 8192 chunks at 6.0 GiB / 4096 are not. A 6.0 GiB / 4096 run with MAX_NUM_BATCHED_TOKENS=8192 (c39) gave 4K/16K/64K prefill 2,775.7 / 4,165.05 / 4,658.9 tok/s (+2.4% / +11.9% / +9.0%), with 1.2 GiB available after. 8192 chunks at 6.0 GiB / 4096 are now tested, but they cost 0.5M KV: c39/c40 report 2,278,965 tokens while the 4096-token chunks (c36/c38) keep 2,777,314; the 8192-chunk prefill gain is a tradeoff, not free. The c40 gateway 8192-token chunks gave 4K/16K/64K 2,780.95 / 4,157.3 / 4,660.45 with 2,278,965 KV. The 6.0 GiB vision/gateway were validated at 4096 chunks. A 6.0 GiB / 4096 graph 1-2 max4 run (c41, 5-run prose) gives C1 52.48 (+6.5%) and C4 101.22 (+0.8%) with 2,777,314 KV, while max16 C4 is 95.71. A full c42 max4 sweep shows the max4 C4 is not stable: C4 prose is 91.11 in the 3-run c42 (c41 5-run 101.22); c42 has C1 all above (prose 51.49, structured 123.46, prose_long 45.50, code 68.44) but C4 prose/structured below (91.11 / 263.70) and C8/C16 below (prose 117.73 / 134.25). The 6.0 GiB max4 point is not a clean C4/C8/C16 decode point. A 5-run c43 max4 sweep confirms C1 all above (prose 52.43, structured 123.31, prose_long 43.78, code 72.52), C4 prose/structured/prose_long below (92.86 / 263.68 / 90.06), C8 prose 115.78, C16 prose 137.37 and 2,777,314 KV; max4 C4 remains unstable (c41 101.22, c42 91.11, c43 92.86). A 6.0 GiB / 8192 BF16-KV run (c44) gives served KL 0.018084 (FP8 KV 0.018067) and dnll +0.002707 (FP8 +0.003078), with KV about 1.14M tokens because BF16 halves the KV. BF16 KV does not reach the strict quality floor; the 2.78 bpw weight quant is the dominant error. The strict floor needs a higher-bpw weight quant or a relaxed quality definition. A 5.0 GiB / 4096 graph 1-2 gateway run (c45) completes 4K/16K/64K prefill at 2,765.2 / 4,006.35 / 4,439.1 tok/s (+2.0% / +7.7% / +3.9%) with 2,314,421 KV; 64K is now tested at 5.0 GiB with the gateway. A 5.0 GiB / 4096 graph 1-2 gateway 5-run prose (c46) gives C1 52.10 (+5.7%) and C4 94.78 (-5.6%) with 2,314,421 KV; the 5.0 GiB gateway C4 is below baseline, while the no-gateway c31 5-run C4 was 102.48. The c36 6.0 GiB / 4096 graph 1-2 no-gateway boot reached readiness in about 91 s (run start 16:09:36 to run.sh rc 16:11:07), below the 95.5 s baseline and the 93 s 5.0 GiB result. C1 prose prompt TTFT was 138 ms vs the 170 ms baseline; short-prompt TTFT was 55.3 ms for `Hello` and 100.4 ms for `What is 17*19?` against the 80.1 ms baseline. Cold startup was 99 s, not a win, and the 4.0 GiB KV count is 1,851,529, below the 6.0 GiB baseline. C8/C16 ran eager at 4.0 GiB; the tiered 3.0 GiB point captures them (c27).

`PREFIX_CACHE_RETENTION_INTERVAL` is not a KV planner input: the installed planner returns the same `2,278,965` tokens for `0`, `4096`, and `8192`. The earlier `3.67M` / `4.61M` token figures are removed pending a runtime soak. `DSV41_NVME_KV_OFFLOAD=1` remains optional and is not part of the verified capacity table.

## Reference & Advanced Usage

<details>
<summary>Manual image build, pack download, and quality evaluation commands</summary>

If you prefer to pre-stage the pack or image manually instead of letting `./run.sh` handle it:

```bash
# 1. Download the 2.780 bpw pack (~383 GiB; keep xet enabled)
unset HF_HUB_DISABLE_XET
export HF_XET_HIGH_PERFORMANCE=1
hf download sfxnz/DeepSeek-V4.1-Flash-1214-EXL3 --revision 72eafca558ce82ae241ee81e9937a64e843ce26c

# 2. Build the full image from scratch (or layer Dockerfile.e23 on e22-perf7)
docker pull vllm/vllm-openai:deepseekv41-flash-0909@sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58
docker build -f docker/Dockerfile -t dsv41-flash-exl3-sm121:e23-1214 docker
# Layered upgrade from e22-perf7:
# docker build -f docker/Dockerfile.e23 -t dsv41-flash-exl3-sm121:e23-1214 docker
```

Quality and API parity gates:

```bash
# Full quality eval against vLLM directly (port 8001)
python3 tests/quality_eval.py --full --url http://127.0.0.1:8001 --out /tmp/q.json

# DeepSeek API parity suite against gateway (port 8000)
python3 tests/quality_eval.py --api

# Isolated prefill/decode micro-bench
benches/micro.sh --contexts 4096 16384 65536 --runs 2
```

</details>

<details>
<summary>All serve defaults (generated from recipe.yaml)</summary>

<!-- BEGIN generated defaults from recipe.yaml - edit recipe.yaml and run kit/render.py -->
| Setting | Value |
|---|---|
| Image | `dsv41-flash-exl3-sm121:e23-1214` |
| Model | `sfxnz/DeepSeek-V4.1-Flash-1214-EXL3` revision `72eafca558ce82ae241ee81e9937a64e843ce26c` |
| `--tensor-parallel-size` / `--nnodes` | 2 / 2 |
| `--max-model-len` | 500000 |
| `--max-num-seqs` | 128 |
| `--max-num-batched-tokens` | 8192 |
| `--kv-cache-dtype` | `fp8` |
| `--kv-cache-memory` | 6442450944 |
| KV cache groups | packed, one layer-pattern repeat per group (`DSV41_KV_PACKED_GROUPS=1`, vLLM PR #60996): 50 groups on 46,080-byte blocks; `0` restores the image's 18 groups on 138,240-byte blocks |
| `--quantization` | `exl3` |
| Engram | disk (`DSV41_ENGRAM_DISK=1`) |
| `--block-size` | 64 |
| `--prefix-cache-retention-interval` | 4096 (sliding-window prefix-cache checkpoint every 4096 tokens; vLLM's default 0 keeps only the replay boundary) |
| Speculative | DSpark (`SPEC=dspark`): uniform `k=5` (`NUM_SPECULATIVE_TOKENS_PER_BATCH=0`) with adaptive verify `DSV41_DSPARK_ADAPTIVE=1` (TAU 0.15) and Blackwell zero-padding MXFP4 MoE GEMV `DSV41_DSPARK_MXFP4_GEMV=1`. `DSV41_DSPARK_PER_BATCH_DRAFT=1` (default) always filters the draft FULL graphs to the captured target widths, even under uniform k, and uses per-batch draft widths when tiers are set. Set `NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3` for the lower-ITL C4 prose Pareto point, or `1-2:5,3-4:3,5-8:2,9-16:1` to keep the verify width at or below 32 rows (`P2B_WIDE_ROWS`) through C16 and keep the DSpark MXFP4 GEMV at or below 32 rows; the last tier's k holds for all larger batch sizes |
| CUDA graphs | `FULL_AND_PIECEWISE`, capture sizes {1} ∪ {s·k, s·(k+1)} for the priority concurrency list `DSV41_GRAPH_CONCURRENCY=1-4` (default 1-4) capped at `--max-num-seqs` plus optional short-prompt graph `DSV41_SHORT_PROMPT_GRAPH_SIZE=0`: at uniform k=5 the default capture list is `[1,5,6,10,12,15,18,20,24]` (target FULL decode sizes `{6,12,18,24}`, routing `T >= 25` to eager `moe_prefill_tc_fp8`), and C8/C16 run eager. To capture exact C8/C16 graphs, set the tiered schedule above and `DSV41_GRAPH_CONCURRENCY=1-4,8,16`; uniform k=5 at C8/C16 has verify widths 48/96, above `P2B_WIDE_ROWS=32`, and is not a valid capture target (the EXL3 lock-buffer fallback is illegal inside capture). With per-batch tiers the capture sizes also add s·(k_c+1) for every tier k_c that can apply at c >= s. Uncaptured sizes bucket to the next captured size or run eager without capping concurrency (`ENFORCE_EAGER=0`, `DSV41_ALLOW_CUDA_GRAPHS=1`) |
| Engram prefetch / census / gather | `DSV41_ENGRAM_PREFETCH=1` `DSV41_ENGRAM_CENSUS=1` `DSV41_ENGRAM_GATHER_V2=1` |
| Engram prefill read-ahead | `DSV41_ENGRAM_WILLNEED=1` (gv2 calls with >= 512 rows fadvise their pages before the preadv loop) `DSV41_ENGRAM_PREFILL_AHEAD=1` (the next chunk's rows are read on 8 threads while the current chunk computes, and used only where they match the GPU's hash ids; `DSV41_ENGRAM_ASYNC_CHUNK0=1` default overlaps uncovered chunk-0 Table 0 with Layer 0 and Table 1 with Layers 0..13) `DSV41_ENGRAM_PREFILL_DIRECT=1` (512B O_DIRECT + Linux AIO QD=64 + in-block dedup for cold prefill rows, leaving page cache untouched; `0` restores buffered RWF_NOWAIT+DONTNEED) |
| lm_head | BF16 default (`DSV41_LMHEAD_MXFP8=1`), or online-quantized MXFP8 when `DSV41_LMHEAD_MXFP8=1` on source BF16 `head.weight` |
| Post-Dec-4 Qwen4 ports | `DSV41_ENGRAM_CG_OVERLAP=1` (in-CUDA-graph Engram AIO wait-copy), `ASYNC_SCHEDULING=1` (A/B toggle), NCCL 2.31.2 (`_NcclConfig23100`), `--mm-processor-cache-gb 0` on rank != 0 (`+256 MiB` spark2) |
| Weight-load stream feed | `DSV41_STREAM_FEED=1` `DSV41_ODIRECT_LOAD=1` `DSV41_ODIRECT_COLOAD=1` `DSV41_FAST_LOAD=1` `DSV41_DIRECT_LOADER=1` (striped 2-node 4K-aligned pinned 128 MiB O_DIRECT + direct-CUDA RoCE co-load with C++17 direct-slot EXL3 scatter: 18.87 GB/s = 99.3% of 19.0 GB/s SOL, 0 safe_open fallbacks; `DSV41_ODIRECT_COLOAD=0` reads every shard locally) |
| Decode levers | `DSV41_WOA_PREPACK=1` (needs the `dsv41-flash-exl3-sm121:e23-1214` o_proj stage) `DSV41_DSPARK_SPARSE_MARKOV=1` `DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024` `DSV41_DSPARK_MXFP4_GEMV=1` `DSV41_DSPARK_PER_BATCH_DRAFT=1` |
| Round-3 kernel bundle | `DSV41_P2B_COOP=2` (coop dataflow MoE kernel widened to `P2B_WIDE_ROWS=32` in `dsv41-flash-exl3-sm121:e23-1214`) `DSV41_DENSE_GEMV=1` (`engram_wkv_tp`, `wo_b`, `wo_a M<=20`, `shared_down M<=24`) `DSV41_MHC_DET_SPLITS=16` (`T<=32`) `DSV41_ENGRAM_NATIVE_STAGE=1` (`DSV41_ENGRAM_NATIVE_MAX_TOKENS=32`, threaded for `n>=16`) `DSV41_ENGRAM_EARLY_HASH=1` `DSV41_ATTN_T2R_DEDUP=1` `DSV41_SWA_META_FUSED=1` `DSV41_SWA_META_BATCHED=1` `DSV41_MOE_PREP_FUSED=1` `DSV41_CANDIDATE_MASK_BOUNDED=1` `DSV41_INDEXER_WP_GEMV=1` (set one to `0` to turn it off) |
| KP add-ons (round 35, on since perf2) | `DSV41_PM_QOS_US=20` (a CPU wake-up latency request through `/dev/cpu_dma_latency`, host-wide while the serve runs) `DSV41_ENGRAM_WKV_TP=1` (Engram wkv column-parallel, half the rows per rank) `DSV41_MHC_DET_OVERLAP=1` (det mHC prenorm GEMM + sinkhorn under the next all-reduce); `0` turns one off |
| Prefill MoE | `DSV41_MOE_PREFILL_TC=1` `DSV41_MOE_PREFILL_BF16_OUT=1` `DSV41_MOE_PREFILL_FP8=1` (tensor-core EXL3 routed-MoE kernel with fused Cauchy-Schwarz per-row FP8 E4M3 `m16n8k32` v4 gate/up and down kernels, 2-CTA/SM occupancy, L2-slab pre-rotation, and Blackwell hardware bf16x2 `REDG` output epilogue for calls of >= 9 rows, prebuilt in `dsv41-flash-exl3-sm121:e23-1214`; self-checked and verified against the stock path at boot; `DSV41_MOE_PREFILL_FP8=0` restores fp16 `m16n8k16`, `DSV41_MOE_PREFILL_TC=0` restores stock `exl3_moe` / fat path) |
| Startup & UMA hygiene | `DSV41_ENGRAM_TOKMAP_CACHE=1` (disk-cached compressed Engram token map), `DSV41_APISERVER_PREWARM=1` (background APIServer prewarm + deferred `freeze_gc_heap`), `DSV41_POST_LOAD_TRIM=1` (post-load + post-capture `gc.collect()` + `malloc_trim(0)`), `DSV41_STARTUP_ZYGOTE=1` (CUDA-clean forkserver zygote), `DSV41_FAST_KV_PLANNER=1` (memoized KV planner), `DSV41_BOOT_SELFTEST_CACHE=1` (content-addressed boot self-test cache), `DSV41_HEADLESS_INPROC=1` (in-process follower worker), `DSV41_VISION_RANK0_ONLY=0` + `DSV41_VISION_LAZY_LOAD=1` (on-demand O_DIRECT Vision + RoCE broadcast), `DSV41_ENGRAM_WKV_COLLAPSE=1` (5x Engram W_kv key collapse) |
| Prefill mHC fusion | `DSV41_MHC_PREFILL_FUSED=1` (bit-exact fused `mhc_prefill_mega` + `li_mega` + `post_only`/`li_only` + Sinkhorn coef cubin for eager prefill T >= 25, prebuilt in `dsv41-flash-exl3-sm121:e23-1214`; zero TileLang JIT on warmup; self-checked bitwise at boot; `0` = stock TileLang) |
| Decoder replay (CED prefill skip) | `DSV41_DECODER_REPLAY_ROWS=2670`: in eager prefill steps layer 20 writes its KV for every row and layers 20-39 run on kept rows only: W >= 2414 keeps each prompt's last W rows (exact), 128 keeps each chunk's last 128 rows (the upstream/DeepSeek approximation), 0 is off; SWA blocks of skipped rows stay out of the prefix cache, so a later prompt reuses a trimmed prompt's KV only if it diverges no earlier than 64 tokens before the prompt's last 128-token boundary (with the prefix-end fallback), or at a shared-prefix junction: the second request sharing a system prompt keeps up to 2542 more decoder rows ending there and the third hits it, as with stock e15 |
| Prefix-end fallback | `DSV41_PREFIX_END_FALLBACK=1`: SWA groups also keep the prefix-cache tail one 128-token hit unit below each prompt end (and shared-prefix junction), so every resend or follow-up that diverges at the prompt end hits within 192 tokens; e15 alone misses for about half of all prompt lengths (0 = stock) |
| Prefix reply retention | `DSV41_PREFIX_REPLY_RETAIN=1`: SWA blocks filled during decode enter the prefix cache as they fill, so a follow-up that repeats the assistant reply verbatim hits within 192 tokens of the shared end instead of prefilling the reply again (0 = stock) |
| Prefill sharing | `DSV41_SCHED_PREFILL_CAP=2048` `DSV41_SCHED_DECODE_STEPS=1`: while the scheduler holds more than one request, each prefilling request takes at most CAP tokens per step and STEPS decode-only steps follow each step that carried prefill, so the other sessions keep decoding through a long prefill; a request alone in the scheduler is scheduled as stock (0 = stock) |
| NCCL AR-tail set | `HCA=rocep1s0f1,roceP2p1s0f1` `NCCL_CROSS_NIC=0` `NCCL_BUFFSIZE=1048576` `NCCL_LL128_BUFFSIZE=262144` `NCCL_PROTO=^LL128` `NCCL_MAX_NCHANNELS=8` `DSV41_NCCL_EAGER_TWIN=1` `DSV41_NCCL_GRAPH_MAX_CTAS=4` (split NCCL communicators: 4-CTA graph comm for decode, 8-CTA eager comm for prefill) |
| Memory hygiene | `DSV41_DROP_PAGE_CACHE=1` `DSV41_INDEXER_PREFILL_FACTOR=1` `DSV41_INDEXER_EXPANDED_TABLE_LAZY=1` `DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192` `DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4` `DSV41_PREFILL_EMPTY_CACHE_HOLD=1` (no release while a prompt is in flight unless MemAvailable < `DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB=3` GiB or the held pool grows more than `DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB=150` MiB beyond what the steps' peak need explains) `DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1` (those MemAvailable rules count the free pages on the kernel's per-CPU lists) `DSV41_FAT_SCRATCH_SHARED=1` (one vllm_exl3 fat-expert scratch set) `DSV41_MODEL_LOOP_RELEASE=1` `DSV41_ATTN_OUT_DEFER=1` `DSV41_ENGRAM_POST_INPLACE=1` (prefill transient cuts, bit-identical) `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256` |
| Tokenizers / tools / reasoning | `deepseek_v41` |
| Vision | on (`LANGUAGE_MODEL_ONLY=0`) |
| `--mm-encoder-tp-mode` | data |
| `--mm-processor-cache-gb` | 0.25 (vLLM default 4, mirrored in the API server and EngineCore on the head) |
| 16-bit grayscale images | scaled to 8-bit by 1/257, as the DeepSeek API does (`DSV41_IMAGE_16BIT_GRAY=1`); Pillow alone clamps them to 255, almost white (0 = stock) |
| Default thinking | `thinking=false`, no default effort: a request that turns thinking on without `reasoning_effort` gets `high` (75), the DeepSeek API default |
| `tool_choice: none` | renders no tools (`--exclude-tools-when-tool-choice-none`), as the DeepSeek API does |
| Structured outputs | xgrammar, pinned (`--structured-outputs-config '{"backend":"xgrammar"}'`): under `auto` the first structured request fixes the engine's only backend, and a `json_schema` that falls back to guidance makes every later required or named `tool_choice` fail until restart; a schema xgrammar cannot compile is a 400 instead |
| Stop strings | up to 16 per request (`VLLM_MAX_STOP_STRINGS=16`, the DeepSeek API's limit; at vLLM's default of 4, a fifth stop string is a 400) |
| Usage | `prompt_tokens_details.cached_tokens` (`--enable-prompt-tokens-details`); on `/v1/messages`, cached tokens move from `input_tokens` to `cache_read_input_tokens` |
| API gateway | on (`API_GATEWAY=1`): `dsv41-api-gateway` on the head (no GPU, `--memory 3g`, `--restart on-failure:3`) serves the DeepSeek API (deepseek-recipe 0.2.0: Chat Completions, Anthropic Messages, Responses) on port 8000, in front of vLLM on `127.0.0.1:8001` (`VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1` and `--max-logprobs 21` on both ranks); a request the API rejects or one with a vLLM-only field goes to vLLM unchanged (`x-dsv41-gateway: fallback`); `API_GATEWAY=0` serves vLLM on `0.0.0.0:8000` without either |
| Gateway options | `DSV41_GATEWAY_STRICT=0` (1: the API's error instead of the vLLM fallback) `DSV41_GATEWAY_BLOCK_PRIVATE_URLS=0` (1: refuse image URLs that resolve to loopback, private, link-local, multicast or reserved addresses, redirects included) |
| deepseek-recipe wheel | the PyPI wheel pinned by URL and sha256 in recipe.yaml (`GATEWAY_WHEEL_URL`, `GATEWAY_WHEEL_SHA256`), fetched on the head at the first gateway boot (never with `SKIP_DOWNLOAD=1`; a wheel already in `~/.cache/dsv41-gateway/` is used) and sha256-checked before it is unpacked there |
| Post-ready | engagement audit of both ranks' logs and the gateway's (`AUDIT=warn`; `strict` fails the boot, `off` skips), then greedy, t=0.7, ~3k/~1k/~300-token nonce prefill and small-image warmup requests through port 8000 (`WARMUP=1`) |
| API | `http://<head>:8000/v1` |
| Container | `dsv41-flash-exl3` (vLLM, both nodes), `dsv41-api-gateway` (API gateway, head) |
| Master port | 29524 |
<!-- END generated defaults -->

</details>

<details>
<summary>How the 2.780 bpw pack was made & how to rebuild it</summary>

Only the routed experts (40 layers x 384) are re-encoded from source MXFP4 to per-expert mixed-K EXL3 MCG trellis (`K in {2, 3, 4}`, mean `2.779991 bpw`) using ExLlamaV3 `v1.7.4` (`scaled_hessian=True`, `sigma_reg=0.010`) with 2-stage on-manifold activation Hessians (`534,456` calibration tokens). Dense/attention/shared/indexer weights stay source MXFP8, `head.weight` (`lm_head`) stays source BF16 on disk (with online MXFP8 toggle `DSV41_LMHEAD_MXFP8=1`), DSpark drafter weights stay source MXFP4, and Engram tables stay FP8 on NVMe.

Served KL against the native unquantized 1214 model (`tools/served_kl.py`, `102,503` tokens): **0.018067 nats/token** overall (`95.98%` top-1 agreement; Math `0.00611`, Code `0.00698`, Tool calls `0.00586`, Structured `0.00136`).

To rebuild the pack from scratch (2x Spark using `quant174`):

```bash
python3 tools/download_official.py
python3 tools/calib/data/build.py --out <data dir>/calib
python3 tools/build_pack_1214.py plan --alloc <alloc_expert_2.780.json> --hessian-mode real
python3 tools/phase_c.py split --alloc <alloc_expert_2.780.json>
# Run phase_c.py run on spark1 and spark2, then assemble:
python3 tools/build_pack_1214.py assemble --node spark1 --out <out dir> \
  --src ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe
```

</details>

## Licenses and credits

See [NOTICE](NOTICE) for full third-party attribution and upstream license notices.

| Component | Source / Pin | License |
|---|---|---|
| Recipe scripts, patches, harnesses | This repository (`LICENSE`) | MIT |
| Source model weights | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `8108c1f477ea07125394e8be834696f6f9b13cfe` | MIT |
| EXL3 weight pack | [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3) @ `72eafca558ce82ae241ee81e9937a64e843ce26c` | MIT |
| Base container & vLLM backports | `vllm/vllm-openai:deepseekv41-flash-0909` (`sha256:d84a1232...`, `v0.1.dev20904+g179dd0fa9`); [vllm-project/vllm](https://github.com/vllm-project/vllm) PR #60996, PR #74276 (`3c1f1a8afc`), PR #75792 (`5ca00bf9...`), PR #73873 / issue #73872 (`5cce60f8...`), v0.32rc1, CED replay, `fused_inv_rope_fp8_quant.py`; tool-parser runtime port in `docker/patch/parser_toolcalls.py` | Apache-2.0 (vLLM) + NVIDIA CUDA EULA |
| `vllm-exl3` plugin & p2b kernels | [vcruz305/vllm-exl3](https://github.com/vcruz305/vllm-exl3) @ `d3cfd394920360d69f820d2dc96f8292a9e10283` | AGPL-3.0-only (network-serving source obligation applies to patched builds) |
| `exllamav3` kernels & headers | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) @ `5be886578ec80324c2c715269387be2058724b6e` (serve) / `813d9d3f13` (`v1.7.4` quant) | MIT (Copyright (c) 2025 Turboderp) |
| FlashInfer (`mm_mxfp8` cuDNN & `sparse_mla_sm120/prefill_kernel.cuh`) | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) `v0.6.18` @ `39c024e2b5a17679ce442c7a31fd10e13e07df2b` (`mla_prefill_fused_f8.{cuh,cu,py}`) | Apache-2.0 + NVIDIA BSD-3-Clause |
| `deepseek-recipe` API gateway wheel | [deepseek-ai/deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) `0.2.0` (`sha256:7c31fa6e...`) | MIT |
| Vendored eval suites | GSM8K (OpenAI), MMLU (Hendrycks et al.), Project Gutenberg (`tests/quality/README.md`) | MIT / Public Domain |

Community inspirations and algorithmic references credited in `NOTICE`: [Snowflake ArcticInference](https://github.com/snowflakedb/ArcticInference) (`aca5d9a8a62474035c15d114d40a01abc8c94b51`, Apache-2.0) and Blumer et al. (1985) for Suffix Automaton speculative drafting, MiaAI-Lab (post-load shard page-cache drop and prefix-cache retention interval observations on GB10 UMA), and Tech2Wild / Kai (disk-backed Engram safetensors read pattern).
