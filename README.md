![DEEPSEEK V4.1 · Flash 1214 / 2.780 bpw EXL3 / vLLM / 2× DGX Spark](assets/hero.svg)

[Recipes](https://github.com/sfxnz/spark-recipes) · [Fit Explorer](https://huggingface.co/spaces/sfxnz/dgx-spark-fit-explorer) · [Weights](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3) · [X](https://x.com/sfxnz)

# DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Spark

Serve [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) across two NVIDIA DGX Spark (GB10) nodes at tensor-parallel 2 using vLLM, DSpark speculative decoding, and the full DeepSeek API gateway (Chat Completions, Anthropic Messages, OpenAI Responses, tool calls, vision, reasoning).

- **Weight pack:** [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3) @ `72eafca558ce82ae241ee81e9937a64e843ce26c` (`main`, 2.780 bpw per-expert mixed-K {2,3,4} EXL3 MCG routed experts via ExLlamaV3 v1.7.4 `scaled_hessian=True` + on-manifold Hessians for layers 20 to 39, source BF16 `lm_head` with online MXFP8 toggle, NVMe Engram)
- **Image:** `dsv41-flash-exl3-sm121:e23-1214` | **Served model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214`
- **Ecosystem:** [Sparkline](https://github.com/sfxnz/sparkline) (companion benchmark and cluster monitoring dashboard) | [spark-recipes](https://github.com/sfxnz/spark-recipes) (DGX Spark recipe index)
- The [historical measurements](docs/BASELINE_1214.md) used an earlier build. The latest development checks used a smaller cache and missed the [source quality target](docs/PROSE_GATE.md). The 3.5 GiB default and four simultaneous 500K sessions still need end-to-end validation on this revision.

## Quick Start

**Upgrading an existing server?** Run `./stop.sh` from the checkout that started it before you upgrade. Older servers cannot send the shutdown confirmation that this version requires. Set `WORKER_HOST` to the worker's SSH destination before starting the new version.

Both nodes check memory before launch. The mapped Engram wait is off by default. Duplicate cache recycling, ordered indexing and the [compact memory profile](docs/compact.md) remain opt-in.

The default branch is `main`. When testing a pull request, check out its branch before launch. On the head node, check the memory budget on both hosts before running `./run.sh`. The historical 6 GiB KV pool can exceed the memory available on a shared head. The [memory notes](#memory--kv-cache) distinguish the planner count from tested workload sizes.

```bash
git clone https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark
export WORKER_HOST="your-worker-ssh-alias"
./run.sh
```

On the first launch, `./run.sh` performs these steps.
1. Builds `dsv41-flash-exl3-sm121:e23-1214` on the head node and streams it to the worker. The build uses the pinned base in `docker/Dockerfile` unless the cached `e22-perf7` image has the expected KV planner label. Set `AUTO_BUILD_IMAGE=0` to disable auto-build/sync.
2. Downloads the `2.780 bpw` per-expert mixed-K weight pack on both nodes via `hf` with xet enabled (`SKIP_DOWNLOAD=1` skips downloads).
3. Downloads and sha256-verifies the pinned `deepseek-recipe` 0.2.0 API gateway wheel on the head node.
4. Launches TP=2 vLLM (on `127.0.0.1:8001`) + the DeepSeek API gateway (on `0.0.0.0:8000`), audits every patch, and runs warmup.

### Prerequisites
- Two DGX Spark nodes with exclusive GPUs, Docker, and `hf` (or `huggingface-cli`) installed on both nodes.
- Passwordless SSH from head to worker (set `WORKER_HOST`) and ~450 GB free disk per node.
- Direct ConnectX link up between the two nodes. Set `HEAD_IP` to the head fabric address and `WORKER_HOST` to the worker SSH alias. The example uses `IFACE=enp1s0f1np1` and dual-rail RoCE `HCA=rocep1s0f1,roceP2p1s0f1` (`NCCL_CROSS_NIC=0`). Export those variables before `./run.sh` if your fabric differs (check active `(Up)` devices with `ibdev2netdev`).

The head supplies `ROLE=worker` to the remote process. A local launch also
selects the worker if its short hostname exactly matches the configured SSH
host after removing the optional username. For an alias, start a manual worker with
`ROLE=worker ORCHESTRATE=0` if the chosen configuration permits separate launches.
Use the same local settings to stop a manual worker. For automatic launches,
keep the recorded worker destination unchanged until both ranks have stopped.

The head uses the first IPv4 address on `IFACE` unless you set `HEAD_IP`.
The worker uses the route to that address on `IFACE`, then falls back to the
first IPv4 address on that interface. Set `HEAD_IP` on a manual worker.

### Verify and Stop

```bash
python3 smoke_chat.py
python3 smoke_vision.py
python3 bench_decode.py --phase prose --concurrency 1
```

Use the same checkout on the head node to stop both ranks and the gateway. The stop script restores custom container names from the launch record. It drains the gateway, rejects new direct requests with HTTP 503, then waits for active requests. A speculative batch can outlive the last client reply. Before signaling either rank, the script asks the engine to finish its pending batches and synchronize both devices. If the engine fails to confirm completion or `STOP_TIMEOUT` expires, admission stays closed. Check the remaining work and repeat the stop command after it finishes.

```bash
./stop.sh
```

[Reproduce 71 gateway checks, 37 vision checks and 11 parallel tool and schema checks](docs/GATEWAY_PROOF.md) on an isolated local server. The [GB10 measurements and 1214 checks](docs/GB10_1214.md) cover distinct clients through C16, measured hardware limits, image order, tools, retrieval and open quality issues.

## Performance on two DGX Sparks

[Round 48](docs/ROUND48_BREAKTHROUGH.md) measured the e23-1214 build with two GB10 GPUs. The cold prefill test used distinct text at the direct model endpoint. Startup included vision warmup.

| Historical measurement | Result |
|---|---:|
| Cold prefill at 4K, 16K, 64K and 128K | 2,951 / 4,398 / 5,000 / 4,961 tokens per second |
| Startup with warmup | 50.7 to 54.8 s |
| Packed cache per rank | 3.50 GiB, 81,555 pages including one reserved page |
| Concurrent retrieval | 4/4 exact at 47,641 input tokens per request |

The historical quick check measured 0.147926 nats per token against a reconstructed pack. Its reported difference of +0.00206 exceeds the current +0.002 limit. The [paired prose check](docs/PROSE_GATE.md) uses the released source weights and verifies each repeat. The short retrieval test does not qualify four 500,000-token sessions.

### Sampled prose

[Sparkline run 0my1qry287mk](evidence/manifest.json) requested temperature 0.8 with thinking on. This run did not log the effective temperature. The gateway served up to 256 output tokens per client. The [per-level records](evidence/0my1qry287mk.json) include token counts from the server. Per-stream rates use the arithmetic mean. Aggregate rates use the overlapping wall time.

<!-- BEGIN generated measured from recipe.yaml - edit recipe.yaml and run kit/render.py -->
| Phase | Concurrency | Decode tok/s (mean per stream) | Aggregate tok/s | TTFT p50 |
|---|---|---:|---:|---:|
| prose | 1 | 39.6 | 39.6 | 0.3178 s |
| prose | 2 | 30.4 | 59.6 | 0.3467 s |
| prose | 3 | 24.4 | 69.7 | 0.3943 s |
| prose | 4 | 20.1 | 73.1 | 0.6929 s |
<!-- END generated measured -->

### Key Blackwell sm_121a Breakthroughs

1. **Native `sm_121a` MXFP6 E2M3 (4+2-bit) + MXFP4 E2M1 Dense GEMV (`dense_gemv_mxfp6.cu`):** Single contiguous lane-aligned kblock tile with `S=2` CTA staging and PDL (`215-276 GB/s` cold DRAM = 96% BW SOL, `38.9-39.2 dB` SQNR vs BF16, saving about `2.6 GiB/rank` UMA) plus `uint4` 128B-line unpack (`255 GB/s`).
2. **Zero-Split-K CUDA BF16->FP32 Warp Router GEMV (`router_gemv_cuda.cu`):** Replaces Triton `mm_f32_split` for `M<=8` (`1.06 ms` vs `2.84 ms` = `2.68x` faster, CUDA-graph-safe) and delegates `M>=9` to cuBLAS (`0.97 ms`).
3. **cuDNN SM120 Non-2048 L2-Thrash Subtiling (`prefill_mxfp8_cudnn.py`, `prefill_cudnn_fast.py`):** Subtiles `M > 2048` into `M=2048` power-of-2 subtiles for `engram_wkv` (`3.34x`, `18.96 -> 5.55 ms`) and `wo_b` (`1.49x`), bit-exact with zero extra RAM.
4. **TP-Symmetric SWA FP8 AllGather + `qkv_a` Handoff (`mhc_prefill_rs2.py`, `prefill_cudnn_fast.py`):** Halves RoCE AllGather payload across 26 SWA layers and supports arbitrary non-256-aligned chunks via `flashinfer.block_scale_interleave`.
5. **MoE prefill.** The reference e23 build uses 64-row tiles. Set `DSV41_MOE_PREFILL_GU128=1` to request the mixed 64/128-row kernel. Mode 2 forces 128 rows. Verify the self-check on both ranks.
6. **KV allocation.** `kv_prealloc.py` checks the reserve before loading weights. The supported V2 worker hands one early allocation to the cache planner. Set `DSV41_KV_PREALLOC_BYTES=0` to allocate after planning.


### Measure distinct clients

Keep the gateway on for end-to-end numbers. The command below measures six synchronized waves per client count with natural EOS and a 200-token budget. The JSONL reports total tokens divided by full wall time, per-stream decode, acceptance counters, output fingerprints, TTFT, observed scheduler concurrency and host load. Use the same settings on each side of a comparison.

The default scheduler has four slots. Extra clients can queue. Before reporting eight or sixteen active requests, check the scheduler setting and the observed `max_running` value in each wave. A missing value leaves concurrency unverified.

```bash
python3 bench_decode.py --url http://127.0.0.1:8000/v1/chat/completions \
  --phase prose_long --distinct --concurrency 1 4 8 16 \
  --runs 6 --max-tokens 200 --jsonl /tmp/dsv41-prose.jsonl
```

## API & Thinking

Port `8000` serves the DeepSeek API via `dsv41-api-gateway` (`deepseek-recipe` 0.2.0) in front of vLLM on `127.0.0.1:8001`. Set `API_GATEWAY=0` to expose vLLM directly on port `8000`.

| Route | Protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/responses` | OpenAI Responses |

- **Thinking:** Off by default. Enable per request with `"thinking": {"type": "enabled"}` (or `chat_template_kwargs`).
- **Reasoning effort:** `minimal`/`low` = 50, `medium`/`high`/`xhigh` = 75 (default when thinking is on), `ultra`/`max` = 100.
- **Fallback** forwards the original request to vLLM for fields such as `structured_outputs`, `guided_json` and `prompt_logprobs`. Unsupported template options and grammars the gateway cannot enforce also use this path. Look for `x-dsv41-gateway: fallback` on the response.
- **Strict mode** returns request conversion, tokenization and image processing errors directly when `DSV41_GATEWAY_STRICT=1`. Explicit fallback stays enabled. Context limits and missing declarations for required tools can produce errors in either mode.
- **Media URLs** follow the gateway destination filter when `DSV41_GATEWAY_BLOCK_PRIVATE_URLS=1`. The native image path checks destinations and redirects. With that filter enabled, the proxy rejects recognized HTTP and HTTPS media URLs, including public URLs, with HTTP 400.
- **Concurrency** defaults to four running requests (`MAX_NUM_SEQS=4`). Each 500,000-token window (`MAX_MODEL_LEN=500000`) includes the chat template, image positions and generated tokens. Further requests can queue. The four slots share the cache. Long requests can queue or trigger preemptions. Verify simultaneous residency with the workload below.
- **Prefill and graphs** use `MAX_NUM_BATCHED_TOKENS=6144` (`2048` is the override for long prompts with `DSV41_PREFILL_EMPTY_CACHE_TOKENS=0`) and `DSV41_GRAPH_CONCURRENCY=1-4`. For eight or sixteen active requests, launch with `MAX_NUM_SEQS=8` or `MAX_NUM_SEQS=16` and size the shared pool for their actual lengths. Other slot counts also work. Uncaptured shapes use a compatible bucket or run eager. See [the two-node diagnostic](docs/TP2_DIAGNOSTICS.md#launch) for tiered C8/C16 graphs. Check unified memory on both hosts with `free -h`.

### Verify the sampling settings

The native chat converter can change the sampling temperature. With
`deepseek-recipe` 0.2.0 and thinking enabled, a request for 0.8 rendered
as 1.0 on this build. The prose benchmark requests 1.0 by default. It
checks `/dsv41/render/chat` before timing, verifies the gateway header and
compares the returned prompt count with the rendered count. Each record
distinguishes the request from the rendered temperature. A direct listener
without this route records the effective setting as unknown.

### Image token accounting

The default 1214 launch uses the checkpoint's causal image layout. Each image occupies `rows × (columns + 1) + 2` tokens, including row breaks and both delimiters. A 3024×588 PNG uses a 14×72 grid and all 1,024 positions. Reserving an alignment token in the older processor shrank this case to 886 image positions. The gateway now budgets the same prompt length as the engine, including for repeated images. The gateway reads the dimensions of the bytes sent to vLLM. For example, a 42×1722 PNG at high detail keeps its original bytes and uses 251 positions. The API resolver's resized copy would have needed 254. Exact token placement does not guarantee correct recognition or ordering.

For explicit `detail: low`, deepseek-recipe 0.2.0 resizes in storage order and drops EXIF. The gateway applies the original rotation or reflection once to the resized pixels and forwards a lossless PNG without an orientation tag. For PNGs, the gateway also checks XMP and ImageMagick EXIF profiles, including metadata after the image data. Upright low-detail images keep the resolver's bytes. Other detail modes keep the original upload. A sideways 588×3024 PNG tagged for a 3024×588 display now uses 188 low-detail image positions instead of 212. The resolver's compression can still produce slight differences between equivalent source orientations.

`DSV41_VISION_NO_PAD=auto` selects the reference layout for `MODEL=sfxnz/DeepSeek-V4.1-Flash-1214-EXL3` and `MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214`. Other model IDs keep the old alignment. Set `DSV41_VISION_NO_PAD=1` for a renamed 1214 snapshot or `0` to reproduce the old behavior. `run.sh` passes the same setting to both ranks and the gateway. A separately launched gateway defaults to legacy accounting unless given `--vision-no-pad 1`.

## Memory & KV Cache

Both launchers default to a 4 GiB reserve per host (`DSV41_UMA_SOFT_GIB=4`).
The startup checks cover known pending allocations. Runtime scratch, graph
capture and other processes can consume more. Watch both hosts during use.
The [compact preset](docs/compact.md) also enables allocation pacing.

The verified e23 TP2 launch checks whether its packed FP8 pool can admit one
full request. For example, 500,000 tokens with 4,096 batched rows and
asynchronous scheduling need 25,170 blocks plus the shared null block.
Each rank needs at least 1,159,879,680 bytes in this configuration.
Offline validation models the reference image. Live launches check the
image ID or the planner label before rejecting a shortfall. Custom
layouts defer to vLLM. Concurrent requests can
share scratch space. Test the full workload before claiming residency.

For the 1214 mixed-K pack, leave `DSV41_FAST_LOAD=1`,
`DSV41_MOE_PREFILL_TC=1`, `DSV41_MOE_PREFILL_FP8=1` and `DSV41_PATCH_STRICT=1`
enabled on both ranks. The launcher reads the snapshot layout and checks
these prerequisites before starting the model.

For a per-expert EXL3 snapshot, the launcher also adjusts generated graph
sizes during preflight. With `DSV41_P2B_WIDE=0` it captures up to eight rows.
Larger widths still run eagerly. Disabling native P2B with
`DSV41_P2B_COOP=0` or selecting `VLLM_EXL3_MOE_KERNEL=exllamav3` uses eager
execution on both ranks. Neither choice reduces `MAX_NUM_SEQS`. Explicit
`COMPILATION_CONFIG` values take precedence. Unsupported captures fail.
`VALIDATE_ONLY=1` runs before the launcher checks snapshot metadata.
The strict audit checks the ordered expert widths in all routed layers
on both ranks using native P2B or, for an explicit opt-out, eager dispatch.

If a strict audit fails after readiness, the launcher closes admissions
and requests a synchronized stop. A blocked request leaves the ranks in
place. Check the logs and retry `./stop.sh` after requests finish.

The sparse indexer keeps the query path during graph capture. An eager
short prompt can skip ranking when all compressed tokens fit.
Mapped Engram replay defaults to off. With `DSV41_ENGRAM_CG_OVERLAP=1`,
the host joins both parallel reads before full graph replay. The CUDA
kernel waits for a ready flag without a timeout. Keep this experimental
mode off when reliable shutdown matters.

Set `DSV41_ORDERED_INDEX=1` to test ascending local attention indices on the
TP2 DSpark profile. This option defaults to off. It requires adaptive
verification, 64-token blocks, CUDA graphs, `WARMUP=1` and `AUDIT=strict`.
The check preserves every selected ID. For up to 512 visible compressed
entries it orders the full prefix and keeps the padding. For longer histories
it sorts the 512 selected IDs only when each is distinct and in range.
Malformed, masked and inactive rows keep their original order.

Ties at the ranking cutoff can still change which IDs the model selects.
A changed summation order can also affect outputs. Measure quality and
speed on your workload before relying on this option.

Each rank must report `ordered index49 armed` followed by
`ordered index49 capture sources=8`. These markers confirm a synthetic
self-check and graph capture. They give no count of live reorderings.
Recheck complete model logs after the workload. Any later
`ordered index49 BYPASS` or `ordered index49 DISABLED` invalidates the run.

Two optional prefill switches target the 1214 mixed-K expert pack. Both require
`DSV41_MOE_PREFILL_BF16_OUT=0` with the default FP8 tensor-core path.
`DSV41_MOE_RMIX_FIXED=1` sums independent FP32 slots in router order.
`DSV41_MOE_RMIX_FP16_DN=1` keeps FP8 gate and up projections and uses FP16
for the down projection. Both are off by default. A fixed route reduction
alone cannot guarantee end-to-end reproducibility or better perplexity.
These options require lazy EXL3 scratch metadata. Native P2B still handles
supported small batches. The mixed-K pack stores different bit widths for
different experts. The generic EXL3 fallback can only address one bit-width
pair per layer. When native dispatch declines an eager mixed-K call, the
tensor-core path uses the per-expert tables even below
`DSV41_MOE_PREFILL_TC_MIN_ROWS`. An unavailable mixed-K kernel or an
unsupported graph capture fails explicitly. Keep unsupported widths eager.
Check the rank logs for the selected `fixed`, `fp16_dn` and `backend` values.
With both switches off, the default `DSV41_MOE_PREFILL_GU128=0` allows
the original e23 kernel when its ABI and tile sizes match. Set the flag to
`1` for hybrid 64 and 128 row tiles or `2` for 128 rows only. Both modes
require the newer extension. The first launch can compile it if missing.
Changing tile size or down precision can change outputs, even with fixed
slot order. With 2,044 synthetic rows in hybrid mode, the split path
repeated its FP32 result but differed from the compatibility path.
Set `DSV41_MOE_PREFILL_GU128=0` for a standalone GPU comparison of the
launcher's 64-row setting. The compact preset also disables FP16 down.
Check `gu128` in each rank's self-check log. Enabling either switch requires the
new split-index entry point. That kernel reads the original inputs and
uses one expert sort for either down precision. Fixed mode writes private
FP32 slots. At 2,177 through 4,096 rows it retains the gate/up projections
and computes two groups of 2,560 output columns. Longer batches use
multiple tiles. Valid routes write once and dropped routes contribute zero.
FP16 down without fixed order uses a single atomic pass. It allocates
13,824 bytes per row for intermediate activations and 20,480 for the FP32
output on this pack, plus sorting and worklist storage.
This implementation expects one routed prefill stream per device, as the
gate/up scratch is shared. Use `AUDIT=strict` to check both rank receipts.
Prebuild it or allow a first-use compile before timing.
Confirm `backend=split`, matching tile sizes and the current kernel module on both ranks.

The [small TP2 validation run](docs/TP2_DIAGNOSTICS.md) combines the experimental switches below and checks direct and gateway cancellation. Use `API_LOCAL_ONLY=1` to bind the HTTP listener to `127.0.0.1` in either topology.

`DSV41_API_INPROC=1 ./run.sh` is an experimental way to reduce duplicate Python memory on the head. It runs EngineCore and rank zero in dedicated threads in vLLM's API process. The optional gateway remains separate. The e23 launch enables this by default. It sets `DSV41_HEAD_INPROC=1` and `DSV41_STARTUP_ZYGOTE=0` when unset. Explicit conflicts stop the launch.

The supported path uses the pinned vLLM image, one API server, two nodes, TP2 and DSpark. Unsupported topologies retain vLLM's process manager. Check the head log for `API in-process EngineCore engaged` and `head in-process worker engaged` with the same PID, plus `rank-zero local SHM event wakeups engaged`. A fallback fails `AUDIT=strict`. Recheck C1 and concurrent throughput for GIL contention before increasing KV allocation.

Use `./stop.sh` as usual. The API main thread handles signals. Request cancellation, scheduler utilities and multimodal queues keep their vLLM protocol. A late GPU teardown can outlive the API's shutdown wait. The process stays alive until its core and worker finish. If the stop command times out, inspect the logs and retry `./stop.sh`.

`DSV41_ASYM_EMBED=1` moves **630.625 MiB** of BF16 input weights from the head to the worker. It is off by default. Use it only when the worker has that additional headroom through startup, vision and prefill. The total weight footprint stays the same. Start from the head with the standard paired launcher, for example `DSV41_ASYM_EMBED=1 AUDIT=strict ./run.sh`.

The head owns token IDs 0 through 63 and the worker owns 64 through 129,279. DSpark shares this table. The output head keeps its equal shards. Each valid ID has exactly one owner and the other rank contributes zeros to the existing TP sum. The CPU checker models this mapping for the whole vocabulary. It does not measure GPU performance or establish end-to-end output parity.

`DSV41_ROPE_RUNTIME=1` builds both FP32 position tables for the configured `MAX_MODEL_LEN`. A 65,536-token launch materialized 32 MiB of tables per rank, saving 480 MiB. At 500,000 tokens the calculated saving is 267.86 MiB. The full 1,048,576-token window keeps every row. The frequency calculation uses the original model configuration at every length.

The lazy-vision 1214 model reported about **98.66 GiB** per rank at load on the tested e23-1214 image. The Engram tables stay on NVMe. Both ranks load the vision encoder and aligner on demand. Budget for their temporary weights (about 926 MiB per rank with the standard path), activations, CUDA graphs, driver memory, pinned buffers and host processes. On GB10 they all draw from the same memory pool. Check both hosts for swap-out and memory pressure before and during prefill, decode and image requests.

The default pool contains 3.50 GiB per rank. With 6,144 batched rows and asynchronous scheduling, the planner estimates 1,460,407 tokens. The estimate charges each full request 27,922 pages including temporary storage. The scheduler can share temporary storage across requests.

The earlier 6 GiB pool had an estimate of 2,278,965 tokens at 8,192 batched rows. The measured four-client test at that setting used 256K tokens per request.

Set the per-rank byte budget with `KV_CACHE_MEMORY` and GPU memory utilization with `UTIL`. The launcher rejects duplicate memory flags in `EXTRA_ARGS`, including abbreviations and underscore spellings. An explicit KV pin takes precedence over utilization for cache sizing. A `--num-gpu-blocks-override` from the CLI or a vLLM config file must fit the available KV bytes on **both** ranks after any multimodal reservation. The planner checks the final backing size before sending it to workers. If you enable early reservation, each worker first deducts vLLM’s multimodal IPC allowance from its KV budget. The preallocation budget defaults to the KV pin. Set `DSV41_KV_PREALLOC_BYTES=0` to disable early reservation. Budget separately for weights, activations and images.

The four-window target totals 2,000,000 tokens. Test it on an idle instance. Check the memory reserve on both hosts first. This test forces 512 output tokens per client and checks the answer through the first EOS.

```bash
python3 benches/residency.py --run --concurrency 4 --prompt-tokens 499488 \
  --output-tokens 512 --timeout 3600 --out residency.json
```

The [KV capacity audit](docs/KV_CAPACITY_AUDIT.md) gives the planner inputs. With a 6 GiB pool, a 4,096-token chunk yields 2,777,314 planned tokens (+21.9%). Reducing the chunk to 2,048 raises the planner count again. Shorter chunks also change prefill speed. Neither count establishes how many long requests can complete together. FP8 KV changes the numerical representation.

The [campaign history](docs/BASELINE_1214.md#campaign-variants) includes gateway, draft, vision and memory trade-offs. Several older C8 and C16 results were collected with four scheduler slots. Use `--distinct` and check observed running requests for full-concurrency comparisons.

The sparse indexer groups compressed keys from several prompts in one scratch buffer. Its planner already counts compressed positions. Dividing this budget by two again at ratio 2 can give the operator a shorter buffer than its planned chunk. On the pinned 1214 build the launcher now gives both the planner and the operator the same row budget. The FP8 scratch area is shared with the ratio-1 layers.

Each prefill chunk releases its FP32 logits after the final top-k merge. This lets the next chunk reuse the storage. Both workers must report `packed indexer gather armed, prefill logits release armed` at startup.

A [single-GPU synthetic test](docs/INDEXER_MEMORY.md) on GB10 measured a peak increase in live allocations of **520.000 → 295.498 → 520.000 MiB** across control, release and control. Allocator reserve stayed unchanged. Keep the same KV budget until a full serving run establishes the available headroom.

### Sharing long text prefills

`DSV41_SCHED_FAIR_PREFILL=1` enables experimental sharing for concurrent text prompts. The ordinary launcher leaves sharing off. The compact preset enables it. Sharing requires a positive `DSV41_SCHED_PREFILL_CAP`. The scheduler reserves current decode rows and DSpark input slots, then divides the remaining rows among eligible prompts. Short prompts leave spare rows for longer ones. The share can shrink again near the cache limit to leave room for in-flight attention windows.

Use the [controlled two-node procedure](docs/TP2_DIAGNOSTICS.md#launch) to compare the scheduler with its control. Look for `fair prefill armed` at startup and `fair prefill engaged` when the scheduler first reduces a share. A single request keeps its normal prefill budget. New workloads with images, blocked queues, unknown cache layouts or excessive combined demand start on the original scheduling path. A change to the pinned scheduler source disables sharing.

When text requests are already sharing a step, an oversized or unsupported arrival can wait behind them. The temporary admission boundary follows the largest supported FCFS prefix that fits projected capacity. It expires when the active prompts and their final wide chunks retire. vLLM handles actual allocation, prefix reuse and preemption. This option does not change the configured concurrency limit.

The scheduler wrapper also protects complete speculative verification rows and indivisible multimodal items with their lookahead, including a lone prompt with a small positive `--long-prefill-token-threshold`. The actual step budget must still have room for the item, lookahead and draft slots.

This changes chunk boundaries and can delay the first reply while letting later sessions start earlier. Compare uncached cases at the same lengths and arrival times. Check exact retrieval, overlap after all prompts finish, preemptions, swap-out and first-token latency on every stream. A planner count alone cannot establish concurrent residency or numerical equivalence.

`PREFIX_CACHE_RETENTION_INTERVAL` has no effect on these planner counts. Optional NVMe offload is excluded from the resident capacity figures.

### Reuse across turns

An idle conversation can lose its cached window even if no active request is preempted. A hit needs both the compressed prefix and its sliding window. Editing an earlier image or tool result can force a new prefill that duplicates many compressed pages.

The experimental `DSV41_PREFIX_RECYCLE_DUPLICATES=1` switch gives an older free copy of a full compressed page first priority for reuse once an identical cache key is registered again. It leaves the pool size and live references unchanged. A warm hit still depends on which pages survive. Compare each client's `prompt_tokens_details.cached_tokens` and time to first token on the same sequence of edits. This switch defaults to off.

#### Test late edits

One changed token can invalidate the last saved sliding window. The
experimental edit option saves earlier windows at offsets of 256, 512,
1,024 and successive powers of two. Each window must fit in the exact
suffix of the target model and its draft. A cache hit also needs an
unchanged 64-token lookahead block. Early edits and evicted checkpoints
still require prefill.

For an isolated comparison, keep the settings below identical on each
fresh launch. Use the same model snapshot, batch size and KV budget.
First export `DSV41_PREFIX_EDIT_REPLAY=0`. Repeat with `1`, then `0`.

```sh
export DSV41_DECODER_REPLAY_ROWS=4334 PREFIX_CACHE_RETENTION_INTERVAL=0
export AUDIT=strict WARMUP=1
./serve.sh
```

Wait for both ranks to validate their target and draft settings. Run
the following on the head with an idle service. Give each run a new
output file. Wait for every request to finish before `./stop.sh`.

```sh
python3 benches/revision.py --run --target 120000 --output 1024 --out revision.json
```

The probe requests sampled prose at temperature 1.0 with thinking enabled.
It measures the time from submission to the first reasoning or text delta.
It also records the first visible answer time when the model reaches it.
Compare identical prompt digests and edit positions. Check actual cache
hits and the scheduler counters. The second request changes one token.
The third repeats the revision. A repeat alone cannot establish edit
latency. Check answer accuracy separately against a fresh cold request.

A wider replay suffix increases prefill work and uses more temporary
memory. Extra windows also compete with other sessions for free pages.
Measure the longest cold input and concurrent use before adoption.

### Measure simultaneous context

A per-request window and a shared cache answer different questions. For example, the packed FP8 engine reported 105,189 planned tokens with a 384 MiB pool per rank, a 65,536-token window and 2,048 batched rows. Dividing by eight gives a rough 13,149 tokens per session. Actual occupancy depends on when requests arrive, the number of unfinished batches and how the scheduler shares prefill work.

Use [the residency probe](benches/residency.py) on the head against an idle, single-engine e23 server with packed FP8 KV, 64-token blocks, no offload and no custom KV connector. In the Spark lab, hold `flock /tmp/inference-hillclimb.lock` across launch, the wave and graceful drain. Check pressure protection before launch and monitor driver memory, available RAM, anonymous RAM, memory pressure (PSI) and swap-out on both hosts throughout. This wave can fill the cache. Each client sends a different 12,288-token prompt and generates 512 more tokens. Choose lengths that fit your setup.

```bash
python3 benches/residency.py --run --port 8001 --concurrency 4 \
  --prompt-tokens 12288 --output-tokens 512 --out c4.json
```

Start small. To test the full four-window target, first verify free memory on both machines. Use `--concurrency 4 --prompt-tokens 499488 --output-tokens 512` with a fresh `--out` path and an appropriate whole-wave deadline such as `--timeout 7200`. This workload requests 1,997,952 independent input tokens and 2,048 generated tokens. A failed overlap or retrieval check does not certify the target. For a larger number of clients, also raise `MAX_NUM_SEQS` on the server.

Use port 8000 if the gateway is disabled. Run a separate wave and choose a fresh output file for each concurrency. The client uses the local vLLM endpoint and needs no additional packages. Each input length includes the chat template. The client tokenizes each complete conversation, trims away from the answer and checks that decoding and encoding reproduces the same token IDs. The default `--seed 180800` selects the first document. Each stream increments the seed. Repeat the same document panel with fresh cache salts or select a different panel with `--seed`. The test keeps generating after the first end-of-sequence token to sustain overlap. It grades the complete first answer after trimming whitespace. Keep these forced generations out of normal throughput results.

Read the `RESIDENCY` summary and the JSON receipt together.

`full_window_plan` estimates pages for the selected concurrency at the server's full model length. The probe reconstructs the integer per-request page charge from the engine's unrounded planner ratio and adds one shared null page. A negative `spare_pages` can coexist with a successful shorter wave. The estimate is `null` if the labels are missing, change during the run or cannot reproduce the reported capacity.

- `simultaneous_prompt_tokens` requires two distinct generation updates after every stream produced its first token and before any stream produced its last. Every stream must advance between them. The probe checks prompt counts, active requests and live pages, with no queued requests, preemptions or prefix hits.
- `committed_lower_bound_each` counts the input plus tokens observed before the last qualifying update, excluding the newest token on each stream. This assumes ordered output. The stream and metric counters can lag, so missing progress is inconclusive. `independent_updates` excludes repeated scrapes of the same generation count.
- `exact` counts full code matches. A passing wave requires every answer to match, along with the overlap and accounting checks. One successful wave establishes evidence for that workload. Repeat under representative arrival patterns before sizing a service.

### Expert flags at startup

With `DSV41_DIRECT_LOADER=1`, the existing C++ scatter also copies the
four-byte `mcg` and `mul1` flags when the destination has a trailing
singleton. It checks the checkpoint dtype, size and shape, including the
gate/up pair axis. Ineligible entries stay on the original loader path.
This changes the loading path only. It adds no model options or parameters.

### Test optional DSpark expert residency

[Draft expert residency](docs/DSPARK_RESIDENCY.md) uses a calibrated subset of MXFP4 experts on both ranks. It is disabled by default. Only the proposal changes. Run the CPU regressions with PyTorch installed.

```bash
CUDA_VISIBLE_DEVICES='' python3 -B -m unittest discover -s tests -p 'test_dspark_resident*.py'
```

1. Collect full-residency route counters and freeze the selection before evaluating new inputs.
2. On both TP ranks, compare the selected packed weights and scales byte for byte against the full load. Exercise retained, mixed and all-missing routes in the M16 GEMV and M33 DeepGEMM paths.
3. Disable instrumentation and bracket throughput, acceptance and memory tests with full-residency controls. Use C1 and C4 on the default launch. Set `MAX_NUM_SEQS=16` on both arms for C8 and C16. Check numerical quality, long-context retrieval, tool calls, structured responses and vision before using the setting.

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
# Optional layered build. Check the e22-perf7 planner label first.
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
| `--max-num-seqs` | 4 |
| `--max-num-batched-tokens` | 6144 |
| `--kv-cache-dtype` | `fp8` |
| `--kv-cache-memory` | 3758096384 |
| KV cache groups | packed, one layer-pattern repeat per group (`DSV41_KV_PACKED_GROUPS=1`, vLLM PR #60996): 50 groups on 46,080-byte blocks; `0` restores the image's 18 groups on 138,240-byte blocks |
| `--quantization` | `exl3` |
| Engram | disk (`DSV41_ENGRAM_DISK=1`) |
| `--block-size` | 64 |
| `--prefix-cache-retention-interval` | 4096 (sliding-window prefix-cache checkpoint every 4096 tokens; vLLM's default 0 keeps only the replay boundary) |
| Speculative | DSpark (`SPEC=dspark`): uniform `k=5` (`NUM_SPECULATIVE_TOKENS_PER_BATCH=0`) with adaptive verify `DSV41_DSPARK_ADAPTIVE=1` (TAU 0.15) and Blackwell zero-padding MXFP4 MoE GEMV `DSV41_DSPARK_MXFP4_GEMV=1`. `DSV41_DSPARK_PER_BATCH_DRAFT=1` (default) always filters the draft FULL graphs to the captured target widths, even under uniform k, and uses per-batch draft widths when tiers are set. Set `NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3` for the lower-ITL C4 prose Pareto point, or set `MAX_NUM_SEQS=16` with `NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3,5-8:2,9-16:1` to keep the verify width at or below 32 rows (`P2B_WIDE_ROWS`) through C16 and keep the DSpark MXFP4 GEMV at or below 32 rows. The last tier's k holds for all larger batch sizes |
| CUDA graphs | `FULL_AND_PIECEWISE`, capture sizes {1} ∪ {s·k, s·(k+1)} for the priority concurrency list `DSV41_GRAPH_CONCURRENCY=1-4` (default 1-4) capped at `--max-num-seqs` plus optional short-prompt graph `DSV41_SHORT_PROMPT_GRAPH_SIZE=0`: at uniform k=5 the default capture list is `[1,5,6,10,12,15,18,20,24]` (target FULL decode sizes `{6,12,18,24}`, routing `T >= 25` to eager `moe_prefill_tc_fp8`). To serve C8/C16, increase `MAX_NUM_SEQS`. For exact C8/C16 graphs, set the tiered schedule above and `DSV41_GRAPH_CONCURRENCY=1-4,8,16`. Uniform k=5 at C8/C16 has verify widths 48/96, above `P2B_WIDE_ROWS=32`, and is not a valid capture target (the EXL3 lock-buffer fallback is illegal inside capture). With per-batch tiers the capture sizes also add s·(k_c+1) for every tier k_c that can apply at c >= s. Uncaptured sizes use the next compatible bucket or run eager. Generated plans with no eligible draft width run eager (`ENFORCE_EAGER=0`, `DSV41_ALLOW_CUDA_GRAPHS=1`) |
| Engram prefetch / census / gather | `DSV41_ENGRAM_PREFETCH=1` `DSV41_ENGRAM_CENSUS=1` `DSV41_ENGRAM_GATHER_V2=1` |
| Engram prefill read-ahead | `DSV41_ENGRAM_WILLNEED=1` (gv2 calls with >= 512 rows fadvise their pages before the preadv loop) `DSV41_ENGRAM_PREFILL_AHEAD=1` (the next chunk's rows are read on 8 threads while the current chunk computes, and used only where they match the GPU's hash ids; `DSV41_ENGRAM_ASYNC_CHUNK0=1` default overlaps uncovered chunk-0 Table 0 with Layer 0 and Table 1 with Layers 0..13) `DSV41_ENGRAM_PREFILL_DIRECT=1` (512B O_DIRECT + Linux AIO QD=64 + in-block dedup for cold prefill rows, leaving page cache untouched; `0` restores buffered RWF_NOWAIT+DONTNEED) |
| lm_head | The checkpoint stores BF16 `head.weight`. At load, `DSV41_LMHEAD_MXFP8=1` selects online MXFP8 conversion. The dense path can then pack MXFP6. |
| Post-Dec-4 Qwen4 ports | `DSV41_ENGRAM_CG_OVERLAP=0` (mapped replay is opt-in), `ASYNC_SCHEDULING=1` (A/B toggle), NCCL 2.30.7 in e23 with support for 2.31.2 (`_NcclConfig23100`), `--mm-processor-cache-gb 0` on rank != 0 (`+256 MiB` on the worker) |
| Weight-load stream feed | `DSV41_STREAM_FEED=1` `DSV41_ODIRECT_LOAD=1` `DSV41_ODIRECT_COLOAD=1` `DSV41_FAST_LOAD=1` `DSV41_DIRECT_LOADER=1` (striped 2-node 4K-aligned pinned 128 MiB O_DIRECT + direct-CUDA RoCE co-load with C++17 direct-slot EXL3 scatter: 18.87 GB/s = 99.3% of 19.0 GB/s SOL, 0 safe_open fallbacks; `DSV41_ODIRECT_COLOAD=0` reads every shard locally) |
| Decode levers | `DSV41_WOA_PREPACK=1` (needs the `dsv41-flash-exl3-sm121:e23-1214` o_proj stage) `DSV41_DSPARK_SPARSE_MARKOV=1` `DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024` `DSV41_DSPARK_MXFP4_GEMV=1` `DSV41_DSPARK_PER_BATCH_DRAFT=1` |
| Round-3 kernel bundle | `DSV41_P2B_COOP=2` (coop dataflow MoE kernel widened to `P2B_WIDE_ROWS=32` in `dsv41-flash-exl3-sm121:e23-1214`) `DSV41_DENSE_GEMV=1` (`engram_wkv_tp`, `wo_b`, `wo_a M<=20`, `shared_down M<=24`) `DSV41_MHC_DET_SPLITS=16` (`T<=32`) `DSV41_ENGRAM_NATIVE_STAGE=1` (`DSV41_ENGRAM_NATIVE_MAX_TOKENS=32`, threaded for `n>=16`) `DSV41_ENGRAM_EARLY_HASH=1` `DSV41_ATTN_T2R_DEDUP=1` `DSV41_SWA_META_FUSED=1` `DSV41_SWA_META_BATCHED=1` `DSV41_MOE_PREP_FUSED=1` `DSV41_CANDIDATE_MASK_BOUNDED=1` `DSV41_INDEXER_WP_GEMV=1` (set one to `0` to turn it off) |
| KP add-ons (round 35, on since perf2) | `DSV41_PM_QOS_US=20` (a CPU wake-up latency request through `/dev/cpu_dma_latency`, host-wide while the serve runs) `DSV41_ENGRAM_WKV_TP=1` (Engram wkv column-parallel, half the rows per rank) `DSV41_MHC_DET_OVERLAP=1` (det mHC prenorm GEMM + sinkhorn under the next all-reduce); `0` turns one off |
| Prefill MoE | `DSV41_MOE_PREFILL_TC=1` `DSV41_MOE_PREFILL_BF16_OUT=1` `DSV41_MOE_PREFILL_FP8=1`. The mixed-K kernel in `dsv41-flash-exl3-sm121:e23-1214` uses per-expert bit widths, FP8 E4M3 tensor cores for gate, up and down, and BF16 atomic output. Its default boot check tests for finite outputs on a synthetic input. Measure numerical quality separately. Only uniform-K packs can use `DSV41_MOE_PREFILL_FP8=0` or `DSV41_MOE_PREFILL_TC=0`. |
| Blackwell sm_121a breakthroughs (round 48) | `DSV41_DENSE_MXFP6=1` `DSV41_DENSE_MXFP6_FREE_FP8=1` `DSV41_DRAFT_MXFP4=1` (native 4+2-bit MXFP6 E2M3 target dense + lm_head at 96% BW SOL, MXFP4 E2M1 draft dense + draft lm_head, saving ~2.6 GiB/rank UMA), `DSV41_ROUTER_GEMV=1` `DSV41_ROUTER_GEMV_CUDA=1` (zero-split-K CUDA warp router GEMV for M<=8), `DSV41_PREFILL_RS2=1` `DSV41_PREFILL_RS2_FP8_AG=1` `DSV41_PREFILL_FAST_PAD=1` `DSV41_PREFILL_CUDNN_SUBTILE=1` (zero-alloc RS2 + TP-symmetric SWA FP8 AllGather + cuDNN M=2048 subtiling), `DSV41_MOE_PREFILL_RV17=1` `DSV41_MOE_PREFILL_GU128=0` (64-row gate and up tiles on the e23 kernel), `DSV41_MLA_PREFILL_F8_FAST=1` (FP16 QK MMA + uint4 SMEM rope MLA), `DSV41_API_INPROC=1` + automatic `DSV41_KV_PREALLOC_BYTES=$KV_CACHE_MEMORY` |
| Startup & UMA hygiene | `DSV41_ENGRAM_TOKMAP_CACHE=1` (disk-cached compressed Engram token map), `DSV41_APISERVER_PREWARM=1` (background APIServer prewarm + deferred `freeze_gc_heap`), `DSV41_POST_LOAD_TRIM=1` (post-load + post-capture `gc.collect()` + `malloc_trim(0)`), `DSV41_STARTUP_ZYGOTE=1` (CUDA-clean forkserver zygote), `DSV41_FAST_KV_PLANNER=1` (memoized KV planner), `DSV41_BOOT_SELFTEST_CACHE=1` (compile history only, numerical checks repeat on every boot), `DSV41_HEADLESS_INPROC=1` (in-process follower worker), `DSV41_VISION_RANK0_ONLY=0` + `DSV41_VISION_LAZY_LOAD=1` (both ranks load vision weights on each uncached encoder call), `DSV41_ENGRAM_WKV_COLLAPSE=1` (5x Engram W_kv key collapse) |
| Prefill mHC fusion | `DSV41_MHC_PREFILL_FUSED=1` (bit-exact fused `mhc_prefill_mega` + `li_mega` + `post_only`/`li_only` + Sinkhorn coef cubin for eager prefill T >= 25, prebuilt in `dsv41-flash-exl3-sm121:e23-1214`; zero TileLang JIT on warmup; self-checked bitwise at boot; `0` = stock TileLang) |
| Decoder replay (CED prefill skip) | With `DSV41_DECODER_REPLAY_ROWS=2670`, layer 20 writes KV for every eager prefill row and the decoder keeps a suffix. At least 2,414 rows cover the causal receptive field. The 128-row chunk mode approximates it and 0 disables replay. A shared-prefix junction J can add up to 2,606 rows in [J-2542, J+64). Only valid SWA checkpoints can produce later prefix hits. |
| Prefix-end fallback | `DSV41_PREFIX_END_FALLBACK=1`: SWA groups also keep the prefix-cache tail one 128-token hit unit below each prompt end (and shared-prefix junction), so every resend or follow-up that diverges at the prompt end hits within 192 tokens; e15 alone misses for about half of all prompt lengths (0 = stock) |
| Prefix reply retention | `DSV41_PREFIX_REPLY_RETAIN=1`: SWA blocks filled during decode enter the prefix cache as they fill, so a follow-up that repeats the assistant reply verbatim hits within 192 tokens of the shared end instead of prefilling the reply again (0 = stock) |
| Prefill sharing | `DSV41_SCHED_PREFILL_CAP=2048` `DSV41_SCHED_DECODE_STEPS=1`: while the scheduler holds more than one request, each prefilling request takes at most CAP tokens per step and STEPS decode-only steps follow each step that carried prefill, so the other sessions keep decoding through a long prefill; a request alone in the scheduler is scheduled as stock (0 = stock) |
| NCCL AR-tail set | `HCA=rocep1s0f1,roceP2p1s0f1` `NCCL_CROSS_NIC=0` `NCCL_BUFFSIZE=1048576` `NCCL_LL128_BUFFSIZE=262144` `NCCL_PROTO=^LL128` `NCCL_MAX_NCHANNELS=8` `DSV41_NCCL_EAGER_TWIN=1` `DSV41_NCCL_GRAPH_MAX_CTAS=4` (split NCCL communicators: 4-CTA graph comm for decode, 8-CTA eager comm for prefill) |
| Memory hygiene | `DSV41_DROP_PAGE_CACHE=1` `DSV41_INDEXER_PREFILL_FACTOR=1` `DSV41_INDEXER_EXPANDED_TABLE_LAZY=1` `DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192` `DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4` `DSV41_PREFILL_EMPTY_CACHE_HOLD=1` (no release while a prompt is in flight unless MemAvailable < `DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB=3` GiB or the held pool grows more than `DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB=1024` MiB beyond what the steps' peak need explains) `DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1` (those MemAvailable rules count the free pages on the kernel's per-CPU lists) `DSV41_FAT_SCRATCH_SHARED=1` (one vllm_exl3 fat-expert scratch set) `DSV41_MODEL_LOOP_RELEASE=1` `DSV41_ATTN_OUT_DEFER=1` `DSV41_ENGRAM_POST_INPLACE=1` (prefill transient cuts, bit-identical) `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256` |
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
| API gateway | The gateway is on by default (`API_GATEWAY=1`). It runs `dsv41-api-gateway` on the head without a GPU (`--memory 3g`, `--restart on-failure:3`). The gateway serves Chat Completions, Anthropic Messages and Responses via `deepseek-recipe` 0.2.0 on port `8000`. vLLM listens on `127.0.0.1:8001` with `VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1` and `--max-logprobs 21` on both ranks. With `API_GATEWAY=0`, vLLM serves port `8000` directly. Set `API_LOCAL_ONLY=1` to bind the client listener to loopback in either mode. |
| Text tokenization | `DSV41_GATEWAY_TOKEN_WORKERS=1`. Set 4 to split eligible long plain user messages across four CPU workers. Other requests use the native conversation encoder. |
| Gateway options | `DSV41_GATEWAY_STRICT=0`. Set this to 1 to return preparation errors directly. Explicit fallback remains enabled. `DSV41_GATEWAY_BLOCK_PRIVATE_URLS=0`. Set this to 1 to filter native image destinations and redirects. Proxied requests then reject recognized HTTP and HTTPS media URLs, including public URLs. |
| deepseek-recipe wheel | the PyPI wheel pinned by URL and sha256 in recipe.yaml (`GATEWAY_WHEEL_URL`, `GATEWAY_WHEEL_SHA256`), fetched on the head at the first gateway boot (never with `SKIP_DOWNLOAD=1`; a wheel already in `~/.cache/dsv41-gateway/` is used) and sha256-checked before it is unpacked there |
| Post-ready | engagement audit of both ranks' logs and the gateway's (`AUDIT=warn`; `strict` attempts to drain the failed launch before returning an error, `off` skips), then greedy, t=0.7, ~3k/~1k/~300-token nonce prefill and small-image warmup requests through port 8000 (`WARMUP=1`) |
| API | `http://<head>:8000/v1` |
| Container | `dsv41-flash-exl3` (vLLM, both nodes), `dsv41-api-gateway` (API gateway, head) |
| Master port | 29524 |
<!-- END generated defaults -->

</details>

<details>
<summary>How the 2.780 bpw pack was made & how to rebuild it</summary>

Only the routed experts (40 layers x 384) are re-encoded from source MXFP4 to per-expert mixed-K EXL3 MCG trellis (`K in {2, 3, 4}`, mean `2.779991 bpw`) using ExLlamaV3 `v1.7.4` (`scaled_hessian=True`, `sigma_reg=0.010`) with 2-stage on-manifold activation Hessians (`534,456` calibration tokens). Dense/attention/shared/indexer weights stay source MXFP8, `head.weight` (`lm_head`) stays source BF16 on disk (with online MXFP8 toggle `DSV41_LMHEAD_MXFP8=1`), DSpark drafter weights stay source MXFP4, and Engram tables stay FP8 on NVMe.

The historical top-20 estimate from `tools/served_kl.py` was **0.018067 nats/token** across 102,503 positions (95.98% top-1 agreement). It compares against the native mixed-precision checkpoint and imputes terms outside the returned logprobs. It cannot establish BF16 equivalence.

See the [paired prose gate](docs/PROSE_GATE.md) for the fixed token IDs, the BF16 reference procedure and both passage-level and pooled checks.

To rebuild the pack from scratch (2x Spark using `quant174`):

```bash
python3 tools/download_official.py
python3 tools/calib/data/build.py --out <data dir>/calib
python3 tools/build_pack_1214.py plan --alloc <alloc_expert_2.780.json> --hessian-mode real
python3 tools/phase_c.py split --alloc <alloc_expert_2.780.json>
# Run phase_c.py run on both hosts, then assemble:
python3 tools/build_pack_1214.py assemble --node <head> --out <out dir> \
  --src ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe
```

</details>

## Licenses and credits

The optional `ordered_index49.py` uses the [vLLM project's DeepSeek V4.1
attention interfaces](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/models/deepseek_v4_1)
at `179dd0fa9` (Apache-2.0) and [Triton](https://github.com/triton-lang/triton)
3.7.1 by Philippe Tillet, OpenAI and the Triton contributors (MIT).

The benchmark fields follow [sfxnz/Sparkline](https://github.com/sfxnz/sparkline/tree/20c4425859c28307a22e99bc17dec90501d39a7b) (MIT). The historical receipt preserves the run ID and the measured protocol.

The gateway uses [AnyIO 4.15.1](https://github.com/agronholm/anyio) by Alex Grönholm (MIT).
The transport and server use [HTTPX 0.28.1](https://github.com/encode/httpx),
[HTTP Core 1.0.9](https://github.com/encode/httpcore),
[Starlette 1.6.0](https://github.com/Kludex/starlette) and
[Uvicorn 0.52.4](https://github.com/Kludex/uvicorn) by Tom Christie and Encode OSS Ltd (BSD-3-Clause).
Marcelo Trylesinski maintains Starlette and Uvicorn.

The indexer restores the capture guard from [Lucas Wilkinson and the vLLM project](https://github.com/vllm-project/vllm/pull/52492),
merged at [292187dd8](https://github.com/vllm-project/vllm/commit/292187dd8ca1b1bfa195f25b2886262527269999)
under Apache-2.0. The local rewrite also handles the unguarded variant in the pinned image.

The opt-in cache policies, including `prefix_recycle.py`, and their CPU checks use the [vLLM project's V1 block pool and free queue](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/v1/core) at `179dd0fa9` (Apache-2.0).

`dspark_aux_only.py` checks the vLLM contributors' NVIDIA DeepSeek V4.1, V2 GPUModelRunner and DSpark interfaces at [`179dd0fa9`](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm) (Apache-2.0). `gateway/parallel_tokenizer.py` uses DeepSeek's deepseek-recipe 0.2.0 (MIT) and the tokenizer from the pinned sfxnz 1214 EXL3 pack (MIT).

The [MIT license](LICENSE) covers the original recipe code. Upstream components retain their own terms. [NOTICE](NOTICE) lists the source files, license notices and artifact checksums.

The residency, retrieval-tail and document revision clients and their tests use the [sfxnz synthetic needle helpers](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark/blob/54e56d0c3cf4ab625939b7f5480499368f9e0374/tests/quality_eval.py) at `54e56d0` (MIT) and follow the [vLLM project's completion, tokenization and cache metrics interfaces](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm) at `179dd0fa9` (Apache-2.0). The optional page estimate follows the [per-worker KV planner](https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/v1/core/kv_cache_utils.py) at that same revision.

### Model, runtime and kernels

| Component | Source and revision | License |
|---|---|---|
| Source weights and encoding | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) by DeepSeek | MIT |
| Mixed-K EXL3 weights | [sfxnz/DeepSeek-V4.1-Flash-1214-EXL3](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3/tree/72eafca558ce82ae241ee81e9937a64e843ce26c) | MIT |
| API gateway library | [deepseek-ai/deepseek-recipe 0.2.0](https://github.com/deepseek-ai/deepseek-recipe/tree/93b0fd229cc9ffa6b1a8c63d42b0bf741bbec170) | MIT |
| EXL3 plugin and p2b MoE kernels | [Victor Cruz, vllm-exl3 0.4.2](https://github.com/vcruz305/vllm-exl3/tree/d3cfd394920360d69f820d2dc96f8292a9e10283) | AGPL-3.0-only |
| Turboderp's ExLlamaV3 | [Serve](https://github.com/turboderp-org/exllamav3/tree/5be886578ec80324c2c715269387be2058724b6e), [quant v1.7.4](https://github.com/turboderp-org/exllamav3/tree/813d9d3f13379770e260b9178a465fcb75ddf6fc), [quant v1.5.1](https://github.com/turboderp-org/exllamav3/tree/958ec933361b24eb8426ec7222e5b0062a679dcd) | [MIT](docker/cooperative/native/LICENSE.exllamav3) |
| cuDNN `mm_mxfp8` and fused sparse MLA | [FlashInfer v0.6.18](https://github.com/flashinfer-ai/flashinfer/tree/69ff11fc4954396d98326656dc85debd2223f637) and [NVIDIA's sparse MLA header](https://github.com/flashinfer-ai/flashinfer/blob/69ff11fc4954396d98326656dc85debd2223f637/include/flashinfer/attention/sparse_mla_sm120/prefill_kernel.cuh) | Apache-2.0 and [BSD-3-Clause](docker/patch/mla_prefill_fused_f8.cuh) |

The direct scalar loader follows the parameter layout in Victor Cruz's
[vllm-exl3 0.4.2](https://github.com/vcruz305/vllm-exl3/tree/d3cfd394920360d69f820d2dc96f8292a9e10283)
(AGPL-3.0-only). The existing recipe scatter supplies the copy operation.

The image builds a modified `vllm-exl3`. [The P2B tests](tests/p2b_chain.py) use its [original CUDA source](https://github.com/vcruz305/vllm-exl3/blob/d3cfd394920360d69f820d2dc96f8292a9e10283/csrc/p2b_moe.cu) and the recipe's patched Python dispatch. The plugin credits [Mia's AI Lab and plotarmordev](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks/tree/4b8d3c76c00cb7008a3b7e329351a993096c1f4f) for MIT EXL3 contributions. Preserve the [plugin license files](LICENSES/vllm-exl3) and [third-party notices](LICENSES/vllm-exl3/THIRD_PARTY_NOTICES.md). Offer remote users the Corresponding Source under [AGPL section 13](LICENSES/vllm-exl3/LICENSE).

The test fixtures also contain [Turboderp's MIT EXL3 MoE header](https://github.com/turboderp-org/exllamav3/blob/5be886578ec80324c2c715269387be2058724b6e/exllamav3/exllamav3_ext/quant/exl3_moe_kernel.cuh) and [NVIDIA's BSD-3-Clause sparse MLA decode kernel](https://github.com/flashinfer-ai/flashinfer/blob/69ff11fc4954396d98326656dc85debd2223f637/include/flashinfer/attention/sparse_mla_sm120/decode_dsv4_kernel.cuh).

### vLLM interfaces and backports

The base image is `vllm/vllm-openai:deepseekv41-flash-0909@sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58`. It reports [vLLM](https://github.com/vllm-project/vllm) `0.1.dev20904+g179dd0fa9`. The vLLM code and backports below are [Apache-2.0](LICENSES/Apache-2.0.txt). The NVIDIA CUDA EULA applies to the CUDA runtime components.

- `launch_drain.py` uses the [vLLM project’s AsyncLLM and EngineCoreProc pause protocol](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/v1/engine) at 179dd0fa9 (Apache-2.0).
- `startup_tp_guard.py` uses the [vLLM GPU worker and PyNccl interfaces](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm) at 179dd0fa9 (Apache-2.0) to keep the follower responsive to shutdown during its startup profile.
- `head_inproc.py` implements vLLM's `MultiprocExecutor` and `WorkerProc` startup and shutdown protocol, including the `MessageQueue` and `SpinCondition` shared-memory wakeup contract.
- `api_inproc.py` uses the [vLLM project's EngineCoreProc, CoreEngineProcManager and AsyncMPClient](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/v1/engine) interfaces at `179dd0fa9` (Apache-2.0). `python3 tests/check_api_inproc_native.py /path/to/vllm` checks the pinned methods from a local package source tree. The CPU check used Brian Granger and Min Ragan-Kelley's [PyZMQ 27.3.0](https://github.com/zeromq/pyzmq) and Jim Crist-Harif's [msgspec 0.23.0](https://github.com/msgspec/msgspec), both BSD-3-Clause.
- `asymmetric_embedding.py` targets the [vLLM vocabulary embedding](https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/model_executor/layers/vocab_parallel_embedding.py) and DSpark sharing interfaces at `179dd0fa9` (Apache-2.0). `tests/check_asymmetric_native.py` executes selected methods from that local source with CPU stand-ins.
- `run.sh`, `tools/kv_preflight.py` and `kv_prealloc.py` check the cache budget using the [CLI parser](https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/utils/argparse_utils.py), [KV planner](https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/v1/core/kv_cache_utils.py) and [multimodal IPC allowance](https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/multimodal/gpu_ipc_memory.py) from the vLLM project at `179dd0fa9` (Apache-2.0).
- `indexer_workspace.py` adapts the [vLLM DeepSeek V4.1 indexer](https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/models/deepseek_v4_1/attention.py) by the vLLM contributors at `179dd0fa9` (Apache-2.0). Its shared FP8 prefill gather has room for all the compressed rows the metadata builder packs together. The patch also shortens the lifetime of logits in [the sparse attention indexer](https://github.com/vllm-project/vllm/blob/179dd0fa9/vllm/model_executor/layers/sparse_attn_indexer.py) at the same revision and license. The CPU fixture contains its prefill loop. Chunk boundaries, candidate selection, logits widths and KV precision are unchanged.
- `fair_prefill.py` and its CPU tests use the [vLLM scheduler and KV allocator interfaces](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/v1/core) at `179dd0fa9` (Apache-2.0). The local tests use the recipe's existing pinned scheduler fixture.
- `rope_runtime.py` uses the [vLLM DeepSeek-V4.1 RoPE builder](https://github.com/vllm-project/vllm/tree/179dd0fa9/vllm/models/deepseek_v4_1/common) and `DeepseekV4ScalingRotaryEmbedding` from `179dd0fa9` (Apache-2.0). `tests/check_rope_native.py` reads those methods from a local copy of the same source.
- `priority_graphs.py` uses the target and DSpark capture and dispatch interfaces. `dspark_alias.py` uses the shared vocabulary loader. The fused prefill adapters use the math in `fused_inv_rope_fp8_quant.py`.
- `dspark_resident.py` uses the pinned DSpark loader and DeepGEMM FP4 interfaces. The selector consumes anonymous draft route counters.
- `dspark_route_audit.py` relies on vLLM's draft query layout. `vision_rank0_only.py` uses its DeepSeek-V4.1 vision modules and `AutoWeightsLoader`.
- The e23-1214 gateway reads image dimensions and restores low-detail EXIF orientation with [Pillow 12.3.0](https://github.com/python-pillow/Pillow/tree/12.3.0) (MIT-CMU). CPU tests also covered [Pillow 10.2.0](https://github.com/python-pillow/Pillow/tree/10.2.0) (HPND) and [Pillow 13.0.0](https://github.com/python-pillow/Pillow/tree/13.0.0) (MIT-CMU). Its token calculation follows the DeepSeek 1214 reference below and the EXIF orientation handling in vLLM `179dd0fa9` (Apache-2.0).
- `vision_1214.py` follows DeepSeek's [1214 image processor](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/image_processor.py) and [causal attention](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/inference/model.py) (MIT). It configures `vllm/models/deepseek_v4_1/common/mm_preprocess.py` from the pinned vLLM `179dd0fa9` image (Apache-2.0).
- `compression_ring.py` adapts `vllm/models/deepseek_v4_1/compressor.py` and `vllm/models/deepseek_v4_1/common/ops/fused_compress_quant_cache.py` from the pinned `179dd0fa9` image. It preserves ratio-2 compressor state across speculative rollbacks.
- `decoder_replay.py` adapts CED bounded decoder replay from [ivanium #58132](https://github.com/vllm-project/vllm/commit/4b2e1cfa7b8094f1a9547aee41c39e05d2ce5c97), [Juntian777 #59532](https://github.com/vllm-project/vllm/commit/eb2901b7356dd6782b7418ac071d3cf56ce018f7) and [gcanlin #59894](https://github.com/vllm-project/vllm/commit/ad73a4740dd780c5620099261738a30b979b262c).
- The packed KV planner and batched sliding-window metadata use aabbccddwasd's PR #60996 for [group sizing](https://github.com/vllm-project/vllm/commit/7cfa7a775ff73cf52a69885d255ca1fa40fbc579), [metadata](https://github.com/vllm-project/vllm/commit/8e17826dc98af2f667e9be5f38f48ca05c96ff15) and [allocator accounting](https://github.com/vllm-project/vllm/commit/e11bad7be5d67bcf4b3f6612e7ade4c2a304ed7d). The indexer uses the [v0.32.0rc1.dev190 ragged guard](https://github.com/vllm-project/vllm/tree/3f1bcfd82bb2e93fcd364fc7a5491718453a77e2).
- [esmeetu #74276](https://github.com/vllm-project/vllm/commit/3c1f1a8afc11d9c6029734740b7a623ad78208dd) documents the 1214 variant. `parser_toolcalls.py` ports [Ritish017 #75792](https://github.com/vllm-project/vllm/commit/5ca00bf9cf53239bb95a3568bef2c8badf017df7) for parallel arguments and [RedHeartSecretMan #73873](https://github.com/vllm-project/vllm/commit/5cce60f84f11e296cc4c435eddca97a7338c63e7) for orphan DSML tokens.
- The [parser regression tests](tests/test_parser_toolcalls.py) adapt the PRs' DeepSeek-V4.1 test cases and their shared [vLLM replay harness](https://github.com/vllm-project/vllm/blob/5cce60f84f11e296cc4c435eddca97a7338c63e7/tests/parser/engine/replay_harness.py). The [port notes](docs/TOOL_PARSER_PORT.md) describe the CPU checks and coverage limits.

### Other sources and experiments

- [Tech2Wild / Tony and Kai](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks/tree/ca662ac35193c69ace9cee37f13a94abf2eff0fc/patch) provided the disk-backed Engram row-read pattern. Two original helpers are retained in `docker/patch/attic` with their [MIT notice](docker/patch/attic/LICENSE.Tech2wild).
- [MiaAI-Lab's EXL3 kit](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/tree/6f7d1590ad49a2b8995188e45d7b9db31e677452) informed page-cache release, allocator trimming, indexer sizing and [mrexodia's prefix retention setting](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/pull/21). The [historical cooperative MoE experiment](docker/cooperative/BUILD.md) includes [AGPL-3.0](docker/cooperative/LICENSE.MiaAI-Lab) sources from that kit, with MIT ExLlamaV3 [kernel](https://github.com/turboderp-org/exllamav3/tree/58d4d7322a1b3bd70aae8412487b21cc5e205cf4) and [header](https://github.com/turboderp-org/exllamav3/tree/02aef45cd681b960a00afcd0749a4ab99e6c1bfe) contributions.
- `moe_rmix_reduce.py` and its checks extend the [sfxnz 1017 prefill kernels](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark/tree/98341aa40deb8fc67e7b9179d4e0f7977f9e91bd) (MIT) using the vllm-exl3 routing interface listed above.
- Earlier sfxnz work includes the [1017 recipe](https://github.com/sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark/tree/98341aa40deb8fc67e7b9179d4e0f7977f9e91bd) for NCCL and prefill and the [Qwen4 AIO implementation](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark/blob/2243eea5069657af8cadf374a39fd8982c4da78d/kernels/ple_aio_offload.py) for Engram staging. These original contributions are MIT. `engram_cg_overlap.py` adapts the Qwen4 graph extension at development revision `26073c8e2065f25e4d179f61a9e8bc5051c0111e`. [NOTICE](NOTICE) records file hashes for that version and the related `mxfp8_fusion_sm121.cu` wait-and-copy kernel.
- [Snowflake ArcticInference](https://github.com/snowflakedb/ArcticInference/tree/aca5d9a8a62474035c15d114d40a01abc8c94b51) (Apache-2.0) and [Blumer et al. (1985)](https://www.sciencedirect.com/science/article/pii/0304397585901574) informed suffix automaton drafting.

### Evaluation and comparisons

[OpenAI GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) and [Hendrycks et al. MMLU](https://github.com/hendrycks/test/tree/4450500f923c49f1fb1dd3d99108a0bd9717b660) are MIT. [Evaluation data](tests/quality/README.md) records both notices and the public-domain [Project Gutenberg](https://www.gutenberg.org/) source editions.

The [prose gate](docs/PROSE_GATE.md) uses the pinned DeepSeek tokenizer, configuration and Engram implementation. The API fixtures capture `deepseek-recipe` 0.2.0 behavior. The gateway prompt, fallback and stream fixtures use [DeepSeek's MIT V4.1 tokenizer](https://github.com/deepseek-ai/deepseek-recipe/blob/935817c66f5d6e64838f419692545f06787e485f/static/tokenizers/v41/tokenizer.json).

The external [bertholomus/TensorFold benchmark](https://github.com/bertholomus/TensorFold/blob/fe6f9f7b373db76422ddfa121577238474c0a1b7/tools/dsv41/kit_bench.py), [sudoingX v2.1 results](https://github.com/sudoingX/dgx-spark-deepseek-v41/blob/a66a7f291097df7f44828911c67dd4d8d3c4c5ae/BENCHMARKS.md) and [MiaAI-Lab 1214 TensorFold recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/f8a363081c04248f061b7432c17afa0036156c00) are Apache-2.0 comparison references only. None is bundled.
