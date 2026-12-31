# 1214 settings and historical experiment notes

Use `recipe.yaml`, `run.sh` and `docker/patch/sitecustomize.py` for the pinned
1214 stack. The historical sections describe earlier images and weights.

## 1214 launch defaults

On the head node, export `WORKER_HOST` with the worker’s SSH destination.
The head discovers `HEAD_IP` on `IFACE` unless you set the address.
Follow the [two-node setup](README.md#quick-start) before launching.
Stop an existing server from its original checkout before you upgrade.

The launcher schedules four requests by default. Each has a 500,000-token
window including output. It reserves 3.5 GiB of KV per rank. Treat four
simultaneously full windows as a target until a live run establishes
overlap, retrieval and memory headroom. Use `MAX_NUM_SEQS` to change
the slot count. See [the live procedure](docs/TP2_DIAGNOSTICS.md).

With `NUM_SPECULATIVE_TOKENS_PER_BATCH=0`, the default DSpark width is
five. The default capture sizes are `[1,5,6,10,12,15,18,20,24]`.
The optional schedule `1-2:5,3-4:3` captures
`[1,4,5,6,8,9,10,12,16]` with per-batch drafting. Its last tier
extends through any remaining slots. Disabling per-batch drafting keeps the maximum width.

Use `VALIDATE_ONLY=1 ./run.sh` to inspect the current arguments before a run.

## Selected 1214 controls

The table includes opt-in examples. Verify each default in the launcher.

| Setting | Purpose | Conditions | Checks |
|---|---|---|---|
| `DSV41_DSPARK_RESIDENT=0` | Three 128-bit masks select resident draft experts during paired TP2 loading. See [DSpark residency](docs/DSPARK_RESIDENCY.md). | Frees part of the three draft expert slabs on both ranks. Dropped expert contributions can lower proposal acceptance. | Experimental. Refit for each checkpoint and workload. The target keeps every expert. |
| `DSV41_UMA_SOFT_GIB=4` | Reserve 4 GiB per host by default. | Align this setting with your host memory watchdog. | Check remaining memory during startup and requests. |
| `DSV41_ENGRAM_CG_OVERLAP=0` | Use ordinary Engram staging by default. | Mode 1 requests mapped graph replay after the host completes both reads. | Experimental. The device wait has no timeout. |
| `DSV41_MOE_PREFILL_GU128=0` | Use 64-row gate and up tiles by default. Mode 1 selects hybrid tiles and mode 2 uses 128 rows. | Modes 1 and 2 need a matching extension. | Check the `gu128` value in the startup log for each rank. |
| `DSV41_MOE_RMIX_FIXED=0` | Reduce separate FP32 route slots in router order on 1214 mixed-K eager prefill. | Requires tensor cores, FP8 mode 1 and BF16 output off. | Experimental. Tile scratch trades memory and throughput for repeatability. |
| `DSV41_MOE_RMIX_FP16_DN=0` | Use FP16 for mixed-K down projection with FP8 gate and up. | Same prerequisites. Independent of slot order. | Experimental. Verify quality and prefill cost separately. |
| `DSV41_TRANSIENT_LM_UNPACK=0` | Use temporary workspace for eager output projections beyond the GEMV range. | Requires the verified TP2 target MXFP6 head and released FP8 tensors. | Experimental. Captures keep their buffers. Check the armed and used markers separately. |
| `DSV41_CED_CHUNK_WAVEFRONT=0` | Reduce decoder rows by stage across prefill chunks. | Requires exact decoder replay, one cold text request and a verified cache mask. | Experimental. Other batches use ordinary replay. |
| `DSV41_ORDERED_INDEX=0` | Order dense and sparse attention IDs without changing membership. | TP2 DSpark adaptive verification, 64-token blocks, graphs, strict patches and warmup. | Cutoff ties can change the selected set. Require scratch and capture markers on both ranks and no bypass. |
| `DSV41_DSPARK_AUX_ONLY=0` | Release the MTP residual when DSpark only needs auxiliary layers 37, 38 and 39. | Requires the 1214 TP2 pair, V2, DSpark and strict patches. | Experimental. Verify both ranks before serving. |
| `DSV41_ASYM_EMBED=0` | Set to 1 for asymmetric BF16 input rows on the untied 1214 target with DSpark or no draft. Requires the paired TP2 launch and strict patch loading. | The worker stores 630.625 MiB more and the head stores that much less. LoRA, pipeline parallelism, alternate quantized input tables and extra vocabulary rows are unsupported. | Experimental. Audit both ownership spans and confirm the worker has sufficient memory under load. |
| `API_LOCAL_ONLY=0` | Set to 1 to bind the HTTP API to 127.0.0.1 for local tests. | Covers both gateway and direct vLLM modes. The TP interfaces remain unchanged. | Default keeps the LAN listener. |
| `DSV41_API_INPROC=0` | Set to 1 to run EngineCore and rank zero in the API process on the pinned DSpark TP2 pair. | Avoids one Python runtime on the head. The gateway and remote worker remain separate. | Experimental. Check both thread markers and cancellation before benchmarking. |
| `DSV41_ROPE_RUNTIME=0` | Native RoPE tables by default. Set to 1 to materialize only the configured context on both ranks. | Leaves both frequency schedules and all speculative positions unchanged. FP32 phase tiles use at most 8 MiB. | Experimental. Check `runtime RoPE engaged main` and `runtime RoPE engaged compressed` on each rank. Unsupported configurations keep the native cache and fail strict engagement. |
| `DSV41_PREFIX_EDIT_REPLAY=0` | Keep optional prompt checkpoints 256, 512, 1024 and then twice as many tokens before the last aligned boundary. Each checkpoint must fit inside the exact decoder replay tail. DSpark writes the matching rows. | Experimental. Requires TP2 DSpark, packed 64-token blocks, strict patches, prefix fallback, draft slicing, warmup and strict audit. Set `DSV41_DECODER_REPLAY_ROWS` above 2670. Use retention 0 or a multiple of 128 above 128. Wider replay adds cold work. Extra cache pages can reduce capacity. | |
| `DSV41_PREFIX_RECYCLE_DUPLICATES=0` | Set to 1 to recycle an older free copy first when a fresh full compressed page has the identical V1 key, group and boundary. Reuse can protect idle session windows during repeated prefills. The physical KV budget is unchanged. | Experimental, off by default. Applies to the local packed cache. Inspect the head log for `prefix duplicate recycling armed` and `moved first free full page`. Cache eviction remains possible under pressure. | CPU differential check with the pinned source via `python3 tests/check_prefix_recycle_native.py /path/to/vllm` |
| `DSV41_SCHED_FAIR_PREFILL=1` | Share concurrent text prefill rows using the remaining step budget, draft slots, attention windows and projected KV pages. Requires positive `DSV41_SCHED_PREFILL_CAP`. A single text prefill keeps its full budget. Incompatible arrivals may wait for an active group to finish prefilling. | **Off by default.** Strict startup checks the scheduler on the head. Confirm `fair prefill engaged` in the head log during a multi-request wave and [measure simultaneous context](README.md#measure-simultaneous-context). | |
| `DSV41_STARTUP_TP_GUARD=0` | Set to 1 for a two-node TP2 launch with pinned KV, the in-process follower and the NCCL eager twin. During the follower startup profile it polls the enqueue stream so vLLM can process a graceful shutdown before waiting for GPU synchronization. The startup audit requires a positive operation count and restoration of the original router. The guard leaves decode and graph replay unchanged. It cannot recover a stuck driver or synchronous NCCL enqueue. | | |

## Historical record only

The following September and 1017 notes preserve implementation details,
earlier failures and checks. Phrases such as “default” and “serve up” refer
to the original campaign. Older context guards and memory settings do not
apply to 1214. For measurements use the [current protocol](ARMS.md).

**Pack history.** Rows and rounds from before the 1017 retarget measured the
Sept 2.0 bpw pack (`sfxnz/DeepSeek-V4.1-Flash-EXL3`) on the Sept model. Their
evidence (`evidence/`, `results/RESULTS.md`, `results/2026-09-*`) lives in the
Sept recipe repo (https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark @ 3de9146), not in this one. A number is a 1017
measurement only where the row says 1017; 1017 evidence is under
`results/2026-10-18-1017/` ("1017 retarget" below, and the "1017 release" round
at the end of the round log).

Older experiment data belongs to the hardware, image and pack used for that run.

## vLLM engine flags (run.sh)

api-parity rows (2026-10-22: here, in the env table, in the API gateway table and in the image patches table) cite `results/2026-10-22-1017-api-parity/`: findings by track and id are in its `research/<track>.md`, and the `harness/...` scripts and outputs a row names are under that folder. The checks ran CPU-only in the e16-rows image; boot APIG (`APIG/` there) ran the stack tip.

| Flag / value | What | Why | Effect |
|---|---|---|---|
| `--tensor-parallel-size 2` `--nnodes 2` | One GB10 rank per Spark | The 1017 2.70 bpw pack loads 97.73 GiB per rank (1017 boot D1); one UMA cannot hold it | **required** |
| `--distributed-executor-backend mp` | Multiproc within node | vLLM TP across 2 nodes via master-addr | **required** |
| `--max-model-len 500000` | Window per session (4-session default, perf2) | The 3.875 GiB pool holds four 500K sessions without preemption at `MAX_NUM_BATCHED_TOKENS=8192` with packed KV groups; four 524,288-token sessions need 3.99 GiB there, so the window is 500,000, not 2^19 (`MAX_MODEL_LEN=524288` fits four sessions at `MAX_NUM_BATCHED_TOKENS=4096`; `--max-num-seqs` row). 500,000 is not a multiple of 64: the e15 paths read handle it (cdiv block counts, block tables padded to 128 tokens, compressed lengths 250,000 / 500,000); DeepGEMM's paged-MQA logits width is not checked, so the first boot and needle are the check (500,096 = 3,907 x 128 is the fallback). V4.1 Flash ships CSA2 1M context: `MAX_MODEL_LEN=1048576` still boots (packed: 1.73x of one 1M request, CPU planner; D1 ran it with the image's grouping) | guard at 1M (`FORCE_UNSAFE_CTX`) |
| `--max-num-seqs 4` | Running requests | perf2 occupancy row (kv-pack, 2026-10-19, CPU: e15's planner and KVCacheManager with the recipe page pins; the boots log the same token count): with `DSV41_KV_PACKED_GROUPS=1` four sessions growing to 500,000 tokens at once fit without preemption in 3.82 GiB (`MAX_NUM_BATCHED_TOKENS=8192`) / 3.59 GiB (4096) of the 3.875 GiB pool; four full 524,288-token sessions need 3.99 / 3.75 GiB. With the image's 18 groups the pool holds 4 x ~282K (8192 at 524,288). Sept pack: occupancy measured for 2 | guard >4 (`FORCE_UNSAFE_CTX`); GPU: boots I1-I4 (`results/2026-10-19-1017-perf2/`) serve 4 sessions at 500,000 with `GPU KV cache size: 1,471,832 tokens` (2.94x, the CPU prediction) under strict audit; MemAvailable minima per phase in each boot's `numbers.txt` (lowest: head 1,626 MiB during I4's prefill micro bench); the 4-session resident soak ran on the full stack's defaults (FINAL: 4 x ~447K tokens resident, 0 preemptions, KV usage peak 0.876, `results/2026-10-19-1017-perf2/FINAL/soak.txt`) |
| `--max-num-batched-tokens 8192` | Chunked-prefill chunk | **measured local optimum** (2026-09-18): 2048 → pp@16k −28%, 16384 → pp@64k −12% and needs +1 GiB KV to even boot; see `results/RESULTS.md` E1/E2/E2b |
| `--kv-cache-dtype fp8` | KV cache storage | KV bytes/token halved vs bf16; CSA2 + indexer pages | measured vs auto in early packs |
| `--kv-cache-memory 4160749568` (1017 default) | 3.875 GiB KV pool | The 2.70 bpw 1017 pack loads 97.73 GiB/rank (Sept 2.0 pack: 75.58), so 8 GiB no longer leaves a MemAvailable floor; 4.5 GiB would leave head ~3.7 GiB MemAvailable after the smokes, below the 4 GiB floor target | **measured (1017 boot D1)**: "GPU KV cache size: 1,108,848 tokens", 1.06x of one 1,048,576-token request. At the 524,288 window: 975,641 tokens, 1.86x with the image's 18 groups (logged, perf2 baseline boot B0). At the 500,000 default: 1,471,832, 2.94x with packed groups (CPU planner, not yet logged; image's groups 964,308, 1.93x). MemAvailable (head / worker): min during boot 4.6 / 5.4 GiB, after smoke 4.3 / 5.9 GiB; normal serving incl. the 128k needle stayed >= 3.8 GiB; min under all D1 tests 3.17 GiB (head, ~10 s, during quality_eval's nll component: prompt_logprobs full-vocab logits on the head); the memory watchdog never tripped; `results/2026-10-18-1017/boot-d1/` |
| `--kv-cache-memory 8589934592` (Sept 2.0 pack, history) | 8 GiB KV pool (Sept default) | **measured keep on the Sept pack (E5, 2026-09-19)**: pool grows to 2,289,205 tokens = 2.18× concurrency at 1M ctx (4 GiB held exactly 2×1M with zero prefix-cache slack); pp/tg/correctness/e2e all unchanged; 16 GiB still free for Engram staging | guard at 8 GiB (`FORCE_UNSAFE_CTX`) |
| `--gpu-memory-utilization 0.75` | UMA fraction | Left ~25 GiB for Engram staging + OS on the Sept pack (75.58 GiB/rank); on 1017 (97.73 GiB/rank) the headroom is the MemAvailable floors in the KV row | **required** (0.9 OOMs boot) |
| `--block-size 64` | KV pages | FlashInfer SM120 DSV4 decode kernel is compiled for page 64 | **required** (32 breaks decode kernel) |
| `--quantization exl3` | Loader | Native MXFP4 experts ≈130 GiB/rank do not fit 121 GiB UMA | guard (`FORCE_UNSAFE_QUANT`) |
| `--speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"greedy"}'` | DSpark MTP drafting | Draft width depends on the pack and runtime. | Earlier DSpark tests used different acceptance and sampling regimes. |
| `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,3,4,6,8,9,12,16],"custom_ops":["all"]}'` | CUDA graphs incl. draft; run.sh derives the sizes as {1} ∪ {s·k, s·(k+1)} for s ≤ `MAX_NUM_SEQS` when `COMPILATION_CONFIG` is unset (`[1,3,4,6,8]` at 2 sessions) | Eager decode wastes ~4 µs/launch × ~11 kernels/step; matched sizes avoid padding the verify batch | **measured**: see `evidence/c1-graphs234`, `evidence/vision-on-sampled`; matched captures +5.5% (R16, 27.27→28.76) |
| `--mm-processor-cache-gb 1` (`MM_PROCESSOR_CACHE_GB`, vision on only) | MM processor cache cap | vLLM's default 4 GiB is mirrored in the API server and EngineCore, both on the head: up to +8 GiB with many distinct images (perf2 memory report) | on since perf2 kv-pack: boots I1, I3, I4 pass the quick-quality vision check with it (`results/2026-10-19-1017-perf2/I4/quick.json`); the head-growth cap itself is not measured (no many-image test) |
| `--prefix-cache-retention-interval 4096` (`PREFIX_CACHE_RETENTION_INTERVAL`) | Sliding-window prefix-cache checkpoints | e15 defaults to 0: SWA blocks keep their hash only at the replay boundary (`num_prompt - 1`) and shared-prefix junctions (`single_type_kv_cache_manager.py` `reachable_block_mask`); 4096 also keeps a checkpoint tail per 4096 tokens, so a follow-up that diverges inside the old prompt recomputes at most ~4096 tokens. Retained blocks are freed blocks that keep their hash (evictable), not extra pool. Must be a multiple of the scheduler block (128). External report: Mia kit 4096 fixed zero-hit prefix caching for hybrid SWA + DSpark (identical resend 63 s -> 0.46 s), not reproduced here | **measured (perf2 boots)**: the repeat of a request that shares a 16K prefix with an earlier one (`f_identical_to_e`) hits 28,672 tokens on I2 (4096, decoder replay off: the last 4096 checkpoint) against 16,384 on B0 (interval 0), and 32,128 on I4 (4096 with decoder replay, prefix-end fallback and reply retention) (`results/2026-10-19-1017-perf2/I2/numbers.txt`, `results/2026-10-19-1017-perf2/I4/prefix_cache.json`) |
| `--kernel-config '{"enable_flashinfer_autotune":false,"enable_jit_warmup":false}'` | Disable SM120 sparse-MLA autotune | Autotune feeds DeepGEMM paged-MQA which asserts `block_kv∈{32,64}` and crashes warmup | **required** for boot with graphs |
| `--tokenizer-mode/--tool-call-parser/--reasoning-parser deepseek_v41` | Native parsers | V4.1 chat template + tool format | **required** for tool-call eval |
| `--default-chat-template-kwargs '{"thinking":false}'` | Thinking off by default, no default effort | Recipe ships fast-answer default; caller can override per request. Since api-parity 2/5 the default sets no `reasoning_effort` (it was `low`): a request that turns thinking on without an effort gets the encoder's `high` (75), the DeepSeek API default, instead of 50. Thinking-off prompts never render the effort (`render_reasoning_effort` in the image's `vllm/tokenizers/deepseek_v41_encoding.py`), and every in-repo client sends `thinking` explicitly, with an effort whenever it turns thinking on, so the quality baseline and goldens still apply | quality tradeoff - see `results/RESULTS.md` baseline notes. **api-parity render R6**: with this default, `ctl_ctk_thinking` and `ctl_ctk_enable_thinking` render the API's token IDs through the image's renderer (effort 75, 46 ids; 50 under the old default) (`harness/render/out/whatif_default_ctk_no_effort.json`) |
| `--exclude-tools-when-tool-choice-none` | `tool_choice: "none"` renders no tools | The DeepSeek API drops the tool block under `none`. Stock vLLM still renders it and only skips tool parsing, so the model reads tools it may not call (379 prompt ids against the API's 40 on the thinking case) | **api-parity render R7 / structured S7**: with the flag both `tools_choice_none` cases render the API's token IDs (chat 15, thinking 40; `harness/render/out/whatif_exclude_tools_none.json`). `EXTRA_ARGS=--no-exclude-tools-when-tool-choice-none` restores stock |
| `--structured-outputs-config '{"backend":"xgrammar"}'` | Structured-output backend pinned | Stock `auto` validates each request against xgrammar and falls back to guidance, but the engine builds one backend, from the first structured request after boot (`v1/structured_output/__init__.py` `grammar_init`). If that request is a `json_schema` xgrammar rejects (`multipleOf`, `pattern` with `maxLength`), the engine runs guidance, which cannot compile the deepseek_v41 structural tag: every later required or named `tool_choice` fails (`KeyError: 'triggers'`) until restart. Pinned, such a schema is a 400 at validation (under `auto` it was served: by guidance when first, else by the xgrammar engine). Requests `auto` sent to xgrammar are unchanged, and `--reasoning-parser` still gates the grammar on `</think>` | **api-parity structured S11** (`harness/structured/backend_pinning_check.{py,txt}`): guidance engine: the required structural tag fails with `KeyError: 'triggers'`; xgrammar engine: it compiles; `[xgrammar] multipleOf json_schema -> VLLMValidationError`. The perf2 grammar check with DSpark (D4, `auto`, schemas xgrammar accepts) was 7/7 (`results/2026-10-19-1017-perf2/D4/grammar.txt`). `EXTRA_ARGS='--structured-outputs-config {"backend":"auto"}'` restores stock |
| `--enable-prompt-tokens-details` | Usage reports cached prompt tokens | The DeepSeek API returns `prompt_tokens_details.cached_tokens`; the API gateway (`API_GATEWAY=1`) takes the count from vLLM's final usage | response shape only: usage gains `"prompt_tokens_details": {"cached_tokens": N}` on Chat Completions, Completions and Responses (streamed with `include_usage` only). On `/v1/messages`, cached tokens move from `input_tokens` to `cache_read_input_tokens`, Anthropic's convention. **api-parity protocols P21, parsing D7**. `EXTRA_ARGS=--no-enable-prompt-tokens-details` restores stock |
| `--host 127.0.0.1 --port 8001` (`API_GATEWAY=1`, head; `0`: `--host 0.0.0.0 --port 8000`) | vLLM's API server behind the API gateway, on loopback | The gateway owns `PORT`; nothing outside the head reaches vLLM directly. Tools on the head still can (`VLLM_PORT`) | **API_GATEWAY=0 is the legacy command**: the dry run's head and worker `docker run` equal the base commit's, 313 / 306 argv items (`harness/wiring/legacy_diff.txt`) |
| `--max-logprobs 21` (`API_GATEWAY=1`, both ranks) | Logprob cap 21 (vLLM's default is 20) | The gateway asks vLLM for N+1 logprobs, so the API's `top_logprobs` 20 stays exact. On both ranks so their serve args stay identical. `max_logprobs` is in vLLM's `ModelConfig.compute_hash` (not among its ignored factors), so the first boot after switching `API_GATEWAY` compiles again | - (vLLM checks requests against it; the sampler sizes logprobs per batch from the requests, `v1/sample/sampler.py`) |
| `--language-model-only` NOT set; `--mm-encoder-tp-mode data` | Vision on | V4.1 Flash is multimodal; data-parallel encoder | measured `evidence/vision-on-sampled` (14.66 vs 15.1 LMO ≈ noise, kept vision) |
| `--trust-remote-code`, `--served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1017` | Identity | Clients send the official 1017 id | - |

## Container / fabric env (run.sh)

| Env | Value | Why | Effect |
|---|---|---|---|
| `NCCL_IB_HCA=rocep1s0f1` (+`NCCL_NET=IB`, `NCCL_CROSS_NIC=1`, `NCCL_NVLS_ENABLE=0`, `NCCL_CUMEM_ENABLE=0`) | Pin one HCA | GB10 exposes 4 HCAs, 2 are DOWN; default selection hangs TP | **required** |
| `NCCL_SOCKET_IFNAME/GLOO_SOCKET_IFNAME/TP_SOCKET_IFNAME=enp1s0f1np1` | Pin TCP iface | Avoids routing over the management NIC | **required** |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Allocator | Fragmentation with the 405 GB pack + graphs | avoids late-boot OOM |
| `TORCH_CUDA_ARCH_LIST=12.1a` `FLASHINFER_CUDA_ARCH_LIST=12.1a` | JIT arch | GB10 is SM121; wheels default misses some kernels | **required** for exl3 CUDA JIT |
| `VLLM_PLUGINS=vllm_exl3` + sitecustomize `load_general_plugins()` | Plugin load in every proc | EngineCore resolves `--quantization exl3` before plugins load | **required** |
| `VLLM_EXL3_MOE_KERNEL=native` | Fused p2b MoE | Native 5120×1152 CFG=1 tile vs generic `exl3_moe` | Historical tile comparison in `evidence/p2b-cfg1`. |
| `VLLM_USE_BREAKABLE_CUDAGRAPH=1` | Breakable graphs | Graph capture survives spec-decode shapes on SM121 | **required** for graphs+DSpark |
| `DSV41_ALLOW_CUDA_GRAPHS=1` | Un-stub warmup | Re-enables `compile_or_warm_up_model` after DeepGEMM warmup stub | **measured**: graphs cell in RESULTS |
| `VLLM_ENGINE_READY_TIMEOUT_S=3600` | Boot patience | 405 GB pack load + graph capture (1017 boot D1: ~11 min, load 508 s head / 305 s worker) | - |
| `DSV41_ENGRAM_DISK=1` | Engram on NVMe | 196B Engram pinned in UMA OOMs a Spark | guard (`FORCE_UNSAFE_ENGRAM`) |
| `LANGUAGE_MODEL_ONLY=0` | Vision weights loaded | See flag row above | - |
| `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=256` | Adaptive verify profile | Spec verification profile context | default kept |
| `VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1` (`API_GATEWAY=1`, both ranks) | vLLM's scale-out routes, among them `/inference/v1/generate` (token IDs in, token IDs and logprobs out) | The gateway renders and encodes the prompt itself and streams token IDs from this route. Only the API server reads it (`entrypoints/scale_out/factories.py`), so it is inert on the headless worker, and vLLM keeps it out of its compile hash (`envs.py`); setting it on both ranks keeps their env identical | - |
| `VLLM_MAX_STOP_STRINGS=16` (recipe.yaml, forwarded) | Stop strings per request | The DeepSeek API takes up to 16 stop strings. vLLM's default 4 makes a request with 5 to 16 a 400 (Chat and Completions `stop`, Messages `stop_sequences`). The API server reads it when it imports its request models, so it is container env | **api-parity sampling S8 / protocols P14**: stock, 5 and 16 stop strings are a 400 where the API accepts them; 17 is a 400 on both. `VLLM_MAX_STOP_STRINGS=4` restores stock |
| `HF_XET_HIGH_PERFORMANCE=1` (download path) | Xet on | Engram shards ~95 GiB need xet | - |
| `NCCL_BUFFSIZE=1048576` `NCCL_LL128_BUFFSIZE=262144` `NCCL_PROTO=^LL128` `NCCL_MAX_NCHANNELS=8` | NCCL AR-tail set | Smaller pinned buffers; LL128 off (isolated AR: LL 43.0 µs vs LL128 81.8 µs, E10) | The original comparison also checked prefill and available memory. |
| `DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4` (1017 default) | Release cached allocator blocks after a >= 8192-token prefill step while MemAvailable is below 4 GiB (Sept: 2.5) | At 97.73 GiB/rank the post-smoke MemAvailable was 4.3 / 5.9 GiB on boot D1 (head / worker), so 2.5 would let long prefills eat the last headroom before releasing; 4 matches the 4 GiB floor target. Costs prefill throughput when it fires (~20% at 50k on mia's box, every chunk) | **1017 boot D1** (with it on): pp_novel 4k / 16k / 64k 795 / 755 / 733 tok/s; normal serving incl. the 128k needle stayed >= 3.8 GiB MemAvailable. No pp_novel A/B against 2.5 is recorded. Long-context trace: 256k needle 3/3 and 1M needle 3/3, head dips to 2.1–2.8 GiB at prefill boundaries and 1.8 GiB during 1M tokenization (each 2 s or less), watchdog never tripped; `results/2026-10-18-1017/boot-d1/` |
| `DSV41_PREFILL_EMPTY_CACHE_HOLD=1` `DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB=3` `DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB=1024` | During long prompts, the launcher releases cached blocks if available memory falls below 3 GiB or unexplained pool growth exceeds 1,024 MiB. The standalone hook uses 150 MiB if that setting is absent. A zero growth setting disables only the growth check. The last step uses the prompt completion rule above. Enable `DSV41_PREFILL_MEM_LOG=1` for per-step details. Set `DSV41_PREFILL_EMPTY_CACHE_HOLD=0` to apply the preceding rule at every long step. | A release between two chunks of one prompt cannot lower the next chunk's peak (it needs the same blocks within a second); it turns them into page reclaim inside cuMemCreate with the GPU idle. perf2 baseline B0c torch profile, 16K prompt: chunk 1 mapped 82 x 20 MiB expandable-segment pages (1,640 MiB) in 3,904 ms of cuMemCreate on head (median 15.9 ms, p90 99.7 ms, max 341 ms per page) and 897 ms on worker (median 1.0 ms); chunk 2 mapped nothing; chunk 1 took 16.2 s vs 11.5 s. The uncontended path is 0.6-1 ms per page, so the cost is kernel reclaim / swap-out at low MemFree, not page size or zeroing. B0c 64K prompt (8 chunks, TTFT 94 s): MemAvailable jumped 0.7-1.8 GiB at 6 chunk boundaries on head and 4 on worker before the last chunk (releases; worker logged `empty_cache #10` by seq 40,950), and each following chunk mapped the pages again; minimum 3,097 / 3,545 MiB. Where the pages go (kernel neighbours and sizes): layer 0 attention (wq_b output and padded q, 2 x 256 MiB), layer 1 Engram (wkv output, post-wkv residual) and attention, layer 37 (16 pages = one [8190, 4, 5120] bf16 tensor, matching the DSpark tap's `final_aux_recon` that the model loop keeps to the end of the forward) (`perf2/prefill-mem/`) | **Previous tests used HOLD=1, FLOOR 3 GiB and GROWTH 150 MiB. Head memory can still fall below the safety floor.** (perf2 prefill-mem). With decoder replay on at B=8192 (the defaults) no boot tripped memwatch (2 s samples, floor 1,536 MiB): D4 ran 4K-64K prompts twice each and its lowest head sample was 1,551 MiB, at the start of its first 64K prompt; KP-B ran one 64K prompt and KP-C only the quick quality needles (8K, 32K), lowest 2,058 / 2,783 MiB. Off those defaults head tripped: PM-A1 (replay off) on both of its boots, in the second chunk of a 102K and of a 64K prompt; PM-B4K (replay on, `MAX_NUM_BATCHED_TOKENS=4096`) on its sixth consecutive 64K prompt; NOREL (no releases, `DSV41_PREFILL_EMPTY_CACHE_TOKENS=100000000`) in its second 32K prompt with the pool flat, so the floor releases are what keeps head up. PROBE (`DSV41_PREFILL_MEM_PROBE=1`, replay off) puts the drop on rank 0 only: 0.8-2.8 GiB of MemFree outside the torch pool in a long prompt's first chunk, which no flush returns (sync, gc, pinned host cache, mempool trim, graph memory trim, stack limit, a 2 s idle wait) and the next forward step does; FINAL traced it to free pages parked on the kernel's per-CPU lists, which `DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1` (next row) counts (`results/2026-10-19-1017-perf2/FINAL/memory-micro-head.txt`, `results/2026-10-19-1017-perf2/PM-A1/`, `results/2026-10-19-1017-perf2/PM-B4K/`, `results/2026-10-19-1017-perf2/NOREL/`, `results/2026-10-19-1017-perf2/PROBE/`). Earlier boots: boot I4 (floor 2, `DSV41_PREFILL_MEM_LOG=1`, `results/2026-10-19-1017-perf2/I4/prefill-mem-steps-final.summary-head.txt`): 364 mid-prompt steps held the pool, 2 released at the floor (MemAvailable 1.59 / 1.63 GiB, 64K prompts) and 10 prompt ends released (MemAvailable < 4 GiB). Boot I5's first attempt (hold on, replay off) tripped memwatch on a 102,400-token prompt, head 4,270 -> 1,323 MiB in about 12 s (`results/2026-10-19-1017-perf2/I5/trip1/memwatch-trip.txt`); I2 (no hold, replay off) bottomed at 3,275 MiB on the same cell; the end of this row has round 2's reading of it. Host tests `tests/test_prefill_empty_cache.py` (64K prompt: 8 releases -> 1; 16K unchanged). Estimate: removes every regrowth after a prompt's first chunk, ~0.7-4 s each on head (B0c 64K 94 s vs D1 89 s; B0 64K run 2 151 s with NV_ERR_NO_MEMORY bursts); a 500K prompt has 61 chunks. MemAvailable minimum during a prefill unchanged (the pool is at its peak there either way); between chunks it stays at that level instead of the saw-tooth. Floor 2 -> 3 GiB and the growth rule after integration I4/I5 (`results/2026-10-19-1017-perf2/I4/`, `results/2026-10-19-1017-perf2/I5/`): with the hold, the pool stays flat within a prompt after its first chunk (I4 102K replay on: +82, +20, +2, +2 MiB; I5c 64K replay off: +0..+2 MiB per chunk), while head MemAvailable swings 2.3-7.2 GiB with the pool flat (a host consumer on the head node, not the pool); the I5 trip (4,270 -> 1,323 MiB in 12 s, replay off) is such a swing. A 3 GiB floor would have released at 48 of 181 hold steps on head in I4 (0 on worker) |
| `DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1` (perf2 default; 0 = raw MemAvailable) | The MemAvailable rules of the two rows above (`MEMAVAIL_GIB` at a prompt's end, `FLOOR_GIB` mid-prefill) compare available = MemAvailable + the free pages on the kernel's per-CPU page lists (`/proc/zoneinfo` pagesets `count:` lines times the page size), read once per long step. The armed line and `DSV41_PREFILL_MEM_LOG=1`'s step lines print MemAvailable, the lists and available; the step line keeps `MemAvailable X GiB action A` for the log parsers (`prefill_empty_cache.py`) | Kernel 6.7+ with `vm.percpu_pagelist_high_fraction=0`: pages on those lists are free but are not counted in MemFree / MemAvailable (section below). perf2 FINAL (plain defaults, micro block): head MemAvailable minimum 1,724 MiB with 4,123 MiB on the lists in the same second; MemAvailable + lists never below 4,047 MiB. The hook released on raw MemAvailable there: `empty_cache #3 (longest seq 49128, MemAvailable 2.45 GiB, below the 3.0 GiB floor mid-prefill)` at 05:04:36Z, when the lists held 2,925 MiB | **default on since perf2 (boot PCP1)**: PCP1 (FINAL's tree with the lists counted, `results/2026-10-19-1017-perf2/PCP1/`) ran FINAL's prefill micro bench and three 64K prompts with no trip: 0 releases at the floor and 1 `grown` release (FINAL's micro bench: 10 or more), pp_novel 4K / 16K / 64K 1,830 / 2,527 / 2,924 tok/s (FINAL 1,830 / 2,236 / 2,932; the 64K prompts 2,924 / 2,974 / 2,903), head MemAvailable + lists at least 4,093 MiB in the micro bench and 5,453 MiB over the 64K prompts (`PCP1/memwatch2-cells.txt`). Caveats: raw MemAvailable on head fell to 748 MiB in the micro bench, with 3,403 MiB on the lists in that second, because the pool stays held; head still went into direct reclaim (137,967 pages scanned against FINAL's 15,634, allocstall 3,369 against 3,810) and swapped out about 1.8 GiB (FINAL about 2.0) over the micro bench (`PCP1/memsample.tsv`); worker had no direct reclaim and no swap-out. The host sysctl in the section below is the user's choice, needs root and is unmeasured. Host tests `tests/test_prefill_empty_cache.py` (fake zoneinfo; floor and end rules with the lists counted and not counted; one reading per long step) |
| `DSV41_PREFILL_MEM_PROBE=1` (diagnostic, default 0; `=2` passive: step lines only) | Per prefill step one `probe step` line: MemFree at the step's start and end, torch's pool around it and the MemFree loss the pool does not explain, cudaMemGetInfo free, the CUDA default memory pool's reserved / used bytes and release threshold, CUDA graph memory reserved, the per-thread stack limit, torch's pinned host cache, Python GC collections per generation. `=1` also: on the first 6 steps that lose >= 512 MiB more than the pool grew, MemFree's change after torch.cuda.synchronize(), gc.collect(), the pinned host cache release, cudaMemPoolTrimTo(default pool, 0), cudaDeviceGraphMemTrim and cudaDeviceSetLimit(stack, current), then over a 2 s blocked wait with the GPU idle (late driver returns, e.g. pages the RM scrubs); and after each of the first 8 hook releases a 5 s MemFree / pool series from a daemon thread (`prefill_mem_probe.py`, through the libcudart the worker already mapped) | PM-B4K / PM-A1: head loses 1.3-2.9 GiB of MemFree at a long prompt's first chunks with the pool flat, in no /proc bucket and no RSS; worker does not (its chunk-1 drops are its page cache). The probe names the store, without nvidia-smi | **diagnostic, default 0**. GPU: boot PROBE (`=1`, replay off, `results/2026-10-19-1017-perf2/PROBE/probe-lines.txt`): on rank 0 the first chunk of every long prompt after the first lost MemFree the pool does not explain (16K prompts +1,587 / +847 MiB, 32K prompts +2,801 / +2,774 MiB), on rank 1 at most +0.5 GiB; no flush call and no 2 s settle returned it, the next forward step did. Host tests `tests/test_prefill_mem_probe.py` (fake cudart through ctypes byref, scripted MemFree and clock, the hook's step, flush and release lines, passive mode). `=1` costs a device sync, one gc.collect() and a 2 s wait on at most 6 steps per process |
| `DSV41_MODEL_LOOP_RELEASE=1` (perf2 default; 0 = the image's loop, and a container whose model.py was rewritten gets it back) | Source rewrite of `DeepseekV4Model.forward` (models/deepseek_v4_1/nvidia/model.py) at interpreter start, before anything imports vLLM: each decoder layer gets the previous layer's outputs from a list the call empties and is called through `layer.forward` when nothing hooks or compiles the module, so the layer's first mHC post / pre free them; after a DSpark tap the tap's `[T, 4, 5120]` recon is kept only when the end layer is a tap (`model_loop_release.py`). Same calls in the same order, only lifetimes change; decoder replay's anchors are outside both hunks | The stock loop's names and `nn.Module.__call__`'s argument tuples keep the hc residual (320 MiB) and the FFN output (80 MiB) alive through every layer call at T = 8190 per rank, and `final_aux_recon` (320 MiB) from the first tap to the end of the forward (the B0c profile's layer-37 growth of 16 pages) | **default on** (perf2 prefill-mem round 2): engaged on both ranks in D4 and KP-C (`results/2026-10-19-1017-perf2/D4/boot-grep-boot.txt`); its own peak cut is not measured on GPU, and head headroom is the `DSV41_PREFILL_EMPTY_CACHE_HOLD` row's; host tests `tests/test_model_loop_release.py` (hunks, exact round trip, decoder replay composition, CPython 3.12 argument hand-over shown with weak references, hook / compile fallback). Estimate: -400 MiB at each layer's prefill peak after layer 0 (-80 MiB at layer 0), -320 MiB at layers 37-42 with replay off |
| `DSV41_ATTN_OUT_DEFER=1` (perf2 default; 0 = stock) | Eager attention calls with more than 64 tokens (prefill): `o_padded` `[T, 32, 512]` bf16 is allocated after the indexer, right before `forward_mqa` writes all of it, and the projection outputs are dropped before `o_proj` (`attn_out_defer.py`; refuses unless the image's `forward` / `_sparse_indexer_and_attn` match the pinned e15 text; decode steps and capture keep the stock forward) | The stock forward allocates the output first, so it is live through the wq_b output, the padded q and the indexer logits, and keeps qr_kv / qr / kv / kv_score / indexer weights to the end | **default on** (perf2 prefill-mem round 2): engaged on both ranks in D4 and KP-C (`results/2026-10-19-1017-perf2/D4/boot-grep-boot.txt`); its own peak cut is not measured on GPU, and head headroom is the `DSV41_PREFILL_EMPTY_CACHE_HOLD` row's; host tests `tests/test_attn_out_defer.py` (the fixture's own forward: allocation order and lifetimes at each call, same result; stock order for <= 64 rows and capture; pinned texts before and after the sm120 rewrites). Estimate: -256 MiB at the indexer moment (the attention peak) and -110 MiB at o_proj at T = 8190 |
| `DSV41_ENGRAM_POST_INPLACE=1` (perf2 default; 0 = stock) `DSV41_ENGRAM_WKV_ROWS=0` (default off) | Engram layers 1 and 14, eager calls with more than 64 tokens: the post-wkv kernel writes into `hidden_states` (each program loads its whole row before it stores that row; the caller rebinds the input name to the result); `WKV_ROWS=N` also runs the wkv GEMM and the kernel per N-row slice. The first 2 eager calls compute the stock result into a fresh buffer and compare bitwise (the row split against the full-M GEMM, every slice); a mismatch disarms that part (`engram_post_inplace.py`) | The stock forward holds the input stream, the wkv output `[T, 25600]` (400 MiB) and a second stream (320 MiB) at once | **default on** (perf2 prefill-mem round 2): engaged on both ranks in D4 and KP-C (`results/2026-10-19-1017-perf2/D4/boot-grep-boot.txt`); its own peak cut is not measured on GPU, and head headroom is the `DSV41_PREFILL_EMPTY_CACHE_HOLD` row's; host tests `tests/test_engram_post_inplace.py` (the fixture's own forward with a numpy transcription of the kernel: in place and row chunks equal stock bitwise, an M-dependent GEMM and a kernel that reads a neighbour row disarm). Estimate: -320 MiB (in place) and -300 MiB more at N = 2048 at the Engram moment; the step peak is the attention's (~1.1 GiB after the cuts vs ~0.8 GiB for Engram with in place), so `WKV_ROWS` stays off: no peak gain, and the GEMM's M-independence is unproven |
| `DSV41_FAT_SCRATCH_SHARED=1` (perf2 default; 0 = stock) | vllm_exl3's fat-expert path (`apply_exl3_batched_fat`, experts with > 256 rows in a prefill call) takes its scratch from one set sized for 2,048 rows (195.9 MiB per rank) instead of one set per (256-row bucket, K_gu) that `_fat_scratch` caches for the life of the process; each key still gets the stock shapes as prefix views (`fat_scratch_shared.py`; refuses unless the image's `_fat_scratch` matches the pinned source) | One stock set is 56.25 MiB + 1.41 MiB x K_gu + 67 KiB per row (hidden 5120, intermediate 1152): 92.6 MiB at 512 rows, 194.5 at 2,048. 7 buckets (512..2,048) x K_gu 2/3 = 14 sets = 2,009 MiB per rank. The B0c 16K prefill hit all 14 in its first chunk on both ranks (fat-expert row counts and K read from the trace's kernel grids); prefill-moe's GPU bench measured 202 / 328 / 205 / 637 MiB held by single census calls, which the same shape model gives to 0.5 MiB. The loop runs one expert at a time on one stream and writes every buffer before reading it, so sharing is bit-identical | **default on since perf2 prefill-mem**. GPU, boot I4: engaged on both ranks (`fat scratch shared engaged`, one 195.9 MiB set, `results/2026-10-19-1017-perf2/I4/boot-grep-boot.txt`). With `DSV41_MOE_PREFILL_TC=1` (the default) the fat path serves only TC's self-check and verify calls, so the MemAvailable gain needs a TC-off boot and is not measured. Host tests `tests/test_fat_scratch_shared.py` (shapes of all 14 keys vs the pinned stock function, byte model, refusal), image CPU test `tests/test_fat_scratch_shared_torch.py` (e15's own fat loop with CPU kernel stand-ins and poisoned buffers: bit-identical to the stock cache). Estimate: +1.8 GiB MemAvailable per rank once a stock serve has hit every key (after the first long prompts). With `DSV41_MOE_PREFILL_TC=1` the fat path runs only in that lever's stock self-check / verify calls (it clears the cache after them) and in any fallback, so the lever is then a safety net (verify transient <= 196 MiB instead of up to ~1 GiB) |
| `DSV41_DROP_PAGE_CACHE=1` `DSV41_INDEXER_PREFILL_FACTOR=1` `DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192` `DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=2.5` `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256` | Mem-hygiene bundle (Sept values) | Room for Engram staging and long prefills | **KEEP (2026-09-20)**: perf flat, MemAvail post-32k +5.82/+6.33 GiB; `results/2026-09-20-memhygiene/VERDICT.md` |
| `DSV41_ENGRAM_PREFETCH=1` + `DSV41_ENGRAM_CENSUS=1` | Engram prefetch v3 (fadvise next-step rows) + census | Hides NVMe reads behind the step | The earlier implementation could disable itself after an indexing error. Check both ranks. |
| `DSV41_ENGRAM_GATHER_V2=1` | Engram gather v2 (preadv run batching, bit-exact dequant) | Removes the stage pool hop per gather | The prior campaign retained the batched gather after parity checks. |
| `DSV41_LMHEAD_MXFP8=1` + an lm_head-MXFP8 pack | lm_head on the b12x MXFP8 path. The 1017 `2.7bpw-mcg-hq` is one: `tools/build_pack_1017.py` converts source shard 43 (relerr 0.027, `results/2026-10-18-1017/encode/`); the Sept one was `2.0bpw-mcg-lmhead-mxfp8` | Halves the vocab-head weight stream | The original head comparison included NLL, task accuracy and repeatability. |
| `DSV41_ENGRAM_WILLNEED=1` (+`DSV41_ENGRAM_WILLNEED_MIN_ROWS=512`) | gv2 prefill read-ahead: one `posix_fadvise(WILLNEED)` per merged 4 KiB page span of a gather's unique rows before the serial preadv loop, for calls with >= 512 rows (decode is 48-96) | The serial preadv loop is queue depth 1 on a cold prefill | The earlier campaign inspected read-ahead calls and Engram read time per rank. |
| `DSV41_STREAM_FEED=1` | Drain the VL wrapper's sorted weight list while it loads (`g8_stream_feed.py` on stock packs) | Shorter load | **KEEP (R34 s4, hb-2 gate ≥5% on both ranks)**: 'Loading weights took' TP0 334.25 → 313.24 s (−6.3%), TP1 190.68 → 151.42 s (−20.6%) vs s3; one boot per arm; min MemAvail during load not compared (s3 has no trace); `results/2026-09-24-review/campaign/s4-E1-willneed/` |
| `DSV41_WOA_PREPACK=1` | Pack the fp32 wo_a scale to UE8M0 once per layer (bitwise self-test, else the fp32 scale stays). Needs `canonical-e13` (`fix_o_proj_woa_fp8.py` stage 2); on `canonical-e12` it logs `the lever is OFF` | `fp8_einsum` repacked the scale on every call (~43 per step) | The prior checks covered bitwise scale packing and a combined serving configuration. |
| `DSV41_DSPARK_SPARSE_MARKOV=1` (+`_TOPK`: in-code default 256, run.sh default 1024 since R35) | Gathered top-k Markov bias via the speculator's `_sample_sequential_topk` (drops the 3 x 66 MB Markov GEMM; argmax stays). It refuses `DSV41_DSPARK_MARKOV_SCALE` != 1, `CONF_GATE`, `DRAFT_TOPK` (lever OFF, strict audit fails): set it to 0 to test those | Greedy verify keeps output exact; only acceptance can move | Keep draft acceptance separate from target output correctness. |
| `DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024` | Top-k width of the gathered Markov bias (in-code default 256; 1..4096) | A draft winner outside the top k gets no bias; a wider k recovers part of SPARSE_MARKOV's acceptance cost | The original sweep used a separate non-interleaved comparison. |
| `DSV41_P2B_COOP=2` `DSV41_DENSE_GEMV=1` `DSV41_MHC_DET_SPLITS=16` `DSV41_ENGRAM_NATIVE_STAGE=1` `DSV41_ENGRAM_EARLY_HASH=1` `DSV41_ATTN_T2R_DEDUP=1` `DSV41_SWA_META_FUSED=1` `DSV41_MOE_PREP_FUSED=1` `DSV41_CANDIDATE_MASK_BOUNDED=1` `DSV41_INDEXER_WP_GEMV=1` | k3 round-3 kernel bundle K (rows below: coop dataflow MoE, dense GEMV, det mHC, native Engram stage + early hash, five fusion-host levers). `DSV41_P2B_COOP=2` needs `canonical-e14` on the Sept K=2 pack and `e15-kbits` on the 1017 mixed-K pack (on `canonical-e14` the K-aware strict audit fails) | Bit-exact against the stock path, or within 1 fp16 ulp for COOP (fp32 slot-sum order); none changes drafting | The original campaign tested the bundle as a unit. |
| `SNAPSHOT_SHA=2.0bpw-mcg-viterbi-lmhead-mxfp8` (Sept pack, history; the 1017 default is `SNAPSHOT_SHA=2.7bpw-mcg-hq` on `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3`) | Sept default pack R36 (on `sfxnz/DeepSeek-V4.1-Flash-EXL3`, for the Sept model): the routed experts of `2.0bpw-mcg-lmhead-mxfp8` re-encoded from the MXFP4 source (exllamav3 tail-biting Viterbi + `refit_scales`, same 2.0 bpw MCG K=2 format and bytes, relerr 0.2616 vs 0.3775), lm_head MXFP8 shard unchanged | Weight-space error 0.69x of stock per tensor; decode kernels and bytes per step unchanged, so speed moves only through DSpark acceptance | A pack change also required new same-pack quality controls. |

### Per-CPU free page lists (kernel 6.7+)

On kernels 6.7 and later with `vm.percpu_pagelist_high_fraction=0` (the kernel default), each CPU's free page list is auto-tuned up to `high_max` = the zone's managed pages / 8 / CPUs: 198,132 pages = 774 MiB per CPU on head (zone Normal, 20 CPUs, kernel 6.17.0-1032-nvidia). Pages on those lists are free, but MemFree and MemAvailable do not count them (nor does `cudaMemGetInfo` on GB10's unified memory). They go back to the buddy lists when an allocation enters direct reclaim, or slowly by decay. Measured on these nodes:

- perf2 FINAL (release tip `4ae29a6`, plain defaults), micro block: head MemAvailable minimum 1,724 MiB at 05:05:34Z with 4,123 MiB on the lists in the same second (13 lists of 64 MiB or more, the largest 612 MiB); MemAvailable + lists stayed at or above 4,047 MiB. worker's lists peaked at 1,809 MiB.
- perf2 PROBE: head lost 1.5-2.7 GiB of MemFree in the first two seconds of a long prompt's first chunk with torch's pool flat and no meminfo field moving. It came back at direct-reclaim moments (allocstall 1-23, compact_stall 1-615 per second) while direct reclaim reclaimed at most 74 pages (`pgsteal_direct`) (`perf2/prefill-mem/round4-pcp-evidence.txt`).

So MemAvailable under-reports free memory by up to several GiB. `prefill_empty_cache.py` counts the lists (`DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1`, row above), and the perf2 campaign memory watchdog trips on MemAvailable + lists below 1.5 GiB (or raw MemAvailable below 512 MiB). Host tuning is optional, the user's choice, and needs root: `sudo sysctl vm.percpu_pagelist_high_fraction=512` fixes each list's high mark at managed / 512 / CPUs (about 12 MiB per CPU on a Spark, 242 MiB over 20 CPUs) and turns the auto-tuning off; `sudo sysctl vm.percpu_pagelist_high_fraction=0` restores it. The recipe does not set it, and no boot has measured it.

## API gateway (run.sh, head only; api-parity 4/5)

`API_GATEWAY=1` starts `dsv41-api-gateway` on the head after vLLM lists the configured model.
The gateway serves Chat Completions, Anthropic Messages and Responses on `PORT`.
For the three generation routes, a forwarded response carries `x-dsv41-gateway: fallback`.
Explicit vLLM fields, unsupported template options and unsupported grammars can trigger fallback even in strict mode.
See [API and thinking](README.md#api--thinking) and the [1214 diagnostics](docs/GB10_1214.md).

The historical gateway smoke check below used a CPU gateway and a stub upstream.

| Knob / mount | What | Why | Effect |
|---|---|---|---|
| `API_GATEWAY=1` (`0` = vLLM on `0.0.0.0:PORT`, no gateway) | The gateway on `PORT` in front of vLLM on `127.0.0.1:VLLM_PORT` (`--host`/`--port`, `VLLM_ENABLE_SCALE_OUT_ENDPOINTS=1` and `--max-logprobs 21` rows above) | The served API diverged from the DeepSeek API in rendering, the thinking and effort fields, sampling, parsing and protocols (api-parity tracks render, tokenizer, parsing, sampling, protocols, structured, vision); the gateway runs DeepSeek's own front-end library over vLLM's token-in route. The wiring is `run.sh` only: no patch, no image change | **CPU smoke of run.sh's gateway command** against a stub upstream: `/health` 200 after 0.50 s, startup line present, `/v1/models` proxied, `/dsv41/render/chat` encodes with the pack tokenizer, `/health` 503 once the upstream is gone, strict audit ok on its log (`harness/wiring/gateway_smoke.txt`). `API_GATEWAY=0` reproduces the base commit's commands (`harness/wiring/legacy_diff.txt`) |
| `VLLM_PORT=8001` | vLLM's port behind the gateway, loopback only | The gateway owns `PORT` | `run.sh` refuses to start while `PORT` or `VLLM_PORT` is in use, or when they are equal |
| `GATEWAY_CONTAINER_NAME=dsv41-api-gateway`, `GATEWAY_MEMORY=3g`, `--restart on-failure:3`, `--cpus 4`, `--network host`, no GPU | The gateway container | The cap only bounds bursts: before the gateway decoded images one at a time, two 4000x3000 PNGs in one request peaked at VmHWM 805 MiB. An image-heavy request that still crosses it gets the gateway OOM-killed; with `--restart no` port 8000 then stayed dead until the next `./run.sh`, so Docker restarts it (also after a crash), at most 3 times, and never at daemon start. A gateway that outlives its head is removed by the next `./run.sh` before the port check; with the head running, run.sh refuses as before | idle VmRSS 119-121 MiB (`harness/wiring/bypass_compare.txt`, `harness/gateway/image_rss_probe.txt`). **Docker check** (serve image, 256m cap): an OOM kill (exit 137) is restarted within 0.3 s, 3 times, then the container stays exited; `docker ps` lists it while it restarts; `docker rm -f` during the loop removes it for good (`harness/wiring/restart_policy_check.txt`) |
| `MALLOC_MMAP_THRESHOLD_=131072` (gateway only) | glibc returns large freed buffers to the OS | With glibc's dynamic mmap threshold, the buffers of decoded images stay on the heap after a request: the gateway kept its peak after image requests | **boot APIG**, after `quality_eval --api`: 432 MiB without it, 223 MiB with it (`APIG/gw-stats-api.txt`, `gw-stats-api2.txt`). CPU, serve image, 3 requests of 6 1536x1536 PNGs to `/dsv41/render/chat`: VmRSS 683 MiB after without it, 103 MiB with it, idle 97-101 MiB (`harness/gateway/malloc_threshold_check.txt`) |
| `-v /dev/null:/usr/lib/python3.12/sitecustomize.py:ro` (gateway only) | Masks the image's baked sitecustomize | The image build copies `docker/patch/sitecustomize.py` over `/usr/lib/python3.12/sitecustomize.py` (a symlink to `/etc/python3.12/sitecustomize.py`), and it imports vLLM and torch and rewrites vLLM files in every Python process. With a character device in its place, Python's path finder finds no `sitecustomize` module (it takes regular files only), and `site` skips it silently. Unlike `python3 -S`, dist-packages (starlette, uvicorn, httpx) stay importable; unlike a shadowing file on `PYTHONPATH`, no extra file is needed | **masked**: `/health` 200 after 0.45 s, VmRSS 119 MiB, 0 libtorch mappings, 0 `dsv41-patch` lines; **unmasked**: 4.11 s, 986 MiB, 67, 39 (`harness/wiring/bypass_compare.txt`) |
| `GATEWAY_WHEEL_URL`, `GATEWAY_WHEEL_SHA256` (recipe.yaml `gateway:`) | deepseek-recipe 0.2.0, PyPI `deepseek_recipe-0.2.0-cp310-abi3-manylinux_2_28_aarch64.whl`, sha256-pinned | No image rebuild (worker has no internet; a tag bump touches 17 files; conventions track). The head fetches it once (never with `SKIP_DOWNLOAD=1`), checks the sha256 before `python3 -m zipfile` unpacks it into `~/.cache/dsv41-gateway/deepseek_recipe-0.2.0/`, and records it there in `.sha256` (a dir from another wheel is refused). The gateway mounts it read-only on `PYTHONPATH`; the worker never needs it | the real download, 11,358,225 bytes, matched the pin; a second call is a no-op (`harness/wiring/gateway_smoke.txt`) |
| `-v $HF_CACHE/hub:/cache/huggingface/hub:ro` (gateway only) | The pack's `tokenizer.json` at the head's container path | Snapshot files are symlinks into `blobs/`, so the hub is mounted, not the file. Only `hub/`: the cache's token file stays out of the one network-facing container | - |
| `DSV41_GATEWAY_STRICT=0`, `DSV41_GATEWAY_BLOCK_PRIVATE_URLS=0` | Request preparation and media URLs | The flags control separate gateway checks. | Strict mode returns conversion, tokenization and image processing errors directly. URL filtering checks native image destinations and redirects. It rejects recognized HTTP and HTTPS media URLs on proxied requests, including public URLs. |
| `DSV41_GATEWAY_UPSTREAM=http://127.0.0.1:$VLLM_PORT`, `DSV41_GATEWAY_MAX_MODEL_LEN=$MAX_MODEL_LEN` | Derived, not knobs | The gateway caps default `max_tokens` by the context left | - |
| `AUDIT=strict` with `API_GATEWAY=1` | The gateway's log must hold `dsv41-gateway: engaged deepseek-recipe` (`LOG_ENGAGED`) | Proves the wheel imported and the tokenizer loaded; the patch markers are not expected there | `tools/engagement_audit.py` reads `gateway=.run-state/audit-gateway-<ts>.log` |

## 1017 retarget (2026-10-17; release pins 2026-10-18)

| Item | Value | Notes |
|---|---|---|
| Source | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170` | `tools/pack_meta.py` SOURCE_*; every shard changed vs Sept (vision, embed, drafter and Engram included) |
| Pack | `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3` @ `2.7bpw-mcg-hq` (`SNAPSHOT_SHA=2.7bpw-mcg-hq`) | `tools/build_pack_1017.py`: MCG, K in {2,3,4} per (layer, w1+w3 / w2) from `quantization_config.expert_bits`; routed mean exactly 2.70 bpw, allocation `tools/calib/alloc/expert_bits_2.70.json` (measured sensitivity, `results/2026-10-18-1017/allocation/`); Viterbi + scale refit with real activation Hessians (`dsv41-hessian-v1`), 41/41 per-unit gates passed (`results/2026-10-18-1017/encode/`). Dense/attention/shared/indexer source MXFP8, lm_head MXFP8, embed + vision BF16, DSpark/MTP drafter experts source MXFP4, Engram source FP8 on NVMe. 405.1 GB (377.2 GiB) on disk per node; 97.73 GiB per TP rank loaded |
| Served name | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | client `--model` defaults follow |
| Image | `dsv41-flash-exl3-sm121:e16-rows` since perf2 c4-kernels (the release boots ran `e15-kbits`, image ID sha256:7e2cec199bed) | K-bits p2b kernels (`widen_p2b_kbits.py`: coop/dataflow at K 2/3/4 and K_gu≠K_d) plus the 9..24-row dataflow kernel (`widen_p2b_rows.py`) and the prebuilt tensor-core prefill MoE extension (`moe_prefill_tc.py --prebuild`). Built by `docker/Dockerfile` (from scratch) or `docker/Dockerfile.e16` (layered on `e15-kbits`, which `docker/Dockerfile.e15` layers on `canonical-e14`). `DSV41_P2B_COOP=2` on this pack needs `e15-kbits` or newer: on `canonical-e14` the K-aware strict audit fails |
| `chat_encoder_1017` (sitecustomize, required) | 1017 `encoding.py` parity for the image's V4.1 tokenizer: tool-result-only user turns do not start a turn, `content_blocks` passthrough, placeholder check before merging, reasoning-effort budgets low 50 / high 75 / max 100 (the image had 25/50/xhigh 75/100; `xhigh` is now rejected like the reference, on vLLM directly; the API gateway takes it as the API's alias for 75) | `docker/patch/chat_encoder_1017.py`; 5/5 1017 golden vectors and 1017 behaviours exact in the e14 image (`tests/chat_encoder_1017_image_check.py`, 26/26; unpatched control 12/26) |
| K-aware audit | `tools/engagement_audit.py --pack-config` (run.sh passes the snapshot's config.json), `tools/disarm_scan.sh` | With `DSV41_P2B_COOP=2`, every routed (K_gu, K_d) of the pack must be declared by the patch set (`DATAFLOW_K`, `DATAFLOW_MIXED_K`, optional per-K `LOG_ENGAGED_K`); otherwise strict fails even without a log line. A dataflow "lever is OFF" line stays a disarm for any K |
| Memory | `KV_CACHE_MEMORY=4160749568` (3.875 GiB), `MAX_NUM_SEQS=2` at the release (4 since perf2 kv-pack, with `MAX_MODEL_LEN=500000` and packed KV groups), `MAX_NUM_BATCHED_TOKENS=8192`, `DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4` | 1017 boot D1: 97.73 GiB/rank model memory, KV pool 1,108,848 tokens (1.06x of one 1M request), MemAvailable floors in the KV row; `results/2026-10-18-1017/boot-d1/` |

## Refuse-guards (run.sh, all overridable)

`QUANTIZATION!=exl3` (`FORCE_UNSAFE_QUANT`), `DSV41_ENGRAM_DISK!=1`
(`FORCE_UNSAFE_ENGRAM`), `MAX_MODEL_LEN>1048576` / `MAX_NUM_SEQS>4` /
`KV_CACHE_MEMORY>8 GiB` / DSpark tokens not an integer 1..5 (`FORCE_UNSAFE_CTX`;
Sept-pack E6: k=10 collapsed to 12.1). These encode measured occupancy/memory limits, not
style rules. All `FORCE_UNSAFE_*` default to 0.

## Image patches - always on (docker/patch/sitecustomize.py)

| Patch | What | Why | Effect |
|---|---|---|---|
| `apply_engram_disk.py` + `engram_disk.py` | DiskEngramTable | Engram rows stay on NVMe, staged per step | **required** (memory) |
| `apply_engram_prestage.py` | Prestage rows in `prepare_inputs` | Hides NVMe pread behind compute; un-escapes lookback markers | **measured** decode cell |
| `prefer_b12x_mxfp8.py` | `mm_mxfp8 backend=auto` | SM120 b12x small-M tiles beat cutlass on Q/O GEMMs | The previous implementation selected small matrix tiles by shape. |
| `widen_p2b_shapes.py` + `widen_p2b_cfg1.py` (in image) | Native p2b 5120×1152 CFG=1 | Stock kernel hardcodes hidden=4096 | **measured**: `evidence/p2b-cfg1` |
| `widen_p2b_kbits.py` (in `e15-kbits`) | p2b / coop / dataflow MoE kernels at K 2/3/4 and K_gu≠K_d; the plugin reads `quantization_config.expert_bits` | The 1017 pack stores routed experts at mixed K; the round-3 kernels were K=2 only | **required** for the 1017 pack; boot logs one `routed experts K_gu/K_d` line per layer per rank (1017 boot D1: 40 per rank, matching the allocation) |
| `widen_p2b_rows.py` (in `e16-rows`) | Native p2b decode MoE for 9..24 rows: `p2b_coop_dfw_kernel`, the dataflow kernel's own text with a 144-pair sort cap (24 rows x top-6), launched under `DSV41_P2B_COOP=2` when m x top_k is in (64, 144]; the plugin sends those rows native unless `DSV41_P2B_WIDE=0`. The 42 e15 p2b kernels keep byte-identical machine code. With it the JIT levers take more rows behind their own self-tests: indexer weights_proj GEMV M 9..12, mHC det T 17..24 | Use the dataflow kernel for eligible small batches. | Changing the row path can change numerics. Recheck every affected shape. |
| `sm120_page.py` (page-64 coercion, indexer block sizes, extra-page 128, vision clamp, native indexer decode) | SM120 page-size fixes | FlashInfer DSV4 decode compiled for page 64; upstream reports 128 | **required** |
| `sm120_page.patch_persistent_topk` | Exclude family 120 from cooperative topk | persistent_topk oversubscribes at 2 rows TopK=512 | **required** (boot) |
| `kv_packed_groups.py` (`DSV41_KV_PACKED_GROUPS=1`, required when on) | vLLM PR #60996's `v1/core/kv_cache_utils.py` hunks: packed groups sized by the pooled bytes a max-length request draws, not `_approximate_gcd` layer padding; plus one EngineCore log line (`dsv41-kv-packed-groups: N KV cache groups`) | The image's grouping makes every block 138,240 B and the ratio-1 group pays a full block: 3,240 pool bytes per context token for 1,800 of content | CPU (perf2 upstream and memory runs of the same hunk on e15's planner): 50 groups, 46,080 B blocks; 1,471,832 tokens at 500,000 (2.94x), 1,497,155 at 524,288 (2.86x); per-builder buffers +28 SWA and +2 ratio-2 indexer builders (~+0.46 GiB/rank at 500,000 / 8192, ~+0.23 at 4096, estimate; the lazy indexer table row below takes back more than that); GPU: boots I1-I4 log `dsv41-kv-packed-groups: 50 KV cache groups` and `GPU KV cache size: 1,471,832 tokens, Maximum concurrency for 500,000 tokens per request: 2.94x` (`results/2026-10-19-1017-perf2/I3/boot-grep-boot.txt`) |
| `indexer_expanded_lazy.py` (`DSV41_INDEXER_EXPANDED_TABLE_LAZY=1`, required when on) | DeepseekV32IndexerMetadataBuilder stops allocating `expanded_block_table_buffer` (B x blocks of one max-length request x 4 B) in `__init__`; a property of that name allocates the stock zeros buffer on first read and logs one WARNING per builder (`dsv41: indexer expanded block table allocated on first use`, also an audit problem line) | Its only readers are the flattened branch of `_prepare_decode_tensors` (`if not use_native:`); on SM120 with DeepGEMM `use_native` is always true (`native_next_n_supported` is True off SM90, varlen is SM100-only, decodes are <= next_n by the builder's own split). No subclass, no other reader in e15, the EXL3 plugin or docker/patch (pinned and checked in `tests/test_indexer_expanded_lazy.py`) | estimate (`perf2/kv-pack/builder_mem.txt`), per rank at 500,000: -366 MiB with the image's groups, -611 MiB packed at 8192 (-183 / -305 at 4096); GPU: engaged on boots I1-I4 with no `allocated on first use` line (strict audit ok, `results/2026-10-19-1017-perf2/I4/boot-grep-final.txt`); the saving itself is not measured |
| `image_16bit_gray.py` (`DSV41_IMAGE_16BIT_GRAY=1`, required when on; 0 = stock, and a container whose files were rewritten gets them back) | 16-bit grayscale (`I;16*`) goes to 8-bit by round(v / 257), then through the stock conversion. Two places: `multimodal/image.py` `convert_image_mode` (every decode path: ImageMediaIO `load_bytes`, `load_base64`, `load_file`, `encode_base64`, and MultiModalDataParser) and the V4.1 processor's `load_image` (`mm_preprocess.py`, for an image left unconverted by `image_mode` null). A tRNS key becomes an alpha mask on the 16-bit values, so its pixels composite onto the background as before | Pillow clamps `I;16` to 255 in any 8-bit mode, so a 16-bit grayscale PNG (scans, depth maps, medical images) reached the model almost white. The DeepSeek API scales 16-bit by 1/257 (deepseek-recipe `opencv.rs:151-158`) | **api-parity vision V1** (`harness/vision/fix_probe_16bit.{py,txt}`): against the API's pixels, gray16 4.86 dB stock, 51.5 dB with the fix (the serve's own decode, lever off / on, gives the same 4.86 / 51.5); 16-bit RGB 35.46 dB and 8-bit L 43.87 dB unchanged. In-image check `tests/image_16bit_gray_image_check.py` (CPU): 78/78 with the lever on (all 65536 values exact on every decode path and in the processor; EXIF rotation applied as stock applies it; 16-bit RGB / RGBA, 8-bit L / LA / RGBA and an EXIF JPEG byte-identical to stock), 51/51 off after a rewrite. Pillow's own `I;16` tRNS match compares the key's low byte with clamped values (wrong pixels for a key above 254); this one matches the 16-bit key. The API ignores a gray tRNS key |
| `indexer_ragged_decode.py` (required) | vLLM 0.32rc1's `needs_padded_path` (`sparse_attn_indexer.py:795-808`): uniform decode lengths with a token count that is not a multiple of the decode requests take the pack/unpack path | e15's uniform reshape crashes on such a batch (upstream: SM120 TP=2, 8 tokens over 6 seqs); `MAX_NUM_SEQS=4` adds unserved batch shapes | no-op on divisible batches; not reproduced |
| warmup stubs (`kernel_warmup = None`, `deepseek_v4_sparse_mla_attention_warmup = None`) | Skip DeepGEMM paged-MQA dummy forward | asserts block_kv∈{32,64} on this pack | **required** for boot |
| Exl3Config `weight_block_size` copy | Mapper picks `weight_scale` vs `weight_scale_inv` | Exl3Config keeps the field in `non_routed_quantization` | **required** (weights load) |
| `DSV41_DSPARK_MARKOV_SCALE` wrap | Scale Markov bias | experiment knob (default 1 = stock) | measured: ≠1 rejected (`evidence/` decode waves) |

## Compile / kernel experiments - verdicts (2026-09-19)

| Change | What | Verdict | Evidence |
|---|---|---|---|
| `--compilation-config mode=VLLM_COMPILE` | inductor compile of the model graph | **rejected**: pp@64k 699 vs 703 (flat), pp@16k −5%; nothing outside the opaque custom kernels to fuse | `results/RESULTS.md` E7 |
| p2b mma-over-m rows (`docker/Dockerfile.mma`, image `:mma8`) | batch ≤8 same-expert rows per mma tile | **rejected for serving**: pp@64k 709 vs 703 (flat), decode halves (m_loc≈1 pays the batching overhead) | `results/RESULTS.md` E8 |
| Chunk size 2048 / 16384 | chunked-prefill chunk | **rejected**: both directions lose; 8192 is the local optimum | E1/E2/E2b |
| `VLLM_EXL3_FAT_THRESHOLD` 96 / 2048 | fat-expert GEMM loop cutoff | **rejected**: pp@64k ≈ 700±10 at 96/256/2048 | E3/E4 |
| `NUM_SPECULATIVE_TOKENS=10` | deeper DSpark draft | The earlier campaign rejected this setting after draft acceptance fell. | E6 |

Kernel conclusion (measured, not guessed): prefill MoE time is invariant to
row batching, chunking, kernel mix, and compile mode - the wall is inside
the p2b weight-decode path itself (trellis `dq8` + shuffle stream at ~23 GB/s
effective vs ~273 GB/s UMA). The next kernel step is a vectorized multi-
weight trellis decode: a new inner loop, gated on the E8 image pipeline.
Do not retry row batching or threshold tuning; those axes are closed.

## Image/kernel env (vllm_exl3, read at import)

| Env | Default | What | Verdict |
|---|---|---|---|
| `VLLM_EXL3_MOE_KERNEL` | `native` (run.sh sets) | Native p2b fused MoE vs generic | The original plugin selected a separate native implementation. |
| `VLLM_EXL3_FAT_THRESHOLD` | 256 | Rows above which an expert takes the per-expert 128×128 fat GEMM loop instead of the standard kernel | **measured** (E3): 96 → pp@16k −11%, pp@64k noise; keep 256 |
| `VLLM_EXL3_PREFILL_SYNC` | unset | CPU/device sync workaround for 33..144-row prefill wedges | not needed at 8192 chunks; leave unset |
| `DSV41_P2B_SRC_SORT` | unset (off) | `=1`: p2b gate/up + down work items walk a src-sorted pair order so verify-row duplicate experts stream together (`widen_p2b_srcsort.py`); bit-exact, off = byte-identical SASS. Needs an image built with the patch: on an older `vllm_exl3_c` the boot logs `decode lever p2b_src_sort: ... the lever is OFF` (audit disarm) | **rejected (R34 s1)**: bitwise equal, SORT=0 SASS identical (6/6); cold p2b time −0.37 / +1.41 / +0.83 % at 0 / 25 / 50 % duplicate experts, below the 3 % gate. The s10 census measured 0.2987 duplicate fraction per layer, so the gain needs a kernel that reads each expert once (coop), not L2 reuse; `results/2026-09-24-review/campaign/s1-microbench/`, `results/2026-09-24-review/campaign/s10-diag-census-skew/` |
| `DSV41_P2B_COOP` | `2` (run.sh default since R35; unset or `0` = off) | `=1`: K=2 MCG p2b launches the SORT=2 kernel (`widen_p2b_coop.py`): each run of equal expert across the verify rows (chunks of <= 8) becomes MMA rows 0..7 of one tile, so a unique expert's trellis streams once per call; the slot sum is fixed-order with no atomics (deterministic). One-hot routing weights: same bits as p2b; full weights: fp32 slot-sum order only. Needs `docker/Dockerfile.e14` (`review-e14`). `=2`: the dataflow kernel `p2b_coop_df_kernel<2,1>` (`widen_p2b_dataflow.py`; built by `docker/Dockerfile.e14` / `review-e14`, into which the round-3 integration folded the Sept-era e15 recipe, and by `docker/Dockerfile`; `docker/Dockerfile.e15` now names the 1017 K-bits layer): the same coop tiles as one atomic task list (gate/up tiles, then down tiles), last-finisher epilogues and per-unit readiness counts instead of 5 of the 7 grid barriers, 3 blocks/SM without spills, L2 + A-fragment prefetch; bit-identical to `=1` for any routing weights. Engaged: `dsv41: p2b coop dataflow kernel engaged (DSV41_P2B_COOP=2)` (audited); an image without it logs `decode lever p2b_coop_dataflow: ... the lever is OFF`, a call it cannot take `dsv41: p2b coop dataflow lever is OFF for this call` (audit disarm) | The cooperative path needs a matching kernel image. |
| `TEMP_ROWS_FUSED` | 2048 (const) | Fused-kernel per-expert row cap; chunks with a hotter expert are re-sliced | **measured** (E1): avoiding re-slice via 2048 chunks does not improve pp - not a bottleneck |

## Experiment knobs - present, default OFF, with verdicts

All are env vars consumed by sitecustomize; every one was measured on the
frozen decode bench and rejected unless noted. Keep them documented so the
same ideas are not retried blind.

| Env | What | Verdict | Evidence |
|---|---|---|---|
| `DSV41_STEP_CENSUS=1` | Per-step census (draft/target/Engram timings, plus per-rank `pre_draft` = target end to draft start; compare ranks for the draft-start AR skew) | diagnostic only | `evidence/b12x-census` |
| `DSV41_STREAM_FEED=1` | Drain the VL wrapper's sorted weight list while it loads (`g8_stream_feed.py` on stock packs) | **default on since R34** (Container env table). The R31 drain kept every item alive until the 2026-09-24 fix, so R32's G8 "post-load balloon" verdict is still unproven (hb-3 not run) | `docker/patch/g8_stream_feed.py`, `tests/test_stream_feed.py` |
| `DSV41_INDEX_TOPK` | Clamp indexer topk | rejected as default | `evidence/extra-topk-128`, `evidence/indexer-native` |
| `DSV41_MHC_DECODE_SPLITS=1` | Collapse MHC prenorm split-K to 1 | rejected | `evidence/mhc-decode-splits` |
| `DSV41_MHC_DECODE_SPLITS=N` (N >= 2) | Force MHC prenorm split-K to N at num_tokens <= 64 (stock clamps 48 -> 16); `docker/patch/decode_levers.py` | Repeat the isolated numerical and self-consistency checks before reuse. | `results/2026-09-24-review/campaign/s1-microbench/`, `results/2026-09-24-review/campaign/s5-C1-decode-bundle/`, `results/2026-09-24-review/campaign/s7-C2-decode-bundle/abab.json` |
| `DSV41_MHC_DET_SPLITS=16` | Bitwise-stock decode mHC on faster kernels, T <= 16 (`docker/patch/mhc_det.py` + `mhc_det.cu`, NVRTC at load): det post (TileLang `mhc_post` FMA order), det prenorm GEMM (the same 16 splits and TF32 mma chain per (split, 8-col n-tile), fn packed once as its RNE-tf32 bits, 48 one-warp CTAs) and det fused norm (TileLang op order, sinkhorn sums with three independent shuffles per butterfly; its layer_input half runs during the GEMM). 16 is the only value (the stock split count it reproduces). Self-test at load, bitwise vs DeepGEMM/TileLang per fn, else OFF | The experiment used deterministic splits and additional packing memory. | `results/2026-09-25-kernels/mhc-det/` |
| `DSV41_MHC_DET_OVERLAP=1` | With `DSV41_MHC_DET_SPLITS=16`: each decode pre launches only layer_input (`mhc_det_norm_li`) right after the post; its det prenorm GEMM + sinkhorn (`mhc_det_norm_coef`) are deferred and forked onto a side stream at the next TP all-reduce (wrapped `GroupCoordinator.all_reduce`; attention wo_b and the MoE final reduce both go through it), joined before the next post; launched in place when no all-reduce comes first. Same kernels, same bits (`docker/patch/mhc_det_overlap.py`). Self-test at load, else the fused det pre | The earlier checks included compute-sanitizer. Overlap can contend with collectives. | `results/2026-09-25-kernels/mhc-det/` (iterations 16-19) |
| `DSV41_ENGRAM_CACHE=1` | Host LRU for Engram rows | rejected (staging already prestage-hidden) | `evidence/engram-cache` |
| `DSV41_ENGRAM_FAST_STAGE=1` (default) | Parallel per-table Engram disk gathers | Parallel reads reduced host dispatch overhead in the earlier trace. | `results/2026-09-19-faststage` |
| `DSV41_ENGRAM_STAGE_THREADS=16` | Worker pool for the parallel stage | default measured good | round 11 |
| `DSV41_ENGRAM_PREFETCH=1` | fadvise next-step Engram rows from CPU-hash at postprocess | round 11: off, pf_hit ~0%. Superseded: v3 is **default on** since R21 (pf_hit 100% at R21 only; see the Container env row for the 2026-09-24 runtime disarm) | round 11, R21 |
| `DSV41_ENGRAM_CENSUS=1` | Per-gather read/dequant timing + pf_hit | diagnostic; **default on** with prefetch v3 | round 11, R21 |
| `DSV41_ENGRAM_WILLNEED=1` (+`DSV41_ENGRAM_WILLNEED_MIN_ROWS`, default 512) | gv2 prefill pre-pass: one `posix_fadvise(WILLNEED)` per merged 4 KiB page span of a gather's unique rows (w and s files) before the serial preadv loop, for calls with >= MIN_ROWS rows (decode is 48-96) | **default on since R34** (Container env table; E1 gate passed in s4). CPU read bench: cold 2000 rows 844.7 -> 18.9 ms/call, hot 7.1 -> 7.6 | `results/2026-09-24-review/engram-prefill/read_bench.txt`, `results/2026-09-24-review/campaign/s4-E1-willneed/` |
| `DSV41_ENGRAM_GATHER_V2_MAX_ROWS=N` | gv2 calls with more than N rows take the stock 32-thread pool (prefill fallback arm; unset/0 = off) | untested and not needed: WILLNEED gave 4.23x on novel 8k, above the 1.3x trigger for the E2 (MAX_ROWS=256) boot | `docker/patch/engram_gather_v2.py` |
| `DSV41_ENGRAM_NATIVE_STAGE=1` (+`DSV41_ENGRAM_NATIVE_MAX_TOKENS`, default 64; `DSV41_ENGRAM_NATIVE_VERIFY`, default 8) | Decode-size Engram stage gather in C with the GIL released (`engram_native.c` via ctypes, gcc at first use): preadv2(RWF_NOWAIT) per owned row, misses WILLNEED together, fp8 x ue8m0 -> bf16 straight into the pinned staging buffer; hash, sync, H2D and prefill stay stock. Refuses to arm (one LOG_DISARMED line, nothing patched) when `DSV41_ENGRAM_CPU_HASH=1` or `DSV41_ENGRAM_DEFER=1` has rewritten stage() | The experiment required comparison against the stock gather. | `results/2026-09-25-kernels/fusion-host/iterations.txt` (s10), `.../fusion-host/fix/` |
| `DSV41_ENGRAM_EARLY_HASH=1` (+`DSV41_ENGRAM_EARLY_VERIFY`, default 8; needs `DSV41_ENGRAM_NATIVE_STAGE=1`) | Launch the Engram lookback + hash + DtoH at the start of GPUModelRunner.prepare_attn instead of as the last eager launch, so the native gather overlaps the queued block-table / slot-mapping / attention-metadata kernels (`engram_early_hash.py`) | The early hash path requires correct stream ordering. | `results/2026-09-25-kernels/fusion-host/iterations.txt` (s10), `.../fusion-host/fix/` |
| `DSV41_ENGRAM_NATIVE_POLL=1` (+`DSV41_ENGRAM_NATIVE_POLL_US`, default 2000; needs `DSV41_ENGRAM_NATIVE_STAGE=1`) | The native stage gathers all Engram tables of a decode step in one `eng_gather_tables_bf16` call (`engram_poll.c`, its own .so that includes `engram_native.c`; `engram_native_poll.py`): the RWF_NOWAIT probe pass over every row of every table (on this 6.17 kernel a probe that misses starts the page's read), no WILLNEED pass (it submitted nothing new), then each missed row re-probed with a cpu yield between tries for up to POLL_US, then WILLNEED for whatever is still missing and a blocking pread per row (today's sequence: a kernel whose probe does not start the read loses nothing), the same dequant. Replaces, table by table, WILLNEED + a blocking pread per missed row that sleeps on every page still in flight. Same buffered reads: same bytes, same pages cached. Not io_uring (Docker's default seccomp blocks it) and not AIO + O_DIRECT (a second device read per miss, since the probe already started one). No RWF_NOWAIT or any error prints one LOG_DISARMED line and that step and the rest go per table. Off: the per-table path is unchanged and the new code is not built | Fallback can re-gather per table. Inspect the disarm scan. | `perf2/engram-io/`, `kernel_study/fusion_host/engram_native_check.py`, `results/2026-10-19-1017-perf2/I4/`, `results/2026-10-19-1017-perf2/I6/` |
| `DSV41_ENGRAM_PREFILL_AHEAD=1` (+`_TOKENS`, default and cap = `--max-num-batched-tokens`; `_THREADS`, default 8; `_VERIFY`, default 4; `_DONTNEED`, default 1; `_CPUS`, default unpinned) | Prefill-size Engram stage calls (more tokens than `DSV41_ENGRAM_NATIVE_MAX_TOKENS`) take their rows from a read-ahead: after a stage whose batch holds a request still prefilling, the next chunk's rows (hash ids from the prompt tokens in the V2 runner's UVA `all_token_ids`, numpy transcription of `_hash_ids_kernel`) are read and dequantized by `engram_native.c` on a thread pool (GIL released) into a pinned buffer while this chunk computes. The next stage keeps the stock GPU hash + DtoH + sync and uses a read-ahead row only where its hash ids equal the GPU's for every table (a mismatch disarms); the other rows (a request's first chunk, decode rows of a mixed batch) take the same parallel native gather. `_DONTNEED=1` drops only the pages a prefill read brought into the page cache (RWF_NOWAIT miss); decode rows are never dropped. Memory: 12 KiB pinned per read-ahead token (96 MiB at 8192, 48 MiB at 4096, at first use) + ~7 MiB (`engram_prefill_ahead.py`) | **default on since perf2 engram-io**: phase A on worker (e15-kbits): the hash mirror against the real Triton `_hash_ids_kernel` 0 segment mismatches in 40 trials; staged device rows bitwise equal to the stock stage (DONTNEED 1 and 0) in 7 scenarios x both ranks; sabotage gives one DISABLED line; real 1017 tables 144/144 calls bit-equal. Serve: armed and self-check bit-exact on both ranks in I1, I2, I4, 0 DISABLED; every later prefill chunk was read ahead (I1 93/93; I4 218/218, 59 of them mixed steps whose 12 decode rows took the sync gather), wait median 0.0 ms, max 0.4 ms; first chunks (I1 37, I4 52) take the parallel C gather; I3 -> I2 (read-ahead and TC on, replay off) pp_novel x1.94 / x2.36 / x2.31 at 4K / 16K / 64K, not separated from TC (`results/2026-10-19-1017-perf2/I1/prefill-ahead-census-final.summary.txt`, `results/2026-10-19-1017-perf2/I4/prefill-ahead-census-final.summary.txt`). `_DONTNEED` stays 1: boot I6 (`_DONTNEED=0`) brought no decode gain, its page cache grew 3.4 GiB on head over the prefill micro bench (Cached 3.1 -> 6.4 GiB; worker +2.4 GiB), and its 64K pp_novel was 2,563 tok/s against 2,849 on I4 (`results/2026-10-19-1017-perf2/I6/cached.txt`, `results/2026-10-19-1017-perf2/I6/numbers-vs-I4.txt`). Host: 26 tests (mirror vs a scalar `_hash_ids_kernel` transcription incl. dead tokens and positions 0..2, chunking invariance, scheduler simulation through the real C gather: chunked prefill, 4-sequence mixed batches, prefix-cache start, preemption, abort, two prefills, shorter chunk, wrong read-ahead, both TP ranks, bit-exact rows; DONTNEED leaves the page cache as found, mincore). Motivation: B0c prefill profile, rank 0 chunk 2 (8,001 tok) 2,985 ms of 11,456 ms GPU idle between hash DtoH and rows HtoD; rank 1 chunks 2,568 / 1,636 ms (`perf2/baseline/report.md`); 1017 [gv2-census] 16-19 µs/row read time | `perf2/engram-io/`, `kernel_study/fusion_host/engram_prefill_ahead_check.py`, `results/2026-10-19-1017-perf2/I1/`, `results/2026-10-19-1017-perf2/I4/`, `results/2026-10-19-1017-perf2/I6/` |
| `DSV41_MOE_PREP_FUSED=1` (+`DSV41_MOE_PREP_VERIFY`, default 16) | vllm_exl3 `_apply_native_fused_moe`'s p2b input prep (14 single-block torch kernels per MoE layer on the routing path: id mapping/clamp/valid mask, weights and x to fp16) as one Triton kernel, and p2b's fp16 output cast to bf16 once instead of via fp32 (apply_exl3_experts only); the image's functions with only those blocks rewritten (`moe_prep_fused.py`) | The earlier implementation compared casts across the FP8 input patterns. | `results/2026-09-25-kernels/fusion-host/iterations.txt` (s10), `.../fusion-host/fix/` |
| `DSV41_MOE_PREFILL_TC=1` (+`DSV41_MOE_PREFILL_TC_MIN_ROWS`, default 9; `DSV41_MOE_PREFILL_TC_VERIFY`, default 2) | For 1214 mixed-K, eager native misses always use per-expert tensor-core dispatch. Keep `DSV41_MOE_PREFILL_FP8=1`, `DSV41_FAST_LOAD=1` and `DSV41_PATCH_STRICT=1`. The launcher derives the internal `DSV41_RMIX_REQUIRED` value from the selected snapshot on each rank. MIN_ROWS and the generic fallback apply only to uniform layers. Historical uniform-K routed-MoE calls of >= MIN_ROWS token rows (prefill) on two persistent mma.sync kernels (`moe_prefill_tc.cuh`; `moe_prefill_tc.py` wraps vllm_exl3 `apply_exl3_fused_moe`): rows sorted by expert on the device (no host sync), each EXL3 trellis tile decoded once per 64 rows of one expert (gate/up and down) instead of once per 16 rows (exl3_moe) or a full fp16 reconstruct (fat path); ExLlamaV3's decode and rotations, the fat path's activation, fp32 accumulate, fp32 atomic combine. Not bit-exact vs stock (stock's exl3_moe keeps fp16 split-K partials): self-check + first VERIFY calls against stock, max_rel <= 2e-2 / rms_rel <= 5e-3, else disarm. exllamav3 exl3_moe's scratch (294 MiB per rank) is no longer allocated at load (build_exl3_fused_state rewritten); a stock call allocates it once (`exl3_moe scratch allocated at the first stock call`), the references borrow it. The default image `e16-rows` (`docker/Dockerfile`, `docker/Dockerfile.e16`) prebuilds it; another image, or edited kernel sources, compile it at first use (~32-36 s per rank measured) | **default on since perf2 prefill-moe**: kernel checks 28/28 on head (K pairs 2/2, 2/3, 3/3, 3/4; uniform and census routings, edge cases): ~4.7x closer to an fp32 reference than stock, deterministic; median per layer per rank, weighted over the 2.70 allocation, stock -> TC 40.4-42.5 -> 15.9-16.7 ms at m=2048 (x2.5), 132.4-142.0 -> 44.7-45.5 ms at m=8192 (x3.0-3.1); 0 host syncs per call (stock 3); transient peak 269 MiB at 8192 rows, nothing held (stock census calls hold 202-637 MiB of fat scratch); the lazy exl3_moe scratch saves 294 MiB per rank. Serve: self-check ok and verify passed on both ranks in boots I1, I2, I4 (JIT); I3 -> I2 (TC and Engram read-ahead on, replay off) pp_novel 817 / 654 / 676 -> 1,583 / 1,541 / 1,561 tok/s at 4K / 16K / 64K (not separated from the read-ahead); quick quality PASS on I1 and I4 (TC on) and I3 (off) (`results/2026-10-19-1017-perf2/I1`, `I2`, `I3`, `I4`). Quality --full on the full stack's defaults: PASS (FINAL, `results/2026-10-19-1017-perf2/FINAL/quality-full.txt`) | `kernel_study/moe_prefill/`, `results/2026-10-19-1017-perf2/` |
| `DSV41_CANDIDATE_MASK_BOUNDED=1` (+`DSV41_CANDIDATE_MASK_VERIFY`, default 4) | V4.1 decode candidate mask (4 indexer layers/step) stops at each row's end instead of zeroing 131k flag slots and writing -inf across the whole max_model_len-wide logits row (`candidate_mask_bounded.py`) | Recheck mask boundaries and exact candidate identity. | `results/2026-09-25-kernels/fusion-host/iterations.txt` (s10), `.../fusion-host/fix/` |
| `DSV41_INDEXER_WP_GEMV=1` (+`DSV41_INDEXER_WP_VERIFY`, default 8) | The indexer's bf16 weights_proj [32, 5120] (cuBLAS: a cutlass wmma kernel on 2 one-warp CTAs, the last branch at the qkv_a join in all 8 indexer layers) as a Triton GEMV with the same k-ordered MMA chain, M 2..8 (`indexer_wp_gemv.py`) | The original projection tests were sensitive to memory latency. | `results/2026-09-25-kernels/fusion-host/iterations.txt` (s10), `.../fusion-host/fix/` |
| `DSV41_ATTN_T2R_DEDUP=1` (+`DSV41_ATTN_T2R_VERIFY`, default 8) | One token -> request map per decode-step metadata build instead of one per KV-cache group (21/step: 3 draft + 18 target): later groups sharing the same query_start_loc tensor objects copy the first group's result into their own buffer; the first 8 reuses are checked against the stock method, a mismatch restores the stock values and disarms (`attn_t2r_dedup.py`) | Verify output identity across request layouts. | `results/2026-09-25-kernels/fusion-host/iterations.txt` (s10), `.../fusion-host/fix/` |
| `DSV41_SWA_META_FUSED=1` (+`DSV41_SWA_META_VERIFY`, default 8) | A causal pure-decode DeepseekSparseSWAMetadataBuilder.build (15 per target step) writes is_valid_token, the lens tail and the SWA indices/lens with one Triton kernel instead of compare + copy + fill + the stock kernel; the image's build with two blocks rewritten; prefill, mixed, non-causal DSpark draft builds and update_draft_decode_metadata stay stock (`swa_meta_fused.py`) | The earlier kernel comparison covered both warm and cold cache states. | `results/2026-09-25-kernels/fusion-host/iterations.txt` (s10), `.../fusion-host/fix/` |
| `DSV41_SWA_META_BATCHED=1` (+`DSV41_SWA_META_BATCHED_VERIFY`, default 8; needs `DSV41_SWA_META_FUSED=1`) | The causal SWA groups of one target `build_attn_metadata` call (43 with packed KV groups, 15 without) get their decode window rows from one launch over (tokens, groups) instead of one fused launch each: the first group's build launches for all, the others skip theirs; every group keeps its own buffers. Off for calls with `model_specific_attn_metadata`, non-bool causal, graph capture, or until the fused self-check is done. The kernel body is the fused kernel's line for line (`swa_meta_batched.py`; e15 counterpart of PR #60996's second commit) | The batched check matched the fused implementation. Other settings changed at the same time. | `kernel_study/fusion_host/swa_meta_batched_check.py`, `results/2026-10-19-1017-perf2/I3/` |
| `DSV41_DECODER_REPLAY_ROWS=2670` (perf2 branch default; `128` = the upstream / DeepSeek approximate window, `0` = off) | Decoder-side SWA bounded replay, the CED prefill skip (`decoder_replay.py`, backport of vLLM 0.32 #58132/#59532/#59894 onto e15): in eager prefill steps layer 20 writes its SWA, ratio-1 compressed and index-K KV for every row, then its attention/wo/MoE and layers 21-39 run on kept rows only (a sub-batch with its own attention metadata, built through `attn_utils.build_attn_metadata` with a `ModelSpecificAttnMetadata`, so kv-pack's `swa_meta_batched` never batches it); decode rows always run every layer; FULL/PIECEWISE graph steps never trim; a step whose rows are all prefill chunks before their windows runs nothing past layer 20's KV write (no 0-row launch, no collective). W >= 2414 = 128 + 18*127 keeps each prompt's last W rows (end-anchored across chunks) and is exact for the last row, every decoder layer's decode-window KV and the DSpark taps (inputs of 37-39, 128 rows); W - 18*127 prompt rows are exact in every decoder layer (384 at 2670). W < 2414 keeps each chunk's last W rows (upstream). The scheduler masks every SWA group's blocks below prompt_len - that tail out of the prefix cache (`BlockPool.cache_full_blocks` block_mask, ANDed with e15's `reachable_block_mask`, so `--prefix-cache-retention-interval` checkpoints and shared-prefix junction tails below it are dropped too) when a prefill skips rows; prompt-logprob requests keep every row | **default on since perf2 decoder-skip**. GPU, boot I1 (W=2606, before the prefix-end fallback and junction anchors) vs I2 (replay off), same tree: greedy generations identical over all 18 tokens at 8K / 32K / 100K; the `continue` turn diverges at token 9 at a near-tie (top-2 unchanged); pp_novel 1,888 vs 1,583 (x1.19) at 4K, 1,498 vs 1,541 (x0.97) at 16K, 2,807 vs 1,561 (x1.80) at 64K; quick quality PASS on I1. Boot I4 (W=2670 with this round's fixes, `results/2026-10-19-1017-perf2/I4/`): pp_novel 1,851 / 2,544 / 2,867 tok/s at 4K / 16K / 64K; `tools/replay_ab.py prefix` 28/28 checks pass (resend, follow-up and new final question at N mod 128 in {0, 1, 63, 64, 65, 127}, three siblings, reply repeat); the prefix-cache cells that missed on I1 hit (same document with a new question 32,384; repeat of the shared-prefix request 32,128); quick quality PASS. Boot I5 (replay off, same code, `results/2026-10-19-1017-perf2/I5/`): greedy gen identical at 8K and 32K (the 100K cell was dropped after the first attempt's memwatch trip); `tools/replay_ab.py compare` of the 29 prefix cases: hit checks pass in both arms, 17/29 greedy-identical, and at each of the 12 divergences each arm's token is in the other arm's top-5 (chosen-token p 0.28-0.90), so the compare's identity bar (exit 0) is not met, but the serve's own A/A on one boot (FINAL, salted, the same 29 cases, hit checks 28/28 in both runs) is 15/29 identical with only near-tie swaps, so 17/29 is within its run-to-run noise (`results/2026-10-19-1017-perf2/FINAL/prefix-compare.txt`); turns: `continue` diverges at token 9 and `diverge` at token 6, as in I2 vs I1. Prefill on the same code, I5 (off) -> I4 (W=2670): pp_novel 1,595 -> 1,851 (x1.16) at 4K, 1,540 -> 2,544 (x1.65) at 16K, 1,580 -> 2,867 (x1.81) at 64K. CPU tests (`tests/test_decoder_replay.py`: row plan, a bit-exact toy CED stack with chunking, clamp and garbage KV, prefix hits under e15's pinned SWA hit search with dense, 0 and 4096-interval retention, the prefix-end fallback, junction anchors with sibling requests, the anchor's pickle trip). Expected (not measured): prefill ~1.2x at 4K (2670 of 4096 rows still run the decoder), ~1.5-1.65x at 16K, ~1.6-1.85x at 64K; the FLOP model (`perf2/upstream/evidence/replay_flops.py`) gives 1.19x / 1.65x / 1.88x at 2670 (1.20x / 1.65x / 1.88x at 2606), and the Engram gather (layers 1/14) and the drafter's context pass are not reduced. Why 2670: a prefix hit at a 128-aligned P reads SWA KV from P-128 and needs the DSpark peek block [P, P+64) shared. With e15's default retention (`--prefix-cache-retention-interval` unset = 0) and kv-pack's 4096 the prompt end keeps only P = (N-1)//128*128; `DSV41_PREFIX_END_FALLBACK=1` also keeps P-128, which a prompt sharing D >= P-64 tokens hits, reading [P-256, P-128): up to 384 rows below N (N a multiple of 128), so W = 2286 + 384 = 2670. W = 2606 (the c0caffe default, valid tail 320) covers resends and follow-ups that diverge at N but not a new final question past P with N-P > 64. Boot I1 (`perf2/integration/I1/prefix_cache.json`, 2606, kv-pack 4096): `d_same_doc_new_question` N = 32591, P = 32512, shared 32574 tokens (62 past P, so P's peek block [32512, 32576) is not shared; stock e15 misses it too, and B0's run only hit because its 32592-token doc put the divergence 85 past P); the fallback 32384 needs [32256, 32384), 335 rows back: a hit at 2670, masked at 2606. Junction anchors: when e15 flags a shared-prefix junction J (`Request.shared_prefix_boundary`, the full-attention groups matched J tokens the SWA groups lacked: the second request sharing a system prompt) and the prefill trims, the request also keeps the run [J - 2542, J) (2542 = 18*127 + 2*128, from the hit on) under its own clamp, exact on [J-256, J); the scheduler exempts those blocks and the peek block [J, J+64) from the frontier and hands J to both ranks on NewRequestData (pickled by the executor), so the third request hits J (or J-128) exactly as with stock e15. Cost per junction: 2542 decoder rows (layers 20-39, about 7% of a 16K prefill's FLOPs), plus the gap rows when the junction run and the end window share a chunk (one segment per request; the builders size per-request state by max_num_seqs). Prefix-cache cost left: a prompt that diverges from a trimmed one more than ~128 tokens before its end, and not at a junction, recomputes from the start (or from a boundary an untrimmed request cached), never from a stale checkpoint; under kv-pack's 4096 interval the checkpoints below the frontier are lost | `tests/test_decoder_replay.py`, `tools/replay_ab.py`, `results/2026-10-19-1017-perf2/I1/`, `results/2026-10-19-1017-perf2/I2/`, `results/2026-10-19-1017-perf2/I4/`, `results/2026-10-19-1017-perf2/I5/` |
| `DSV41_PREFIX_END_FALLBACK=1` (`0` = stock e15) | SWA prefix-cache tail one hit unit below every reachable boundary (`prefix_end_fallback.py`, wraps `SlidingWindowManager.reachable_block_mask`, scheduler side, replay on or off). e15 keeps an SWA group's blocks for a hit only at retained boundaries; with the default `--prefix-cache-retention-interval` 0 (kv-pack: 4096) a prompt end retains only P = (N-1)//128*128 with its window [P-128, P) and the DSpark peek block [P, P+64). A resend caps its hit at N-1 and needs a tail N-P >= 65, a follow-up that diverges at N needs >= 64; about half of all prompt lengths get no SWA hit, so the hybrid hit is 0 and the whole prompt is prefilled again. The lever adds b-128 to every SWA cache_blocks call's reachable boundaries (the replay boundary and a shared-prefix junction): 2 more cached blocks per boundary and SWA group; every resend and at-N follow-up then hits P or P-128 (at most 192 tokens recomputed); dense retention is unchanged. With decoder replay the fallback window [P-256, P-128) reaches N-P+256 rows back, up to 384: the default W = 2670 keeps it valid for every N (2606 only for resends and at-N follow-ups). Boot I1 misses this fixes: f_identical_to_e (tail 3: 32256 instead of 0), the replay_ab resend of a 20017-token turn (tail 49: 19840 instead of 0), d_same_doc_new_question (shared 62 past P = 32512: 32384 instead of 0, at 2670) | **default on since perf2 decoder-skip**. GPU, boot I4 (with decoder replay W=2670, retention 4096): `tools/replay_ab.py prefix` 28/28 checks pass, every resend / follow-up / new final question at N mod 128 in {0, 1, 63, 64, 65, 127} hits the expected P or P-128 (`results/2026-10-19-1017-perf2/I4/prefix-B.txt`); boot I1, before the fallback, missed the new final question and a resend with a 49-token tail; boot I5 (replay off, same code): the A arm passes the same hit checks (`results/2026-10-19-1017-perf2/I5/compare-prefix.txt`). CPU tests on e15's pinned retention mask and hit search, every N mod 128, intervals None / 0 / 4096 (`tests/test_decoder_replay.py` RetentionTests, PrefixEndFallbackTests). Matches Round 34 s13 for stock e15 (resend tails 10-58 missed, 68-127 hit) | `tools/replay_ab.py`, `results/2026-10-19-1017-perf2/I4/`, `results/2026-10-19-1017-perf2/I5/` |
| `DSV41_PREFIX_REPLY_RETAIN=1` (`0` = stock e15) | Decode-filled SWA blocks enter the prefix cache as they fill (`prefix_reply_retain.py`, wraps `BlockPool.cache_full_blocks` for the SWA groups, scheduler side, replay on or off). With the default retention interval 0 (kv-pack: 4096) e15 retains SWA tails only around the prompt's replay boundary and a junction; the blocks a reply fills are never cached, and SlidingWindowManager frees each once the 128-token window has slid past it, so at finish the reply's end can no longer be cached. A follow-up that repeats the reply verbatim then hits at the prompt end at best and prefills the whole reply again. With the lever it hits within 192 tokens of the shared end (as e15 does with dense retention). Decode rows always run every layer under replay, and the straddling block's prompt rows lie in the valid tail, so every block cached is exact. Cost: one hash entry per 64 generated tokens and SWA group; cached blocks stay free blocks | **default on since perf2 decoder-skip**. GPU, boot I4: the reply case of `tools/replay_ab.py prefix` passes (a 20,258-token follow-up that repeats the reply hits 20,096, `results/2026-10-19-1017-perf2/I4/prefix-B.txt`); boot I5 (replay off, same code) hits the same 20,096 (`results/2026-10-19-1017-perf2/I5/compare-prefix.txt`). CPU tests on e15's pinned retention mask and hit search (`tests/test_decoder_replay.py` RetentionTests.test_reply_retain_hits_at_the_reply_end, PrefixReplyRetainTests) | `tools/replay_ab.py`, `results/2026-10-19-1017-perf2/I4/`, `results/2026-10-19-1017-perf2/I5/` |
| `DSV41_SCHED_PREFILL_CAP=X` (0 = off) + `DSV41_SCHED_DECODE_STEPS=n` (0 = off) | Prefill sharing for concurrent sessions (`sched_prefill_cap.py`, wraps `Scheduler.schedule` in the EngineCore). e15's V1 scheduler gives a prefilling request whatever the running decoders leave of `--max-num-batched-tokens` (8,172 of 8,192 next to 3 DSpark-3 decoders: 4 tokens + 2 drafting slots each), so while one session prefills a long prompt the others get one ~3 s step per chunk, and a new turn is not admitted before that prefill's last chunk. With X: while the scheduler holds more than one request, each prefilling request takes at most X tokens per step (the stock per-request `long_prefill_token_threshold`, set for that `schedule()` call and restored; vLLM 0.32's semantics, where the cap is skipped for a lone request); a lone prefill keeps the whole budget. With decoder replay armed end-anchored, a step whose prefilling or waiting request's next chunk reaches its prompt's last W rows (they run all 40 layers, the rows before only 21) uses X x 21/40. With n: after a step that carried prefill while a request decodes, the next n steps defer prefill through the stock DP prefill-balancing path (`schedule(throttle_prefills=True)`), i.e. decode-only CUDA-graph steps. With X set, `engram_prefill_ahead.py` reads each request at most X tokens ahead when the batch holds more than one request. The wrapper preserves full speculative input widths and indivisible image rows even with a smaller positive native threshold | Interleaved prefill changes responsiveness and prefill cost. Compare both. | `tests/test_sched_prefill_cap.py`, `tools/c4_mixed.py`, `results/2026-10-19-1017-perf2/C0/`, `results/2026-10-19-1017-perf2/C1/` |
| `DSV41_ENGRAM_WKV_TP=1` | The Engram wkv (ReplicatedLinear [25600, 6144] MXFP8, read whole on both ranks: 758 µs per call, 2 a step in r3) becomes a ColumnParallelLinear with the output all-gathered: each rank loads and reads its 12800 rows (`engram_wkv_tp.py`); only with TP > 1, no sequence parallelism, no Engram DP | The sharded projection introduces an additional gather during prefill. | `results/2026-09-25-kernels/fusion-host/iterations.txt` (s10), `.../fusion-host/fix/` |
| `DSV41_ROUTER_GEMV=1` (+`DSV41_ROUTER_GEMV_VERIFY`, default 8; `DSV41_ROUTER_GEMV_N`, comma list of weight rows to serve, empty = all: 384 target gate, 128 draft gate, 1024/512 compressor) | The bf16 x bf16 -> fp32 `torch.mm` of the router gates (target [384, 5120] x40, DSpark draft [128, 5120] x3) and of the compressor kv_score ([1024 or 512, 5120], layers 2/8/14/20) at M <= 24 as one Triton kernel (`docker/patch/router_gemv.py`). cuBLAS runs them as one-warp `cutlass_80_wmma_tensorop_s161616gemm_bf16_16x16_*` CTAs, split-K by M (B0 traces: router m=4 and m=16 16 slices; draft m=3 unsplit, m=12 9 slices) plus a `splitKreduce` kernel. The kernel computes the same per-slice MMA chains (k ascending, from 0) and sums the slices in the same order in one launch; the per-M (slice length, slices, order) table comes from a self-test against cuBLAS at the first eager call of each weight shape (M 1..24, two probe inputs, every candidate slicing), an M without a bitwise match stays on cuBLAS, the serving config is checked once per M, the first 8 eager calls are verified and a mismatch disarms every shape. GateLinear.forward is wrapped only where it would take its cuBLAS tier; the kv_score call is swapped by rebuilding `_run_parallel_input_projections` from its own source (refused unless the anchor matches once). **Bit-exact** (fp32 logits / kv_score identical, routing unchanged) | Verify routing identities and inspect the projection shape. | `kernel_study/router_gemv/`, `results/2026-10-19-1017-perf2/I4/`, `results/2026-10-19-1017-perf2/I6/` |
| `DSV41_MAIN_PROJ_OVERLAP=1` (+`DSV41_MAIN_PROJ_OVERLAP_VERIFY`, default 8) | The DSpark `combine_hidden_states` (cat of the 3 target aux hidden states, `main_proj` MXFP8 [5120, 15360], `main_norm`) runs on a side stream that starts at the target's first logits gather of the step (after the lm_head GEMM is enqueued, before its all-gather; never during capture), beside the all-gather and the sampler/rejection chain; `propose()`'s combine call waits for it and takes its result (`docker/patch/main_proj_overlap.py`: wraps `GPUModelRunner.sample_tokens`, `LogitsProcessor._gather_logits`, `DSparkDeepseekV4ForCausalLM.combine_hidden_states`). Only for a DSpark speculator with aux hidden states on the last PP rank; any other step computes as stock. **Bit-exact** (same ops, same inputs, same order); the first 8 combines are also computed on the main stream and compared bitwise, a mismatch disarms | The overlap experiment relied on pinned stream and projection semantics. | `kernel_study/router_gemv/source_contract.py`, `results/2026-10-19-1017-perf2/I4/`, `results/2026-10-19-1017-perf2/I5/fail2/`, `results/2026-10-19-1017-perf2/I6/` |
| `--async-scheduling` | V1 async scheduler | The tested image enabled this mode in both arms. The comparison could not isolate it. | round 11 |
| `NCCL_MIN/MAX_NCHANNELS=1` | Force single NCCL channel | The isolated collective sweep did not support a channel override. | round 11 |
| `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1` `NCCL_CROSS_NIC=0` (± `NCCL_IB_MERGE_NICS=0`) | Dual-rail NCCL over both ACTIVE f1 HCAs (`tools/nccl_dualrail.sh`, serve down) | **rejected (R34 s1)**: busbw +64 / +71 / +77 % at 32 / 64 / 128 MiB (single ~13.1 GB/s), but small-message latency on the median of 3 reps is +30.0 % (dual_keep) and +9.5 % (nomerge), over the +5 % limit; decode all-reduces are small messages | `results/2026-09-24-review/campaign/s1-microbench/` |
| `NCCL_GRAPH_MIXING_SUPPORT=0` | Drop NCCL's support for mixing captured and non-captured calls on one communicator | **Unsafe on a shared communicator.** Keep eager collectives separate from in-flight graph collectives. | `results/2026-09-25-kernels/profile/nccl-sweep.json`, `nccl-graph-diag.txt` |
| `DSV41_NCCL_EAGER_TWIN=1` | NCCL graph mixing off, made safe: the patch writes `NCCL_GRAPH_MIXING_SUPPORT=0` and the TP group gets an eager-only twin communicator. A collective whose stream is capturing stays on the stock communicator; every other one goes to the twin (`docker/patch/nccl_eager_twin.py`). Other groups get an eager-only guard. Fails closed: disarms unless the NCCL that vLLM loads is in `VALIDATED_NCCL` (2.30.7, the only release whose graphUsageMode handling was read). A group with >1 rank and no working PyNccl raises REFUSED | The original comparison separated eager and captured collective traffic. | `results/2026-09-25-kernels/comm/` (`b-hardening/`, `twin-devcheck/`) |
| `DSV41_PM_QOS_US=20` | Hold a PM QoS CPU wake-up latency request (`/dev/cpu_dma_latency`, host-wide) while the serve runs. run.sh passes the device to both containers only when set (`docker/patch/pm_qos.py`) | The earlier trace attributed part of graph startup to a host wait. | `results/2026-09-25-kernels/comm/host-node-qos-sweep/`, `c-scope/`, `c-cost-gdr/` |
| `DSV41_AR_L2_PREFETCH=1` (+`DSV41_AR_L2_PREFETCH_MIB`, default 10 = all of the next `fused_wqa_wkv`) | A side stream forked right before each target MoE all-reduce issues a TMA L2 prefetch (`cp.async.bulk.prefetch.L2`, 1-CTA Triton kernel) of the next layer's `fused_wqa_wkv` weight and scale. It is joined in the next layer's `DeepseekV4Attention._split_qkv_and_norm`, after its qkv_a and before the breakable graph's eager break (`docker/patch/ar_l2_prefetch.py`, `l2pf_kernel.py`); 37/40 layers (none before Engram layers or after the last) | Check for a slower collective when one rank arrives late. | `results/2026-09-25-kernels/comm/ar-window-nccl/`, `final/`, `p2b-window-*` |
| Decode-size NCCL knob sweep (`NCCL_PROTO` LL / Simple / LL128, `NCCL_ALGO` Ring / `allreduce:tree`, `NCCL_MAX/MIN_NCHANNELS` 1 / 2 / 4 / min 8, `NCCL_NTHREADS` 64-512, `NCCL_IB_USE_INLINE`, `NCCL_PROXY_CPUSET`, `NCCL_IGNORE_CPU_AFFINITY`, `NCCL_NET_GDR_C2C`) | `tools/nccl_decode_sweep.sh`, serve down, both nodes | The historical sweep found no consistent improvement. Global Tree selection failed for AllGather. | `results/2026-09-25-kernels/profile/nccl-sweep.json` |
| `NCCL_CUMEM_ENABLE=1` | cuMem-backed NCCL buffers, the prerequisite for DMA-BUF GPUDirect RDMA (run.sh sets 0) | **rejected (k3 comm fix, two ranks on one GB10, NET/IB loopback, serve NCCL env)**: GDR stays 0. NCCL logs `cuMemGdrSupport 0`, and the image's libmlx5 has no `mlx5dv_reg_dmabuf_mr`. cuMem alone costs time: AR m=4 eager 35.6 → 50.2 us, back to back in a graph 29.7 → 34.5, after a 2x-L2 read 30.4 → 37.8; m=8 62.3 → 72.7 / 51.9 → 54.0 / 54.0 → 60.6 (rank 0 medians) | `results/2026-09-25-kernels/comm/c-cost-gdr/` |
| `DSV41_MHC_NO_DEEPGEMM=1` | TileLang GEMM for MHC prenorm | rejected | `evidence/mhc-tilelang-gemm` |
| `DSV41_DSPARK_DRAFT_TOPK=k` | Topk-mask draft logits | rejected | `evidence/dspark-draft-topk` |
| `DSV41_DSPARK_SPARSE_MARKOV=1` (+`_TOPK`, default 256) | Gathered top-k Markov bias via the speculator's `_sample_sequential_topk` (drops the 3 x 66 MB Markov GEMM; argmax stays); refuses MARKOV_SCALE != 1, CONF_GATE, DRAFT_TOPK | **default on since R34; `_TOPK=1024` default since R35** (Container env table) | `kernel_study/decode_levers` |
| `DSV41_WOA_PREPACK=1` | Pack the fp32 wo_a scale to UE8M0 once (bitwise self-test, else fp32 stays); needs an image with `fix_o_proj_woa_fp8.py` stage 2 (`canonical-e13`) | **default on since R34** (Container env table) | `kernel_study/decode_levers` |
| `DSV41_DSPARK_TAIL_NGRAM=1` (+`_POS`) | Prompt-lookup tail on drafts | rejected | `evidence/dspark-tail-ngram`, `evidence/ngram-overlay` |
| `DSV41_DSPARK_SOFTMAX_VERIFY=1` | Greedy proposals are one-hot. Verifying them against a softmax biases sampled outputs. | removed, unset it or use 0 | `evidence/dspark-softmax-verify` |
| `DSV41_DSPARK_REFINE_PASS=1` | Second draft pass on pass-1 fills | rejected | `evidence/dspark-refine-pass` |
| `DSV41_DSPARK_CONF_GATE=1` | Confidence-gated Markov bias | rejected | `evidence/dspark-conf-gate` |
| `DSV41_DSPARK_ADAPTIVE=1` (+`DSV41_DSPARK_TAU`, default 0.15, or a comma list per batch size such as `0.15,0.15,0.3,0.3`, the last value holding for larger batches; `DSV41_DSPARK_VERIFY_MAX`, default k) | Adaptive verify depth at fixed shapes (`docker/patch/dspark_adaptive.py`): each request verifies the leading drafts whose confidence-head survival is >= TAU (at least 1, at most VERIFY_MAX). The other verify rows take their anchor's experts with weight 0 (no expert bytes) and their drafts become -1 (forced rejection), so a step emits what k' = m speculation emits. Shapes, captures and kernel contracts unchanged; drafts never change (unlike CONF_GATE). Refuses CONF_GATE and TAIL_NGRAM. TAU=0 with VERIFY_MAX=k is the overhead A/A | The CPU checks used a reference implementation and the Triton interpreter. | `tests/test_dspark_adaptive.py`, `results/2026-10-19-1017-perf2/{I6,D1,D2,D3,D4}/` |
| `NUM_SPECULATIVE_TOKENS_PER_BATCH=lo-hi:k,...` (run.sh, empty = one k) | DSpark verify width per batch size through vLLM's `num_speculative_tokens_per_batch_size`, e.g. `1-2:5,3-4:3`. Tiers run from batch size 1 to MAX_NUM_SEQS without gaps, k 1..5. The DSpark block (NUM_SPECULATIVE_TOKENS) becomes the largest k, because DSpark always drafts its full block; only the verify width follows the batch. run.sh builds SPEC_CONFIG and captures {1} ∪ {s·K} ∪ {s·(k_c+1) : s ≤ c} (the scheduler sets the next width from this step's batch size c, and decode batches only shrink in between): `1-2:5,3-4:3` gives [1,4,5,6,8,10,12,15,16,20]. Refuses malformed tiers, SPEC≠dspark and a SPEC_CONFIG set alongside. Composes with DSV41_DSPARK_ADAPTIVE (masking within the tier's width) | Earlier tier experiments changed verification width per batch. Use the 1214 schedule above. | `tests/test_dspark_adaptive.py` (SpecTierRunShTests), `python3 tests/run_sh_harness.py`, `results/2026-10-19-1017-perf2/D4/` |
| `DSV41_MLA_IO_WARPS=2` | 2 IO warps in DSV4 MLA decode | rejected (races mbarriers at 4) | `evidence/mla-io2` |
| `DSV41_MLA_CHUNKS_PER_BLOCK=k` | Bake MLA chunks_per_block | rejected | `evidence/mla-chunks-per-block` |
| `DSV41_DENSE_DG_SMALLM=1` (+`DSV41_DENSE_DG_SHAPES=KxN,...`) | Dense MXFP8 GEMMs at M<=8 on deep_gemm `fp8_gemm_nt` (recipe (1,1,32), scales packed once at load; heuristic split-K unconfirmed until `DG_PRINT_CONFIGS=1`) instead of b12x; per-layer load self-test (M=1..8 vs b12x, graph capture checked at M=4 once per shape), falls back to b12x. wq_b is not wireable (fused q/kv RMSNorm+quant hands it a QuantizedActivation) | **rejected (R34 s1)**: deep_gemm is slower than b12x on every shape at decode M: qkv_a −3.8 %, wq_b −7.1 %, wo_b −12.0 %, shared_gate_up −3.1 %, shared_down −9.4 %, main_proj −9.2 %; split-K sk2/sk4 slower too. No shape reached the 10 % serve-arm bar, so `DSV41_DENSE_DG_SHAPES` stays empty and there was no serve arm | `docker/patch/dense_mxfp8_deepgemm.py`, `results/2026-09-24-review/campaign/s1-microbench/` |
| `DSV41_DENSE_GEMV=1` (+`DSV41_DENSE_GEMV_SHAPES=KxN,...,wo_a`, empty = every tuned shape plus `wo_a`) | Purpose-made M<=8 MXFP8 decode GEMV for sm_121a (`docker/patch/dense_gemv_kernel.cu`, nvcc JIT on first use). It replaces b12x for qkv_a, wq_b, wo_b, shared gate_up/down, Engram wkv, the draft main_proj (M<=4) and the mxfp8 lm_head, and o_proj's wo_a `fp8_einsum`. Bit-exact by construction: FlashInfer's activation-quant PTX and the same block-scaled m16n8k32 MMA chained over k (swap-AB, no split-K). Self-tests: each layer at load (M=1..8 x 3 distributions bitwise vs b12x, graph replay once per shape); the pre-quantized wq_b input once vs b12x. wo_a arms at a layer's first eager decode-size call (vLLM runs one eager warmup per capture size), with a self-test vs `fp8_einsum` once and an in-situ check per layer. Any failure keeps the stock path and logs `; b12x stays` / `; fp8_einsum stays` (a rejected launch's CUDA error is cleared first, so the fallback survives). Shapes with different K share a kernel instantiation and the serve arms every layer before the first call, so the dynamic-smem attribute is only ever raised. The dense shapes stand down, logged, when `DSV41_DENSE_DG_SMALLM=1` claims the same call | The combined kernel comparison could not isolate the effect of each projection. | `docker/patch/dense_gemv.py`, `kernel_study/dense_gemv/`, `results/2026-09-25-kernels/dense-gemv/iterations.txt` |
| p2b kernel variants (`widen_p2b_mma.py`, `attic/widen_p2b_{fma,cp16,cpasync,ldg,pf4,nocoop}.py`) | Alternate p2b kernels | all rejected or reverted; mma→mrow regression 13.24. `widen_p2b_mrow.py` is live (docker/Dockerfile) | `evidence/p2b-*`, `evidence/mma-revert` |
| `widen_mla_{tile32,io2}.py`, `attic/{widen_mla_kv_buf,sm120_wo_a,c1_graph_safe_adaptive}.py` | MLA/KV/graph variants | unwired (failed sampled prose or no win). Index of `docker/patch/attic/`: its README | `evidence/mla-*`, `evidence/c1-*`, `evidence/sm120-wo-a*` |

## How to interpret the older experiments

The archived workloads mixed different sampling, thinking and finish
policies. They cannot establish a current decode result. The implementation
notes below retain earlier failure modes and diagnostic findings.

## Round 5 - decode campaign axes (2026-09-19)

| axis | verdict | evidence |
|---|---|---|
| p2b prefetch ring depth (PF 2/4/8) | **REJECT** | e=30 warm: 672 → 727/761/1359 us; register pressure |
| Full codebook LUT in smem | **CLOSED (hw)** | 128 KiB table > 99 KiB smem/block opt-in on sm_121 |
| vdec1 funnelshift extraction | **KEEP-candidate** | −6.1% bit-exact warm (670.7→629.7 us), 0 cold; ship with next kernel rebuild |
| vdec2 warp-smem staging | reject-ish | −2.5% warm, +3% cold |
| MUL1 pack as decode lever | **CLOSED** | The pack changed acceptance while retaining the same kernel window layout. |
| decode-instruction rewrite as main lever | **DEPRIORITIZED** | cold-L2 serving case is memory-stream-bound at 74% UMA peak; ceiling ≤1.35x on 35% of step |

New open axes (from live profile): dense-projection stream efficiency
(b12x grids starve 48 SMs; o_proj wo_a on sm_80 WMMA), NCCL 2-rank AR
latency. See results/RESULTS.md round 5.

## E10 (2026-09-19)

| change | verdict | evidence |
|---|---|---|
| widen_p2b_fshift (funnelshift window merge) | **KEEP** | bit-exact; -6.1% p2b warm; correctness 8/8 |
| widen_b12x_smalls ((16,64) tiles m<=8 n<=8192) | **KEEP (harmless, no effect)** | The historical prefill checks were flat and the correctness checks passed. |
| probe_wo_a (diagnostic) | keep | wo_a runtime dtype = bf16 (pack F8) -> sm_80 WMMA bmm: next target |
| NCCL_PROTO forcing | **CLOSED** | isolated 2-rank AR: default=LL 43.0us; LL128 81.8us |

## E11 (2026-09-19)

| change | verdict | evidence |
|---|---|---|
| fix_o_proj_woa_fp8 (exact requant, self-guarded) | **KEEP** | The original image engaged the rewrite on all target layers. |
| wo_a bf16-bmm (emulation dequant) | root-caused | MXFP8 emulation kernel dequants at load; scales retained -> exact roundtrip |

## Round 7 axes (2026-09-19)

| axis | verdict | evidence |
|---|---|---|
| p2b cp.async 4-buffer ring (DEC3, bit-exact) | **REJECT** | cold e=30: 672.4 us vs stock 642.2 (−4.7%); kernel not load-starved |
| p2b load-mechanics axis | **CLOSED** | PF depth, smem staging, cp.async all rejected; kernel at ~76% UMA peak cold - further gains need pack-layout work |
| b12x (16,64) small-m tiles | **NO EFFECT** (kept, harmless) | trace-flat: dense GEMM total 990→1038 ms over same steps; those GEMMs are latency-bound, not parallelism-starved |
| wo_a fp8 einsum | **VERIFIED IN-TRACE** | WMMA 288 us x40/step gone; deep_gemm einsum 80.6 us x40/step |

## Round 8 (2026-09-19)

| axis | verdict | evidence |
|---|---|---|
| flashinfer autotune (serve flag) | **NO EFFECT / stays off** | The earlier workload remained latency bound. |
| async-TP / comm overlap | **NOT AVAILABLE** in build | no flag/config; structural patch required (hand-off) |

## Round 9 (2026-09-19)

| axis | verdict | evidence |
|---|---|---|
| WNT=8 wide tile (CFG=2) | **REJECT** | 1798 vs 655 us cold - registers kill occupancy |
| group-major trellis layout | **CONFIRMED +6% kernel, not yet integrated** | bit-exact; cold 627.4 vs 667.6 us; needs loader permute + all readers re-indexed (prefill risk) |
| pair-codebook requant | **DEPRIORITIZED→closed** | decode is memory-bound cold; instruction cuts provably don't move it |

## Round 10 (2026-09-19)

| axis | verdict | evidence |
|---|---|---|
| N-split warp decomposition (DEC6) | **REJECT** | 758.0 vs 643.3 us cold (−18%); K-split latency spreading wins |
| p2b variant space | **EXHAUSTED** | K-split+stock layout = local optimum; group-major permute is the sole remaining lever (+6%, needs prefill harness) |

## Round 14 - Engram prefetch v2 (2026-09-20): NO-GO, REVERTED

v2 patch (per-table immediate publish, gen-stamped union, exact fadvise spans,
paired census) wired at `befa570` (dormant while PREFETCH=0; also fixes the
run.sh:475 worker omission of PF_DUMP + adds PREFETCH_DEBUG fwd on both ranks).
Booted with PREFETCH=1 on the nccl-set baseline. Pairing self-check worked as
designed and pinpointed the failure: `[pf-pub]` lands before `[pf-pair]` every
gen (publish timing FIXED - v1's publish-too-late bug is dead), yet
table_pred_id ≠ consumed_id on ~88% of 80 pairs, intersect ≈0 (sum 88/72 rows
over 40 pairs/rank); census pf_hit ~0% (98/105 windows 0%), read_w already
0.06–0.10 ms cold. The divergence appeared on the
PREDICTION side (rows hashed ≠ rows the next gather reads), not delivery;
direct-pread next lever NOT indicated. Serve reverted to the exact NCCL-arm
config (boot-arm.sh), wiring commit stays dormant. Evidence:
results/2026-09-20-engrampf/ (VERDICT.md, pf-evidence-spark{1,2}.log).

## Round 12 - NCCL AR-tail set (2026-09-20)

| axis | verdict | evidence |
|---|---|---|
| NCCL_BUFFSIZE=1M + LL128_BUFFSIZE=256K + PROTO='^LL128' + MAX_NCHANNELS=8 (on mem-hygiene baseline) | **KEEP** | The initial pass had a cold-cache artifact. The comparison also tracked prefill and memory. |

## Round 13 - mul1 lane A/B on 2x Spark (2026-09-20)

Mia-AiLab 2.9bpw pack on her stock GHCR image, our topology (worker CX7=f1/GID1,
NFS weights+engram over QSFP), k=3 dspark vs spec off:

| arm | prefill 8k / 32k | MemAvail s1/s2 |
|---|---|---|
| k=3 dspark | 593.7 / 711.7 | 5.3 / 6.7 |
| spec off | 587.9 / **845.6** | 8.8 / 10.0 |
| MCG lane ref | 690 / 733 | 22.3 / 23.8 |

The earlier comparison found a drafting and verification mismatch.
The pack-specific draft patch was absent. The experiment reverted speculation.

### Round 13a - mul1 A3: draft_sample_method=greedy (REFUTED)

The sampling change failed to address the issue. The team still needed a
draft fix. Evidence: results/2026-09-20-mul1-lane/BOOT-A3-VERDICT.md.

### Round 13b - mul1 A4: LANGUAGE_MODEL_ONLY=1 text-only arm - lane PARKED PERMANENTLY

The text-only control also failed to explain the mismatch. The Mia-AiLab
configuration used a quantized MTP drafter. The MCG control used source
precision for the drafter. These packs therefore differed on another axis.
Evidence: results/2026-09-20-mul1-lane/BOOT-A4-VERDICT.md.

### Round 13c - p2b group-major prefill gate: FAIL (bit-exactness)

PREFILL-GATE.md harness (commit eb78a8b) run in the GPU window per spec:
`--mode check` MISMATCH at ALL 20 (matrix, m∈{64,128,256,512}, shape) combos;
control proves both layouts individually deterministic - the PF-G8 B-load
remap genuinely computes wrong outputs (max abs diff 415–678, ~99.998% of
elements differ). Advisory bench (wrong-result timing): G8 within ±1% of
stock nearly everywhere; layer estimate −0.1%..−2.4%. Verdict FAIL - do NOT
fold PF-G8 into quantize_experts_exl3.py; keep p2b stock layout. Lever
re-openable only via harness fix + fresh GPU gate re-run (the harness was
CPU-validated for compile only, never numerically on GPU). Evidence:
kernel_study/gemv_bench/PREFILL-GATE-RESULT-2026-09-20.log.

### Round 15. MCG draft width

The experiment changed draft width on a single image. Wider drafts
changed acceptance and padded the verification batch. The follow-up
matched graph shapes to the actual verification width. An overlapping
warmup invalidated a trial.

results/2026-09-20-ksweep/VERDICT.md.

### Round 16. Capture sizes and Engram prefetch

Two single-lever arms on the k=3 serve (Round 15). ARM 1: cudagraph capture
sizes [1,5,6,10,12] → [1,3,4,6,8] via `COMPILATION_CONFIG` env (k3 verifies
4 tok/step; 4 padded to 5 before). Verified in EngineCore
compilation_config. The second arm tested
engram prefetch v3 (commit e70c4b1, post-propose publish + bonus+draft
anchored prediction) on the ARM-1 config - [pf-pub]/[pf-pair] on both ranks
(40 pair-rows/rank, |pred|=48 not the hoped 72) but intersect recall still
short. The arm reverted to the original prefetch setting.
results/2026-09-21-capture-pf/VERDICT.md.

### Round 17. Drafter sampling and verification width

Two arms on the k3c serve. ARM A: `draft_sample_method=probabilistic` via
SPEC_CONFIG override (boot-k3c-dsampled.sh). NOTE: the original plan said
"remove draft_sample_method" for engine-default sampling - that is a provable
no-op (vLLM default IS "greedy", config/speculative.py:588; removing the field
reproduces the pinned value), so the arm was run as "probabilistic", which is
what actually implements the sampled-drafter theory (allocates draft_logits,
gumbel-samples drafts, full-logit rejection ratios). Verified in engine
non-default args. This setting and a narrower draft with matched
capture sizes both reverted after the historical comparison.
Evidence: results/2026-09-21-draftk2/VERDICT.md.

### Round 18 - trace attribution: gap = ONE engram hard-sync; SOFTMAX_VERIFY REVERT

The trace showed a hash-copy synchronization behind the previous
graph. The staging code waited in `hashes_ready.synchronize()` during
input preparation. This motivated the CPU mirror below. The separate
softmax verification trial reverted. Exporting the trace also reduced
available memory. The team stopped serving before offline analysis.
results/2026-09-21-trace-attribution/{ATTRIBUTION.md,VERDICT.md}; trace
kept locally (gitignored). New parsers: parse_gaps{,_stacks,_memcpy}.py.

### Round 19 - CPU-hash REVERT (prediction rule wrong, mirror proven bit-exact)

Built the Round-18 fix as DSV41_ENGRAM_CPU_HASH=1 (commits 03c59e1, ea8bfe8,
dormant default-off): post-propose snapshot → off-thread reconstruct next
chunk + numpy mirror of _hash_ids_kernel + pread/dequant; stage() = join+H2D
only (no GPU hash, no D2H, no hashes_ready.synchronize on the main thread).
PREMISE CORRECTION: input_ids is a GPU buffer (combine_sampled_and_draft_
tokens ← GPU-only last_sampled/draft) - "ids host-resident" is false; the
fix must predict. Offline: 300 fuzz cases bit-exact vs independent scalar
kernel transcription; chain-apply + real-image dry-run clean; 225 tests OK.
BOOT 1: armed both ranks, self-disarmed at warmup (single-stage check).
The second boot used a
two-stage warmup): stage A MIRROR PASSED LIVE (CPU hash of ACTUAL ids
bit-exact vs GPU kernel); stage B PREDICT FAILED - bonus row (row 0)
matches, draft rows 1-3 differ (positions match, ids differ): the next
step's draft ids are NOT propose()'s return. This also explains prefetch-v3's
~33% intersect (bonus-only rows). → REVERT; patch stays dormant in repo.
The next investigation checked how the draft rows reached the host.
Evidence: results/2026-09-21-cpuhash/VERDICT.md.

### Round 20 - CPU-hash stream-ordering fix: ENGAGED end-to-end, REVERT on sampled prose

Root cause of the Round-19 PREDICT failure found by source audit (no
diagnostic boot needed): OUR OWN patch called
side.wait_stream(torch.cuda.current_stream()) INSIDE
'with torch.cuda.stream(side):' - a self-wait NO-OP - in all 3 cpu-hash
side-stream blocks and prefetch-v3's enqueue. The pinned D2H snapshots were
unordered vs the main stream and raced the dspark draft CUDA-graph replay
(writes speculator.draft_tokens, dflash/speculator.py:484): bonus row fresh
(sampler lands earlier), draft rows = previous generation. Refuted the
Round-19 candidate from source: model_runner.py:1980 scatters propose()'s
return into req_states.draft_tokens (same tensor the hook reads), combine
(input_batch.py:445) reads req_states verbatim, set_draft_tokens is
structured-output-only (draft_tokens_np=None otherwise); commit hook
(line 1690) runs BEFORE prepare_inputs→stage() (1733) so commit-time
snapshot would be TOO LATE - enqueue point was right, ordering was wrong.
Fix (commit 35e05fd): hoist wait_stream(main) before the with-block.
BOOT (2 of 3 cap used): ENGAGED BOTH RANKS - "cpu-hash ACTIVE (mirror+
predict bit-exact x4; D2H+event sync removed)", fast-path steps=500+,
zero canary hits. The Round-19 rule was always correct.
The extra read, dequantization and canary work consumed the saved
synchronization time. The CPU hash setting reverted. The ordering fix
also allowed an independent test of the prefetch path.
Evidence: results/2026-09-21-cpuhash2/VERDICT.md.

## Round 21. Prefetch after the ordering fix

Single lever: DSV41_ENGRAM_PREFETCH=1 on k3c (v3 code, Round-20 ordering
fix 35e05fd); CENSUS=1 for evidence, PF_DUMP/DEBUG off. Round-16 NO-GO
SUPERSEDED: pf_hit 100% both ranks entire run (was <50%, pair ratio
0.29–0.33) - the stale-id race was the whole failure, overlap thesis was
right. The team retained the prefetch and census configuration.
Evidence: results/2026-09-21-pfrearm/VERDICT.md.

## Round 22. Recheck the Engram staging path

The next trace placed the remaining host delay inside the staging loop
after the synchronization. The active work included per-row reads,
dequantization and host-to-device staging. The team proposed batched
reads and a single pinned copy.

## Round 23. Batched Engram reads

Round-22's code-level lever, implemented: DSV41_ENGRAM_GATHER_V2=1 (default
off, docker/patch/engram_gather_v2.py, commit 5507311). One preadv per
contiguous row run (scatter iovecs, dup-row read-once+memcpy, row-aligned
partial resume), dequant VERBATIM from stock (bit-exact by construction +
live self-check compares raw bf16 BITS - float equal lies on fp8 NaN
bytes), H2D unchanged (one pinned copy per table per step, inside the
round-11 parallel stage workers). Any error → one DISABLED line → stock
path, never crashes the serve.

Key finding (pre-implementation probe, head, hot cache, real 256B/8B
geometry, R=51): the stock chunk-pool _read_rows costs 0.64 ms/call of
which pool submit/result overhead alone is 0.105 ms; the SAME 102
per-row preads INLINE cost 0.05 ms. The pool dispatch was the loop cost,
not the syscalls (hash rows are uniform over 384M rows - contiguous runs
are length 1, so syscall count barely drops; the win is removing the
pool hop + per-call alloc/dequant chaining).

Offline validation ALL PASS (validate_gather_v2.py in e12 image): chain
apply, bit-exact vs stock on real-geometry safetensors packs (fuzz
R=51/300, contig+dups, all-unowned, single), partial-preadv resume
(caught + fixed a REAL resume bug: row_bytes-based skip corrupted
follower rows after the first partial - now consumes n bytes off the iov
front), forced-failure fallback, micro-bench stock 0.82-0.85 vs v2
0.12-0.19 ms/call = 4.2-6.9x. Gates: bash -n, py_compile, render --check,
225 unittests OK.

Boot 1 of cap 3: install line + self-check bit-exact (r=120) BOTH ranks,
smoke 323, steady [gv2-census] rows/call=48 runs/call=96=preads/call=96
BOTH ranks (one preadv/run, zero pool futures), zero DISABLED lines.
The earlier campaign retained batched reads. Cold prefill 32k warm runs 713-786;
MemAvail post-32k 21/23 GiB.

## Round 24 - 2026-09-21: engram stage defer (off-thread next-step gather) - REVERT env, code dormant

Round-18 option 2 implemented (safe since 35e05fd fixed side-stream
ordering): DSV41_ENGRAM_DEFER=1 (default off, docker/patch/engram_defer.py,
commits ea871aa/b2c8ad0/dc548ef). ONE persistent worker per rank predicts
the next chunk (bit-exact v3 rule), CPU-hashes (cpu-hash numpy mirror),
gathers all tables via v2 preadv into double-buffered pinned slots, H2Ds
on a side stream (wait_stream BEFORE the with-block), and stage()
consumes with ONE DtoD per table at replay - zero gather work on the
critical path; ANY anomaly disarms to the sync v2 path with one line
(bounded 2s join, queried events, 4-step warm bit-verify on live data).

Boot-2 finding (fixed dc548ef): adaptive-verification micro-steps call
the post-propose hook with MALFORMED snapshots (sum(qsl[1:]) !=
num_tokens) - enqueueing them churned the generation counter and
zeroed the hit rate SILENTLY (census only printed on hits). Now: enqueue
validates qsl; census prints on attempt cadence; seen-gen guard.

Live (boot 3/3): ACTIVE warm-verified x4, defer-hit 65.6-100% (typical
~88) both ranks, late=0 always, worker 4.6-7.7 ms/pred vs ~72 ms step,
zero disabled markers. The team restored the prior setting because the
expected end-to-end improvement did not materialize. This shifted the
investigation to scheduling, small idle intervals and kernel launch.

## Round 25 - 2026-09-21: arbitration trace (trace3) - DEVICE-BOUND verdict

A later trace attributed most of the remaining time to device work.
The largest coherent host delay came from an off-thread prefetch worker.
The profile also revealed overhead from tracing on the CPU launch path.
The team retained the existing configuration.

## Round 26 - 2026-09-21: PF-G8 prefill gate REPAIR + re-run - PASS; fold+loader staged dormant

- Root cause of the 2026-09-20 FAIL (20/20 mismatch): the eb78a8b G8 remap
  set `gl_b_stride_k = 0`, believing load_b_gl fully addresses global B. It
  is WINDOW-RELATIVE; the stock window base advances one k-tile per
  iteration (cb2/exl3_gemm_inner.cuh L168). Zeroed stride ⇒ shapes 2/3
  re-read k-tile 0 per window, shape 4 pinned at base+0 for all 144
  k-blocks. The earlier numpy reference was derived from the same wrong
  model - it validated the harness against itself. Fix (9f71b6e): G8
  k-stride = TILEBLOCKS_K * 8 * 16 * bits.
- Phase A (CPU): proof_prefill_bitexact.py - stock reference asserted
  against cb2 source lines, full tile-walk sim on real shapes
  gate/up [320,144,32] + down [144,320,32], shapes 2/3/4: 921,600
  predicated B loads, 0 mismatches, 100% coverage.
- Phase B (GPU window, serves stopped both ranks): check 20/20 BIT-EXACT;
  bench reps 5: at veto m∈{128,256,512} worst -0.1% (g8 slower), best
  +7.7% (gate/up m=128 shape3 g8 faster); layer estimate +0.3%/-0.0%/+0.2%
  - PASS on all three criteria (PREFILL-GATE-RESULT-2026-09-21.log).
- Phase C staged dormant (no rebuild this session): quantize fold
  DSV41_PACK_PF_G8=1 (tools/quantize_experts_exl3.py _pfg8_fold, both fast
  and LDLQ pack paths, roundtrip-verified in the recipe image) + loader
  re-index docker/patch/pfg8_loader_reindex.py (DSV41_LOAD_PF_G8=1, TP
  narrow-dim swap; 9 groups/rank gate/up, 72 k-tiles/rank down - both
  whole). REBUILD-PLAN.md: measured 16.4 min/shard (mul1 build), ~5.5-6 h
  both ranks parallel, 358.1 GB new pack vs 608-652 GB free (archive
  2.0bpw-mul1 first). Serving kernels G8-aware + image rebuild remain the
  gating work for the next dispatch.
- Rider staged: DSV41_ENGRAM_FADVISE_CAP (dormant, unset = exact legacy
  per-row fadvise; set = coalesce to one fadvise per contiguous page run,
  capped) in the Engram prefetch implementation. The functional checks passed.
- Serve restored on boot-k3c-pf-gv2.sh: smoke '17 * 19 = ? Step by step,
  then answer.' → 323, env levers PREFETCH=1 CENSUS=1 GATHER_V2=1 live,
  gv2 self-check bit-exact, MemAvail 25/27 GiB post-smoke.

## Round 28 - 2026-09-22 endgame: G8 lane ABORTED at the GPU bit-exact gate

- Rebuild finished clean both ranks (Exited 0, 20/20 shards each, 46,080
  trellis tensors, zero error lines). Pack assembled on head: 48/48,
  334 GB, index 188,245 tensors; layout verified 46080/46080 folded shapes
  (18,320,256)/(40,144,256) via shard-header scan.
- Staged pfg8_bitexact_gate.py was WRONG for the shipped image on three
  counts: (1) pybind exl3_gemm/gemv signatures differ (C-out + A_had +
  force_num_sms); (2) pf_g8_set drives only the DEVICE constants - host
  TORCH_CHECKs and LinearEXL3.K read env-cached pfg8::env_value(), so the
  A/B must be two processes (ref env-unset vs g8 DSV41_LOAD_PF_G8=1);
  (3) m>144 silently routed to reconstruct_hgemm (AUTO_RECONSTRUCT_
  THRESHOLD=144) - the staged script would have compared gemm-vs-hgemm.
  Rewritten (two-process, real serving entry make_linear_exl3.forward,
  determinism control 16/16 SAME) - kept in results/2026-09-21-pfg8/.
- GATE VERDICT (4 independent runs): exl3_gemm ALL PASS (both shapes,
  m∈{64,128,256,512}); exl3_gemv gate_up ALL PASS; exl3_gemv DOWN
  NON-DETERMINISTIC MISMATCH m∈{1,2,4} (m=4 failed 4/4 runs; m=1,2 failed
  2/4) - same inputs, different outputs ⇒ race/edge in the ported QTIP
  small-m reader at NT=144 (gate_up NT=320 is exact; suspect the DEC5
  8-tile pack-group addressing at non-warp-multiple NT). p2b_fused_moe
  harness leg crashed with CUDA illegal memory access (stock-flag ref run)
  ⇒ decode fused path UNPROVEN in-image. ANY mismatch = ABORT per mandate.
- Abort executed: worker push killed (~8%), rebuild containers removed,
  rollback pack verified 48/48 both ranks, serve restored via
  boot-k3c-pf-gv2.sh (canonical-e12 + 2.0bpw-mcg + all four levers), health
  green, smoke 323, MemAvail 25/27 GiB post-smoke.
- The interrupted trial did not qualify the new pack or the combined settings.

## Round 29 - 2026-09-22 endgame2 (G8-repair + resume)

- R28's "NT=144 nondeterministic gemv race" was a GATE HARNESS ARTIFACT, not
  a kernel defect. v2 passed mcg=None → host cb=0 → K=2 QTIP gemv ineligible
  → m≤8 points silently ran the AUTOTUNED regular GEMM, whose candidate
  timing on real B differs between stock and G8 layouts → different split-k
  order → sub-ULP nondeterministic diffs (autotune key MAX(size_m,2) explains
  the m=1/m=2 coupling). p2b crash = wrong-length scale tables (gu/uu/dv need
  hidden=5120, got 2304) + 1-entry pointer tables with ids=[0,1] → OOB.
  CPU ownership-map proof: results/2026-09-22-endgame2/ownership_map_g8.py -
  G8 branch addressing exact for BOTH shapes and BOTH readers (no race
  possible). Fixes: results/2026-09-21-pfg8/pfg8_bitexact_gate.py v3 (mcg
  marker + shared EXLLAMAV3_TUNE_CACHE + correct p2b tables + NaN-aware eq).
- GATE: 24/24 PASS ×2 consecutive (canonical-g8 image unchanged). The G8
  kernel port is proven bit-exact including down m=1,2,4 and p2b_fused_moe.
- G8 BOOT lane dead at the floor: loader phase-2 dest alloc fix landed
  (2bddbc3, 06670cf) but worker worker OOM-killed ×3 during weight load
  (anon ~45.5GB; G8 load path balloons host memory on the worker rank).
  Kernels fine; loader needs a memory-lean G8 load. New dispatch required.
- lm_head fallback BLOCKED in-image: checkpoint key lm_head.weight does not
  route to language_model.lm_head.weight (ValueError at load). Import-path
  fixes landed (ba0675d: vllm.models.* + direct flashinfer.mm_mxfp8;
  install() now True in-image). Needs key-routing fix + REAL-image test -
  its tests used a fake vllm package.
- Serve restored: boot-k3c-pf-gv2.sh, health green, smoke 323,
  correctness 8/8 (--full incl recall_64k), quality probes 3/3.
  No candidate reached the end of the test.
- Ops notes: worker pack push must use parallel streams (single-stream TCP
  collapses to 22MB/s at 11ms RTT; 4 streams ≈ 400MB/s); snapshot-dir
  symlink copies must use RELATIVE links (absolute /home paths break inside
  the container's /cache/huggingface mount).

## Round 30. Historical MXFP8 head trial
- Key routing FIXED (two stacked bugs): (1) the model root is the VL wrapper
  DeepseekV41ForCausalLM (vl_model.py); its suffix rule renames via rsplit
  (prefix preserved), so staged lm_head.weight → lm_language_model.lm_head
  .weight (garbage) and lm_head.weight_scale matched no rule (\.scale$ wants
  a dot) → bare-key ValueError at the wrapper root. Fix: install() adds
  REGEX rules (run before suffixes) ^lm_head\.weight$→head.weight and
  ^lm_head\.weight_scale$→language_model.lm_head.weight_scale to both
  mapper makers; inert for stock packs (791ef2b). (2) head_dtype is a
  PROPERTY always returning the model dtype - the "is not None" disarm
  always tripped; disarm now only on genuine override (1a9def4).
- REAL-image integration test now exists: results/2026-09-22-lmhead/
  integration_test.py (CPU-only docker run, canonical-e12): real mapper ×
  both real pack indexes + real AutoWeightsLoader; 15/15 PASS. It caught
  bug (1)'s weight-key corruption that code-reading missed. Lesson: mapper
  behavior must be tested against rsplit semantics, never assumed.
- Boot 2 (boot 1 = bug 2): both ranks 'lm_head mxfp8 enabled (b12x,
  (64640, 5120))', smoke 323, correctness 7/7 quick, live argmax-flip
  ≈1–2%/step (3/12 greedy completions identical; offline bound 4.5%).
- The first measurement reverted. The following trials revisited this setting.

## Round 31 - 2026-09-22 g8final: root cause of the G8 boot OOM found + fixed (load phase)
- Wrapper-in-loop diag (the layer every prior diag skipped): diag_v4 CPU
  (real VL mapper.apply + sorted feed + real shard fns + G8 consume) -
  REFUTES the prime hypothesis: per-step new anon storage 0 on all legs,
  sharded views CONTIGUOUS in both stock and G8; the tracer's "2 tensors per
  key" are both file-backed mmap views (mapper rename = second view on the
  same storage, reclaimable). Feed exonerated on CPU.
- diag_v5 FULL GPU topology (worker, 40 layers / 184,320 keys, real CUDA
  dests + H2D + pwaf): the balloon is the CONSUME phase with CUDA dests -
  each dest.copy_ H2D pins the pageable mmap source pages until tensor free;
  the wrapper retains the whole sorted mapped list → pins accumulate: stock
  peaks 17.9 GiB anon + 9.6 swap (survives), G8 39.3 + 14.0 (dies at 59.4
  in the real boot). Site: vl_model.py DeepseekV41ForCausalLM.load_weights
  `mapped = sorted(...)` retained; AutoWeightsLoader itself is fully
  streaming (verified).
- FIX (de51315): docker/patch/g8_stream_feed.py - env-gated
  DSV41_LOAD_PF_G8, drain-in-place generator (identical order, each slot
  None'd as yielded). diag_v6 A/B: G8 consume anon peak 39.3 → 1.9 GiB
  FLAT, swap 14.0 → 0.6, MemAvail flat 51.9 GiB. Stock path untouched
  (marker absent without env, verified on e12 + g8 images).

## Round 32 - 2026-09-22 g8final: G8 LANE CLOSED; stock restored
- boot-g8-6 (fix live, both ranks 'g8 stream feed installed'): THE LOAD-
  PHASE OOM IS GONE - both ranks loaded 48/48 shards for the first time
  (previously killed ×3 at 45.5 GiB anon mid-load). ~7-8 min AFTER load
  completion, during post-load engine init (no log line between 48/48 and
  engine teardown), worker TP0 died with NO traceback (head avail 0.6 GiB
  at death) - a SECOND, distinct host balloon in the real-engine post-load
  path (pwaf was measured lean at 2.2 GiB single-process in diag_v5; the
  residual is under NCCL/EngineCore/cudagraph, not reachable within boot
  budget). Per the one-fix-iteration rule: G8 LANE CLOSED with the
  evidence chain complete.
- Ops: watcher v2's abort on rss+swap TOTAL was wrong (counts ~79 GiB/rank
  reclaimable pack mmap pages - a normal stock load too); it killed
  boot-g8-5 at 43 GiB, not an OOM. watcher v3 (anon-only smaps_rollup)
  can't read root-owned container procs; MemAvail floors are the usable
  signal. Boot budget 5/5 used.
- The team restored the stock configuration and kept the diagnostic record.
  results/2026-09-22-g8final/VERDICT.md.

## Round 33. Repeat the MXFP8 head trial

- A larger sample reversed the earlier decision. The campaign retained
  the new head and recorded the following historical checks.
  prefill 8k 240.1 / 32k 589.6, MemAvail post-32k 21.6/23.2 GiB.
- G8 post-load site CLOSED with evidence (no boot spent): saved boot-g8-6
  log has no worker-side stack (died with container); watcher v3 anon
  unreadable (root procs); source-read of all DSV41-reachable post-load
  allocs (pwaf .contiguous() no-ops, ngram .cpu().tolist() small) finds
  no named ≥30GiB alloc with an env/flag mitigation - blocker is host
  memory physics under the real engine (NCCL/EngineCore/cudagraph);
  fix = vLLM-build-level = out of scope per stop rule.
- The results refer to the older pack and image.

## Round 34 - 2026-09-24 review campaign: 4 levers promoted, canonical-e13, serve UP
- Promoted to defaults (rows above; af90bbb): `DSV41_ENGRAM_WILLNEED=1`,
  `DSV41_STREAM_FEED=1`, `DSV41_WOA_PREPACK=1`, `DSV41_DSPARK_SPARSE_MARKOV=1`.
  The IMAGE default is `canonical-e13` (review-e13, sha256:c81762335a12,
  tagged on both nodes), which carries the woa-prepack o_proj stage.
- Rejected, still off: `DSV41_MHC_DECODE_SPLITS=40` (C1 quick quality FAIL,
  every C A/A hazard sample above both B boots), `DSV41_P2B_SRC_SORT` (cold
  −0.37/+1.41/+0.83%, under the 3% gate), `DSV41_DENSE_DG_SMALLM` (deep_gemm
  slower on every shape), dual-rail NCCL (small-message latency +9.5-30%).
  `DSV41_ENGRAM_GATHER_V2_MAX_ROWS` was not run and not needed.
- Kept: lm_head mxfp8 (s12 quality A/B vs the stock bf16 head: ΔNLL −0.00045,
  GSM8K 94/94).
- The final comparison also measured prefill.
  - micro pass 1 novel 8k 184.2 → 838.0, 32k 231.1 → 811.5; warm 8k 211.9 → 716.3, 32k 430.0 → 761.1
  - quick quality PASS
  - Evidence: `results/2026-09-24-review/campaign/s13-promote-final/final.json`
- Prefetch v3 c=2 self-disable (IndexError in `_prefetch_worker`, disabled
  after 3 errors per rank on the aged R33 serve): fixed in 2ebb78d, and it
  held through C2-STRESS in s3, s5-s8 and s13. Full account and numbers:
  results/RESULTS.md round 34.

## Round 35 - 2026-09-25 k3: full Viterbi re-encode of the routed experts RUNNING (pack lever, not promoted)
- `tools/requant_full.py` re-encodes all 40 expert shards (46,080 tensors) from the MXFP4 source.
  Encoder: exllamav3 1.5.1 Viterbi + refit_scales (H = I). Format: 2.0bpw MCG K=2. Resumable across both
  Sparks: head claims ascending, worker claims descending over ssh. Target revision
  `2.0bpw-mcg-viterbi-lmhead-mxfp8`.
- Unit 00003 (1152 tensors) against the served 2.0bpw-mcg shard:
  - relerr 0.26156 vs 0.37754, MSE ratio 0.480; every tensor at 0.691-0.694x of stock.
  - safetensors header byte-identical; non-expert tensors and `.mcg` markers byte-equal.
  - tile_chunk 4608 bitwise equal to 256.
  - Evidence: `results/2026-09-25-kernels/requant/`.
- Format note for kernel work: refit makes `svh` a real per-column scale (0.925-1.072, stock is exactly
  ±1), and `suh` moves slightly. p2b (`had_hf_r_128_inner(sv)`), coop (`scale_h4(svh)`) and exllamav3
  reconstruct already multiply by the fp16 values. Do not add a kernel shortcut that assumes |svh| == 1.
- Serve pin unchanged. The pack goes to an ARMS step-6 ABAB after assembly: smoke 323, correctness --full,
  quality quick+full. Any speed effect comes through acceptance only.

## Round 35 - 2026-09-26/27 k3 serve campaign: kernel bundle + TOPK=1024 promoted, canonical-e14, Viterbi pack rejected, serve UP
- Plan `results/2026-09-25-kernels/ARMS-r3.txt`; evidence `results/2026-09-26-serve-r3/`; full account in
  results/RESULTS.md round 35. Every counted boot: gpu_guard 0 FOREIGN, disarm_scan rc 0, honest cells, quick
  quality PASS except the Viterbi boots (golden hazard) and the A-1 A/A control rep1 (aa hazard, no lever armed).
- Promoted to defaults (rows above; 5da6f21): the round-3 kernel bundle as one unit (`DSV41_P2B_COOP=2`,
  `DSV41_DENSE_GEMV=1`, `DSV41_MHC_DET_SPLITS=16`, `DSV41_ENGRAM_NATIVE_STAGE=1`, `DSV41_ENGRAM_EARLY_HASH=1`,
  `DSV41_ATTN_T2R_DEDUP=1`, `DSV41_SWA_META_FUSED=1`, `DSV41_MOE_PREP_FUSED=1`, `DSV41_CANDIDATE_MASK_BOUNDED=1`,
  `DSV41_INDEXER_WP_GEMV=1`) and `DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024`. The IMAGE default is `canonical-e14`
  (review-e14, sha256:3a002b55c9bc, tagged on both nodes), which carries the coop/dataflow p2b build.
- The follow-up settings lacked matched acceptance. The Viterbi pack
  exceeded the same-pack golden hazard threshold. The later pack
  comparison below changed the evaluation method.
- Other historical checks included prefill and paired quality.
  - prefill within noise (pp_novel 8k/32k 819.2/813.0 → 821.4/806.3)
  - final-1 quality full PASS (NLL 0.242247, GSM8K 94/100, thinking 39/40, MMLU 199/228, needle 9/9)
  - Evidence: `results/2026-09-26-serve-r3/round35-headline.json`
- Serve left UP on final-1 (canonical-e14, round-35 defaults, `AUDIT=strict ./run.sh` from the kernels-r3 worktree,
  started 2026-09-27T02:35:28Z).

## Round 36 - 2026-09-27 Viterbi pack adopted (protocol owner's decision), serve UP
- Default pack `SNAPSHOT_SHA=2.0bpw-mcg-viterbi-lmhead-mxfp8` (row above; 8f94827). It goes to the Hub as a new
  revision in the Publish stage. `2.0bpw-mcg-lmhead-mxfp8` and `2.0bpw-mcg` stay documented as previous revisions.
- Protocol amendment (ARMS.md step 6, "Pack changes"; aac194a). The golden-hazard gate compares greedy text with
  goldens recorded on the same pack, so it gates kernel/numerics levers only. A pack change is judged on paired NLL,
  paired task scores and A/A self-consistency, and the baseline plus goldens are re-recorded on the new pack.
  Decision record: `results/2026-09-27-viterbi-adopt/decision-viterbi-addendum.json` (P4 numbers).
- New quality baseline (V-1, no --baseline): `results/2026-09-27-viterbi-adopt/quality-baseline/{quick,full}.json`.
  quick NLL 0.138564, A/A 0.0122. full NLL 0.139323, A/A 0.00968, GSM8K 97/100, thinking 39/40, MMLU 205/228. The
  09-24 baseline stays the reference for `2.0bpw-mcg-lmhead-mxfp8`.
- V-1 and V-2 booted the new defaults with no overrides (AUDIT=strict), full ARMS-r3 procedure, every gate clean.
  V-2 quick + full PASS against the new baseline: golden 0.01104 / 0.01128 against limits 0.0244 / 0.01936; GSM8K
  96/100; MMLU 202/228.
- The earlier sampled and forced-length panels used different protocols.
- Serve left UP on V-2 (canonical-e14, round-36 defaults, `AUDIT=strict ./run.sh` from the kernels-r3 worktree,
  started 2026-09-27T06:55:34Z).

## 1017 release - 2026-10-18 boot D1: 2.7bpw-mcg-hq on e15-kbits, KV 3.875 GiB
- Rounds 1-36 above measured the Sept 2.0 bpw pack on the Sept model; their evidence is in the Sept recipe repo
  (https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark @ 3de9146). This round is the first 1017 serve measurement.
- Pins: source `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170`, served name
  `deepseek-ai/DeepSeek-V4.1-Flash-1017`, pack `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3` @ `2.7bpw-mcg-hq` (2.70 bpw
  routed mean, mixed K 2/3/4), image `dsv41-flash-exl3-sm121:e15-kbits` (sha256:7e2cec199bed). Default
  `KV_CACHE_MEMORY` 4831838208 → 4160749568 (3.875 GiB); the other serve defaults are unchanged (round-34/35 levers on).
- Boot D1 (2026-10-18 18:23Z, 2 nodes, `SKIP_DOWNLOAD=1 AUDIT=strict KV_CACHE_MEMORY=4160749568 ./run.sh`): rc 0,
  audit ok head + worker, 40 per-rank `routed experts K_gu/K_d` lines matching the allocation, smokes 323 / Red,
  warmup ok. Boot ~11 min (load 508 s head / 305 s worker). Model memory 97.73 GiB/rank; KV 1,108,848 tokens
  (1.06x of one 1M request).
- MemAvailable (head / worker): min during boot 4.6 / 5.4 GiB, after smoke 4.3 / 5.9 GiB; normal serving incl. the
  128k needle >= 3.8 GiB; min under all D1 tests 3.17 GiB (head, ~10 s, quality_eval nll prompt_logprobs on the
  head). The memory watchdog never tripped.
- Historical prefill on the 1017 pack
  - prefill pp_novel 4k / 16k / 64k 795 / 755 / 733 tok/s; pp_warm 707 / 689 / 688
- Quality: `quality_eval --full` PASS; `results/2026-10-18-1017/quality-baseline/full.json` is the 1017 baseline.
  nll 0.1445 (repeat delta 0.0018), decode median |dlogprob| 0.00069, tools 22/22 exact + 8/8 no-call, needle 9/9
  (8k/32k/128k x 3 depths), selfcons 5/12 identical, c2 pass, vision pass, GSM8K 97/100, GSM8K thinking 39/40,
  MMLU 208/228 (91.2%). The Sept pack's numbers are on a different model and are not a paired comparison.
- Release boot r1 (`results/2026-10-18-1017/boot-r1/`): quick baseline PASS (`quality-baseline/quick.json`).
  The separate soak included one arithmetic error. Long-context checks belonged to the 1017 model.
- Evidence: `results/2026-10-18-1017/boot-d1/` (command, boot, head/worker logs, bench_decode, micro, e2e + sampled prose,
  quality, MemAvailable after smoke); allocation and encode: `results/2026-10-18-1017/allocation/`,
  `results/2026-10-18-1017/encode/`.

## perf2 kv-pack - 2026-10-19: 4-session defaults, packed KV groups

- Defaults: `MAX_NUM_SEQS` 2 -> 4 (guard >4), `MAX_MODEL_LEN` 1048576 -> 500000, `DSV41_KV_PACKED_GROUPS=1`
  (vLLM PR #60996 on e15's planner), `DSV41_SWA_META_BATCHED=1`, `DSV41_INDEXER_EXPANDED_TABLE_LAZY=1`,
  `--mm-processor-cache-gb 1`,
  `--prefix-cache-retention-interval 4096`, the 0.32rc1 ragged-indexer guard (required). KV pool unchanged
  (4160749568). Promoted boot: `results/2026-10-19-1017-c4/boot.sh`.
- Occupancy row (CPU, e15 planner + KVCacheManager, recipe page pins; perf2/memory and perf2/kv-pack): packed groups
  50 / 46,080 B per block (image: 18 / 138,240). At 500,000: 1,471,832 tokens (2.94x) at B=8192, 1,793,682 (3.59x)
  at 4096 (image: 964,308 / 1,099,590). Four sessions growing to 500,000 tokens at once, zero preemptions: 3.82 GiB
  (8192) / 3.59 (4096); four full 524,288-token sessions: 3.99 / 3.75 GiB, hence the 500,000 window at B=8192
  (B=4096 allows 4 x 524,288).
- Memory not in the KV pool (estimate from the e15 builder code, `perf2/kv-pack/builder_mem.txt`): packing adds 28
  SWA metadata builders (B x 1037 B each: 8.1 MiB at 8192) and 2 ratio-2 indexer builders. Builders per rank at
  500,000 / 8192: 513 MiB image's groups, 985 MiB packed, 374 MiB packed with the lazy indexer table (147 MiB image's
  groups + lazy); at 4096: 256 / 492 / 187 MiB.
- GPU (`results/2026-10-19-1017-perf2/`): strict audit ok and `GPU KV cache size: 1,471,832 tokens` (2.94x) on boots I1-I4.
  The shorter concurrent checks below do not establish 1214 full-window residency.
- Full stack (boot FINAL, plain defaults, `results/2026-10-19-1017-perf2/FINAL/`): the 4-session resident soak (4 x ~447K tokens,
  0 preemptions, KV usage peak 0.876) and needles at 256K and 500K (3/3 each).
