# Reproduce a small TP2 validation run

Use this procedure to test the API, image layout and draft loader on two GB10s.
It uses a small KV pool so a bad launch is easier to diagnose. It does not
establish full-context capacity, cold startup or throughput.

## Before starting

Use the [pinned model, image, gateway and network setup](../README.md#quick-start)
on both nodes. Check that both GPUs are idle, both managed clock services
are active and no other benchmark owns the pair. Monitor available memory,
anonymous memory, CUDA process residency, CPU usage and swap-out on both
nodes throughout the test. Stop submitting work on pressure and drain with
`./stop.sh`. Keep the memory watchdog, EarlyOOM and clock services in place.

The following invocation assumes the pinned snapshot is present locally.
If a host import used a `main` directory, verify its revision and tensor
index before setting `SNAPSHOT_SHA` to that local alias.

## Launch

Keep `share=0` for the control. Set `share=1` before the launch for the
experimental [text prefill scheduler](../README.md#sharing-long-text-prefills).
Check this value in the same shell. Leave all other settings unchanged between
launches. The 384 MiB pool is a test configuration. It does not guarantee room
for eight arbitrary requests, or for eight clients using the whole 65,536-token
window.

In one shell on the head, keep the lock until both servers have stopped.
Omit the lock commands when an outer runner already owns it.

```bash
exec 9>/tmp/inference-hillclimb.lock
flock 9
mask=59eaf77fb7e5aff7ff9fee9efdbae9fd:4e5fb0360605fcd565baeac1df2c0c8a:85d080e761bb600c0c390080083bfe42
API_LOCAL_ONLY=1 API_GATEWAY=1 PORT=8000 VLLM_PORT=8001 \
AUTO_BUILD_IMAGE=0 SKIP_DOWNLOAD=1 DROP_HOST_CACHES=0 WARMUP=0 \
DSV41_PATCH_STRICT=1 AUDIT=strict DSV41_SCHED_FAIR_PREFILL="${share:-0}" \
MAX_MODEL_LEN=65536 MAX_NUM_SEQS=16 MAX_NUM_BATCHED_TOKENS=2048 \
KV_CACHE_MEMORY=402653184 DSV41_KV_PREALLOC_BYTES=0 MM_PROCESSOR_CACHE_GB=0 \
DSV41_UMA_POOL_PACING=1 DSV41_POST_LOAD_PINNED_TRIM=1 DSV41_ROPE_RUNTIME=1 \
DSV41_API_INPROC=1 DSV41_HEAD_INPROC=1 DSV41_STARTUP_ZYGOTE=0 \
DSV41_ASYM_EMBED=1 DSV41_STARTUP_TP_GUARD=1 \
DSV41_PRIORITY_GRAPHS=1 DSV41_GRAPH_CONCURRENCY=1,4,8,16 \
DSV41_DSPARK_PER_BATCH_DRAFT=1 NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3,5-8:2,9-16:1 \
DSV41_DSPARK_RESIDENT="$mask" DSV41_DSPARK_DEFER_VOCAB=1 DSV41_DSPARK_BLOCK2=0 \
DSV41_VISION_FULL_SWA=0 DSV41_VISION_STREAM_BLOCKS=1 DSV41_VISION_NO_PAD=1 \
DSV41_ENGRAM_DECODE_DIRECT=1 DSV41_ENGRAM_PREFETCH=0 \
DSV41_MOE_PREFILL_BF16_OUT=0 DSV41_MOE_PREFILL_FP8=1 DSV41_PREFILL_EMPTY_CACHE_TOKENS=0 \
./run.sh
```

The 16 scheduler slots match the largest measured concurrency in this
experiment. The launcher accepts other widths. Graph capture controls
which shapes get a fast path.

This frozen 1214 mask came from twelve calibration waves across four
concurrency tiers, before the gateway exercises. It retains 96, 64 and
48 experts in the three draft layers. Both ranks must log 1,248 input
tensors and 1,654,456,320 saved payload bytes each. The [selector and
validation procedure](DSPARK_RESIDENCY.md) explain how to derive another
mask. Omitted proposals can cost more time than reduced memory traffic saves.

`DSV41_ASYM_EMBED=1` transfers 630.625 MiB of the input table from the head
to the worker. Check the worker separately. Its memory use increases even
though the two ranks use the same KV pool size. The API thread and both
model threads should report the same head PID. The gateway runs separately.

## Exercise and shut down

Use a fresh server with no unrelated clients. Check cancellation before
the [gateway and image suites](GATEWAY_PROOF.md). Run the log follower
from that guide in a separate terminal. Keep the control shell open.

```bash
python3 tests/check_api_cancel.py --port 8001
python3 tests/check_api_cancel.py --port 8001 --gateway-port 8000
python3 tests/gateway_proof.py --live --suite gateway --head-log .run-state/gateway-proof.log
python3 tests/gateway_proof.py --live --suite vision --head-log .run-state/gateway-proof.log
```

### Eight independent contexts

Use a fresh engine for each wave, with the same lock and memory checks as
above. For this experiment use the direct listener. Keep other clients,
including the API test suite, off both listeners. Start with 12,288 prompt
tokens per client. This short output budget tests simultaneous input
residency. It does not test a full 512-token reply budget.

```bash
python3 benches/residency.py --run --port 8001 --concurrency 8 \
  --prompt-tokens 12288 --output-tokens 64
```

Repeat a control, candidate and return control with the same prompt and
output sizes. Confirm `fair prefill armed` at startup and `fair prefill engaged`
in the head log during a sharing wave. The first confirms installation. Only
the second establishes a reduced per-request chunk. Read the active and
waiting counts, preemptions, occupancy, committed lower bounds and exact
retrieval together. Keep the requested output allowance fixed. The scheduler
uses it when estimating remaining cache demand. A delayed eighth arrival or
a different allowance can change which requests fit.

### Decode across four widths

For separate performance measurements, use a fresh, quiet launch and send
natural-stop requests. Choose a new output file for each launch. The direct
listener bypasses gateway overhead.

```bash
python3 bench_decode.py --url http://127.0.0.1:8001/v1/chat/completions \
  --metrics-url http://127.0.0.1:8001/metrics --phase prose_long \
  --distinct --max-tokens 200 --runs 6 --concurrency 1 4 8 16 \
  --jsonl "decode-$(date -u +%Y%m%dT%H%M%SZ).jsonl"
```

Discard runs with contention or swap-out. Check the observed number of
running requests, prompt reuse, output flags and actual token counts in
each cell. Measure gateway behavior and long-document prefill separately.
Repeat the same three-launch comparison before claiming a benefit.

## Shutdown

Check every result, wait for outstanding requests to complete, then stop
the pair in the control shell.

```bash
./stop.sh && { flock -u 9 && exec 9>&-; }
```

Keep the lock if teardown reports an error. Inspect the rank logs and wait
for cleanup before any new work. A full benchmark also needs independent
[prose scores](PROSE_GATE.md), representative long requests, exact retrieval
and uninterrupted zero-swap trials on quiet hosts.
