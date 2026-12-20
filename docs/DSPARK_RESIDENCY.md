# Experimental DSpark expert residency

The default keeps all 128 experts in each of the three DSpark draft layers. When unified memory is tight, a calibrated subset can trade draft acceptance for capacity. This option changes the proposal model only. The target model, target routing, rejected-token handling, chat templates and vision model stay unchanged.

The full draft router still chooses three experts from all 128. An omitted route contributes zero. The remaining coefficients keep their original values. The pinned GEMV and stock DeepGEMM paths both skip negative expert IDs. The two ranks compare their selections before loading. Each retained expert must supply all three matrices and their scales. The loader allocates the selected slabs directly and the O_DIRECT reader can skip whole aligned gaps.

An expert costs 9,400,320 bytes per rank at TP2. The parameter savings equal `(384 - retained_experts) * 9400320` bytes per rank. This excludes the small route maps, allocator overhead, graph memory and other startup allocations. Check actual device residency, available memory and swap separately on each node. Shrinking DSpark cannot fix pressure earlier in target loading.

## Collect a calibration

Use the same speculation tiers and serving settings as the intended deployment. Reserve separate prompts for acceptance and quality evaluation. Include prose, code, multilingual, tool calls, structured responses and image requests, with distinct inputs at C1, C4, C8 and C16. Confidence and routed experts can depend on both domain and batch size.

From the recipe root, start calibration on idle nodes using the usual clock, memory and workload safeguards. Keep the lab lock through server shutdown.

```bash
exec 9>/tmp/inference-hillclimb.lock
flock 9
DSV41_DSPARK_ROUTE_AUDIT=1 DSV41_DSPARK_RESIDENT=0 ./run.sh
```

After a completed warmup request and after each drained wave, save the rank-zero aggregate under a distinct name. The example captures the warmup baseline.

```bash
docker exec dsv41-flash-exl3 cat /cache/jit/dsv41/dspark_route_rank0.json > baseline.json
```

Repeat the capture into files named `cal-01.json`, `cal-02.json` and so on, in chronological order. The JSON holds counts and squared gate weights, without prompts, tokens or per-request traces. The audit introduces synchronization. Keep it off for performance runs. The selector combines MXFP4 GEMV and stock DeepGEMM routes, including larger batches. It checks that all three layers report the same row and call counts for each path. Use fresh cumulative counters.

## Choose and check a subset

Each interval has equal influence. The selector averages event frequency and normalized squared routing weight within each layer. With `--save-gib` it reserves at least one expert per layer and assigns remaining slots in descending marginal score. Alternatively, use `--keep` with three comma-separated expert counts. Neither option changes concurrency limits.

```bash
mask=$(python3 tools/dspark_resident_mask.py --baseline baseline.json --save-gib 1.5 cal-*.json)
```

Freeze the mask before sending independent evaluation waves to the full-residency calibration server. Save their counters as `eval-01.json`, `eval-02.json` and so on. Use the last calibration snapshot as the baseline for the held-out replay.

```bash
calibration=(cal-*.json)
python3 tools/dspark_resident_mask.py --baseline "${calibration[-1]}" --evaluate "$mask" eval-*.json
```

The hit fractions quantify the original routes that a mask would retain. A miss can change other proposals within the same draft block through noncausal attention and sequential Markov sampling. Only a live run can establish the effect on acceptance and delivered throughput.

## Check the packed parameters

As a load-only diagnostic, compare the full-load reference and the compact candidate on each rank. Start with all experts selected as a control, then freeze the calibrated mask for both methods. Use the post-load packed weights. The scales use transposed strides, so preserve physical byte order within every expert. Hash the four slabs in each of three layers per rank independently with SHA-256.

For each reference slab, stream only the original selected expert indices in increasing order. For its compact counterpart stream all resident indices in physical order. Compare the same rank, layer, parameter, selected original indices, dtype, compact shape and strides. Require all 24 digests to match. A small pageable CPU buffer bounds the extra memory. Keep this diagnostic out of timing runs.

Separately exercise synthetic rows that use all retained experts, a mix and only missing experts. Check zero contribution for all missing routes and finite outputs throughout. M16 GEMV and M33 DeepGEMM use different activation precision. Comparing common rows tests numerical agreement across the fallback boundary. It cannot establish equivalence of the packed weights or the generated answers.

## Launch and verify

Drain active requests before stopping either run. Keep the same model, startup settings and workload for the comparison.

```bash
./stop.sh
DSV41_DSPARK_ROUTE_AUDIT=0 DSV41_DSPARK_RESIDENT="$mask" ./run.sh
```

The mask is three colon-separated 128-bit hexadecimal values. Bit i keeps expert i in that layer. Each rank must emit `dsv41: DSpark direct resident` with the same layer counts and saved bytes. Expect six source matrices per retained expert. Refit after any checkpoint change. Start the pair from the head with `ORCHESTRATE=auto`, `NNODES=2`, `TP=2` and `DSV41_PATCH_STRICT=1`. The head forwards one mask and verifies the worker patch tree before both ranks join the CPU mask agreement. The pinned integration requires plain TP2 with DSpark and the original DeepGEMM FP4 layout.

Check delivered decode rate and acceptance per concurrency, prefill, TTFT, sustainable KV capacity and startup against bracketed full-residency controls. Validate the numerical quality gate, long-context retrieval, chat, structured output, tool calls and vision. The unchanged verifier still checks actual proposals against the target. Different batch shapes can change floating-point execution and greedy tie breaks. Keep this option disabled if the measured tradeoff is unsuitable.

After draining the final run, shut down and release the lock.

```bash
./stop.sh
flock -u 9
exec 9>&-
```
