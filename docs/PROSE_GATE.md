# Paired 1214 prose quality gate

`tools/prose_gate.py` measures the prefill path against a BF16 compute reference
on the [40 fixed prose passages](../tests/quality/README.md). It tests the actual
token scores returned by the running model. It requires no top-k approximation.

## What counts as a pass

Use the same reference file for every candidate. Fix the repeat count in
advance (default two), preserve failures and include all repeats in the
decision. Do not re-score selected passages, retry until a pass, change the
corpus or fit the quantization to these scores. A candidate must meet the
**token-weighted NLL limit in every repeat**. A small perplexity difference
cannot override this requirement.

| Metric | Interpretation |
|---|---|
| Token-weighted NLL | In every repeat, the served mean minus the reference mean is **at most +0.002 nats per token**. |
| Passage perplexity | The report also checks whether every absolute passage difference is below 0.05. This diagnostic identifies individual outliers. |

Perplexity for one passage is the exponential of that passage's mean negative
log probability. The pooled perplexity and maximum signed increase are also
reported for diagnosis. For NLL, the denominator is the number of scored
tokens across the corpus. The comparison keeps all passages and all repeats.

With token scores, `versus_first_repeat` compares each later pass with the
first at identical positions. It reports the number of changed values and
the mean and maximum absolute change in log probability. Equal mean NLL
can hide changes that cancel. Zero observed changes applies only to those
scored positions and passes. It does not imply general determinism.

The 1214 tokenizer supplies the IDs without special tokens. One BOS token
(ID 0) is prepended. Target positions start at 17, after BOS and the first
16 text tokens. This gives 19,812 scored positions. The ordered token arrays
are pinned because nine legacy length annotations differ from this tokenizer.

## Build the reference once

Use the [official MIT-licensed 1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe).
`python3 tools/download_official.py` fetches the pinned revision. Set
`SOURCE` to that snapshot directory, preserving the Hugging Face blob links.
The source occupies about 475.25 GiB. The following CPU check verifies the
configuration, index, tokenizer, Engram helper, license, corpus and the
ordered names, sizes and LFS object IDs of all 48 shards.

```bash
python3 tools/prose_gate.py check --source "$SOURCE"
```

By default, the checker trusts the local LFS blob names. Add `--rehash` to
`check` and `reference` to read and verify all 510 GB of payloads, including
when using a copy without the original blob links.

Run `reference` as a separate, offline, single-GPU job before starting the
server. Run from the recipe root inside a trusted Linux CUDA container with
PyTorch (the original run used 2.13.0+cu130), NumPy, SymPy and Transformers.
Mount the snapshot and its blobs read-only. Give the output directory
`RESULTS` write access. Pass the immutable container digest
(`sha256:<64 hex digits>`) as `IMAGE_ID`. The caller supplies that provenance.

On the Sparks, serialize the entire job with the same host lock as serving
(`flock /tmp/inference-hillclimb.lock`). Launch with `--oom-score-adj 500`.
Verify the managed clock lock before and after, monitor concurrent CPU load,
GPU driver residency, anonymous RAM and swap-out on the host, and discard a
run affected by contention. Allow space for two CPU staging buffers as well
as the CUDA layer and workspace. The largest streamed non-table layer is
about 7.04 GiB. The checker reports memory at synchronized stages and stops
at a stage boundary under pressure. Preserve stderr with the host trace.

```bash
HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 tools/prose_gate.py reference --source "$SOURCE" --image-id "$IMAGE_ID" \
    --out "$RESULTS/reference.json" 2>"$RESULTS/reference.log"
```

The [calibration harness](../tools/calib/native.py) streams layers and gathers
Engram rows from disk. It dequantizes the released MXFP4 and MXFP8 weights
and disables activation and KV fake quantization. It uses BF16 activations,
live routing and index choices, FP32 logits and normalization, with TF32 and
reduced-precision BF16 reductions disabled. The original training weights
cannot be recovered from this checkpoint. This is a reproducible BF16
compute comparison using the recipe's implementation of the source model.

## Score a served candidate and replay offline

Use the direct vLLM endpoint in the monitored server job. Keep other
benchmarks idle. The server must expose the recipe's default served model
name. Each request sends the reference IDs to `/v1/completions` with
`prompt_logprobs=0` and `return_token_ids=true`. The client checks the echoed
IDs and reads every actual-token log probability by its ID.
Set `PACK_REV` to the served pack's immutable 40-digit Git revision.
Use the full serving container digest for `SERVE_IMAGE`. Set `CLOCK_MHZ`
to the measured machine's verified clock lock. The caller supplies these pins.
The public model name alone cannot authenticate a running server.

```bash
python3 tools/prose_gate.py serve --url http://127.0.0.1:8001 --repeats 2 \
  --pack-revision "$PACK_REV" --image-id "$SERVE_IMAGE" --clock-lock-mhz "$CLOCK_MHZ" \
  --reference "$RESULTS/reference.json" --out "$RESULTS/candidate.json"

python3 tools/prose_gate.py compare --reference "$RESULTS/reference.json" \
  --served "$RESULTS/candidate.json"
```

`serve` and `compare` use the Python standard library. They return 0 for a
pass, 1 for a measured failure and 2 for invalid input. A measured failure
still saves the complete candidate results. Choose a fresh output file for
each run. The comparator checks the reference byte digest, harness file
digests, model, scoring offset and every passage's ordered token digest and
count. New receipts include the actual-token scores in position order.
The comparator recomputes each passage mean before it gives a verdict.
Save the launch configuration and both hosts' memory and clock traces
with each measurement. Discard captures that caused swap-out.

## Isolate changes in serving

Run the same `serve` command on the unchanged control and on the candidate.
Use a different output file for each capture. Both `serve` commands judge
quality against the original source. Exit code 1 preserves the scores for
analysis even when the pack already exceeds the source limit.

```bash
python3 tools/prose_gate.py compare-control --reference "$RESULTS/reference.json" \
  --control "$RESULTS/control.json" --served "$RESULTS/candidate.json"
```

This offline comparison measures only the change from the serving control.
The two captures must share the same source reference, pack revision,
image, endpoint, clock lock, scoring protocol and repeat count. The receipts
store a digest of the endpoint URL. The command rejects a reused capture,
missing token scores and older receipts without these pins. Each repeat
must stay within +0.002 nats per token of the matching control repeat.
Compare against both controls when the candidate runs between two controls.
Each paired result includes `token_drift` at matched positions. Use two
separate launches with the same settings to test restart repeatability.

The `pass` field and exit code of `compare-control` apply to serving drift.
The separate `candidate_vs_source_pass` field reports the source gate.
A serving comparison cannot certify source quality.

This corpus may have appeared in pretraining. Its relative scores describe
these particular passages. The gate says nothing about KL, speculative
decode correctness, exact long-context retrieval, visual inputs, chat, tools
or stability under load. Test those separately.
