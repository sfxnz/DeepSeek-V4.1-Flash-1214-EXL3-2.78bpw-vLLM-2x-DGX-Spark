# Paired 1214 prose quality gate

`tools/prose_gate.py` measures the prefill path against a BF16 compute reference
on the [40 fixed prose passages](../tests/quality/README.md). It tests the actual
token scores returned by the running model. It requires no top-k approximation.

## What counts as a pass

Use the same reference file for every candidate. Fix the repeat count in
advance (default two), preserve failures and include all repeats in the
decision. Do not re-score selected passages, retry until a pass, change the
corpus or fit the quantization to these scores. A candidate passes the prose
gate if **either** condition holds across the entire set of repeats.

| Metric | Required result |
|---|---|
| Passage perplexity | The largest absolute difference between served and reference perplexity across every passage and repeat is **below 0.05**. |
| Token-weighted NLL | In every repeat, the served mean minus the reference mean is **at most +0.002 nats per token**. |

Perplexity for one passage is the exponential of that passage's mean negative
log probability. The pooled perplexity and maximum signed increase are also
reported for diagnosis. For NLL, the denominator is the number of scored
tokens across the corpus. Neither rule drops an outlier or averages repeats.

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

```bash
python3 tools/prose_gate.py serve --url http://127.0.0.1:8001 --repeats 2 \
  --reference "$RESULTS/reference.json" --out "$RESULTS/candidate.json"

python3 tools/prose_gate.py compare --reference "$RESULTS/reference.json" \
  --served "$RESULTS/candidate.json"
```

`serve` and `compare` use the Python standard library. They return 0 for a
pass, 1 for a measured failure and 2 for invalid input. A measured failure
still saves the complete candidate results. Choose a fresh output file for
each run. The comparator checks the reference byte digest, harness file
digests, model, scoring offset and every passage's ordered token digest and
count. It recomputes the verdict from the recorded scores. Save the launch
configuration, pack revision and image digest with each measurement. The
public model name alone cannot authenticate the weights in a server.

This corpus may have appeared in pretraining. Its relative scores describe
these particular passages. The gate says nothing about KL, speculative
decode correctness, exact long-context retrieval, visual inputs, chat, tools
or stability under load. Test those separately.
