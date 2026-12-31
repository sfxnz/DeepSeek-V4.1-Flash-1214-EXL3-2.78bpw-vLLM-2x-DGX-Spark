# Compact profile for two DGX Sparks

This experimental option combines fixed-order FP32 MoE reduction with a smaller draft and allocator layout.
The draft keeps 47, 35 and 30 experts across its three layers. The target pack stays unchanged.
This can affect proposal acceptance, output and latency. Repeat the [quality gate](PROSE_GATE.md)
before deployment. Both launchers default to a 4 GiB reserve with mapped Engram replay off.

The preset requires `DSV41_MOE_PREFILL_GU128=0` and `DSV41_MOE_RMIX_FP16_DN=0`.
This keeps 64-row tiles and the default down projection. Fixed reduction order
alone cannot preserve outputs when other stages round values differently.
Verify `gu128=0`, `fixed=1` and `fp16_dn=0` on both ranks.
Setting `DSV41_COMPACT_UMA=1` directly selects the allocator configuration.
Use `./serve-compact.sh` for the complete preset.

## Check before launch

Use an idle GB10 pair with [the normal prerequisites](../README.md#prerequisites).
Export `WORKER_HOST` on the head. Check `IFACE` on both nodes. The head discovers `HEAD_IP` unless you set it. Prepare all three dependencies before choosing this profile.

* Both hosts need the same [1214 EXL3 snapshot](https://huggingface.co/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3/tree/72eafca558ce82ae241ee81e9937a64e843ce26c).
* Both hosts need the exact local image `dsv41-flash-exl3-sm121:e23-1214`.
  Its image ID is `sha256:484fd1cf7bd7c22b3acfe6f661e17cd03c2bc8996c95aebb870323bfa167c2ae`.
  The launcher checks that ID on each host. A matching tag alone is insufficient.
  The compact kernels require SM121 and PyTorch `2.13.0+cu130`.
* The head needs the pinned `deepseek-recipe` 0.2.0 wheel or its verified installation.
  Follow [the setup instructions](../README.md#quick-start). This profile skips downloads,
  image builds and automatic image transfer.

Keep the repository patch tree intact. Leave `DSV41_IMAGE_ID` unset.
Run these commands on the head to inspect the preset and check local arguments.

```bash
./serve-compact.sh --settings
VALIDATE_ONLY=1 ./serve-compact.sh
```

The first command prints only the preset values. The second checks the launch plan offline.
The actual launch still checks images, patches, model layout and available memory on both hosts.
Watch both hosts for low available memory and swap during startup and requests.
The 4 GiB reserve is a safety margin. It cannot guarantee a workload will fit.

## Launch and stop

```bash
./serve-compact.sh
```

The wrapper delegates to `serve.sh`.
The engine and gateway each check health, model identity and process ownership.
The initial readiness message precedes strict warmup, the patch audit and the drain checks.
Wait for the launch command to return success before sending requests.
The gateway listens on loopback at port 8000 by default. Run the usual
[chat and vision checks](../README.md#verify-and-stop) before admitting traffic.

A compile-history hit still runs all configured numerical checks on both ranks.
Preserve the normal caches. A process restart alone cannot establish storage-cold latency.
For a release, verify a clean checkout, the exact image and model, and separate first-use
and warm starts. Keep evidence for the storage reads, warmup, strict audit and both hosts.

To return to the ordinary settings, stop from the same checkout with `./stop.sh`.
Wait for the graceful drain to complete. If it times out, keep admissions closed,
check the remaining requests and retry the normal stop after they finish.
Use `./serve.sh` for the next ordinary launch. The wrapper never changes your shell.

## Context, concurrency and other overrides

The shared cache defaults to 3.5 GiB per rank. Four scheduler slots each request
a window of up to 500,000 tokens including template, images and replies.
Fair prefill shares scheduled rows across concurrent requests.
The KV preflight checks whether one request can fit. Verify simultaneous residency
with four independent full windows, correct replies and zero preemptions before relying on it.

* Set `MAX_MODEL_LEN` in tokens, `MAX_NUM_SEQS` in requests and `KV_CACHE_MEMORY` in bytes.
  Adjust the pool for your actual lengths and host memory.
* The default priority graph list is `1,4`. Targets above the slot count drop out.
  Other shapes keep compatible existing dispatch buckets or run eagerly per step.
  The scheduler still uses the requested slot count. A fully eager plan is incompatible
  with the compact allocator profile.
* Set `DSV41_GRAPH_CONCURRENCY` and `NUM_SPECULATIVE_TOKENS_PER_BATCH` together
  for additional target graphs. The e23 EXL3 path leaves verify widths over 32 rows
  out of capture. Check the resulting plan before increasing concurrency.

```bash
VALIDATE_ONLY=1 MAX_NUM_SEQS=16 MAX_MODEL_LEN=65536 \
  NUM_SPECULATIVE_TOKENS_PER_BATCH=1-2:5,3-4:3,5-8:2,9-16:1 \
  DSV41_GRAPH_CONCURRENCY=1-4,8,16 ./serve-compact.sh
```

Network topology, ports and cache locations retain their usual environment variables.
Apart from the graph list, an explicit conflict with a value printed by `--settings`
stops the wrapper. Use `serve.sh` for a different combination. Repeat validation after changes.
