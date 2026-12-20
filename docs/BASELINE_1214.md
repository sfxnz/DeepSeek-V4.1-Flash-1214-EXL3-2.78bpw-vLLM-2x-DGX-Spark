# Historical 1214 decode receipts

Recorded on 2026-12-15 with two GB10 ranks, the e23-1214 image, the 2.780 bpw EXL3 pack, DSpark and the online MXFP8 head. The measurements predate the current patches. They cover three runs per cell and do not qualify a new default.

## How to read the results

- `bench_decode.py` used a 200-token budget, thinking off, greedy sampling and `ignore_eos`. Each C4 wave sent the same prompt to all four streams. The natural prose probe stopped at 80 tokens, so 60% of the measured prose budget followed natural EOS. All other natural probes reached their budget.
- Decode is the median per-stream rate after the first token. The historical aggregate divides total completion tokens minus one per stream by wave wall time minus median TTFT. Compare only with the same method. For new measurements use `--distinct` and the full wall time.
- `tools/measure_lail_prose.py` instead ran temperature 0.2 at 512 tokens and used all completion tokens over post-TTFT time. Its one-stream rate appears in both rate columns. The first-token-excluded median was 42.65 tok/s.
- TTFT comes from the same prompt and run as each row. The separate 80.1 ms short-prompt probe and the AIPerf 512-token SLO sweep used different workloads. The C1 structured peak was 122.84 tok/s. Its median was 122.22 tok/s.

| Phase | C | Per stream (tok/s) | Adjusted aggregate (tok/s) | TTFT median (s) | Tokens per round | Estimated ms per round |
|---|---:|---:|---:|---:|---:|---:|
| prose | 1 | 49.28 | 49.27 | 0.170 | 2.806 | 56.9 |
| structured | 1 | 122.22 | 122.19 | 0.184 | 8.739 | 71.5 |
| lail_prose | 1 | 42.74 | 42.74 | 0.258 | 2.212 | n/a |
| prose_long | 1 | 41.63 | 41.63 | 0.230 | 2.174 | 52.6 |
| code | 1 | 67.19 | 67.18 | 0.205 | 4.146 | 61.7 |
| prose | 4 | 28.52 | 100.41 | 0.239 | 2.620 | 90.4 |
| structured | 4 | 72.00 | 288.71 | 0.369 | 6.000 | 83.3 |
| prose_long | 4 | 24.34 | 92.80 | 0.254 | 2.213 | 91.7 |
| code | 4 | 37.75 | 135.60 | 0.252 | 3.931 | 104.1 |

## Source log fingerprints

The summary fields above come from the archived run logs. SHA-256 identifies each original file. The logs stay outside the recipe.

- `decode_r2_lmhead_fixed.log`  `b710bfebd1e456732d43cfe6475dabd761ec953693fadd86adf4465126a22379`
- `lail_r2_lmhead_fixed.log`  `c234a7a85c5c1dbae4e4b915bc2b313abb77e67a0346d9c1c438d75402e5921e`


## Campaign variants

These exploratory runs used different memory budgets, scheduler settings and prompt mixes. Some campaigns suspended a host memory watchdog. Their figures are historical diagnostics. Keep host safeguards enabled for new measurements.

| Run | Conditions | Result and limitation |
|---|---|---|
| c23 | 4 GiB, 4096 chunks, 16 scheduler slots, gateway, uniform draft | C8 and C16 ran eager. The planner reported 1,851,529 tokens. |
| c27 | 3 GiB, tiered drafts, 16 slots, graph targets through C16 | Adjusted repeated-prompt prose reached 52.10 / 121.43 / 151.54 / 194.98 tok/s at C1 / C4 / C8 / C16. |
| c31 | 5 GiB, gateway off, five repeats | C4 adjusted prose reached 102.48 tok/s. |
| c36 | 6 GiB, 4096 chunks, gateway off, graphs 1 and 2 | Readiness took about 91 s. The 2,777,314-token planner count excludes vision headroom. |
| c42 and c43 | 6 GiB, 4096 chunks, four slots, gateway off | C4 adjusted prose reached 91.11 and 92.86 tok/s. Higher client counts queued. |
| c44 | 6 GiB, BF16 KV | Estimated KL 0.018084 and NLL difference +0.002707. BF16 roughly halved the planner count. |
| c45 and c46 | 5 GiB, 4096 chunks, gateway, no image workload | Cold 4K / 16K / 64K prefill reached 2,765 / 4,006 / 4,439 tok/s. Five-run adjusted C1 / C4 prose medians were 52.10 / 94.78 tok/s. |

The source campaign notes remain in the parent branch's README history. For a fresh comparison, record natural EOS, gateway status, memory pressure and peak simultaneous requests on the same run.
