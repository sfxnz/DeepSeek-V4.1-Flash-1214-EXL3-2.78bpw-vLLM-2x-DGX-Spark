# Historical 1214 decode receipts

The 2026-12-15 campaign used two GB10 ranks, the e23-1214 image, the 2.780 bpw EXL3 pack, DSpark and the online MXFP8 head. The measurements predate the current patches. They cover three runs per cell and do not qualify a new default.

## Sampled prose evidence

[Sparkline run 0my1qry287mk](../evidence/0my1qry287mk.json) records a separate sampled prose workload with thinking enabled, EOS allowed and a 256-token output budget per client. All four levels used the full output budget. The run requested temperature 0.8. Its receipt omits the effective temperature. A later render check with `deepseek-recipe` 0.2.0 and thinking enabled returned 1.0 for that request setting.

Use a fresh run with both temperatures recorded to compare serving changes. Check [paired source NLL](PROSE_GATE.md) and simultaneous long-context residency separately.

## Earlier protocols

- `bench_decode.py` used a 200-token budget, thinking off, greedy sampling and `ignore_eos`. Each C4 wave sent the same prompt to all four streams. The natural prose probe stopped at 80 tokens, so 60% of the measured prose budget followed natural EOS. All other natural probes reached their budget.
- The historical aggregate divided total completion tokens minus one per stream by wave wall time minus median TTFT. For new measurements use `--distinct` and the full wall time.
- `tools/measure_lail_prose.py` requested temperature 0.2 at 512 tokens and counted all completion tokens over post-TTFT time. Neither early protocol qualifies for sampled, thinking-on prose comparisons.
- The 80.1 ms short-prompt probe and the AIPerf 512-token SLO sweep used different workloads.

## Source log fingerprints

SHA-256 identifies each archived log from the earlier protocols. The logs stay outside the recipe.

- `decode_r2_lmhead_fixed.log`  `b710bfebd1e456732d43cfe6475dabd761ec953693fadd86adf4465126a22379`
- `lail_r2_lmhead_fixed.log`  `c234a7a85c5c1dbae4e4b915bc2b313abb77e67a0346d9c1c438d75402e5921e`


## Campaign variants

These exploratory runs used different memory budgets, scheduler settings and prompt mixes. Some campaigns suspended a host memory watchdog. Their figures are historical diagnostics. Keep host safeguards enabled for new measurements.

| Run | Conditions | Result and limitation |
|---|---|---|
| c23 | 4 GiB, 4096 chunks, 16 scheduler slots, gateway, uniform draft | C8 and C16 ran eager. The planner reported 1,851,529 tokens. |
| c27 | 3 GiB, tiered drafts, 16 slots, graph targets through C16 | C1, C4, C8 and C16 used repeated prompts. |
| c31 | 5 GiB, gateway off, five repeats | C4 prose used the earlier adjusted aggregate. |
| c36 | 6 GiB, 4096 chunks, gateway off, graphs 1 and 2 | Readiness took about 91 s. The 2,777,314-token planner count excludes vision headroom. |
| c42 and c43 | 6 GiB, 4096 chunks, four slots, gateway off | Client counts above four queued. |
| c44 | 6 GiB, BF16 KV | Estimated KL 0.018084 and NLL difference +0.002707. BF16 roughly halved the planner count. |
| c45 and c46 | 5 GiB, 4096 chunks, gateway, no image workload | Cold 4K / 16K / 64K prefill reached 2,765 / 4,006 / 4,439 tok/s. |

The source campaign notes remain in the parent branch's README history. For a fresh comparison, record natural EOS, gateway status, memory pressure and peak simultaneous requests on the same run.
