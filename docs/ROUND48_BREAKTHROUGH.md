# Round 48 Blackwell sm_121a Breakthrough Receipts

Hardware: 2x NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 225-245 GB/s empirical LPDDR5X BW SOL, 191 TFLOPS BF16 / 382 TFLOPS FP8, 2,184-2,190 MHz managed clock lock, 200GbE ConnectX-7 RoCE)
Image: `dsv41-flash-exl3-sm121:e23-1214`
Model pack: `sfxnz/DeepSeek-V4.1-Flash-1214-EXL3` @ `72eafca558ce82ae241ee81e9937a64e843ce26c` (`2.780 bpw` per-expert mixed-K MCG EXL3)
Date: 2026-12-21

## Historical measurements

See [Sparkline run 0my1qry287mk](../evidence/0my1qry287mk.json) for sampled prose with thinking enabled. The request specified temperature 0.8. The server did not report its effective temperature. The run measured 39.6 tokens per second at one stream and 73.1 aggregate at four. These numbers refer to this earlier build.

| Metric | Stock `e23-1214` Baseline | Round 48 Breakthrough Stack | Delta |
|---|---:|---:|---:|
| Cold Prefill 4K (`pp_novel`, `:8001`) | `2,711.1 tok/s` | **`2,951.2 tok/s`** (`1.38 s`) | **`+8.9%`** |
| Cold Prefill 16K (`pp_novel`, `:8001`) | `3,721.0 tok/s` | **`4,398.4 tok/s`** (`3.70 s`) | **`+18.2%`** |
| Cold Prefill 64K (`pp_novel`, `:8001`) | `4,272.8 tok/s` | **`4,999.5 tok/s`** (`13.05-13.10 s`) | **`+17.0%`** |
| Cold Prefill 128K (`pp_novel`, `:8001`) | N/A | **`4,960.8 tok/s`** (`26.38 s`, `130,842` tok) | flat to 128K |
| Cold Startup (full warmup incl. vision) | `100.1 s` (`95.5 s` ready) | **`50.70 - 54.82 s`** | **`-46.9%`** |

## Historical checks

The 3.50 GiB pool contains 81,555 pages, including one reserved page. The 3.75 GiB pool contains 87,381. A planner estimate depends on the scheduler, batch size and window. Neither page count proves four simultaneous full windows.

The original quick check used a reconstructed pack baseline. Its +0.00206 delta misses the current +0.002 threshold. Use the [source gate](PROSE_GATE.md) to qualify a new launch.

- **`tests/quality_eval.py --quick` (`:8000` gateway, `3.50 GiB` packed KV, `B6144`):**
  - Original verdict at 156.0 s: `nll = 0.147926` (`ppl = 1.1594`, `+0.00206` vs BF16-EXL3 reference `0.145864`), `decode_median_dlp = 0.00187`, `tools = 24/24` JSON valid + `24/24` exact args + `8/8` no-call, `needle = 6/6`, `selfcons = 7/12` (`aa_hazard = 0.00891`), `c2 = PASS` (`['323', '252']`), `vision = PASS` (`Red`).
- **`tests/gateway_proof.py` (`:8000` gateway):**
  - The gateway suite passed 70 of 71 checks across 73 chat requests. The live vision witness failed. These logs contain no results for the separate boundary OCR suite.
- **Four-client retrieval (`:8001`, `3.50 GiB` packed KV):**
  - `4/4` exact retrieval across `190,564` total prompt tokens (`4 x 47,641`), `4,705.0 tok/s` aggregate prefill, `peak_running = 4`, `peak_kv_usage_perc = 15.61%`, `preemptions = 0`, `swap = 0`.
- **CPU Unit Tests:**
  - `kit/render.py --check --strict` PASS and full CPU `unittest` suite PASS.
