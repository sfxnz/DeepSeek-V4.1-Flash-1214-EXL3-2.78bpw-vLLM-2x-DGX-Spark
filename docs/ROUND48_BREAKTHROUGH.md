# Round 48 Blackwell sm_121a Breakthrough Receipts

Hardware: 2x NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 24 MiB L2, 225-245 GB/s empirical LPDDR5X BW SOL, 191 TFLOPS BF16 / 382 TFLOPS FP8, 2,184-2,190 MHz managed clock lock, 200GbE ConnectX-7 RoCE)
Image: `dsv41-flash-exl3-sm121:e23-1214`
Model pack: `sfxnz/DeepSeek-V4.1-Flash-1214-EXL3` @ `72eafca558ce82ae241ee81e9937a64e843ce26c` (`2.780 bpw` per-expert mixed-K MCG EXL3)
Date: 2026-12-21

## Measured Performance (All 6 Core Metrics)

| Metric | Stock `e23-1214` Baseline | Round 48 Breakthrough Stack | Delta |
|---|---:|---:|---:|
| C1 Canonical Prose (`:8000`, 5-run median / peak) | `49.28 tok/s` (`56.9 ms/step`) | **`58.61` median / `61.95` peak tok/s** (`43.93-45.20 ms` p50, `39.02 ms` fastest steps) | **`+18.9%` / `+25.7%`** |
| C1 Prose Long / Code / Structured | `41.63 / 67.19 / 122.22 tok/s` | **`48.67 / 75.95 / 132.43 tok/s`** | **`+16.9% / +13.0% / +8.4%`** |
| C4 Code / C4 Structured | `135.60 / 288.71 tok/s` | **`162.43 / 295.49 tok/s`** | **`+19.8% / +2.3%`** |
| Cold Prefill 4K (`pp_novel`, `:8001`) | `2,711.1 tok/s` | **`2,951.2 tok/s`** (`1.38 s`) | **`+8.9%`** |
| Cold Prefill 16K (`pp_novel`, `:8001`) | `3,721.0 tok/s` | **`4,398.4 tok/s`** (`3.70 s`) | **`+18.2%`** |
| Cold Prefill 64K (`pp_novel`, `:8001`) | `4,272.8 tok/s` | **`4,999.5 tok/s`** (`13.05-13.10 s`) | **`+17.0%`** |
| Cold Prefill 128K (`pp_novel`, `:8001`) | N/A | **`4,960.8 tok/s`** (`26.38 s`, `130,842` tok) | flat to 128K |
| 64K Decode (`tg` at 64K context) | `51.4 tok/s` | **`58.7 tok/s`** | **`+14.2%`** |
| Cold Startup (full warmup incl. vision) | `100.1 s` (`95.5 s` ready) | **`50.70 - 54.82 s`** | **`-46.9%`** |
| Short Prompt TTFT (`:8000` gateway) | `138 - 170 ms` (prose) | **`172.5 ms` median (`168.9 ms` min)** | parity |
| Packed KV Pool (`4x500K` capacity) | `6.0 GiB` | **`3.50-3.75 GiB` (`81,556-87,381` pages >= `79,393` needed for 4x500K)**, `swap=0` | **`-2.5 GiB` UMA** |

## Qualification Gates

- **`tests/quality_eval.py --quick` (`:8000` gateway, `3.50 GiB` packed KV, `B6144`):**
  - `PASS` (`156.0 s`): `nll = 0.147926` (`ppl = 1.1594`, `+0.00206` vs BF16-EXL3 reference `0.145864`), `decode_median_dlp = 0.00187`, `tools = 24/24` JSON valid + `24/24` exact args + `8/8` no-call, `needle = 6/6`, `selfcons = 7/12` (`aa_hazard = 0.00891`), `c2 = PASS` (`['323', '252']`), `vision = PASS` (`Red`).
- **`tests/gateway_proof.py` (`:8000` gateway):**
  - `70/70` live functional checks `PASS` across 73 requests (chat, vision, OCR, border, tools, boundary; the sole `gateway/witness` mismatch is the static pre-warmup audit-head log check).
- **4-Concurrent 65K Needle & Residency (`:8001`, `3.50 GiB` packed KV):**
  - `4/4` exact retrieval across `190,564` total prompt tokens (`4 x 47,641`), `4,705.0 tok/s` aggregate prefill, `peak_running = 4`, `peak_kv_usage_perc = 15.61%`, `preemptions = 0`, `swap = 0`.
- **CPU Unit Tests:**
  - `kit/render.py --check --strict` PASS and full CPU `unittest` suite PASS.
