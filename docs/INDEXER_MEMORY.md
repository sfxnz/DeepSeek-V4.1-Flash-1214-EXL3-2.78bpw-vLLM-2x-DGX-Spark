# Sparse indexer prefill memory

The e23 launcher applies the packed-key size correction and the logits lifetime change together. The first gives each layer enough FP8 key and scale storage for the compressed rows the planner can pack. A shared workspace already holds the full budget for ratio-one layers. The second releases a chunk's score matrix after its last top-k consumer, before allocating the next one.

## Single-GPU allocation check

This test used synthetic FP8 keys on one GB10 with a 500,000-token context limit, four requests, 64-position pages, a 256 MiB logits budget and the corrected gather capacity in every arm. The installed sparse indexer ran first and last. The middle arm inserted only `del logits` after the last top-k merge. Each cell is the median of six synchronized observations of peak allocated bytes above the live allocation immediately before that call, in MiB. R1 and R2 denote the compression ratio. Selection publishes candidate blocks and masking consumes them.

| Input | Control | Release | Control again |
| --- | ---: | ---: | ---: |
| R2 PAIR | 488.000 | 244.000 | 488.000 |
| R2 QUAD | 244.250 | 244.250 | 244.250 |
| R2 SPLIT | 512.000 | 256.000 | 512.000 |
| R1 PAIR select | 488.000 | 277.869 | 488.000 |
| R1 PAIR mask | 488.000 | 251.622 | 488.000 |
| R1 SPLIT select | 520.000 | 295.498 | 520.000 |
| R1 SPLIT mask | 520.000 | 267.987 | 520.000 |
| R1 FULL select | 504.000 | 295.465 | 504.000 |
| R1 FULL mask | 504.000 | 267.979 | 504.000 |

The largest median fell by **224.502 MiB**. The single-chunk R2 control stayed flat. The previous score tensor was still live at 33 subsequent allocations in each control and at zero in the middle arm. Reserved memory did not fall. This is an operator measurement. It does not establish a larger safe serving budget, end-to-end quality, throughput or latency.

Each arm checked 5,626 query rows, 27 gathers and 42 scoring calls across six shapes. FP8 keys and scales matched byte for byte. All 2,244,095,301 visible pre-mask FP32 scores matched the analytical reference. Every row matched its independently constructed top-512 and candidate sets where applicable. Set comparison permits different ordering within ties. All 42 one-bit negative controls per arm were detected. No undersized gather was executed.

## Source and startup checks

The launcher requires the pinned vLLM version, workspace formula, indexer constructor and complete prefill loop. It verifies both rewritten files before reporting activation. Run the host checks with no CUDA imports.

    python3 -B tests/test_indexer_packed_gather.py
    python3 -B tests/test_indexer_logits_lifetime.py

Set `VLLM_ROOT` to the extracted, unmodified e23 `vllm` package directory to include the full operator hash check. The sparse indexer file after the SM120 and ragged-decode rewrites has SHA-256 `6230cdec43f5bca1c44619fba0045e41e0cc5f723331c38434718445c38dc05c`. The tested one-line change yields `7b27e67ff98c6efc892b45c2ac4105f73cf8f0629bc655240c139010d23005ed`. The allocation run summary has SHA-256 `ea1374cdc4daed5457e62719d507587fe8245ddb55d0a2d25b241cc7fea939bf`.
