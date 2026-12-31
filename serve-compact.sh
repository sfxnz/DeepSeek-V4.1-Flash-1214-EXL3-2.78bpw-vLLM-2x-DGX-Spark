#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Experimental compact profile for the 1214 EXL3 pack on two DGX Sparks.
# Use the normal launcher for a custom configuration. See docs/compact.md.
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
  echo "Run serve-compact.sh directly to keep its settings local." >&2
  return 2
fi
set -euo pipefail

# Reuse the ordinary launcher for image, memory, KV, rank and readiness checks.
# Leave network topology, cache location, context and concurrency to serve.sh.
profile=(
  AUTO_BUILD_IMAGE=0
  SKIP_DOWNLOAD=1
  API_GATEWAY=1
  API_LOCAL_ONLY=1
  LANGUAGE_MODEL_ONLY=0
  WARMUP=1
  AUDIT=strict
  DSV41_UMA_SOFT_GIB=4
  DSV41_UMA_POOL_PACING=1
  DSV41_POST_LOAD_PINNED_TRIM=1
  DSV41_ROPE_RUNTIME=1
  DSV41_VISION_STREAM_BLOCKS=1
  DSV41_PRIORITY_GRAPHS=1
  DSV41_GRAPH_CONCURRENCY=1,4
  MAX_NUM_BATCHED_TOKENS=2048
  DSV41_SCHED_FAIR_PREFILL=1
  DSV41_PREFILL_EMPTY_CACHE_TOKENS=0
  DSV41_MOE_PREFILL_FUSE_SHARED=0
  DSV41_MOE_PREFILL_BF16_OUT=0
  DSV41_MOE_RMIX_FIXED=1
  DSV41_MOE_PREFILL_GU128=0
  DSV41_MOE_RMIX_FP16_DN=0
  DSV41_ASYM_EMBED=1
  DSV41_ENGRAM_CG_OVERLAP=0
  DSV41_ENGRAM_DECODE_DIRECT=1
  DSV41_ENGRAM_PREFETCH=0
  DSV41_DSPARK_RESIDENT=59286523b0e021a02b00ae12312881bd:0206200604055cc425ba60411d240008:84d000e7603a40040409008008381440
  DSV41_DSPARK_DEFER_VOCAB=1
  DSV41_TRANSIENT_LM_UNPACK=1
  DSV41_DSPARK_AUX_ONLY=1
  DSV41_COMPACT_UMA=1
)

if [[ $# == 1 && ${1:-} == --settings ]]; then
  printf '%s\n' "${profile[@]}"
  exit 0
fi
if (( $# )); then
  echo "Run ./serve-compact.sh [--settings]" >&2
  exit 2
fi
for setting in "${profile[@]}"; do
  name=${setting%%=*}
  # Let run.sh validate a caller's tiered capture list against its scheduler.
  if [[ $name == DSV41_GRAPH_CONCURRENCY && -n ${!name:-} ]]; then
    continue
  fi
  if [[ -n ${!name:-} && ${!name} != "${setting#*=}" ]]; then
    printf 'Conflicting %s. Unset it or use serve.sh for custom settings.\n' "$name" >&2
    exit 2
  fi
  export "$setting"
done
unset CDPATH
cd -- "$(dirname -- "$0")"
exec ./serve.sh
