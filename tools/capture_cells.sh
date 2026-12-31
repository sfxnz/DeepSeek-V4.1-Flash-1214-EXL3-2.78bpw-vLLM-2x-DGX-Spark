#!/usr/bin/env bash
# Capture a full baseline/experiment record against the live serve.
# Usage: tools/capture_cells.sh <label>
# Run prefill, correctness, end-to-end quality and sampled prose in series.
# Any failed quality check stops the capture before decode measurements.
set -euo pipefail
if [[ -z "${WORKER_HOST:-}" || "$WORKER_HOST" == -* || "$WORKER_HOST" =~ [[:space:][:cntrl:]] ]]; then
  echo "Set WORKER_HOST to one worker SSH destination." >&2
  exit 1
fi
cd "$(dirname "$0")/.."

label="${1:?usage: capture_cells.sh <label>}"
[[ $# == 1 ]] || { echo "usage: capture_cells.sh <label>" >&2; exit 2; }
out="results/${label}"
mkdir -p "$out"

echo "== one-token prefill ==" | tee "$out/00-micro.log"
benches/micro.sh 2>&1 | tee -a "$out/00-micro.log"

echo "== correctness (full) ==" | tee "$out/01-correctness.log"
tests/correctness.sh --full 2>&1 | tee -a "$out/01-correctness.log"

echo "== end-to-end quality only ==" | tee "$out/02-e2e.log"
python3 benches/e2e.py 2>&1 | tee -a "$out/02-e2e.log"

echo "== sampled prose, thinking on ==" | tee "$out/02-sampled-prose.log"
python3 tools/measure_sampled_prose.py 2>&1 | tee -a "$out/02-sampled-prose.log"

echo "== decode reference ==" | tee "$out/03-decode.log"
python3 bench_decode.py --phase prose --concurrency 1 --temperature 0.8 2>&1 | tee -a "$out/03-decode.log"

# A lever that turned itself off (boot or runtime) invalidates the capture.
if ! tools/disarm_scan.sh 2>&1 | tee "$out/04-disarm.log"; then
  echo "WARNING: disarm lines above; this capture is INVALID for an A/B" >&2
fi

echo "captured $out"
