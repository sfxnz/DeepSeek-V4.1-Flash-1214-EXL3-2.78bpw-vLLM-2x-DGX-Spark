#!/usr/bin/env bash
# Isolated one-token prefill at fixed contexts with fresh documents.
# For decode run python3 bench_decode.py --phase prose_long --distinct.
# Usage: benches/micro.sh [--contexts 512 4096 16384 65536] [--runs 2] ...
set -euo pipefail
cd "$(dirname "$0")/.."

exec python3 benches/micro.py "$@"
