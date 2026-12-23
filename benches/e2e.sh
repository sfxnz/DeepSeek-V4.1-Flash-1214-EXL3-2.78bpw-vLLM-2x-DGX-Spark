#!/usr/bin/env bash
# Real-workload e2e: coding-agent turn, 64k doc recall+summary, tool/JSON.
# Plus the frozen sampled prose (t=0.2) harness that published numbers use.
# Usage: benches/e2e.sh [--runs 1]
# e2e.py exits 1 when a phase fails its quality check; with set -e that
# skips the sampled prose run below on purpose (fast garbage is no cell).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 benches/e2e.py "$@"
echo
python3 tools/measure_sampled_prose.py
