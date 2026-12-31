#!/usr/bin/env bash
# Run deterministic coding, 64k recall and tool quality checks.
# If all checks pass, measure sampled prose with thinking on at the same endpoint.
# Usage: benches/e2e.sh [--runs 1]
set -euo pipefail
cd "$(dirname "$0")/.."

exec python3 benches/e2e.py --with-sampled-prose "$@"
