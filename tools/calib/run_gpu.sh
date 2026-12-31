#!/bin/bash
# Run a command from tools/calib inside the dsv41-quant151 image on THIS host's GPU, serialized by the
# campaign GPU lock. Use on worker (head's GPU is reserved).  Usage:
#   tools/calib/run_gpu.sh <name-suffix> python3 tools/calib/cli.py nll ...
# Set CALIB_MOUNT_HOME=1 only with trusted code and images. The entire home is writable.
# Monitor host memory, driver residency and swap externally. The container limit alone is insufficient.
# Env: CALIB_MEM (default 110g), CALIB_IMAGE (default dsv41-quant151), CALIB_LOCK (shared host lock).
set -euo pipefail
NAME="dsv41-1214-calib-$1"; shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCK="${CALIB_LOCK:-/tmp/inference-hillclimb.lock}"
IMAGE="${CALIB_IMAGE:-dsv41-quant151}"
mount_home="$(python3 -IBS - <<'PY_HOME'
import os
from pathlib import Path

def calibration_home():
    import pwd

    if os.environ.get("CALIB_MOUNT_HOME") != "1":
        raise SystemExit("This tool mounts your entire home directory read-write. "
                         "Set CALIB_MOUNT_HOME=1 only for a trusted image and command.")
    uid = os.geteuid()
    home = Path.home()
    if (uid == 0 or uid != os.getuid() or home == Path("/") or not home.is_absolute()
            or home != Path(pwd.getpwuid(uid).pw_dir) or home.resolve(strict=True) != home
            or not home.is_dir() or home.stat().st_uid != uid or ":" in str(home)
            or not str(home).isprintable()):
        raise SystemExit("Refusing an unsafe home directory mount.")
    return home

print(calibration_home())
PY_HOME
)"
mkdir -p "$(dirname "$LOCK")"
exec flock -- "$LOCK" docker run --rm --init --name "$NAME" --gpus all \
  --stop-signal=SIGTERM --stop-timeout=-1 --oom-score-adj 500 \
  --memory "${CALIB_MEM:-110g}" --memory-swap "${CALIB_MEM:-110g}" \
  --network none --ipc host --ulimit memlock=-1 --user "$(id -u):$(id -g)" -e "HOME=$mount_home" \
  -v "$mount_home:$mount_home" -w "$HERE" \
  -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e "TILELANG_CACHE_DIR=$mount_home/projects/data/dsv41-1214/calib-harness/tilelang-cache" \
  --entrypoint "$1" "$IMAGE" "${@:2}"
