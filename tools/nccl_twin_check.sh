#!/usr/bin/env bash
# Two-node check of DSV41_NCCL_EAGER_TWIN on the serve's decode collective pattern.
# SERVE DOWN and both GPUs exclusive (no dsv41 serve, no requant, no foreign GPU process).
# Per arm and rep: rank 0 here, rank 1 on WORKER_HOST, each running tools/nccl_twin_check.py.
# Arms alternate inside each rep (ABAB); nvidia-smi pmon is saved before each run and
# clocks/power are sampled during it on both nodes.
#
# Usage: tools/nccl_twin_check.sh                        (keep twin, REPS=3, c=1 sizes)
#        ARMS="keep twin twin_so0" REPS=2 ROWS="--m 12 --md 10" tools/nccl_twin_check.sh   (c=2)
#        ARMS="keep keep_qos twin twin_qos" tools/nccl_twin_check.sh   (with the PM QoS arms)
#        ARMS="twin_qos twin_serve" ROWS="--m 32 --md 16" tools/nccl_twin_check.sh   (tiered C16)
#        CHECK=--device-check REPS=1 ARMS="keep twin" tools/nccl_twin_check.sh
#            (every pipelined step verified on the device; the phase-A1 correctness gate)
# Then:  python3 tools/nccl_twin_check.py compare $OUT
set -euo pipefail

# Standalone probe. Refuse to overlap a serving campaign or another probe.
exec 9>/tmp/inference-hillclimb.lock
flock -n 9 || { echo "refusing: GPU queue lock is held" >&2; exit 1; }

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-dsv41-flash-exl3-sm121:e23-1214}"
if [[ -z "${WORKER_HOST:-}" || "$WORKER_HOST" == -* || "$WORKER_HOST" =~ [[:space:][:cntrl:]] ]]; then
  echo "Set WORKER_HOST to one worker SSH destination." >&2
  exit 1
fi
IFACE="${IFACE:-enp1s0f1np1}"
if [[ -z "${HEAD_IP:-}" ]]; then
  HEAD_IP="$(ip -4 -o addr show "$IFACE" 2>/dev/null |
    awk '$3=="inet" && !seen++ {split($4, a, "/"); print a[1]}')" || HEAD_IP=""
  : "${HEAD_IP:?Set IFACE or HEAD_IP to select the head fabric IPv4 address}"
fi
PORT0="${NCCL_TWIN_PORT:-29661}"
REPS="${REPS:-3}"
ARMS="${ARMS:-$(python3 "$ROOT/tools/nccl_twin_check.py" arms)}"
ROWS="${ROWS:---m 6 --md 5}"
STEPS="${STEPS:-300}"
CHECK="${CHECK:-}"  # extra run options for both ranks, e.g. --device-check
OUT="${OUT:-$HOME/projects/data/dsv41-nccl-twin/$(date +%Y%m%d-%H%M)}"
TIMEOUT_S="${TIMEOUT_S:-420}"
RDIR=/tmp/dsv41-nccl-twin

# Fail closed if either host cannot return its container list.
local_names="$(docker ps --format '{{.Names}}')"
worker_names="$(ssh -o BatchMode=yes "$WORKER_HOST" "docker ps --format '{{.Names}}'")"
if grep -Eq '^(dsv41-flash-exl3|dsv41-quant|dsv41-requant)' <<<"$local_names
$worker_names"; then
  echo "refusing: GPU holders up. Drain the serve with ./stop.sh or finish the conversion first." >&2
  exit 1
fi

read -r -a arms <<< "$ARMS"
mkdir -p "$OUT"
ssh -o BatchMode=yes "$WORKER_HOST" "mkdir -p $RDIR/tools $RDIR/docker/patch $RDIR/out"
scp -q "$ROOT/tools/nccl_twin_check.py" "$WORKER_HOST:$RDIR/tools/"
scp -q "$ROOT/docker/patch/nccl_eager_twin.py" "$ROOT/docker/patch/pm_qos.py" "$WORKER_HOST:$RDIR/docker/patch/"

docker_args() {  # $1 = arm env (KEY=VAL lines), $2 = repo-like dir, $3 = out dir
  local who=(--user "$(id -u):$(id -g)")
  # PM QoS arms: root in the container opens /dev/cpu_dma_latency (host-wide while the run lasts)
  if grep -q '^DSV41_PM_QOS_US=' <<<"$1"; then who=(--device /dev/cpu_dma_latency); fi
  local a=(--rm --init --gpus all --oom-score-adj 500 --network host --ipc host --device /dev/infiniband
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --entrypoint /usr/bin/env
    "${who[@]}" -e HOME=/tmp
    -e PYTHONPATH=/usr/local/lib/python3.12/dist-packages
    -e NCCL_SOCKET_IFNAME="$IFACE" -e GLOO_SOCKET_IFNAME="$IFACE" -e NCCL_DEBUG=WARN
    -v "$2:/bench:ro" -v "$3:/out")
  local kv
  while IFS= read -r kv; do [[ -n "$kv" ]] && a+=(-e "$kv"); done <<<"$1"
  docker_argv=("${a[@]}")
}

smi=(nvidia-smi "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu" "--format=csv,noheader" -lms 500)
monitor_pids=()
stop_monitors() {
  local pid
  for pid in "${monitor_pids[@]}"; do
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  monitor_pids=()
}
trap stop_monitors EXIT

read -r -a extra <<< "$ROWS $CHECK"
n=0
for ((rep = 1; rep <= REPS; rep++)); do
  for arm in "${arms[@]}"; do
    n=$((n + 1))
    port=$((PORT0 + n % 50))
    env_kv="$(python3 "$ROOT/tools/nccl_twin_check.py" arm-env "$arm")"
    d="$OUT/$arm"
    mkdir -p "$d"
    while :; do
      pmon="$(nvidia-smi pmon -c 1)"
      wpmon="$(ssh -o BatchMode=yes "$WORKER_HOST" "nvidia-smi pmon -c 1")"
      foreign="$(printf '%s\n' "$pmon" "$wpmon" | awk '$1 ~ /^[0-9]+$/ && $2 != "-" && $NF != "Xorg" && $NF != "gnome-shell" {print $NF}')"
      [[ -z "$foreign" ]] && break
      echo "  foreign GPU process ($foreign); waiting $(date -u +%T)"
      sleep 30
    done
    printf '%s\n' "$pmon" >"$d/rep$rep.pmon.head.txt"
    printf '%s\n' "$wpmon" >"$d/rep$rep.pmon.worker.txt"
    echo "== rep $rep arm $arm (port $port)"
    "${smi[@]}" >"$d/rep$rep.smi.head.csv" 2>/dev/null &
    monitor_pids+=("$!")
    ssh -o BatchMode=yes "$WORKER_HOST" "${smi[*]}" >"$d/rep$rep.smi.worker.csv" 2>/dev/null &
    monitor_pids+=("$!")
    # Run the deadline inside each --rm container so SSH timeouts cannot
    # orphan a probe. Pass the local argv directly and quote only for SSH.
    cmd=(python3 -S /bench/tools/nccl_twin_check.py run --master "$HEAD_IP:$port" --arm "$arm" --steps "$STEPS" "${extra[@]}")
    docker_args "$env_kv" "$RDIR" "$RDIR/out"
    printf -v wcmd '%q ' docker run "${docker_argv[@]}" "$IMAGE" timeout -k 10 "$TIMEOUT_S" \
      "${cmd[@]}" --rank 1 --json "/out/rep$rep.rank1.json"
    ssh -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$WORKER_HOST" "$wcmd" \
      >"$d/rep$rep.rank1.txt" 2>&1 &
    wpid=$!
    rc0=0 rc1=0
    docker_args "$env_kv" "$ROOT" "$d"
    docker run "${docker_argv[@]}" "$IMAGE" timeout -k 10 "$TIMEOUT_S" \
      "${cmd[@]}" --rank 0 --json "/out/rep$rep.rank0.json" >"$d/rep$rep.rank0.txt" 2>&1 || rc0=$?
    wait "$wpid" || rc1=$?
    stop_monitors
    if [[ $rc0 != 0 || $rc1 != 0 ]]; then
      echo "  FAILED rc0=$rc0 rc1=$rc1 (see $d/rep$rep.rank*.txt)" >&2
      exit 1
    fi
    scp -q "$WORKER_HOST:$RDIR/out/rep$rep.rank1.json" "$d/rep$rep.rank1.json"
    ssh -o BatchMode=yes "$WORKER_HOST" "rm -f $RDIR/out/rep$rep.rank1.json"
    grep -h '"step_us"' "$d/rep$rep.rank0.txt" | sed 's/^/  /' || true
  done
done
echo "results in $OUT"
