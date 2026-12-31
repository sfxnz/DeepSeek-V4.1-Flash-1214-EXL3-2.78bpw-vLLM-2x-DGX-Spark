#!/usr/bin/env bash
# NCCL latency sweep at the exact decode collective sizes, SERVE DOWN, both nodes.
# Per arm and rep: one rank-0 container here and one rank-1 container on
# WORKER_HOST, each running tools/nccl_decode_sweep.py (vLLM PyNcclCommunicator,
# the serve's libnccl). nvidia-smi clocks/power are sampled on both nodes.
#
# Usage: tools/nccl_decode_sweep.sh                     (all arms, REPS=3)
#        ARMS="keep proto_ll" REPS=1 OUT=dir tools/nccl_decode_sweep.sh
# Reps loop outside arms, so drift spreads over every arm.
# Then: python3 tools/nccl_decode_sweep.py summarize $OUT --out $OUT/nccl-sweep.json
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
PORT0="${NCCL_BENCH_PORT:-29541}"
REPS="${REPS:-3}"
REP0="${REP0:-1}"
ARMS="${ARMS:-$(python3 "$ROOT/tools/nccl_decode_sweep.py" arms)}"
OUT="${OUT:-$HOME/projects/data/dsv41-nccl-decode/$(date +%Y%m%d-%H%M)}"  # raw logs are large; commit the summary
TIMEOUT_S="${TIMEOUT_S:-300}"
RDIR=/tmp/dsv41-nccl-decode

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
ssh -o BatchMode=yes "$WORKER_HOST" "mkdir -p $RDIR/out"
scp -q "$ROOT/tools/nccl_decode_sweep.py" "$WORKER_HOST:$RDIR/"

docker_args() {  # $1 = arm env (KEY=VAL lines), $2 = tools dir, $3 = out dir
  local a=(--rm --init --gpus all --oom-score-adj 500 --network host --ipc host --device /dev/infiniband
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --entrypoint /usr/bin/env
    --user "$(id -u):$(id -g)" -e HOME=/tmp
    -e PYTHONPATH=/usr/local/lib/python3.12/dist-packages
    -e NCCL_SOCKET_IFNAME="$IFACE" -e GLOO_SOCKET_IFNAME="$IFACE"
    -e NCCL_DEBUG=INFO -e "NCCL_DEBUG_SUBSYS=INIT,TUNING"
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

n=0
for ((rep = REP0; rep < REP0 + REPS; rep++)); do
  for arm in "${arms[@]}"; do
    n=$((n + 1))
    port=$((PORT0 + n % 50))
    env_kv="$(python3 "$ROOT/tools/nccl_decode_sweep.py" arm-env "$arm")"
    d="$OUT/$arm"
    mkdir -p "$d"
    echo "== rep $rep arm $arm (port $port): $(tr '\n' ' ' <<<"$env_kv")"
    "${smi[@]}" >"$d/rep$rep.smi.head.csv" 2>/dev/null &
    monitor_pids+=("$!")
    ssh -o BatchMode=yes "$WORKER_HOST" "${smi[*]}" >"$d/rep$rep.smi.worker.csv" 2>/dev/null &
    monitor_pids+=("$!")
    # Run the deadline inside each --rm container so SSH timeouts cannot
    # orphan a probe. Pass the local argv directly and quote only for SSH.
    cmd=(python3 -S /bench/nccl_decode_sweep.py run --master "$HEAD_IP:$port" --arm "$arm")
    docker_args "$env_kv" "$RDIR" "$RDIR/out"
    printf -v wcmd '%q ' docker run "${docker_argv[@]}" "$IMAGE" timeout -k 10 "$TIMEOUT_S" \
      "${cmd[@]}" --rank 1 --json "/out/rep$rep.rank1.json"
    ssh -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 "$WORKER_HOST" "$wcmd" \
      >"$d/rep$rep.rank1.log" 2>&1 &
    wpid=$!
    rc0=0 rc1=0
    docker_args "$env_kv" "$ROOT/tools" "$d"
    docker run "${docker_argv[@]}" "$IMAGE" timeout -k 10 "$TIMEOUT_S" \
      "${cmd[@]}" --rank 0 --json "/out/rep$rep.rank0.json" >"$d/rep$rep.rank0.log" 2>&1 || rc0=$?
    wait "$wpid" || rc1=$?
    stop_monitors
    if [[ $rc0 != 0 || $rc1 != 0 ]]; then
      echo "  FAILED rc0=$rc0 rc1=$rc1 (see $d/rep$rep.rank*.log)" >&2
      exit 1
    fi
    scp -q "$WORKER_HOST:$RDIR/out/rep$rep.rank1.json" "$d/rep$rep.rank1.json"
    ssh -o BatchMode=yes "$WORKER_HOST" "rm -f $RDIR/out/rep$rep.rank1.json"
    grep -m3 -E "Algo|NCCL version|GPU Direct RDMA" "$d/rep$rep.rank0.log" | sed 's/^/  /' || true
  done
done
echo "results in $OUT"
