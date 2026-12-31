#!/usr/bin/env bash
# dual-rail-nccl step 1: two-node all_reduce sweep per NCCL arm, SERVE DOWN.
#
# Arms (every arm pins only ACTIVE f1 HCAs; the DOWN f0 ports hang init):
#   single             legacy config: rocep1s0f1, CROSS_NIC=1, KEEP AR-tail set
#   single_bare        rocep1s0f1, CROSS_NIC=1, no KEEP set
#   dual               rocep1s0f1,roceP2p1s0f1, CROSS_NIC=0, no KEEP set
#   dual_keep          dual + KEEP set (e23 default)
#   dual_keep_nomerge  dual_keep + NCCL_IB_MERGE_NICS=0
# CROSS_NIC=0 keeps rails matched: the two fabric subnets are
# separate point-to-point links, so rail0<->rail1 cannot route.
# MERGE_NICS may be a no-op: the two HCAs sit in different PCI domains
# (0000:01:00.1 vs 0002:01:00.1). The INFO log shows what NCCL chose.
#
# Usage: tools/nccl_dualrail.sh            (all arms)
#        ARMS="single dual_keep" tools/nccl_dualrail.sh
# Then:  python3 tools/nccl_allreduce_sweep.py compare $OUT/single.json $OUT/dual_keep.json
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
PORT="${NCCL_BENCH_PORT:-29531}"
ARMS="${ARMS:-single single_bare dual dual_keep dual_keep_nomerge}"
OUT="${OUT:-$HOME/projects/data/dsv41-nccl-dualrail/$(date +%Y%m%d-%H%M)}"
RAIL0=rocep1s0f1
RAIL1=roceP2p1s0f1
KEEP="NCCL_BUFFSIZE=1048576 NCCL_LL128_BUFFSIZE=262144 NCCL_PROTO=^LL128 NCCL_MAX_NCHANNELS=8"

arm_env() {
  case "$1" in
    single) echo "NCCL_IB_HCA=$RAIL0 NCCL_CROSS_NIC=1 $KEEP" ;;
    single_bare) echo "NCCL_IB_HCA=$RAIL0 NCCL_CROSS_NIC=1" ;;
    dual) echo "NCCL_IB_HCA=$RAIL0,$RAIL1 NCCL_CROSS_NIC=0" ;;
    dual_keep) echo "NCCL_IB_HCA=$RAIL0,$RAIL1 NCCL_CROSS_NIC=0 $KEEP" ;;
    dual_keep_nomerge) echo "NCCL_IB_HCA=$RAIL0,$RAIL1 NCCL_CROSS_NIC=0 NCCL_IB_MERGE_NICS=0 $KEEP" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

# Exclusive GPUs: refuse while the serve or a pack conversion holds them.
# Fail closed if either host cannot return its container list.
local_names="$(docker ps --format '{{.Names}}')"
worker_names="$(ssh -o BatchMode=yes "$WORKER_HOST" "docker ps --format '{{.Names}}'")"
if grep -Eq '^(dsv41-flash-exl3|dsv41-quant|dsv41-requant)' <<<"$local_names
$worker_names"; then
  echo "refusing: GPU holders up. Drain the serve with ./stop.sh or finish the conversion first." >&2
  exit 1
fi

# Both f1 rails must be ACTIVE on both nodes (read-only sysfs).
# shellcheck disable=SC2016  # Expand $h in the shell querying each host.
rails='for h in '"$RAIL0 $RAIL1"'; do printf "%s %s\n" $h "$(cat /sys/class/infiniband/$h/ports/1/state)"; done'
for where in local "$WORKER_HOST"; do
  if [[ $where == local ]]; then st="$(bash -c "$rails")"; else st="$(ssh -o BatchMode=yes "$WORKER_HOST" "$rails")"; fi
  if grep -qv ACTIVE <<<"$st"; then
    echo "refusing: rail not ACTIVE on $where: $st" >&2
    exit 1
  fi
done

read -r -a arms <<< "$ARMS"
mkdir -p "$OUT"
ssh -o BatchMode=yes "$WORKER_HOST" "mkdir -p /tmp/dsv41-nccl"
scp -q "$ROOT/tools/nccl_allreduce_sweep.py" "$WORKER_HOST:/tmp/dsv41-nccl/"

docker_args() {  # $1 = arm env, $2 = tools dir, $3 = out dir
  local a=(--rm --init --gpus all --oom-score-adj 500 --network host --ipc host --device /dev/infiniband
    --cap-add IPC_LOCK --ulimit memlock=-1:-1 --entrypoint /usr/bin/env
    --user "$(id -u):$(id -g)" -e HOME=/tmp
    -e PYTHONPATH=/usr/local/lib/python3.12/dist-packages
    -e NCCL_SOCKET_IFNAME="$IFACE" -e NCCL_NET=IB -e NCCL_IB_DISABLE=0
    -e NCCL_NVLS_ENABLE=0 -e NCCL_CUMEM_ENABLE=0
    -e NCCL_DEBUG=INFO -e "NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH"
    -v "$2:/bench:ro" -v "$3:/out")
  local kv
  for kv in $1; do a+=(-e "$kv"); done
  docker_argv=("${a[@]}")
}

for arm in "${arms[@]}"; do
  env_kv="$(arm_env "$arm")"
  echo "== $arm: $env_kv"
  docker_args "$env_kv" /tmp/dsv41-nccl /tmp/dsv41-nccl
  cmd=(timeout 900 python3 -S /bench/nccl_allreduce_sweep.py run --master "$HEAD_IP:$PORT")
  printf -v wcmd '%q ' docker run "${docker_argv[@]}" "$IMAGE" "${cmd[@]}" --rank 1
  ssh -o BatchMode=yes "$WORKER_HOST" "$wcmd" >"$OUT/$arm.rank1.log" 2>&1 &
  wpid=$!
  docker_args "$env_kv" "$ROOT/tools" "$OUT"
  rc0=0 rc1=0
  docker run "${docker_argv[@]}" "$IMAGE" "${cmd[@]}" --rank 0 --json "/out/$arm.json" \
    >"$OUT/$arm.rank0.log" 2>&1 || rc0=$?
  wait "$wpid" || rc1=$?
  if [[ "$rc0" != 0 || "$rc1" != 0 ]]; then
    echo "$arm failed rc0=$rc0 rc1=$rc1 (see $OUT/$arm.rank*.log)" >&2
    exit 1
  fi
  grep -m2 -E "NET/IB : Using|NCCL_IB_MERGE_NICS" "$OUT/$arm.rank0.log" | sed 's/^/  /' || true
  grep -cE "via NET/IB/[0-9]" "$OUT/$arm.rank0.log" | sed 's/^/  channels via NET\/IB: /' || true
done

echo "results in $OUT"
for arm in "${arms[@]}"; do
  [[ $arm == single || ! -f "$OUT/$arm.json" || ! -f "$OUT/single.json" ]] && continue
  echo "== gate: $arm vs single"
  python3 "$ROOT/tools/nccl_allreduce_sweep.py" compare "$OUT/single.json" "$OUT/$arm.json" || true
done
