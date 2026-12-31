#!/usr/bin/env bash
set -euo pipefail

RUN_STATE="$(cd "$(dirname "$0")" && pwd)/.run-state"
STOP_TIMEOUT="${STOP_TIMEOUT:-300}"
if [[ ! "$STOP_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
  echo "STOP_TIMEOUT must be a positive number of seconds." >&2
  exit 1
fi
case "${1:-}" in
  '' | --gateway-only | --failed-launch | --failed-audit) ;;
  *) echo "Usage: ./stop.sh" >&2; exit 2 ;;
esac

# The launching shell holds this lock while calling the internal modes.
if [[ -z "${1:-}" && -d "$RUN_STATE" ]]; then
  exec 8>>"$RUN_STATE/launch.lock"
  flock -n 8 || { echo "A launch or shutdown is still in progress." >&2; exit 1; }
fi
launch_id=""
if [[ "${1:-}" == --failed-launch || "${1:-}" == --failed-audit ]]; then
  launch_id="${DSV41_LAUNCH_ID:?Missing startup identity}"
elif [[ -f "$RUN_STATE/launch_id" ]]; then
  launch_id="$(<"$RUN_STATE/launch_id")"
  if [[ -f "$RUN_STATE/launch_config" ]]; then
    mapfile -t settings <"$RUN_STATE/launch_config"
    if [[ "${#settings[@]}" != 6 || "${settings[0]}" != "$launch_id" ]]; then
      echo "Inconsistent launch state. No containers stopped." >&2
      exit 1
    fi
    CONTAINER_NAME="${CONTAINER_NAME:-${settings[1]}}"
    GATEWAY_CONTAINER_NAME="${GATEWAY_CONTAINER_NAME:-${settings[2]}}"
    SERVED_NAME="${SERVED_NAME:-${settings[3]}}"
    ORCHESTRATE="${ORCHESTRATE:-${settings[4]}}"
    if [[ "${settings[4]}" == auto && "${1:-}" != --gateway-only &&
          ( "$ORCHESTRATE" != auto || "${ROLE:-}" == worker ||
            ( -n "${WORKER_HOST:-}" && "$WORKER_HOST" != "${settings[5]}" ) ) ]]; then
      echo "Settings differ from the active two-node launch. No containers stopped." >&2
      exit 1
    fi
    # An unrelated ambient name could make a live rank look absent.
    # Reject differences before touching the gateway or either GPU.
    if [[ -z "${1:-}" && (
          -z "${settings[1]}" || -z "${settings[2]}" || -z "${settings[3]}" ||
          "$CONTAINER_NAME" != "${settings[1]}" || "$GATEWAY_CONTAINER_NAME" != "${settings[2]}" ||
          "$SERVED_NAME" != "${settings[3]}" || "$ORCHESTRATE" != "${settings[4]}" ||
          ( "$ORCHESTRATE" != auto && "$ORCHESTRATE" != 0 ) ) ]]; then
      echo "Launch settings conflict. Check launch_config and unset conflicting shell variables. No containers stopped." >&2
      exit 1
    fi
    WORKER_HOST="${WORKER_HOST:-${settings[5]}}"
  fi
fi
if [[ -n "$launch_id" && ! "$launch_id" =~ ^[a-zA-Z0-9-]+$ ]]; then
  echo "Invalid launch identity. No containers stopped." >&2
  exit 1
fi

CONTAINER_NAME="${CONTAINER_NAME:-dsv41-flash-exl3}"
GATEWAY_CONTAINER_NAME="${GATEWAY_CONTAINER_NAME:-dsv41-api-gateway}"
SERVED_NAME="${SERVED_NAME:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
ORCHESTRATE="${ORCHESTRATE:-auto}"
if [[ -z "${WORKER_HOST:-}" && -f "$RUN_STATE/worker_host" ]]; then
  WORKER_HOST="$(tr -d '[:space:]' <"$RUN_STATE/worker_host")"
fi
# Recorded launches already have a scope. Keep local detection for legacy starts.
worker="${WORKER_HOST:-}"
worker="${worker##*@}"
if [[ -z "$launch_id" && -z "${ROLE:-}" && -n "$worker" && "${worker,,}" == "$(hostname -s | tr '[:upper:]' '[:lower:]')" ]]; then
  ROLE=worker
fi
if [[ "$ORCHESTRATE" == auto && "${ROLE:-}" != worker && "${1:-}" != --gateway-only ]]; then
  if [[ -z "${WORKER_HOST:-}" || "$WORKER_HOST" == -* || "$WORKER_HOST" =~ [[:space:][:cntrl:]] ]]; then
    echo "Set WORKER_HOST to one worker SSH destination." >&2
    exit 1
  fi
fi

# Bind a name to a full Docker ID once. The label identifies one invocation,
# including when two checkouts share a model, image, container name and ports.
resolve_owned() {
  local name="$1" role="$2" model="$3" where="$4" mode="$5"
  local entries id candidate details owner args marker
  owned_id=""
  owned_port=""
  admission_id=""
  entries="$(timeout "$STOP_TIMEOUT" docker ps -a --no-trunc --format '{{.ID}} {{.Names}}')"
  while read -r id candidate; do
    [[ "$candidate" == "$name" ]] || continue
    details="$(timeout "$STOP_TIMEOUT" docker inspect --type container --format \
      '{{println (index .Config.Labels "dsv41.recipe.launch")}}{{println (index .Config.Labels "dsv41.recipe.admission")}}{{range .Args}}{{println .}}{{end}}' "$id")"
    owner="${details%%$'\n'*}"
    args="${details#*$'\n'}"
    admission_id="${args%%$'\n'*}"
    args="${args#*$'\n'}"
    marker=--node-rank
    if [[ "$role" == gateway ]]; then
      marker=/opt/dsv41-gateway/dsv41_gateway.py
    fi
    if [[ -z "$launch_id" || "$owner" != "$launch_id" ]] ||
       ! grep -Fxq -- "$marker" <<<"$args" ||
       ! awk -v model="$model" 'prev == "--served-model-name" && $0 == model {ok=1} {prev=$0} END {exit !ok}' <<<"$args"; then
      if [[ "$mode" == --failed-launch && "$owner" != "$launch_id" ]]; then
        echo "Leaving $where $name alone. It belongs to a different launch." >&2
        return 0
      fi
      echo "Refusing to stop $where $name. Use the original launch checkout and SERVED_NAME." >&2
      return 1
    fi
    owned_id="$id"
    owned_port="$(awk 'prev == "--port" {print; exit} {prev=$0}' <<<"$args")"
    if [[ "$role" == rank && -z "$owned_port" ]] && ! grep -Fxq -- --headless <<<"$args"; then
      echo "Cannot determine vLLM port for $where $name. Refusing to stop." >&2
      return 1
    fi
    return 0
  done <<<"$entries"
  echo "No $where container named $name"
}

# First close admissions, then wait for every in-flight ASGI request to
# release its shared lock. Verify the exact inode passed to docker run.
fence_admissions() {
  local marker="$RUN_STATE/admission-$launch_id"
  if [[ ! -f "$marker" || -L "$marker" ]]; then
    echo "Missing direct API admission file. No ranks stopped." >&2
    return 1
  fi
  exec 7<>"$marker"
  if [[ "$(stat -Lc '%d:%i' "/proc/$$/fd/7")" != "$admission_id" ]]; then
    echo "Direct API admission file identity changed. No ranks stopped." >&2
    return 1
  fi
  printf 'draining\n' >&7
  if ! flock -x -w "$STOP_TIMEOUT" 7; then
    echo "Active HTTP requests still draining. New admissions closed. Retry ./stop.sh." >&2
    return 1
  fi
}

# A reply can reach the client before an asynchronous speculative batch
# finishes on both devices. Ask the fenced engine to wait for its workers.
# Only the admission inode and this request carry the per-attempt challenge.
fence_workers() {
  local loopback="$1" deadline="$2" nonce remaining
  nonce="$(od -An -N16 -tx1 /dev/urandom | tr -d '[:space:]')"
  [[ "$nonce" =~ ^[0-9a-f]{32}$ ]] || return 1
  # fd 7 is exclusively locked and positioned just after "draining\n".
  printf 'barrier:%s\n' "$nonce" >&7
  remaining=$((deadline - SECONDS))
  if (( remaining <= 0 )) || ! printf 'X-DSV41-Drain: %s\n' "$nonce" |
    curl -q -fsS --noproxy '*' --max-time "$remaining" --header @- \
      --write-out ':%{http_code}' "$loopback/load" 2>/dev/null |
    cmp -s - <(printf 'dsv41-drained:%s:200' "$nonce"); then
    echo "Worker synchronization unconfirmed. Admissions closed. No ranks stopped. Retry ./stop.sh." >&2
    return 1
  fi
}

# Scheduler metrics alone can stay at zero during tokenization and the first
# prefill. Confirm API load too. Fail closed on stale or malformed responses.
drain_engine() {
  local port="$1" mode="$2" deadline=$((SECONDS + STOP_TIMEOUT)) metrics load rc
  [[ -n "$port" ]] || return 0  # no local API or a headless rank
  [[ "$port" =~ ^[0-9]+$ ]] || { echo "Invalid vLLM port." >&2; return 1; }
  fence_admissions
  local loopback="http://127.0.0.1:$port"
  while (( SECONDS < deadline )); do
    if load="$(curl -fsS --noproxy '*' --max-time 3 "$loopback/load" 2>/dev/null)"; then
      if [[ "$load" =~ ^\{[[:space:]]*\"server_load\"[[:space:]]*:[[:space:]]*(0|-[1-9][0-9]*)[[:space:]]*\}$ ]] &&
         metrics="$(curl -fsS --noproxy '*' --max-time 3 "$loopback/metrics" 2>/dev/null)" &&
         awk '
           /^vllm:num_requests_(running|waiting)(\{|[[:space:]])/ {
             if ($0 ~ /^vllm:num_requests_running/) running=1
             else waiting=1
             if ($NF !~ /^0(\.0+)?$/) busy=1
           }
           END {exit !(running && waiting && !busy)}
         ' <<<"$metrics"; then
        # e23 decrements load on /tokenize disconnects without incrementing
        # it. Only tolerate that drift behind the exclusive ASGI fence with
        # all scheduler gauges idle. Nil, positive or malformed counts fail.
        if [[ "$load" == *-* ]]; then
          echo "WARNING: negative vLLM /load after disconnect. ASGI drained and scheduler idle." >&2
        fi
        fence_workers "$loopback" "$deadline" || return 1
        return 0
      fi
    else
      rc=$?
      # Connection refusal is expected before a failed boot binds its port.
      # For an established launch it is insufficient evidence of idleness.
      if (( rc == 7 )) && { [[ "$mode" == --failed-launch ]] ||
          [[ "$(timeout "$STOP_TIMEOUT" docker inspect --type container --format '{{.State.Running}}' "$owned_id")" == false ]]; }; then
        return 0
      fi
    fi
    sleep 1
  done
  echo "Could not confirm idle vLLM within $STOP_TIMEOUT seconds. Admissions closed. Retry ./stop.sh." >&2
  return 1
}

stop_owned() {
  local id="$1" name="$2" where="$3"
  [[ -n "$id" ]] || return 0
  echo "Stopping $where $name"
  # Bound the CLI wait, never Docker's grace period. A timeout must leave the
  # container in place for inspection, without escalation to SIGKILL.
  if ! timeout "$STOP_TIMEOUT" docker stop --signal SIGTERM --time -1 "$id" >/dev/null; then
    echo "Could not confirm graceful stop of $where $name. Check logs and retry ./stop.sh." >&2
    return 1
  fi
  timeout "$STOP_TIMEOUT" docker rm "$id" >/dev/null
  echo "Stopped $where $name"
}

# Uvicorn drains outstanding streams while the engine can still serve them.
resolve_owned "$GATEWAY_CONTAINER_NAME" gateway "$SERVED_NAME" local "${1:-}"
stop_owned "$owned_id" "$GATEWAY_CONTAINER_NAME" local
if [[ "${1:-}" == --gateway-only ]]; then exit 0; fi

resolve_owned "$CONTAINER_NAME" rank "$SERVED_NAME" local "${1:-}"
drain_engine "$owned_port" "${1:-}"
if [[ "$ORCHESTRATE" != auto || "${ROLE:-}" == worker ]]; then
  stop_owned "$owned_id" "$CONTAINER_NAME" local
  exit 0
fi

# Neither rank should have to finish distributed teardown before its peer
# receives SIGTERM. Wait for both, even if one fails.
stop_owned "$owned_id" "$CONTAINER_NAME" local &
head_pid=$!
status=0
if ! {
  declare -f resolve_owned stop_owned
  printf 'STOP_TIMEOUT=%q\nlaunch_id=%q\n' "$STOP_TIMEOUT" "$launch_id"
  printf 'resolve_owned %q rank %q remote %q\n' "$CONTAINER_NAME" "$SERVED_NAME" "${1:-}"
  # shellcheck disable=SC2016  # owned_id belongs to the remote shell
  printf 'stop_owned "$owned_id" %q remote\n' "$CONTAINER_NAME"
} | ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -- "$WORKER_HOST" bash -seuo pipefail; then
  echo "Could not stop $CONTAINER_NAME on $WORKER_HOST. Check SSH and WORKER_HOST. The remote rank may still be running." >&2
  status=1
fi
wait "$head_pid" || status=1
exit "$status"
