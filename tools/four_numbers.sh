#!/usr/bin/env bash
# Capture one campaign arm against a running server from any directory.
# Usage: tools/four_numbers.sh --arm NAME [--out DIR]
# The default output is results/DATE-NAME/four_numbers.json plus numbered logs.
# Use a public-safe label and a fresh output directory. Set WORKER_HOST if
# the launcher state is unavailable. Run each capture in isolation.
#
# 1. Record provenance, then measure C1 prose over nine sampled runs.
# 2. Measure warm and novel prefill at 8k and 32k with one output token.
# 3. Record that layer timing needs a separate profiler session.
# 4. Read MemAvailable on both nodes immediately after the last prefill.
# Then check 512-token essay continuation, longer prose at C1/C2 and warm prefix.
# All decode measurements use sampled prose, thinking on and natural EOS.
# Historical forced-length results used a different protocol.
# The EXIT trap keeps partial data. A disarmed lever invalidates the capture.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."

arm="" out=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --arm) arm="${2:?--arm needs a value}"; shift 2 ;;
    --out) out="${2:?--out needs a value}"; shift 2 ;;
    *) echo "unknown argument" >&2; exit 2 ;;
  esac
done
[[ -n "$arm" ]] || { echo "usage: tools/four_numbers.sh --arm NAME [--out DIR]" >&2; exit 2; }
[[ "$arm" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "Use a public-safe arm label." >&2; exit 2; }
# The launcher stores these as plain lines. Never source or print the settings.
if [[ -r .run-state/launch_config ]]; then
  mapfile -t settings <.run-state/launch_config
  WORKER_HOST="${WORKER_HOST:-${settings[5]:-}}"
  CONTAINER_NAME="${CONTAINER_NAME:-${settings[1]:-}}"
  unset settings
elif [[ -z "${WORKER_HOST:-}" && -r .run-state/worker_host ]]; then
  WORKER_HOST="$(head -n 1 .run-state/worker_host)"
fi
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-flash-exl3}"
if [[ -z "${WORKER_HOST:-}" || "$WORKER_HOST" == -* || "$WORKER_HOST" =~ [[:space:]] ||
      ! "$CONTAINER_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
  echo "Set WORKER_HOST and use a valid container name." >&2
  exit 2
fi
export WORKER_HOST CONTAINER_NAME
out="${out:-results/$(date +%Y-%m-%d)-${arm}}"
# Old captures can contain unfiltered provenance. Never mix two runs.
if ! mkdir -p -- "$out" 2>/dev/null ||
   ! (shopt -s nullglob dotglob; files=("$out"/*); (( ${#files[@]} == 0 ))); then
  echo "Use an empty capture directory." >&2
  exit 2
fi
ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "arm=$arm ts=$ts host=head" | tee "$out/00-header.log"

json_done=0
finish_partial() {
  local rc=$?
  trap - EXIT
  if [[ "$json_done" != 1 ]]; then
    printf 'PARTIAL capture: rc=%s at=%s\n' "$rc" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      | tee "$out/PARTIAL" >&2
    python3 tools/four_numbers_parse.py "$arm" "$ts" "$out" partial \
      >"$out/05-parse-partial.log" 2>/dev/null || true
  fi
  exit "$rc"
}
trap finish_partial EXIT

# Keep Docker arguments, arbitrary environment values and hostnames off disk.
on_node() {
  if [[ "$1" == head ]]; then bash -c "$2"
  else ssh -o ConnectTimeout=10 -o BatchMode=yes -- "$WORKER_HOST" "$2"; fi
}
docker inspect "$CONTAINER_NAME" --format '{{.Image}}' 2>/dev/null \
  | grep -Ex 'sha256:[0-9a-f]{64}' >"$out/serve_image.txt" || : >"$out/serve_image.txt"
docker inspect "$CONTAINER_NAME" --format '{{json .Config.Cmd}}' 2>/dev/null \
  | python3 tools/four_numbers_parse.py digest-cmd >"$out/serve_cmd.sha256" || : >"$out/serve_cmd.sha256"
meminfo_re='^(MemAvailable|Buffers|Cached|Dirty|Active.file.|Inactive.file.):'
for node in head worker; do
  on_node "$node" "docker inspect $CONTAINER_NAME --format '{{json .Config.Env}}'" 2>/dev/null \
    | python3 tools/four_numbers_parse.py filter-env >"$out/serve_env_$node.json" \
    || echo "[]" >"$out/serve_env_$node.json"
  on_node "$node" "docker inspect $CONTAINER_NAME --format '{{.State.StartedAt}}'" 2>/dev/null \
    | grep -Ex '[0-9]{4}(-[0-9]{2}){2}T[0-9]{2}(:[0-9]{2}){2}([.][0-9]+)?Z' \
      >"$out/serve_started_$node.txt" || : >"$out/serve_started_$node.txt"
  { echo "== $node =="
    on_node "$node" "echo uptime_s \$(cut -d' ' -f1 /proc/uptime); grep -E '$meminfo_re' /proc/meminfo" 2>/dev/null \
      | grep -Ex 'uptime_s [0-9]+([.][0-9]+)?|(MemAvailable|Buffers|Cached|Dirty|(Active|Inactive)\(file\)):[[:space:]]+[0-9]+ kB'
  } | tee -a "$out/00-host-state.log"
done

# Keep local tracebacks and exception messages out of partial capture logs.
capture() {
  local log=$1
  shift
  if ! python3 "$@" 2>/dev/null | tee "$out/$log"; then
    echo "Measurement failed ($log)." >&2
    return 1
  fi
}

# --- 1) prose decode, c=1, 9 runs (median) --------------------------------
capture 01-prose.log bench_decode.py --phase prose --concurrency 1 --max-tokens 200 \
  --temperature 0.8 --runs 9

# --- 2) cold prefill 8k + 32k (fresh doc per run; cache-bust built in) ----
capture 02-micro.log benches/micro.py --contexts 8192 32768 --runs 3

# --- 4) MemAvailable on both nodes after the 32k prefill --------------
for node in head worker; do
  echo "== $node =="
  on_node "$node" "LC_ALL=C free -b" 2>/dev/null | grep -Ex 'Mem:([[:space:]]+[0-9]+)+[[:space:]]*'
done | tee "$out/03-mem.log"

# --- Sampled essay continuation with visible answer checks -----------
capture 04-sampled-prose.log tools/measure_sampled_prose.py --temperature 0.8 --runs 3

# --- Longer sampled prose at C1 and C2 with natural EOS ----------------
capture 06-prose-long.log bench_decode.py --phase prose_long --concurrency 1 2 --max-tokens 200 \
  --temperature 0.8 --runs 5

# --- warm-prefix: same ~2k prompt twice, nonce at the end ----------------
capture 07-warm-prefix.log tools/warm_prefix.py --tokens 2048

# --- disarm scan: any lever that turned itself off, boot or runtime --------
if tools/disarm_scan.sh 2>&1 | python3 tools/four_numbers_parse.py count-disarms >"$out/08-disarm.log"; then
  echo "passed" >"$out/08-disarm.status"
else
  echo "failed" >"$out/08-disarm.status"
  echo "Disarm scan failed or found a disabled lever. This capture is invalid." >&2
fi

# --- parse everything into one JSON ----------------------------------------
python3 tools/four_numbers_parse.py "$arm" "$ts" "$out" complete | tee "$out/05-parse.log"

json_done=1
trap - EXIT
echo "Four-numbers capture complete."
