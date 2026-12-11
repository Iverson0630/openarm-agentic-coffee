#!/usr/bin/env bash
# Phase 3 evaluation (simulation only): the scripted floor on fresh held-out and changed-scene layouts, every
# invocation on a fresh simulator. Never used for tuning.
#   bash eval_general.sh <heldout_seed> <changed_seed> [tag]
# Runs, each on a new sim_server.py (flock on the shared GPU lock, lowprio.sh, timeout -s KILL):
#   heldout: general A, general B, compiled (v8) A, compiled (v8) B
#   changed: general A, general B, compiled (v8) A
# Results in data/regress/eval_<tag>_<set>_<config>_<A|B>, logs in data/logs/. The sim is stopped
# at the end. The keep rule is applied afterwards with regress_real.py --compare.
set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../scripts/env.sh"
HERE=$SRC
EXP=$REPO/experiments
PY50=$ISAAC_PYTHON
PYW=$WEB_PYTHON
RUN=$DATA/pids
SIM_PORT=8771
SEED_H=${1:?heldout seed}
SEED_C=${2:?changed seed}
TAG=${3:-$(date +%m%d_%H%M)}
LOG=$DATA/logs/eval_${TAG}.log
mkdir -p "$DATA/logs" "$RUN"
echo "$(date '+%F %T') eval $TAG heldout seed $SEED_H changed seed $SEED_C" >> "$LOG"

stop_sim() {
  curl -s --max-time 5 -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:$SIM_PORT/shutdown" > /dev/null
  for i in $(seq 1 40); do
    pgrep -u "$(id -u)" -f "sim_server[.]py --headless --port $SIM_PORT" > /dev/null || break
    sleep 1
  done
  for pid in $(pgrep -u "$(id -u)" -f "sim_server[.]py --headless --port $SIM_PORT"); do
    if grep -a -q sim_server.py "/proc/$pid/cmdline" 2>/dev/null; then kill -9 "$pid"; fi
  done
  rm -f "$RUN/sim_flock.pid"
  sleep 5
}

start_sim() {
  cd "$HERE" || exit 1
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OAWM_MEM_MAX=10G OAWM_MIN_FREE_MB=6000 \
    nohup flock -w 3600 "$DATA/isaac_gpu.lock" "$LOWPRIO" \
    timeout -s KILL 5400 "$PY50" sim_server.py --headless --port "$SIM_PORT" --overview 0 \
    > "$DATA/logs/sim_server_eval_${TAG}_$1.log" 2>&1 &
  echo $! > "$RUN/sim_flock.pid"
  for i in $(seq 1 240); do
    if curl -s --max-time 2 "http://127.0.0.1:$SIM_PORT/health" | grep -q '"ready": true'; then return 0; fi
    sleep 5
  done
  echo "$(date '+%F %T') sim not ready for $1" >> "$LOG"
  return 1
}

one() {   # set seed config harness letter
  local set=$1 seed=$2 cfg=$3 harness=$4 letter=$5
  local name=eval_${TAG}_${set}_${cfg}_${letter}
  stop_sim
  if ! start_sim "$name"; then return 1; fi
  echo "$(date '+%F %T') start $name" >> "$LOG"
  cd "$REPO" || exit 1
  "$PYW" "$HERE/regress_real.py" --agent scripted --name "$cfg" --harness "$harness" --layout-set "$set" \
    --set-seed "$seed" --out "$DATA/regress/$name" > "$DATA/logs/$name.log" 2>&1
  echo "$(date '+%F %T') done $name exit $?" >> "$LOG"
}

G='{"skills": "general"}'
C='{"skills": "compiled"}'
one heldout "$SEED_H" general "$G" A
one heldout "$SEED_H" general "$G" B
one heldout "$SEED_H" v8 "$C" A
one heldout "$SEED_H" v8 "$C" B
one changed "$SEED_C" general "$G" A
one changed "$SEED_C" general "$G" B
one changed "$SEED_C" v8 "$C" A
stop_sim
echo "$(date '+%F %T') eval $TAG finished, sim stopped" >> "$LOG"
