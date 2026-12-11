#!/usr/bin/env bash
# Phase 3c validation (simulation only): the accepted 3b skills (general_p3b) and the newest ones (general) on a
# NEW held-out seed and a NEW changed-scene seed, two invocations each, every invocation on a fresh sim, interleaved.
#   bash eval_p3b.sh <heldout_seed> <changed_seed> [tag]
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
TAG=${3:-p3c}
LOG=$DATA/logs/eval_${TAG}.log
echo "$(date '+%F %T') eval $TAG heldout seed $SEED_H changed seed $SEED_C" >> "$LOG"
stop_sim() {
  curl -s --max-time 5 -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:$SIM_PORT/shutdown" > /dev/null
  for i in $(seq 1 40); do pgrep -u "$(id -u)" -f "sim_server[.]py --headless --port $SIM_PORT" > /dev/null || break; sleep 1; done
  for pid in $(pgrep -u "$(id -u)" -f "sim_server[.]py --headless --port $SIM_PORT"); do
    grep -a -q sim_server.py "/proc/$pid/cmdline" 2>/dev/null && kill -9 "$pid"; done
  rm -f "$RUN/sim_flock.pid"; sleep 5
}
start_sim() {
  cd "$HERE" || exit 1
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OAWM_MEM_MAX=10G OAWM_MIN_FREE_MB=6000 \
    nohup flock -w 3600 "$DATA/isaac_gpu.lock" "$LOWPRIO" \
    timeout -s KILL 5400 "$PY50" sim_server.py --headless --port "$SIM_PORT" --overview 0 \
    > "$DATA/logs/sim_server_eval_${TAG}_$1.log" 2>&1 &
  echo $! > "$RUN/sim_flock.pid"
  for i in $(seq 1 240); do
    curl -s --max-time 2 "http://127.0.0.1:$SIM_PORT/health" | grep -q '"ready": true' && return 0; sleep 5; done
  echo "$(date '+%F %T') sim not ready for $1" >> "$LOG"; return 1
}
one() {   # set seed config letter
  local set=$1 seed=$2 cfg=$3 letter=$4
  local name=eval_${TAG}_${set}_${cfg}_${letter}
  stop_sim
  start_sim "$name" || return 1
  echo "$(date '+%F %T') start $name" >> "$LOG"
  cd "$REPO" || exit 1
  "$PYW" "$HERE/regress_real.py" --agent scripted --name "$cfg" --harness "{\"skills\": \"$cfg\"}" --layout-set "$set" \
    --set-seed "$seed" --out "$DATA/regress/$name" > "$DATA/logs/$name.log" 2>&1
  echo "$(date '+%F %T') done $name exit $?" >> "$LOG"
}
for letter in A B; do
  one heldout "$SEED_H" general_p3b $letter
  one heldout "$SEED_H" general $letter
done
for letter in A B; do
  one changed "$SEED_C" general_p3b $letter
  one changed "$SEED_C" general $letter
done
# the agent's first head picture, scored on the truth, before and after parking (needs a sim)
stop_sim
start_sim "perception_${TAG}" && {
  cd "$REPO" || exit 1
  "$PYW" "$EXP/perception_check.py" --set heldout --seed "$SEED_H" --out "$DATA/perception_${TAG}_heldout.json" \
    > "$DATA/logs/perception_${TAG}_heldout.log" 2>&1
  "$PYW" "$EXP/perception_check.py" --set changed --seed "$SEED_C" --out "$DATA/perception_${TAG}_changed.json" \
    > "$DATA/logs/perception_${TAG}_changed.log" 2>&1
  echo "$(date '+%F %T') perception checks done" >> "$LOG"
}
stop_sim
echo "$(date '+%F %T') eval $TAG finished, sim stopped" >> "$LOG"
