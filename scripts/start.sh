#!/usr/bin/env bash
# Starts the agentic coffee demo (simulation only): the Isaac coffee world and the web page.
#   ISAAC_PYTHON=<Isaac Lab python> WEB_PYTHON=<web python> bash scripts/start.sh    then open http://127.0.0.1:8780
#   bash scripts/stop.sh                                                              ends both
# The Isaac process takes a GPU lock (one Isaac process at a time), runs through scripts/lowprio.sh and is killed
# after R9_MAX_S seconds (default 3 h). It ends by itself after 1 h without requests.
# R9_OVERVIEW=1 adds the 960x600 scene camera (for exports and videos, more VRAM). By default only the three onboard
# 320x240 cameras render and the page draws the scene itself (three.js, streamed poses).
set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
SIM_PORT=${R9_SIM_PORT:-8771}
WEB_PORT=${R9_WEB_PORT:-8780}
RUN=$DATA/pids

if curl -s --max-time 2 "http://127.0.0.1:$SIM_PORT/health" | grep -q '"ready": true'; then
  echo "simulation already running on port $SIM_PORT"
else
  echo "starting the Isaac coffee world (waits for the GPU lock if another Isaac job of this repo runs) ..."
  cd "$SRC" || exit 1
  OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OAWM_MEM_MAX=${OAWM_MEM_MAX:-10G} \
    OAWM_MIN_FREE_MB=${OAWM_MIN_FREE_MB:-6000} \
    nohup flock -w 3600 "$DATA/isaac_gpu.lock" "$LOWPRIO" \
    timeout -s KILL "${R9_MAX_S:-10800}" "$ISAAC_PYTHON" sim_server.py --headless --port "$SIM_PORT" \
    --overview "${R9_OVERVIEW:-0}" > "$DATA/logs/sim_server.log" 2>&1 &
  echo $! > "$RUN/sim_flock.pid"
fi

if curl -s --max-time 2 "http://127.0.0.1:$WEB_PORT/api/config" > /dev/null; then
  echo "web page already running on port $WEB_PORT"
else
  cd "$SRC" || exit 1
  PYTHONDONTWRITEBYTECODE=1 nohup "$WEB_PYTHON" web_app.py --port "$WEB_PORT" --sim "http://127.0.0.1:$SIM_PORT" \
    > "$DATA/logs/web_app.log" 2>&1 &
  echo $! > "$RUN/web.pid"
fi

for i in $(seq 1 360); do
  if curl -s --max-time 2 "http://127.0.0.1:$SIM_PORT/health" | grep -q '"ready": true'; then
    echo "ready: open http://127.0.0.1:$WEB_PORT"
    exit 0
  fi
  sleep 5
done
echo "the simulation is not ready after 30 min, see $DATA/logs/sim_server.log (the page runs anyway)"
