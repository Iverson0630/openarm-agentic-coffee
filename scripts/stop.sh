#!/usr/bin/env bash
# Stops the demo started by scripts/start.sh (only its own processes).
set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
RUN=$DATA/pids
SIM_PORT=${R9_SIM_PORT:-8771}
curl -s --max-time 5 -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:$SIM_PORT/shutdown" > /dev/null \
  && echo "asked the simulation to end"
for i in $(seq 1 30); do
  pgrep -u "$(id -u)" -f "sim_server.py --headless --port $SIM_PORT" > /dev/null || break
  sleep 1
done
for pid in $(pgrep -u "$(id -u)" -f "sim_server.py --headless --port $SIM_PORT"); do
  if grep -a -q sim_server.py "/proc/$pid/cmdline" 2>/dev/null; then kill -9 "$pid" && echo "killed simulation pid $pid"; fi
done
if [ -f "$RUN/web.pid" ]; then
  pid=$(cat "$RUN/web.pid")
  if grep -a -q web_app.py "/proc/$pid/cmdline" 2>/dev/null; then kill "$pid" && echo "stopped web page pid $pid"; fi
  rm -f "$RUN/web.pid"
fi
rm -f "$RUN/sim_flock.pid"
