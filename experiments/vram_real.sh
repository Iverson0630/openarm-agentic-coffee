#!/usr/bin/env bash
# VRAM of the real-robot mode with and without the head camera's right eye (simulation only, development tool).
#   bash vram_real.sh 1     right eye on  (R9_STEREO=1, the default)
#   bash vram_real.sh 0     right eye off
# Starts sim_server.py (no scene camera) through the GPU lock, samples nvidia-smi every 0.5 s (vram_sample.sh) while
# it switches to the real mode and runs one scripted pick and place, then ends the server it started.
# Output: data/vram/vram_real_stereo<N>.csv and simpid_real_stereo<N>.txt
set -u
N=${1:?1 or 0}
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../scripts/env.sh"
HERE=$SRC
EXP=$REPO/experiments
PORT=8771
mkdir -p "$DATA/vram"
CSV=$DATA/vram/vram_real_stereo$N.csv
bash "$EXP/vram_sample.sh" "$CSV" &
SAMPLER=$!
cd "$HERE" || exit 1
OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OAWM_MEM_MAX=10G OAWM_MIN_FREE_MB=6000 R9_STEREO=$N \
  flock -w 1800 "$DATA/isaac_gpu.lock" "$LOWPRIO" timeout -s KILL 1500 \
  "$ISAAC_PYTHON" sim_server.py --headless --port $PORT --overview 0 \
  > "$DATA/logs/sim_server_vram_stereo$N.log" 2>&1 &
for i in $(seq 1 120); do
  curl -s --max-time 2 "http://127.0.0.1:$PORT/health" | grep -q '"ready": true' && break
  sleep 3
done
pgrep -u "$(id -u)" -f "sim_server.py --headless --port $PORT --overview 0" | head -1 > "$DATA/vram/simpid_real_stereo$N.txt"
PYTHONDONTWRITEBYTECODE=1 "$WEB_PYTHON" - <<EOF
import sys
sys.argv = ['x']
sys.path.insert(0, '$SRC')
sys.path.insert(0, '$EXP')
import reference_real as R
cam = R.HeadCam()
print(R.post('/mode', {'mode': 'real', 'locate_error_cm': 2.0, 'seed': 7}))
rec = R.pick_place(cam, 'left', (0.40, 0.03), (0.40, 0.13), 2.0)
print('pick_place success', rec.get('success'), 'wall', rec.get('wall_s'))
EOF
curl -s -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:$PORT/shutdown" > /dev/null
sleep 10
kill "$SAMPLER"
echo "wrote $CSV"
