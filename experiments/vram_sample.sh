#!/usr/bin/env bash
# Samples GPU memory twice a second until killed (used for the VRAM numbers in DOCS/README_zh.md).
#   bash vram_sample.sh out.csv &      ...      kill $!
# Columns: unix time, total used MiB of the GPU, then pid:MiB of every compute process (separated by ;).
out=${1:?output csv}
echo "t,total_mib,apps" > "$out"
while true; do
  tot=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d ' ' | tr ',' ':' | tr '\n' ';')
  echo "$(date +%s.%N),$tot,$apps" >> "$out"
  sleep 0.5
done
