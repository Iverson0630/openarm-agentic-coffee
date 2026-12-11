#!/usr/bin/env bash
# Runs a heavy job with lower CPU priority and, where systemd user scopes exist, in its own scope with a memory cap,
# so that running out of memory ends this job first and not the desktop session.
#   lowprio.sh <command> [args...]
#   OAWM_MEM_MAX=10G       memory cap of the scope (default 7G)
#   OAWM_MIN_FREE_MB=6000  wait (up to OAWM_MAX_WAIT_S, default 900 s) until MemAvailable >= N MB before starting
if [ -z "${OAWM_SCOPED:-}" ] && command -v systemd-run >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
  need=${OAWM_MIN_FREE_MB:-4000}; t0=$(date +%s)
  while [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -lt "$need" ] && [ $(( $(date +%s) - t0 )) -lt "${OAWM_MAX_WAIT_S:-900}" ]; do sleep 5; done
  export OAWM_SCOPED=1
  exec systemd-run --user --scope --quiet --collect -p OOMPolicy=continue -p MemoryMax="${OAWM_MEM_MAX:-7G}" -p MemorySwapMax=0 -- "$0" "$@"
fi
echo 800 > /proc/$$/oom_score_adj 2>/dev/null
exec nice -n 5 "$@"
