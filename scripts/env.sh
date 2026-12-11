# Paths and Python environments of this repository, sourced by the shell scripts. Override any of them in the environment.
#   ISAAC_PYTHON   python of the Isaac Lab environment (Isaac Sim 5.0, Isaac Lab 2.3), runs src/sim_server.py
#   WEB_PYTHON     python with requirements-web.txt installed, runs src/web_app.py and the experiment clients
#   OAC_DATA_DIR   runs, regression results, logs and caches (default: <repo>/data)
#   OAC_LOWPRIO    wrapper for the Isaac process (default: scripts/lowprio.sh, lower CPU priority, optional memory cap)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$REPO/src"
DATA="${OAC_DATA_DIR:-$REPO/data}"
ISAAC_PYTHON="${ISAAC_PYTHON:-python}"
WEB_PYTHON="${WEB_PYTHON:-python3}"
LOWPRIO="${OAC_LOWPRIO:-$REPO/scripts/lowprio.sh}"
export OAC_DATA_DIR="$DATA"
mkdir -p "$DATA/logs" "$DATA/pids"
