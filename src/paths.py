"""Where this repository keeps its data and where it finds the pieces that are not part of it.

Every path can be changed with an environment variable.
  OAC_DATA_DIR             runs, regression results, logs and caches (default: <repo>/data, not in git)
  LW_COFFEE_ASSETS         the Lightwheel coffee assets (default: <repo>/assets/lightwheel_coffee, not in git,
                           fetch them with scripts/download_lw_coffee_assets.py)
  OPENARM_GUI_DIR          a checkout of the OpenarmGUI repository. Only the real-robot mode needs it.
  OPENARM_DESCRIPTION_DIR  a checkout of enactic/openarm_description. Only experiments/calibrate_gripper.py and
                           scripts/convert_v2_usd.py need it.
  OAC_WEB_PYTHON           the Python that runs the MCP server for the Claude Code backend (default: this Python)
"""
import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SRC)
DATA = os.path.abspath(os.environ.get('OAC_DATA_DIR') or os.path.join(REPO, 'data'))
ASSETS = os.path.join(REPO, 'assets')
LW_COFFEE_ASSETS = os.environ.get('LW_COFFEE_ASSETS') or os.path.join(ASSETS, 'lightwheel_coffee')
OPENARM_GUI_DIR = os.environ.get('OPENARM_GUI_DIR', '')
OPENARM_DESCRIPTION_DIR = os.environ.get('OPENARM_DESCRIPTION_DIR', '')
WEB_PYTHON = os.environ.get('OAC_WEB_PYTHON') or sys.executable
