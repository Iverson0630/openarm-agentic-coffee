"""The lab's own code for the real-robot mode, read-only from the OpenarmGUI repository (simulation only).

Loaded by file path (no write into the repository, bytecode writing off):
  openarm/shared/openarm_kin.py   forward kinematics, the grasp point (TCP_OFFSET), the IK step
  openarm/shared/trajectory.py    the planner behind move_to and execute_trajectory (limits, refusals, 20 ms ticks)
  openarm/shared/i18n.py          tx(), the GUI's message table switch
  openarm/gui/lang_en.py          the English message table (the GUI starts in English since commit 929165b)
The tool server openarm_mcp.py and api_agent.py are only parsed (real_specs.py).

Why by file path. The isaac50 environment has openarm_isaac_lab installed as a package named "openarm", which
shadows the lab's "openarm" package. trajectory.py imports "openarm.shared.openarm_kin" and "openarm.shared.i18n"
by their full names, so those two are registered in sys.modules under exactly these names before trajectory.py
loads. Neither "openarm" nor "openarm.shared" is touched.

Frames. The lab's robot frame is the world frame of its v2.urdf (body column base at the origin). The Isaac robot is
converted from the same URDF (openarm_description v2.0, all 21 joints identical, checked 2026-12-07) and stands at
the world origin. probe_real.py measured 0.0 mm and 0.045 deg between the lab's ee_base_link and PhysX's over 24
random arm poses (DOCS/probe/real_probe.json), so no frame offset is applied.
"""
import hashlib
import importlib.util
import os
import sys

from real_specs import AVAILABLE, LAB_GUI

if not AVAILABLE:
    raise ImportError('the real-robot mode needs a checkout of OpenarmGUI, set OPENARM_GUI_DIR to its folder')

LAB_FILES = ('openarm/shared/openarm_kin.py', 'openarm/shared/trajectory.py', 'openarm/shared/i18n.py',
             'openarm/gui/lang_en.py', 'openarm/assets/v2.urdf', 'openarm/gui/assistant/openarm_mcp.py',
             'openarm/gui/assistant/claude_bridge.py', 'openarm/gui/assistant/api_agent.py',
             'openarm/robot/server.py', 'openarm/gui/camera/stereo_depth.py', 'openarm/gui/camera/camera_depth.py')


def _load(name, rel):
    mod = sys.modules.get(name)
    if mod is not None and str(getattr(mod, '__file__', '')).startswith(LAB_GUI):
        return mod
    path = os.path.join(LAB_GUI, rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = prev
    return mod


i18n = _load('openarm.shared.i18n', 'openarm/shared/i18n.py')
openarm_kin = _load('openarm.shared.openarm_kin', 'openarm/shared/openarm_kin.py')
trajectory = _load('openarm.shared.trajectory', 'openarm/shared/trajectory.py')
_lang_en = _load('_r9_lab_lang_en', 'openarm/gui/lang_en.py')
EN = _lang_en.EN
i18n.install('en', EN)
i18n.set_lang('en')            # the GUI's default language. OPENARM_LANG in the environment would still win
tx = i18n.tx
Robot = openarm_kin.Robot
rot = openarm_kin.rot
ROBOT = Robot()
TCP_OFFSET = openarm_kin.TCP_OFFSET.copy()


def file_hashes():
    """sha1 (first 12 hex digits) of every lab file loaded, parsed or mirrored."""
    out = {}
    for rel in LAB_FILES:
        try:
            with open(os.path.join(LAB_GUI, rel), 'rb') as f:
                out[rel] = hashlib.sha1(f.read()).hexdigest()[:12]
        except OSError:
            out[rel] = None
    return out
