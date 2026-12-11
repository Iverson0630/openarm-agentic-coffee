"""Harness of the real-robot mode: timing, compiled skills, task ledger, checker (client side, web environment).

Simulation only. The harness sits between the agent and the robot tools, as it would on the real robot: everything
it does goes through the lab's 12 tools on sim_server.py (/tool, mode real) plus two sensors of this coffee corner
(read_scale, and wait, which lets time pass). It never reads the simulator's ground truth for the agent. /truth is
read only for the hidden comparison of each check with the truth (false accepts and false rejects), which goes to a
log file the agent never sees.

Switches (one per component, recorded in run.json, set on the page and in the runner):
  skills       off | notes | compiled   notes = load_skill(name) reads notes from successful runs; compiled = also
                                         skill_pick / skill_place / skill_press, one call per motion segment
  ledger       off | on                 ledger_plan / ledger_read / ledger_check, statuses only set by checks
  checker      sensor | vlm             which checks the ledger may use: sensors and the green-light rule only, or
                                         also yes/no questions to a separate model (claude-haiku-5-5, low effort)
                                         that sees only camera pictures and sensor readings
  images       lab | head | min         pictures in tool results: as the lab's tools return them, head camera only,
                                         or none after motions (observe, look and locate keep theirs)
  image_width  int                      largest picture width given to the model (the lab default is 512)

Timing. Every reply carries wall_s (wall time of the whole call), sim_dt (simulated time that passed inside the
robot tools of the call: motion and waits), checker_s (wall time of model calls of the checker) and the number of
inner tool calls. Completion time of a run = model wall time + sim_dt + checker_s, where model wall time = run wall
time - all tool wall time. The rest of the tool wall time is simulator overhead and is left out.
"""
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np

import real_specs as RS

HERE = os.path.dirname(os.path.abspath(__file__))
NOTES_DIR = os.path.join(HERE, 'skills')
DEFAULT_SWITCHES = {'park': 'off', 'skills': 'off', 'ledger': 'off', 'checker': 'sensor', 'images': 'lab', 'image_width': 512}
GENERAL_MODES = ('general', 'general_p3', 'general_p3b')   # general_p3: the frozen phase-3 skills, for comparisons
SWITCH_CHOICES = {'park': ('off', 'start', 'always'),
                  'skills': ('off', 'notes', 'compiled', 'general', 'general_p3', 'general_p3b'), 'ledger': ('off', 'on'), 'checker': ('sensor', 'vlm'),
                  'images': ('lab', 'head', 'min')}
CHECKER_MODEL = 'claude-haiku-5-5'

# numbers of the skills, from the scripted reference of 2026-12-07 (DOCS/README_zh.md, 真机模式)
CUPS = {'mug': {'radius': 0.026, 'height': 0.061}, 'paper_cup': {'radius': 0.038, 'height': 0.090}}
PAD = 0.048            # cup axis beyond the lab's grasp point in a side grasp (held at 4.5 to 5.5 cm)
GRIP_BELOW_TOP = 0.026 # grasp point this far below the rim
PRE_BACK = 0.08        # pre-grasp: this far back along the fingers
TIP = 0.060            # closed fingertips beyond the grasp point
APPROACH_YAWS = (0.0, 20.0, -20.0, 35.0, -35.0)
PRESS_POSES = ((5.0, 20.0), (10.0, 25.0), (15.0, 15.0))   # fingers up, to the left (deg), left arm
# Aim correction of the press, from 13 presses at locate error 0 with the aim moved in robot y and z
# (data/harness_press_calibration.json): the machine started for y and z offsets from -12 to +4 mm and not
# at +8 or +12 mm, so the fingertips touch about 4 mm up and left of where the closed-fingertip point aims. Aim 5 mm
# lower and to the right of the measured button.
PRESS_AIM_CORR = np.array([0.0, -0.005, -0.005])
PRESS_STEP = 0.006     # spacing of the search presses around the first one
SPEED = {'approach': 10, 'advance': 4, 'lift': 6, 'carry': 8, 'lower': 3, 'retreat': 6}   # cm/s, lab cap 15
LONG_CARRY_M = 0.15    # carries longer than this go at 5 cm/s
CARRY_CLEAR_M = 0.10   # the cup's bottom this high above the target surface while carrying: with 4 cm the carried mug
                       # hit the cream mug (5.4 cm tall) on the way to the scale and was knocked out (2026-12-07)
# skill_place with watch_scale: lower in 1 cm steps, stop at the first sign of contact. Contact = the scale reading rose
# by CONTACT_G or more, or the grasp point lags its setpoint CONTACT_LAG_CM more than in free air (the move's reply
# gives that lag on the lab's arm too), or the reply says stopped_short. Lowest step 2 cm below the measured surface.
# Not kept (2026-12-07): on S1-S4 the hand still met the paper cup about 7 cm above the scale and knocked it over in
# 4 of 4 runs (83 deg; without it 30 to 83 deg), and the free-air lag alone varied 0.2 to 1.5 cm. Off by default; not
# in the agent's tool description. Only the runner reaches it (regress_real.py --watch-scale 1).
LOWER_STEP_M = 0.01
CONTACT_LAG_CM = 0.6
CONTACT_G = 20.0
# Rim guard of skill_pick (2026-12-08, after the LLM run on P1 put its rim points 2.3 cm below the rim). Three table
# pixels beside the cup are measured in the same locate call as the rim. The session bias of locate is common to all
# points and cancels in rim - table. The per-point noise does not: 0.5 L RMS in 3D, so 0.29 L per axis (0.58 cm at
# L = 2 cm), and the difference of one rim point and one table point has 0.82 cm standard deviation (less when several
# are averaged). A rim less than RIM_MIN_ABOVE_TABLE_M above the table is refused: those points are on the cup's body or
# on the table. The grasp height is taken from the table and the cup's height, not from the rim, so a rim point that
# sits too low no longer drags the grasp down: the grasp uses the higher of the rim-based and the table-based height
# (see Skills.pick). Shortest cup on the table: the cream mug, 5.4 cm (rate of false refusals in DOCS/README_zh.md).
RIM_MIN_ABOVE_TABLE_M = 0.030
# Which rim guard skill_pick uses by default (the agent's sessions; the runner can override it per run):
#   'off'    the pick before 2026-12-08: no table point, grasp height from the rim
#   'table'  variant 1: refuse a rim < 3 cm above the table, grasp height from the table (floor_scripted_v5a/b)
#   'max'    variant 2: refuse the same, grasp at the higher of the rim-based and table-based heights (v6a/b)
# Keep rule of 2026-12-08 (regress_real.py): variant 2 failed it (low-rim test 2/6 = old 2/6, C1 +1.79 s from shifted
# locate draws); variant 1 passed it (4/6, 17/30 = the limit, largest rise +0.39 s) and is the default (coordinator).
RIM_GUARD = 'table'
# Start button (2026-12-08). In the head picture the machine shows two controls at the top of its front: the round
# start button (a grey ring with a cup icon, left, at about 0.10 of the picture width) and a flat horizontal bar (right,
# 0.16 to 0.20). Our light (red while idle, green while brewing; not part of the asset) sits at the right end of the bar,
# at about 0.229. So the start button is about 0.13 picture widths left of the light and the bar 0.03 to 0.07. In the
# LLM pass of 2026-12-08, 3 of 5 first presses went to the bar. A point less than LIGHT_BAR_U left of the light (or
# right of it), at the light's height, is refused before anything moves.
LIGHT_BAR_U = 0.095
LIGHT_ROW_V = 0.05
# Press back-off (2026-12-08). Normal contact ends a 6 cm push 3.0 to 3.6 cm short (stopped_short) or within 1.7 to
# 2.9 cm (floor runs); a lag above PRESS_JAM_CM means the hand is caught. The skill then takes the setpoint back to the
# hand by backing off along the fingers in steps of PRESS_BACK_STEP_CM, and stops if a step is blocked. In the LLM pass
# the old skill went on to the next spot or to the ready pose from such a state, and 4 runs ended in a simulator
# failure (hand jammed in the machine).
PRESS_MAX = 3
PRESS_JAM_CM = 6.0
PRESS_BACK_STEP_CM = 3.0
PRESS_NORMAL_CM = 3.6      # a push that ends at most this far from its setpoint touched the button panel normally:
                           # it backs off in one move (as fast as before); larger lags back off in steps
# The left arm's ready pose (the start pose of this set-up): grasp point and finger direction. skill_press goes there
# first unless the hand is already there (a ready move from the ready pose still costs 0.25 s of robot time).
READY_LEFT_GP = np.array([0.391, 0.193, 0.824])
READY_LEFT_AXIS = np.array([0.429, -0.019, 0.903])

RIM_GUARD_MODES = ('off', 'table', 'max')
PICTURE_ASPECT = 4 / 3   # width / height of the head picture, 320 x 240 here (the lab's ZED is 16 / 9)


def light_pixel(image_path):
    """Where the machine's light is in a head picture: the centre of its strongly coloured pixels in the upper part of
    the picture (the machine's front), as fractions of the width and height, with the colour that dominates. Red
    while idle, green while brewing; for a few frames after the state changes the renderer blends the two, so any
    strong red, orange or green counts. None when fewer than 4 such pixels are seen."""
    try:
        from PIL import Image
        a = np.asarray(Image.open(image_path).convert('RGB'), dtype=np.int16)
    except Exception:
        return None
    h, w, _ = a.shape
    top = a[: int(0.35 * h)]
    r, g, b = top[..., 0], top[..., 1], top[..., 2]
    mx, mn = top.max(axis=2), top.min(axis=2)
    mask = (mx >= 160) & (mx - mn >= 70) & (b < mx)          # strong colour, not blue (the sky lines are grey)
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return None
    colour = 'green' if (g[ys, xs] > r[ys, xs]).mean() > 0.5 else 'red'
    return float(xs.mean() / (w - 1)), float(ys.mean() / (h - 1)), colour


def table_pixels(points):
    """Five pixels where the cup stands on the table, in the head picture (fractions, as for locate), from the rim
    points the agent gave (left end, right end, optional front). A plain table has no texture to measure (the table of
    this scene is one colour), but the edge where the cup's base meets the table has. A mug is about as tall in the
    picture as it is wide, so its base edge is about 0.8 to 0.95 widths below the rim's front point (measured
    2026-12-08). The pixels are a column below the front point from 0.3 to 1.3 widths, so the base edge is still crossed
    when the given points sit lower than the rim (2.3 cm low moves it about 0.35 widths up). Points on the plain table
    or the plain cup body are refused by locate; what is measured lies at the table's height (see table_height)."""
    ends = points[:2]
    u_l, u_r = min(p[0] for p in ends), max(p[0] for p in ends)
    w = max(u_r - u_l, 0.04)                     # the cup's width, in width fractions
    wv = w * PICTURE_ASPECT                      # the same length in height fractions
    v_r = sum(p[1] for p in ends) / len(ends)
    u_f, v_f = (points[2][0], points[2][1]) if len(points) > 2 else ((u_l + u_r) / 2, v_r + 0.3 * wv)
    clip = lambda x: round(min(max(x, 0.02), 0.98), 4)                  # noqa: E731
    return [[clip(u_f), clip(v_f + k * wv)] for k in (0.3, 0.55, 0.8, 1.05, 1.3)]


def table_height(zs):
    """The table under the measured table points: the lowest one. A column point that lands on the cup's lower body
    measures 1.6 to 1.9 cm above the table (2026-12-08, all six P layouts), so a median would drift up; the lowest of
    the 1 to 3 measured points is 0.3 to 0.5 cm low on average instead (noise). None if no point was measured."""
    zs = [z for z in zs if z is not None]
    return float(min(zs)) if zs else None


def resting_raised(truth, v):
    """A cup that stands on the scale or on the drip tray (raised surfaces), so above the table but not in a hand.
    Until 2026-12-07 20:40 only the height was compared, and a cup held 2 to 4 cm above the table, level with the scale
    top, counted as not held (checker_eval_v1, P4)."""
    b = v['bottom_m']
    ax = v.get('axis_xy', b[:2])
    for c, z in ((truth.get('scale_center_xy'), truth.get('scale_top_z')), (truth.get('spout_xy'), truth.get('tray_z'))):
        if c and z is not None and math.dist(ax, c) < 0.06 and abs(b[2] - z) < 0.01:
            return True
    return False


def truth_snapshot(truth):
    """The part of the ground truth a check is judged on, kept beside the hidden comparison for later checks."""
    keep = ('left_grasp_point_m', 'right_grasp_point_m', 'left_gripper_angle_rad', 'right_gripper_angle_rad',
            'scale_g_true', 'table_z', 'scale_top_z')
    out = {k: truth.get(k) for k in keep if k in truth}
    out['objects'] = {k: {f: v.get(f) for f in ('bottom_m', 'axis_xy', 'tilt_deg')}
                      for k, v in (truth.get('objects') or {}).items()}
    out['brew'] = truth.get('brew')
    out['fill_percent'] = truth.get('fill_percent')
    return out


def truth_relation(truth, kind, params=None):
    """Ground truth of a relation (sim only, for checks and for the runner's success test). None if unknown."""
    params = params or {}
    objs = truth.get('objects') or {}
    obj = params.get('object', 'mug_red')
    o = objs.get(obj)
    table_z = truth.get('table_z', 0.55)
    if kind in ('holding', 'released'):
        arm = params.get('arm', 'left')
        gp = truth.get(f'{arm}_grasp_point_m')
        if gp is None:
            return None
        # held: the fingers are not open (angle above -0.6 rad; open is -0.75, a held mug about -0.3) and some cup is
        # off the table, not standing on the scale or the drip tray, not lying on its side, and near the grasp point.
        # Without the first and the tilt condition a knocked-over paper cup next to an open hand counted as held
        # (floor_scripted_v2_pass2 and checker_eval_v2, S1 to S4, 2026-12-07).
        ang = truth.get(f'{arm}_gripper_angle_rad')
        closed = ang is None or ang > -0.6
        held = closed and any(v['bottom_m'][2] > table_z + 0.012 and not resting_raised(truth, v)
                              and (v.get('tilt_deg') or 0) < 45
                              and math.dist(v.get('axis_xy', v['bottom_m'][:2]), gp[:2]) < 0.10 for v in objs.values()
                              if 'axis_xy' in v)
        if kind == 'holding':
            return held
        return (truth.get(f'{arm}_gripper_angle_rad', 0.0) <= -0.3) and not held
    if kind == 'scale_reads':
        g = truth.get('scale_g_true')
        return None if g is None else params.get('min_g', 1) <= g <= params.get('max_g', 1e9)
    if kind == 'machine_brewing':
        return (truth.get('brew') or {}).get('state') == 'brewing'
    if kind == 'grasp_point_near':
        gp = truth.get(f"{params.get('arm', 'left')}_grasp_point_m")
        return None if gp is None else math.dist(gp, params.get('xyz_m', gp)) * 100 <= params.get('tol_cm', 2.0)
    if kind in ('within', 'upright', 'on_support') and params.get('object_xyz_m'):
        # the cup nearest to the point the check names (general predicates)
        ox, oy = params['object_xyz_m'][:2]
        cups = [(math.dist(v.get('axis_xy', v['bottom_m'][:2]), (ox, oy)), k) for k, v in objs.items()
                if k in ('mug_red', 'mug_cream', 'paper_cup')]
        if not cups:
            return None
        o = objs[min(cups)[1]]
        up = (o.get('tilt_deg') or 0) < 10
        if kind == 'upright':
            return up
        if kind == 'on_support':
            held = any(truth_relation(truth, 'holding', {'arm': s_}) for s_ in ('left', 'right'))
            return bool(up and not held)
        tx, ty = params.get('target_xyz_m', [9, 9])[:2]
        return bool(math.dist(o.get('axis_xy', o['bottom_m'][:2]), (tx, ty)) * 100 <= float(params.get('r_cm', 2.0)))
    if kind == 'state_changed':
        return (truth.get('brew') or {}).get('state') in ('brewing', 'done')
    if o is None:
        return None
    ax, b = o.get('axis_xy', o['bottom_m'][:2]), o['bottom_m']
    upright = o.get('tilt_deg', 0) < 10
    if kind in ('on_coaster', 'visual:on_coaster'):
        cx, cy, r = truth.get('coaster', (0.40, 0.40, 0.045))
        return upright and math.dist(ax, (cx, cy)) < r and abs(b[2] - table_z) < 0.01
    if kind in ('on_scale', 'visual:on_scale'):
        sc = truth.get('scale_center_xy')
        return bool(sc) and upright and abs(b[2] - truth.get('scale_top_z', 0)) < 0.01 and math.dist(ax, sc) < 0.03
    if kind in ('under_spout', 'visual:under_spout'):
        sp = truth.get('spout_xy')
        return bool(sp) and math.dist(ax, sp) < 0.03 and abs(b[2] - truth.get('tray_z', 0)) < 0.03
    if kind in ('upright', 'visual:upright'):
        return upright
    if kind in ('has_coffee', 'visual:has_coffee'):
        return (truth.get('fill_percent') or {}).get(obj, 0) >= 50
    return None


# ------------------------------------------------------------------------------------------------ transport
class SimClient:
    """The robot's tools over /tool (mode real). Logs every call it makes for a harness tool to inner_calls.jsonl."""

    def __init__(self, sim_url, run_dir=None, tag_prefix='h'):
        self.sim, self.run_dir, self.prefix = sim_url, run_dir, tag_prefix
        self.k = 0
        self.parent = None
        self.acc = None          # accumulates sim time and wall time of the inner calls of one harness tool

    def _post(self, path, body, timeout=900):
        req = urllib.request.Request(self.sim + path, data=json.dumps(body).encode(), method='POST',
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def tool(self, name, args=None, tag=None):
        self.k += 1
        tag = tag or f'{self.prefix}_{self.k:04d}_{name}'
        t0 = time.time()
        try:
            res = self._post('/tool', {'name': name, 'args': args or {}, 'tag': tag, 'mode': 'real'})
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as e:
            res = {'ok': False, 'text': f'NOT AVAILABLE: the simulation does not answer ({type(e).__name__})',
                   'content': [], 'pictures': {}}
        res['wall_s'] = round(time.time() - t0, 3)
        st, en = res.get('sim_t_start'), res.get('sim_t_end')
        res['sim_dt'] = round(en - st, 4) if st is not None and en is not None else 0.0
        if self.acc is not None:
            self.acc['sim_dt'] += res['sim_dt']
            self.acc['inner'] += 1
            self.acc['last'] = res
            self.acc.setdefault('t0', st)
            self.acc['t1'] = en
            if self.run_dir:
                try:
                    with open(os.path.join(self.run_dir, 'inner_calls.jsonl'), 'a') as f:
                        txt = first_text(res) or ''
                        js = as_json(txt) or {}
                        verdict = js.get('result') or next((v.get('result') for v in js.values()
                                                            if isinstance(v, dict) and v.get('result')), None)
                        f.write(json.dumps({'parent': self.parent, 'name': name, 'args': args, 'ok': res.get('ok'),
                                            'wall_s': res['wall_s'], 'sim_t_start': st, 'sim_t_end': en,
                                            'result': verdict, 'text': txt[:1500]}, ensure_ascii=False) + '\n')
                except OSError:
                    pass
        return res

    def truth(self):
        """Ground truth (privileged). Only for the hidden comparison and the runner, never for the agent."""
        try:
            return self._post('/truth', {}, timeout=60).get('truth') or {}
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            return {}


def first_text(res):
    for c in res.get('content') or []:
        if c.get('type') == 'text':
            return c.get('text', '')
    return res.get('text', '')


def as_json(text):
    try:
        return json.loads(text) if text and text.lstrip().startswith('{') else None
    except ValueError:
        return None


def refused(text):
    return (text or '').startswith(('NOT DONE', 'NOT AVAILABLE', 'INVALID_JSON'))


# ------------------------------------------------------------------------------------------------ geometry
def hand_R(arm, state):
    a = state['arms'][arm]
    q = [math.radians(a['goal_deg'][f'joint{i}']) for i in range(1, 8)]   # the lab's planner starts from the goal
    import real_lab as L               # the lab's kinematics, loaded only when the real-robot mode runs
    return L.ROBOT.tcp(arm, q)[1]


def target_R(R_cur, d):
    """Hand rotation with the fingers along d and the pinch axis as level as possible, nearest to the current one."""
    z = -np.asarray(d, float) / np.linalg.norm(d)
    y0 = R_cur[:, 1]
    best = None
    for s in (1.0, -1.0):
        y = s * np.array([0.0, 1.0, 0.0])
        y = y - z * (z @ y)
        y /= np.linalg.norm(y)
        if best is None or y @ y0 > best[0]:
            best = (y @ y0, y)
    y = best[1]
    return np.stack([np.cross(y, z), y, z], 1)


def rpy_between(R_cur, R_des):
    M = R_des @ R_cur.T
    pitch = math.asin(max(-1.0, min(1.0, -M[2, 0])))
    return [round(math.degrees(a), 2) for a in (math.atan2(M[2, 1], M[2, 2]), pitch, math.atan2(M[1, 0], M[0, 0]))]


def tracking_cm(verdict):
    """The grasp point's distance from its setpoint in a move's result ("within 1.4 cm", "stopped_short: 3.1 cm")."""
    m = re.search(r'grasp point (?:within )?([0-9.]+) cm', verdict or '')
    return float(m.group(1)) if m else 0.0


def horizontal(yaw_deg):
    a = math.radians(yaw_deg)
    return np.array([math.cos(a), math.sin(a), 0.0])


def green_light(image_path):
    """The machine's start light is green while it brews. Counts saturated green pixels in a head picture."""
    try:
        from PIL import Image
        a = np.asarray(Image.open(image_path).convert('RGB'), dtype=np.int16)
    except Exception:
        return None
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    # the lit light renders pale green (about 150, 250, 195); the green coaster is far less saturated (G - R about 35)
    n = int(((g >= 200) & (g - r >= 60) & (g - b >= 35)).sum())
    return n


# ------------------------------------------------------------------------------------------------ compiled skills
class Skills:
    """Motion segments compiled from the scripted reference. Only the lab's tools and their replies are used."""

    def __init__(self, sim):
        self.sim = sim
        self.held = {}           # arm -> cup geometry of the last skill_pick: radius, height, grip height above bottom
        self.rim_guard = RIM_GUARD   # 'off', 'table' or 'max' (see RIM_GUARD)

    # ---------------------------------------------------------------- helpers
    def T(self, tool_name, **args):
        res = self.sim.tool(tool_name, args)
        txt = first_text(res)
        return res, txt, as_json(txt)

    def state(self):
        _r, txt, js = self.T('get_robot_state')
        return js

    def measure(self, points):
        res, txt, js = self.T('locate', points=[list(map(float, p)) for p in points])
        if not js:
            return [], txt
        out = []
        for p in js.get('points', []):
            out.append(np.array(p['xyz_m']) if 'xyz_m' in p else None)
        return out, txt

    def measure_surface(self, points):
        """A flat target (coaster, scale top, drip tray): measure the given points; for every point that locate refuses
        (a plain surface has no texture) measure 8 pixels on a ring of about 12 px around it instead. Returns the
        target position (mean xy of the accepted points) and the surface height (their median z)."""
        meas, txt = self.measure(points)
        got = [m for m in meas if m is not None]
        refused_pts = [p for p, m in zip(points, meas) if m is None]
        if refused_pts:
            ring = []
            for p in refused_pts:
                for k in range(8):
                    a = 2 * math.pi * k / 8
                    ring.append([min(max(p[0] + 0.0375 * math.cos(a), 0.0), 1.0), min(max(p[1] + 0.05 * math.sin(a), 0.0), 1.0)])
            for i in range(0, len(ring), 8):
                m2, _t = self.measure(ring[i:i + 8])
                ok = [m for m in m2 if m is not None]
                if len(ok) >= 3:
                    z = float(np.median([m[2] for m in ok]))
                    ok = [m for m in ok if abs(m[2] - z) < 0.015]          # the surface, not things standing on it
                    got.append(np.array([np.mean([m[0] for m in ok]), np.mean([m[1] for m in ok]), z]))
        if not got:
            return None, None, txt
        tgt = np.mean([g[:2] for g in got], axis=0)
        return tgt, float(np.median([g[2] for g in got])), txt

    @staticmethod
    def result(js, arm):
        if not js:
            return ''
        if arm in js and isinstance(js[arm], dict):
            return js[arm].get('result') or ''
        return js.get('result') or ''

    def move(self, arm, target, speed, rpy=None, gripper=None):
        body = {k: float(v) for k, v in target.items()}
        if rpy is not None:
            body['rpy_deg'] = rpy
        if gripper is not None:
            body['gripper'] = gripper
        res, txt, js = self.T('move_to', **{arm: body, 'speed_cm_s': speed})
        return (not refused(txt)), self.result(js, arm) or txt[:200], res

    def views(self, arm):
        res = self.sim.acc['last'] if self.sim.acc and self.sim.acc.get('last') else {}
        _r, _t, _j = self.T('look', slots=[1, 2 if arm == 'left' else 3], max_width=512)
        return _r

    # ---------------------------------------------------------------- skill_pick
    def pick(self, points, arm=None, cup='mug', lift_cm=6.0, axis_xyz=None):
        log = []
        geo = CUPS.get(cup, CUPS['mug'])
        r = geo['radius']
        if axis_xyz is not None:          # a cup whose place is known already (e.g. set down by skill_place)
            try:
                axis, top = np.array([float(axis_xyz[0]), float(axis_xyz[1])]), float(axis_xyz[2])
            except (TypeError, ValueError, IndexError):
                return False, 'NOT DONE: axis_xyz_m must be [x, y, rim height] in metres', log, None
            log.append(f'cup axis given: ({axis[0]:.3f}, {axis[1]:.3f}) m, rim at z {top:.3f} m')
            return self._grasp(axis, top, geo, arm, lift_cm, log)
        if not isinstance(points, list) or not 2 <= len(points) <= 3 or not all(
                isinstance(p, (list, tuple)) and len(p) == 2 for p in points):
            return False, ('NOT DONE: give 2 or 3 points on the rim in the head picture: its left end, its right end '
                           'and, if you can, its front point (nearest the robot)'), log, None
        tab_px = table_pixels(points) if self.rim_guard in ('table', 'max') else []
        meas_all, txt = self.measure(list(points) + tab_px)     # one locate call: rim and the table beside the cup
        meas, tab = meas_all[:len(points)], meas_all[len(points):]
        meas += [None] * (len(points) - len(meas))
        left, right = meas[0], meas[1]
        front = meas[2] if len(meas) > 2 else None
        got = [m for m in meas if m is not None]
        log.append(f'locate: {len(got)} of {len(points)} rim points measured')
        if not got:
            return False, (f'NOT DONE: locate measured none of the rim points ({txt[:160]}). Mark points on the cup '
                           'itself, not the background.'), log, None
        table = table_height([m[2] for m in tab if m is not None]) if tab else None
        rim_z = float(np.mean([g[2] for g in got]))
        if table is not None:
            h = rim_z - table
            log.append(f'table beside the cup at z {table:.3f} m ({sum(m is not None for m in tab)} of {len(tab)} '
                       f'points); rim {h * 100:.1f} cm above it')
            if h < RIM_MIN_ABOVE_TABLE_M:
                return False, (f'NOT DONE: the rim points are only {h * 100:.1f} cm above the table beside the cup (a '
                               f'mug rim is 5 to 6 cm up, a paper cup 9 cm). They are probably on the side of the cup '
                               'or on the table. Point at the top edge of the rim: its left end and its right end, '
                               'where the rim meets what is behind it, and its front point. Nothing moved.'), log, None
        elif tab:
            log.append('the table beside the cup was not measured; grasp height from the rim')
        ref = np.mean([g[:2] for g in got], axis=0)           # view direction from the head (above the column base)
        v = ref / max(1e-6, np.linalg.norm(ref))
        perp = np.array([-v[1], v[0]])                         # to the left of the view direction
        if left is not None and right is not None:
            axis = (left[:2] + right[:2]) / 2
        elif front is not None:
            axis = front[:2] + r * v
        elif left is not None:
            axis = left[:2] - r * perp
        else:
            axis = right[:2] + r * perp
        if table is not None:
            # The higher of the two grasp heights: from the rim, and from the table plus the cup's height. A rim
            # point that sits too low no longer drags the grasp down, and a good rim is not lowered by the table
            # value, which is the lowest of 1 to 3 noisy points and so reads 0.3 to 0.5 cm low on average. With the
            # table value alone (floor_scripted_v5a/b) P5's grasp went 0.6 cm lower than before and closed on nothing.
            top_rim, top_table = rim_z + 0.003, table + geo['height']
            top = max(top_rim, top_table) if self.rim_guard == 'max' else top_table
            bottom = table
            log.append(f'cup axis ({axis[0]:.3f}, {axis[1]:.3f}) m, rim measured at z {rim_z:.3f} m; grasp point at z '
                       f'{top - GRIP_BELOW_TOP:.3f} m (from the {"table" if top_table > top_rim else "rim"}; '
                       f'{(top - GRIP_BELOW_TOP - table) * 100:.1f} cm above the table)')
        else:
            top, bottom = rim_z + 0.003, None
            log.append(f'cup axis ({axis[0]:.3f}, {axis[1]:.3f}) m, rim at z {top:.3f} m')
        return self._grasp(axis, top, geo, arm, lift_cm, log, bottom)

    def _grasp(self, axis, top, geo, arm, lift_cm, log, bottom=None, yaws=None, via=False):
        arm = arm if arm in ('left', 'right') else ('left' if axis[1] >= 0 else 'right')
        grip_z = top - GRIP_BELOW_TOP
        st = self.state()
        R0 = hand_R(arm, st)
        chosen = None
        for yaw in (yaws or APPROACH_YAWS):
            d = horizontal(yaw)
            pre = np.array([axis[0], axis[1], grip_z]) - (PAD + PRE_BACK) * d
            gz = float(st['arms'][arm]['grasp_point_m'][2])
            if via and gz > pre[2] + 0.05:     # general skills: over the pre-grasp point at the hand's height, then
                above = np.array([pre[0], pre[1], gz])          # straight down (a slanted way in swept a paper cup)
                ok, res_txt, _ = self.move(arm, dict(zip('xyz', above)), SPEED['approach'],
                                           rpy_between(R0, target_R(R0, d)), gripper=1)
                log.append(f'over the approach point (yaw {yaw:+.0f}): {res_txt[:100]}')
                if ok:
                    ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre)), SPEED['approach'])
                    log.append(f'down to the approach point: {res_txt[:120]}')
                    if ok:
                        chosen = (yaw, d)
                        break
                    continue
            ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre)), SPEED['approach'], rpy_between(R0, target_R(R0, d)),
                                       gripper=1)
            log.append(f'approach yaw {yaw:+.0f}: {res_txt[:120]}')
            if ok:
                chosen = (yaw, d)
                break
        if chosen is None:
            return False, 'NOT DONE: every approach was refused (out of reach). Try the other arm.', log, arm
        yaw, d = chosen
        # second try 1.2 cm deeper: "closed on nothing" means the cup stands further away than measured
        for depth in (PAD, PAD - 0.012):
            g = np.array([axis[0], axis[1], grip_z]) - depth * d
            ok, res_txt, _ = self.move(arm, dict(zip('xyz', g)), SPEED['advance'])
            log.append(f'advance to {depth * 100:.1f} cm before the axis: {res_txt[:120]}')
            if 'stopped_short' in res_txt:   # the hand presses on the cup or the table: back off 1.5 cm first
                g = g - 0.015 * d
                ok, res_txt, _ = self.move(arm, dict(zip('xyz', g)), SPEED['advance'])
                log.append(f'blocked, backed off 1.5 cm: {res_txt[:80]}')
            _r, txt, js = self.T('set_gripper', arm=arm, open_fraction=0.0)
            verdict = self.result(js, arm)
            log.append(f'close: {verdict[:140]}')
            if 'HOLDING' in verdict:
                break
            self.T('set_gripper', arm=arm, open_fraction=1.0)
        else:
            self.move(arm, dict(zip('xyz', np.array([axis[0], axis[1], grip_z]) - (PAD + PRE_BACK) * d)), SPEED['retreat'])
            return False, 'NOT DONE: the gripper closed on nothing twice; the hand backed off. Check the points.', log, arm
        lifted = 0.0
        for dz in (lift_cm / 100.0, 0.03):
            ok, res_txt, res = self.move(arm, {'z': grip_z + dz}, SPEED['lift'])
            log.append(f'lift {dz * 100:.0f} cm: {res_txt[:140]}')
            if ok:
                lifted = dz
                break
        self.held[arm] = {'radius': geo['radius'], 'height': geo['height'], 'grip_above_bottom': geo['height'] - GRIP_BELOW_TOP,
                          'pad': PAD, 'yaw': yaw}
        if lifted == 0.0:
            return False, 'NOT DONE: the cup is held but every lift was refused here; lift it with the lab tools.', log, arm
        holding = 'HOLDING' in res_txt
        if holding:                       # still held a moment later? (a grasp near the fingertips can slip)
            st2 = self.state()
            holding = bool(((st2 or {}).get('arms', {}).get(arm, {}).get('gripper') or {}).get('holding'))
        if not holding:
            return False, 'NOT DONE: the cup slipped out while lifting (gripper closed on nothing).', log, arm
        bottom = top - 0.003 - geo['height'] if bottom is None else bottom
        return True, (f'picked: {arm} arm holds the cup, lifted {lifted * 100:.0f} cm. Before the pick its axis was at '
                      f'[{axis[0]:.3f}, {axis[1]:.3f}] m and its bottom (the table) at z {bottom:.3f} m'), log, arm

    # ---------------------------------------------------------------- skill_place
    def _lower_in_steps(self, arm, rest_z, log):
        """Lower the held cup in 1 cm steps until the first sign of contact (see LOWER_STEP_M). rest_z is the grasp
        point height with the cup bottom on the measured surface. After a stop on the hand's lag the arm is set to
        where the hand stopped, so it no longer presses. Returns (cup bottom above the measured surface in m, why)."""
        def grams():
            _r, _t, js = self.T('read_scale')
            g = (js or {}).get('grams')
            return float(g) if isinstance(g, (int, float)) else None

        g0 = grams()
        z_cmd = float(self.state()['arms'][arm]['grasp_point_m'][2])
        lags, why, steps = [], None, 0
        while z_cmd - LOWER_STEP_M >= rest_z - 0.02 - 1e-6:
            z_cmd -= LOWER_STEP_M
            steps += 1
            ok, res_txt, _ = self.move(arm, {'z': z_cmd}, SPEED['lower'])
            lag = tracking_cm(res_txt)
            lags.append(lag)
            g = grams()
            if not ok:
                why = 'the planner refused the next step'
            elif 'stopped_short' in res_txt:
                why = f'the move stopped short ({lag:.1f} cm)'
            elif lag - min(lags) >= CONTACT_LAG_CM:
                why = f'the hand lagged {lag:.1f} cm behind its setpoint (free air {min(lags):.1f} cm)'
            elif g0 is not None and g is not None and g - g0 >= CONTACT_G:
                why = f'the scale rose from {g0:.0f} to {g:.0f} g'
            if why:
                break
        gp = float(self.state()['arms'][arm]['grasp_point_m'][2])
        if why and 'scale' not in why:                 # the hand presses on something: stop pressing before opening
            self.move(arm, {'z': gp + 0.002}, SPEED['lower'])
        h = gp - rest_z
        why = why or 'no contact down to 2 cm below the measured surface'
        log.append(f'lower in {steps} steps of {LOWER_STEP_M * 100:.0f} cm: stopped with the cup bottom {h * 100:.1f} cm '
                   f'above the measured surface, because {why} (lag per step, cm: {lags})')
        return h, why

    def place(self, points=None, arm=None, retreat='back', target_xyz=None, watch_scale=False):
        log = []
        st = self.state()
        if arm not in ('left', 'right'):
            arm = next((a for a in ('left', 'right') if st['arms'][a]['gripper'].get('holding')), None)
        if arm is None:
            return False, 'NOT DONE: no hand holds anything (HOLDING); pick the cup first.', log, None
        if target_xyz is not None:
            try:
                tgt, surf = np.array([float(target_xyz[0]), float(target_xyz[1])]), float(target_xyz[2])
            except (TypeError, ValueError, IndexError):
                return False, 'NOT DONE: target_xyz_m must be [x, y, z of the surface] in metres', log, arm
            log.append('target given in the robot frame')
        else:
            if not isinstance(points, list) or not 1 <= len(points) <= 4:
                return False, 'NOT DONE: give 1 to 4 points on the surface where the cup should stand, or target_xyz_m', log, arm
            tgt, surf, txt = self.measure_surface(points)
            if tgt is None:
                return False, f'NOT DONE: locate measured none of the points or around them ({txt[:160]}).', log, arm
            log.append('target measured')
        geo = self.held.get(arm, {'grip_above_bottom': CUPS['mug']['height'] - GRIP_BELOW_TOP, 'pad': PAD})
        R0 = hand_R(arm, st)
        d_now = -R0[:, 2]
        d_now = np.array([d_now[0], d_now[1], 0.0]) / max(1e-6, math.hypot(d_now[0], d_now[1]))
        yaw_now = math.degrees(math.atan2(d_now[1], d_now[0]))
        log.append(f'target ({tgt[0]:.3f}, {tgt[1]:.3f}) m, surface z {surf:.3f} m')
        hover_z = surf + geo['grip_above_bottom'] + CARRY_CLEAR_M
        done = False
        cur = np.array(st['arms'][arm]['grasp_point_m'])
        shift = 0.0
        for dyaw in (0.0, 20.0, -20.0, 35.0, -35.0):
            d = horizontal(yaw_now + dyaw)
            rpy = None if dyaw == 0 else rpy_between(R0, target_R(R0, d))
            for shift in (0.0, 0.015, 0.03):        # a target at the edge of the reach: set the cup down a bit closer
                g = np.array([tgt[0], tgt[1], hover_z]) - (geo['pad'] + shift) * d
                # turning the hand while carrying swings the cup (held by friction only): slower then
                speed = 4 if rpy is not None else (5 if math.dist(cur, g) > LONG_CARRY_M else SPEED['carry'])
                ok, res_txt, res = self.move(arm, dict(zip('xyz', g)), speed, rpy)
                log.append(f'carry (yaw {dyaw:+.0f}, {shift * 100:.1f} cm closer): {res_txt[:120]}')
                if ok:
                    done = True
                    break
            if done:
                break
            shift = 0.0
            g = np.array([tgt[0], tgt[1], hover_z]) - geo['pad'] * d
            # around the refused stretch: one trajectory through a waypoint (up first, x first or y first)
            top_z = max(cur[2], g[2]) + 0.04
            for name, via in (('up', [cur[0], cur[1], top_z]), ('x first', [g[0], cur[1], top_z]),
                              ('y first', [cur[0], g[1], top_z])):
                wp_end = {'xyz_m': [float(v) for v in g]}
                if rpy is not None:
                    wp_end['rpy_deg'] = rpy
                _r, txt, js = self.T('execute_trajectory', arm=arm, waypoints=[{'xyz_m': [float(v) for v in via]}, wp_end],
                                     speed_cm_s=SPEED['carry'])
                res_txt = self.result(js, arm) or txt
                log.append(f'carry via {name} (yaw {dyaw:+.0f}): {res_txt[:120]}')
                if not refused(txt):
                    done = True
                    break
            if done:
                break
        if not done:
            return False, 'NOT DONE: carrying there was refused (out of reach); the cup is still held.', log, arm
        if 'HOLDING' not in res_txt:
            return False, 'NOT DONE: the cup was lost on the way (gripper closed on nothing).', log, arm
        note = ''
        if watch_scale:
            h, why = self._lower_in_steps(arm, surf + geo['grip_above_bottom'], log)
            note = f' Released with the cup bottom {h * 100:.1f} cm above the measured surface ({why}).'
            if h > 0.02:
                note += ' The hand met something before the cup reached the surface: check the cup and its neighbours.'
        else:
            ok, res_txt, _ = self.move(arm, {'z': surf + geo['grip_above_bottom'] + 0.006}, SPEED['lower'])
            log.append(f'lower: {res_txt[:140]}')
        _r, txt, js = self.T('set_gripper', arm=arm, open_fraction=1.0)
        log.append(f'open: {self.result(js, arm)[:100]}')
        if watch_scale:                                 # clear whatever is under the hand before pulling back
            ok, res_txt, _ = self.move(arm, {'z': float(self.state()['arms'][arm]['grasp_point_m'][2]) + 0.02},
                                       SPEED['lift'])
            log.append(f'lift 2 cm: {res_txt[:80]}')
        tgt = tgt - shift * d[:2]
        _r, txt, js = self.T('move_grasp_point', arm=arm, dz_cm=7.0, frame='gripper')
        log.append(f'back off: {(self.result(js, arm) or txt)[:100]}')
        if retreat == 'ready':
            self.T('go_to_pose', arm=arm, name='ready')
        self.held.pop(arm, None)
        rim = surf + geo.get('height', CUPS['mug']['height'])
        return True, (f'placed: the cup was set down and released, its axis at [{tgt[0]:.3f}, {tgt[1]:.3f}] m and its '
                      f'rim at z {rim:.3f} m (for skill_pick axis_xyz_m).{note}'), log, arm

    # ---------------------------------------------------------------- skill_press
    CAUGHT = ('NOT DONE: the hand got caught at the machine. The skill backed off what it could and stopped pushing (the '
              "arm's setpoint was moved to where the arm is). Do not drive this arm toward the machine with move_to or "
              'move_joints. First back it off along the fingers in small steps (move_grasp_point dz_cm 2, frame '
              'gripper), look at the pictures, then press again with a corrected point.')

    def _relieve(self, arm, log):
        """Stop pushing: move the arm's setpoint to where its joints are (move_joints, relative, the difference between
        the measured joints and the goal). The lab's hold keeps the setpoint, so it would keep pushing."""
        a = ((self.state() or {}).get('arms') or {}).get(arm) or {}
        q, goal = a.get('joints_deg') or {}, a.get('goal_deg') or {}
        deltas = {k: round(q[k] - goal[k], 2) for k in q if k in goal and abs(q[k] - goal[k]) > 0.2}
        if not deltas:
            return
        if max(abs(v) for v in deltas.values()) > 29.0:              # the lab's step cap is 30 deg per call
            deltas = {k: max(-29.0, min(29.0, v)) for k, v in deltas.items()}
        _r, txt, js = self.T('move_joints', arm=arm, joints_deg=deltas, relative=True, look_after=False)
        log.append(f'setpoint back to the measured joints ({len(deltas)} joints): {(self.result(js, arm) or txt)[:80]}')

    def _back_off(self, arm, log, total_cm, lag_cm=0.0):
        """Back off along the fingers (the push reversed) in steps of PRESS_BACK_STEP_CM, total_cm in all. The lab's
        move_grasp_point starts from the setpoint, which after a blocked push lies lag_cm ahead of the hand: the first
        steps only bring it back to the hand, so a lag that shrinks as expected is fine. A step that ends stopped_short
        with the hand more than 1 cm beyond that is blocked: the skill stops there. Returns False when blocked."""
        done, lag = 0.0, float(lag_cm)
        while done < total_cm - 1e-6:
            step = min(PRESS_BACK_STEP_CM, total_cm - done)
            _r, txt, js = self.T('move_grasp_point', arm=arm, dz_cm=step, frame='gripper', look_after=False)
            verdict = self.result(js, arm) or txt
            log.append(f'back off {step:.1f} cm along the fingers: {verdict[:90]}')
            if refused(txt):
                return done > 0
            expected = max(0.0, lag - step)
            lag = tracking_cm(verdict)
            # blocked = the lab's own flag (3 cm or more off and not moving) beyond what the setpoint still had to come
            # back; a completed step may end 1.6 to 2.0 cm behind its setpoint after a press (2026-12-08 tests)
            if 'stopped_short' in verdict and lag > expected + 1.0:
                self._relieve(arm, log)
                return False
            done += step
        return True

    def press(self, point, offset_cm=None, max_presses=PRESS_MAX):
        log, arm = [], 'left'
        max_presses = max(1, min(int(max_presses or PRESS_MAX), PRESS_MAX))
        if not (isinstance(point, (list, tuple)) and len(point) == 2):
            return False, 'NOT DONE: give one point [x, y] on the start button in the head picture.', log, arm
        # is the point on the start button? Checked against the machine's light in a fresh head picture (no truth)
        lres = self.sim.tool('look', {'slots': [1], 'max_width': 320})
        img = next((c['path'] for c in lres.get('content') or [] if c.get('type') == 'image'), None)
        lp = light_pixel(img) if img else None
        if lp is None:
            log.append('the light is not visible in the head picture; the point was not checked')
        else:
            du = lp[0] - float(point[0])
            log.append(f'{lp[2]} light at ({lp[0]:.3f}, {lp[1]:.3f}); the point is {du:.3f} picture widths left of it')
            if abs(lp[1] - float(point[1])) < LIGHT_ROW_V and du < LIGHT_BAR_U:
                return False, ("NOT DONE: that point is on the flat bar beside the machine's light (red while idle, "
                               "green while brewing), not on the start button. The start button is the round grey "
                               f"button with a ring, left of the bar: about 0.13 picture widths left of the light "
                               f"(here near x = {lp[0] - 0.128:.3f}, y = {lp[1]:.3f}), about 7 cm to the robot's left of "
                               "the light. Nothing moved."), log, arm
        # from the ready pose: the approach and its hand orientation are planned from there (an arm that the agent had
        # moved elsewhere reached the button rolled and jammed, llm_pass_v1 B2); the hand also leaves the camera's view
        a0 = ((self.state() or {}).get('arms') or {}).get(arm) or {}
        gp0, ax0 = np.array(a0.get('grasp_point_m') or [9, 9, 9]), np.array(a0.get('gripper_down_axis') or [0, 0, 0])
        at_ready = (np.linalg.norm(gp0 - READY_LEFT_GP) < 0.02 and
                    float(ax0 @ READY_LEFT_AXIS) / max(1e-6, np.linalg.norm(ax0) * np.linalg.norm(READY_LEFT_AXIS)) > 0.985)
        if at_ready:
            log.append('the arm is at the ready pose')
        else:
            _r, txt, js = self.T('go_to_pose', arm=arm, name='ready', look_after=False)
            log.append(f'ready pose: {(self.result(js, arm) or txt)[:80]}')
        meas, txt = self.measure([point])
        if not meas or meas[0] is None:
            return False, f'NOT DONE: locate could not measure the button point ({txt[:160]}).', log, arm
        B = meas[0] + PRESS_AIM_CORR + np.array(offset_cm or [0, 0, 0], float) / 100.0
        log.append(f'button at ({B[0]:.3f}, {B[1]:.3f}, {B[2]:.3f}) m')
        self.T('set_gripper', arm=arm, open_fraction=0.0, look_after=False)
        k = PRESS_STEP
        spots = [np.zeros(3), np.array((0, k, 0)), np.array((0, -k, 0))]
        pose, n = None, 0
        for spot in spots[:max_presses]:
            target = B + spot
            if pose is None:
                st = self.state()
                R0 = hand_R(arm, st)
                for pu, yl in PRESS_POSES:
                    a, b = math.radians(pu), math.radians(yl)
                    d = np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])
                    pre = target - (TIP + 0.05) * d
                    ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre)), SPEED['approach'], rpy_between(R0, target_R(R0, d)))
                    log.append(f'in front ({pu:.0f} up, {yl:.0f} left): {res_txt[:100]}')
                    if ok and 'stopped_short' in res_txt:          # the hand ran into the machine on the way
                        if not self._back_off(arm, log, 6.0, tracking_cm(res_txt)):
                            return False, self.CAUGHT, log, arm
                        return False, ('NOT DONE: the hand touched the machine before reaching the button (the '
                                       'measured button may be off); it backed off. Correct the point or offset_cm.'), log, arm
                    if ok:
                        pose = d
                        break
                if pose is None:
                    return False, 'NOT DONE: the button could not be approached (out of reach).', log, arm
            else:
                pre = target - (TIP + 0.05) * pose
                ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre)), SPEED['approach'])
                log.append(f'to spot {np.round(spot * 100, 1).tolist()} cm: {res_txt[:80]}')
                if ok and 'stopped_short' in res_txt:
                    self._back_off(arm, log, 3.0 + tracking_cm(res_txt), tracking_cm(res_txt))
                    return False, self.CAUGHT, log, arm
                if not ok:
                    continue
            n += 1
            pushed, verdict = 0.0, ''
            for dz in (-6.0, -4.0, -2.0):       # a push the IK refuses moves nothing: try a shorter one
                _r, txt, js = self.T('move_grasp_point', arm=arm, dz_cm=dz, frame='gripper', look_after=False)
                verdict = self.result(js, arm) or txt
                if refused(txt):
                    continue
                pushed = -dz
                break
            lag = tracking_cm(verdict)
            log.append(f'press {n} at offset {np.round(spot * 100, 1).tolist()} cm: {verdict[:90]}')
            if pushed and lag > PRESS_JAM_CM:              # far from its setpoint: caught, not pressing
                if self._back_off(arm, log, pushed + 1.0, lag):
                    self._relieve(arm, log)
                return False, self.CAUGHT, log, arm
            # back along the push to the pose in front of the button: the whole push, plus 1 cm. After a normal
            # contact in one move; a move that ends stopped_short is blocked
            if pushed and lag <= PRESS_NORMAL_CM:
                _r, txt, js = self.T('move_grasp_point', arm=arm, dz_cm=pushed + 1.0, frame='gripper', look_after=False)
                back = self.result(js, arm) or txt
                log.append(f'back {pushed + 1.0:.1f} cm along the fingers: {back[:90]}')
                if refused(txt):
                    if not self._back_off(arm, log, pushed + 1.0, lag):
                        return False, self.CAUGHT, log, arm
                elif 'stopped_short' in back:
                    self._relieve(arm, log)
                    return False, self.CAUGHT, log, arm
            elif pushed and not self._back_off(arm, log, pushed + 1.0, lag):
                return False, self.CAUGHT, log, arm
            lres = self.sim.tool('look', {'slots': [1], 'max_width': 320})
            img = next((c['path'] for c in lres.get('content') or [] if c.get('type') == 'image'), None)
            green = green_light(img) if img else None
            log.append(f'green pixels after press {n}: {green}')
            if green and green >= 4:
                return True, f'pressed: the green light is on after press {n}', log, arm
        _r, txt, js = self.T('go_to_pose', arm=arm, name='ready', look_after=False)     # out of the camera's view
        log.append(f'back to the ready pose: {(self.result(js, arm) or txt)[:80]}')
        return False, (f'NOT DONE: {n} presses, the green light stayed off; the arm went back to the ready pose. Look '
                       'at the head picture and give a corrected point or offset_cm.'), log, arm

    def press_v1(self, point, offset_cm=None, max_presses=5):
        """skill_press as used until 2026-12-08 (llm_pass_v1); kept for the replay comparison only."""
        log, arm = [], 'left'
        meas, txt = self.measure([point])
        if not meas or meas[0] is None:
            return False, f'NOT DONE: locate could not measure the button point ({txt[:160]}).', log, arm
        B = meas[0] + PRESS_AIM_CORR + np.array(offset_cm or [0, 0, 0], float) / 100.0
        log.append(f'button at ({B[0]:.3f}, {B[1]:.3f}, {B[2]:.3f}) m')
        self.T('set_gripper', arm=arm, open_fraction=0.0, look_after=False)
        k = PRESS_STEP
        spots = [np.zeros(3)] + [np.array(v) for v in ((0, k, 0), (0, -k, 0), (0, 0, k), (0, 0, -k),
                                                        (0, k, k), (0, -k, -k), (0, k, -k), (0, -k, k))]
        pose = None
        n = 0
        for spot in spots[:max(1, int(max_presses))]:
            target = B + spot
            if pose is None:
                st = self.state()
                R0 = hand_R(arm, st)
                for pu, yl in PRESS_POSES:
                    a, b = math.radians(pu), math.radians(yl)
                    d = np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])
                    pre = target - (TIP + 0.05) * d
                    ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre)), SPEED['approach'], rpy_between(R0, target_R(R0, d)))
                    log.append(f'in front ({pu:.0f} up, {yl:.0f} left): {res_txt[:100]}')
                    if ok and 'stopped_short' in res_txt:          # the hand ran into the machine on the way
                        self.T('move_grasp_point', arm=arm, dz_cm=6.0, frame='gripper', look_after=False)
                        return False, ('NOT DONE: the hand touched the machine before reaching the button (the '
                                       'measured button may be off); it backed off. Correct the point or offset_cm.'), log, arm
                    if ok:
                        pose = d
                        break
                if pose is None:
                    return False, 'NOT DONE: the button could not be approached (out of reach).', log, arm
            else:
                pre = target - (TIP + 0.05) * pose
                ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre)), SPEED['approach'])
                if not ok or 'stopped_short' in res_txt:
                    log.append(f'spot {np.round(spot * 100, 1).tolist()} cm: {res_txt[:80]}')
                    if ok:
                        self.T('move_grasp_point', arm=arm, dz_cm=6.0, frame='gripper', look_after=False)
                    continue
            n += 1
            contact, tangled = False, False
            for dz in (-6.0, -4.0, -2.0):       # a push the IK refuses moves nothing: try a shorter one
                _r, txt, js = self.T('move_grasp_point', arm=arm, dz_cm=dz, frame='gripper', look_after=False)
                verdict = self.result(js, arm) or txt
                if refused(txt):
                    continue
                if 'stopped_short' in verdict:
                    contact = True
                    tangled = tracking_cm(verdict) > 6.0       # far from the setpoint: the hand is caught, not pressing
                break
            # back to the pose in front of the button along a planned path (a straight move_grasp_point back was
            # refused in 2 of 4 searches, and the next approach from there ran into the machine)
            ok, res_txt, _ = self.move(arm, dict(zip('xyz', pre)), SPEED['retreat'])
            if not ok:
                for dz in (8.0, 4.0):
                    _r, txt, js = self.T('move_grasp_point', arm=arm, dz_cm=dz, frame='gripper', look_after=False)
                    if not refused(txt):
                        break
            lres = self.sim.tool('look', {'slots': [1], 'max_width': 320})
            img = next((c['path'] for c in lres.get('content') or [] if c.get('type') == 'image'), None)
            green = green_light(img) if img else None
            log.append(f'press {n} at offset {np.round(spot * 100, 1).tolist()} cm: contact {contact}, green pixels {green}')
            if green and green >= 4:
                return True, f'pressed: the green light is on after press {n}', log, arm
            if tangled or 'stopped_short' in res_txt:
                self.T('go_to_pose', arm=arm, name='ready', look_after=False)
                return False, ('NOT DONE: the hand got caught at the machine; it went back to the start pose. Look at '
                               'the pictures and press again with a corrected point or offset_cm.'), log, arm
        return False, (f'NOT DONE: {n} presses, the green light stayed off. Look at the left wrist picture and give a '
                       'corrected point or offset_cm.'), log, arm


# ------------------------------------------------------------------------------------------------ ledger and checker
CHECK_MENU = {
    'holding': 'the gripper of {arm} reports HOLDING (motor stopped on an object, torque) - sensor',
    'released': 'the gripper of {arm} is open and holds nothing - sensor',
    'scale_reads': 'the scale reads between min_g and max_g grams - sensor',
    'machine_brewing': "the machine's start light is green in the head picture - picture rule, no model",
    'grasp_point_near': 'the grasp point of {arm} is within tol_cm of xyz_m - sensor',
    'visual': 'a yes/no question about the camera pictures, answered by a separate model (only with checker vlm); '
              'give about={object, relation} with relation on_coaster | on_scale | under_spout | upright | has_coffee',
}


GENERAL_CHECKS = {
    'within': 'a cup measured near object_xyz_m ([x, y, rim height]) has its axis within r_cm of target_xyz_m - measured',
    'upright': 'a cup measured near object_xyz_m stands upright (its rim is a level circle) - measured',
    'on_support': 'a cup measured near object_xyz_m stands upright with its base on a support (not held) - measured',
    'state_changed': 'the head picture near point ([x, y] picture fractions) changed colour since the ledger was '
                     'planned (a light, a display) - picture rule, no model',
}


class Checker:
    """Answers a check from sensor readings where a sensor exists, from a picture rule, or (vlm) from a separate
    model that sees only the camera pictures and the sensor readings."""

    def __init__(self, sim, mode='sensor', lang='zh'):
        self.sim, self.mode, self.lang = sim, mode, lang
        self.cost_usd = 0.0
        self.model_s = 0.0
        self.tokens = {'input': 0, 'output': 0}

    def run(self, check):
        kind = check.get('type')
        if kind in ('holding', 'released', 'grasp_point_near'):
            _r = self.sim.tool('get_robot_state')
            st = as_json(first_text(_r)) or {}
            arm = check.get('arm', 'left')
            a = (st.get('arms') or {}).get(arm) or {}
            g = a.get('gripper') or {}
            if kind == 'holding':
                return bool(g.get('holding')), f"gripper {arm}: holding={g.get('holding')}, opening {g.get('open_fraction')}, " \
                                               f"torque {g.get('torque_nm')} N m"
            if kind == 'released':
                ok = not g.get('holding') and (g.get('open_fraction') or 0) >= 0.5
                return ok, f"gripper {arm}: holding={g.get('holding')}, opening {g.get('open_fraction')}"
            gp = a.get('grasp_point_m') or [9, 9, 9]
            dist = math.dist(gp, check.get('xyz_m', gp)) * 100
            return dist <= float(check.get('tol_cm', 2.0)), f'grasp point {gp}, {dist:.1f} cm from the target'
        if kind == 'scale_reads':
            _r = self.sim.tool('read_scale')
            js = as_json(first_text(_r)) or {}
            gr = js.get('grams')
            ok = gr is not None and float(check.get('min_g', 1)) <= gr <= float(check.get('max_g', 1e9))
            return ok, f'scale reads {gr} g'
        if kind == 'machine_brewing':
            lres = self.sim.tool('look', {'slots': [1], 'max_width': 320})
            img = next((c['path'] for c in lres.get('content') or [] if c.get('type') == 'image'), None)
            n = green_light(img) if img else None
            return bool(n and n >= 4), f'green pixels in the head picture: {n}'
        if kind == 'visual':
            if self.mode != 'vlm':
                return False, 'visual checks need checker=vlm'
            return self.ask(check)
        sk = getattr(self, 'skills', None)
        if sk is not None and kind in GENERAL_CHECKS:
            return self.run_general(sk, kind, check)
        return False, f'unknown check type {kind}'

    def run_general(self, sk, kind, check):
        log = []
        if not sk.ensure_head(log):
            return False, 'the head camera projection could not be fitted'
        if kind == 'state_changed':
            p = check.get('point')
            if not (isinstance(p, (list, tuple)) and len(p) == 2):
                return False, 'state_changed needs point [x, y]'
            now = sk.head_picture()
            n = sk.picture_change(getattr(self, 'baseline', None), now, (float(p[0]), float(p[1]))) \
                if getattr(self, 'baseline', None) and now else None
            import skills_general as G
            return bool(n is not None and n >= G.CHANGE_MIN), f'{n} pixels near the point changed colour since the plan'
        try:
            ox, oy, oz = (float(v) for v in check.get('object_xyz_m'))
        except (TypeError, ValueError):
            return False, 'this check needs object_xyz_m = [x, y, rim height]'
        c, r, n = sk.rim_circle([ox, oy], oz, reach=0.07)
        moved = []
        if c is None:                          # an empty arm that hides the object moves aside, then measured again
            st0 = sk.state()
            free = tuple(a for a in ('left', 'right') if not (st0['arms'][a].get('gripper') or {}).get('holding'))
            moved = sk.clear_view(sk.ring([ox, oy], oz, 0.04) + [np.array([ox, oy, oz])], log, arms=free, st=st0)
            if moved:
                c, r, n = sk.rim_circle([ox, oy], oz, reach=0.07)
        aside = f' (the {" and ".join(moved)} arm moved aside first so the head camera could see)' if moved else ''
        if c is None:
            return False, (f'no upright cup rim found within 7 cm of [{ox:.3f}, {oy:.3f}] at z {oz:.3f} ({n} rim points)'
                           + aside)
        desc = f'cup rim measured: centre [{c[0]:.3f}, {c[1]:.3f}], radius {r * 100:.1f} cm, {n} rim points' + aside
        if kind == 'upright':
            return True, desc
        if kind == 'on_support':
            base, how = sk.support_under(c, r, oz)
            st = as_json(first_text(self.sim.tool('get_robot_state'))) or {}
            held = [a for a, v in (st.get('arms') or {}).items() if (v.get('gripper') or {}).get('holding')
                    and math.dist(v['grasp_point_m'][:2], c[:2]) < r + PAD + 0.02 and v['grasp_point_m'][2] < oz + 0.03]
            ok = base is not None and not held
            return ok, desc + (f'; base at z {base:.3f} ({how})' if base is not None else '') + \
                (f'; the {held[0]} hand holds it' if held else '')
        try:
            tx, ty = (float(v) for v in check.get('target_xyz_m')[:2])
        except (TypeError, ValueError):
            return False, 'within needs target_xyz_m'
        dist = float(np.linalg.norm(c - np.array([tx, ty])))
        return dist <= float(check.get('r_cm', 2.0)) / 100.0, desc + f'; {dist * 100:.1f} cm from the target'

    def ask(self, check):
        """One yes/no question to a separate model with the pictures and the sensor readings only."""
        import base64
        import api_backend as AB
        key, _src = AB.KeyStore().active()
        if not key:
            return False, 'no API key for the checker model'
        cams = check.get('cameras') or ['head']
        slots = [{'head': 1, 'left_wrist': 2, 'right_wrist': 3}.get(c, 1) for c in cams]
        lres = self.sim.tool('look', {'slots': slots, 'max_width': 512})
        st = as_json(first_text(self.sim.tool('get_robot_state'))) or {}
        sens = {a: {'grasp_point_m': v.get('grasp_point_m'), 'gripper': v.get('gripper')} for a, v in (st.get('arms') or {}).items()}
        content = []
        for c in lres.get('content') or []:
            if c.get('type') == 'image':
                with open(c['path'], 'rb') as f:
                    content.append({'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                                                'data': base64.b64encode(f.read()).decode()}})
        q = check.get('question') or 'Is the sub-goal reached?'
        content.append({'type': 'text', 'text': f'Sensor readings: {json.dumps(sens)}\nQuestion: {q}\nAnswer with JSON '
                                                '{"answer": "yes" or "no", "reason": "<one sentence>"} only.'})
        t0 = time.time()
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=key)
            msg = client.messages.create(model=CHECKER_MODEL, max_tokens=300, system=(
                'You check one condition of a robot task from camera pictures and sensor readings. You do not know '
                'what the robot did. Say yes only if the pictures clearly show the condition.'),
                messages=[{'role': 'user', 'content': content}], output_config={'effort': 'low'})
            text = ''.join(getattr(b, 'text', '') for b in msg.content)
            self.cost_usd += AB.request_cost(CHECKER_MODEL, msg.usage)
            self.tokens['input'] += int(getattr(msg.usage, 'input_tokens', 0) or 0)
            self.tokens['output'] += int(getattr(msg.usage, 'output_tokens', 0) or 0)
        except Exception as e:
            self.model_s += time.time() - t0
            return False, f'checker model failed ({type(e).__name__})'
        self.model_s += time.time() - t0
        js = as_json(text[text.find('{'):] if '{' in text else '') or {}
        return str(js.get('answer', '')).lower().startswith('y'), f"checker model: {js.get('reason', text[:160])}"


class Ledger:
    """Sub-goals with checks from CHECK_MENU, stored in <run>/ledger.json. Only Ledger.check sets a status."""

    def __init__(self, run_dir, checker, sim):
        self.path = os.path.join(run_dir, 'ledger.json') if run_dir else None
        self.hidden = os.path.join(run_dir, 'ledger_truth.jsonl') if run_dir else None
        self.checker, self.sim = checker, sim
        self.goals = []

    def save(self):
        if self.path:
            with open(self.path, 'w') as f:
                json.dump({'subgoals': self.goals}, f, ensure_ascii=False, indent=1)

    def text(self):
        if not self.goals:
            return 'The ledger is empty. Call ledger_plan first.'
        lines = [f"{g['id']}: [{g['status']}] {g['goal']} (check {json.dumps(g['check'], ensure_ascii=False)})"
                 + (f" - {g['evidence']}" if g.get('evidence') else '') for g in self.goals]
        left = [g['id'] for g in self.goals if g['status'] != 'passed']
        return '\n'.join(lines) + ('\nAll sub-goals passed: the task is done.' if not left else
                                   f"\nNot passed yet: {', '.join(left)}")

    def plan(self, subgoals, vlm):
        if any(g['status'] == 'passed' for g in self.goals):
            return False, 'NOT DONE: the ledger already has passed sub-goals; it cannot be planned again.'
        if not isinstance(subgoals, list) or not 1 <= len(subgoals) <= 12:
            return False, 'NOT DONE: give 1 to 12 sub-goals'
        out = []
        for i, s in enumerate(subgoals):
            if not isinstance(s, dict) or not isinstance(s.get('check'), dict):
                return False, f'NOT DONE: sub-goal {i + 1} needs "goal" and "check": {{"type": ...}}'
            kind = s['check'].get('type')
            menu = dict(CHECK_MENU, **(GENERAL_CHECKS if getattr(self.checker, 'skills', None) is not None else {}))
            if kind not in menu:
                return False, f'NOT DONE: check type {kind!r} is not in the menu: {", ".join(menu)}'
            if kind == 'visual' and not vlm:
                return False, 'NOT DONE: visual checks are off in this run (checker sensor). Use a sensor check.'
            out.append({'id': str(s.get('id') or f'g{i + 1}'), 'goal': str(s.get('goal', ''))[:200], 'check': s['check'],
                        'status': 'open', 'evidence': None, 'checks': 0})
        self.goals = out
        if getattr(self.checker, 'skills', None) is not None:       # baseline for state_changed checks
            self.checker.baseline = self.checker.skills.head_picture()
        self.save()
        return True, self.text()

    def check(self, gid):
        g = next((x for x in self.goals if x['id'] == str(gid)), None)
        if g is None:
            return False, f'NOT DONE: no sub-goal {gid!r}. ' + self.text()
        ok, evidence = self.checker.run(g['check'])
        g['status'], g['evidence'] = ('passed' if ok else 'failed'), evidence
        g['checks'] += 1
        self.save()
        if self.hidden:                       # hidden comparison with the ground truth (sim only)
            c = g['check']
            kind = c.get('type')
            params = dict(c)
            if kind == 'visual':
                ab = c.get('about') or {}
                kind, params = 'visual:' + str(ab.get('relation', '')), {'object': ab.get('object', 'mug_red')}
            full = self.sim.truth()
            tr = truth_relation(full, kind, params)
            try:
                with open(self.hidden, 'a') as f:
                    f.write(json.dumps({'id': g['id'], 'check': c, 'passed': ok, 'evidence': evidence, 'truth': tr,
                                        'agree': None if tr is None else (tr == ok), 't': round(time.time(), 3),
                                        'snapshot': truth_snapshot(full)}) + '\n')
            except OSError:
                pass
        return True, f"{g['id']}: {'PASSED' if ok else 'FAILED'} - {evidence}\n" + self.text()


# ------------------------------------------------------------------------------------------------ tool specs
def _spec(name, description, props, required=()):
    return {'name': name, 'description': description,
            'inputSchema': {'type': 'object', 'properties': props, 'required': list(required)} if required else
            {'type': 'object', 'properties': props}}


RIM_GUARD_TEXT = {
    'table': "In the same locate call it measures the table where the cup stands (below the front point), refuses "
             "rim points less than 3 cm above it, and takes the grasp height from the table and the cup's height. ",
    'max': "In the same locate call it measures the table where the cup stands (below the front point) and refuses "
           "rim points less than 3 cm above it; a rim point that sits too low cannot pull the grasp below the "
           "height the table and the cup's height give. ",
}
POINTS = {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}}}
SKILL_SPECS = [
    _spec('skill_pick', "Pick up a cup in one call (compiled from successful runs, it uses only the lab's tools). Give "
          "2 or 3 points from the head camera's left-eye picture (fractions 0-1, as for locate), in this order: the "
          "left end of the cup's rim, its right end, and if you can its front point (nearest the robot). One of them "
          "may fail to measure. The skill measures them with locate(), approaches from the "
          "robot's side with the fingers horizontal (other angles if the planner refuses), closes, checks HOLDING and "
          "lifts the cup. " + RIM_GUARD_TEXT.get(RIM_GUARD, '') +
          "It takes the arm on the cup's side (y >= 0: left) unless arm is given. For a cup whose place "
          "you already know (a skill_place reply gives it), pass axis_xyz_m = [x, y, rim height] instead of points. "
          "A reply that starts with NOT DONE says which step failed; correct it (other points, other arm) or use the "
          "lab tools.",
          {'points': POINTS, 'axis_xyz_m': {'type': 'array', 'items': {'type': 'number'}},
           'arm': {'type': 'string', 'enum': ['left', 'right']},
           'cup': {'type': 'string', 'enum': ['mug', 'paper_cup']}, 'lift_cm': {'type': 'number'}}),
    _spec('skill_place', "Set the held cup down in one call. Either give 1-4 points from the head camera's left-eye "
          "picture on the surface where the cup should stand (a textured spot: the top of the scale, the edge of the "
          "coaster or of the drip tray; plain spots are measured on a small ring around them), or target_xyz_m = "
          "[x, y, height of the surface] in the robot frame (for example from an earlier skill_pick reply or locate). "
          "The cup's axis goes to that point. The skill carries the cup there at most 8 cm/s, lowers it until it "
          "rests, opens the gripper and pulls the hand back along the fingers (retreat 'ready' also goes to the "
          "start pose).",
          {'points': POINTS, 'target_xyz_m': {'type': 'array', 'items': {'type': 'number'}},
           'arm': {'type': 'string', 'enum': ['left', 'right']}, 'retreat': {'type': 'string', 'enum': ['back', 'ready']}}),
    _spec('skill_press', "Press the coffee machine's start button with the closed fingertips of the left arm. The start "
          "button is the round grey button with a ring (cup icon) at the top of the machine's front, the left one of the "
          "two controls there. To its right is a flat horizontal bar with the machine's light at its right end (red "
          "while idle, green while brewing): that bar is not the start button. In the head picture the start button is "
          "about 0.13 picture widths left of the light; a point closer to the light is refused before anything moves. "
          "Give one point on the middle of the start button in the head camera's left-eye picture. The skill measures "
          "it with locate(), pushes about 2 cm past the button face, pulls back along its path and looks for the green "
          "light in the head picture. If the light stays off it presses again 6 mm to either side, at most 3 presses "
          "per call. If the hand is blocked it backs off along its path and stops (the reply says so): then do not "
          "drive the arm toward the machine with move_to or move_joints; back it off along the fingers first. "
          "offset_cm (robot frame x, y, z) shifts the press point when a press missed.",
          {'point': {'type': 'array', 'items': {'type': 'number'}}, 'offset_cm': {'type': 'array', 'items': {'type': 'number'}},
           'max_presses': {'type': 'integer'}}, ('point',)),
]
HELPER_SPECS = [
    _spec('wait', 'Let time pass (1 to 30 s), for example while the machine brews. Returns the head picture at the end.',
          {'seconds': {'type': 'number'}}, ('seconds',)),
    _spec('read_scale', 'Reading of the pocket scale on the table, in grams (a sensor of this coffee corner).', {}),
]
NOTES_SPEC = _spec('load_skill', 'Read a skill note: how a task step was done in successful runs, with the numbers '
                   'that worked. Notes: pick_side_grasp, place_on_surface, press_start_button, coffee_flow.',
                   {'name': {'type': 'string'}}, ('name',))
LEDGER_SPECS = [
    _spec('ledger_plan', 'Write the task ledger once, before acting: the sub-goals in order, each with a success check '
          'from this menu (type and its fields): ' + '; '.join(f'{k}: {v}' for k, v in CHECK_MENU.items()) +
          '. Example: [{"id": "g1", "goal": "hold the red mug", "check": {"type": "holding", "arm": "left"}}, '
          '{"id": "g2", "goal": "mug on the scale", "check": {"type": "scale_reads", "min_g": 150, "max_g": 300}}].',
          {'subgoals': {'type': 'array', 'items': {'type': 'object'}}}, ('subgoals',)),
    _spec('ledger_read', 'The task ledger: sub-goals, their checks and statuses.', {}),
    _spec('ledger_check', 'Run the check of one sub-goal. Only a passed check marks it done; you cannot set a status.',
          {'id': {'type': 'string'}}, ('id',)),
]
GENERAL_SKILL_SPECS = [
    _spec('skill_pick', "Pick up a cup in one call. Give 2 or 3 points from the head camera's left-eye picture on the top "
          "edge of the cup's rim: its left end, its right end and, if you can, its front point. The skill measures the "
          "rim all around (its height and width), where the cup stands, and any handle, then grasps it from the side "
          "at mid height with an angle that keeps the handle away from the fingers, and lifts it. For a cup a skill set "
          "down earlier, pass axis_xyz_m = [x, y, rim height] from that skill's reply instead of points. The reply "
          "gives the measured size and where the cup sits in the hand. Each arm reaches its own side of the robot and "
          "a little past the middle: if the cup must go to the other side afterwards, pass arm for that side.",
          {'points': POINTS, 'axis_xyz_m': {'type': 'array', 'items': {'type': 'number'}},
           'arm': {'type': 'string', 'enum': ['left', 'right']}, 'lift_cm': {'type': 'number'}}),
    _spec('skill_place', "Set the held cup down in one call. Give 1-4 points from the head picture on the surface where "
          "the cup should stand (a plain table spot works too), or target_xyz_m = [x, y, surface height]. Before "
          "moving, the skill measures the target region (support height, flat, free around the cup, no edge under it; "
          "it shifts up to 3 cm to a usable spot or refuses), checks that the hand can come down there, and chooses the "
          "carry height from what it measures along the way. After letting go it measures where the cup actually "
          "stands and whether it is upright, and reports that, not the plan. If the placement missed (tol_cm, default "
          "2), re-pick it with skill_pick(axis_xyz_m) and place again: at most 2 attempts per target, then stop and "
          "report. Never nudge a cup with single moves. Any skill first moves an arm that stands between the head "
          "camera and what it must measure aside, beside that arm's shoulder.",
          {'points': POINTS, 'target_xyz_m': {'type': 'array', 'items': {'type': 'number'}},
           'arm': {'type': 'string', 'enum': ['left', 'right']}, 'retreat': {'type': 'string', 'enum': ['back', 'ready']},
           'tol_cm': {'type': 'number'}}),
    _spec('skill_press', "Press a button with the closed fingertips of the arm on the button's side (left arm for a "
          "button left of the robot's middle). Give one point on the middle of the "
          "button in the head camera's left-eye picture (the scene card shows which button). The skill measures the "
          "face around the point and its direction, starts from the ready pose, pushes along the face's normal at "
          "most 1.5 cm past it, pulls back along the same line, and compares the head picture near the button before "
          "and after: a change of colour there (a light, a display) counts as pressed. At most 3 presses per call, "
          "6 mm apart. If the hand is blocked it backs off and stops; then do not drive the arm toward the machine "
          "with move_to or move_joints.",
          {'point': {'type': 'array', 'items': {'type': 'number'}}, 'offset_cm': {'type': 'array', 'items': {'type': 'number'}},
           'max_presses': {'type': 'integer'}}, ('point',)),
]
SCENE_CARD_SPEC = _spec('scene_card', "The scene card: what the objects of this scene look like (start button, spout, "
                        "drip tray, coaster, ...), in words and reference pictures, with no positions.", {})
ZOOM_SPEC = _spec('zoom', "A closer look at part of a camera picture, with no robot motion: a crop around point [x, y] "
                  "(fractions of the FULL picture, as for locate; for the head camera, of its left-eye picture), taken "
                  "from the camera's full-resolution frame and scaled up (scale 2 to 4, default 3). The crop carries a "
                  "grid labelled in FULL-picture fractions and the reply gives its bounds, so a point read off the crop "
                  "goes straight to locate or a skill. slot 1 head (default), 2 left palm, 3 right palm (palm pictures "
                  "only for looking: locate measures with the head camera).",
                  {'point': {'type': 'array', 'items': {'type': 'number'}}, 'scale': {'type': 'number'},
                   'slot': {'type': 'integer'}}, ('point',))
SPEC_BY_NAME = {s['name']: s for s in SKILL_SPECS + HELPER_SPECS + [NOTES_SPEC] + LEDGER_SPECS + [SCENE_CARD_SPEC, ZOOM_SPEC]}


def zoom_crop(img_path, point, scale, out_path, left_eye=True):
    """Crop around point (fractions of the full picture; a side-by-side stereo frame is cut to its left eye first),
    scaled up to about 960 px wide, with a grid labelled in full-picture fractions. Fractions follow locate's
    convention (pixel = fraction x (size - 1)). Returns (u0, v0, u1, v1), the crop's bounds in full-picture fractions:
    a point at crop fractions (a, b) is (u0 + a (u1 - u0), v0 + b (v1 - v0)) in the full picture."""
    from PIL import Image, ImageDraw
    im = Image.open(img_path).convert('RGB')
    W, H = im.size
    if left_eye and W >= 2 * H:                  # side-by-side stereo: the left eye is the picture locate uses
        im = im.crop((0, 0, W // 2, H))
        W = W // 2
    sc = max(2.0, min(4.0, float(scale or 3)))
    cw, ch = (W - 1) / sc, (H - 1) / sc          # crop span in pixel units of the full frame
    cx, cy = float(point[0]) * (W - 1), float(point[1]) * (H - 1)
    x0 = min(max(0.0, cx - cw / 2), (W - 1) - cw)
    y0 = min(max(0.0, cy - ch / 2), (H - 1) - ch)
    up = 960.0 / cw
    out_w, out_h = int(round(cw * up)) + 1, int(round(ch * up)) + 1
    # the output pixel i shows the full-frame point x0 + i / up (pixel centres), so the mapping is exact and linear
    crop = im.transform((out_w, out_h), Image.AFFINE, (1.0 / up, 0, x0 + 0.5 - 0.5 / up, 0, 1.0 / up, y0 + 0.5 - 0.5 / up),
                        resample=Image.BICUBIC)
    u0, v0, u1, v1 = x0 / (W - 1), y0 / (H - 1), (x0 + cw) / (W - 1), (y0 + ch) / (H - 1)
    d = ImageDraw.Draw(crop)
    step = 0.01 if (u1 - u0) <= 0.2 else 0.02
    k = math.ceil(u0 / step)
    while k * step <= u1 + 1e-9:
        x = (k * step - u0) / (u1 - u0) * (out_w - 1)
        d.line([(x, 0), (x, out_h)], fill=(255, 255, 0) if k % 5 == 0 else (90, 90, 0), width=1)
        if k % 2 == 0:
            d.text((x + 2, 2), f'{k * step:.2f}', fill=(255, 255, 0))
        k += 1
    k = math.ceil(v0 / step)
    while k * step <= v1 + 1e-9:
        y = (k * step - v0) / (v1 - v0) * (out_h - 1)
        d.line([(0, y), (out_w, y)], fill=(0, 255, 255) if k % 5 == 0 else (0, 90, 90), width=1)
        if k % 2 == 0:
            d.text((2, y + 2), f'{k * step:.2f}', fill=(0, 255, 255))
        k += 1
    crop.save(out_path, quality=92)
    return u0, v0, u1, v1
GENERAL_SPEC_BY_NAME = {s['name']: s for s in GENERAL_SKILL_SPECS}
SCENE_DIR = os.path.join(HERE, 'scene_cards')
SCENE_DEFAULT = 'coffee_corner'


def scene_card_text(name=SCENE_DEFAULT):
    try:
        with open(os.path.join(SCENE_DIR, name, 'card.md'), encoding='utf-8') as f:
            return f.read()
    except OSError:
        return ''


def scene_card_pictures(name=SCENE_DEFAULT):
    d = os.path.join(SCENE_DIR, name)
    try:
        return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(('.jpg', '.png')))
    except OSError:
        return []
LABELS_ZH = {'skill_pick': '技能：抓起', 'skill_place': '技能：放下', 'skill_press': '技能：按键', 'wait': '等待',
             'read_scale': '读秤', 'load_skill': '读技能笔记', 'ledger_plan': '任务账本：计划', 'ledger_read': '任务账本：查看',
             'ledger_check': '任务账本：检查'}
LABELS_EN = {'skill_pick': 'Skill: pick', 'skill_place': 'Skill: place', 'skill_press': 'Skill: press', 'wait': 'Wait',
             'read_scale': 'Read scale', 'load_skill': 'Load skill note', 'ledger_plan': 'Ledger: plan',
             'ledger_read': 'Ledger: read', 'ledger_check': 'Ledger: check'}


def normalize(switches):
    s = dict(DEFAULT_SWITCHES)
    for k, v in (switches or {}).items():
        if k in SWITCH_CHOICES and v in SWITCH_CHOICES[k]:
            s[k] = v
        elif k == 'image_width':
            try:
                s[k] = int(min(max(int(v), 160), 1280))
            except (TypeError, ValueError):
                pass
        elif k == 'scene' and isinstance(v, str) and os.path.isfile(os.path.join(SCENE_DIR, os.path.basename(v), 'card.md')):
            s[k] = os.path.basename(v)
    return s


def extra_specs(switches):
    s = normalize(switches)
    out = []
    if s['skills'] == 'compiled':
        out += SKILL_SPECS
    if s['skills'] in GENERAL_MODES:          # a sensor tool only when the scene card declares that sensor
        card = scene_card_text(s.get('scene') or SCENE_DEFAULT)
        out += GENERAL_SKILL_SPECS + [SCENE_CARD_SPEC] + [h for h in HELPER_SPECS
                                                          if h['name'] != 'read_scale' or 'read_scale' in card]
        if s['skills'] == 'general':          # the newest version only (general_p3 / general_p3b stay as they were)
            out += [ZOOM_SPEC]
    if s['skills'] in ('notes', 'compiled'):
        out += HELPER_SPECS + [NOTES_SPEC]
    if s['ledger'] == 'on':
        out += LEDGER_SPECS
    return out


def prompt_extra(switches):
    s = normalize(switches)
    parts = []
    if s['skills'] == 'compiled':
        parts.append('Harness skills. skill_pick, skill_place and skill_press each do a whole motion segment in one call '
                     'and are much faster than chains of single moves: prefer them. Give them points from the head '
                     'camera picture. Use the lab tools only to correct after a skill reports a problem. wait lets time '
                     'pass (for example while the machine brews), read_scale reads the scale.')
    if s['skills'] in ('notes', 'compiled'):
        parts.append('Skill notes from successful runs: load_skill(name) with pick_side_grasp, place_on_surface, '
                     'press_start_button or coffee_flow. Read the matching note before the first motion.')
    if s['skills'] in GENERAL_MODES:
        parts.append('Harness skills. skill_pick, skill_place and skill_press each do a whole motion segment in one call, '
                     'measure everything they need themselves (sizes, heights, free space, the result) and report what '
                     'they measured. Prefer them to chains of single moves. Give them points from the head camera '
                     'picture. When a skill reports a miss, use the skills again (re-pick and re-place); after 2 failed '
                     'attempts on the same target stop and report. The harness refuses more than 3 single moves after a '
                     'failed skill. wait lets time pass. The scene card below says what things look like; scene_card '
                     'returns its reference pictures.' + (' zoom gives a closer, labelled look at part of a picture; '
                     'read full-picture coordinates off its grid before pointing.' if s['skills'] == 'general' else ''))
        if s['ledger'] == 'on':
            parts.append('Ledger checks with the general skills, besides the menu of ledger_plan: ' +
                         '; '.join(f'{k}: {v}' for k, v in GENERAL_CHECKS.items()) + '. Check a placement with within '
                         'or on_support, not only released.')
        card = scene_card_text(s.get('scene', SCENE_DEFAULT))
        if card:
            parts.append(card)
    if s['ledger'] == 'on':
        parts.append('Task ledger. Before acting, call ledger_plan once with the sub-goals and a check from its menu for '
                     'each. After each sub-goal call ledger_check(id). Only a passed check marks a sub-goal done. The '
                     'task is done when all sub-goals have passed; after a failed check, fix the cause and check again.')
    return '\n\n'.join(parts)


# ------------------------------------------------------------------------------------------------ session
NUDGE_TOOLS = ('move_to', 'move_grasp_point', 'move_joints', 'execute_trajectory')
NUDGE_BUDGET = 3


class HarnessSession:
    """One run: forwards the lab tools, runs the harness tools, filters pictures, measures time."""

    def __init__(self, switches, sim_url, run_dir=None, lang='zh', tag_prefix='h'):
        self.switches = normalize(switches)
        self.run_dir = run_dir
        self.sim = SimClient(sim_url, run_dir, tag_prefix)
        if self.switches['skills'] in GENERAL_MODES:
            if self.switches['skills'] == 'general_p3':
                import skills_general_p3 as G
            elif self.switches['skills'] == 'general_p3b':
                import skills_general_p3b as G
            else:
                import skills_general as G
            self.skills = G.GeneralSkills(self.sim)
        else:
            self.skills = Skills(self.sim)
        self.nudges = None       # single moves left after a failed skill (general skills), None = no limit now
        self.checker = Checker(self.sim, self.switches['checker'], lang)
        if self.switches['skills'] in GENERAL_MODES:
            self.checker.skills = self.skills      # measured predicates: within, upright, on_support, state_changed
        self.ledger = Ledger(run_dir, self.checker, self.sim)
        self.names = RS.NAMES + [s['name'] for s in extra_specs(self.switches)]
        self.experiments = {}    # set by the runner only, never by the agent: {'watch_scale': True} (not kept),
                                 # {'rim_guard': 'off' | 'table' | 'max'} (the rim guard, see RIM_GUARD)

    def tool_specs(self):
        return extra_specs(self.switches)

    def check_args(self, name, args):
        if name in RS.NAMES:
            return RS.check_args(name, args)
        spec = (GENERAL_SPEC_BY_NAME.get(name) if self.switches['skills'] in GENERAL_MODES else None) or SPEC_BY_NAME.get(name)
        if spec is None or name not in self.names:
            return f'unknown tool {name}'
        if not isinstance(args, dict):
            return 'arguments must be a JSON object'
        props = spec['inputSchema'].get('properties', {})
        for k in spec['inputSchema'].get('required', []):
            if k not in args:
                return f'missing argument {k}'
        for k in args:
            if k not in props:
                return f'unknown argument {k} (allowed: {", ".join(props) or "none"})'
        return None

    def _park_first(self, n):
        """Before the agent's first look (the session's first call): park empty arms that hide the work area in the
        head picture (newest general skills only). Returns a note and the robot time it took."""
        self._parked_start = True
        if self.switches['skills'] != 'general' or self.switches.get('park', 'off') == 'off':
            return '', 0.0
        self.sim.acc = {'sim_dt': 0.0, 'inner': 0, 'last': None}
        self.sim.parent = n
        plog = []
        try:
            self.skills.park_arms(plog)
        except Exception as e:                    # parking is a convenience: never block the agent's first call
            plog.append(f'parking failed: {type(e).__name__}: {e}')
        acc, self.sim.acc = self.sim.acc, None
        note = ('Before this, the harness cleared the head camera view: ' + ' '.join(plog)) if plog else ''
        return note, float(acc.get('sim_dt') or 0.0)

    def call(self, name, args, n=0):
        """One agent-level tool call. Returns the /tool reply format plus timing fields."""
        if not getattr(self, '_parked_start', False):
            note, dt = self._park_first(n)
            res = self._call(name, args, n)
            if note:
                res['text'] = note + '\n' + (res.get('text') or '')
                res['content'] = [{'type': 'text', 'text': note}] + (res.get('content') or [])
            res['sim_dt'] = round(float(res.get('sim_dt') or 0.0) + dt, 4)
            res['park_s'] = round(dt, 3)
            return res
        return self._call(name, args, n)

    def _call(self, name, args, n=0):
        t0 = time.time()
        err = self.check_args(name, args or {})
        if err:
            text = f'INVALID_JSON: {err}'
            return {'ok': False, 'text': text, 'content': [{'type': 'text', 'text': text}], 'pictures': {},
                    'invalid': True, 'wall_s': 0.0, 'sim_dt': 0.0, 'checker_s': 0.0, 'checker_usd': 0.0, 'inner': 0}
        if self.nudges is not None and name in NUDGE_TOOLS:
            if self.nudges <= 0:
                text = ('NOT DONE: the harness allows at most 3 single moves after a failed skill. Use the skills: '
                        're-pick the cup with skill_pick and set it down again with skill_place (no nudging near the '
                        'machine), or stop and report.')
                return {'ok': False, 'text': text, 'content': [{'type': 'text', 'text': text}], 'pictures': {},
                        'wall_s': 0.0, 'sim_dt': 0.0, 'checker_s': 0.0, 'checker_usd': 0.0, 'inner': 0}
            self.nudges -= 1
        if name in RS.NAMES or name in ('wait', 'read_scale'):
            res = self.sim.tool(name, args or {}, tag=f'{self.sim.prefix}_{n:03d}_{name}')
            res['inner'] = 1
            res['checker_s'] = 0.0
            res['checker_usd'] = 0.0
            return self._finish(name, res, t0)
        self.sim.acc = {'sim_dt': 0.0, 'inner': 0, 'last': None}
        self.sim.parent = n
        cs0, cu0 = self.checker.model_s, self.checker.cost_usd
        try:
            ok, text, extra = self._local(name, args or {})
        except Exception as e:                       # a harness fault is reported like a refused call
            ok, text, extra = False, f'NOT AVAILABLE: the harness failed ({type(e).__name__}: {e})', {}
        acc, self.sim.acc = self.sim.acc, None
        last = acc.get('last') or {}
        res = {'ok': ok, 'text': text, 'content': [{'type': 'text', 'text': text}] + extra.get('content', []),
               'pictures': last.get('pictures') or {}, 'truth': last.get('truth'), 'sim_dt': round(acc['sim_dt'], 4),
               'sim_t_start': acc.get('t0'), 'sim_t_end': acc.get('t1'), 'inner': acc['inner'],
               'checker_s': round(self.checker.model_s - cs0, 3),
               'checker_usd': round(self.checker.cost_usd - cu0, 6)}
        return self._finish(name, res, t0)

    def _local(self, name, a):
        if name == 'load_skill':
            fn = os.path.join(NOTES_DIR, os.path.basename(str(a.get('name', ''))) + '.md')
            if not os.path.exists(fn):
                return False, f"NOT DONE: no note {a.get('name')!r}. Notes: pick_side_grasp, place_on_surface, " \
                              'press_start_button, coffee_flow', {}
            with open(fn, encoding='utf-8') as f:
                return True, f.read(), {}
        if name == 'scene_card':
            pics = scene_card_pictures(self.switches.get('scene', SCENE_DEFAULT))
            content = []
            for pth in pics:
                content += [{'type': 'text', 'text': f'[{os.path.splitext(os.path.basename(pth))[0]}]'},
                            {'type': 'image', 'path': pth}]
            return True, scene_card_text(self.switches.get('scene', SCENE_DEFAULT)), {'content': content}
        if name == 'zoom':
            slot = int(a.get('slot') or 1)
            pt = a.get('point')
            if not (isinstance(pt, (list, tuple)) and len(pt) == 2 and all(0 <= float(v) <= 1 for v in pt)):
                return False, 'NOT DONE: point must be [x, y], fractions 0-1 of the full picture', {}
            lres = self.sim.tool('look', {'slots': [slot], 'max_width': 4096})
            src = next((c['path'] for c in lres.get('content') or [] if c.get('type') == 'image'), None)
            if not src:
                return False, 'NOT DONE: no picture from that camera', {}
            outp = os.path.splitext(src)[0] + f'_zoom_{len(os.listdir(os.path.dirname(src)))}.jpg'
            u0, v0, u1, v1 = zoom_crop(src, pt, a.get('scale', 3), outp, left_eye=(slot == 1))
            text = (f'zoom of camera {slot} around [{float(pt[0]):.3f}, {float(pt[1]):.3f}]: the crop spans x {u0:.3f} '
                    f'to {u1:.3f} and y {v0:.3f} to {v1:.3f} of the full picture. A point at crop fractions (a, b) is '
                    f'[{u0:.3f} + a * {u1 - u0:.3f}, {v0:.3f} + b * {v1 - v0:.3f}] in the full picture; the grid labels '
                    'are full-picture fractions already.')
            return True, text, {'content': [{'type': 'image', 'path': outp}]}
        if name == 'ledger_plan':
            ok, text = self.ledger.plan(a.get('subgoals'), self.switches['checker'] == 'vlm')
            return ok, text, {}
        if name == 'ledger_read':
            return True, self.ledger.text(), {}
        if name == 'ledger_check':
            ok, text = self.ledger.check(a.get('id'))
            return ok, text, {}
        sk = self.skills
        if name == 'skill_pick':
            g = self.experiments.get('rim_guard', RIM_GUARD)
            sk.rim_guard = g if g in RIM_GUARD_MODES else RIM_GUARD
            ok, text, log, arm = sk.pick(a.get('points'), a.get('arm'), a.get('cup', 'mug'), float(a.get('lift_cm', 6.0)),
                                         a.get('axis_xyz_m'))
        elif name == 'skill_place' and self.switches['skills'] in GENERAL_MODES:
            ok, text, log, arm = sk.place(a.get('points'), a.get('arm'), a.get('retreat', 'back'), a.get('target_xyz_m'),
                                          a.get('tol_cm'))
        elif name == 'skill_place':
            ok, text, log, arm = sk.place(a.get('points'), a.get('arm'), a.get('retreat', 'back'), a.get('target_xyz_m'),
                                          bool(self.experiments.get('watch_scale')))
        elif name == 'skill_press':
            if self.experiments.get('press') == 'v1':     # the skill as before 2026-12-08, for the replay comparison
                ok, text, log, arm = sk.press_v1(a.get('point'), a.get('offset_cm'), int(a.get('max_presses', 5)))
            else:
                ok, text, log, arm = sk.press(a.get('point'), a.get('offset_cm'), a.get('max_presses', PRESS_MAX))
        else:
            return False, f'NOT AVAILABLE: unknown harness tool {name}', {}
        if self.switches['skills'] in GENERAL_MODES:             # single moves are limited after a failed skill
            self.nudges = None if ok else NUDGE_BUDGET
        if self.switches['skills'] == 'general' and self.switches.get('park') == 'always':   # clear view after skills
            plog = []
            import skills_general as _G
            self.skills.park_arms(plog, min_share=_G.PARK_AFTER_SKILL_SHARE)
            log = list(log) + plog
        view = self.sim.tool('look', {'slots': [1] + ([2 if arm == 'left' else 3] if arm else []), 'max_width': 512})
        return ok, text + '\nsteps:\n- ' + '\n- '.join(log), {'content': [c for c in view.get('content') or []
                                                                          if c.get('type') == 'image' or 'Camera' in c.get('text', '')]}

    def _finish(self, name, res, t0):
        res['content'] = self.filter_content(name, res.get('content') or [])
        res['wall_s'] = round(time.time() - t0, 3)
        res.setdefault('sim_dt', 0.0)
        return res

    def filter_content(self, name, content):
        """images: lab (as returned), head (no wrist pictures), min (no pictures after motions). image_width: shrink."""
        mode, width = self.switches['images'], self.switches['image_width']
        keep_all = name in ('observe', 'look', 'locate', 'calibrate_camera')
        out, skip_caption = [], None
        for i, c in enumerate(content):
            if c.get('type') == 'image':
                cap = out[-1]['text'] if out and out[-1].get('type') == 'text' else ''
                wrist = ('左腕' in cap or '右腕' in cap or 'wrist' in cap.lower())
                drop = (mode == 'head' and wrist and name != 'look') or (mode == 'min' and not keep_all)
                if drop:
                    if out and out[-1].get('type') == 'text' and out[-1].get('text', '').startswith('Camera'):
                        out.pop()
                    continue
                out.append({'type': 'image', 'path': self._shrink(c['path'], width)})
            else:
                out.append(c)
        return out

    @staticmethod
    def _shrink(path, width):
        try:
            from PIL import Image
            img = Image.open(path)
            if img.width <= width:
                return path
            small = img.resize((width, max(1, round(img.height * width / img.width))))
            p2 = path[:-4] + f'_w{width}.jpg'
            small.convert('RGB').save(p2, quality=85)
            return p2
        except Exception:
            return path


def completion_split(meta, calls):
    """Time split of one run from its tool log: model, robot (motion and waits, simulated time), checker model, and
    the simulator overhead that is left out. Completion = model + robot + checker."""
    total = float(meta.get('duration_s') or 0.0)
    tools_wall = sum(float(c.get('wall_s') or 0.0) for c in calls)
    robot = sum(float(c.get('sim_dt') or 0.0) for c in calls)
    checker = sum(float(c.get('checker_s') or 0.0) for c in calls)
    checker_usd = sum(float(c.get('checker_usd') or 0.0) for c in calls)
    model = max(0.0, total - tools_wall)
    return {'total_wall_s': round(total, 2), 'model_s': round(model, 2), 'robot_s': round(robot, 2),
            'checker_s': round(checker, 2), 'checker_usd': round(checker_usd, 6),
            'sim_overhead_s': round(max(0.0, tools_wall - robot - checker), 2),
            'completion_s': round(model + robot + checker, 2), 'tool_calls': len(calls)}
