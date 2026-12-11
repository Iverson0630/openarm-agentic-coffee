#!/usr/bin/env python3
"""Regression runner of the real-robot harness (simulation only, web environment). Needs sim_server.py on 8771.

    python regress_real.py --agent scripted [--layouts P1,S2 | all]
    python regress_real.py --agent llm --backend claude_code|api --model claude-sonnet-5-5 --effort low \
        --harness '{"skills": "compiled", "ledger": "off"}' --layouts P1
    python regress_real.py --configs ablation.json --layouts all        (each config on each layout)
    python regress_real.py --summarize data/regress/<stamp>[,<stamp2>] [--baseline NAME]
    python regress_real.py --agent scripted --passes 2     (the floor is noisy: every layout twice)

Layouts: regression_layouts.json (15 fixed, seeded; phases 1 and 2). Phase 3 (general harness, 2026-12-08):
--layout-set practice|heldout|changed [--set-seed N] takes 15 random layouts from layout_gen.py (practice: fixed seeds,
development only; heldout: a fresh seed per evaluation, the only numbers reported; changed: coffee machine moved or
turned a little, cream mug), with every loose prop parked at the far table end before the layout's poses are set.
Each run: switch the simulation to the real mode with the layout's seed and locate error (scene reset), set the
layout, run the agent, then judge success from the simulator's ground truth (never shown to the agent). With
skills=general the floor also follows the recovery rule of the tool text (a missed placement with the cup upright is
re-picked by the measured axis and placed once more) and picks with the arm on the destination's side.

Agents.
  scripted  The free baseline and the floor: the compiled skills of harness_real.py, called with image points that
            come from the ground truth (the rim of the mug, the coaster, the scale, the drip tray, the start button).
            No model time. Everything else is the same code the LLM gets.
  llm       One backend driven headless with the web app's own run functions (no page): Claude Code (the claude CLI
            with the MCP server) or the Anthropic API. The backend, model, effort and harness switches are recorded.

Per run: clean success and raw success, completion time (model wall + robot simulated time + checker model time; a
failed run counts as the layout's cap), the split, cost, turns, tool calls. Clean success: the task's end state holds
and no other object moved more than 2 cm or tilted more than 15 deg (on the real robot a knocked cup can spill).
Output: <out>/results.jsonl and <out>/summary.json.
Keep rule for a change of the floor (coordinator, 2026-12-08), with --compare: the candidate is run as two passes in
two runner invocations, each on a freshly started simulation. Kept if (1) its clean successes over the 30 runs are at
least the baseline's minus 1, the spread measured between two fresh invocations of the same code (v5a/b), and (2) on
every layout clean in both, its median clean completion time is at most 0.5 s above the baseline's. A change made for a
specific failure must also improve a test that reproduces that failure. The global median clean completion is
reported but not used: with failures counted at the cap it jumps by 20 to 40 s when one run flips (v5: 38.55 s, because
C1 became the 16th of 30 values). The first rule (clean successes not lower, global median lower) was dropped because
of that, and because two passes inside one invocation (v4) showed no spread at all.
"""
import argparse
import asyncio
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402
OUT = paths.REPO
DATA = paths.DATA

ap = argparse.ArgumentParser()
ap.add_argument('--sim', default='http://127.0.0.1:8771')
ap.add_argument('--agent', choices=('scripted', 'llm'), default='scripted')
ap.add_argument('--backend', choices=('claude_code', 'api'), default='claude_code')
ap.add_argument('--model', default='claude-sonnet-5-5')
ap.add_argument('--effort', default='low')
ap.add_argument('--harness', default='{}')
ap.add_argument('--name', default=None, help='config name in the results (default from the settings)')
ap.add_argument('--layouts', default='all')
ap.add_argument('--configs', default=None, help='JSON list of configs {name, agent, backend, model, effort, harness}')
ap.add_argument('--max-budget-usd', type=float, default=0.5, help='per LLM run')
ap.add_argument('--out', default=None)
ap.add_argument('--summarize', default=None, help='one output folder, or several separated by commas (passes add up)')
ap.add_argument('--summary-out', default=None, help='where the merged summary goes (default: last folder)')
ap.add_argument('--compare', default=None, help='baseline folders (comma separated) for the keep rule, with --against')
ap.add_argument('--against', default=None, help='candidate folders (comma separated) for --compare')
ap.add_argument('--baseline', default=None)
ap.add_argument('--lang', default='zh')
ap.add_argument('--watch-scale', type=int, default=0,
                help='scripted floor: 1 = skill_place lowers onto the scale in 1 cm steps (tried 2026-12-07, not kept)')
ap.add_argument('--passes', type=int, default=1, help='run every layout this many times (the scripted floor uses 2)')
ap.add_argument('--rim-guard', default=None, help="skill_pick's rim guard for scripted runs: off, table (variant 1), "
                "max (variant 2), or 1 / 0 as in the first runs (1 meant table in rim_shift23_guard and v5, max in "
                "rim_shift23_guard2 and v6). Default: harness_real.RIM_GUARD")
ap.add_argument('--rim-shift-cm', type=float, default=0.0, help='scripted floor: put the rim pixels this far below the '
                'rim (2.3 mimics the LLM run on P1)')
ap.add_argument('--stop-at-usd', type=float, default=7.5, help='LLM: stop the pass when the total cost reaches this')
ap.add_argument('--layout-set', default=None, help='practice | heldout | changed: generated layouts (layout_gen.py) '
                'instead of regression_layouts.json; heldout and changed use a fresh seed unless --set-seed is given')
ap.add_argument('--set-seed', type=int, default=None, help='seed base of a generated held-out or changed set')
a = ap.parse_args()
if a.out:                       # the claude process runs inside each run folder: a relative path would not resolve
    a.out = os.path.abspath(a.out)

import numpy as np  # noqa: E402

import harness_real as HR  # noqa: E402


def guard_mode():
    g = a.rim_guard
    if g is None:
        return HR.RIM_GUARD
    return {'0': 'off', '1': 'table'}.get(str(g), str(g))


def post(path, body, timeout=900):
    req = urllib.request.Request(a.sim + path, data=json.dumps(body).encode(), method='POST',
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def load_layouts():
    if a.layout_set:
        import layout_gen
        lays = layout_gen.layout_set(a.layout_set, a.set_seed)
        if a.layouts != 'all':
            want = a.layouts.split(',')
            lays = [x for x in lays if x['id'] in want or x['id'].split('_')[0] in want]
        return 0.0, lays
    with open(os.path.join(HERE, 'regression_layouts.json'), encoding='utf-8') as f:
        d = json.load(f)
    lays = d['layouts']
    if a.layouts != 'all':
        want = a.layouts.split(',')
        lays = [x for x in lays if x['id'] in want]
    return d['locate_error_cm'], lays


def start_issues(layout, t):
    """Things that are not as a fresh layout must be: every prop upright on the table, the machine idle, no coffee,
    the red mug where the layout puts it. An empty list means the run starts clean."""
    out = []
    for name, o in (t.get('objects') or {}).items():
        if o['bottom_m'][2] < t.get('table_z', 0.55) - 0.02 or o.get('tilt_deg', 0) > 5:
            out.append(f'{name} not upright on the table: bottom {o["bottom_m"]}, tilt {o.get("tilt_deg")}')
    if (t.get('brew') or {}).get('state') != 'idle':
        out.append(f"machine {t['brew'].get('state')}")
    if any(v for v in (t.get('fill_percent') or {}).values()):
        out.append(f"coffee in cups {t.get('fill_percent')}")
    m = (t.get('objects') or {}).get('mug_red') or {}
    if layout.get('mug_xy') and math.dist(m.get('bottom_m', [9, 9])[:2], layout['mug_xy']) > 0.02:
        out.append(f"mug_red at {m.get('bottom_m')} instead of {layout['mug_xy']}")
    return out


def cup_of(layout):
    return layout.get('cup', 'mug_red')


PARK_X = 0.97                     # far end of the table, behind the reach of both arms and clear of machine and kettle
PARK_Y = {'scale': -0.40, 'mug_red': -0.22, 'mug_cream': -0.08, 'paper_cup': 0.06, 'pitcher': 0.22}


def setup_generated(layout):
    """A generated layout: reset, every prop at its pose, the machine moved if asked, the coaster placed."""
    for attempt in (1, 2):
        info = post('/mode', {'mode': 'real', 'locate_error_cm': 0.0, 'seed': layout['seed']})
        for name, y in PARK_Y.items():       # every loose prop out of the way first: a prop set where another one still
            if name in layout['poses']:       # stands is thrown by the solver (a scale flipped over, 2026-12-08)
                post('/dev/set_pose', {'name': name, 'x': PARK_X, 'y': y, 'yaw_deg': 0})
        if layout.get('machine'):
            post('/dev/move_machine', layout['machine'])
        if layout.get('coaster'):
            post('/dev/set_coaster', {'x': layout['coaster'][0], 'y': layout['coaster'][1]})
        for name, (x, y, yaw) in layout['poses'].items():
            post('/dev/set_pose', {'name': name, 'x': x, 'y': y, 'yaw_deg': yaw})
        t = post('/truth', {}).get('truth') or {}
        issues = start_issues(layout, t)
        for name, (x, y, _yaw) in layout['poses'].items():
            o = (t.get('objects') or {}).get(name) or {}
            if math.dist(o.get('bottom_m', [9, 9])[:2], (x, y)) > 0.03:
                issues.append(f'{name} at {o.get("bottom_m")} instead of ({x}, {y})')
        if not issues:
            break
    layout['_start'] = {'clean': not issues, 'issues': issues, 'attempts': attempt,
                        'objects': {k: {'bottom_m': v['bottom_m'], 'tilt_deg': v.get('tilt_deg')} for k, v in
                                    (t.get('objects') or {}).items()}}
    layout['_start_axis'] = ((t.get('objects') or {}).get(cup_of(layout)) or {}).get('axis_xy')
    return info


def setup(layout, level):
    if layout.get('poses'):
        return setup_generated(layout)
    """Fresh layout: the mode switch resets the whole scene (all props, robot, machine, coffee), then the red mug is
    stood at its place. Checked against start_issues; a dirty start is reset once more."""
    for attempt in (1, 2):
        info = post('/mode', {'mode': 'real', 'locate_error_cm': layout_level(layout, level), 'seed': layout['seed']})
        if layout.get('mug_xy'):
            post('/dev/set_pose', {'name': 'mug_red', 'x': layout['mug_xy'][0], 'y': layout['mug_xy'][1],
                                   'yaw_deg': layout.get('mug_yaw_deg', 180)})      # 180: handle away from the robot
        for name, xy in (layout.get('props') or {}).items():                         # other props moved for this layout
            post('/dev/set_pose', {'name': name, 'x': xy[0], 'y': xy[1], 'yaw_deg': 0})
        t = post('/truth', {}).get('truth') or {}
        issues = start_issues(layout, t)
        if not issues:
            break
    layout['_start'] = {'clean': not issues, 'issues': issues, 'attempts': attempt,
                        'objects': {k: {'bottom_m': v['bottom_m'], 'tilt_deg': v.get('tilt_deg')} for k, v in
                                    (t.get('objects') or {}).items()}}
    layout['_start_axis'] = ((t.get('objects') or {}).get('mug_red') or {}).get('axis_xy')
    return info


def layout_level(layout, level):
    return float(layout.get('locate_error_cm', level))


def success(layout, truth):
    """Ground truth of the task's end state."""
    task = layout['task']
    held = any(HR.truth_relation(truth, 'holding', {'arm': s}) for s in ('left', 'right'))
    cup = cup_of(layout)
    mug = (truth.get('objects') or {}).get(cup) or {}
    upright = mug.get('tilt_deg', 90) < 10
    on_table = abs(mug.get('bottom_m', [0, 0, 0])[2] - truth.get('table_z', 0.55)) < 0.01
    start = layout.get('_start_axis')
    if task == 'move':
        goal = [start[0] + layout['offset_m'][0], start[1] + layout['offset_m'][1]]
        return bool(upright and on_table and not held and math.dist(mug['axis_xy'], goal) < 0.025)
    if task == 'scale':
        if layout.get('poses'):
            return bool(HR.truth_relation(truth, 'on_scale', {'object': cup}) and not held)
        return bool((truth.get('scale_g_true') or 0) >= 150 and upright and not held)
    if task in ('button', 'press'):
        b = truth.get('brew') or {}
        return b.get('state') in ('brewing', 'done') and b.get('pressed_by') == 'finger'
    if task == 'coffee':
        return bool(HR.truth_relation(truth, 'has_coffee', {'object': cup}) and upright and on_table and not held
                    and math.dist(mug['axis_xy'], start) < 0.04)
    if task == 'serve':
        return bool(HR.truth_relation(truth, 'has_coffee', {'object': cup}) and not held
                    and HR.truth_relation(truth, 'on_coaster', {'object': cup}))
    return False


# ------------------------------------------------------------------------------------------------ scripted floor
class Pixels:
    """Head camera projection (pose and field of view from /scene), for the scripted floor only."""

    def __init__(self):
        with urllib.request.urlopen(a.sim + '/scene', timeout=10) as r:
            c = json.loads(r.read())['cameras']['head']
        self.w, self.h = c['w'], c['h']
        self.f = (self.h / 2) / math.tan(math.radians(c['vfov_deg']) / 2)
        w, x, y, z = c['quat_gl']
        self.R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                           [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                           [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        self.p = np.array(c['pos'])

    def __call__(self, p):
        v = self.R.T @ (np.asarray(p, float) - self.p)
        u = self.w / 2 + self.f * v[0] / -v[2] - 0.5
        vv = self.h / 2 - self.f * v[1] / -v[2] - 0.5
        return [round(u / (self.w - 1), 4), round(vv / (self.h - 1), 4)]


def scripted(session, layout, px):
    """The floor: compiled skills with image points from the ground truth."""
    log = []

    def call(name, args):
        res = session.call(name, args, len(log) + 1)
        log.append(res)
        return res

    cup = cup_of(layout)
    general = session.switches.get('skills') in HR.GENERAL_MODES

    def place(args):
        """skill_place, and in general mode the recovery the tool text asks for: a placement that missed but left the
        cup upright is re-picked by the measured axis and placed once more (2 attempts per target)."""
        res = call('skill_place', args)
        txt = res.get('text') or ''
        if general and not res.get('ok') and 'Re-pick it with skill_pick' in txt:
            m = re.search(r'upright at \[([-0-9.]+), ([-0-9.]+)\] m, rim at z ([0-9.]+) m', txt)
            if m and call('skill_pick', {'axis_xyz_m': [float(m.group(1)), float(m.group(2)), float(m.group(3))]}).get('ok'):
                res = call('skill_place', args)
        return res

    def rim(shift_cm=None):
        t = session.sim.truth()['objects'][cup]
        shift = a.rim_shift_cm if shift_cm is None else shift_cm
        ax, top = np.array(t['axis_xy']), t['top_z_m'] - 0.003 - shift / 100.0
        r = t.get('radius_m') or HR.CUPS['mug']['radius']
        v = ax / np.linalg.norm(ax)
        perp = np.array([-v[1], v[0]])
        return [px([*(ax + r * perp), top]), px([*(ax - r * perp), top]), px([*(ax - r * v), top])]

    tr = session.sim.truth()
    task = layout['task']
    session.experiments['rim_guard'] = guard_mode()
    start = layout.get('_start_axis')
    ledger = session.switches['ledger'] == 'on'
    vlm = session.switches['checker'] == 'vlm'
    arm = 'left' if (start or [0, 0])[1] >= 0 else 'right'
    # the arm an agent picks with: the one on the side where the cup must go (each arm reaches its own side and a
    # little past the middle), else the cup's side
    dest_y = tr['spout_xy'][1] if task in ('coffee', 'serve') else (tr['scale_center_xy'][1] if task == 'scale' else None)
    pick_arm = None if dest_y is None else ('left' if dest_y >= 0 else 'right')
    if pick_arm:
        arm = pick_arm

    def ck(gid):
        if ledger:
            call('ledger_check', {'id': gid})

    if ledger:      # the floor's ledger, with checks before a sub-goal is reached (they must fail) and after
        about = lambda rel: {'object': 'mug_red', 'relation': rel}          # noqa: E731
        plan = {'move': [{'id': 'hold', 'goal': 'hold the red mug', 'check': {'type': 'holding', 'arm': arm}},
                         {'id': 'down', 'goal': 'mug set down and released', 'check': {'type': 'released', 'arm': arm}}]
                + ([{'id': 'up', 'goal': 'mug upright', 'check': {'type': 'visual', 'cameras': ['head'],
                     'question': 'Is the red mug standing upright on the table, not held by a gripper?',
                     'about': about('upright')}}] if vlm else []),
                'scale': [{'id': 'hold', 'goal': 'hold the red mug', 'check': {'type': 'holding', 'arm': 'right'}},
                          {'id': 'weigh', 'goal': 'mug on the scale', 'check': {'type': 'scale_reads', 'min_g': 150,
                                                                                'max_g': 400}}]
                + ([{'id': 'see', 'goal': 'mug on the scale', 'check': {'type': 'visual', 'cameras': ['head'],
                     'question': 'Is the red mug standing on the pocket scale?', 'about': about('on_scale')}}] if vlm else []),
                'button': [{'id': 'brew', 'goal': 'machine brewing', 'check': {'type': 'machine_brewing'}}],
                'coffee': [{'id': 'hold', 'goal': 'hold the red mug', 'check': {'type': 'holding', 'arm': 'left'}},
                           {'id': 'brew', 'goal': 'machine brewing', 'check': {'type': 'machine_brewing'}},
                           {'id': 'down', 'goal': 'mug back and released', 'check': {'type': 'released', 'arm': 'left'}}]
                + ([{'id': 'full', 'goal': 'coffee in the mug', 'check': {'type': 'visual', 'cameras': ['head'],
                     'question': 'Is there brown coffee in the red mug?', 'about': about('has_coffee')}}] if vlm else [])}[task]
        call('ledger_plan', {'subgoals': plan})
        for g in plan:
            if g['id'] in ('hold', 'weigh', 'brew', 'see', 'full'):
                ck(g['id'])                                                   # not reached yet
    if task in ('move', 'scale', 'coffee', 'serve'):
        first = call('skill_pick', {'points': rim(), **({'arm': pick_arm} if pick_arm else {})})
        if not first.get('ok'):
            # one retry, as an agent would. After the rim guard refused points that sit too low, an agent follows
            # the reply and points at the rim's top edge (with --rim-shift-cm that is the unshifted rim).
            again = rim(0.0) if 'above the table' in (first.get('text') or '') else rim()
            if not call('skill_pick', {'points': again, **({'arm': pick_arm} if pick_arm else {})}).get('ok'):
                return log
        ck('hold')
    if task == 'move':
        off = layout['offset_m']
        place({'target_xyz_m': [start[0] + off[0], start[1] + off[1], tr['table_z']]})
        ck('down')
        ck('up')
    elif task == 'scale':
        sx, sy = tr['scale_center_xy']
        session.experiments['watch_scale'] = bool(a.watch_scale)     # the stepwise lowering that was tried (not kept)
        place({'target_xyz_m': [sx, sy, tr['scale_top_z']]})
        ck('weigh')
        ck('see')
    elif task in ('button', 'press', 'coffee', 'serve'):
        if task in ('coffee', 'serve'):
            sx, sy = tr['spout_xy']
            retreat = 'back' if session.switches.get('skills') in HR.GENERAL_MODES else 'ready'   # general: the skill clears the view
            if not place({'target_xyz_m': [sx, sy, tr['tray_z']], 'retreat': retreat}).get('ok'):
                return log
        B = tr.get('start_button_face_m') or session.sim.truth().get('start_button_face_m')
        if not call('skill_press', {'point': px(B)}).get('ok'):
            return log
        ck('brew')
        if task in ('coffee', 'serve'):
            call('wait', {'seconds': 11})
            m = session.sim.truth()['objects'][cup]           # where the floor set it down (an agent has the reply)
            if not call('skill_pick', {'axis_xyz_m': [*m['axis_xy'], m['top_z_m']]}).get('ok'):
                return log
            if task == 'coffee':
                place({'target_xyz_m': [start[0], start[1], tr['table_z']]})
            else:
                cx, cy = tr['coaster'][:2]
                place({'target_xyz_m': [cx, cy, tr['table_z']]})
            ck('down')
            ck('full')
    return log


# ------------------------------------------------------------------------------------------------ runs
def write_calls(run_dir, results):
    with open(os.path.join(run_dir, 'tool_calls.jsonl'), 'w') as f:
        for i, r in enumerate(results):
            f.write(json.dumps({'n': i + 1, 'ok': r.get('ok'), 'wall_s': r.get('wall_s'), 'sim_dt': r.get('sim_dt'),
                                'checker_s': r.get('checker_s'), 'checker_usd': r.get('checker_usd'), 'inner': r.get('inner'),
                                'text': (r.get('text') or '')[:3000]}, ensure_ascii=False) + '\n')


def run_scripted(layout, cfg, out_dir, px):
    rid = f"{layout['id']}_{cfg['name']}_{time.strftime('%H%M%S')}"
    run_dir = os.path.join(out_dir, 'runs', rid)
    os.makedirs(run_dir, exist_ok=True)
    session = HR.HarnessSession(cfg.get('harness') or {'skills': 'compiled'}, a.sim, run_dir, tag_prefix=rid)
    t0 = time.time()
    results = scripted(session, layout, px)
    meta = {'duration_s': round(time.time() - t0, 2)}
    write_calls(run_dir, results)
    return rid, run_dir, meta, results, 0.0, None


async def run_llm(layout, cfg, out_dir, info):
    sys.argv = [sys.argv[0], '--sim', a.sim, '--max-budget-usd', str(a.max_budget_usd)]
    import web_app as W
    W.DATA = out_dir
    run = W.Run(layout['instruction'], cfg['model'], cfg['effort'], backend=cfg['backend'], lang=a.lang,
                budget_usd=a.max_budget_usd if cfg['backend'] == 'api' else None, mode='real', mode_info=info,
                harness=cfg.get('harness'))
    run.meta['regression'] = {'layout': layout['id'], 'config': cfg['name']}
    cap_wall = layout['cap_s'] * 2.5
    if cfg['backend'] == 'api':
        key, _src = W.KEYS.active()
        if not key:
            raise SystemExit('no API key')
        task = asyncio.ensure_future(W.run_api(run, key, ''))
        run.task = task
    else:
        task = asyncio.ensure_future(W.run_claude(run))
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=cap_wall)
    except asyncio.TimeoutError:
        run.meta['stop_requested'] = True
        run.meta['stopped_at_cap'] = True
        if run.proc is not None and run.proc.returncode is None:
            run.proc.terminate()
        elif run.task is not None:
            run.task.cancel()
        try:
            await asyncio.wait_for(task, timeout=60)
        except Exception:
            pass
    calls = run.tool_log()
    cost = run.meta.get('cost_estimate_usd', run.meta.get('cost_usd')) or 0.0
    return run.id, run.dir, run.meta, calls, cost, run.meta.get('status')


LEVEL = [2.0]


DISTURB_MOVE_M, DISTURB_TILT_DEG = 0.02, 15.0      # clean success: no other object moved more or tilted more


def disturbed(layout, truth):
    """Non-target props that moved more than 2 cm or tilted more than 15 deg during the run (the red mug is the target
    of every task except the button tasks)."""
    out = []
    start = layout['_start']['objects']
    for name, o in (truth.get('objects') or {}).items():
        if name == cup_of(layout) and layout['task'] not in ('button', 'press'):
            continue
        s0 = start.get(name)
        if s0 and (math.dist(o['bottom_m'], s0['bottom_m']) > DISTURB_MOVE_M or o.get('tilt_deg', 0) > DISTURB_TILT_DEG):
            out.append({'name': name, 'start': s0['bottom_m'], 'end': o['bottom_m'], 'tilt_deg': o.get('tilt_deg'),
                        'moved_cm': round(math.dist(o['bottom_m'], s0['bottom_m']) * 100, 1)})
    return out


def record(layout, cfg, rid, run_dir, meta, calls, cost, status, out_dir, failures0=0, pass_no=1):
    truth = post('/truth', {}).get('truth') or {}
    ok = success(layout, truth)
    if (truth.get('physics_failures') or 0) > failures0:      # the scene was reset after a physics failure
        ok = False
    # other props that moved or tipped (disturbed) turn a success into a non-clean one; raw success is kept beside it
    split = HR.completion_split(meta, calls)
    if split['completion_s'] > layout['cap_s']:
        ok = False
    dist_ = disturbed(layout, truth)
    clean = bool(ok and not dist_)
    rec = {'layout': layout['id'], 'task': layout['task'], 'config': cfg['name'], 'agent': cfg['agent'],
           'backend': cfg.get('backend'), 'model': cfg.get('model'), 'effort': cfg.get('effort'),
           'harness': HR.normalize(cfg.get('harness')), 'pass': pass_no, 'success': ok, 'clean_success': clean,
           'status': status, 'watch_scale': bool(a.watch_scale), 'set': layout.get('set'), 'cup': cup_of(layout),
           'machine': layout.get('machine'),
           'rim_guard': guard_mode() if cfg['agent'] == 'scripted' else HR.RIM_GUARD,
           'rim_shift_cm': a.rim_shift_cm,
           'completion_s': split['completion_s'] if ok else float(layout['cap_s']),
           'clean_completion_s': split['completion_s'] if clean else float(layout['cap_s']), 'split': split,
           'objects_end': {k: {'bottom_m': v['bottom_m'], 'tilt_deg': v.get('tilt_deg')}
                           for k, v in (truth.get('objects') or {}).items()},
           'objects_start': layout['_start']['objects'],
           'cost_usd': round(float(cost or 0.0) + split.get('checker_usd', 0.0), 6),
           'agent_cost_usd': round(float(cost or 0.0), 6), 'checker_cost_usd': split.get('checker_usd', 0.0), 'turns': meta.get('num_turns'), 'run_id': rid, 'run_dir': run_dir,
           'truth_end': {k: truth.get(k) for k in ('brew', 'scale_g_true', 'fill_percent', 'physics_failures')},
           'truth_end_full': HR.truth_snapshot(truth),         # enough to judge the run again with a corrected rule
           'locate_error_cm': layout_level(layout, LEVEL[0]), 'seed': layout['seed'],
           'start_clean': layout['_start']['clean'], 'start_issues': layout['_start']['issues'],
           'start_attempts': layout['_start']['attempts'],
           'physics_failure_in_run': (truth.get('physics_failures') or 0) > failures0,
           'disturbed': dist_,
           'mug_end': (truth.get('objects') or {}).get('mug_red')}
    led = os.path.join(run_dir, 'ledger_truth.jsonl')
    if os.path.exists(led):
        rows = [json.loads(line) for line in open(led) if line.strip()]
        by = {}
        for r in rows:
            b = by.setdefault(r['check'].get('type'), {'n': 0, 'passed': 0, 'truth_true': 0, 'false_accept': 0,
                                                       'false_reject': 0, 'unknown_truth': 0})
            b['n'] += 1
            b['passed'] += bool(r['passed'])
            b['truth_true'] += r['truth'] is True
            b['false_accept'] += bool(r['passed'] and r['truth'] is False)
            b['false_reject'] += bool(not r['passed'] and r['truth'] is True)
            b['unknown_truth'] += r['truth'] is None
        rec['checks'] = {'n': len(rows), 'false_accept': sum(b['false_accept'] for b in by.values()),
                         'false_reject': sum(b['false_reject'] for b in by.values()), 'by_type': by}
    with open(os.path.join(out_dir, 'results.jsonl'), 'a') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(json.dumps({k: rec[k] for k in ('layout', 'config', 'clean_success', 'success', 'clean_completion_s',
                                          'cost_usd')} | {'disturbed': [d['name'] for d in dist_]} |
                     {'split': {k: split[k] for k in ('model_s', 'robot_s', 'checker_s', 'sim_overhead_s')}}), flush=True)
    return rec


def _merge_checks(items):
    out = {}
    for c in items:
        for t, b in (c.get('by_type') or {}).items():
            o = out.setdefault(t, {k: 0 for k in b})
            for k, v in b.items():
                o[k] += v
    return out


def load_rows(dirs):
    """Results of one or more output folders. A config's passes continue across folders (a record without a pass
    number is pass 1 of its folder)."""
    rows, seen = [], {}
    for d in dirs:
        rs = [json.loads(line) for line in open(os.path.join(d, 'results.jsonl')) if line.strip()]
        base = dict(seen)
        for r in rs:
            r['pass'] = int(r.get('pass') or 1) + base.get(r['config'], 0)
            r['_dir'] = os.path.basename(os.path.normpath(d))
            seen[r['config']] = max(seen.get(r['config'], 0), r['pass'])
        rows += rs
    return rows


def _med(xs):
    xs = list(xs)
    if not xs or any(x is None for x in xs):     # an unknown value (old records without disturbed objects)
        return None
    return round(statistics.median(xs), 2)


def _sum(xs):
    xs = list(xs)
    return None if any(x is None for x in xs) else sum(bool(x) for x in xs)


def _spread(per_pass, per_layout):
    """Largest minus smallest per-pass value (None with one pass or unknown clean values), and the layouts whose
    passes disagree."""
    vals = list(per_pass.values())
    if len(vals) < 2:
        return None
    out = {'success': max(v['success'] for v in vals) - min(v['success'] for v in vals)}
    for k in ('clean_success', 'median_clean_completion_s'):
        xs = [v[k] for v in vals]
        out[k] = None if None in xs else round(max(xs) - min(xs), 2)
    out['layouts_that_differ'] = [k for k, v in per_layout.items()
                                  if v['clean'][0] != '?' and 0 < int(v['clean'].split('/')[0]) < int(v['clean'].split('/')[1])]
    return out


def summarize(dirs, baseline=None, out_path=None):
    dirs = [d for d in (dirs.split(',') if isinstance(dirs, str) else dirs) if d]
    rows = load_rows(dirs)
    by = {}
    for r in rows:
        by.setdefault(r['config'], []).append(r)
    with open(os.path.join(HERE, 'regression_layouts.json'), encoding='utf-8') as f:
        caps = {x['id']: float(x['cap_s']) for x in json.load(f)['layouts']}
    summ = {}
    for name, rs in by.items():
        old = [r for r in rs if 'clean_success' not in r]
        for r in old:         # records written before clean success kept their disturbed list (3 cm / 10 deg then)
            if 'disturbed' not in r:          # written before disturbed objects were recorded: clean is unknown
                r['clean_success'], r['clean_completion_s'] = None, None
                continue
            r['clean_success'] = bool(r['success'] and not r.get('disturbed'))
            r['clean_completion_s'] = r['completion_s'] if r['clean_success'] else caps.get(r['layout'], r['completion_s'])
        passes = sorted({r['pass'] for r in rs})
        per_pass = {p: {'runs': sum(1 for r in rs if r['pass'] == p),
                        'clean_success': _sum(r['clean_success'] for r in rs if r['pass'] == p),
                        'success': sum(1 for r in rs if r['pass'] == p and r['success']),
                        'median_clean_completion_s': _med(r['clean_completion_s'] for r in rs if r['pass'] == p),
                        'folder': sorted({r['_dir'] for r in rs if r['pass'] == p})} for p in passes}
        lays = sorted({r['layout'] for r in rs}, key=lambda x: (x[0] != 'P', x[0] != 'S', x[0] != 'B', x))
        per_layout = {}
        for lay in lays:
            lr = sorted((r for r in rs if r['layout'] == lay), key=lambda r: r['pass'])
            k_clean = _sum(r['clean_success'] for r in lr)
            per_layout[lay] = {'clean': f"{'?' if k_clean is None else k_clean}/{len(lr)}",
                               'raw': f"{sum(r['success'] for r in lr)}/{len(lr)}",
                               'clean_completion_s': [r['clean_completion_s'] for r in lr],
                               'completion_s': [r['completion_s'] for r in lr],
                               'locate_error_cm': lr[0].get('locate_error_cm'),
                               'start_clean': [r.get('start_clean') for r in lr],
                               'physics_failure_in_run': [r.get('physics_failure_in_run') for r in lr],
                               'disturbed': [[d['name'] for d in r.get('disturbed') or []] for r in lr]}
        summ[name] = {'runs': len(rs), 'passes': len(passes), 'clean_success': _sum(r['clean_success'] for r in rs),
                      'success': sum(r['success'] for r in rs),
                      'median_clean_completion_s': _med(r['clean_completion_s'] for r in rs),
                      'median_completion_s': _med(r['completion_s'] for r in rs),
                      'disturb_rule': f'other object moved > {DISTURB_MOVE_M * 100:g} cm or tilted > '
                                      f'{DISTURB_TILT_DEG:g} deg' + (f' ({len(old)} older records: 3 cm or 10 deg)'
                                                                     if old else ''),
                      'per_pass': per_pass,
                      'spread_between_passes': _spread(per_pass, per_layout),
                      'runs_with_disturbed_objects': sum(1 for r in rs if r.get('disturbed')),
                      'disturbed_objects': sum(len(r.get('disturbed') or []) for r in rs),
                      'tilted_objects': sum(1 for r in rs for d in (r.get('disturbed') or [])
                                            if (d.get('tilt_deg') or 0) > DISTURB_TILT_DEG),
                      'mean_cost_usd': round(sum(r['cost_usd'] for r in rs) / len(rs), 5),
                      'checker_cost_usd_total': round(sum(r.get('checker_cost_usd') or 0.0 for r in rs), 6),
                      'median_model_s': _med(r['split']['model_s'] for r in rs),
                      'median_robot_s': _med(r['split']['robot_s'] for r in rs),
                      'checker_s_total': round(sum(r['split'].get('checker_s', 0) for r in rs), 2),
                      'checks': _merge_checks([r.get('checks') for r in rs if r.get('checks')]),
                      'by_task': {t: {'runs': sum(1 for r in rs if r['task'] == t),
                                      'clean_success': _sum(r['clean_success'] for r in rs if r['task'] == t),
                                      'success': sum(1 for r in rs if r['task'] == t and r['success']),
                                      'disturbed_objects': sum(len(r.get('disturbed') or []) for r in rs if r['task'] == t),
                                      'locate_error_cm': sorted({r.get('locate_error_cm') for r in rs if r['task'] == t}),
                                      'median_clean_completion_s': _med(r['clean_completion_s'] for r in rs if r['task'] == t),
                                      'median_completion_s': _med(r['completion_s'] for r in rs if r['task'] == t),
                                      'median_robot_s': _med(r['split']['robot_s'] for r in rs if r['task'] == t)}
                                  for t in sorted({r['task'] for r in rs})},
                      'per_layout': per_layout}
    if baseline and baseline in summ:      # keep rule, for configs side by side in the same folders (see compare)
        b = summ[baseline]
        for name, s in summ.items():
            if name != baseline and None not in (s['clean_success'], b['clean_success']):
                rises = [statistics.median([t for t in v['clean_completion_s'] if t is not None and t < 299.0])
                         - statistics.median([t for t in b['per_layout'][k]['clean_completion_s']
                                              if t is not None and t < 299.0])
                         for k, v in s['per_layout'].items() if k in b['per_layout']
                         and any(t is not None and t < 299.0 for t in v['clean_completion_s'])
                         and any(t is not None and t < 299.0 for t in b['per_layout'][k]['clean_completion_s'])]
                s['kept_vs_' + baseline] = bool(s['clean_success'] >= b['clean_success'] - KEEP_SPREAD_RUNS and
                                                (not rises or max(rises) <= KEEP_LAYOUT_RISE_S))
    out_path = out_path or os.path.join(dirs[-1], 'summary.json' if len(dirs) == 1 else 'summary_merged.json')
    with open(out_path, 'w') as f:
        json.dump({'folders': dirs, 'configs': summ}, f, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    print('summary in', out_path)
    return summ


KEEP_SPREAD_RUNS = 1        # clean runs by which two fresh invocations of the same floor differed (v5a/b, 2026-12-08)
KEEP_LAYOUT_RISE_S = 0.5    # largest allowed rise of a layout's median clean completion time


def compare(base_dirs, cand_dirs, out_path=None):
    """The keep rule (module docstring) for a candidate against a baseline, each one or more folders of runs."""
    def per_layout(dirs):
        rows = load_rows([d for d in dirs.split(',') if d])
        out = {}
        for r in rows:
            cs = r.get('clean_success')
            if cs is None and 'disturbed' in r:
                cs = bool(r['success'] and not r.get('disturbed'))
            o = out.setdefault(r['layout'], {'runs': 0, 'clean': 0, 'clean_s': []})
            o['runs'] += 1
            if cs:
                o['clean'] += 1
                o['clean_s'].append(r['split']['completion_s'])
        return out
    b, c = per_layout(base_dirs), per_layout(cand_dirs)
    nb, nc = sum(v['clean'] for v in b.values()), sum(v['clean'] for v in c.values())
    rises = {}
    for lay in sorted(set(b) & set(c)):
        if b[lay]['clean_s'] and c[lay]['clean_s']:
            rises[lay] = round(statistics.median(c[lay]['clean_s']) - statistics.median(b[lay]['clean_s']), 2)
    worst = max(rises.values()) if rises else None
    res = {'baseline': base_dirs, 'candidate': cand_dirs,
           'clean_baseline': f"{nb}/{sum(v['runs'] for v in b.values())}",
           'clean_candidate': f"{nc}/{sum(v['runs'] for v in c.values())}",
           'clean_ok': nc >= nb - KEEP_SPREAD_RUNS,
           'layout_time_change_s': rises, 'largest_rise_s': worst,
           'times_ok': worst is None or worst <= KEEP_LAYOUT_RISE_S,
           'per_layout_clean': {lay: [f"{b.get(lay, {}).get('clean', 0)}/{b.get(lay, {}).get('runs', 0)}",
                                      f"{c.get(lay, {}).get('clean', 0)}/{c.get(lay, {}).get('runs', 0)}"]
                                for lay in sorted(set(b) | set(c), key=lambda x: (x[0] != 'P', x[0] != 'S', x[0] != 'B', x))}}
    res['keep'] = bool(res['clean_ok'] and res['times_ok'])
    print(json.dumps(res, indent=1))
    if out_path:
        with open(out_path, 'w') as f:
            json.dump(res, f, indent=1)
    return res


def main():
    if a.compare:
        return compare(a.compare, a.against, a.summary_out)
    if a.summarize:
        return summarize(a.summarize, a.baseline, a.summary_out)
    level, lays = load_layouts()
    LEVEL[0] = level
    out_dir = a.out or os.path.join(DATA, 'regress', time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)
    if a.configs:
        with open(a.configs) as f:
            configs = json.load(f)
    else:
        h = json.loads(a.harness or '{}')
        if a.agent == 'scripted' and h.get('skills') not in ('compiled',) + HR.GENERAL_MODES:
            h = {**h, 'skills': 'compiled'}
        name = a.name or (a.agent if a.agent == 'scripted' else
                          f"{a.backend}:{a.model}:{a.effort}:" + ','.join(f'{k}={v}' for k, v in HR.normalize(h).items()))
        configs = [{'name': name, 'agent': a.agent, 'backend': a.backend if a.agent == 'llm' else None,
                    'model': a.model if a.agent == 'llm' else None, 'effort': a.effort if a.agent == 'llm' else None,
                    'harness': h}]
    if a.layout_set:
        with open(os.path.join(out_dir, 'layouts.json'), 'w') as f:
            json.dump(lays, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, 'configs.json'), 'w') as f:
        json.dump({'configs': configs, 'layouts': [x['id'] for x in lays], 'default_locate_error_cm': level,
                   'locate_error_cm_per_layout': {x['id']: layout_level(x, level) for x in lays}}, f, indent=1)
    px = None
    done = {}                 # passes already in this folder, per config: new passes continue the count
    res_path = os.path.join(out_dir, 'results.jsonl')
    if os.path.exists(res_path):
        for line in open(res_path):
            if line.strip():
                r = json.loads(line)
                done[r['config']] = max(done.get(r['config'], 0), int(r.get('pass') or 1))
    spent = 0.0
    for k in range(a.passes):           # pass-major: every layout once, then again
        for cfg in configs:
            pass_no = done.get(cfg['name'], 0) + k + 1
            for lay in lays:
                if cfg['agent'] == 'llm' and spent >= a.stop_at_usd:
                    print(f'STOP: the pass has spent {spent:.3f} USD (limit {a.stop_at_usd}); {lay["id"]} not run',
                          flush=True)
                    continue
                info = setup(lay, level)
                failures0 = (post('/truth', {}).get('truth') or {}).get('physics_failures') or 0
                if cfg['agent'] == 'scripted':
                    px = px or Pixels()
                    rid, run_dir, meta, calls, cost, status = run_scripted(lay, cfg, out_dir, px)
                else:
                    rid, run_dir, meta, calls, cost, status = asyncio.run(run_llm(lay, cfg, out_dir, info))
                rec = record(lay, cfg, rid, run_dir, meta, calls, cost, status, out_dir, failures0, pass_no)
                spent += rec['cost_usd']
                if cfg['agent'] == 'llm':
                    print(f'spent so far {spent:.4f} USD', flush=True)
    summarize([out_dir], a.baseline)
    print('results in', out_dir)


if __name__ == '__main__':
    main()
