#!/usr/bin/env python3
"""Scripted reference of the real-robot mode (no LLM, simulation only). Writes data/real_reference_*.json.

    python experiments/reference_real.py [--levels 0,2] [--trials pick,scale,button]

It drives sim_server.py (real mode) with the lab's 12 tools only, as an agent would. Two things an agent does by
looking are given to the script from the ground truth: which pixels to hand to locate() (the rim of a mug, the
middle of the start button, the top of the scale) and the mug's height (6.1 cm). Every position used for a motion
comes from locate(), with the session's bias and noise. /dev/set_pose stands the mug at the test positions between
trials. The ground truth decides success:
  pick and place   the HOLDING verdict after closing, the mug 5 cm above the table while carried, at the end upright
                   (tilt under 10 deg) on the table, its axis within 2.5 cm of the place target, the hand open
  place on scale   as above, the mug's bottom on the scale's top (within 1 cm in height, 3 cm of the scale's centre)
  button press     the machine is brewing after the press (the button went through 75 % of its 2 mm travel)
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import real_lab as L  # noqa: E402

import paths  # noqa: E402
OUT = paths.REPO
SIM = 'http://127.0.0.1:8771'
TABLE_Z = 0.55
MUG_H, MUG_R = 0.061, 0.026            # Mug026, the red mug (Lightwheel bounding box: 7.3 x 5.2 x 6.1 cm with handle)
TIP = 0.060                            # closed fingertips beyond the grasp point (gripper_geometry.json: -170 vs -110 mm)
PAD = 0.048                            # mug axis beyond the grasp point for a side grasp (pads 46 to 60 mm out,
                                       # 4.5 to 5.5 cm held in the 2026-12-07 grip tests)
LOG = []


def post(path, body, timeout=900):
    req = urllib.request.Request(SIM + path, data=json.dumps(body).encode(), method='POST',
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(SIM + path, timeout=10) as r:
        return json.loads(r.read())


N = [0]


def tool(tool_name, **args):
    N[0] += 1
    t0 = time.time()
    res = post('/tool', {'name': tool_name, 'args': args, 'tag': f'ref{N[0]:04d}_{tool_name}', 'mode': 'real'})
    first = next((c['text'] for c in res.get('content', []) if c['type'] == 'text'), res.get('text', ''))
    LOG.append({'n': N[0], 'tool': tool_name, 'args': args, 'wall_s': round(time.time() - t0, 2), 'ok': res.get('ok'),
                'first_text': first[:600], 'sim_time_s': res.get('sim_time_s')})
    res['first'] = first
    return res


class HeadCam:
    """Projection into the head camera's left-eye picture (pose and field of view from /scene)."""

    def __init__(self):
        c = get('/scene')['cameras']['head']
        self.w, self.h = c['w'], c['h']
        self.f = (self.h / 2) / math.tan(math.radians(c['vfov_deg']) / 2)
        w, x, y, z = c['quat_gl']
        self.R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                           [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                           [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        self.p = np.array(c['pos'])

    def frac(self, p):
        v = self.R.T @ (np.asarray(p, float) - self.p)          # OpenGL camera: x right, y up, looks along -z
        if v[2] >= -1e-6:
            return None
        u = self.w / 2 + self.f * v[0] / -v[2] - 0.5
        vv = self.h / 2 - self.f * v[1] / -v[2] - 0.5
        return [round(u / (self.w - 1), 4), round(vv / (self.h - 1), 4)]


def measure(cam, pts):
    """locate() for world points (pixels from the projection). Returns xyz (m) or None per point, and the reply."""
    fr = [cam.frac(p) for p in pts]
    ask = [f for f in fr if f is not None]
    res = tool('locate', points=ask)
    out, k = [], 0
    data = json.loads(res['first']) if res['first'].startswith('{') else {'points': []}
    for f in fr:
        if f is None:
            out.append(None)
            continue
        r = data['points'][k] if k < len(data.get('points', [])) else {}
        k += 1
        out.append(np.array(r['xyz_m']) if 'xyz_m' in r else None)
    return out, data


def state():
    return json.loads(tool('get_robot_state')['first'])


def hand_R(arm, st):
    q = [math.radians(st['arms'][arm]['joints_deg'][f'joint{i}']) for i in range(1, 8)]
    _p, R, _ = L.ROBOT.tcp(arm, q)
    return R


def target_R(R_cur, d):
    """Hand rotation with the fingers along d and the pinch axis as close as possible to the current one."""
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
    """rpy (deg) with trajectory.rpy_matrix(rpy) @ R_cur = R_des (Rz(yaw) Ry(pitch) Rx(roll), world axes)."""
    M = R_des @ R_cur.T
    pitch = math.asin(max(-1.0, min(1.0, -M[2, 0])))
    roll = math.atan2(M[2, 1], M[2, 2])
    yaw = math.atan2(M[1, 0], M[0, 0])
    return [round(math.degrees(a), 2) for a in (roll, pitch, yaw)]


def truth_of(res):
    return res.get('truth') or {}


def result_of(res, arm):
    try:
        j = json.loads(res['first'])
    except (ValueError, TypeError):
        return res['first'][:200]
    if arm in j and isinstance(j[arm], dict):
        return j[arm].get('result')
    return j.get('result') or j


def move(arm, target, speed, rpy=None, gripper=None):
    """move_to; if the lab's planner refuses it, steps of at most 7.5 cm with move_grasp_point (IK step only), as the
    lab's instructions suggest for a refused path. Returns (reply, how)."""
    body = dict(target)
    if rpy is not None:
        body['rpy_deg'] = rpy
    if gripper is not None:
        body['gripper'] = gripper
    r = tool('move_to', **{arm: body, 'speed_cm_s': speed})
    if not r['first'].startswith('NOT') or rpy is not None:
        return r, 'move_to'
    cur = np.array(state()['arms'][arm]['grasp_point_m'])
    goal = np.array([float(target.get(k, c)) for k, c in zip('xyz', cur)])
    delta = goal - cur
    n = max(1, int(math.ceil(np.linalg.norm(delta) / 0.075)))
    for _ in range(n):
        dx, dy, dz = (delta / n * 100).tolist()
        r = tool('move_grasp_point', arm=arm, dx_cm=dx, dy_cm=dy, dz_cm=dz, frame='world')
        if r['first'].startswith('NOT'):
            break
    if gripper is not None and not r['first'].startswith('NOT'):
        r = tool('set_gripper', arm=arm, open_fraction=float(gripper))
    return r, 'move_grasp_point'


# ------------------------------------------------------------------------------------------------ trials
def pick_place(cam, arm, mug_xy, place, level, support='table'):
    rec = {'trial': 'scale' if support == 'scale' else 'pick_place', 'arm': arm, 'level_cm': level,
           'mug_xy_set': mug_xy, 'place': place, 'steps': []}
    post('/reset', {})
    rec['mug_bottom_after_set'] = post('/dev/set_pose', {'name': 'mug_red', 'x': mug_xy[0], 'y': mug_xy[1],
                                                          'yaw_deg': 180})['bottom_m']     # handle away from the robot
    t0 = time.time()
    obs = tool('observe')
    tr = truth_of(obs)['objects']['mug_red']
    ax_t = np.array(tr['axis_xy'])
    top_t = tr['top_z_m']
    rim = [np.array([ax_t[0], ax_t[1] + s * MUG_R, top_t - 0.003]) for s in (1, -1)]
    rim.append(np.array([ax_t[0] - MUG_R, ax_t[1], top_t - 0.003]))
    meas, data = measure(cam, rim)
    rec['locate_mug'] = data
    side = [m for m in meas[:2] if m is not None]
    if len(side) == 2:
        ax, ay = (side[0][:2] + side[1][:2]) / 2
        top = float(np.mean([s[2] for s in side])) + 0.003
    elif meas[2] is not None:
        ax, ay, top = meas[2][0] + MUG_R, meas[2][1], meas[2][2] + 0.003
    elif side:
        ax, ay, top = side[0][0], side[0][1] - math.copysign(MUG_R, side[0][1] - ax_t[1]), side[0][2] + 0.003
    else:
        rec.update(success=False, reason='locate measured no point of the mug')
        return rec
    rec['mug_measured'] = [round(float(ax), 4), round(float(ay), 4), round(float(top), 4)]
    rec['mug_error_cm'] = round(float(np.linalg.norm(np.array([ax, ay]) - ax_t)) * 100, 2)
    grip_z = top - 0.026
    st = state()
    R0 = hand_R(arm, st)
    rpy = rpy_between(R0, target_R(R0, [1.0, 0.0, 0.0]))
    pre = {'x': ax - PAD - 0.08, 'y': ay, 'z': grip_z, 'rpy_deg': rpy, 'gripper': 1}
    r = tool('move_to', **{arm: pre, 'speed_cm_s': 10})
    rec['steps'].append(['pre-grasp', result_of(r, arm)])
    if r['first'].startswith('NOT'):
        rec.update(success=False, reason='pre-grasp refused: ' + r['first'][:160])
        return rec
    r = tool('move_to', **{arm: {'x': ax - PAD}, 'speed_cm_s': 4})
    rec['steps'].append(['advance', result_of(r, arm)])
    r = tool('set_gripper', arm=arm, open_fraction=0.0)
    res_close = result_of(r, arm)
    rec['steps'].append(['close', res_close])
    rec['holding_verdict'] = 'HOLDING' in str(res_close)
    r, how = move(arm, {'z': grip_z + 0.10}, 6)
    rec['steps'].append(['lift ' + how, result_of(r, arm)])
    t_lift = truth_of(r)['objects']['mug_red']
    rec['lifted_cm'] = round((t_lift['bottom_m'][2] - TABLE_Z) * 100, 1)
    bottom_est = top - MUG_H
    if support == 'scale':
        sc = truth_of(r)['objects']['scale']
        sc_top = np.array([sc['bottom_m'][0], sc['bottom_m'][1], sc['top_z_m'] - 0.002])
        m, data = measure(cam, [sc_top, sc_top + [0.015, 0, 0], sc_top + [-0.015, 0, 0]])
        rec['locate_scale'] = data
        got = [x for x in m if x is not None]
        if not got:
            rec.update(success=False, reason='locate measured no point of the scale')
            return rec
        sm = np.mean(got, axis=0)
        place = [float(sm[0]), float(sm[1])]
        support_z = float(sm[2]) + 0.002
        rec['scale_measured'] = [round(float(v), 4) for v in sm]
    else:
        support_z = bottom_est            # the table where the mug stood, as measured from its rim
    place_z = support_z + (grip_z - bottom_est) + 0.008
    r, how = move(arm, {'x': place[0] - PAD, 'y': place[1], 'z': place_z + 0.06}, 8)
    rec['steps'].append(['carry ' + how, result_of(r, arm)])
    if r['first'].startswith('NOT'):
        rec['steps'].append(['carry refused', r['first'][:160]])
    t_carry = truth_of(r)['objects']['mug_red']
    rec['carried_cm'] = round((t_carry['bottom_m'][2] - TABLE_Z) * 100, 1)
    r, how = move(arm, {'z': place_z}, 3)
    rec['steps'].append(['lower ' + how, result_of(r, arm)])
    r = tool('set_gripper', arm=arm, open_fraction=1.0)
    rec['steps'].append(['open', result_of(r, arm)])
    r, how = move(arm, {'x': place[0] - PAD - 0.08}, 6)
    rec['steps'].append(['back off ' + how, result_of(r, arm)])
    r = tool('go_to_pose', arm=arm, name='ready')
    rec['steps'].append(['ready', result_of(r, arm)])
    tr = truth_of(r)
    m = tr['objects']['mug_red']
    sc = tr['objects']['scale']
    rec['final'] = {'mug_bottom_m': m['bottom_m'], 'mug_axis_xy': m['axis_xy'], 'tilt_deg': m['tilt_deg'],
                    'scale_bottom_m': sc['bottom_m'], 'scale_top_z_m': sc['top_z_m']}
    target = np.array(place)
    off = float(np.linalg.norm(np.array(m['axis_xy']) - target))
    rec['place_error_cm'] = round(off * 100, 2)
    if support == 'scale':
        on = abs(m['bottom_m'][2] - sc['top_z_m']) < 0.01 and \
            float(np.linalg.norm(np.array(m['axis_xy']) - np.array(sc['bottom_m'][:2]))) < 0.03
    else:
        on = abs(m['bottom_m'][2] - TABLE_Z) < 0.01 and off < 0.025
    rec['success'] = bool(rec['holding_verdict'] and rec['lifted_cm'] >= 5.0 and m['tilt_deg'] < 10 and on)
    rec['wall_s'] = round(time.time() - t0, 1)
    return rec


def press(cam, level, arm='left', poses=((5.0, 20.0), (10.0, 25.0), (15.0, 15.0))):
    """Closed fingertips onto the start button. The button sits at the edge of the left arm's workspace: a straight
    press is out of reach, so the fingers point a little up and to the left (pitch_up, yaw_left in deg, scanned
    2026-12-07). Approach with move_to to 5 cm before contact, then push in the gripper frame with move_grasp_point
    (the lab's final-approach advice), 6 cm and again 2 cm if the machine did not start, then pull back."""
    rec = {'trial': 'button', 'arm': arm, 'level_cm': level, 'steps': []}
    post('/reset', {})
    t0 = time.time()
    obs = tool('observe')
    tr = truth_of(obs)
    B = np.array(tr['start_button_face_m'])
    m, data = measure(cam, [B, B + [0, 0.004, 0], B + [0, -0.004, 0], B + [0, 0, 0.004]])
    rec['locate_button'] = data
    got = [x for x in m if x is not None]
    if not got:
        rec.update(success=False, reason='locate measured no point of the button')
        return rec
    Bm = got[0]
    rec['button_measured'] = [round(float(v), 4) for v in Bm]
    rec['button_error_cm'] = round(float(np.linalg.norm(Bm - B)) * 100, 2)
    tool('set_gripper', arm=arm, open_fraction=0.0)
    travel, ok = 0.0, False
    for pitch_up, yaw_left in poses:
        a, b = math.radians(pitch_up), math.radians(yaw_left)
        d = np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])
        st = state()
        R0 = hand_R(arm, st)
        rpy = rpy_between(R0, target_R(R0, d))
        pre = Bm - (TIP + 0.05) * d
        r = tool('move_to', **{arm: {'x': float(pre[0]), 'y': float(pre[1]), 'z': float(pre[2]), 'rpy_deg': rpy},
                               'speed_cm_s': 10})
        rec['steps'].append([f'in front ({pitch_up:g} up, {yaw_left:g} left)', result_of(r, arm)])
        if r['first'].startswith('NOT'):
            continue
        for dz in (-6.0, -2.0):
            r = tool('move_grasp_point', arm=arm, dz_cm=dz, frame='gripper')
            t = truth_of(r)
            # the largest travel during the push (truth, sampled every physics step), not the travel at its end
            travel = max(travel, t.get('button_travel_peak_mm', t.get('button_travel_mm')) or 0.0)
            rec['steps'].append([f'push {dz:g} cm', result_of(r, arm) if r['first'].startswith('{') else r['first'][:160]])
            if (t.get('brew') or {}).get('state') == 'brewing':
                ok = True
                break
        r = tool('move_grasp_point', arm=arm, dz_cm=8.0, frame='gripper')
        rec['steps'].append(['pull back', result_of(r, arm) if r['first'].startswith('{') else r['first'][:160]])
        if ok:
            rec['press_pose_deg'] = {'pitch_up': pitch_up, 'yaw_left': yaw_left}
            break
        tool('go_to_pose', arm=arm, name='ready')
        tool('set_gripper', arm=arm, open_fraction=0.0)
    tr = truth_of(r)
    rec['button_travel_max_seen_mm'] = travel
    rec['brew_after'] = tr.get('brew')
    rec['success'] = (tr.get('brew') or {}).get('state') == 'brewing'
    tool('go_to_pose', arm=arm, name='ready')
    rec['wall_s'] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--levels', default='0,2')
    ap.add_argument('--trials', default='pick,scale,button')
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cam = HeadCam()
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out_path = a.out or os.path.join(paths.DATA, f'real_reference_{stamp}.json')
    res = {'created': stamp, 'sim': SIM, 'lab_files_sha1': L.file_hashes(), 'trials': [], 'log': LOG}
    kinds = a.trials.split(',')
    positions = [('left', (0.40, 0.03), (0.40, 0.13)), ('left', (0.44, 0.10), (0.38, 0.18)),
                 ('right', (0.40, -0.06), (0.38, -0.16)), ('right', (0.45, -0.02), (0.40, -0.12))]
    for k, lev in enumerate(float(x) for x in a.levels.split(',')):
        info = post('/mode', {'mode': 'real', 'locate_error_cm': lev, 'seed': a.seed + k})
        res.setdefault('modes', []).append(info)
        if 'pick' in kinds:
            for arm, mug, place in positions:
                rec = pick_place(cam, arm, mug, place, lev)
                res['trials'].append(rec)
                print(json.dumps({k2: rec.get(k2) for k2 in ('trial', 'arm', 'level_cm', 'mug_xy_set', 'success',
                                                              'holding_verdict', 'lifted_cm', 'place_error_cm',
                                                              'mug_error_cm', 'reason', 'wall_s')}), flush=True)
        if 'scale' in kinds:
            for mug in ((0.40, -0.06), (0.42, -0.12)):
                rec = pick_place(cam, 'right', mug, None, lev, support='scale')
                res['trials'].append(rec)
                print(json.dumps({k2: rec.get(k2) for k2 in ('trial', 'level_cm', 'mug_xy_set', 'success', 'holding_verdict',
                                                              'lifted_cm', 'place_error_cm', 'reason', 'wall_s')}), flush=True)
        if 'button' in kinds:
            for n in range(3):
                rec = press(cam, lev)
                res['trials'].append(rec)
                print(json.dumps({k2: rec.get(k2) for k2 in ('trial', 'level_cm', 'success', 'button_error_cm', 'press_pose_deg',
                                                              'button_travel_max_seen_mm', 'reason', 'wall_s')}), flush=True)
    summary = {}
    for t in res['trials']:
        key = f"{t['trial']}@{t['level_cm']:g}cm"
        s = summary.setdefault(key, {'n': 0, 'success': 0})
        s['n'] += 1
        s['success'] += bool(t.get('success'))
    res['summary'] = summary
    with open(out_path, 'w') as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print('[reference] summary', json.dumps(summary), flush=True)
    print('[reference] wrote', out_path, flush=True)


if __name__ == '__main__':
    main()
