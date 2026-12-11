#!/usr/bin/env python3
"""Gripper constants of the general skills, measured by a routine that can be rerun on any OpenArm (phase 3).

    python calibrate_gripper.py geometry                    offline, from the lab's URDF and openarm_description meshes
    python calibrate_gripper.py grasp [--layout P03_move] [--n 3] [--out file.json]
                                                            simulation (sim_server.py on 8771) or, in principle, the
                                                            real robot through the same 12 tools

geometry: in a level side grasp (the hand orientation skill_pick uses, from target_R and the ready pose) it reports how
far the fingers and the gripper body reach below the grasp point, how far the fingertips reach beyond it, and how far
the fingertips swing out when the gripper opens, from the pinch_gripper collision meshes and the URDF joints.
skills_general.py uses BODY_BELOW_GP_M from here (3.2 cm).

grasp: picks one cup n times with the general skills, each time measuring where the cup sits in the hand after the
lift (its rim measured again by the head camera, skills_general._in_hand), and sets it back. The median offset along
the fingers is PAD, the cup axis beyond the grasp point in a side grasp (harness_real.PAD, 4.8 cm, came from the R4
grasp tests). Only the lab's tools are used; the truth only chooses which cup to pick.
"""
import json
import math
import os
import struct
import sys

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)
args = sys.argv[1:]
sys.argv = [sys.argv[0]]
import numpy as np  # noqa: E402

import paths  # noqa: E402
MESH_DIR = os.path.join(paths.OPENARM_DESCRIPTION_DIR, 'assets', 'end_effector', 'pinch_gripper', 'meshes', 'collision')


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


def load_stl(path):
    d = open(path, 'rb').read()
    if d[:5] == b'solid' and b'facet' in d[:300]:
        return np.array([list(map(float, ln.split()[1:4])) for ln in d.decode(errors='ignore').splitlines()
                         if ln.strip().startswith('vertex')])
    n = struct.unpack('<I', d[80:84])[0]
    out = []
    for i in range(n):
        v = struct.unpack('<12f', d[84 + i * 50:84 + i * 50 + 48])
        out += [v[3:6], v[6:9], v[9:12]]
    return np.array(out)


def geometry():
    import harness_real as HR
    import real_lab as L
    q_ready = [math.radians(v) for v in (-57.3, -8.6, 0.0, 74.5, 0.0, 22.9, 0.0)]
    _p, R0, _T = L.ROBOT.tcp('left', q_ready)
    R = HR.target_R(R0, HR.horizontal(0.0))                      # level side grasp, fingers along +x
    tcp_off = L.openarm_kin.TCP_OFFSET
    up = R.T @ np.array([0.0, 0.0, 1.0])                          # world up in the ee frame
    rep = {'ee_up_axis_in_level_grasp': up.round(3).tolist()}
    urdf = {j.name: j for j in L.ROBOT.joints}
    body = load_stl(os.path.join(MESH_DIR, 'ee_base_link.stl')) * np.array([1, -1, 1]) + np.array([0.0205, 0, 0])
    rel = body - tcp_off
    h = rel @ up
    along = rel @ (R.T @ np.array([1.0, 0.0, 0.0]))               # along the fingers (world +x here)
    rep['body_below_grasp_point_m'] = round(float(-h.min()), 4)
    rep['body_above_grasp_point_m'] = round(float(h.max()), 4)
    rep['body_from_m_behind_to_m_ahead'] = [round(float(-along.min()), 4), round(float(along.max()), 4)]
    fing = load_stl(os.path.join(MESH_DIR, 'finger_inner.stl'))
    j1 = urdf['openarm_left_finger_joint1']
    for frac in (0.0, 0.35, 0.55, 1.0):
        ang = frac * -0.75                                         # GRIPPER_ENDS: open -0.75, close 0.0
        T = L.ROBOT.fk({'left': q_ready + [ang]})
        ee = T['openarm_left_ee_base_link']
        fl = T['openarm_left_ee_link1']
        pts = (np.linalg.inv(ee) @ fl @ np.c_[fing, np.ones(len(fing))].T).T[:, :3] - tcp_off
        hh, aa = pts @ up, pts @ (R.T @ np.array([1.0, 0.0, 0.0]))
        side = pts @ (R.T @ np.array([0.0, 1.0, 0.0]))
        rep[f'finger_open_{frac}'] = {'below_m': round(float(-hh.min()), 4), 'tip_ahead_m': round(float(aa.max()), 4),
                                      'side_extent_m': round(float(np.abs(side).max()), 4)}
    rep['joint'] = {'finger_pivot_m': list(map(float, j1.xyz)), 'axis': list(map(float, j1.axis))}
    print(json.dumps(rep, indent=1))
    return rep


def grasp():
    import harness_real as HR
    import layout_gen as LG
    import regress_real as R
    lay_id = opt('--layout', 'P03_move')
    n = int(opt('--n', '3'))
    out_path = opt('--out', os.path.join(R.DATA, 'calibrate_gripper.json'))
    lay = {x['id']: x for x in LG.layout_set('practice')}[lay_id]
    R.setup(lay, None)
    sess = HR.HarnessSession({'skills': 'general'}, R.a.sim)
    sk = sess.skills
    cup = R.cup_of(lay)
    rows = []
    for k in range(n):
        o = R.post('/truth', {})['truth']['objects'][cup]
        ax, top = o['axis_xy'], o['top_z_m']
        ok, text, log, arm = sk.pick(None, axis_xyz=[ax[0], ax[1], top - 0.003])
        held = dict(sk.held.get(arm) or {})
        line = next((x for x in log if x.startswith('in the hand')), '')
        rows.append({'try': k + 1, 'picked': ok, 'arm': arm, 'offset_m': held.get('offset'),
                     'grip_above_bottom_m': held.get('grip_above_bottom'), 'log': line})
        print(rows[-1])
        if not ok:
            break
        sk.place(target_xyz=[ax[0], ax[1], 0.55], arm=arm)
    meas = [r['offset_m'] for r in rows if r['offset_m'] and 'measured again' in r['log']]
    res = {'layout': lay_id, 'cup': cup, 'tries': rows,
           'pad_m_median': round(float(np.median([m[0] for m in meas])), 4) if meas else None,
           'side_m_median': round(float(np.median([m[1] for m in meas])), 4) if meas else None,
           'pad_m_in_use': HR.PAD}
    with open(out_path, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'tries'}), '->', out_path)


if __name__ == '__main__':
    if args and args[0] == 'grasp':
        grasp()
    else:
        geometry()
