#!/usr/bin/env python3
"""Live check of the general ledger predicates (phase 3, simulation only, needs sim_server.py on 8771).

    python ledger_general_check.py [--layout P03_move] [--out file.json]

Sets up one practice layout (layout_gen, locate error 0) and asks the measured predicates questions whose answers
are known from the ground truth: upright and within at the cup, within at a spot 5 cm away, upright at an empty spot,
on_support while the cup stands and while a hand holds it, and state_changed at the start button before and after a
press. The checks themselves use only the lab's tools (locate, look, get_robot_state); the truth here only chooses
where to ask and grades the answers. The left arm is sent to ready first, where it hides the left part of the table,
so the answers also exercise the arm-aside rule.
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)
args = sys.argv[1:]
sys.argv = [sys.argv[0]]
import numpy as np  # noqa: E402

import harness_real as HR  # noqa: E402
import layout_gen as LG  # noqa: E402
import regress_real as R  # noqa: E402


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


def main():
    lay_id = opt('--layout', 'P03_move')
    out_path = opt('--out', os.path.join(R.DATA, 'ledger_general_check.json'))
    lays = {x['id']: x for x in LG.layout_set('practice')}
    lay = lays[lay_id]
    R.setup(lay, None)
    sess = HR.HarnessSession({'skills': 'general', 'ledger': 'on', 'checker': 'sensor'}, R.a.sim)
    sk, ck = sess.skills, sess.checker
    t = R.post('/truth', {})['truth']
    cup = R.cup_of(lay)
    o = t['objects'][cup]
    ax, top = np.array(o['axis_xy']), float(o['top_z_m'])
    log = []
    sk.ensure_head(log)
    ck.baseline = sk.head_picture()
    sk.T('go_to_pose', arm='left', name='ready', look_after=False)
    sk.T('go_to_pose', arm='right', name='ready', look_after=False)
    rows = []

    def ask(name, kind, check, expect):
        t0 = time.time()
        ok, why = ck.run_general(sk, kind, check)
        rows.append({'case': name, 'kind': kind, 'expect': expect, 'answer': bool(ok), 'right': bool(ok) == expect,
                     'reason': why, 'wall_s': round(time.time() - t0, 2)})
        print(('PASS' if bool(ok) == expect else 'FAIL'), name, '->', ok, '|', why[:160])

    obj = [float(ax[0]), float(ax[1]), top - 0.003]
    ask('upright at the cup', 'upright', {'object_xyz_m': obj}, True)
    ask('within 2 cm of a spot 1 cm away', 'within', {'object_xyz_m': obj, 'target_xyz_m': [ax[0] + 0.01, ax[1], 0.55],
                                                       'r_cm': 2}, True)
    ask('within 2 cm of a spot 5 cm away', 'within', {'object_xyz_m': obj, 'target_xyz_m': [ax[0] - 0.05, ax[1], 0.55],
                                                       'r_cm': 2}, False)
    empty = [float(ax[0]) - 0.0, float(ax[1]) + (0.16 if ax[1] < 0 else -0.16), top - 0.003]
    near = [n for n, v in t['objects'].items() if v.get('axis_xy') and np.linalg.norm(np.array(v['axis_xy']) - empty[:2]) < 0.09]
    if not near:
        ask('upright at an empty spot', 'upright', {'object_xyz_m': empty}, False)
    ask('on a support, standing', 'on_support', {'object_xyz_m': obj}, True)
    B = t.get('start_button_face_m')
    px = R.Pixels()
    bpx = px(B)
    ask('machine state changed before any press', 'state_changed', {'point': bpx}, False)
    ok, text, _plog, _arm = sk.press(bpx)
    rows.append({'case': 'press for the next check', 'answer': ok, 'reason': text[:200]})
    ask('machine state changed after the press', 'state_changed', {'point': bpx}, True)
    r = HR.CUPS['mug']['radius']
    v = ax / np.linalg.norm(ax)
    perp = np.array([-v[1], v[0]])
    rim = [px([*(ax + r * perp), top - 0.003]), px([*(ax - r * perp), top - 0.003]), px([*(ax - r * v), top - 0.003])]
    ok, text, _plog, arm = sk.pick(rim)
    rows.append({'case': 'pick for the next check', 'answer': ok, 'reason': text[:200]})
    if ok:
        gp = sk.state()['arms'][arm]['grasp_point_m']
        held_obj = [gp[0] + HR.PAD * (ax[0] - gp[0]) / max(1e-6, np.hypot(ax[0] - gp[0], ax[1] - gp[1])),
                    gp[1] + HR.PAD * (ax[1] - gp[1]) / max(1e-6, np.hypot(ax[0] - gp[0], ax[1] - gp[1])), top + 0.057]
        ask('on a support while held', 'on_support', {'object_xyz_m': held_obj}, False)
    graded = [x for x in rows if 'expect' in x]
    summary = {'layout': lay_id, 'cup': cup, 'right': sum(x['right'] for x in graded), 'asked': len(graded), 'rows': rows,
               'date': time.strftime('%Y-%m-%d %H:%M')}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(f"[ledger_general_check] {summary['right']}/{summary['asked']} answers right -> {out_path}")


if __name__ == '__main__':
    main()
