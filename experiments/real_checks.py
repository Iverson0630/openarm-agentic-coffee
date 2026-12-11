#!/usr/bin/env python3
"""Three checks of the scripted reference of 2026-12-07 (simulation only, no LLM). Writes data/real_checks_*.json.

    python experiments/real_checks.py        (sim_server.py must be running)

1. Button. What starts brewing in the real mode: three presses at locate error 2 cm, with the start button's largest
   travel during each push (truth, sampled every physics step) next to the machine state.
2. Grasp slip. The same grasp of mug_red (left arm, mug at 0.40, 0.03, error 0 cm), then a 5 cm lift either with
   move_to (the lab's planner, 6 cm/s) or with move_grasp_point (the lab's IK step, the joints at the speed cap), then
   10 s without motion. The mug's lift is compared with the hand's.
3. Reach. Lift and carry targets of the failed trials, sent again from the same grasp: the lab's planner and IK step
   answer with the same refusals (the sim mode is not involved, the code is the lab's).
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)
sys.argv = sys.argv[:1]
import numpy as np  # noqa: E402

import reference_real as R  # noqa: E402


def grasp_mug(arm='left', xy=(0.40, 0.03), level=0.0, seed=7):
    R.post('/mode', {'mode': 'real', 'locate_error_cm': level, 'seed': seed})
    R.post('/dev/set_pose', {'name': 'mug_red', 'x': xy[0], 'y': xy[1], 'yaw_deg': 180})
    tr = R.truth_of(R.tool('observe'))['objects']['mug_red']
    st = R.state()
    R0 = R.hand_R(arm, st)
    rpy = R.rpy_between(R0, R.target_R(R0, [1.0, 0.0, 0.0]))
    ax, ay = tr['axis_xy']
    gz = tr['top_z_m'] - 0.026
    R.tool('move_to', **{arm: {'x': ax - R.PAD - 0.08, 'y': ay, 'z': gz, 'rpy_deg': rpy, 'gripper': 1}, 'speed_cm_s': 10})
    R.tool('move_to', **{arm: {'x': ax - R.PAD}, 'speed_cm_s': 4})
    r = R.tool('set_gripper', arm=arm, open_fraction=0.0)
    return gz, R.result_of(r, arm), R.truth_of(r)


def mug_z(t):
    return t['objects']['mug_red']['bottom_m'][2]


def slip(method):
    gz, close, t0 = grasp_mug()
    hand0 = t0['left_grasp_point_m'][2]
    z0 = mug_z(t0)
    if method == 'move_to':
        r = R.tool('move_to', left={'z': gz + 0.05}, speed_cm_s=6)
        res = R.result_of(r, 'left')
    else:
        r = R.tool('move_grasp_point', arm='left', dz_cm=5.0)
        res = R.result_of(r, 'left')
    t1 = R.truth_of(r)
    probe = R.post('/dev/probe', {'steps': 1200})['probe']           # 10 s of simulated time, no motion
    t2 = R.truth_of(R.tool('get_robot_state'))
    out = {'method': method, 'close': close, 'lift_result': res, 'sim_s_of_lift_call': r.get('sim_time_s'),
           'hand_lift_cm': round((t1['left_grasp_point_m'][2] - hand0) * 100, 2),
           'mug_lift_cm': round((mug_z(t1) - z0) * 100, 2),
           'mug_lift_after_10s_cm': round((mug_z(t2) - z0) * 100, 2),
           'mug_z_every_2s': [round(p['mug_pos'][2], 4) for p in probe[::240]]}
    print(json.dumps(out), flush=True)
    return out


def reach():
    """The refused lift of pick_place trial 2 at 2 cm and of the scale trials, from a grasp at the same place."""
    out = []
    for arm, xy, lift_to in (('left', (0.44, 0.10), 0.10), ('right', (0.40, -0.06), 0.10), ('right', (0.42, -0.12), 0.10)):
        gz, close, t0 = grasp_mug(arm, xy)
        st = R.state()['arms'][arm]
        r1 = R.tool('move_to', **{arm: {'z': gz + lift_to}, 'speed_cm_s': 6})
        r2 = R.tool('move_grasp_point', arm=arm, dz_cm=7.5)
        r3 = R.tool('move_grasp_point', arm=arm, dz_cm=5.0)
        out.append({'arm': arm, 'mug_xy': xy, 'grasp_point_m': st['grasp_point_m'], 'joints_deg': st['joints_deg'],
                    'move_to_lift_10cm': r1['first'][:220], 'move_grasp_point_7_5cm': r2['first'][:220],
                    'move_grasp_point_5cm_after': R.result_of(r3, arm) if r3['first'].startswith('{') else r3['first'][:220]})
        print(json.dumps(out[-1])[:900], flush=True)
        R.tool('set_gripper', arm=arm, open_fraction=1.0)
        R.post('/reset', {})
    return out


def main():
    cam = R.HeadCam()
    res = {'created': time.strftime('%Y%m%d_%H%M%S')}
    R.post('/mode', {'mode': 'real', 'locate_error_cm': 2.0, 'seed': 20261208})
    res['button'] = []
    for _ in range(3):
        rec = R.press(cam, 2.0)
        keep = {k: rec.get(k) for k in ('success', 'button_error_cm', 'press_pose_deg', 'button_travel_max_seen_mm',
                                        'brew_after', 'steps')}
        res['button'].append(keep)
        print(json.dumps({k: keep[k] for k in ('success', 'button_error_cm', 'press_pose_deg',
                                                'button_travel_max_seen_mm')}), flush=True)
    res['slip'] = [slip('move_to'), slip('move_grasp_point')]
    res['reach'] = reach()
    res['log'] = R.LOG
    path = os.path.join(R.DATA, f"real_checks_{res['created']}.json")
    with open(path, 'w') as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print('[checks] wrote', path, flush=True)


if __name__ == '__main__':
    main()
