#!/usr/bin/env python3
"""The H14 hand-jam situation of llm_pass_p3b, rebuilt directly (simulation only, sim on 8771).

    python replay_h14_pose.py --skills general_p3b|general [--out file.json]

In H14 the left hand ended beside the drip tray after a failed re-pick (recorded joints below, from the run's
inner_calls.jsonl), and the agent then called skill_press at [0.10, 0.15]. The 3b press first moved to the ready pose
with go_to_pose (a joint move), which stopped 14.6 cm short against the machine, went on to its approach move and the
simulation broke (zero-norm quaternions). Here the layout is set up, the left arm is brought to those joints with
move_joints in steps of at most 29 deg (wrist first), and the same press call is made. Counted: the simulator's
physics failures and how the press ended.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)
args = sys.argv[1:]
sys.argv = [sys.argv[0]]
import harness_real as HR  # noqa: E402
import layout_gen as LG  # noqa: E402
import regress_real as R  # noqa: E402

H14_LEFT_JOINTS = {'joint1': -57.6, 'joint2': -41.5, 'joint3': -0.1, 'joint4': 20.6, 'joint5': -22.3, 'joint6': 7.1,
                   'joint7': -59.1}
ORDER = ('joint7', 'joint5', 'joint6', 'joint3', 'joint2', 'joint4', 'joint1')


def main():
    skills = args[args.index('--skills') + 1] if '--skills' in args else 'general'
    out_path = args[args.index('--out') + 1] if '--out' in args else os.path.join(R.DATA,
                                                                                  f'replay_H14_pose_{skills}.json')
    lay = {x['id']: x for x in LG.layout_set('heldout', 79369807)}['H14_serve']
    R.setup(lay, None)
    f0 = (R.post('/truth', {}).get('truth') or {}).get('physics_failures') or 0
    sess = HR.HarnessSession({'skills': skills, 'ledger': 'off', 'checker': 'sensor'}, R.a.sim)
    sk = sess.skills
    sess._parked_start = True                      # the situation starts mid-run: no start parking here
    steps = []
    for j in ORDER:
        while True:
            cur = sk.state()['arms']['left']['goal_deg'][j]
            d = H14_LEFT_JOINTS[j] - cur
            if abs(d) < 0.3:
                break
            d = max(-29.0, min(29.0, d))
            _r, txt, js = sk.T('move_joints', arm='left', joints_deg={j: round(d, 2)}, relative=True, look_after=False)
            steps.append(f'{j} {d:+.1f}: {(sk.result(js, "left") or txt)[:70]}')
    st = sk.state()['arms']['left']
    res = sess.call('skill_press', {'point': [0.1, 0.15], 'max_presses': 1}, 1)
    f1 = (R.post('/truth', {}).get('truth') or {}).get('physics_failures') or 0
    rep = {'skills': skills, 'setup_steps': steps, 'hand_before_press': st['grasp_point_m'],
           'joints_before_press': st['joints_deg'], 'press_reply': (res.get('text') or '')[:1500],
           'physics_failures': f1 - f0}
    with open(out_path, 'w') as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: (v if k != 'press_reply' else v[:600]) for k, v in rep.items() if k != 'setup_steps'}))


if __name__ == '__main__':
    main()
