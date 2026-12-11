#!/usr/bin/env python3
"""Agent-like checks of skill_press, old (llm_pass_v1) against new (2026-12-08). Simulation only, needs sim_server.py
on 8771, web environment.

    python press_agent_tests.py [--out data/regress/press_agent_tests.json]

1. wrong_button: on B1-B4, the first press goes to the bar right of the start button, at the pixel the agent gave in
   llm_pass_v1 (B1 0.167, B3 0.19, B4 0.165; B2 gave the right pixel, 0.167 is used there). If that press does not
   start the machine, a second call uses the start button's pixel, as an agent that follows the reply would. Success =
   the machine brews, started by the finger, with no simulator failure.
2. replay: the agent's own calls of llm_pass_v1 B1, B2, B4 and C1 are replayed in order up to and including its first
   skill_press (those runs later had a simulator failure: the hand jammed into the machine), then the world runs 5 s.
   Counted: simulator failures, and whether the arm was left blocked.
Each case runs with the old skill (session.experiments press = v1) and with the new one. Pixels of the start button
come from the truth projection, as in the scripted floor (the agent has to find them itself).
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
import harness_real as HR  # noqa: E402
import regress_real as R  # noqa: E402

LLM_RUNS = {'B1': '20261208_113112_2b04', 'B2': '20261208_113217_2ece', 'B4': '20261208_113934_4c49',
            'C1': '20261208_114305_222a'}
WRONG = {'B1': [0.167, 0.15], 'B2': [0.167, 0.15], 'B3': [0.19, 0.15], 'B4': [0.165, 0.15]}


def failures():
    return (R.post('/truth', {}).get('truth') or {}).get('physics_failures') or 0


def brew():
    b = (R.post('/truth', {}).get('truth') or {}).get('brew') or {}
    return b.get('state'), b.get('pressed_by')


def session(lay, variant, tag):
    run_dir = os.path.join(R.DATA, 'regress', 'press_agent_tests', f'{tag}_{lay}_{variant}')
    os.makedirs(run_dir, exist_ok=True)
    s = HR.HarnessSession({'skills': 'compiled'}, R.a.sim, run_dir, tag_prefix=f'{tag}_{lay}_{variant}')
    if variant == 'old':
        s.experiments['press'] = 'v1'
    return s


def blocked_state():
    st = HR.as_json(HR.first_text(HR.SimClient(R.a.sim).tool('get_robot_state'))) or {}
    tr = ((st.get('arms') or {}).get('left') or {}).get('tracking') or {}
    return bool(tr.get('blocked')), tr.get('grasp_point_error_cm')


def main():
    out_path = args[args.index('--out') + 1] if '--out' in args else os.path.join(
        R.DATA, 'regress', 'press_agent_tests.json')
    level, lays = R.load_layouts()
    by = {x['id']: x for x in lays}
    px = R.Pixels()
    report = []
    variants = (args[args.index('--variants') + 1].split(',') if '--variants' in args else ['old', 'new'])
    for variant in variants:
        for lay_id in ('B1', 'B2', 'B3', 'B4'):          # 1. wrong button first
            lay = by[lay_id]
            R.setup(lay, level)
            f0 = failures()
            s = session(lay_id, variant, 'wrong')
            start_px = px(R.post('/truth', {})['truth']['start_button_face_m'])
            t0 = time.time()
            r1 = s.call('skill_press', {'point': WRONG[lay_id]}, 1)
            calls, sim_dt = [r1], r1.get('sim_dt') or 0.0
            if not r1.get('ok'):
                r2 = s.call('skill_press', {'point': start_px}, 2)
                calls.append(r2)
                sim_dt += r2.get('sim_dt') or 0.0
            R.post('/tool', {'name': 'wait', 'args': {'seconds': 5}, 'mode': 'real'})
            state, by_what = brew()
            rec = {'test': 'wrong_button', 'variant': variant, 'layout': lay_id, 'first_pixel': WRONG[lay_id],
                   'calls': len(calls), 'robot_s': round(sim_dt, 2), 'wall_s': round(time.time() - t0, 1),
                   'brew': state, 'pressed_by': by_what, 'physics_failures': failures() - f0,
                   'left_arm_blocked': blocked_state(),
                   'replies': [(c.get('text') or '').split('\n')[0][:160] for c in calls]}
            rec['success'] = state in ('brewing', 'done') and by_what == 'finger' and rec['physics_failures'] == 0
            report.append(rec)
            print(json.dumps({k: rec[k] for k in ('test', 'variant', 'layout', 'success', 'physics_failures', 'calls',
                                                  'robot_s', 'brew')} | {'replies': [x[:90] for x in rec['replies']]},
                             ensure_ascii=False), flush=True)
        for lay_id, run_id in LLM_RUNS.items():          # 2. replay of the runs that jammed
            lay = by[lay_id]
            R.setup(lay, level)
            f0 = failures()
            s = session(lay_id, variant, 'replay')
            rows = [json.loads(line) for line in open(os.path.join(R.DATA, 'regress', 'llm_pass_v1', 'runs',
                                                                   run_id, 'tool_calls.jsonl'))]
            replies, sim_dt = [], 0.0
            for i, c in enumerate(rows):
                r = s.call(c['name'], c.get('args') or {}, i + 1)
                sim_dt += r.get('sim_dt') or 0.0
                replies.append(f"{c['name']}: {(r.get('text') or '').splitlines()[0][:120] if r.get('text') else ''}")
                if c['name'] == 'skill_press':
                    break
            R.post('/tool', {'name': 'wait', 'args': {'seconds': 5}, 'mode': 'real'})
            state, by_what = brew()
            rec = {'test': 'replay', 'variant': variant, 'layout': lay_id, 'llm_run': run_id, 'calls': len(replies),
                   'robot_s': round(sim_dt, 2), 'brew': state, 'pressed_by': by_what,
                   'physics_failures': failures() - f0, 'left_arm_blocked': blocked_state(), 'replies': replies[-3:]}
            report.append(rec)
            print(json.dumps({k: rec[k] for k in ('test', 'variant', 'layout', 'physics_failures', 'left_arm_blocked',
                                                  'calls', 'robot_s', 'brew')} | {'last': rec['replies'][-1][:120]},
                             ensure_ascii=False), flush=True)
    with open(out_path, 'w') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print('written', out_path)


if __name__ == '__main__':
    main()
