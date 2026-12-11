#!/usr/bin/env python3
"""Replay an LLM run's tool calls, in order and with the same arguments, through a chosen version of the harness on the
same layout (simulation only, sim on 8771). Used to check the hand-jam fix on llm_pass_p3b H12 and H14.

    python replay_agent.py --pass <llm pass folder> --layout H12_coffee --skills general [--out file.json]

The calls come from the run's stream.jsonl (the agent's tool_use blocks). The physics failures counted are the
simulator's own counter before and after; the replies of the press calls are kept.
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
import regress_real as R  # noqa: E402


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


def main():
    folder = opt('--pass', os.path.join(R.DATA, 'regress', 'llm_pass_p3b'))
    lay_id = opt('--layout', 'H12_coffee')
    skills = opt('--skills', 'general')
    out_path = opt('--out', os.path.join(R.DATA, f'replay_{lay_id}_{skills}.json'))
    lays = {l['id']: l for l in json.load(open(os.path.join(folder, 'layouts.json')))}
    run = next(json.loads(x) for x in open(os.path.join(folder, 'results.jsonl')) if json.loads(x)['layout'] == lay_id)
    calls = []
    for line in open(os.path.join(run['run_dir'], 'stream.jsonl')):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get('type') == 'assistant':
            for b in (ev.get('message') or {}).get('content') or []:
                if b.get('type') == 'tool_use':
                    calls.append((b['name'].split('__')[-1], b.get('input') or {}))
    lay = lays[lay_id]
    R.setup(lay, None)
    f0 = (R.post('/truth', {}).get('truth') or {}).get('physics_failures') or 0
    sess = HR.HarnessSession({'skills': skills, 'ledger': 'off', 'checker': 'sensor'}, R.a.sim)
    rows = []
    for i, (name, a) in enumerate(calls, 1):
        res = sess.call(name, a, i)
        f = (R.post('/truth', {}).get('truth') or {}).get('physics_failures') or 0
        rows.append({'n': i, 'tool': name, 'args': a, 'ok': res.get('ok'), 'text': (res.get('text') or '')[:600],
                     'physics_failures_so_far': f - f0})
        print(i, name, json.dumps(a)[:80], '->', (res.get('text') or '')[:120].replace('\n', ' | '), '| phys', f - f0,
              flush=True)
    f1 = (R.post('/truth', {}).get('truth') or {}).get('physics_failures') or 0
    rep = {'layout': lay_id, 'skills': skills, 'calls': len(calls), 'physics_failures': f1 - f0, 'rows': rows}
    with open(out_path, 'w') as f:
        json.dump(rep, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
