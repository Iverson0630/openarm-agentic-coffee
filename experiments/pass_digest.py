#!/usr/bin/env python3
"""Per-layout digest of an LLM pass for the written report (no simulator): result, time split (model, robot, the part
of robot time spent parking the arms), responses, tool calls, zoom calls, cost, floor result on the same layout, the
failing tool replies and the agent's last text.

    python pass_digest.py <pass folder> [--floor-key <eval_report folder key prefix>]
"""
import json
import os
import sys


def main():
    folder = sys.argv[1]
    rep = json.load(open(os.path.join(folder, 'report.json')))
    runs = rep['runs'] if isinstance(rep, dict) else rep
    ev = json.load(open(os.path.join(folder, 'eval_report.json')))['layouts']
    me = os.path.basename(folder.rstrip('/'))
    tot = {'usd': 0.0, 'resp': 0, 'zoom': 0}
    for r in runs:
        row = ev.get(r['layout']) or {}
        mine = row.get(me) or {}
        floors = {k: v for k, v in row.items() if k != me and v}
        zoom = sum(1 for t in r['tools'] if str(t).startswith('zoom'))
        tot['usd'] += r['cost_usd'] or 0
        tot['resp'] += r['responses'] or 0
        tot['zoom'] += zoom
        res = 'clean' if r['clean'] else ('raw' if r['raw'] else 'FAIL')
        fl = ', '.join(f"{k[-1]}:{'C' if v['clean'] else ('r' if v['raw'] else '-')}{v['time_s']}s" for k, v in floors.items())
        print(f"{r['layout']} {res} | model {r['model_s']} robot {r['robot_s']} park {mine.get('park_s')} | resp {r['responses']} "
              f"tools {r['tool_calls']} zoom {zoom} | ${r['cost_usd']:.3f} | {r['status']} | floor {fl} | "
              f"dist {r['disturbed']} phys {r.get('physics_failure_in_run')}")
        print('    tools:', ' '.join(map(str, r['tools']))[:260])
        if not r['clean']:
            run_dir = r['run_dir'] if os.path.isabs(r['run_dir']) else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(folder)))), r['run_dir'])
            try:
                for x in open(os.path.join(r['run_dir'], 'tool_calls.jsonl')):
                    c = json.loads(x)
                    if not c.get('ok'):
                        print('    x', (c.get('text') or '').split('\n')[0][:200])
            except OSError:
                pass
            print('    last:', (r.get('last_text') or '').replace('\n', ' ')[:420])
    print('TOTAL', {k: round(v, 3) for k, v in tot.items()}, 'runs', len(runs))


if __name__ == '__main__':
    main()
