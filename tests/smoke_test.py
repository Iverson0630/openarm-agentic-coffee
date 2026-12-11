#!/usr/bin/env python3
"""Scripted coffee flow through the tool API, no language model (checks the skills). Standard library only.

    python3 smoke_test.py [--sim http://127.0.0.1:8771] [--cup mug_red] [--reset]

Prints every call with its result and the picture paths, and a JSON summary line at the end.
"""
import argparse
import json
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--sim', default='http://127.0.0.1:8771')
ap.add_argument('--cup', default='mug_red')
ap.add_argument('--reset', action='store_true')
ap.add_argument('--steps', default='all', help='comma list of step names to run, default all')
a = ap.parse_args()


def post(path, body):
    req = urllib.request.Request(a.sim + path, data=json.dumps(body).encode(), method='POST',
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


FLOW = [
    ('observe', 'observe', {}),
    ('pick', 'pick', {'object': a.cup}),
    ('to_spout', 'place', {'target': 'under_spout'}),
    ('press', 'press_button', {'name': 'start'}),
    ('brew', 'wait', {'seconds': 11}),
    ('pick_full', 'pick', {'object': a.cup}),
    ('serve', 'place', {'target': 'serving_spot'}),
    ('final', 'find_objects', {}),
]

if a.reset:
    print('reset:', post('/reset', {}).get('text'))
summary = []
want = None if a.steps == 'all' else set(a.steps.split(','))
for key, tool, args in FLOW:
    if want and key not in want:
        continue
    t0 = time.time()
    res = post('/tool', {'name': tool, 'args': args, 'tag': f'smoke_{int(t0)}_{key}'})
    dt = time.time() - t0
    print(f'===== {key}: {tool} {json.dumps(args)}  ok={res.get("ok")}  {dt:.1f} s')
    print(res.get('text'))
    print('pictures:', json.dumps(res.get('pictures')))
    summary.append({'step': key, 'tool': tool, 'ok': res.get('ok'), 'wall_s': round(dt, 1)})
print('[R9] SMOKE ' + json.dumps(summary))
