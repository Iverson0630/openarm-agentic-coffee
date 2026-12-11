#!/usr/bin/env python3
"""One cheap plumbing run of the real-robot mode through the web page (simulation only). Standard library only.

    python3 plumbing_real.py --backend claude_code|api [--page http://127.0.0.1:8780] [--model claude-haiku-5-5]

Sets the page to the real mode (locate error 2 cm) and the backend, starts one short instruction (observe, locate,
a 2 cm move, stop), waits for the end and writes a summary to data/real_plumbing_<backend>_<stamp>.json:
the run's mode fields, the tools the agent called, whether the page got pictures and the hidden ground truth, the
cost. The API key is never printed or written (the settings reply carries only its masked form, which is dropped).
The Claude Code CLI keeps the web app's --max-budget-usd cap; the API run gets the page's per-run budget of 0.5 USD.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--page', default='http://127.0.0.1:8780')
ap.add_argument('--backend', required=True, choices=('claude_code', 'api'))
ap.add_argument('--model', default='claude-haiku-5-5')
ap.add_argument('--timeout-s', type=float, default=600)
ap.add_argument('--summarize', default=None, help='only write the summary of this existing run id (no new run)')
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import paths  # noqa: E402
DATA = paths.DATA
INSTRUCTION = ('这是一次连通性测试。先调用 observe，再用 locate 测一下红色马克杯杯口边缘上一个点的位置，'
               '然后用 move_grasp_point 把左手抓取点向上移动 2 cm，最后停下，用一两句话说你看到了什么。不要做别的。')


def call(method, path, body=None):
    req = urllib.request.Request(a.page + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def read_json(path, tries=10):
    for _ in range(tries):              # the web app may be rewriting run.json at this moment
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            time.sleep(0.5)
    return {}


def main():
    if a.summarize:
        return summarize(a.summarize, {'note': 'settings of the run are in its meta'}, 0.0)
    s = call('POST', '/api/settings', {'mode': 'real', 'locate_error_cm': '2', 'backend': a.backend, 'model': a.model,
                                       'effort': 'low', 'budget_usd': '0.5' if a.backend == 'api' else '', 'lang': 'zh'})
    settings = {k: s.get(k) for k in ('mode', 'locate_error_cm', 'backend', 'model', 'effort', 'budget_usd', 'sim_mode',
                                      'sim_mode_error')}
    print('settings', json.dumps(settings, ensure_ascii=False), flush=True)
    rid = call('POST', '/api/run', {'instruction': INSTRUCTION, 'model': a.model, 'effort': 'low', 'backend': a.backend,
                                    'lang': 'zh'})['id']
    t0 = time.time()
    while time.time() - t0 < a.timeout_s:
        if call('GET', f'/api/run/{rid}')['meta'].get('status') != 'running':
            break
        time.sleep(3)
    time.sleep(2)
    summarize(rid, settings, time.time() - t0)


def summarize(rid, settings, wall_s):
    run = call('GET', f'/api/run/{rid}')
    m, steps = run.get('meta', {}), run.get('steps', [])
    tools = [st for st in steps if st.get('kind') == 'tool']
    out = {'run_id': rid, 'settings': settings, 'wall_s': round(wall_s, 1),
           'meta': {k: m.get(k) for k in ('status', 'mode', 'locate_error_cm', 'locate_seed', 'stereo_right_eye', 'backend',
                                          'model', 'claude_model', 'effort', 'num_turns', 'cost_usd', 'cost_estimate_usd',
                                          'tokens', 'result_text', 'lab_sources_sha1', 'budget_usd')},
           'start_step': next((st.get('text') for st in steps if st.get('kind') == 'start'), None),
           'tools': [{'name': st.get('name'), 'args': st.get('args'), 'status': st.get('status'),
                      'pictures': sorted((st.get('pictures') or {}).keys()), 'truth_on_page': bool(st.get('truth')),
                      'reply_start': (st.get('result') or '')[:160]} for st in tools],
           'run_dir': os.path.join(DATA, 'runs', rid)}
    rec = read_json(os.path.join(out['run_dir'], 'run.json'))
    out['run_json_mode_fields'] = {k: (rec.get('meta') or {}).get(k) for k in ('mode', 'locate_error_cm', 'locate_seed')}
    backend = m.get('backend') or a.backend
    path = os.path.join(DATA, f"real_plumbing_{backend}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ('meta', 'start_step', 'tools')}, ensure_ascii=False)[:3000], flush=True)
    print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
