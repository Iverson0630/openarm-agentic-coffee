#!/usr/bin/env python3
"""Per-layout report of an LLM regression pass, next to the scripted floor (no simulator needed).

    python llm_pass_report.py data/regress/<llm pass> --floor <floor folder>[,<floor folder 2>] [--out f.json]

For every run: clean and raw result, completion time and its split (model, robot, checker), the agent's responses
(message_start events of the stream) and tool calls (its own calls; the robot calls inside skills separately), cost,
status, the sequence of tools with failures marked, and the last text of the agent. The floor columns give the same
layout's clean count and median clean completion over the floor's runs.
"""
import argparse
import json
import os
import statistics


def stream_info(run_dir):
    responses, last_text = 0, ''
    try:
        with open(os.path.join(run_dir, 'stream.jsonl')) as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get('type') == 'stream_event' and (ev.get('event') or {}).get('type') == 'message_start':
                    responses += 1
                elif ev.get('type') == 'assistant':
                    for b in (ev.get('message') or {}).get('content') or []:
                        if b.get('type') == 'text' and b.get('text', '').strip():
                            last_text = b['text'].strip()
                elif ev.get('type') == 'result' and ev.get('result'):
                    last_text = str(ev['result']).strip() or last_text
    except OSError:
        pass
    return responses, last_text


def tool_seq(run_dir):
    calls, inner = [], 0
    try:
        with open(os.path.join(run_dir, 'tool_calls.jsonl')) as f:
            for line in f:
                r = json.loads(line)
                txt = (r.get('text') or '')
                bad = (not r.get('ok')) or txt.startswith(('NOT DONE', 'NOT AVAILABLE', 'INVALID_JSON'))
                calls.append(r['name'] + ('(x)' if bad else ''))
    except OSError:
        pass
    try:
        with open(os.path.join(run_dir, 'inner_calls.jsonl')) as f:
            inner = sum(1 for _ in f)
    except OSError:
        pass
    return calls, inner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--floor', default='')
    ap.add_argument('--out', default=None)
    ap.add_argument('--previous', default=None, help='an earlier LLM pass folder, shown layout by layout beside this one')
    a = ap.parse_args()
    floor = {}
    for d in [x for x in a.floor.split(',') if x]:
        for line in open(os.path.join(d, 'results.jsonl')):
            if line.strip():
                r = json.loads(line)
                floor.setdefault(r['layout'], []).append(r)
    prev = {}
    if a.previous:
        for line in open(os.path.join(a.previous, 'results.jsonl')):
            if line.strip():
                r = json.loads(line)
                resp, _last = stream_info(r['run_dir'])
                prev[r['layout']] = {'clean': r.get('clean_success'), 'raw': r['success'],
                                     'completion_s': r['split']['completion_s'], 'model_s': r['split']['model_s'],
                                     'robot_s': r['split']['robot_s'], 'checker_s': r['split'].get('checker_s', 0.0),
                                     'responses': resp, 'cost_usd': r['cost_usd'],
                                     'physics_failure_in_run': r.get('physics_failure_in_run')}
    rows = []
    for line in open(os.path.join(a.folder, 'results.jsonl')):
        if not line.strip():
            continue
        r = json.loads(line)
        resp, last = stream_info(r['run_dir'])
        seq, inner = tool_seq(r['run_dir'])
        f = floor.get(r['layout'], [])
        rows.append({'layout': r['layout'], 'task': r['task'], 'clean': r.get('clean_success'), 'raw': r['success'],
                     'completion_counted_s': r['completion_s'], 'completion_s': r['split']['completion_s'],
                     'model_s': r['split']['model_s'], 'robot_s': r['split']['robot_s'],
                     'checker_s': r['split'].get('checker_s', 0.0), 'wall_s': r['split'].get('total_wall_s'),
                     'responses': resp, 'tool_calls': len(seq), 'robot_calls_inside': inner,
                     'cost_usd': r['cost_usd'], 'status': r.get('status'), 'disturbed': [d['name'] for d in
                                                                                       r.get('disturbed') or []],
                     'tools': seq, 'last_text': last[:400], 'run_dir': r['run_dir'],
                     'floor_clean': f"{sum(bool(x.get('clean_success')) for x in f)}/{len(f)}" if f else None,
                     'floor_median_clean_s': round(statistics.median(x['clean_completion_s'] for x in f), 2) if f else None,
                     'physics_failure_in_run': r.get('physics_failure_in_run'), 'previous': prev.get(r['layout'])})
    for x in rows:
        print(f"{x['layout']}: clean {x['clean']} raw {x['raw']} | {x['completion_s']} s (model {x['model_s']}, robot "
              f"{x['robot_s']}, checker {x['checker_s']}) | {x['responses']} responses, {x['tool_calls']} calls "
              f"({x['robot_calls_inside']} robot calls inside) | ${x['cost_usd']:.3f} | floor {x['floor_clean']} "
              f"{x['floor_median_clean_s']} s | {' '.join(x['tools'])}")
        if x['previous']:
            q = x['previous']
            print(f"    before: clean {q['clean']} raw {q['raw']} | {q['completion_s']} s (model {q['model_s']}, robot "
                  f"{q['robot_s']}) | {q['responses']} responses | ${q['cost_usd']:.3f}"
                  + (' | simulator failure' if q['physics_failure_in_run'] else ''))
    tot = {'runs': len(rows), 'clean': sum(bool(x['clean']) for x in rows), 'raw': sum(bool(x['raw']) for x in rows),
           'cost_usd': round(sum(x['cost_usd'] for x in rows), 4),
           'median_clean_completion_s': round(statistics.median(
               x['completion_s'] if x['clean'] else x['completion_counted_s'] for x in rows), 2) if rows else None,
           'median_model_s': round(statistics.median(x['model_s'] for x in rows), 2) if rows else None,
           'median_robot_s': round(statistics.median(x['robot_s'] for x in rows), 2) if rows else None,
           'responses_total': sum(x['responses'] for x in rows), 'tool_calls_total': sum(x['tool_calls'] for x in rows)}
    print(json.dumps(tot))
    if a.out:
        with open(a.out, 'w') as fh:
            json.dump({'totals': tot, 'runs': rows}, fh, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
