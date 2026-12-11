#!/usr/bin/env python3
"""Where do two scripted passes of the same layout part ways? (simulation only, no Isaac needed)

    python pass_diff.py data/regress/<pass A> data/regress/<pass B> [--out file.json]
    python pass_diff.py <folder>#1 <folder>#2        (two passes in one folder)

For every layout in both folders it walks the robot tool calls of the two runs in order (runs/<id>/inner_calls.jsonl)
and reports the first call whose name, arguments (rounded to 0.1 mm / 0.01 deg) or reply differ. Reply numbers are
compared as text, so "within 1.1 cm" against "within 0.4 cm" counts as a difference. The kind of the first difference
points at the noise source: a move or gripper reply that differs after identical commands is the physics (PhysX); a
locate reply that differs after identical calls would be the locate noise; a different call is the skill reacting to
an earlier difference.
"""
import argparse
import glob
import json
import os
import re


def _round(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, list):
        return [_round(v) for v in x]
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    return x


def _locate_reply(text):
    """Measured points or refusals of a locate reply. The stereo match_quality comes from the rendered pictures and
    changes in the third decimal between passes even when nothing else does, so it is left out here."""
    # the logged text is cut at 400 characters, so the points are read with a pattern rather than as JSON, and a
    # point cut off at the end is left out (same() compares only the points both logs have in full)
    found = re.findall(r'"xyz_m": (\[[^\]]*\])|"error": "([^"]{0,60})', text or '')
    return tuple(xyz or err for xyz, err in found)


def same(p, q):
    if p[:2] != q[:2]:
        return False
    if p[0] == 'locate':
        n = min(len(p[2]), len(q[2]))
        return p[2][:n] == q[2][:n]
    return p[2] == q[2]


def calls(run_dir):
    """The calls that act or measure: reads that change nothing (get_robot_state, read_scale, look) are skipped, so a
    run with ledger checks lines up with one without."""
    out = []
    try:
        with open(os.path.join(run_dir, 'inner_calls.jsonl')) as f:
            for line in f:
                r = json.loads(line)
                if r.get('name') in ('look', 'get_robot_state', 'read_scale'):
                    continue
                reply = _locate_reply(r.get('text')) if r.get('name') == 'locate' else (
                    r.get('result') or (r.get('text') or '')[:400])
                out.append((r.get('name'), json.dumps(_round(r.get('args')), sort_keys=True), reply))
    except OSError:
        pass
    return out


def runs(folder):
    """Runs of a folder by layout. 'folder#2' keeps only pass 2 of a folder that holds several passes."""
    folder, _, want = folder.partition('#')
    out = {}
    for line in open(os.path.join(folder, 'results.jsonl')):
        if line.strip():
            r = json.loads(line)
            if want and int(r.get('pass') or 1) != int(want):
                continue
            out.setdefault(r['layout'], []).append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    ra, rb = runs(args.a), runs(args.b)
    report = []
    for lay in sorted(set(ra) & set(rb), key=lambda x: (x[0] != 'P', x[0] != 'S', x[0] != 'B', x)):
        x, y = ra[lay][-1], rb[lay][-1]
        ca, cb = calls(x['run_dir']), calls(y['run_dir'])
        first = None
        for i, (p, q) in enumerate(zip(ca, cb)):
            if not same(p, q):
                kind = ('different call' if (p[0], p[1]) != (q[0], q[1]) else
                        'locate reply' if p[0] == 'locate' else 'robot reply')
                first = {'index': i + 1, 'kind': kind,
                         'a': {'name': p[0], 'args': p[1][:160], 'reply': str(p[2])[:200]},
                         'b': {'name': q[0], 'args': q[1][:160], 'reply': str(q[2])[:200]}}
                break
        if first is None and len(ca) != len(cb):
            first = {'index': min(len(ca), len(cb)) + 1, 'kind': 'one run has more calls'}
        first_locate_same = next((same(p, q) for p, q in zip(ca, cb) if p[0] == q[0] == 'locate'), None)
        report.append({'layout': lay, 'clean_a': x.get('clean_success'), 'clean_b': y.get('clean_success'),
                       'raw_a': x.get('success'), 'raw_b': y.get('success'),
                       'robot_s_a': x['split']['robot_s'], 'robot_s_b': y['split']['robot_s'],
                       'calls_a': len(ca), 'calls_b': len(cb), 'identical': first is None, 'first_difference': first,
                       'first_locate_identical': first_locate_same})
    for r in report:
        f = r['first_difference']
        print(f"{r['layout']}: clean {r['clean_a']}/{r['clean_b']} raw {r['raw_a']}/{r['raw_b']} calls "
              f"{r['calls_a']}/{r['calls_b']} " + ('identical' if f is None else
                                                  f"first difference at call {f['index']} ({f['kind']}): "
                                                  f"{(f.get('a') or {}).get('name')} | "
                                                  f"{(f.get('a') or {}).get('reply', '')[:70]} || "
                                                  f"{(f.get('b') or {}).get('reply', '')[:70]}"))
    if args.out:
        with open(args.out, 'w') as fh:
            json.dump(report, fh, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
