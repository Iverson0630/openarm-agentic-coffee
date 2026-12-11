#!/usr/bin/env python3
"""Tables for the phase-3 evaluation (simulation only, no simulator needed).

    python eval_report.py <folder> [<folder> ...] [--out report.json]

Each folder is one invocation of regress_real.py (results.jsonl, layouts.json, runs/*/inner_calls.jsonl). Prints, per
folder: clean and raw successes, per task type, starts that were not clean, physics failures, the median robot time
of the clean runs, and the locate calls per run (the measurements the general skills make; each one costs about
0.1 to 0.3 s on the real GUI, which the simulated robot time does not include). Then, per layout, the outcome in
every folder side by side, as 0/2, 1/2 or 2/2 per configuration.
"""
import collections
import json
import math
import os
import re
import statistics
import sys


GRID = {(round(0.04 + 0.92 * i / 17, 4), round(0.06 + 0.9 * j / 11, 4)) for i in range(18) for j in range(12)}
LOCATE_S = (0.1, 0.2, 0.3)      # seconds per locate call on the real GUI: an estimate, not measured; the simulated
                                # robot time leaves locate out entirely


def load(folder):
    rows = [json.loads(line) for line in open(os.path.join(folder, 'results.jsonl'))]
    for r in rows:
        n, aside, calib, park = 0, 0.0, 0, 0.0
        p = os.path.join(r.get('run_dir') or '', 'inner_calls.jsonl')
        if os.path.exists(p):
            for line in open(p):
                c = json.loads(line)
                if c.get('name') == 'locate':
                    n += 1
                    pts = (c.get('args') or {}).get('points') or []
                    if pts and all((round(float(q[0]), 4), round(float(q[1]), 4)) in GRID for q in pts):
                        calib += 1                       # the head projection fit (27 calls per session)
                elif (c.get('name') == 'execute_trajectory' and (c.get('args') or {}).get('speed_cm_s') in (12, 5)
                      and len((c.get('args') or {}).get('waypoints') or []) == 1):
                    aside += float(c.get('sim_t_end') or 0) - float(c.get('sim_t_start') or 0)   # an arm moved aside
                elif (c.get('name') in ('execute_trajectory', 'move_to')
                      and (c.get('args') or {}).get('speed_cm_s') in (11, 15)):
                    park += float(c.get('sim_t_end') or 0) - float(c.get('sim_t_start') or 0)    # parked for the agent
        r['_locates'] = n
        r['_locates_calib'] = calib
        r['_aside_s'] = round(aside, 2)
        r['_park_s'] = round(park, 2)
        comp = r['split']['robot_s'] + r['split'].get('model_s', 0) + r['split'].get('checker_s', 0)
        r['_t'] = round(comp, 2)
        r['_t_est'] = [round(comp + n * k, 1) for k in LOCATE_S]             # with locate time, estimate
        r['_t_est_cached'] = [round(comp + (n - calib) * k, 1) for k in LOCATE_S]   # projection fitted once
        # the last place reply that names where the cup is, against where the cup really ended (the user's complaint
        # of 2026-12-08: a place reply gave the plan, 3 cm from where the mug stood)
        r['_place_err_cm'] = None
        tc = os.path.join(r.get('run_dir') or '', 'tool_calls.jsonl')
        cup = r.get('cup') or 'mug_red'
        end = (((r.get('truth_end_full') or {}).get('objects') or {}).get(cup) or {}).get('axis_xy')
        if os.path.exists(tc) and end:
            last = None                      # the last place reply of the run; it counts only if it names a position
            for line in open(tc):
                t = json.loads(line).get('text') or ''
                if t.startswith(('placed', 'NOT DONE: placement missed', 'NOT DONE: after letting go',
                                 'NOT DONE: the cup was lost on the way')):
                    m = re.search(r'(?:its axis|stands (?:upright|TILTED)) at \[([-0-9.]+), ([-0-9.]+)\]', t)
                    last = (float(m.group(1)), float(m.group(2))) if m else None
            if last:
                r['_place_err_cm'] = round(100 * math.dist(last, end[:2]), 1)
    return rows


def summary(rows):
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = r.get('task') or r['layout'].split('_')[-1]
        by[k][0] += 1
        by[k][1] += bool(r.get('clean_success'))
        by[k][2] += bool(r.get('success'))
    clean_t = [r['split']['robot_s'] + r['split'].get('model_s', 0) for r in rows if r.get('clean_success')]
    return {'runs': len(rows), 'clean': sum(bool(r.get('clean_success')) for r in rows),
            'raw': sum(bool(r.get('success')) for r in rows),
            'dirty_starts': sum(not r.get('start_clean', True) for r in rows),
            'physics_failures': sum(bool(r.get('physics_failure_in_run')) for r in rows),
            'by_task': {k: {'runs': v[0], 'clean': v[1], 'raw': v[2]} for k, v in sorted(by.items())},
            'median_clean_time_s': round(statistics.median(clean_t), 2) if clean_t else None,
            'median_locates': statistics.median([r['_locates'] for r in rows]) if rows else None,
            'place_reports': sum(r['_place_err_cm'] is not None for r in rows),
            'place_reports_off_over_2cm': sum((r['_place_err_cm'] or 0) > 2.0 for r in rows),
            'place_report_err_cm_median': (round(statistics.median([r['_place_err_cm'] for r in rows
                                                                    if r['_place_err_cm'] is not None]), 2)
                                           if any(r['_place_err_cm'] is not None for r in rows) else None),
            'median_locates_calib': statistics.median([r['_locates_calib'] for r in rows]) if rows else None,
            'locates_per_run': {r['layout']: r['_locates'] for r in rows},
            'median_clean_time_with_locate_est_s': ([round(statistics.median([r['_t_est'][i] for r in rows
                                                     if r.get('clean_success')]), 1) for i in range(3)]
                                                    if any(r.get('clean_success') for r in rows) else None),
            'median_clean_time_cached_projection_est_s': ([round(statistics.median([r['_t_est_cached'][i] for r in rows
                                                            if r.get('clean_success')]), 1) for i in range(3)]
                                                          if any(r.get('clean_success') for r in rows) else None),
            'arm_aside_s_total': round(sum(r['_aside_s'] for r in rows), 2),
            'runs_with_arm_aside': sum(r['_aside_s'] > 0 for r in rows),
            'park_s_total': round(sum(r['_park_s'] for r in rows), 2),
            'runs_with_parking': sum(r['_park_s'] > 0 for r in rows)}


def keep_3b(base_dirs, cand_dirs):
    """Keep rule of phase 3b (coordinator, 2026-12-08): the candidate's clean successes are at least the baseline's
    minus 1; no layout clean in both rises by more than 0.5 s; the median completion over the layouts clean in both
    falls, in the simulated time and in the estimate with locate at 0.2 s a call. Per layout the median over the
    invocations is used."""
    def per(dirs):
        rows = [r for d in dirs for r in load(d)]
        out = collections.defaultdict(list)
        for r in rows:
            out[r['layout']].append(r)
        return rows, out
    brows, b = per(base_dirs)
    crows, c = per(cand_dirs)
    nb, nc = sum(bool(r.get('clean_success')) for r in brows), sum(bool(r.get('clean_success')) for r in crows)
    both = [k for k in sorted(set(b) & set(c)) if any(r.get('clean_success') for r in b[k])
            and any(r.get('clean_success') for r in c[k])]
    med = lambda rs, key: statistics.median([(r[key] if key == '_t' else r[key][1]) for r in rs if r.get('clean_success')])
    rises = {k: round(med(c[k], '_t') - med(b[k], '_t'), 2) for k in both}
    rises_est = {k: round(med(c[k], '_t_est') - med(b[k], '_t_est'), 2) for k in both}
    mb = statistics.median([med(b[k], '_t') for k in both]) if both else None
    mc = statistics.median([med(c[k], '_t') for k in both]) if both else None
    mbe = statistics.median([med(b[k], '_t_est') for k in both]) if both else None
    mce = statistics.median([med(c[k], '_t_est') for k in both]) if both else None
    res = {'baseline': base_dirs, 'candidate': cand_dirs, 'clean_baseline': f'{nb}/{len(brows)}',
           'clean_candidate': f'{nc}/{len(crows)}', 'clean_ok': nc >= nb - 1,
           'layouts_clean_in_both': both, 'time_change_s': rises, 'largest_rise_s': max(rises.values()) if rises else None,
           'times_ok': (not rises) or max(rises.values()) <= 0.5,
           'time_change_with_locate_est_s': rises_est,
           'median_both_s': [mb, mc], 'median_both_with_locate_est_s': [mbe, mce],
           'median_falls': bool(both) and mc < mb and mce < mbe}
    res['keep'] = bool(res['clean_ok'] and res['times_ok'] and res['median_falls'])
    return res


def main():
    args = sys.argv[1:]
    if args and args[0] == '--keep3b':
        i = args.index('--against')
        res = keep_3b(args[1:i], args[i + 1:i + 1 + (len(args) - i - 1)])
        print(json.dumps(res, indent=1))
        return
    out = None
    if '--out' in args:
        i = args.index('--out')
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    data = {os.path.basename(f.rstrip('/')): load(f) for f in args}
    report = {'folders': {k: summary(v) for k, v in data.items()}, 'layouts': {}}
    for k, s in report['folders'].items():
        print(f"{k}: clean {s['clean']}/{s['runs']}, raw {s['raw']}/{s['runs']}, dirty starts {s['dirty_starts']}, "
              f"physics failures {s['physics_failures']}, median clean time {s['median_clean_time_s']} s, "
              f"median locate calls {s['median_locates']}, arm moved aside in {s['runs_with_arm_aside']} runs "
              f"({s['arm_aside_s_total']} s robot time in all), parked for the agent in {s['runs_with_parking']} runs "
              f"({s['park_s_total']} s)")
        print('   ', ', '.join(f"{t} {v['clean']}/{v['runs']}" for t, v in s['by_task'].items()))
        print(f"    place replies naming a position: {s['place_reports']}, more than 2 cm from where the cup ended: "
              f"{s['place_reports_off_over_2cm']}, median error {s['place_report_err_cm_median']} cm")
        print(f"    ESTIMATE with locate at 0.1 / 0.2 / 0.3 s a call: median clean time "
              f"{s['median_clean_time_with_locate_est_s']} s; head projection fitted once per camera session "
              f"(median {s['median_locates_calib']} of {s['median_locates']} calls fewer): "
              f"{s['median_clean_time_cached_projection_est_s']} s")
    lays = sorted({r['layout'] for v in data.values() for r in v})
    for lay in lays:
        row = {}
        for k, v in data.items():
            r = next((x for x in v if x['layout'] == lay), None)
            row[k] = None if r is None else {'clean': bool(r.get('clean_success')), 'raw': bool(r.get('success')),
                                             'time_s': round(r['split']['robot_s'] + r['split'].get('model_s', 0), 2),
                                             'locates': r['_locates'], 'locates_calib': r['_locates_calib'],
                                             'park_s': r['_park_s'],
                                             'time_with_locate_est_s': r['_t_est'],
                                             'time_cached_projection_est_s': r['_t_est_cached'],
                                             'disturbed': [d['name'] for d in r.get('disturbed') or []],
                                             'start_clean': r.get('start_clean', True)}
        report['layouts'][lay] = row
        print(lay, ' '.join(f"{k[-12:]}:{'C' if x and x['clean'] else ('r' if x and x['raw'] else '-')}"
                            f"({x['time_s'] if x else '-'}s,{x['locates'] if x else '-'}loc,"
                            f"est {x['time_with_locate_est_s'][1] if x else '-'}s)"
                            for k, x in row.items()))
    if out:
        with open(out, 'w') as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
        print('->', out)


if __name__ == '__main__':
    main()
