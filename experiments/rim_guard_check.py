#!/usr/bin/env python3
"""Noise of the rim guard's measurement, rim height above the table from one locate call (simulation only, needs
sim_server.py on 8771, web environment).

    python rim_guard_check.py [--layouts P1,P2,P3,P4,P5,P6] [--n 40] [--shift-cm 2.3] [--out file.json]

For each layout: switch to the real mode with the layout's seed and locate error (2 cm for P1-P6), stand the red mug,
project its rim pixels from the truth (as the scripted floor does) and the three table pixels of
harness_real.table_pixels, and call locate n times with all six points. Each call draws new per-point noise; the
session bias stays. Reported per layout: how often each table pixel was measured and how far it lay above the true
table, the mean and standard deviation of h = mean(rim z) - table_height(table z), and of the single-point difference
(rim front point - first measured table point). The guard's threshold and the false-refusal rate in the docs come from these.
"""
import json
import math
import os
import statistics
import sys

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)
args = sys.argv[1:]
sys.argv = [sys.argv[0]]                       # regress_real parses its own arguments at import
import numpy as np  # noqa: E402

import harness_real as HR  # noqa: E402
import regress_real as R  # noqa: E402


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


def main():
    want = opt('--layouts', 'P1,P2,P3,P4,P5,P6').split(',')
    n = int(opt('--n', '40'))
    shift = float(opt('--shift-cm', '0')) / 100.0       # rim pixels this far below the rim (2.3: the LLM run on P1)
    out_path = opt('--out', os.path.join(R.DATA, 'rim_guard_noise.json'))
    level, lays = R.load_layouts()
    lays = [x for x in lays if x['id'] in want]
    px = R.Pixels()
    sim = HR.SimClient(R.a.sim)
    report = []
    for lay in lays:
        R.setup(lay, level)
        t = R.post('/truth', {})['truth']
        m = t['objects']['mug_red']
        ax, top = np.array(m['axis_xy']), m['top_z_m'] - 0.003 - shift
        r = HR.CUPS['mug']['radius']
        v = ax / np.linalg.norm(ax)
        perp = np.array([-v[1], v[0]])
        rim = [px([*(ax + r * perp), top]), px([*(ax - r * perp), top]), px([*(ax - r * v), top])]
        tab = HR.table_pixels(rim)
        hs, singles, rim_err, tab_meas = [], [], [], [[] for _ in tab]
        npts = len(rim) + len(tab)
        for _ in range(n):
            js = HR.as_json(HR.first_text(sim.tool('locate', {'points': rim + tab}))) or {}
            pts = [p.get('xyz_m') for p in js.get('points', [])]
            pts += [None] * (npts - len(pts))
            rz = [p[2] for p in pts[:3] if p]
            tz = [p[2] if p else None for p in pts[3:]]
            for i, z in enumerate(tz):
                if z is not None:
                    tab_meas[i].append(z)
            table = HR.table_height(tz)
            if rz and table is not None:
                hs.append(float(np.mean(rz)) - table)
                rim_err.append(float(np.mean(rz)) - m['top_z_m'])
            first_tab = next((p for p in pts[3:] if p), None)
            if pts[2] and first_tab:
                singles.append(pts[2][2] - first_tab[2])
        true_h = m['top_z_m'] - t['table_z']
        bias = t.get('locate_bias_m') or [0, 0, 0]
        rec = {'layout': lay['id'], 'locate_error_cm': R.layout_level(lay, level), 'n': n,
               'shift_cm': round(shift * 100, 2), 'calls_with_table': len(hs),
               'refused_at_threshold': sum(1 for h in hs if h < HR.RIM_MIN_ABOVE_TABLE_M), 'rim_pixels': rim,
               'table_pixels': tab, 'true_rim_above_table_cm': round(true_h * 100, 2),
               'bias_z_cm': round(bias[2] * 100, 2),
               'table_points_measured': [len(z) for z in tab_meas],
               'table_points_above_true_table_cm': [round((statistics.mean(z) - bias[2] - t['table_z']) * 100, 2)
                                                    if z else None for z in tab_meas],
               'h_mean_cm': round(statistics.mean(hs) * 100, 2) if hs else None,
               'h_sd_cm': round(statistics.stdev(hs) * 100, 2) if len(hs) > 1 else None,
               'h_min_cm': round(min(hs) * 100, 2) if hs else None,
               'single_pair_sd_cm': round(statistics.stdev(singles) * 100, 2) if len(singles) > 1 else None,
               'rim_z_minus_true_top_cm_mean': round(statistics.mean(rim_err) * 100, 2) if rim_err else None}
        report.append(rec)
        print(json.dumps({k: rec[k] for k in ('layout', 'calls_with_table', 'refused_at_threshold',
                                              'true_rim_above_table_cm', 'h_mean_cm', 'h_sd_cm', 'h_min_cm',
                                              'single_pair_sd_cm', 'table_points_measured',
                                              'table_points_above_true_table_cm', 'bias_z_cm')}), flush=True)
    allh = [r for r in report if r['h_sd_cm'] is not None]
    pooled = math.sqrt(statistics.mean(r['h_sd_cm'] ** 2 for r in allh)) if allh else None
    summary = {'per_axis_sigma_cm_model': round(0.5 * 2.0 / math.sqrt(3) , 3),
               'single_pair_sd_cm_model': round(0.5 * 2.0 / math.sqrt(3) * math.sqrt(2), 3),
               'pooled_h_sd_cm': round(pooled, 3) if pooled else None,
               'mean_offset_cm': round(statistics.mean(r['h_mean_cm'] - r['true_rim_above_table_cm'] for r in allh), 2)
               if allh else None}
    with open(out_path, 'w') as f:
        json.dump({'layouts': report, 'summary': summary}, f, indent=1)
    print(json.dumps(summary))
    print('written', out_path)


if __name__ == '__main__':
    main()
