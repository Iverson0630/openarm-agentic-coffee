#!/usr/bin/env python3
"""Truth-scored check of the agent's first head picture, before and after parking (simulation only, sim on 8771).

    python perception_check.py --set heldout --seed N [--layouts H08,H09] [--out file.json] [--pictures DIR]

For each layout: set it up, then score the task's targets in the head picture with the ground truth: a target is
visible when its true point projects inside the left-eye picture and no arm link (URDF, 6 cm radius) lies within the
line of sight from the true camera centre (the last 2 cm excluded). Then the newest general skills park the arms as
before an agent's first look (HarnessSession with skills=general, first call), and the targets are scored again.
Targets: the cup's rim centre (all tasks but press), the move target, the scale top, the start button, the drip tray,
the coaster. The truth only scores; the parking itself uses the lab's tools.
"""
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)
args = sys.argv[1:]
sys.argv = [sys.argv[0]]
import numpy as np  # noqa: E402

import harness_real as HR  # noqa: E402
import layout_gen as LG  # noqa: E402
import regress_real as R  # noqa: E402
import skills_general as G  # noqa: E402


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


def targets(lay, t):
    task, cup = lay['task'], R.cup_of(lay)
    o = t['objects'][cup]
    out = {}
    if task != 'press':
        out['cup'] = [o['axis_xy'][0], o['axis_xy'][1], o['top_z_m'] - 0.003]
    if task == 'move':
        s = lay.get('_start_axis') or o['axis_xy']
        out['move_target'] = [s[0] + lay['offset_m'][0], s[1] + lay['offset_m'][1], t.get('table_z', 0.55) + 0.01]
    if task == 'scale':
        out['scale'] = [*t['scale_center_xy'], t['scale_top_z']]
    if task in ('press', 'coffee', 'serve'):
        out['start_button'] = list(t['start_button_face_m'])
    if task in ('coffee', 'serve'):
        out['drip_tray'] = [*t['spout_xy'], t['tray_z']]
    if task == 'serve':
        out['coaster'] = [t['coaster'][0], t['coaster'][1], t.get('table_z', 0.55) + 0.005]
    return out


def visible(sk, px, X, st):
    uv = px(X)
    if not (0.0 <= uv[0] <= 1.0 and 0.0 <= uv[1] <= 1.0):
        return False, 'outside the picture'
    C = np.asarray(px.p, float)
    for arm in ('left', 'right'):
        S = G.polyline_samples(sk.arm_points(arm, sk.arm_q(st, arm)))
        v = np.asarray(X, float) - C
        L = float(np.linalg.norm(v))
        if G.seg_dist(S, C, C + v * (L - 0.02) / L).min() < G.ARM_R_M:
            return False, f'hidden by the {arm} arm'
    return True, ''


def main():
    which = opt('--set', 'heldout')
    seed = int(opt('--seed', '79369807'))
    want = opt('--layouts', '')
    out_path = opt('--out', os.path.join(R.DATA, f'perception_{which}_{seed}.json'))
    pic_dir = opt('--pictures', '')
    lays = LG.layout_set(which, seed)
    if want:
        lays = [x for x in lays if x['id'] in want.split(',') or x['id'].split('_')[0] in want.split(',')]
    px = R.Pixels()
    rows = []
    for lay in lays:
        R.setup(lay, None)
        sess = HR.HarnessSession({'skills': 'general'}, R.a.sim)
        sk = sess.skills
        t = R.post('/truth', {})['truth']
        tg = targets(lay, t)
        st = sk.state()
        before = {k: visible(sk, px, X, st) for k, X in tg.items()}
        if pic_dir:
            os.makedirs(pic_dir, exist_ok=True)
            p0 = sk.head_picture()
            if p0:
                shutil.copy(p0, os.path.join(pic_dir, f"{lay['id']}_before.jpg"))
        note, dt = sess._park_first(1)
        st = sk.state()
        after = {k: visible(sk, px, X, st) for k, X in tg.items()}
        if pic_dir:
            p1 = sk.head_picture()
            if p1:
                shutil.copy(p1, os.path.join(pic_dir, f"{lay['id']}_after.jpg"))
        row = {'layout': lay['id'], 'task': lay['task'], 'targets': list(tg),
               'visible_before': {k: v[0] for k, v in before.items()}, 'why_before': {k: v[1] for k, v in before.items()},
               'visible_after': {k: v[0] for k, v in after.items()}, 'why_after': {k: v[1] for k, v in after.items()},
               'park_s': round(dt, 2), 'park_note': note}
        rows.append(row)
        print(lay['id'], 'before', sum(row['visible_before'].values()), '/', len(tg), 'after',
              sum(row['visible_after'].values()), '/', len(tg), f'park {dt:.2f} s', row['why_before'], flush=True)
    nb = sum(sum(r['visible_before'].values()) for r in rows)
    na = sum(sum(r['visible_after'].values()) for r in rows)
    nt = sum(len(r['targets']) for r in rows)
    btn = [r for r in rows if 'start_button' in r['targets']]
    summ = {'set': which, 'seed': seed, 'layouts': len(rows), 'targets': nt, 'visible_before': nb, 'visible_after': na,
            'share_before': round(nb / max(1, nt), 3), 'share_after': round(na / max(1, nt), 3),
            'start_button_visible_before': sum(r['visible_before']['start_button'] for r in btn),
            'start_button_visible_after': sum(r['visible_after']['start_button'] for r in btn), 'button_layouts': len(btn),
            'park_s_total': round(sum(r['park_s'] for r in rows), 2), 'runs_parked': sum(r['park_s'] > 0 for r in rows),
            'rows': rows}
    with open(out_path, 'w') as f:
        json.dump(summ, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summ.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
