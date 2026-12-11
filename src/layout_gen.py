#!/usr/bin/env python3
"""Random layouts for the general harness evaluation (phase 3, 2026-12-08). Pure Python, no simulator.

    python layout_gen.py practice            15 layouts, fixed seeds 9000-9014 (development only)
    python layout_gen.py heldout [seed]      15 fresh layouts; the seed is new at every evaluation (time based) and
                                              recorded; never used for tuning
    python layout_gen.py changed [seed]      15 fresh layouts with the coffee machine moved or turned a little and the
                                              cream mug as the cup to handle

A layout randomises the cup to handle (red or cream mug), its position and yaw in the reachable part of the table,
the positions of the distractors (the other mug, the paper cup, the pitcher, the scale) and the target spots (where a
moved cup goes, where the coaster lies). Positions are drawn until every object keeps its distance from the others,
from the coffee machine's footprint and from the kettle. Task mix per 15: 4 move, 3 scale, 3 press, 2 coffee, 3 serve.
The locate error is 0 in this phase.
"""
import json
import math
import sys
import time

import numpy as np

TASKS = ['move'] * 4 + ['scale'] * 3 + ['press'] * 3 + ['coffee'] * 2 + ['serve'] * 3
CAPS = {'move': 300, 'scale': 300, 'press': 180, 'coffee': 900, 'serve': 900}
INSTR = {
    'move': '把{cup}向{side}移动 {dist} 厘米，放回桌上。',
    'scale': '把{cup}放到电子秤上。',
    'press': '按一下咖啡机的开始键，让它开始煮咖啡。',
    'coffee': '用{cup}接一杯咖啡：把杯子放到咖啡机出水口下面，按开始键，煮好后把杯子放回原来的位置。',
    'serve': '用{cup}接一杯咖啡，煮好后把杯子放到绿色出餐垫上。',
}
CUP_ZH = {'mug_red': '红色马克杯', 'mug_cream': '米白色马克杯'}
# keep-out areas of the fixed scene (robot frame, m): the machine's footprint plus the reach under its spout, the kettle
MACHINE_BOX = ((0.45, 0.17), (0.85, 0.52))
KETTLE = ((0.62, -0.46), 0.12)
RADIUS = {'mug_red': 0.045, 'mug_cream': 0.045, 'paper_cup': 0.05, 'pitcher': 0.06, 'scale': 0.09, 'coaster': 0.06}


def _free(p, r, placed, machine_box):
    (x0, y0), (x1, y1) = machine_box
    if x0 - r < p[0] < x1 + r and y0 - r < p[1] < y1 + r:
        return False
    if math.dist(p, KETTLE[0]) < KETTLE[1] + r:
        return False
    return all(math.dist(p, q) >= r + rq for q, rq in placed)


def _draw(rng, box, r, placed, machine_box, tries=400):
    (x0, y0), (x1, y1) = box
    for _ in range(tries):
        p = (round(float(rng.uniform(x0, x1)), 3), round(float(rng.uniform(y0, y1)), 3))
        if _free(p, r, placed, machine_box):
            return p
    return None


def generate(seed, task, changed=False):
    rng = np.random.default_rng(int(seed))
    for _attempt in range(50):
        cup = 'mug_cream' if changed else ('mug_red' if rng.random() < 0.5 else 'mug_cream')
        other = 'mug_cream' if cup == 'mug_red' else 'mug_red'
        machine = None
        box = MACHINE_BOX
        if changed:
            machine = {'dx': round(float(rng.uniform(-0.02, 0.01)), 3), 'dy': round(float(rng.uniform(-0.04, 0.0)), 3),
                       'dyaw_deg': round(float(rng.uniform(-6, 6)), 1)}
            box = ((MACHINE_BOX[0][0] + machine['dx'], MACHINE_BOX[0][1] + machine['dy']),
                   (MACHINE_BOX[1][0] + machine['dx'], MACHINE_BOX[1][1] + machine['dy']))
        placed = []
        lay = {'seed': int(seed), 'task': task, 'cup': cup, 'cap_s': CAPS[task], 'machine': machine,
               'locate_error_cm': 0.0, 'poses': {}}
        # the scale first (a scale task needs it where the right arm reaches it)
        sbox = ((0.44, -0.34), (0.56, -0.16)) if task == 'scale' else ((0.40, -0.36), (0.62, 0.12))
        p = _draw(rng, sbox, RADIUS['scale'], placed, box)
        if p is None:
            continue
        lay['poses']['scale'] = [p[0], p[1], 0.0]
        placed.append((p, RADIUS['scale']))
        # the cup to handle: within either arm's comfortable reach
        p = _draw(rng, ((0.36, -0.14), (0.48, 0.14)), RADIUS[cup], placed, box)
        if p is None:
            continue
        yaw = round(float(rng.uniform(0, 360)), 1)
        lay['poses'][cup] = [p[0], p[1], yaw]
        placed.append((p, RADIUS[cup]))
        if task == 'move':                    # a free spot 8 to 12 cm away, sideways or back and forth
            for _ in range(200):
                ang = float(rng.uniform(0, 2 * math.pi))
                dist = float(rng.uniform(0.08, 0.12))
                q = (round(p[0] + dist * math.cos(ang), 3), round(p[1] + dist * math.sin(ang), 3))
                if 0.34 <= q[0] <= 0.50 and -0.16 <= q[1] <= 0.16 and _free(q, RADIUS[cup], placed[:-1], box):
                    lay['offset_m'] = [round(q[0] - p[0], 3), round(q[1] - p[1], 3)]
                    break
            else:
                continue
            placed.append((q, RADIUS[cup]))
        if task == 'serve':
            q = _draw(rng, ((0.33, 0.18), (0.44, 0.40)), RADIUS['coaster'], placed, box)
            if q is None:
                continue
            lay['coaster'] = [q[0], q[1]]
            placed.append((q, RADIUS['coaster']))
        ok = True
        for name in (other, 'paper_cup', 'pitcher'):
            q = _draw(rng, ((0.36, -0.36), (0.62, 0.16)), RADIUS[name], placed, box)
            if q is None:
                ok = False
                break
            lay['poses'][name] = [q[0], q[1], round(float(rng.uniform(0, 360)), 1)]
            placed.append((q, RADIUS[name]))
        if not ok:
            continue
        side = ''
        if task == 'move':
            dx, dy = lay['offset_m']
            dist = round(math.hypot(dx, dy) * 100)
            ang = math.degrees(math.atan2(dy, dx))
            side = ('左' if 45 <= ang < 135 else '右' if -135 <= ang < -45 else '前' if -45 <= ang < 45 else '后')
            lay['instruction'] = INSTR['move'].format(cup=CUP_ZH[cup], side=side, dist=dist)
            if side in ('前', '后'):          # forward and back: say it as away from or toward the robot
                lay['instruction'] = f"把{CUP_ZH[cup]}{'往远离机器人的方向' if side == '前' else '往靠近机器人的方向'}移动 {dist} 厘米，放回桌上。"
            # The offset's angle is random, so the four-way wording above described only its larger part. Fixed
            # 2026-12-09 after the LLM pass on seed 79369807 (H01 was told 11 cm toward the robot but judged against
            # 7.6 cm toward the robot and 7.3 cm to the left): the instruction now names both parts. The drawn poses
            # and offsets are unchanged, so every earlier seed gives the same layout.
            ax_cm, ay_cm = round(-dx * 100), round(dy * 100)
            parts = []
            if ax_cm:
                parts.append(f"{'往靠近机器人的方向' if ax_cm > 0 else '往远离机器人的方向'}移动 {abs(ax_cm)} 厘米")
            if ay_cm:
                parts.append(f"{'往左' if ay_cm > 0 else '往右'}移动 {abs(ay_cm)} 厘米")
            lay['instruction'] = f"把{CUP_ZH[cup]}" + '，再'.join(parts) + "，放回桌上（机器人的左右）。"
        else:
            lay['instruction'] = INSTR[task].format(cup=CUP_ZH[cup])
        return lay
    raise RuntimeError(f'no layout found for seed {seed}')


def layout_set(name, seed=None, n=15):
    """practice: fixed seeds. heldout and changed: fresh seed (time based unless given), recorded in each layout."""
    if name == 'practice':
        base = 9000
    else:
        base = int(seed) if seed is not None else int(time.time()) % 1000000 * 100
    out = []
    for i in range(n):
        task = TASKS[i % len(TASKS)]
        lay = generate(base + i, task, changed=(name == 'changed'))
        lay['id'] = f"{name[0].upper()}{i + 1:02d}_{task}"
        lay['set'] = name
        out.append(lay)
    return out


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'practice'
    s = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(layout_set(which, s), ensure_ascii=False, indent=1))
