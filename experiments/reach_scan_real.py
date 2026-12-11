#!/usr/bin/env python3
"""Reach of the coffee-flow poses with the lab's own IK step (offline, numpy only, simulation only).

    python experiments/reach_scan_real.py   -> data/real_reach_scan.json

For each pose: the grasp point (the lab's, TCP 11 cm along the hand axis) that holds a cup with its axis PAD beyond
it, fingers horizontal or tilted, with the pinch axis as level as possible. The lab's ik_step (openarm_kin.py) runs
60 times from the start pose of the user's scene and from 40 random joint vectors inside the server's limits; the
best residual is reported. The lab's move_tcp refuses above 4 mm (claude_bridge.IK_OK_M), its planner too.
"""
import json
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import real_bridge as B  # noqa: E402
import real_lab as L  # noqa: E402

ROBOT = L.ROBOT
READY = {'left': np.array([-1.0, -0.15, 0, 1.3, 0, 0.4, 0]), 'right': np.array([1.0, 0.15, 0, 1.3, 0, -0.4, 0])}
SPOUT = (0.497, 0.339)             # the running world's spout (receptacle_place_site of CoffeeMachine047 in the R9
TRAY_Z, TABLE_Z, SCALE_TOP_Z = 0.572, 0.55, 0.5755   # layout): "spout above [0.497, 0.339] m, drip tray top z 0.572 m"
                                   # (data/logs/smoke_sim_mode_20261207_b.log). The scale from real_reference_*.json
COASTER = (0.40, 0.40)
SCALE = (0.55, -0.33)


def limits(side):
    lim = B.JOINT_LIMITS_BY_SIDE[side]
    return np.array([a + B.LIMIT_MARGIN for a, _ in lim]), np.array([b - B.LIMIT_MARGIN for _, b in lim])


def frame(d):
    z = -np.asarray(d, float)
    z /= np.linalg.norm(z)
    y = np.array([0.0, 1.0, 0.0])
    y = y - z * (z @ y)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], 1)


def best_residual(side, p, R, seeds):
    lo, hi = limits(side)
    best = 9.0
    for q0 in seeds:
        q = q0.copy()
        for _ in range(60):
            q, err = ROBOT.ik_step(side, q, p, R, lo, hi)
            if err < 0.0005:
                break
        best = min(best, float(err))
        if best < 0.0005:
            break
    return best


def main():
    rng = np.random.default_rng(1)
    seeds = {}
    for s in ('left', 'right'):
        lo, hi = limits(s)
        seeds[s] = [READY[s]] + [lo + (hi - lo) * rng.random(7) for _ in range(40)]
    rows = []

    def case(name, side, cup_xy, base_z, pad, pitch_down, yaw_left, short=0.0):
        a, b = math.radians(pitch_down), math.radians(yaw_left)
        d = np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), -math.sin(a)])
        cup = np.array(cup_xy) - short * d[:2] / max(1e-9, np.linalg.norm(d[:2]))
        p = np.array([cup[0], cup[1], base_z + 0.035]) - pad * d
        e = best_residual(side, p, frame(d), seeds[side])
        rows.append({'pose': name, 'arm': side, 'cup_axis_short_of_target_cm': round(short * 100, 1),
                     'cup_axis_beyond_grasp_point_cm': round(pad * 100, 1), 'fingers_down_deg': pitch_down,
                     'fingers_left_deg': yaw_left, 'best_residual_mm': round(e * 1000, 1), 'reachable': e <= B.IK_OK_M})

    for pitch in (0, 20, 40, 60, 80):
        for yaw in (-30, 0, 30, 60, 90):
            case('under the spout', 'left', SPOUT, TRAY_Z, 0.048, pitch, yaw)
    for short in (0.015, 0.025):
        for pad in (0.048, 0.035, 0.028):
            for yaw in (0, 30):
                case('under the spout', 'left', SPOUT, TRAY_Z, pad, 0, yaw, short)
    for yaw in (-30, 0, 30):
        case('serving coaster', 'left', COASTER, TABLE_Z, 0.048, 0, yaw)
        case('scale', 'right', SCALE, SCALE_TOP_Z, 0.048, 0, yaw)
    spout = [r for r in rows if r['pose'] == 'under the spout']
    out = {'note': __doc__.strip().splitlines()[0], 'ik_tolerance_mm': B.IK_OK_M * 1000, 'rows': rows,
           'under_spout_centre_best_mm': min(r['best_residual_mm'] for r in spout if r['cup_axis_short_of_target_cm'] == 0),
           'under_spout_reachable': [r for r in spout if r['reachable']]}
    path = os.path.join(__import__('paths').DATA, 'real_reach_scan.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ('under_spout_centre_best_mm', 'under_spout_reachable')}))
    for r in rows:
        if r['pose'] != 'under the spout':
            print(r)
    print('wrote', os.path.abspath(path))


if __name__ == '__main__':
    main()
