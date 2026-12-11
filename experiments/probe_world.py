#!/usr/bin/env python3
"""Measure the geometry the coffee tools need (spout, drip tray, buttons, mug handle side, finger closing axis).

    flock -w 3600 data/isaac_gpu.lock scripts/lowprio.sh timeout -s KILL 600 \
        <isaac50 python> probe_world.py --headless --out ../DOCS/probe

Prints one JSON line `[R9] PROBE {...}` and saves close-up pictures. Simulation only.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))   # the code folder
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

import coffee_world as W  # noqa: E402


def world_bbox(stage, path):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return [round(v, 4) for v in r.GetMin()], [round(v, 4) for v in r.GetMax()]


def main():
    os.makedirs(args.out, exist_ok=True)
    w = W.CoffeeWorld(args, os.path.join(args.out, 'img'))
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    out = {}
    r = w.robot
    out['robot_bodies'] = [n for n in r.body_names if 'finger' in n or 'ee' in n or 'hand' in n]
    out['finger_joints'] = {s: [r.joint_names[i] for i in w.finger_ids[s]] for s in ('left', 'right')}
    # finger bodies open / closed, in the hand frame
    fb = {s: [i for i, n in enumerate(r.body_names) if n.startswith(f'openarm_{s}') and 'finger' in n]
          for s in ('left', 'right')}
    for state, frac in (('open', 1.0), ('closed', 0.0)):
        for s in ('left', 'right'):
            w.grip_target[s] = w._grip_angle(s, frac)
        w.run(1.0)
        for s in ('left', 'right'):
            ee = r.data.body_pose_w[0, w.ee_idx[s]]
            rows = []
            for i in fb[s]:
                p = r.data.body_pos_w[0, i]
                local = W.quat_apply(W.quat_inv(ee[3:7].unsqueeze(0)), (p - ee[0:3]).unsqueeze(0))[0]
                rows.append([r.body_names[i]] + [round(float(v), 4) for v in local])
            out[f'fingers_{state}_{s}_in_hand'] = rows
    for s in ('left', 'right'):
        w.grip_target[s] = w._grip_angle(s, 1.0)
    w.run(0.8)
    out['grasp_points_ready'] = {s: [round(float(v), 4) for v in w.grasp_point(s)] for s in ('left', 'right')}
    m = w.scene['coffee_machine']
    out['machine_root'] = [round(float(v), 4) for v in m.data.root_pos_w[0]]
    out['machine_bodies'] = {n: [round(float(v), 4) for v in m.data.body_pos_w[0, i]] for i, n in enumerate(m.body_names)}
    out['machine_joints'] = {n: [round(float(a), 4) for a in m.data.joint_pos_limits[0, i]] for i, n in enumerate(m.joint_names)}
    root = '/World/envs/env_0/CoffeeMachine'
    boxes = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Gprim):
            lo, hi = world_bbox(stage, prim.GetPath())
            boxes[str(prim.GetPath()).replace(root, '')] = [lo, hi]
    out['machine_meshes'] = boxes
    for k in ('mug_red', 'mug_cream', 'paper_cup'):
        p = f'/World/envs/env_0/{k.title().replace("_", "")}'
        meshes = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(p)):
            if prim.IsA(UsdGeom.Mesh):
                meshes[str(prim.GetPath()).replace(p, '')] = list(world_bbox(stage, prim.GetPath()))
        out[f'{k}_meshes'] = meshes
        out[f'{k}_bounds_local'] = [[round(v, 4) for v in b] for b in w.bounds[k]]
        out[f'{k}_root'] = [round(float(v), 4) for v in w.scene[k].data.root_pos_w[0]]
    out['spout_xy_default'] = [round(float(v), 4) for v in w.spout_xy]
    out['buttons'] = {n: [round(float(v), 4) for v in w.button_pos(n)] for n in w.buttons}
    # pictures
    views = {
        'machine_front': ((0.15, 0.30, 0.80), (0.66, 0.34, 0.70)),
        'machine_side': ((0.45, -0.25, 0.75), (0.55, 0.34, 0.68)),
        'machine_top': ((0.48, 0.34, 1.35), (0.50, 0.34, 0.55)),
        'mug_top': ((0.40, 0.04, 0.85), (0.40, 0.041, 0.55)),
        'table_top': ((0.50, 0.0, 1.90), (0.50, 0.001, 0.55)),
    }
    for name, (eye, tgt) in views.items():
        w.overview.set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32, device=w.sim.device),
                                             torch.tensor([tgt], dtype=torch.float32, device=w.sim.device))
        for _ in range(10):
            w.sim.render()
        w.overview.update(0.0)
        Image.fromarray(np.ascontiguousarray(w.overview.data.output['rgb'][0, ..., :3].cpu().numpy())).save(
            os.path.join(args.out, f'{name}.jpg'), quality=90)
    print('[R9] PROBE ' + json.dumps(out), flush=True)


if __name__ == '__main__':
    rc = 0
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)       # Kit can hang on a normal exit after an exception, which would keep the GPU lock
