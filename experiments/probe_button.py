#!/usr/bin/env python3
"""Why the finger never moves the coffee machine's start button (simulation only). Writes DOCS/probe/button_probe.json.

    flock ... lowprio.sh timeout -s KILL 900 <isaac50 python> probe_button.py --headless

1. The real size of the button colliders: a UsdGeom.Cube collider is size x the scale of its transform, whatever
   its authored extent says.
2. The joint alone: a world +x force on the button body, 0.5 to 20 N, and the travel it gives.
3. The finger: the demo's own press (sim mode, press_start) with the button's incoming joint force and the closest
   finger point logged on every step.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))   # the code folder
import json
import os
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'probe',
                                                 'button_probe.json'))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import coffee_world as W  # noqa: E402


def r(v, n=5):
    return [round(float(x), n) for x in v]


def collider_sizes():
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    out = {}
    root = stage.GetPrimAtPath('/World/envs/env_0/CoffeeMachine')
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(prim.GetPath()).replace('/World/envs/env_0/CoffeeMachine', '')
        if not any(s in path for s in ('Button', 'C022', 'C023', 'C004', 'C010', 'C011', 'C012', 'C015')):
            continue
        M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        rec = {'type': prim.GetTypeName()}
        axes = [Gf.Vec3d(M.GetRow(i)[0], M.GetRow(i)[1], M.GetRow(i)[2]) for i in range(3)]
        scale = [a.GetLength() for a in axes]
        rec['world_centre'] = r(M.ExtractTranslation())
        rec['world_scale'] = r(scale, 6)
        if prim.IsA(UsdGeom.Cube):
            size = UsdGeom.Cube(prim).GetSizeAttr().Get()
            rec['size'] = size
            rec['box_dims_mm'] = [round(size * s * 1000, 3) for s in scale]
            rec['axes_world'] = [r(np.array(a) / max(1e-12, a.GetLength()), 4) for a in axes]
        elif prim.IsA(UsdGeom.Cylinder):
            c = UsdGeom.Cylinder(prim)
            rec['radius_height'] = [c.GetRadiusAttr().Get(), c.GetHeightAttr().Get(), str(c.GetAxisAttr().Get())]
        elif prim.IsA(UsdGeom.Mesh):
            pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [])
            if len(pts):
                P = np.c_[pts, np.ones(len(pts))] @ np.array(M)
                rec['world_points_min'] = r(P[:, :3].min(0), 4)
                rec['world_points_max'] = r(P[:, :3].max(0), 4)
        rec['contact_offset'] = prim.GetAttribute('physxCollision:contactOffset').Get() \
            if prim.GetAttribute('physxCollision:contactOffset') else None
        out[path] = rec
    return out


def force_test(world):
    m = world.scene['coffee_machine']
    bi = m.body_names.index('CoffeeMachine047_Button003')
    ji = m.joint_names.index('Button003_joint')
    out = []
    for f in (0.5, 1.0, 1.5, 2.0, 5.0, 20.0):
        forces = torch.zeros((1, 1, 3), device=world.sim.device)
        forces[0, 0, 0] = f
        m.set_external_force_and_torque(forces, torch.zeros_like(forces), body_ids=[bi], is_global=True)
        travel = []
        for _ in range(60):          # 0.5 s
            world.scene.write_data_to_sim()
            world.sim.step(render=False)
            world.scene.update(world.dt)
            travel.append(float(m.data.joint_pos[0, ji]))
        out.append({'force_n': f, 'travel_mm_end': round(travel[-1] * 1000, 3), 'travel_mm_max': round(max(travel) * 1000, 3)})
    zero = torch.zeros((1, 1, 3), device=world.sim.device)
    m.set_external_force_and_torque(zero, zero, body_ids=[bi], is_global=True)
    for _ in range(60):
        world.scene.write_data_to_sim()
        world.sim.step(render=False)
        world.scene.update(world.dt)
    return out


def press_test(world, side='left'):
    m = world.scene['coffee_machine']
    bi = m.body_names.index('CoffeeMachine047_Button003')
    ji = m.joint_names.index('Button003_joint')
    log = []
    orig = world._physics_step

    def step(render):
        orig(render)
        try:
            jf = m.root_physx_view.get_link_incoming_joint_force()[0, bi].cpu().numpy()
        except Exception:
            jf = np.zeros(6)
        rb = world.robot
        tips = []
        for n in (f'openarm_{side}_ee_link1', f'openarm_{side}_ee_link2'):
            tips.append(rb.data.body_pos_w[0, rb.body_names.index(n)].cpu().numpy())
        log.append({'t': round(world.sim_time, 3), 'travel_mm': round(float(m.data.joint_pos[0, ji]) * 1000, 4),
                    'joint_force': r(jf, 3), 'grasp_point': r(world.grasp_point(side), 4),
                    'finger_link_origins': [r(t, 4) for t in tips]})
    world._physics_step = step
    try:
        text = world.press_start(side)
    finally:
        world._physics_step = orig
    bp = world.button_pos()
    return {'reply': text, 'button_face_centre': r(bp, 4), 'max_travel_mm': max(x['travel_mm'] for x in log),
            'max_abs_joint_force_x': max(abs(x['joint_force'][0]) for x in log),
            'deepest_grasp_point_x': max(x['grasp_point'][0] for x in log), 'log_every_10': log[::10]}


def main():
    t0 = time.time()
    world = W.CoffeeWorld(args, '/tmp/r9_probe_button_images', overview=False)
    res = {'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    for name, fn in (('colliders', collider_sizes), ('force_test', lambda: force_test(world)),
                     ('press_test_sim_mode', lambda: press_test(world))):
        try:
            res[name] = fn()
        except Exception as e:
            traceback.print_exc()
            res[name] = {'error': f'{type(e).__name__}: {e}'}
    res['wall_s'] = round(time.time() - t0, 1)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1, default=str)
    print('[probe] wrote', os.path.abspath(args.out), flush=True)


if __name__ == '__main__':
    rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        os._exit(rc)
