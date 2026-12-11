#!/usr/bin/env python3
"""Facts for the real-robot mode, read from the running Isaac scene (simulation only). Writes DOCS/probe/real_probe.json.

    flock ... lowprio.sh timeout -s KILL 900 <isaac50 python> probe_real.py --headless

1. Kinematics. The lab's forward kinematics (OpenarmGUI openarm/shared/openarm_kin.py, read-only) against the Isaac
   robot: random joint angles of both arms, the measured joints after a few physics steps, the lab's ee_base_link pose
   against PhysX's. Same frame or not, and how far apart.
2. The coffee machine's buttons. Joint type, axis, limits and drive, the colliders of the button bodies and of the
   machine body (approximation, enabled, box over every purpose).
3. Physics materials bound to the fingers, the mugs, the table and the machine, and the scene default.
4. Head camera intrinsics and pose. Robot joint drive values as the scene sets them.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))   # the code folder
import json
import math
import os
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'probe',
                                                 'real_probe.json'))
parser.add_argument('--n', type=int, default=12, help='random joint configurations for the kinematics check')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import coffee_world as W  # noqa: E402
import real_lab  # noqa: E402
openarm_kin = real_lab.openarm_kin


def r(v, n=5):
    return [round(float(x), n) for x in v]


def kinematics(world, n):
    robot, sim, scene = world.robot, world.sim, world.scene
    lab = openarm_kin.Robot()
    rng = np.random.default_rng(3)
    lim = robot.data.soft_joint_pos_limits[0].cpu().numpy()
    names = list(robot.joint_names)
    out = []
    for k in range(n):
        q = robot.data.default_joint_pos[0].cpu().numpy().copy()
        for side in ('left', 'right'):
            for i in range(1, 8):
                j = names.index(f'openarm_{side}_joint{i}')
                lo, hi = lim[j]
                q[j] = lo + (hi - lo) * (0.15 + 0.7 * rng.random())
        qt = torch.tensor(q, dtype=torch.float32, device=sim.device).unsqueeze(0)
        robot.write_joint_state_to_sim(qt, torch.zeros_like(qt))
        robot.set_joint_position_target(qt)
        for _ in range(3):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(world.dt)
        qm = robot.data.joint_pos[0].cpu().numpy()
        rec = {'k': k}
        for side in ('left', 'right'):
            qa = [float(qm[names.index(f'openarm_{side}_joint{i}')]) for i in range(1, 8)]
            T = lab.fk({side: qa + [0.0]})
            ee_lab = T[f'openarm_{side}_ee_base_link']
            bi = robot.body_names.index(f'openarm_{side}_ee_base_link')
            p = robot.data.body_pos_w[0, bi].cpu().numpy()
            qw = robot.data.body_quat_w[0, bi].cpu().numpy()
            w, x, y, z = qw
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            dR = ee_lab[:3, :3].T @ R
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))
            rec[side] = {'q': r(qa, 4), 'pos_isaac': r(p), 'pos_lab': r(ee_lab[:3, 3]),
                         'pos_err_mm': round(float(np.linalg.norm(p - ee_lab[:3, 3])) * 1000, 3),
                         'rot_err_deg': round(ang, 4)}
        out.append(rec)
    errs = [rec[s]['pos_err_mm'] for rec in out for s in ('left', 'right')]
    rots = [rec[s]['rot_err_deg'] for rec in out for s in ('left', 'right')]
    # back to the start pose
    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    robot.set_joint_position_target(q0)
    return {'samples': out, 'max_pos_err_mm': max(errs), 'max_rot_err_deg': max(rots),
            'lab_files': {'openarm_kin': openarm_kin.__file__, 'urdf': openarm_kin.URDF}}


def usd_facts():
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
    out = {'joints': {}, 'colliders': {}, 'rigid_bodies': {}}

    def attr(prim, name):
        a = prim.GetAttribute(name)
        if not a or not a.IsValid():
            return None
        v = a.Get()
        try:
            return v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
        except Exception:
            return str(v)

    root = stage.GetPrimAtPath('/World/envs/env_0/CoffeeMachine')
    for prim in Usd.PrimRange(root):
        path = str(prim.GetPath())
        short = path.replace('/World/envs/env_0/CoffeeMachine', '')
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            rec = {'type': prim.GetTypeName(), 'body0': [str(t) for t in j.GetBody0Rel().GetTargets()],
                   'body1': [str(t) for t in j.GetBody1Rel().GetTargets()],
                   'excluded_from_articulation': attr(prim, 'physics:excludeFromArticulation')}
            for a in prim.GetAttributes():
                n = a.GetName()
                if any(s in n for s in ('axis', 'lowerLimit', 'upperLimit', 'drive:', 'physxJoint', 'localPos', 'localRot',
                                        'maxJointVelocity', 'jointFriction', 'armature')):
                    try:
                        v = a.Get()
                        rec[n] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
                    except Exception:
                        pass
            out['joints'][short] = rec
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rec = {}
            for a in prim.GetAttributes():
                n = a.GetName()
                if n.startswith(('physics:', 'physxRigidBody:')):
                    try:
                        v = a.Get()
                        rec[n] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
                    except Exception:
                        pass
            out['rigid_bodies'][short] = rec
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            rec = {'type': prim.GetTypeName(), 'enabled': attr(prim, 'physics:collisionEnabled'),
                   'approximation': attr(prim, 'physics:approximation'),
                   'purpose': attr(prim, 'purpose'), 'visibility': attr(prim, 'visibility'),
                   'box': None if rng.IsEmpty() else [r(rng.GetMin(), 4), r(rng.GetMax(), 4)],
                   'contact_offset': attr(prim, 'physxCollision:contactOffset'),
                   'rest_offset': attr(prim, 'physxCollision:restOffset')}
            if prim.IsA(UsdGeom.Mesh):
                pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                rec['n_points'] = 0 if pts is None else len(pts)
            out['colliders'][short] = rec

    # physics materials of the parts that touch in a grasp, a press or a placement
    mats = {}
    for path in ('/World/envs/env_0/Robot/openarm_left_ee_link1', '/World/envs/env_0/Robot/openarm_left_ee_link2',
                 '/World/envs/env_0/Robot/openarm_right_ee_link1', '/World/envs/env_0/MugRed', '/World/envs/env_0/MugCream',
                 '/World/envs/env_0/PaperCup', '/World/envs/env_0/Pitcher', '/World/envs/env_0/Scale',
                 '/World/envs/env_0/CoffeeMachine', '/World/envs/env_0/TableTop', '/World/envs/env_0/Table'):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            continue
        found = []
        for p in Usd.PrimRange(prim):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            mb = UsdShade.MaterialBindingAPI(p)
            m, _rel = mb.ComputeBoundMaterial('physics')
            if not m:
                found.append({'collider': str(p.GetPath()).replace(path, ''), 'material': None})
                continue
            mp = m.GetPrim()
            pm = UsdPhysics.MaterialAPI(mp)
            found.append({'collider': str(p.GetPath()).replace(path, ''), 'material': str(mp.GetPath()),
                          'static': pm.GetStaticFrictionAttr().Get(), 'dynamic': pm.GetDynamicFrictionAttr().Get(),
                          'restitution': pm.GetRestitutionAttr().Get(),
                          'combine': attr(mp, 'physxMaterial:frictionCombineMode')})
        mats[path.split('/')[-1]] = found[:12] + ([{'more': len(found) - 12}] if len(found) > 12 else [])
    out['physics_materials'] = mats
    scene_prims = [str(p.GetPath()) for p in stage.GetPrimAtPath('/World/envs/env_0').GetChildren()]
    out['env_children'] = scene_prims
    phys = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)]
    out['physics_scenes'] = phys
    dm = stage.GetPrimAtPath('/physicsScene/defaultMaterial') if stage.GetPrimAtPath('/physicsScene/defaultMaterial') else None
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.MaterialAPI) and 'default' in str(p.GetPath()).lower():
            pm = UsdPhysics.MaterialAPI(p)
            out.setdefault('default_materials', []).append({'path': str(p.GetPath()), 'static': pm.GetStaticFrictionAttr().Get(),
                                                            'dynamic': pm.GetDynamicFrictionAttr().Get(),
                                                            'restitution': pm.GetRestitutionAttr().Get()})
    _ = dm
    return out


def drive_facts(world):
    robot = world.robot
    d = robot.data
    names = list(robot.joint_names)
    out = {}
    for k in ('joint_stiffness', 'joint_damping', 'joint_effort_limits', 'joint_vel_limits', 'joint_armature',
              'joint_friction_coeff', 'soft_joint_pos_limits'):
        v = getattr(d, k, None)
        if v is None:
            continue
        a = v[0].cpu().numpy()
        out[k] = {n: (r(a[i], 5) if a.ndim > 1 else round(float(a[i]), 5)) for i, n in enumerate(names)}
    out['body_masses'] = {}
    try:
        m = robot.root_physx_view.get_masses()[0].cpu().numpy()
        out['body_masses'] = {n: round(float(m[i]), 5) for i, n in enumerate(robot.body_names)}
    except Exception as e:
        out['body_masses_error'] = str(e)
    for name in ('mug_red', 'mug_cream', 'paper_cup', 'pitcher', 'scale'):
        try:
            m = world.scene[name].root_physx_view.get_masses()[0].cpu().numpy()
            out['body_masses'][name] = round(float(np.sum(m)), 5)
        except Exception as e:
            out['body_masses'][name] = str(e)
    m = world.scene['coffee_machine']
    out['machine_joints'] = list(m.joint_names)
    for k in ('joint_stiffness', 'joint_damping', 'joint_effort_limits', 'joint_pos_limits'):
        v = getattr(m.data, k, None)
        if v is not None:
            a = v[0].cpu().numpy()
            out['machine_' + k] = {n: (r(a[i], 6) if a.ndim > 1 else round(float(a[i]), 6)) for i, n in enumerate(m.joint_names)}
    try:
        mm = m.root_physx_view.get_masses()[0].cpu().numpy()
        out['machine_masses'] = {n: round(float(mm[i]), 6) for i, n in enumerate(m.body_names)}
    except Exception as e:
        out['machine_masses'] = str(e)
    return out


def camera_facts(world):
    out = {}
    for cam, sensor_name in W.CAM_SENSORS.items():
        s = world.scene[sensor_name]
        K = s.data.intrinsic_matrices[0].cpu().numpy()
        out[cam] = {'K': [r(row, 4) for row in K], 'w': int(s.cfg.width), 'h': int(s.cfg.height),
                    'pos_w': r(s.data.pos_w[0]), 'quat_w_ros': r(s.data.quat_w_ros[0]),
                    'data_types': list(s.cfg.data_types), 'clipping': list(s.cfg.spawn.clipping_range)}
    return out


def main():
    t0 = time.time()
    world = W.CoffeeWorld(args, '/tmp/r9_probe_real_images', overview=False)
    res = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'sim_dt': world.dt}
    for name, fn in (('cameras', lambda: camera_facts(world)), ('drives', lambda: drive_facts(world)),
                     ('usd', usd_facts), ('kinematics', lambda: kinematics(world, args.n))):
        try:
            res[name] = fn()
        except Exception as e:
            traceback.print_exc()
            res[name] = {'error': f'{type(e).__name__}: {e}'}
    res['wall_s'] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1, default=str)
    k = res.get('kinematics', {})
    print(f"[probe] wrote {os.path.abspath(args.out)}; FK max {k.get('max_pos_err_mm')} mm / {k.get('max_rot_err_deg')} deg",
          flush=True)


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
