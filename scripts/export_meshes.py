#!/usr/bin/env python3
"""One-time export of the scene's visual geometry for the page's 3D view (simulation assets only).

Builds the R9 scene (the same AgentCoffeeSceneCfg that sim_server.py uses, here without the cameras), walks the
composed USD stage and takes, for every rigid body of the robot and of the props, the visual meshes below that body,
expressed in the body's own frame. That is the frame whose pose PhysX reports (body_pose_w, root_pose_w), so the
page only has to place each body at its streamed pose. Collision meshes and invisible prims are skipped. Each mesh
gets one plain colour (the mean of its diffuse texture, else its diffuse colour, else a fixed colour per object).
Heavy meshes are thinned by vertex clustering so that the whole set stays small.

Output: src/static/meshes/<entity>.glb (one node per body, named like the body) and manifest.json.
The raw geometry is kept in data/mesh_raw/raw.pkl, so the thinning can be redone without Isaac.

    OMNI_KIT_ACCEPT_EULA=YES $ISAAC_PYTHON scripts/export_meshes.py --headless
    $ISAAC_PYTHON scripts/export_meshes.py --build-only        (thin again from data/mesh_raw, no Isaac)
"""
import argparse
import json
import os
import pickle
import sys
import time
import traceback

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
OUT_DIR = os.path.join(HERE, 'static', 'meshes')
sys.path.insert(0, HERE)
import paths  # noqa: E402
RAW = os.path.join(paths.DATA, 'mesh_raw', 'raw.pkl')


def _rel(p):
    """Paths inside the repository are written relative to it, others by name only."""
    p = os.path.abspath(p)
    return os.path.relpath(p, paths.REPO) if p.startswith(paths.REPO + os.sep) else os.path.basename(p)

# triangle budgets: per body for the robot, per object for the props (shared by its bodies by size)
ROBOT_BODY_TRIS = 12000
PROP_TRIS = {'coffee_machine': 90000, 'kettle': 40000}
OTHER_PROP_TRIS = 12000
# colour when a mesh has no usable material colour (sRGB 0..1)
FALLBACK = {'robot': (0.80, 0.81, 0.83), 'coffee_machine': (0.18, 0.18, 0.20), 'kettle': (0.85, 0.85, 0.86),
            'mug_red': (0.70, 0.12, 0.10), 'mug_cream': (0.90, 0.86, 0.76), 'pitcher': (0.78, 0.79, 0.80),
            'paper_cup': (0.93, 0.91, 0.86), 'scale': (0.20, 0.20, 0.22)}

ap = argparse.ArgumentParser(description='export the visual meshes of the R9 coffee scene')
ap.add_argument('--build-only', action='store_true', help='skip Isaac, rebuild the GLB files from the raw dump')


# ============================================================================================== Isaac part
def dump_scene(args):
    """Runs inside Isaac. Returns {entity: {'kind', 'bodies': [(name, [mesh dicts])], 'check': {...}}}."""
    import isaaclab.sim as sim_utils
    import omni.usd
    from isaaclab.scene import InteractiveScene
    from isaaclab.utils import configclass
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    import coffee_world as W
    S = W.S

    @configclass
    class ExportSceneCfg(W.AgentCoffeeSceneCfg):
        cam_head = None
        cam_left_wrist = None
        cam_right_wrist = None

        def __post_init__(self):
            pass

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args.device))
    scene = InteractiveScene(ExportSceneCfg(num_envs=1, env_spacing=2.5))
    sim.reset()
    stage = omni.usd.get_context().get_stage()
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())
    tex_cache = {}

    def mat44(prim):
        return np.array(xf.GetLocalToWorldTransform(prim), dtype=np.float64).T     # column-vector convention

    def rigid_part(T):
        U, _, Vt = np.linalg.svd(T[:3, :3])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        P = np.eye(4)
        P[:3, :3], P[:3, 3] = R, T[:3, 3]
        return P

    def tex_mean(asset):
        path = getattr(asset, 'resolvedPath', '') or ''
        if not path or not os.path.exists(path):
            return None
        if path not in tex_cache:
            try:
                from PIL import Image
                im = Image.open(path)
                im.draft('RGB', (64, 64))
                im = im.convert('RGB').resize((16, 16))
                tex_cache[path] = tuple(float(v) / 255.0 for v in np.asarray(im).reshape(-1, 3).mean(0))
            except Exception:
                tex_cache[path] = None
        return tex_cache[path]

    def mesh_color(prim):
        """(rgb 0..1 sRGB, source) from the bound material, else displayColor, else None."""
        try:
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        except Exception:
            mat = None
        if mat:
            const, tex, tint = None, None, None
            for p in Usd.PrimRange(mat.GetPrim(), Usd.TraverseInstanceProxies()):
                if not p.IsA(UsdShade.Shader):
                    continue
                sh = UsdShade.Shader(p)
                for n in ('diffuse_texture', 'albedo_texture', 'base_color_texture', 'diffuse_color_texture'):
                    inp = sh.GetInput(n)
                    if inp and inp.Get() is not None and tex is None:
                        tex = tex_mean(inp.Get())
                for n in ('diffuse_color_constant', 'diffuseColor', 'base_color', 'albedo_color', 'diffuse_reflection_color'):
                    inp = sh.GetInput(n)
                    if not inp:
                        continue
                    if inp.HasConnectedSource() and tex is None:          # UsdPreviewSurface with a UsdUVTexture
                        src = inp.GetConnectedSource()
                        if src and src[0]:
                            f = UsdShade.Shader(src[0].GetPrim()).GetInput('file')
                            if f and f.Get() is not None:
                                tex = tex_mean(f.Get())
                    elif inp.Get() is not None and const is None:
                        const = tuple(float(v) for v in inp.Get())[:3]
                for n in ('diffuse_tint', 'albedo_tint'):
                    inp = sh.GetInput(n)
                    if inp and inp.Get() is not None:
                        tint = tuple(float(v) for v in inp.Get())[:3]
            if tex is not None:
                c = tex if tint is None else tuple(a * b for a, b in zip(tex, tint))
                return c, 'texture'
            if const is not None:
                return const, 'material'
        dc = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get() if prim.IsA(UsdGeom.Gprim) else None
        if dc is not None and len(dc) > 0:
            return tuple(float(v) for v in dc[0]), 'displayColor'
        return None, 'none'

    def triangulate(counts, idx):
        counts, idx = np.asarray(counts, dtype=np.int64), np.asarray(idx, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        tris = []
        for n in np.unique(counts):
            if n < 3:
                continue
            s = starts[counts == n]
            for k in range(1, n - 1):
                tris.append(np.stack([idx[s], idx[s + k], idx[s + k + 1]], 1))
        return np.concatenate(tris) if tris else np.zeros((0, 3), dtype=np.int64)

    def visible_render(prim):
        img = UsdGeom.Imageable(prim)
        if not img:
            return True
        if img.ComputeVisibility(Usd.TimeCode.Default()) == UsdGeom.Tokens.invisible:
            return False
        return img.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)

    def body_meshes(body_prim, P_body):
        out, skipped = [], []
        it = iter(Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()))
        for prim in it:
            if prim != body_prim and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                it.PruneChildren()                      # a nested body exports its own meshes
                continue
            name = prim.GetName().lower()
            if 'collision' in name or 'collider' in name or not visible_render(prim):
                it.PruneChildren()
                continue
            if not prim.IsA(UsdGeom.Gprim):
                continue
            if not prim.IsA(UsdGeom.Mesh):
                skipped.append(f'{prim.GetTypeName()} {prim.GetPath()}')
                continue
            m = UsdGeom.Mesh(prim)
            pts = m.GetPointsAttr().Get()
            counts, idx = m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
            if pts is None or counts is None or idx is None or len(pts) == 0:
                continue
            rel = np.linalg.inv(P_body) @ mat44(prim)
            v = np.asarray(pts, dtype=np.float64) @ rel[:3, :3].T + rel[:3, 3]
            f = triangulate(counts, idx)
            if len(f) == 0:
                continue
            color, source = mesh_color(prim)
            out.append({'path': str(prim.GetPath()), 'v': v.astype(np.float32), 'f': f.astype(np.int32),
                        'color': color, 'source': source})
        return out, skipped

    def rigid_bodies_under(root_path):
        root = stage.GetPrimAtPath(root_path)
        return {p.GetName(): p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                if p.HasAPI(UsdPhysics.RigidBodyAPI)}

    raw = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'robot_usd': S.base.OPENARM_USD, 'assets': S.LW,
           'entities': {}}
    entities = [('robot', 'articulation'), ('coffee_machine', 'articulation'), ('kettle', 'articulation')] + \
               [(k, 'rigid') for k in S.RIGID_PROPS]
    for ent, kind in entities:
        asset = scene[ent]
        root_path = asset.cfg.prim_path.replace('{ENV_REGEX_NS}', '/World/envs/env_0').replace('env_.*', 'env_0')
        if kind == 'articulation':
            prims = rigid_bodies_under(root_path)
            names = list(asset.body_names)
            poses = asset.data.body_pose_w[0].cpu().numpy()
        else:
            path = asset.root_physx_view.prim_paths[0]
            names = [path.split('/')[-1]]
            prims = {names[0]: stage.GetPrimAtPath(path)}
            poses = asset.data.root_pose_w.cpu().numpy()
        bodies, check, skipped_all = [], {}, []
        for i, name in enumerate(names):
            prim = prims.get(name)
            if prim is None:
                print(f'[export] {ent}: body {name} has no prim under {root_path}', flush=True)
                bodies.append((name, []))
                continue
            P = rigid_part(mat44(prim))
            meshes, skipped = body_meshes(prim, P)
            skipped_all += skipped
            bodies.append((name, meshes))
            # USD pose of the body (spawn time) against the PhysX pose after reset (fixed bases and props only)
            check[name] = {'usd_pos': [round(float(v), 4) for v in P[:3, 3]],
                           'physx_pos': [round(float(v), 4) for v in poses[i][:3]]}
            print(f'[export] {ent}/{name}: {len(meshes)} meshes, {sum(len(m["f"]) for m in meshes)} triangles, '
                  f'colours {[m["source"] for m in meshes]}', flush=True)
        if skipped_all:
            print(f'[export] {ent}: skipped non-mesh gprims {skipped_all[:6]}', flush=True)
        raw['entities'][ent] = {'kind': kind, 'root': root_path, 'bodies': bodies, 'check': check,
                                'skipped': skipped_all}
    return raw


# ============================================================================================== build part
def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def cluster_decimate(V, F, C, target):
    """Vertex clustering: snap vertices to a grid, merge the ones in a cell, drop collapsed and repeated faces. The
    cell size is searched so that at most `target` faces remain."""
    if len(F) <= target:
        return V, F, C
    lo = V.min(0)
    diag = float(np.linalg.norm(V.max(0) - lo)) or 1e-3

    def attempt(cell):
        q = np.floor((V - lo) / cell).astype(np.int64)
        key = (q[:, 0] << 42) + (q[:, 1] << 21) + q[:, 2]
        _, inv = np.unique(key, return_inverse=True)
        F2 = inv[F]
        keep = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
        F2 = F2[keep]
        _, first = np.unique(np.sort(F2, axis=1), axis=0, return_index=True)
        return inv, F2[np.sort(first)]

    lo_c, hi_c = diag / 4000.0, diag / 8.0
    for _ in range(22):
        mid = (lo_c * hi_c) ** 0.5
        if len(attempt(mid)[1]) > target:
            lo_c = mid
        else:
            hi_c = mid
    inv, F2 = attempt(hi_c)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n).astype(np.float64)[:, None]
    V2 = np.zeros((n, 3))
    np.add.at(V2, inv, V)
    C2 = np.zeros((n, 3))
    np.add.at(C2, inv, C)
    used = np.unique(F2)                         # drop vertices that no face uses any more
    remap = -np.ones(n, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return (V2 / cnt)[used].astype(np.float32), remap[F2].astype(np.int32), (C2 / cnt)[used]


def build(raw):
    import trimesh
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'raw_created': raw['created'],
                'robot_usd': _rel(raw['robot_usd']), 'assets': _rel(raw['assets']), 'frame': 'each node is in its body frame',
                'colors': 'vertex colours, linear', 'entities': {}}
    total = 0
    for ent, e in raw['entities'].items():
        body_tris = {name: sum(len(m['f']) for m in ms) for name, ms in e['bodies']}
        ent_tris = sum(body_tris.values()) or 1
        sc = trimesh.Scene()
        info = {}
        for name, meshes in e['bodies']:
            if not meshes:
                info[name] = {'triangles': 0, 'source_triangles': 0}
                continue
            Vs, Fs, Cs, off = [], [], [], 0
            for m in meshes:
                c = m['color'] if m['color'] is not None else FALLBACK.get(ent, (0.7, 0.7, 0.7))
                Vs.append(m['v'])
                Fs.append(m['f'] + off)
                Cs.append(np.tile(np.asarray(c, dtype=np.float64)[None, :3], (len(m['v']), 1)))
                off += len(m['v'])
            V, F, C = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs)
            if ent == 'robot':
                target = ROBOT_BODY_TRIS
            else:
                budget = PROP_TRIS.get(ent, OTHER_PROP_TRIS)
                target = max(400, int(budget * body_tris[name] / ent_tris))
            V2, F2, C2 = cluster_decimate(V, F, C, target)
            rgba = np.concatenate([np.round(srgb_to_linear(np.clip(C2, 0, 1)) * 255), np.full((len(C2), 1), 255)], 1)
            mesh = trimesh.Trimesh(V2, F2, vertex_colors=rgba.astype(np.uint8), process=False)
            sc.add_geometry(mesh, node_name=name, geom_name=name + '_mesh')
            srcs = sorted({m['source'] for m in meshes})
            info[name] = {'triangles': int(len(F2)), 'source_triangles': int(len(F)), 'meshes': len(meshes),
                          'colour_sources': srcs}
        path = os.path.join(OUT_DIR, f'{ent}.glb')
        if len(sc.geometry):
            data = trimesh.exchange.gltf.export_glb(sc, include_normals=False)
            with open(path, 'wb') as f:
                f.write(data)
            size = len(data)
        else:
            size = 0
        total += size
        manifest['entities'][ent] = {'kind': e['kind'], 'file': f'{ent}.glb' if size else None, 'bytes': size,
                                     'bodies': info, 'pose_check': e.get('check', {})}
        print(f'[export] {ent}.glb {size / 1e6:.2f} MB, triangles {sum(b["triangles"] for b in info.values())} '
              f'(from {sum(b["source_triangles"] for b in info.values())})', flush=True)
    manifest['total_bytes'] = total
    with open(os.path.join(OUT_DIR, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)
    print(f'[export] total {total / 1e6:.2f} MB in {OUT_DIR}', flush=True)
    return manifest


def main():
    first, _ = ap.parse_known_args()
    if first.build_only:                      # no Isaac needed
        with open(RAW, 'rb') as f:
            build(pickle.load(f))
        return 0
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    app = AppLauncher(args).app
    sys.path.insert(0, HERE)
    raw = dump_scene(args)
    os.makedirs(os.path.dirname(RAW), exist_ok=True)
    with open(RAW, 'wb') as f:
        pickle.dump(raw, f)
    build(raw)
    _ = app
    return 0


if __name__ == '__main__':
    rc = 1
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
    finally:
        print('[export] ends', flush=True)
        sys.stdout.flush()
        os._exit(rc)        # a normal Kit exit can hang and keep the GPU lock
