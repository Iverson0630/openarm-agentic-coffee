"""Simulated coffee world for the agent demo (Isaac Lab, simulation only). Import after AppLauncher.

The scene is the OpenArm v2 coffee scene with Lightwheel props (lw_coffee_scene_cfg.py) with a
layout for the coffee flow, a serving coaster and visual markers for the coffee. Tools follow the names and the
meaning of the lab's assistant tools (OpenarmGUI openarm/gui/assistant/openarm_mcp.py) where they exist, plus a few
"module" tools (find_objects, pick, place, press_button, wait) in the spirit of the lab's replayed fixed motions.

Simplifications, also stated on the page:
  * The coffee is only shown. A brown disc rises in the cup while the machine "brews". There is no liquid.
  * A grasp is assisted. The fingers close on the object by physics, then the object follows the hand rigidly
    until it is released. Friction does not hold it.
  * Object positions come from the simulator (a perfect detector), not from vision.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import compute_pose_error, quat_apply, quat_inv, quat_mul, subtract_frame_transforms

import lw_coffee_scene_cfg as S  # noqa: E402  the scene with the Lightwheel props

# ----------------------------------------------------------------------------------------------- layout
# Robot frame = world frame of the scene: origin at the base of the body column, +x forward, +y left, +z up.
# Lightwheel layout for the flow "cup under the spout, start, serve". S.LAYOUT is read when an entry is built.
S.LAYOUT.update({
    'coffee_machine': ('coffee_machine', S.MACHINE, 0.66, 0.34, -90.0),
    'kettle': ('electric_kettle', 'ElectricKettle003', 0.68, -0.48, 90.0),
    'mug_red': ('mug', 'Mug026', 0.40, 0.03, 180.0),      # handle (local +x) toward the robot
    'mug_cream': ('mug', 'Mug025', 0.50, -0.18, 180.0),
    'pitcher': ('pitcher', 'Pitcher026', 0.62, -0.10, 200.0),
    'paper_cup': ('paper_cup', 'PaperCup002', 0.44, -0.33, 0.0),
    'scale': ('digital_scale', 'DigitalScale013', 0.55, -0.33, 90.0),
})
TABLE_Z = S.TABLE_TOP_Z
SERVING_XY = (0.40, 0.40)            # coaster where a finished coffee is served
SERVING_R = 0.045
# The cup place, the outlets and the start button come from the machine's own markers (_machine_geometry).
START_BUTTON = 'Button003'            # fallback, the asset marks it with a collider named start_button
BUTTON_TIP_X = 0.0                    # grasp point is pushed to a front button's face, the fingertips reach beyond
BUTTON_TIP_Z = 0.02                   # push target above the button centre (top button): fingertips reach below
BREW_S = 10.0                         # simulated seconds of brewing
FILL_MAX = 0.75                       # final coffee level, fraction of the cup's inner height
CUPS = ('mug_red', 'mug_cream', 'paper_cup')
GRASPABLE = ('mug_red', 'mug_cream', 'paper_cup', 'pitcher')
NAMES_ZH = {'mug_red': '红色马克杯', 'mug_cream': '米白马克杯', 'paper_cup': '纸杯', 'pitcher': '奶壶',
            'scale': '电子秤', 'kettle': '电热水壶', 'coffee_machine': '咖啡机'}
# v2 hand: grasp point 13.8 cm along the hand's -z and 2.19 cm along its -x from openarm_*_ee_base_link
GRASP_OFFSET = (-0.0219, 0.0, -0.138)
FINGER_AXIS = 'y'                     # hand axis along which the fingers close (v2 URDF: finger joints at hand y +-1.8 cm)
FORWARD_PITCH_DEG = 0.0
IK_IMPL = 'isaac'                     # 'isaac' (DifferentialIKController) or 'custom' (weighted DLS, null space)
IK_ROT_WEIGHT = 0.3                   # weight of the orientation error against the position error (m vs rad)
IK_LIMIT_MARGIN_DEG = 0.0
MIN_REACH = 0.24                      # m, hand frame to shoulder. Closer, the v2 wrist (j6 +-45 deg) runs out              # 'forward' grasps point the fingers this far below horizontal (easier on the wrist)
AXIS_AT_ORIGIN = ('mug_red', 'mug_cream')   # mugs: the asset origin is the body axis, the handle points along local +x
STEP_CAP_CM = 8.0                     # the lab's per-call cap of move_grasp_point
SPEED_MAX = 0.15                      # m/s, the lab's cap of move_to
# Real-robot mode (real_bridge.py). locate needs the head camera's depth image. The lab's head camera is a stereo
# ZED Mini, so a right eye (same intrinsics, 63 mm to the right of the user's head camera, ZED Mini baseline) is added
# for locate's stereo check. R9_STEREO=0 leaves it out (locate then skips that check, see README).
STEREO_RIGHT = os.environ.get('R9_STEREO', '1') != '0'
ZED_BASELINE_M = 0.063
# The user's USD came out of the URDF importer with collider_type="convex_hull" (convert_v2_usd.py), so each curved
# v2 finger collides as one convex hull. The official OpenArm MuJoCo model splits each finger into four convex
# pieces. R9_FINGER_DECOMPOSITION=1 turns the four finger colliders into a convex decomposition in this session's
# stage before physics starts (the USD file is not touched). Off by default: the grasp failures of 2026-12-07 came from
# the soft finger mimic (RIGID_FINGER_MIMIC below), and with the rigid mimic the hulls hold a mug.
FINGER_DECOMPOSITION = os.environ.get('R9_FINGER_DECOMPOSITION', '0') == '1'
# The mimic finger of the user's USD is a soft spring (see _finger_joints). The real mode makes it rigid when it is
# switched on and the sim mode restores it. R9_RIGID_FINGER_MIMIC=1 makes it rigid from the start (both modes).
RIGID_FINGER_MIMIC = os.environ.get('R9_RIGID_FINGER_MIMIC', '0') == '1'


def _head_right_cam():
    cfg = S.base._head_cam()
    cfg.prim_path = cfg.prim_path.replace('/head_cam', '/head_cam_right')
    p = cfg.offset.pos
    cfg.offset = CameraCfg.OffsetCfg(pos=(p[0], p[1] - ZED_BASELINE_M, p[2]), rot=cfg.offset.rot,
                                     convention=cfg.offset.convention)
    cfg.update_period = 0.0
    return cfg


@configclass
class AgentCoffeeSceneCfg(S.LwCoffeeSceneWithCamerasCfg):
    """R8 scene, the coffee-flow layout above, the three onboard cameras at their native 320x240 (user's scene),
    read whenever the world renders. The head camera also gives its depth image (locate of the real-robot mode),
    and the right eye of the stereo head camera is there unless R9_STEREO=0."""

    coffee_machine: ArticulationCfg = S._articulation('coffee_machine')
    kettle: ArticulationCfg = S._articulation('kettle')
    mug_red: RigidObjectCfg = S._rigid_object('mug_red')
    mug_cream: RigidObjectCfg = S._rigid_object('mug_cream')
    pitcher: RigidObjectCfg = S._rigid_object('pitcher')
    paper_cup: RigidObjectCfg = S._rigid_object('paper_cup')
    scale: RigidObjectCfg = S._rigid_object('scale')
    cam_head_right: CameraCfg = _head_right_cam() if STEREO_RIGHT else None

    def __post_init__(self):
        for name in S.CAMERA_NAMES:
            getattr(self, name).update_period = 0.0
        if 'distance_to_image_plane' not in self.cam_head.data_types:
            self.cam_head.data_types = list(self.cam_head.data_types) + ['distance_to_image_plane']


LIVE_CAMS = ('head', 'left_wrist', 'right_wrist')            # onboard cameras, streamed to the page
CAM_SENSORS = {'head': 'cam_head', 'left_wrist': 'cam_left_wrist', 'right_wrist': 'cam_right_wrist'}
POSE_ARTICULATIONS = ('robot', 'coffee_machine', 'kettle')   # pose stream order: these bodies, then S.RIGID_PROPS


def _ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def _mat2quat(R):
    """Rotation matrix (3x3 numpy, columns = rotated axes) -> (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def hand_quat(side, pointing):
    """Hand orientation (w, x, y, z) with the fingers pointing 'down' or 'forward' (+x) and closing along world y.
    The v2 gripper points along the hand's -z. The right arm's mirrored joints want the hand turned 180 deg about
    its own z (R8: 12 cm short without it), which leaves the grasp itself unchanged."""
    if pointing == 'down':
        z = np.array([0.0, 0.0, 1.0])
    else:                       # fingers forward and FORWARD_PITCH_DEG down, hand z is the opposite direction
        a = math.radians(FORWARD_PITCH_DEG)
        z = -np.array([math.cos(a), 0.0, -math.sin(a)])
    if FINGER_AXIS == 'y':
        y = np.array([0.0, 1.0, 0.0])
        x = np.cross(y, z)
    else:
        x = np.array([0.0, 1.0, 0.0])
        y = np.cross(z, x)
    q = _mat2quat(np.stack([x, y, z], axis=1))
    if side == 'right':
        w0, x0, y0, z0 = q            # q * (0, 0, 0, 1)
        q = np.array([-z0, y0, -x0, w0])
    return tuple(float(v) for v in q)


def _slerp(q0, q1, u):
    """Spherical interpolation of two (w, x, y, z) quaternions (torch, shape (4,))."""
    d = float(torch.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / torch.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - u) * th) * q0 + math.sin(u * th) * q1) / math.sin(th)


class RefuseError(Exception):
    """A tool that refuses moves nothing. The text is the reply."""


class CoffeeWorld:
    """Owns the simulation. Every public tool method returns (text, image_paths dict).

    mode 'sim' (default): the demo's own tools (tools.py) with the simplifications above.
    mode 'real': the lab's 12 tools on a simulated bridge (real_bridge.py, real_tools.py). Joint goals from the lab's
    IK and planner, the lab server's gains, a friction grasp, a purely physical button press, no object list."""

    OVERVIEW = ((1.55, -0.95, 1.30), (0.52, 0.06, 0.66))
    FILL_MAX = FILL_MAX
    mode = 'sim'
    real = None
    # Live output follows the wall clock, not simulated time: the simulation runs at about 0.7x real time here
    # (a physics step with IK for both arms takes about 9.5 ms, a rendered frame about 13 ms more), and the page
    # should still get about 10 camera frames and 30 pose messages per second.
    FRAME_PERIOD = 0.1
    POSE_PERIOD = 1.0 / 30.0
    _next_frame = 0.0
    _next_pose = 0.0

    def __init__(self, args, image_dir, speed=1.0, overview=False):
        """overview False (default): no scene camera at all, the page draws the scene itself (3D view) and shows the
        three onboard cameras. overview True adds the 960x600 scene camera (about 1 GB more VRAM) for exports and
        videos."""
        self.args, self.image_dir, self.speed = args, image_dir, speed
        os.makedirs(image_dir, exist_ok=True)
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args.device))
        self.sim.set_camera_view(eye=self.OVERVIEW[0], target=self.OVERVIEW[1])
        self.scene = InteractiveScene(AgentCoffeeSceneCfg(num_envs=1, env_spacing=2.5))
        self.has_overview = bool(overview)
        self.overview = None
        if self.has_overview:
            self.overview = Camera(CameraCfg(
                prim_path='/World/OverviewCam', update_period=0.0, width=960, height=600, data_types=['rgb'],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, focus_distance=400.0, horizontal_aperture=20.955,
                                                 clipping_range=(0.05, 60.0)),
                offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention='world')))
        self.cams = LIVE_CAMS + (('overview',) if self.has_overview else ())
        self.finger_collider_changes = self._finger_colliders() if FINGER_DECOMPOSITION else []
        self.finger_joint_report = self._finger_joints()
        self.markers = VisualizationMarkers(VisualizationMarkersCfg(prim_path='/World/Visuals/coffee', markers={
            'coffee': sim_utils.CylinderCfg(radius=1.0, height=1.0, visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.23, 0.12, 0.05), roughness=0.25)),
            'stream': sim_utils.CylinderCfg(radius=1.0, height=1.0, visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.30, 0.16, 0.07), roughness=0.3)),
            'led_idle': sim_utils.SphereCfg(radius=0.008, visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.35, 0.05, 0.05), emissive_color=(0.2, 0.0, 0.0))),
            'led_brew': sim_utils.SphereCfg(radius=0.008, visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.1, 0.9, 0.2), emissive_color=(0.1, 1.0, 0.2))),
            'coaster': sim_utils.CylinderCfg(radius=SERVING_R, height=0.003, visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.55, 0.78, 0.55), roughness=0.6)),
        }))
        self.sim.reset()
        self._pose_overview()
        self.robot = self.scene['robot']
        self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos, self.robot.data.default_joint_vel)
        self.scene.reset()
        # one environment at the world origin: robot frame = world frame (all tools rely on this)
        assert float(self.scene.env_origins[0].abs().max()) < 1e-6, self.scene.env_origins
        self.dt = self.sim.get_physics_dt()
        self.sim_time = 0.0
        self.step_no = 0
        # live data for the page, written here and read by the HTTP thread (whole objects are swapped, never edited)
        self.live_jpegs, self.live_seq = {}, {}     # camera -> latest JPEG bytes, frame counter
        self.pose_json, self.pose_seq = None, 0     # latest pose message (bytes), counter
        self.marker_list = []
        self._wall0 = time.time()
        self.current_tool = ''
        self.log = []
        # per-arm state
        self.arm_joint_ids, self.finger_ids, self.ee_idx, self.ik = {}, {}, {}, {}
        for side in ('left', 'right'):
            self.arm_joint_ids[side], _ = self.robot.find_joints(f'openarm_{side}_joint[1-7]')
            self.finger_ids[side], _ = self.robot.find_joints(f'openarm_{side}_finger_joint.*')
            self.ee_idx[side] = self.robot.body_names.index(S.ee_body(side))
            self.ik[side] = DifferentialIKController(DifferentialIKControllerCfg(
                command_type='pose', use_relative_mode=False, ik_method='dls'), num_envs=1, device=self.sim.device)
        self.held = {'left': None, 'right': None}       # side -> (object name, relative pose)
        self.ee_target = {}
        self.grip_target = {s: self._grip_angle(s, 1.0) for s in ('left', 'right')}
        self.fill = {c: 0.0 for c in CUPS}
        self.brew = {'state': 'idle', 'start': None, 'cup': None, 'served_into': None}
        self.bounds = {k: S.local_bounds(S.lw_usd(*S.LAYOUT[k][:2])) for k in S.PROPS}
        self._machine_geometry()
        self._geo0 = self._machine_geo_copy()          # load-time geometry; dev_move_machine moves a copy of it
        self.machine_offset = (0.0, 0.0, 0.0)
        self.serving_xy = tuple(SERVING_XY)
        for side in ('left', 'right'):
            self.ee_target[side] = self._ee_pose(side)
        self.ready_ee = {s: self._ee_pose(s) for s in ('left', 'right')}
        self.snapshot_state = {}
        self.state0 = self.scene.get_state(is_relative=True)
        self.has_right_eye = 'cam_head_right' in self.scene.sensors
        d = self.robot.data                 # the user's drive values, restored when the sim mode comes back
        self._sim_gains = (d.joint_stiffness.clone(), d.joint_damping.clone(), d.joint_effort_limits.clone())
        self._button_down = False
        self._rendered_step = -1
        self._settle(0.5)

    # ------------------------------------------------------------------------------------------- geometry
    def _finger_colliders(self):
        """Convex decomposition for the finger links' colliders (see FINGER_DECOMPOSITION). Instanced prims under
        the finger links are made editable in this session first. Returns what was changed."""
        import omni.usd
        from pxr import PhysxSchema, Usd, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        changes = []
        for side in ('left', 'right'):
            for i in (1, 2):
                link = stage.GetPrimAtPath(f'/World/envs/env_0/Robot/openarm_{side}_ee_link{i}')
                if not link or not link.IsValid():
                    continue
                for _ in range(4):                       # nested instances: undo them level by level
                    inst = [p for p in Usd.PrimRange(link) if p.IsInstance()]
                    if not inst:
                        break
                    for p in inst:
                        p.SetInstanceable(False)
                for p in Usd.PrimRange(link):
                    if not p.HasAPI(UsdPhysics.CollisionAPI) or not p.HasAPI(UsdPhysics.MeshCollisionAPI):
                        continue
                    attr = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr()
                    before = attr.Get()
                    attr.Set('convexDecomposition')
                    cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
                    cd.CreateMaxConvexHullsAttr(8)
                    cd.CreateHullVertexLimitAttr(64)
                    cd.CreateVoxelResolutionAttr(500000)
                    cd.CreateShrinkWrapAttr(True)
                    changes.append({'prim': str(p.GetPath()), 'before': str(before), 'after': 'convexDecomposition'})
        print(f'[R9] finger colliders: {len(changes)} set to convex decomposition', flush=True)
        return changes

    def _finger_joints(self):
        """The v2 gripper is one motor with geared fingers. The user's USD has a drive on finger_joint1 only, and
        finger_joint2 carries PhysxMimicJointAPI:rotX (gearing -1) that the URDF importer made compliant (natural
        frequency 25 rad/s, damping ratio 0.005), a spring so weak that finger 2 squeezes nothing (2026-12-07 tests,
        README). The real-robot mode makes the mimic rigid (natural frequency 0 = rigid in PhysX) when it is switched
        on, as the gear is, and the sim mode puts the user's values back (set_finger_mimic). The sim mode's stiff finger
        drive (2000 N m/rad) became unstable with the rigid mimic (smoke test of 2026-12-07), so the sim mode keeps the
        user's spring. Records the user's values. R9_RIGID_FINGER_MIMIC=1 makes it rigid from the start."""
        import omni.usd
        from pxr import Usd, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        out, self._mimic0 = {}, {}
        root = stage.GetPrimAtPath('/World/envs/env_0/Robot')
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if p.IsA(UsdPhysics.Joint) and 'finger_joint' in p.GetName():
                attrs = {a.GetName(): str(a.Get()) for a in p.GetAttributes()
                         if 'mimic' in a.GetName().lower() or 'drive' in a.GetName() or a.GetName().startswith('physics:axis')}
                rec = {'schemas': [str(s) for s in p.GetAppliedSchemas()], 'attrs': attrs}
                nf = p.GetAttribute('physxMimicJoint:rotX:naturalFrequency')
                if nf and nf.IsValid() and not p.IsInstanceProxy():
                    self._mimic0[str(p.GetPath())] = (float(nf.Get()),
                                                      float(p.GetAttribute('physxMimicJoint:rotX:dampingRatio').Get()))
                out[str(p.GetPath())] = rec
        print('[R9] finger joints: ' + json.dumps(out), flush=True)
        if RIGID_FINGER_MIMIC:
            self.set_finger_mimic(True)
        return out

    def set_finger_mimic(self, rigid):
        """Rigid gear (real mode) or the user's spring (sim mode) between the two fingers of each hand. Written to
        this session's stage, omni.physx takes the change over while the simulation runs."""
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        for path, (nf0, dr0) in getattr(self, '_mimic0', {}).items():
            p = stage.GetPrimAtPath(path)
            p.GetAttribute('physxMimicJoint:rotX:naturalFrequency').Set(0.0 if rigid else nf0)
            p.GetAttribute('physxMimicJoint:rotX:dampingRatio').Set(0.0 if rigid else dr0)
        self.finger_mimic_rigid = bool(rigid)

    def _machine_geometry(self):
        """Read the machine's own markers from the stage (probe of 2026-12-04, DOCS/probe/probe.json). The Lightwheel
        asset carries sites receptacle_place_site (where a cup stands) and coffee_liquid_left/right (the two
        outlets). The button bodies share the root frame, so a button's place is the box of its visual mesh, and the
        start button is the one whose collider is named start_button (Button003 on CoffeeMachine047)."""
        import omni.usd
        from pxr import Usd, UsdGeom
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath('/World/envs/env_0/CoffeeMachine')
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        xf = UsdGeom.XformCache(Usd.TimeCode.Default())
        sites, boxes, start = {}, {}, None
        for prim in Usd.PrimRange(root):
            name = prim.GetName()
            path = str(prim.GetPath())
            if '/Sites/' in path:
                sites[name] = np.array(xf.GetLocalToWorldTransform(prim).ExtractTranslation())
            if name == 'start_button':
                start = next((p for p in path.split('/') if 'Button' in p and '_' in p), None)
            if prim.IsA(UsdGeom.Mesh) and '/Visuals/' in path:
                r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not r.IsEmpty():
                    boxes[name] = (np.array(r.GetMin()), np.array(r.GetMax()))
        self.sites = sites
        self.button_boxes = {k.split('_')[-1]: v for k, v in boxes.items() if 'Button' in k}
        self.start_button = start.split('_')[-1] if start else START_BUTTON
        tray = next((v for k, v in boxes.items() if k.endswith('Lid003')), None)
        self.tray_z = float(tray[1][2]) if tray is not None else TABLE_Z + 0.012
        if 'receptacle_place_site' in sites:
            self.spout_xy = sites['receptacle_place_site'][:2].copy()
        else:
            lo, hi = self.bounds['coffee_machine']
            self.spout_xy = np.array([0.66 - (hi[1] - lo[1]) / 2 + 0.06, 0.34])
        outs = [sites[k] for k in ('coffee_liquid_left', 'coffee_liquid_right') if k in sites]
        self.outlets = outs or [np.array([self.spout_xy[0], self.spout_xy[1], self.tray_z + 0.15])]
        self.spout_z = float(np.mean([o[2] for o in self.outlets]))
        m = self.scene['coffee_machine']
        self.button_joints = {n.split('_')[0]: i for i, n in enumerate(m.joint_names) if 'Button' in n}
        b = self.button_boxes.get(self.start_button)
        # The start light (our marker, not part of the asset) sits 1.5 cm to the robot's right of the right-hand button,
        # where the head camera sees it (2026-12-07; it was 10 cm left of the start button, outside the head camera's
        # view, so no picture could show whether the machine brews)
        b2 = self.button_boxes.get('Button002')
        if b2 is not None:
            self.led_pos = np.array([b2[0][0] - 0.003, b2[0][1] - 0.015, (b2[0][2] + b2[1][2]) / 2])
        else:
            self.led_pos = (np.array([b[0][0] - 0.003, b[1][1] + 0.10, (b[0][2] + b[1][2]) / 2]) if b is not None
                            else np.array([0.55, 0.42, 0.83]))

    def button_pos(self, name=None):
        """Centre of a button's front face (robot frame)."""
        name = name or self.start_button
        if name not in self.button_boxes:
            raise RefuseError(f'NOT DONE: no button {name}. Buttons: {sorted(self.button_boxes)}')
        lo, hi = self.button_boxes[name]
        return np.array([lo[0], (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2])

    def _obj_world(self, name):
        d = self.scene[name].data
        return d.root_pos_w[0].cpu().numpy(), d.root_quat_w[0].cpu().numpy()

    def _obj_bottom_top(self, name):
        """Bottom centre and top height of an object in the robot frame (from its local bounding box)."""
        p, q = self._obj_world(name)
        lo, hi = self.bounds[name]
        qt = torch.tensor(q, dtype=torch.float32, device=self.sim.device).unsqueeze(0)
        bottom = p + quat_apply(qt, torch.tensor([[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]],
                                                 dtype=torch.float32, device=self.sim.device))[0].cpu().numpy()
        return bottom, bottom[2] + (hi[2] - lo[2])

    def _size(self, name):
        lo, hi = self.bounds[name]
        return [hi[i] - lo[i] for i in range(3)]

    # ------------------------------------------------------------------------------------------- arm helpers
    def _ee_pose(self, side):
        d = self.robot.data
        ee = d.body_pose_w[:, self.ee_idx[side]]
        root = d.root_pose_w
        p, q = subtract_frame_transforms(root[:, 0:3], root[:, 3:7], ee[:, 0:3], ee[:, 3:7])
        return p[0].clone(), q[0].clone()

    def grasp_point(self, side):
        p, q = self._ee_pose(side)
        off = torch.tensor([GRASP_OFFSET], dtype=torch.float32, device=self.sim.device)
        return (p + quat_apply(q.unsqueeze(0), off)[0]).cpu().numpy()

    def _ee_from_grasp(self, side, gp, quat=None):
        """Hand pose for a grasp point. quat None keeps the hand's current target orientation."""
        q = self.ee_target[side][1] if quat is None else torch.tensor(quat, dtype=torch.float32, device=self.sim.device)
        off = torch.tensor([GRASP_OFFSET], dtype=torch.float32, device=self.sim.device)
        p = torch.tensor(gp, dtype=torch.float32, device=self.sim.device) - quat_apply(q.unsqueeze(0), off)[0]
        return p, q

    def _grip_angle(self, side, frac):
        o = S.base.SPEC['gripper_open'][side]
        return o * float(min(max(frac, 0.0), 1.0))

    def open_fraction(self, side):
        q = self.robot.data.joint_pos[0, self.finger_ids[side]].mean().item()
        return q / S.base.SPEC['gripper_open'][side]

    def _reach_check(self, side, gp, quat=None):
        if gp[2] < TABLE_Z + 0.01:
            raise RefuseError(f'NOT DONE: target z {gp[2]:.3f} m is below the table top ({TABLE_Z:.3f} m) + 1 cm')
        shoulder = np.array([0.0, 0.18 if side == 'left' else -0.18, 0.70])
        ee, _ = self._ee_from_grasp(side, gp, quat)
        dist = float(np.linalg.norm(ee.cpu().numpy() - shoulder))
        if dist < MIN_REACH:
            raise RefuseError(f'NOT DONE: target ({gp[0]:.3f}, {gp[1]:.3f}, {gp[2]:.3f}) m would bring the {side} hand too '
                              f'close to the body (hand {dist:.2f} m from the shoulder, minimum {MIN_REACH} m). Nothing moved.')
        if dist > 0.62 or gp[0] < 0.25:
            raise RefuseError(f'NOT DONE: target ({gp[0]:.3f}, {gp[1]:.3f}, {gp[2]:.3f}) m is out of reach of the {side} '
                              f'arm (hand {dist:.2f} m from the shoulder, limit 0.62 m). Nothing moved.')
        if side == 'left' and gp[1] < -0.22 or side == 'right' and gp[1] > 0.22:
            raise RefuseError(f'NOT DONE: y = {gp[1]:.3f} m is too far across for the {side} arm (limit 0.22 m past the '
                              f'middle). Use the other arm. Nothing moved.')

    # ------------------------------------------------------------------------------------------- stepping
    def _physics_step(self, render):
        if self.mode == 'real' and self.real is not None:
            self.real.control_step(self.dt)       # the lab server's setpoint ramp, gains and gripper law
        else:
            jm = getattr(self, 'joint_mode', {})
            for side in ('left', 'right'):
                jids = self.arm_joint_ids[side]
                if jm.get(side) is not None:          # joint-space move (back to the ready posture)
                    self.robot.set_joint_position_target(jm[side].unsqueeze(0), joint_ids=jids)
                else:
                    self.robot.set_joint_position_target(self._ik_step(side).unsqueeze(0), joint_ids=jids)
                fid = self.finger_ids[side]
                self.robot.set_joint_position_target(torch.full((1, len(fid)), self.grip_target[side],
                                                                device=self.sim.device), joint_ids=fid)
            self._carry()
        self.scene.write_data_to_sim()
        if render:
            S.update_wrist_cameras(self.scene, self.robot)
        self.sim.step(render=render)
        self.scene.update(self.dt)
        self.sim_time += self.dt
        self.step_no += 1
        if self.mode == 'real':
            self._button_check()
        self._brew_update()

    # ------------------------------------------------------------------------------------------- real-robot mode
    def set_mode(self, mode, seed=None, locate_error_cm=2.0, reset=True, grip_tau_max=None):
        """Switch between the demo's own tools ('sim') and the lab's tools on a simulated bridge ('real'). The scene
        goes back to its start (a held cup would otherwise change physics in mid-air). Returns the real mode's
        settings."""
        import random
        if mode not in ('sim', 'real'):
            raise ValueError(f'unknown mode {mode!r}')
        if mode == 'real':
            import real_bridge
            if seed is None:
                seed = random.SystemRandom().randrange(1, 10 ** 6)
            if self.real is None:
                self.real = real_bridge.RealBridge(self, seed=seed, locate_error_cm=locate_error_cm)
            else:
                self.real.set_locate(seed, locate_error_cm)
            if grip_tau_max is not None:        # the GUI's grip-force setting (server: 0.3 .. 3.0 N m, default 1.5)
                self.real.grip_tau_max = min(max(float(grip_tau_max), 0.3), 3.0)
            self.mode = 'real'
            self.set_finger_mimic(True)
            self.real.apply_gains()
        else:
            st, dm, ef = self._sim_gains
            self.robot.write_joint_stiffness_to_sim(st)
            self.robot.write_joint_damping_to_sim(dm)
            self.robot.write_joint_effort_limit_to_sim(ef)
            if self.real is not None:
                self.real.set_finger_friction(None)          # the user's scene again (PhysX default material)
            self.set_finger_mimic(RIGID_FINGER_MIMIC)        # the user's finger spring again
            self.mode = 'sim'
        if reset:
            self.reset()
        return self.mode_info()

    def mode_info(self):
        out = {'mode': self.mode, 'stereo_right_eye': self.has_right_eye}
        if self.real is not None and self.mode == 'real':
            out.update(locate_error_cm=self.real.locate_error_cm, seed=self.real.seed,
                       locate_reported_rms_mm=self.real.locate_reported_rms_mm, grip_tau_max=self.real.grip_tau_max)
        return out

    def button_travel(self):
        """Travel of the start button (m) along its prismatic joint, 0 .. 0.002."""
        m = self.scene['coffee_machine']
        j = self.button_joints.get(self.start_button)
        return 0.0 if j is None else float(m.data.joint_pos[0, j])

    def _button_check(self):
        """Real mode: the machine starts when a finger pushes the start button through 75 % of its 2 mm travel
        (a rising edge, the button must come back below half its travel before the next press counts)."""
        m = self.scene['coffee_machine']
        j = self.button_joints.get(self.start_button)
        if j is None:
            return
        travel = float(m.data.joint_pos[0, j])
        upper = float(m.data.joint_pos_limits[0, j, 1])
        self.button_peak = max(getattr(self, 'button_peak', 0.0), travel)     # largest travel in the current tool call
        if not self._button_down and travel >= 0.75 * upper:
            self._button_down = True
            if self.brew['state'] != 'brewing':
                self.brew = {'state': 'brewing', 'start': self.sim_time, 'cup': self.cup_under_spout(),
                             'served_into': None, 'pressed_by': 'finger', 'start_travel_mm': round(travel * 1000, 3)}
        elif self._button_down and travel < 0.5 * upper:
            self._button_down = False

    def scale_grams(self, noise=True):
        """Simulated reading of the pocket scale: the masses of the loose props that rest on its platform (bottom within
        -0.5..+1.2 cm of the platform, axis inside the platform's footprint), in grams, with 0.5 g noise and 1 g steps.
        A sensor of this coffee corner for the harness (the lab's tools have none)."""
        if not hasattr(self, '_prop_mass'):
            self._prop_mass = {}
            for name in ('mug_red', 'mug_cream', 'paper_cup', 'pitcher'):
                try:
                    self._prop_mass[name] = float(self.scene[name].root_physx_view.get_masses()[0].sum())
                except Exception:
                    self._prop_mass[name] = 0.0
            self._scale_rng = np.random.default_rng(20261207)
        p, q = self._obj_world('scale')
        lo, hi = self.bounds['scale']
        _b, top = self._obj_bottom_top('scale')
        qt = torch.tensor(q, dtype=torch.float32, device=self.sim.device).unsqueeze(0)
        grams = 0.0
        for name, mass in self._prop_mass.items():
            bottom, _t = self._obj_bottom_top(name)
            ax = self.body_axis_xy(name) if name in CUPS else bottom[:2]
            rel = torch.tensor([[ax[0] - p[0], ax[1] - p[1], 0.0]], dtype=torch.float32, device=self.sim.device)
            loc = quat_apply(quat_inv(qt), rel)[0].cpu().numpy()
            inside = lo[0] + 0.01 <= loc[0] <= hi[0] - 0.01 and lo[1] + 0.01 <= loc[1] <= hi[1] - 0.01
            if inside and top - 0.005 <= bottom[2] <= top + 0.012:
                grams += mass * 1000.0
        if noise:
            grams = max(0.0, round(grams + float(self._scale_rng.normal(0.0, 0.5))))
        return grams

    physics_failures = 0

    def recover(self):
        """After a physics failure (NaN poses): count it and put the scene back to its start."""
        self.physics_failures += 1
        try:
            self.reset()
        except Exception:
            import traceback
            traceback.print_exc()

    def harness_truth(self):
        """Ground truth for the harness runner and the checker's hidden comparison. Never shown to the agent."""
        if self.real is not None:
            t = self.real.truth()
        else:
            t = {'objects': {}, 'brew': dict(self.brew), 'fill_percent': {c: round(self.fill[c] / FILL_MAX * 100) for c in CUPS}}
            for name in ('mug_red', 'mug_cream', 'paper_cup', 'pitcher', 'scale', 'kettle'):
                bottom, top = self._obj_bottom_top(name)
                t['objects'][name] = {'bottom_m': [round(float(v), 4) for v in bottom], 'top_z_m': round(float(top), 4),
                                      'tilt_deg': round(self.tilt_deg(name), 1)}
        for c in CUPS:                     # body radius (the smaller half-extent; the handle widens the other) and height
            if c in t.get('objects', {}):
                sx, sy, sz = self._size(c)
                t['objects'][c]['radius_m'] = round(float(min(sx, sy)) / 2, 4)
                t['objects'][c]['height_m'] = round(float(sz), 4)
        sb, stop = self._obj_bottom_top('scale')
        t.update(mode=self.mode, table_z=TABLE_Z, scale_top_z=round(float(stop), 4),
                 scale_center_xy=[round(float(v), 4) for v in sb[:2]], spout_xy=[round(float(v), 4) for v in self.spout_xy],
                 tray_z=round(float(self.tray_z), 4), coaster=[self.serving_xy[0], self.serving_xy[1], SERVING_R],
                 machine_offset=[round(float(v), 4) for v in self.machine_offset],
                 scale_g_true=round(self.scale_grams(noise=False), 1), sim_time_s=round(self.sim_time, 3),
                 physics_failures=self.physics_failures)
        return t

    def tilt_deg(self, name):
        """Angle between an object's up axis and the world's up axis."""
        _p, q = self._obj_world(name)
        qt = torch.tensor(q, dtype=torch.float32, device=self.sim.device).unsqueeze(0)
        up = quat_apply(qt, torch.tensor([[0.0, 0.0, 1.0]], device=self.sim.device))[0].cpu().numpy()
        return math.degrees(math.acos(max(-1.0, min(1.0, float(up[2])))))

    def render_fresh(self):
        """Pictures of the current physics state: render as snapshot() does (4 renders flush the RTX pipeline), at
        most once per physics step, and mark the camera buffers outdated so the next read takes the new frame."""
        if self._rendered_step == self.step_no:
            return
        self._update_markers()
        S.update_wrist_cameras(self.scene, self.robot)
        for _ in range(4):
            self.sim.render()
        for name in list(CAM_SENSORS.values()) + (['cam_head_right'] if self.has_right_eye else []):
            self.scene[name].update(0.0)
        self._rendered_step = self.step_no

    def _cam_sensor(self, cam):
        return self.scene['cam_head_right'] if cam == 'head_right' else self._sensor(cam)

    def cam_rgb(self, cam):
        return np.ascontiguousarray(self._cam_sensor(cam).data.output['rgb'][0, ..., :3].cpu().numpy())

    def cam_depth(self, cam='head'):
        return self._cam_sensor(cam).data.output['distance_to_image_plane'][0, ..., 0].cpu().numpy()

    def cam_pose(self, cam):
        """(intrinsics 3x3, position, rotation of the ROS camera frame: x right, y down, z forward) in the world."""
        s = self._cam_sensor(cam)
        K = s.data.intrinsic_matrices[0].cpu().numpy()
        p = s.data.pos_w[0].cpu().numpy()
        w, x, y, z = [float(v) for v in s.data.quat_w_ros[0].cpu().numpy()]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return K, p, R

    def cam_size(self, cam):
        s = self._cam_sensor(cam)
        return int(s.cfg.height), int(s.cfg.width)

    def dev_probe(self, steps=0, mug_force=None):
        """Development only (never a tool): finger joints, the forces PhysX applies along them, the red mug.
        mug_force [fx, fy, fz] (N, world) pushes on the red mug during these steps (grip test)."""
        out = []
        mug = self.scene['mug_red']
        if mug_force is not None:
            f = torch.tensor([[list(map(float, mug_force))]], dtype=torch.float32, device=self.sim.device)
            mug.set_external_force_and_torque(f, torch.zeros_like(f), is_global=True)
        for k in range(max(1, int(steps) + 1)):
            if k:
                self.run(self.dt)
            rb = self.robot
            q = rb.data.joint_pos[0].cpu().numpy()
            dq = rb.data.joint_vel[0].cpu().numpy()
            try:
                jf = rb.root_physx_view.get_dof_projected_joint_forces()[0].cpu().numpy()
            except Exception:
                jf = np.full(len(q), np.nan)
            fing = {n: (round(float(q[i]), 4), round(float(dq[i]), 3), round(float(jf[i]), 3))
                    for i, n in enumerate(rb.joint_names) if 'finger' in n}
            p, qq = self._obj_world('mug_red')
            v = self.scene['mug_red'].data.root_lin_vel_w[0].cpu().numpy()
            out.append({'t': round(self.sim_time, 3), 'fingers_q_dq_force': fing, 'mug_pos': [round(float(x), 4) for x in p],
                        'mug_vel': [round(float(x), 3) for x in v], 'stiffness': [round(float(x), 3) for x in
                        rb.data.joint_stiffness[0, self.finger_ids['left']].cpu().numpy()],
                        'effort_limit': [round(float(x), 3) for x in rb.data.joint_effort_limits[0, self.finger_ids['left']].cpu().numpy()],
                        'target': [round(float(x), 3) for x in rb.data.joint_pos_target[0, self.finger_ids['left']].cpu().numpy()]})
        if mug_force is not None:
            z = torch.zeros((1, 1, 3), dtype=torch.float32, device=self.sim.device)
            mug.set_external_force_and_torque(z, z, is_global=True)
        return out

    def dev_finger_test(self, side, openings, steps, mug_force=None, gains=None):
        """Development only: hold the two finger joints of one hand at fixed openings (rad, >= 0 open) for some
        steps, bypassing the gear emulation, and log them (dev_probe). gains [[k1, k2], [d1, d2], [e1, e2]] are
        written for the test and kept (the next set_mode writes the mode's own)."""
        if gains is not None:
            f = self.finger_ids[side]
            dev = self.sim.device
            self.robot.write_joint_stiffness_to_sim(torch.tensor([gains[0]], dtype=torch.float32, device=dev), joint_ids=f)
            self.robot.write_joint_damping_to_sim(torch.tensor([gains[1]], dtype=torch.float32, device=dev), joint_ids=f)
            self.robot.write_joint_effort_limit_to_sim(torch.tensor([gains[2]], dtype=torch.float32, device=dev), joint_ids=f)
        self.real.finger_override = (side, [float(v) for v in openings])
        try:
            return self.dev_probe(steps, mug_force)
        finally:
            self.real.finger_override = None

    def dev_view(self, eye, target, tag='devview'):
        """Development only: the scene camera (--overview 1) looking from eye at target, one rendered picture."""
        if self.overview is None:
            raise RefuseError('no scene camera, start with --overview 1')
        self.overview.set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32, device=self.sim.device),
                                                torch.tensor([target], dtype=torch.float32, device=self.sim.device))
        S.update_wrist_cameras(self.scene, self.robot)
        for _ in range(4):
            self.sim.render()
        self.overview.update(0.0)
        path = os.path.join(self.image_dir, f'{tag}.jpg')
        self._frame('overview').save(path, quality=92)
        self._overview_posed = False          # the next snapshot puts the scene camera back
        return path

    def _machine_geo_copy(self):
        import copy
        return {'sites': copy.deepcopy(self.sites), 'button_boxes': copy.deepcopy(self.button_boxes),
                'spout_xy': np.array(self.spout_xy, float), 'outlets': [np.array(o, float) for o in self.outlets],
                'led_pos': np.array(self.led_pos, float), 'root': self._obj_world('coffee_machine'),
                'clear': None}

    def _apply_machine_geo(self, dx, dy, dyaw_deg):
        """Machine geometry (sites, buttons, spout, outlets, light, the tank's no-measure boxes) moved rigidly from the
        load-time copy: rotated by dyaw about the vertical through the machine's root, then shifted by (dx, dy)."""
        g = self._geo0
        p0 = np.asarray(g['root'][0], float)
        a = math.radians(dyaw_deg)
        R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        t = np.array([dx, dy, 0.0])
        f = lambda X: R @ (np.asarray(X, float) - p0) + p0 + t           # noqa: E731

        def box(lo, hi):
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            moved = np.array([f(c) for c in corners])
            return moved.min(0), moved.max(0)
        self.sites = {k: f(v) for k, v in g['sites'].items()}
        self.button_boxes = {k: box(*v) for k, v in g['button_boxes'].items()}
        sp = f([g['spout_xy'][0], g['spout_xy'][1], 0.0])
        self.spout_xy = sp[:2]
        self.outlets = [f(o) for o in g['outlets']]
        self.led_pos = f(g['led_pos'])
        if getattr(self, 'real', None) is not None:
            if g['clear'] is None:
                g['clear'] = [(np.array(lo), np.array(hi)) for lo, hi in self.real._clear_tank]
            self.real._clear_tank = [box(lo, hi) for lo, hi in g['clear']]
        self.machine_offset = (float(dx), float(dy), float(dyaw_deg))

    def dev_move_machine(self, dx, dy, dyaw_deg=0.0):
        """Development only (changed-scene layouts, never a tool): move the coffee machine from where it was loaded,
        shifted by (dx, dy) m and turned by dyaw degrees about its vertical axis, and move its geometry with it."""
        from isaaclab.utils.math import quat_mul
        p0, q0 = self._geo0['root']
        a = math.radians(float(dyaw_deg))
        qz = torch.tensor([[math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]], dtype=torch.float32, device=self.sim.device)
        q = quat_mul(qz, torch.tensor([q0], dtype=torch.float32, device=self.sim.device))
        p = torch.tensor([[p0[0] + float(dx), p0[1] + float(dy), p0[2]]], dtype=torch.float32, device=self.sim.device)
        m = self.scene['coffee_machine']
        m.write_root_pose_to_sim(torch.cat([p, q], dim=1))
        m.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.sim.device))
        self._apply_machine_geo(dx, dy, dyaw_deg)
        self.run(0.3)
        return {'root': [round(float(v), 4) for v in self._obj_world('coffee_machine')[0]],
                'spout_xy': [round(float(v), 4) for v in self.spout_xy],
                'start_button_face_m': [round(float(v), 4) for v in self.button_pos()]}

    def dev_set_coaster(self, x, y):
        """Development only (random layouts): where the serving coaster lies on the table."""
        self.serving_xy = (float(x), float(y))
        self._update_markers()
        return list(self.serving_xy)

    def dev_set_pose(self, name, x, y, yaw_deg=0.0):
        """Development only (reference_real.py, never a tool): stand a loose prop at (x, y) on the table."""
        if name not in S.RIGID_PROPS:
            raise RefuseError(f'unknown prop {name}')
        usd = S.lw_usd(*S.LAYOUT[name][:2])
        base_yaw = S.LAYOUT[name][4]
        pos, rot = S.on_table(usd, float(x), float(y), base_yaw + float(yaw_deg))
        pose = torch.tensor([list(pos) + list(rot)], dtype=torch.float32, device=self.sim.device)
        self.scene[name].write_root_pose_to_sim(pose)
        self.scene[name].write_root_velocity_to_sim(torch.zeros((1, 6), device=self.sim.device))
        self.run(0.5)
        bottom, _top = self._obj_bottom_top(name)
        return [round(float(v), 4) for v in bottom]

    def _ik_step(self, side):
        if IK_IMPL == 'isaac':
            return self._ik_step_isaac(side)
        return self._ik_step_custom(side)

    def _ik_step_isaac(self, side):
        """Isaac Lab's DifferentialIKController (dls), with the joint targets kept inside the limits."""
        p, q = self.ee_target[side]
        ik, jids = self.ik[side], self.arm_joint_ids[side]
        ik.set_command(torch.cat([p, q]).unsqueeze(0))
        jac_idx = self.ee_idx[side] - 1 if self.robot.is_fixed_base else self.ee_idx[side]
        jac = self.robot.root_physx_view.get_jacobians()[:, jac_idx, :, jids]
        ee = self.robot.data.body_pose_w[:, self.ee_idx[side]]
        root = self.robot.data.root_pose_w
        pb, qb = subtract_frame_transforms(root[:, 0:3], root[:, 3:7], ee[:, 0:3], ee[:, 3:7])
        q_des = ik.compute(pb, qb, jac, self.robot.data.joint_pos[:, jids])[0]
        lim = self.robot.data.soft_joint_pos_limits[0, jids]
        margin = math.radians(IK_LIMIT_MARGIN_DEG)
        return torch.clamp(q_des, lim[:, 0] + margin, lim[:, 1] - margin)

    def _ik_step_custom(self, side):
        """One damped least-squares step toward the hand target. The arm's spare degree of freedom pulls the joints
        toward the ready posture (elbow bent), and the joint targets stay 3 deg inside the limits. Isaac Lab's
        DifferentialIKController has neither and walked the v2 arm into its limits (j3 90, j4 0, j6 -45 deg)."""
        p_t, q_t = self.ee_target[side]
        jids = self.arm_joint_ids[side]
        jac_idx = self.ee_idx[side] - 1 if self.robot.is_fixed_base else self.ee_idx[side]
        J = self.robot.root_physx_view.get_jacobians()[0, jac_idx, :, jids]
        ee = self.robot.data.body_pose_w[0, self.ee_idx[side]]
        pe, re = compute_pose_error(ee[0:3].unsqueeze(0), ee[3:7].unsqueeze(0), p_t.unsqueeze(0), q_t.unsqueeze(0),
                                    rot_error_type='axis_angle')
        # orientation weighted down: position wins when the wrist (j6 only +-45 deg) cannot give both
        w = torch.tensor([1.0, 1.0, 1.0, IK_ROT_WEIGHT, IK_ROT_WEIGHT, IK_ROT_WEIGHT], device=J.device)
        e = torch.cat([pe, re], dim=1)[0] * w
        J = J * w.unsqueeze(1)
        lam = 0.02
        eye6 = torch.eye(6, device=J.device)
        q = self.robot.data.joint_pos[0, jids]
        if not hasattr(self, 'q_rest'):
            self.q_rest = {s: self.robot.data.default_joint_pos[0, self.arm_joint_ids[s]].clone() for s in ('left', 'right')}
        lim = self.robot.data.soft_joint_pos_limits[0, jids]
        margin = math.radians(IK_LIMIT_MARGIN_DEG)
        lo, hi = lim[:, 0] + margin, lim[:, 1] - margin
        blocked = torch.zeros(len(jids), dtype=torch.bool, device=J.device)
        for _ in range(3):        # active set: a joint at its limit that would go further is taken out, the rest solve
            Jb = J.clone()
            Jb[:, blocked] = 0.0
            Jp = Jb.T @ torch.linalg.solve(Jb @ Jb.T + lam * lam * eye6, eye6)
            null = (torch.eye(len(jids), device=J.device) - Jp @ Jb) @ (0.002 * (self.q_rest[side] - q))
            dq = Jp @ e + null
            new = ((q <= lo + 1e-3) & (dq < 0)) | ((q >= hi - 1e-3) & (dq > 0))
            if not bool((new & ~blocked).any()):
                break
            blocked = blocked | new
        dq = torch.where(blocked, torch.zeros_like(dq), torch.clamp(dq, -0.03, 0.03))
        return torch.clamp(q + dq, lo, hi)

    def to_ready_joints(self, side, duration=1.5):
        """Joint-space move to the ready posture (no IK). Used to recover from a poor arm configuration."""
        if not hasattr(self, 'q_rest'):
            self.q_rest = {s: self.robot.data.default_joint_pos[0, self.arm_joint_ids[s]].clone() for s in ('left', 'right')}
        self.joint_mode = getattr(self, 'joint_mode', {})
        q0 = self.robot.data.joint_pos[0, self.arm_joint_ids[side]].clone()
        n = int(duration / self.dt)
        for i in range(1, n + 1):
            self.joint_mode[side] = q0 + _ease(i / n) * (self.q_rest[side] - q0)
            self.run(self.dt)
        self.run(0.3)
        self.joint_mode[side] = None
        self.ee_target[side] = self._ee_pose(side)

    def _carry(self):
        """Held objects follow their hand rigidly (assisted grasp). Pinned objects stay where they were let go."""
        for k, pose in getattr(self, 'pinned', {}).items():
            self.scene[k].write_root_pose_to_sim(pose)
            self.scene[k].write_root_velocity_to_sim(torch.zeros((1, 6), device=self.sim.device))
        for side, h in self.held.items():
            if h is None:
                continue
            name, rel_p, rel_q = h[:3]
            d = self.robot.data
            ee = d.body_pose_w[:, self.ee_idx[side]]
            p = ee[:, 0:3] + quat_apply(ee[:, 3:7], rel_p)
            q = h[3] if len(h) > 3 else quat_mul(ee[:, 3:7], rel_q)    # the cup stays upright as it was grasped
            obj = self.scene[name]
            obj.write_root_pose_to_sim(torch.cat([p, q], dim=1))
            obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.sim.device))

    def run(self, seconds, live=True):
        n = max(1, int(round(seconds / self.dt)))
        tm = self._timing()
        for i in range(n):
            render = live and self._due('_next_frame', self.FRAME_PERIOD)
            t0 = time.perf_counter()
            self._physics_step(render)
            t1 = time.perf_counter()
            tm['render_step' if render else 'physics_step'] += [1, t1 - t0]
            if render:
                self._update_markers()
                self._grab_cams()
                tm['frames_out'] += [1, time.perf_counter() - t1]
            if self._due('_next_pose', self.POSE_PERIOD):
                t2 = time.perf_counter()
                self._grab_poses()
                tm['poses_out'] += [1, time.perf_counter() - t2]
            self._pace()

    def _due(self, attr, period):
        """True once per `period` wall seconds (on a fixed grid, without catching up after a long step)."""
        now = time.time()
        nxt = getattr(self, attr)
        if now < nxt:
            return False
        setattr(self, attr, nxt + period if nxt + period > now else now + period)
        return True

    def _timing(self):
        """Mean milliseconds per physics step, per rendered step, per frame and pose output over the last ~10 s of
        wall time, plus the real-time factor (simulated / wall seconds). Shown in /state as 'timing'."""
        import collections

        class Acc(collections.defaultdict):
            def __init__(self):
                super().__init__(lambda: np.zeros(2))
        tm = getattr(self, '_tm', None)
        now = time.time()
        if tm is None or now - self._tm_t0 >= 10.0:
            if tm is not None:
                wall = now - self._tm_t0
                self.timing_last = {k: round(1000 * v[1] / max(1, v[0]), 2) for k, v in tm.items()}
                self.timing_last.update({f'{k}_count': int(v[0]) for k, v in tm.items()},
                                        rt_factor=round((self.sim_time - self._tm_sim0) / wall, 3),
                                        window_s=round(wall, 1))
            self._tm, self._tm_t0, self._tm_sim0 = Acc(), now, self.sim_time
        return self._tm

    def _settle(self, seconds):
        self.run(seconds, live=True)

    def _pace(self):
        """Keep simulated time at most `speed` times faster than the wall clock."""
        ahead = self.sim_time / self.speed - (time.time() - self._wall0)
        if ahead > 0.002:
            time.sleep(min(ahead, 0.05))
        elif ahead < -1.0:          # fell behind (rendering): do not try to catch up later
            self._wall0 = time.time() - self.sim_time / self.speed

    def idle(self, wall_s=0.05):
        """Called when no tool runs: the world keeps going in real time (the machine keeps brewing)."""
        self.run(max(self.dt, wall_s * self.speed), live=True)

    # ------------------------------------------------------------------------------------------- motions
    def _move(self, targets, speed=0.10, gripper=None, quats=None):
        """targets: side -> grasp point (3,) in the robot frame. Smooth straight lines, both arms together.
        quats: side -> hand orientation at the end (default: keep the current one)."""
        quats = quats or {}
        for side, gp in targets.items():
            self._reach_check(side, gp, quats.get(side))
        start = {s: self.ee_target[s] for s in targets}
        goal = {s: self._ee_from_grasp(s, gp, quats.get(s)) for s, gp in targets.items()}
        length = max(float(torch.linalg.norm(goal[s][0] - self._ee_pose(s)[0])) for s in targets)
        duration = max(0.6, length / max(0.01, min(speed, SPEED_MAX)))
        n = int(duration / self.dt)
        for i in range(1, n + 1):
            u = _ease(i / n)
            for s in targets:
                p0, q0 = start[s]
                p1, q1 = goal[s]
                self.ee_target[s] = (p0 + u * (p1 - p0), _slerp(q0, q1, u))
            self.run(self.dt)
        if gripper is not None:
            for s in targets:
                self.grip_target[s] = self._grip_angle(s, gripper)
        for _ in range(4):            # settle up to 1 s while the error still shrinks
            self.run(0.25)
            if max(float(np.linalg.norm(self.grasp_point(s) - np.asarray(gp))) for s, gp in targets.items()) < 0.01:
                break
        bad = [s for s, gp in targets.items() if float(np.linalg.norm(self.grasp_point(s) - np.asarray(gp))) > 0.05]
        if bad and not getattr(self, '_retrying', False):
            # poor arm configuration: back to the ready posture in joint space, then the same move once more
            for s in bad:
                if self.held[s] is None:
                    self.to_ready_joints(s)
            self._retrying = True
            try:
                return self._move(targets, speed=speed, gripper=gripper, quats=quats)
            finally:
                self._retrying = False
        out = {}
        for s, gp in targets.items():
            err = float(np.linalg.norm(self.grasp_point(s) - np.asarray(gp)))
            out[s] = {'result': 'completed' if err < 0.015 else f'ended {err * 100:.1f} cm from the target',
                      'grasp_point_m': [round(float(v), 3) for v in self.grasp_point(s)], 'duration_s': round(duration, 2)}
        return out

    def move_ee_to(self, side, p_goal, q_goal, speed=0.10):
        """Move the hand frame itself (used for saved poses, whose hand orientation is not 'down')."""
        p0, q0 = self.ee_target[side]
        length = float(torch.linalg.norm(p_goal - self._ee_pose(side)[0]))
        duration = max(0.8, length / speed)
        n = int(duration / self.dt)
        for i in range(1, n + 1):
            u = _ease(i / n)
            self.ee_target[side] = (p0 + u * (p_goal - p0), _slerp(q0, q_goal, u))
            self.run(self.dt)
        self.run(0.4)
        err = float(torch.linalg.norm(self._ee_pose(side)[0] - p_goal))
        return {'result': 'completed' if err < 0.015 else f'stopped_short ({err * 100:.1f} cm)',
                'grasp_point_m': [round(float(v), 3) for v in self.grasp_point(side)], 'duration_s': round(duration, 2)}

    def grasp_plan(self, name, side):
        """Side grasp: fingers point forward (+x) and close across the object at 45 % of its height. The hand stays
        in front of the object, so a cup can go under the spout. Returns grasp point, hand orientation and the
        pre-grasp point 10 cm in front of it."""
        bottom, top = self._obj_bottom_top(name)
        axis = self.body_axis_xy(name)
        h = top - bottom[2]
        gp = np.array([axis[0], axis[1], bottom[2] + max(0.50 * h, 0.025)])
        a = math.radians(FORWARD_PITCH_DEG)
        d = np.array([math.cos(a), 0.0, -math.sin(a)])          # finger direction
        return gp, hand_quat(side, 'forward'), gp - 0.10 * d

    def relayout(self):
        """Put the loose props where S.LAYOUT says (used after a hot reload) and make that the reset state."""
        for k in S.RIGID_PROPS:
            pos, rot = S.on_table(S.lw_usd(*S.LAYOUT[k][:2]), *S.LAYOUT[k][2:])
            pose = torch.tensor([list(pos) + list(rot)], dtype=torch.float32, device=self.sim.device)
            self.scene[k].write_root_pose_to_sim(pose)
            self.scene[k].write_root_velocity_to_sim(torch.zeros((1, 6), device=self.sim.device))
        self.held = {'left': None, 'right': None}
        self.run(0.5)
        self.state0 = self.scene.get_state(is_relative=True)

    def body_axis_xy(self, name):
        """Axis of a cup's body. For a mug the handle shifts the bounding box, HANDLE_LOCAL says by how much."""
        p, q = self._obj_world(name)
        lo, hi = self.bounds[name]
        c = np.array([0.0, 0.0, lo[2]]) if name in AXIS_AT_ORIGIN else np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        qt = torch.tensor(q, dtype=torch.float32, device=self.sim.device).unsqueeze(0)
        return (p + quat_apply(qt, torch.tensor([c], dtype=torch.float32, device=self.sim.device))[0].cpu().numpy())[:2]

    def press_start(self, side):
        """Replayed fixed motion: closed hand to the start button, push, pull back. Starts brewing."""
        bp = self.button_pos()
        lo, hi = self.bounds['coffee_machine']
        top_z = TABLE_Z + (hi[2] - lo[2])
        on_top = bp[2] > top_z - 0.025
        if on_top:
            approach, push = bp + np.array([0.0, 0.0, 0.06]), bp + np.array([0.0, 0.0, BUTTON_TIP_Z])
        else:
            approach, push = bp + np.array([-0.08, 0.0, 0.0]), bp + np.array([BUTTON_TIP_X, 0.0, 0.0])
        qq = hand_quat(side, 'down' if on_top else 'forward')
        self._reach_check(side, approach, qq)
        self.grip_target[side] = self._grip_angle(side, 0.0)
        r1 = self._move({side: approach}, speed=0.10, quats={side: qq})
        m = self.scene['coffee_machine']
        j = self.button_joints.get(self.start_button)
        lo_j, hi_j = (m.data.joint_pos_limits[0, j].tolist() if j is not None else (0.0, 0.0))
        travel = max(abs(lo_j), abs(hi_j))
        start_q = float(m.data.joint_pos[0, j]) if j is not None else 0.0
        max_d = 0.0
        p0, q0 = self.ee_target[side]
        p1, q1 = self._ee_from_grasp(side, push, qq)
        n = int(0.6 / self.dt)
        for i in range(1, n + 1):
            u = _ease(i / n)
            self.ee_target[side] = (p0 + u * (p1 - p0), q1)
            self.run(self.dt)
            if j is not None:
                max_d = max(max_d, abs(float(m.data.joint_pos[0, j]) - start_q))
        self.run(0.25)
        if j is not None:
            max_d = max(max_d, abs(float(m.data.joint_pos[0, j]) - start_q))
        assisted = travel > 0 and max_d < 0.5 * travel
        if assisted:   # show the press: hold the button down for a moment
            q = m.data.joint_pos.clone()
            q[0, j] = hi_j if abs(hi_j) >= abs(lo_j) else lo_j
            m.write_joint_state_to_sim(q, torch.zeros_like(q))
            self.run(0.2)
        self._move({side: approach}, speed=0.10)
        self.grip_target[side] = self._grip_angle(side, 1.0)
        self.run(0.3)
        how = (f'button moved {max_d * 1000:.1f} of {travel * 1000:.1f} mm' if not assisted else
               f'the finger moved the button only {max_d * 1000:.1f} of {travel * 1000:.1f} mm, the press was completed '
               f'by the simulator (assisted)')
        if self.brew['state'] == 'brewing':
            return f'pressed start ({how}); the machine was already brewing'
        self.brew = {'state': 'brewing', 'start': self.sim_time, 'cup': self.cup_under_spout(), 'served_into': None}
        cup = self.brew['cup']
        return (f"pressed start ({how}, approach {r1[side]['result']}). Brewing for {BREW_S:.0f} s into "
                + (cup if cup else 'NOTHING: no cup stands under the spout, the coffee goes into the drip tray'))

    def _close_and_attach(self, side):
        """Close by physics. If the fingers stop on a graspable object near the grasp point, it is held."""
        self.grip_target[side] = self._grip_angle(side, 0.0)
        self.run(0.8)
        frac = self.open_fraction(side)
        gp = self.grasp_point(side)
        best, best_d = None, 1e9
        for name in GRASPABLE:
            if any(h and h[0] == name for h in self.held.values()):
                continue
            bottom, top = self._obj_bottom_top(name)
            dxy = float(np.linalg.norm(self.body_axis_xy(name) - gp[:2]))
            if bottom[2] - 0.01 <= gp[2] <= top + 0.01 and dxy < 0.035 + max(self._size(name)[:2]) / 2 and dxy < best_d:
                best, best_d = name, dxy
        if best is None or frac < 0.03:
            return None, frac
        # hold where the fingers stopped, no further squeeze, then carry rigidly
        self.grip_target[side] = self.robot.data.joint_pos[0, self.finger_ids[side]].mean().item()
        d = self.robot.data
        ee = d.body_pose_w[:, self.ee_idx[side]]
        p, q = self._obj_world(best)
        pt = torch.tensor([p], dtype=torch.float32, device=self.sim.device)
        qt = torch.tensor([q], dtype=torch.float32, device=self.sim.device)
        qinv = quat_inv(ee[:, 3:7])
        rel_p = quat_apply(qinv, pt - ee[:, 0:3])
        rel_q = quat_mul(qinv, qt)
        self.held[side] = (best, rel_p, rel_q, qt.clone())
        return best, frac

    def _release(self, side):
        """Pin the object where it is, open the fingers. The caller moves the hand away and then calls unpin(), so
        physics takes the object back only when no finger touches it. Freed while the fingers still touched it,
        PhysX pushed the cup out of the overlap and it flew up to 11 cm (2026-12-04)."""
        h = self.held[side]
        self.held[side] = None
        if h is not None:
            p, q = self._obj_world(h[0])
            self.pinned = getattr(self, 'pinned', {})
            self.pinned[h[0]] = torch.tensor([list(p) + list(q)], dtype=torch.float32, device=self.sim.device)
        self.grip_target[side] = self._grip_angle(side, 1.0)
        self.run(0.5)
        return h[0] if h else None

    def unpin(self, name=None):
        pins = getattr(self, 'pinned', {})
        for k in ([name] if name else list(pins)):
            if k in pins:
                del pins[k]
                self.scene[k].write_root_velocity_to_sim(torch.zeros((1, 6), device=self.sim.device))
        self.run(0.4)

    # ------------------------------------------------------------------------------------------- coffee
    def cup_under_spout(self):
        for c in CUPS:
            bottom, _ = self._obj_bottom_top(c)
            if np.linalg.norm(self.body_axis_xy(c) - self.spout_xy) < 0.03 and abs(bottom[2] - self.tray_z) < 0.03:
                return c
        return None

    def _brew_update(self):
        b = self.brew
        if b['state'] != 'brewing':
            return
        t = self.sim_time - b['start']
        cup = self.cup_under_spout()
        b['cup'] = cup
        if cup is not None:
            self.fill[cup] = min(FILL_MAX, self.fill[cup] + FILL_MAX * self.dt / BREW_S)
            b['served_into'] = cup
        if t >= BREW_S:
            b['state'] = 'done'
            b['finished_at'] = round(self.sim_time, 2)

    def _update_markers(self):
        trans, scales, idx = [], [], []
        names = ['coffee', 'stream', 'led_idle', 'led_brew', 'coaster']
        for c in CUPS:
            if self.fill[c] <= 0.0:
                continue
            bottom, top = self._obj_bottom_top(c)
            ax = self.body_axis_xy(c)
            sx, sy, sz = self._size(c)
            r_in = 0.40 * min(sx, sy)
            h_in = 0.85 * sz
            h = self.fill[c] * h_in
            trans.append([ax[0], ax[1], bottom[2] + 0.006 + h / 2])
            scales.append([r_in, r_in, max(h, 0.001)])
            idx.append(0)
        if self.brew['state'] == 'brewing':
            cup = self.brew.get('cup')
            z_low = self.tray_z
            if cup is not None:
                bottom, _ = self._obj_bottom_top(cup)
                z_low = bottom[2] + 0.006 + self.fill[cup] * 0.85 * self._size(cup)[2]
            for o in self.outlets:                 # one thin stream per outlet
                length = max(0.01, o[2] - z_low)
                trans.append([o[0], o[1], z_low + length / 2])
                scales.append([0.0025, 0.0025, length])
                idx.append(1)
        trans.append(list(self.led_pos))
        scales.append([1.0, 1.0, 1.0])
        idx.append(3 if self.brew['state'] == 'brewing' else 2)
        trans.append([self.serving_xy[0], self.serving_xy[1], TABLE_Z + 0.0015])
        scales.append([1.0, 1.0, 1.0])
        idx.append(4)
        # the page draws the same markers in its 3D view: [kind, x, y, z, sx, sy, sz], kind = index in `names`
        self.marker_list = [[i] + [round(float(v), 4) for v in list(tr) + list(sc)]
                            for i, tr, sc in zip(idx, trans, scales)]
        origin = self.scene.env_origins[0].cpu().numpy()
        t = torch.tensor(np.array(trans) + origin, dtype=torch.float32, device=self.sim.device)
        quats = torch.zeros((len(idx), 4), dtype=torch.float32, device=self.sim.device)
        quats[:, 0] = 1.0
        self.markers.visualize(translations=t, orientations=quats,
                               scales=torch.tensor(scales, dtype=torch.float32, device=self.sim.device),
                               marker_indices=torch.tensor(idx, dtype=torch.int32, device=self.sim.device))
        _ = names

    # ------------------------------------------------------------------------------------------- pictures
    def _pose_overview(self):
        if self.overview is None:
            return
        eye, tgt = self.OVERVIEW
        self.overview.set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32, device=self.sim.device),
                                                torch.tensor([tgt], dtype=torch.float32, device=self.sim.device))
        self._overview_posed = True

    def _sensor(self, cam):
        if cam == 'overview':
            if not getattr(self, '_overview_posed', False):
                self._pose_overview()
            self.overview.update(0.0)               # not part of the scene, so scene.update does not mark it
            return self.overview
        return self.scene[CAM_SENSORS[cam]]

    def _frame(self, cam):
        from PIL import Image
        return Image.fromarray(np.ascontiguousarray(self._sensor(cam).data.output['rgb'][0, ..., :3].cpu().numpy()))

    def _grab_cams(self, frames=None):
        """Latest frame of every camera as JPEG for the page (read by the HTTP thread), and the state snapshot.
        frames: pictures just taken by snapshot(), reused instead of reading the cameras again."""
        import io
        for cam in self.cams:
            try:
                img = frames[cam] if frames and cam in frames else self._frame(cam)
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=80)
                self.live_jpegs[cam] = buf.getvalue()
                self.live_seq[cam] = self.live_seq.get(cam, 0) + 1
            except Exception:
                pass
        try:
            st = self.state_dict()
            st['timing'] = getattr(self, 'timing_last', None)
            self.snapshot_state = st
        except Exception:
            pass

    def _grab_poses(self):
        """World poses of all bodies for the page's 3D view, in the order of scene_info()['order']: the robot's
        links, the coffee machine's and the kettle's links, then the loose props. 7 numbers each (x y z qw qx qy qz),
        straight from PhysX (body_pose_w / root_pose_w), plus the coffee markers."""
        try:
            parts = [self.scene[k].data.body_pose_w[0] for k in POSE_ARTICULATIONS]
            parts += [self.scene[k].data.root_pose_w for k in S.RIGID_PROPS]
            flat = torch.cat(parts, 0).cpu().numpy().astype(np.float64).round(4).ravel().tolist()
            self.pose_seq += 1
            msg = {'type': 'poses', 'seq': self.pose_seq, 't': round(self.sim_time, 3), 'p': flat,
                   'm': self.marker_list, 'busy': self.current_tool}
            self.pose_json = json.dumps(msg, separators=(',', ':')).encode()
        except Exception:
            pass

    def scene_info(self):
        """Everything the page needs once to build its 3D view: body names in the order of the pose stream, the
        table boxes and the coaster as the scene config defines them, and the cameras (pose, field of view)."""
        order = [[k, list(self.scene[k].body_names)] for k in POSE_ARTICULATIONS]
        order += [[k, [self.scene[k].root_physx_view.prim_paths[0].split('/')[-1]]] for k in S.RIGID_PROPS]
        cfg = self.scene.cfg
        boxes = []
        for n in ('table_top', 'table_leg_1', 'table_leg_2', 'table_leg_3', 'table_leg_4'):
            c = getattr(cfg, n, None)
            if c is not None:
                boxes.append({'name': n, 'pos': [float(v) for v in c.init_state.pos], 'size': [float(v) for v in c.spawn.size],
                              'color': [float(v) for v in c.spawn.visual_material.diffuse_color]})
        cams = {}
        for cam in LIVE_CAMS:
            sensor = self.scene[CAM_SENSORS[cam]]
            K = sensor.data.intrinsic_matrices[0].cpu().numpy()
            w, h = int(sensor.cfg.width), int(sensor.cfg.height)
            cams[cam] = {'w': w, 'h': h, 'vfov_deg': round(math.degrees(2 * math.atan(h / (2 * float(K[1, 1])))), 3)}
        hd = self.scene['cam_head'].data
        cams['head'].update(pos=[round(float(v), 4) for v in hd.pos_w[0]],
                            quat_gl=[round(float(v), 5) for v in hd.quat_w_opengl[0]])
        pos_l, quat_l = S.hand_cam_local_offset()                  # palm cameras ride on the hand frames (R8)
        for side in ('left', 'right'):
            cams[f'{side}_wrist'].update(link=S.ee_body(side), local_pos=[float(v) for v in pos_l],
                                         local_quat_ros=[float(v) for v in quat_l])
        return {'order': order, 'boxes': boxes, 'table_z': TABLE_Z, 'ground_z': float(S.base.GROUND_Z),
                'coaster': {'xy': list(self.serving_xy), 'r': SERVING_R}, 'cameras': cams,
                'marker_kinds': ['coffee', 'stream', 'led_idle', 'led_brew', 'coaster'],
                'overview': self.has_overview, 'overview_view': [list(v) for v in self.OVERVIEW],
                'rates': {'poses_per_s': round(1.0 / self.POSE_PERIOD, 1), 'frames_per_s': round(1.0 / self.FRAME_PERIOD, 1)},
                'names_zh': NAMES_ZH}

    def snapshot(self, tag, cams=None, agent_width=512):
        """Render, save full pictures for the page and narrower copies for the agent. Returns {cam: (full, agent)}.
        cams None = every camera of this world (the three onboard ones, plus the scene camera if it exists)."""
        cams = tuple(c for c in (cams or self.cams) if c in self.cams)
        self._update_markers()
        S.update_wrist_cameras(self.scene, self.robot)
        for _ in range(4):
            self.sim.render()
        if self.has_right_eye:
            self.scene['cam_head_right'].update(0.0)
        self._rendered_step = self.step_no
        out, frames = {}, {}
        for cam in cams:
            if cam != 'overview':
                self._sensor(cam).update(0.0)
            img = self._frame(cam)
            frames[cam] = img
            full = os.path.join(self.image_dir, f'{tag}_{cam}.jpg')
            img.save(full, quality=88)
            small = img
            if img.width > agent_width:
                small = img.resize((agent_width, round(img.height * agent_width / img.width)))
            ag = os.path.join(self.image_dir, f'{tag}_{cam}_agent.jpg')
            small.save(ag, quality=85)
            out[cam] = (full, ag)
        self._grab_cams(frames)
        self._grab_poses()
        return out

    # ------------------------------------------------------------------------------------------- reports
    def arm_lines(self):
        lines = []
        for side in ('left', 'right'):
            gp = self.grasp_point(side)
            h = self.held[side]
            lines.append(f"{side} arm: grasp_point_m [{gp[0]:.3f}, {gp[1]:.3f}, {gp[2]:.3f}], gripper open "
                         f"{self.open_fraction(side):.2f}, " + (f"HOLDING {h[0]}" if h else "gripper_empty"))
        return lines

    def object_table(self):
        rows = []
        for name in ('mug_red', 'mug_cream', 'paper_cup', 'pitcher', 'scale', 'kettle'):
            bottom, top = self._obj_bottom_top(name)
            sx, sy, sz = self._size(name)
            where = 'held by the ' + next(s for s, h in self.held.items() if h and h[0] == name) + ' hand' \
                if any(h and h[0] == name for h in self.held.values()) else (
                'under the spout' if name in CUPS and self.cup_under_spout() == name else (
                    'on the serving coaster' if np.linalg.norm(self.body_axis_xy(name) - np.array(self.serving_xy)) < SERVING_R
                    and abs(bottom[2] - TABLE_Z) < 0.03 else 'on the table'))
            extra = f", coffee {self.fill[name] / FILL_MAX * 100:.0f} % full" if name in CUPS else ''
            rows.append(f"- {name} ({NAMES_ZH[name]}): bottom centre [{bottom[0]:.3f}, {bottom[1]:.3f}, {bottom[2]:.3f}] m, "
                        f"size {sx * 100:.1f} x {sy * 100:.1f} x {sz * 100:.1f} cm, top at z {top:.3f} m, {where}{extra}")
        return rows

    def machine_lines(self):
        b = self.brew
        bp = self.button_pos()
        st = b['state']
        if st == 'brewing':
            st += f" ({self.sim_time - b['start']:.1f} of {BREW_S:.0f} s, pouring into {b['cup'] or 'nothing (no cup under the spout)'})"
        return [f"coffee machine: state {st}; spout above [{self.spout_xy[0]:.3f}, {self.spout_xy[1]:.3f}] m, drip tray top "
                f"z {self.tray_z:.3f} m; start button at [{bp[0]:.3f}, {bp[1]:.3f}, {bp[2]:.3f}] m",
                f"serving coaster: centre [{self.serving_xy[0]:.3f}, {self.serving_xy[1]:.3f}] m on the table (z {TABLE_Z:.3f} m), "
                f"radius {SERVING_R * 100:.1f} cm"]

    def state_dict(self):
        objs = {}
        for name in ('mug_red', 'mug_cream', 'paper_cup', 'pitcher', 'scale', 'kettle'):
            bottom, _ = self._obj_bottom_top(name)
            objs[name] = [round(float(v), 3) for v in bottom]
        out = {'sim_time_s': round(self.sim_time, 2), 'tool': self.current_tool, 'brew': {
            k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.brew.items()},
            'fill_percent': {c: round(self.fill[c] / FILL_MAX * 100) for c in CUPS},
            'held': {s: (h[0] if h else None) for s, h in self.held.items()},
            'grasp_points': {s: [round(float(v), 3) for v in self.grasp_point(s)] for s in ('left', 'right')},
            'objects': objs, **self.mode_info()}
        if self.mode == 'real':
            # ground truth for the page (the model never gets it): which props are off the table, the button
            out['lifted'] = [k for k, v in objs.items() if k in GRASPABLE and v[2] > TABLE_Z + 0.01]
            out['button_travel_mm'] = round(self.button_travel() * 1000, 2)
        return out

    def reset(self):
        self.held = {'left': None, 'right': None}
        self.pinned = {}
        self.scene.reset_to(self.state0, is_relative=True)
        self._apply_machine_geo(0.0, 0.0, 0.0)          # the reset puts the machine back where it was loaded
        self.serving_xy = tuple(SERVING_XY)
        self.robot.write_joint_state_to_sim(self.robot.data.default_joint_pos, self.robot.data.default_joint_vel)
        self.fill = {c: 0.0 for c in CUPS}
        self.brew = {'state': 'idle', 'start': None, 'cup': None, 'served_into': None}
        self.grip_target = {s: self._grip_angle(s, 1.0) for s in ('left', 'right')}
        self.scene.update(self.dt)
        for side in ('left', 'right'):
            self.ik[side].reset()
            self.ee_target[side] = self._ee_pose(side)
        self._button_down = False
        if self.mode == 'real' and self.real is not None:
            self.real.sync_to_measured()
            for s in ('left', 'right'):              # the start pose has the grippers fully open (lab: -0.75 rad)
                self.real.goal[s][7] = self.real.cmd[s][7] = max(-0.75, min(0.0, self.real.cmd[s][7]))
        self._settle(0.6)
