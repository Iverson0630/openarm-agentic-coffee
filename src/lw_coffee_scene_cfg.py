"""OpenArm v2 coffee scene with Lightwheel assets (Isaac Lab InteractiveSceneCfg). Import after AppLauncher.

Builds on the OpenArm v2 coffee scene in coffee_scene_cfg.py and only swaps the props. The robot, its
actuators, the table, the lights and the three onboard cameras stay exactly as defined there. Removed are the
coffee machine made of boxes, the capsule, the YCB mugs, the soup can and the milk box. Added are Lightwheel assets
(downloaded by scripts/download_lw_coffee_assets.py to assets/lightwheel_coffee, or to $LW_COFFEE_ASSETS).

    coffee machine   articulated, buttons and water tank are joints, front turned towards the robot
    electric kettle  articulated, lid and kettle body are joints
    two mugs, a milk pitcher, a paper cup, a pocket scale    rigid objects with the colliders of the asset

Every asset is set on the table from its own bounding box, so heights need no hand tuning. The Lightwheel files carry
a fixed joint from the world to their base body. Isaac Lab treats it like the root joint of a robot USD (fixed base,
pose from init_state), which is why the machine and the kettle are ArticulationCfg entries.

The licence of these assets is not published, so this repository does not contain them (see THIRD_PARTY.md).
"""
import math
import os
import sys

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from pxr import Usd, UsdGeom

import coffee_scene_cfg as base  # noqa: E402  the base scene, defines the robot, table and cameras
import paths  # noqa: E402

LW = paths.LW_COFFEE_ASSETS
TABLE_TOP_Z = base.TABLE_TOP_Z


def lw_usd(category, name):
    path = os.path.join(LW, category, name, f'{name}.usd')
    assert os.path.exists(path), f'Lightwheel asset missing: {path} (run scripts/download_lw_coffee_assets.py)'
    return path


def local_bounds(usd_path):
    """Bounding box of the default prim in its own frame (the frame that Isaac Lab places), in metres."""
    st = Usd.Stage.Open(usd_path)
    prim = st.GetDefaultPrim()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    rng = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    mpu = UsdGeom.GetStageMetersPerUnit(st)
    return [v * mpu for v in rng.GetMin()], [v * mpu for v in rng.GetMax()]


def on_table(usd_path, x, y, yaw_deg=0.0, lift=0.002):
    """init_state (pos, rot) that puts the centre of the asset's footprint at (x, y) on the table top, turned by yaw."""
    lo, hi = local_bounds(usd_path)
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    ox, oy = c * cx - s * cy, s * cx + c * cy               # footprint centre after the turn
    pos = (x - ox, y - oy, TABLE_TOP_Z - lo[2] + lift)
    rot = (math.cos(math.radians(yaw_deg) / 2), 0.0, 0.0, math.sin(math.radians(yaw_deg) / 2))
    return pos, rot


# ----------------------------------------------------------------------------- choice of assets and layout
# Robot base at the origin, +x towards the table, +y to the robot's left, table top x 0.28..1.08, y -0.6..0.6.
MACHINE = os.environ.get('LW_COFFEE_MACHINE', 'CoffeeMachine047')
# Front of every Lightwheel coffee machine faces -y in its own frame (buttons sit at y < 0). yaw -90 turns it to -x.
# ElectricKettle017 is not used. Its kettle body sits lifted above the base in the asset (see the previews).
LAYOUT = {
    'coffee_machine': ('coffee_machine', MACHINE, 0.66, 0.34, -90.0),
    'kettle': ('electric_kettle', 'ElectricKettle003', 0.62, -0.46, 90.0),
    'mug_red': ('mug', 'Mug026', 0.42, -0.12, 0.0),
    'mug_cream': ('mug', 'Mug025', 0.50, -0.27, 30.0),
    'pitcher': ('pitcher', 'Pitcher026', 0.60, -0.06, 200.0),
    'paper_cup': ('paper_cup', 'PaperCup002', 0.38, 0.16, 0.0),
    'scale': ('digital_scale', 'DigitalScale013', 0.47, 0.06, 90.0),
}
MASS_OVERRIDE = {'pitcher': 0.35}     # Pitcher026 comes with 1.2 kg, an empty ceramic pitcher of this size is lighter

_rigid = base._rigid


def _articulation(key):
    cat, name, x, y, yaw = LAYOUT[key]
    usd = lw_usd(cat, name)
    pos, rot = on_table(usd, x, y, yaw)
    return ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/' + key.title().replace('_', ''),
        spawn=sim_utils.UsdFileCfg(usd_path=usd, activate_contact_sensors=False),
        init_state=ArticulationCfg.InitialStateCfg(pos=pos, rot=rot),
        # Buttons, lids and tanks are passive joints. None keeps the drive values written in the asset.
        actuators={'passive': ImplicitActuatorCfg(joint_names_expr=['.*'], stiffness=None, damping=None)},
    )


def _rigid_object(key):
    cat, name, x, y, yaw = LAYOUT[key]
    usd = lw_usd(cat, name)
    pos, rot = on_table(usd, x, y, yaw)
    mass = MASS_OVERRIDE.get(key)
    return RigidObjectCfg(
        prim_path='{ENV_REGEX_NS}/' + key.title().replace('_', ''),
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd, rigid_props=_rigid,
            mass_props=sim_utils.MassPropertiesCfg(mass=mass) if mass else None),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot),
    )


@configclass
class LwCoffeeSceneCfg(base.CoffeeSceneCfg):
    """User's table and OpenArm v2, Lightwheel coffee props."""

    # props of the user's scene that the Lightwheel assets replace
    machine_body = None
    machine_drip_tray = None
    machine_spout = None
    machine_capsule_slot = None
    machine_lid = None
    machine_button = None
    capsule = None
    mug_a = None
    mug_b = None
    sugar_can = None
    milk = None

    coffee_machine: ArticulationCfg = _articulation('coffee_machine')
    kettle: ArticulationCfg = _articulation('kettle')
    mug_red: RigidObjectCfg = _rigid_object('mug_red')
    mug_cream: RigidObjectCfg = _rigid_object('mug_cream')
    pitcher: RigidObjectCfg = _rigid_object('pitcher')
    paper_cup: RigidObjectCfg = _rigid_object('paper_cup')
    scale: RigidObjectCfg = _rigid_object('scale')


@configclass
class LwCoffeeSceneWithCamerasCfg(LwCoffeeSceneCfg):
    """Same scene with the head and two wrist cameras of the user's scene (needs --enable_cameras)."""

    cam_head: CameraCfg = base._head_cam()
    cam_left_wrist: CameraCfg = base._wrist_cam('left')
    cam_right_wrist: CameraCfg = base._wrist_cam('right')


PROPS = ('coffee_machine', 'kettle', 'mug_red', 'mug_cream', 'pitcher', 'paper_cup', 'scale')
RIGID_PROPS = ('mug_red', 'mug_cream', 'pitcher', 'paper_cup', 'scale')
CAMERA_NAMES = base.CAMERA_NAMES
ee_body = base.ee_body
GRIPPER_DOWN_QUAT = base.GRIPPER_DOWN_QUAT

# Hand cameras. The real OpenArm v2 carries them inside the palm, between the finger roots (the user, 2026-12-04:
# "OPEMARMV2是掌内相机哦"). The user's scene mounts them 5 cm to the side of the v2 hand frame, 1.2 cm along the
# fingers, tilted 15 deg towards the grasp centre (ARM_SPECS in coffee_scene_cfg.py), so the gripper fills most of the
# picture. Here they sit on the gripper axis at the palm and look straight along the fingers. The palm surface is
# taken at the lab's TCP, 110 mm along the fingers from the hand frame (OpenarmGUI openarm_kin.py,
# our gripper geometry notes, tcp_offset_mm), which R7 found on the palm of the simulated hand.
# The hand housing (ee_base_link mesh) reaches -110.6 mm (gripper_geometry.json ee_base_link_bbox_mm), so the palm
# face is there. A lens at -105 mm sat inside the housing and saw a flat grey wall (2026-12-07 check). It is put
# 2.4 mm in front of the palm face, centred between the fingers (21 mm apart there when closed). This is an estimate
# until the real mount is measured; R8_PALM_CAM_POS overrides it (metres in the hand frame). v1 keeps the user's
# wrist mount.
PALM_CAM_POS = tuple(float(v) for v in os.environ.get('R8_PALM_CAM_POS', '0,0,-0.113').split(','))
PALM_CAMERAS = base.ARM_VERSION == 'v2'


def hand_cam_local_offset():
    """(pos, quat_wxyz) of a hand camera in its hand frame, ros convention (forward +Z, up -Y)."""
    if not PALM_CAMERAS:
        return base._wrist_cam_local_offset()
    return PALM_CAM_POS, (0.0, 1.0, 0.0, 0.0)          # camera +Z onto the v2 finger direction (hand -z)


def update_wrist_cameras(scene, robot):
    """Call every step before scene.update. Same as the user's update_wrist_cameras, with the palm mount for v2.
    The camera names (cam_left_wrist, cam_right_wrist) stay as in the user's scene so that recorders keep working."""
    import torch
    from isaaclab.utils.math import quat_apply, quat_mul
    pos_l, quat_l = hand_cam_local_offset()
    pos_l = torch.tensor(pos_l, dtype=torch.float32, device=robot.device).unsqueeze(0)
    quat_l = torch.tensor(quat_l, dtype=torch.float32, device=robot.device).unsqueeze(0)
    for side in ('left', 'right'):
        name = f'cam_{side}_wrist'
        if name not in scene.sensors:
            continue
        hid = robot.body_names.index(ee_body(side))
        hp, hq = robot.data.body_pos_w[:, hid], robot.data.body_quat_w[:, hid]
        cam_pos = hp + quat_apply(hq, pos_l.expand(hp.shape[0], -1))
        cam_quat = quat_mul(hq, quat_l.expand(hq.shape[0], -1))
        scene[name].set_world_poses(cam_pos, cam_quat, convention='ros')
