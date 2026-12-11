"""OpenArm 咖啡场景配置 (Isaac Lab InteractiveSceneCfg)

**必须在 AppLauncher 启动之后再 import 本模块**(内部引用 isaaclab.sim / pxr)。
被 coffee_scene.py (演示) 与 coffee_teleop.py (键盘遥操 + 相机) 共用。

场景内容
- 桌子 (板式: 薄桌板 + 四腿, 几何体), 桌面 z=0.55
- OpenArm 双臂, 默认 **v2.0** (本地由 openarm_description URDF 转换, 齿轮爪 revolute 45°);
  设 OPENARM_VERSION=v1 可切回官方 openarm_isaac_lab 的 v1 平行爪 USD。初始为准备姿态
- 胶囊咖啡机: 机身 / 出水口 / 顶盖(可拿起) 由几何体拼成
- 咖啡胶囊 (可抓取的小圆柱刚体), 马克杯 ×2 (YCB 网格 + 不可见圆柱碰撞体), 糖罐 (YCB 罐头), 牛奶盒
- 可选相机: 左/右腕部相机 + 头部相机 (CoffeeSceneWithCamerasCfg)

坐标约定: 机器人基座(立柱底)在原点且落在地面上, +x 朝前(桌面方向), +z 向上; 桌面 z=0.55, 肩部 z≈0.70。
末端坐标系: v1 = openarm_*_hand (夹爪沿 +z); v2 = openarm_*_ee_base_link (夹爪沿 **-z**, grasp_frame 在 -138 mm)。
"""

import math
import os
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

# ----------------------------------------------------------------------------- 把纯网格 USD 变成刚体的 spawner
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
from isaaclab.sim import schemas
from isaaclab.sim.utils import clone
from isaaclab.sim.spawners.from_files.from_files import _spawn_from_usd_file
import isaacsim.core.utils.stage as stage_utils


@clone
def spawn_mesh_as_rigid(prim_path: str, cfg, translation=None, orientation=None):
    """加载没有物理属性的网格 USD (如 Nucleus 里的杯子), 给根 prim 加 RigidBodyAPI/MassAPI,
    给所有子 Mesh 加 CollisionAPI (默认 convexHull; 需要空心杯口时改 convexDecomposition, 但烘焙很慢)。"""
    prim = _spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    stage = stage_utils.get_current_stage()
    root = stage.GetPrimAtPath(prim_path)
    if not root.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI.Apply(root)
    if cfg.rigid_props is not None:
        schemas.modify_rigid_body_properties(prim_path, cfg.rigid_props)
    mass_api = UsdPhysics.MassAPI.Apply(root)
    if cfg.mass_props is not None and cfg.mass_props.mass is not None:
        mass_api.CreateMassAttr().Set(float(cfg.mass_props.mass))
    shape = getattr(cfg, "collision_shape", "mesh")
    if shape == "cylinder":
        # 用一个不可见的圆柱代替网格碰撞: 对杯子这类"圆柱+把手"物体, 凸包底面不平会翻倒, 圆柱最稳
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        rng = bbox.ComputeUntransformedBound(root).ComputeAlignedRange()   # 不含 root 自身的平移/旋转, 即子节点坐标系
        lo, hi = rng.GetMin(), rng.GetMax()
        radius = 0.5 * min(hi[0] - lo[0], hi[1] - lo[1]) * getattr(cfg, "cylinder_radius_scale", 1.0)
        height = hi[2] - lo[2]
        cyl = UsdGeom.Cylinder.Define(stage, f"{prim_path}/collision_cylinder")
        cyl.CreateRadiusAttr(float(radius)); cyl.CreateHeightAttr(float(height)); cyl.CreateAxisAttr("Z")
        UsdGeom.Imageable(cyl.GetPrim()).MakeInvisible()   # 隐藏但 PhysX 仍识别 (purpose=guide 会被 PhysX 忽略)
        UsdGeom.XformCommonAPI(cyl).SetTranslate(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2))
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim()); PhysxSchema.PhysxCollisionAPI.Apply(cyl.GetPrim())
    else:
        for child in Usd.PrimRange(root):
            if child.IsA(UsdGeom.Mesh):
                if not child.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI.Apply(child)
                mesh_api = UsdPhysics.MeshCollisionAPI.Apply(child)
                mesh_api.CreateApproximationAttr().Set(getattr(cfg, "approximation", "convexHull"))
                PhysxSchema.PhysxCollisionAPI.Apply(child)
    return prim


@configclass
class RigidMeshUsdCfg(sim_utils.UsdFileCfg):
    func = spawn_mesh_as_rigid
    collision_shape: str = "mesh"        # "mesh" (按 approximation 给每个 Mesh 加碰撞) 或 "cylinder" (不可见圆柱)
    approximation: str = "convexHull"    # convexDecomposition 对 YCB 高精度网格烘焙极慢 (>10 min)
    cylinder_radius_scale: float = 1.0


# ----------------------------------------------------------------------------- OpenArm 版本与资产
# 通过环境变量 OPENARM_VERSION=v1 可切回官方 USD (v1 平行爪); 默认 v2。
ARM_VERSION = os.environ.get("OPENARM_VERSION", "v2").lower()

_HERE = os.path.dirname(os.path.abspath(__file__))
# v1: the official USD of enactic/openarm_isaac_lab, path given by OPENARM_V1_USD (not part of this repository)
_V1_USD = os.environ.get("OPENARM_V1_USD", "")
_V2_USD = os.path.join(os.path.dirname(_HERE), "assets", "openarm_v2_bimanual", "openarm_v2_bimanual.usd")

# 两版差异 (来自 openarm_description 的 URDF / reference_points.yaml):
#   v1: 官方 openarm_isaac_lab USD, 末端体 openarm_*_hand, 连杆式平行爪 prismatic [0, 0.044] m,
#       夹爪沿末端坐标系 +z 伸出。
#   v2: 由 openarm_description v2.0 URDF 本地转换 (convert_v2_usd.py), 末端体 openarm_*_ee_base_link,
#       齿轮同步两指 revolute 45°, 左 [0, +0.7854] / 右 [-0.7854, 0] (镜像), 0 = 闭合;
#       夹爪沿末端坐标系 **-z** 伸出 (grasp_frame = ee_base_link + (-0.0219, 0, -0.138))。
ARM_SPECS = {
    "v1": {
        "usd": _V1_USD,
        "body_link": "openarm_body_link",      # 立柱, 在世界原点 (头部相机挂在这)
        "ee_body": "openarm_{side}_hand",
        "gripper_open": {"left": 0.044, "right": 0.044},
        "gripper_closed": {"left": 0.0, "right": 0.0},
        "approach_sign": +1.0,          # 夹爪沿末端 +z
        "wrist_cam_pos": (0.045, 0.0, 0.02),
        "wrist_cam_tilt_deg": -25.0,
    },
    "v2": {
        "usd": _V2_USD,
        "body_link": "openarm_body_link0",     # 同 v1, 也在世界原点
        "ee_body": "openarm_{side}_ee_base_link",
        "gripper_open": {"left": 0.7854, "right": -0.7854},   # 45°, 左右镜像
        "gripper_closed": {"left": 0.0, "right": 0.0},
        "approach_sign": -1.0,          # 夹爪沿末端 -z
        "wrist_cam_pos": (0.050, 0.0, -0.012),
        "wrist_cam_tilt_deg": -15.0,
    },
}
assert ARM_VERSION in ARM_SPECS, f"OPENARM_VERSION must be one of {list(ARM_SPECS)}"
SPEC = ARM_SPECS[ARM_VERSION]
OPENARM_USD = SPEC["usd"]
assert os.path.exists(OPENARM_USD), (
    f"OpenArm USD not found: {OPENARM_USD}\n"
    + ("v2 需要先转换: python scripts/convert_v2_usd.py" if ARM_VERSION == "v2" else ""))


def ee_body(side: str) -> str:
    """该版本下某一侧末端刚体名 (IK / 相机跟随都用它)。"""
    return SPEC["ee_body"].format(side=side)


def gripper_target(side: str, closed: bool) -> float:
    return SPEC["gripper_closed"][side] if closed else SPEC["gripper_open"][side]


# 末端朝下 (夹爪指向世界 -z) 的目标姿态四元数 (w,x,y,z)
#   v1 夹爪沿 +z → 需绕 x 转 180°; v2 夹爪沿 -z → 单位四元数即可。
GRIPPER_DOWN_QUAT = (0.0, 1.0, 0.0, 0.0) if SPEC["approach_sign"] > 0 else (1.0, 0.0, 0.0, 0.0)

# 与官方 URDF 一致的执行器参数 (v1/v2 臂部相同: J1,J2 40 N·m; J3,J4 27; J5-J7 7)
OPENARM_BI_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=OPENARM_USD,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        # "准备姿态": 关节全零时手臂自然下垂 (手在 z≈0.16), 这里让双臂前伸、肘弯曲, 手停在桌面上方约 24 cm。
        # 左右臂关节轴镜像 (右臂 j1/j2/j6 轴向相反), 因此右臂取相反符号。肘 j4 限位 [0, 2.4435]。
        joint_pos={
            "openarm_left_joint1": -1.0, "openarm_right_joint1": 1.0,     # 肩前屈
            "openarm_left_joint2": -0.15, "openarm_right_joint2": 0.15,   # 轻微外展
            "openarm_left_joint3": 0.0, "openarm_right_joint3": 0.0,
            "openarm_left_joint4": 1.3, "openarm_right_joint4": 1.3,      # 肘弯曲
            "openarm_left_joint5": 0.0, "openarm_right_joint5": 0.0,
            "openarm_left_joint6": 0.4, "openarm_right_joint6": -0.4,     # 腕俯仰
            "openarm_left_joint7": 0.0, "openarm_right_joint7": 0.0,
            "openarm_left_finger_joint.*": SPEC["gripper_open"]["left"],
            "openarm_right_finger_joint.*": SPEC["gripper_open"]["right"],
        },
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["openarm_left_joint[1-7]", "openarm_right_joint[1-7]"],
            velocity_limit_sim={
                "openarm_.*_joint[1-4]": 2.175,
                "openarm_.*_joint[5-7]": 2.61,
            },
            effort_limit_sim={
                "openarm_.*_joint[1-2]": 40.0,
                "openarm_.*_joint[3-4]": 27.0,
                "openarm_.*_joint[5-7]": 7.0,
            },
            stiffness=400.0,
            damping=80.0,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["openarm_.*_finger_joint.*"],
            velocity_limit_sim=5.0 if ARM_VERSION == "v2" else 0.2,
            effort_limit_sim=7.0 if ARM_VERSION == "v2" else 333.33,   # v2 URDF: finger effort 7 N·m
            stiffness=2e3,
            damping=1e2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)

# ----------------------------------------------------------------------------- 桌面高度等布局参数
# OpenArm 双臂 USD 自带立柱: 基座 body_link0 在 z=0, 两臂肩部安装点在 z≈0.70 (见 openarm_description reference_points.yaml)
# 因此地面放在基座处 (z=0), 桌面抬到肩下约 15 cm。SeattleLabTable 的原点在桌面, 桌腿向下 1.05 m (会穿过地面, 不可见, 无碰撞问题)
TABLE_TOP_Z = 0.55                  # 桌面高度 (基座坐标系)
TABLE_POS = (0.68, 0.0, TABLE_TOP_Z)
TABLE_LEN_X, TABLE_LEN_Y, TABLE_THICK = 0.80, 1.20, 0.04   # 桌板 x∈[0.28, 1.08]: 后缘留出 0.28 m, 准备姿态下肘部 (x≈0.19, z≈0.58) 不会撞桌沿
GROUND_Z = 0.0

# 咖啡机放在桌子右前方, 胶囊/杯子放在机器人前方可达范围 (x 0.35~0.55, |y| < 0.35)
MACHINE_POS = (0.55, 0.32, TABLE_TOP_Z)
MACHINE_W, MACHINE_D, MACHINE_H = 0.16, 0.24, 0.28     # 宽(y) 深(x) 高(z)

_rigid = sim_utils.RigidBodyPropertiesCfg(
    solver_position_iteration_count=16,
    solver_velocity_iteration_count=1,
    max_angular_velocity=1000.0,
    max_linear_velocity=1000.0,
    max_depenetration_velocity=5.0,
    disable_gravity=False,
)
_collide = sim_utils.CollisionPropertiesCfg(collision_enabled=True)


def _mat(rgb, roughness=0.5, metallic=0.0):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=rgb, roughness=roughness, metallic=metallic)


@configclass
class CoffeeSceneCfg(InteractiveSceneCfg):
    """桌子 + OpenArm + 咖啡机 + 胶囊 + 杯子 + 牛奶"""

    # ---- 静态环境
    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, GROUND_Z)),
        spawn=sim_utils.GroundPlaneCfg(),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.85, 0.85, 0.85), intensity=2500.0),
    )
    key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(1.0, -1.0, 1.5)),
        spawn=sim_utils.SphereLightCfg(intensity=20000.0, radius=0.1, color=(1.0, 0.95, 0.9)),
    )
    # 板式桌: 薄桌板 + 四条腿 (原 SeattleLabTable 是 1 m 高的实验台柜, 会把机器人整个挡住)
    table_top = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table_Top",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_POS[0], TABLE_POS[1], TABLE_TOP_Z - TABLE_THICK / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(TABLE_LEN_X, TABLE_LEN_Y, TABLE_THICK),
            collision_props=_collide,
            visual_material=_mat((0.55, 0.42, 0.30), roughness=0.7),
        ),
    )
    table_leg_1 = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table_Leg1",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_POS[0] - TABLE_LEN_X / 2 + 0.04, TABLE_POS[1] - TABLE_LEN_Y / 2 + 0.04, (TABLE_TOP_Z - TABLE_THICK) / 2)),
        spawn=sim_utils.CuboidCfg(size=(0.05, 0.05, TABLE_TOP_Z - TABLE_THICK), visual_material=_mat((0.25, 0.25, 0.27), metallic=0.6)),
    )
    table_leg_2 = table_leg_1.replace(
        prim_path="{ENV_REGEX_NS}/Table_Leg2",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_POS[0] + TABLE_LEN_X / 2 - 0.04, TABLE_POS[1] - TABLE_LEN_Y / 2 + 0.04, (TABLE_TOP_Z - TABLE_THICK) / 2)),
    )
    table_leg_3 = table_leg_1.replace(
        prim_path="{ENV_REGEX_NS}/Table_Leg3",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_POS[0] - TABLE_LEN_X / 2 + 0.04, TABLE_POS[1] + TABLE_LEN_Y / 2 - 0.04, (TABLE_TOP_Z - TABLE_THICK) / 2)),
    )
    table_leg_4 = table_leg_1.replace(
        prim_path="{ENV_REGEX_NS}/Table_Leg4",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(TABLE_POS[0] + TABLE_LEN_X / 2 - 0.04, TABLE_POS[1] + TABLE_LEN_Y / 2 - 0.04, (TABLE_TOP_Z - TABLE_THICK) / 2)),
    )

    # ---- 机器人
    robot: ArticulationCfg = OPENARM_BI_CFG

    # ---- 咖啡机 (静态几何体拼装; 顶盖做成可动刚体便于"打开盖子"任务)
    machine_body = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CoffeeMachine_Body",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(MACHINE_POS[0], MACHINE_POS[1], TABLE_TOP_Z + MACHINE_H / 2)
        ),
        spawn=sim_utils.CuboidCfg(
            size=(MACHINE_D, MACHINE_W, MACHINE_H),
            collision_props=_collide,
            visual_material=_mat((0.15, 0.15, 0.17), roughness=0.35, metallic=0.4),
        ),
    )
    # 出水口 / 滴水盘: 机身前方伸出的一块台
    machine_drip_tray = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CoffeeMachine_DripTray",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(MACHINE_POS[0] - MACHINE_D / 2 - 0.06, MACHINE_POS[1], TABLE_TOP_Z + 0.01)
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.12, MACHINE_W, 0.02),
            collision_props=_collide,
            visual_material=_mat((0.6, 0.6, 0.62), roughness=0.3, metallic=0.8),
        ),
    )
    machine_spout = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CoffeeMachine_Spout",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(MACHINE_POS[0] - MACHINE_D / 2 - 0.05, MACHINE_POS[1], TABLE_TOP_Z + 0.20)
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.08, 0.06, 0.04),
            collision_props=_collide,
            visual_material=_mat((0.25, 0.25, 0.27), metallic=0.5),
        ),
    )
    # 胶囊仓: 机身顶部一个小凹槽的可视化 (用一个稍小的深色圆柱表示投放口)
    machine_capsule_slot = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CoffeeMachine_CapsuleSlot",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(MACHINE_POS[0] - 0.04, MACHINE_POS[1], TABLE_TOP_Z + MACHINE_H + 0.002)
        ),
        spawn=sim_utils.CylinderCfg(
            radius=0.022, height=0.004,
            visual_material=_mat((0.05, 0.05, 0.05)),
        ),
    )
    # 顶盖: 可动刚体, 放在机身顶后方 (抓起即"打开")
    machine_lid = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/CoffeeMachine_Lid",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(MACHINE_POS[0] - 0.04, MACHINE_POS[1], TABLE_TOP_Z + MACHINE_H + 0.012)
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.10, 0.12, 0.015),
            rigid_props=_rigid,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.08),
            collision_props=_collide,
            visual_material=_mat((0.8, 0.1, 0.1), roughness=0.3),
        ),
    )
    # 电源/冲泡按钮 (纯装饰)
    machine_button = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CoffeeMachine_Button",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(MACHINE_POS[0] - MACHINE_D / 2 - 0.006, MACHINE_POS[1] + 0.05, TABLE_TOP_Z + MACHINE_H - 0.04)
        ),
        spawn=sim_utils.CylinderCfg(
            radius=0.012, height=0.012,
            axis="X",
            visual_material=_mat((0.1, 0.8, 0.2)),
        ),
    )

    # ---- 可操作物体
    capsule = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Capsule",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.42, 0.10, TABLE_TOP_Z + 0.02)),
        spawn=sim_utils.CylinderCfg(
            radius=0.018, height=0.03,
            rigid_props=_rigid,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
            collision_props=_collide,
            visual_material=_mat((0.85, 0.55, 0.1), roughness=0.3, metallic=0.6),
        ),
    )
    mug_a = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/MugA",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.42, -0.12, TABLE_TOP_Z + 0.048)),   # YCB 杯子原点在中心, 高 0.093
        spawn=RigidMeshUsdCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned/025_mug.usd",
            collision_shape="cylinder",
            rigid_props=_rigid,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.3),
        ),
    )
    mug_b = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/MugB",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.50, -0.30, TABLE_TOP_Z + 0.048)),
        spawn=RigidMeshUsdCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned/025_mug.usd",
            collision_shape="cylinder",
            rigid_props=_rigid,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.3),
        ),
    )
    sugar_can = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SugarCan",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.62, 0.10, TABLE_TOP_Z + 0.052), rot=(0.7071068, 0.7071068, 0.0, 0.0)   # YCB 罐头资产轴向沿 y, 绕 x 转 90° 立起 (高 0.102)
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics/005_tomato_soup_can.usd",
            rigid_props=_rigid,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.35),
        ),
    )
    milk = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Milk",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.60, -0.10, TABLE_TOP_Z + 0.10)),
        spawn=sim_utils.CuboidCfg(
            size=(0.07, 0.07, 0.20),
            rigid_props=_rigid,
            mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
            collision_props=_collide,
            visual_material=_mat((0.95, 0.95, 0.98), roughness=0.6),
        ),
    )




# ----------------------------------------------------------------------------- 相机
from isaaclab.sensors import CameraCfg

CAM_W, CAM_H = 320, 240   # 遥操作/采集用的小分辨率; 需要高清时改大

_pinhole = sim_utils.PinholeCameraCfg(focal_length=12.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.02, 20.0))


def _quat_mul(a, b):
    """(w,x,y,z) 四元数乘法 a⊗b (先 b 后 a)。"""
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return (w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2)


WRIST_CAM_POS = SPEC["wrist_cam_pos"]        # 末端坐标系下的安装位置 (见 ARM_SPECS)
WRIST_CAM_TILT_DEG = SPEC["wrist_cam_tilt_deg"]   # 绕末端 y 轴, 负 = 镜头偏向抓取中心一侧


def _wrist_cam(side: str) -> CameraCfg:
    """腕部相机。注意: 不能挂在 openarm_*_hand prim 下面 —— Isaac Sim 5.1 + Isaac Lab 2.3 里, 关节 link 的 prim 变换
    (USD/Fabric) 不会被物理更新 (只有 PhysX tensor 数据在动), 挂在 link 下的相机会永远停在生成时的零位。
    因此做成独立 prim, 由 update_wrist_cameras() 每步用 PhysX 的手部位姿 + 本地偏移驱动 (Camera.set_world_poses)。"""
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/WristCam_{side}",
        update_period=1.0 / 30.0,
        height=CAM_H, width=CAM_W,
        data_types=["rgb"],
        spawn=_pinhole,
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
    )


def _wrist_cam_local_offset():
    """腕部相机相对末端坐标系的 (pos, quat_wxyz), ros 约定 (相机前 +Z, 上 -Y)。
    先把相机 +Z 对到夹爪伸出方向 (v1: 末端 +z, 绕 z 转 90°; v2: 末端 -z, 绕 x 转 180°),
    再绕末端 y 轴加一点俯角, 让抓取中心落在画面里。"""
    half = math.radians(WRIST_CAM_TILT_DEG) / 2
    if SPEC["approach_sign"] > 0:
        q_align = (0.7071068, 0.0, 0.0, 0.7071068)     # +z 朝向: 绕 z 转 +90°
    else:
        q_align = (0.0, 1.0, 0.0, 0.0)                 # -z 朝向: 绕 x 转 180°
    q_tilt = (math.cos(half), 0.0, math.sin(half), 0.0)
    return WRIST_CAM_POS, _quat_mul(q_tilt, q_align)


def update_wrist_cameras(scene, robot):
    """每个仿真步 (scene.update 之前) 调用: 把两只腕部相机放到手部位姿 + 本地偏移处。"""
    from isaaclab.utils.math import quat_apply, quat_mul
    pos_l, quat_l = _wrist_cam_local_offset()
    pos_l = torch.tensor(pos_l, dtype=torch.float32, device=robot.device).unsqueeze(0)
    quat_l = torch.tensor(quat_l, dtype=torch.float32, device=robot.device).unsqueeze(0)
    for side in ("left", "right"):
        name = f"cam_{side}_wrist"
        if name not in scene.sensors:
            continue
        hid = robot.body_names.index(ee_body(side))
        hp = robot.data.body_pos_w[:, hid]
        hq = robot.data.body_quat_w[:, hid]
        cam_pos = hp + quat_apply(hq, pos_l.expand(hp.shape[0], -1))
        cam_quat = quat_mul(hq, quat_l.expand(hq.shape[0], -1))
        scene[name].set_world_poses(cam_pos, cam_quat, convention="ros")


HEAD_CAM_PITCH_DEG = 35.0   # 头部相机向下俯角


def _head_cam() -> CameraCfg:
    """头部相机: 立柱顶 (body_link + (0.08, 0, 0.92)), 朝 +x 向下俯 35°。world 约定 (前 +X, 上 +Z), 绕 y 轴正转 = 俯。"""
    half = math.radians(HEAD_CAM_PITCH_DEG) / 2
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{SPEC['body_link']}/head_cam",
        update_period=1.0 / 30.0,
        height=CAM_H, width=CAM_W,
        data_types=["rgb"],
        spawn=_pinhole,
        offset=CameraCfg.OffsetCfg(pos=(0.08, 0.0, 0.92), rot=(math.cos(half), 0.0, math.sin(half), 0.0), convention="world"),
    )


@configclass
class CoffeeSceneWithCamerasCfg(CoffeeSceneCfg):
    """咖啡场景 + 三个相机 (需要 --enable_cameras)。"""

    cam_head: CameraCfg = _head_cam()
    cam_left_wrist: CameraCfg = _wrist_cam("left")
    cam_right_wrist: CameraCfg = _wrist_cam("right")


CAMERA_NAMES = ("cam_head", "cam_left_wrist", "cam_right_wrist")
