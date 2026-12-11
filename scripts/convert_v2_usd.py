#!/usr/bin/env python3
"""把 OpenArm v2.0 的官方 URDF 转成 Isaac Sim USD（官方 openarm_isaac_lab 只提供 v1 夹爪的 USD）。

产物：./assets/openarm_v2_bimanual/openarm_v2_bimanual.usd

做了三件事：
1. 把 URDF 里的 `package://openarm_description/...` 换成 openarm_description 的绝对路径（Isaac 的 URDF
   importer 不解析 ROS package:// ），写到临时 URDF；
2. 用 Isaac Lab 的 UrdfConverter 转换，fix_base=True（OpenArm 立在固定底座上），
   convert_mimic_joints_to_normal_joints=True（v2 两指是 mimic 齿轮同步，转成普通关节后两指各自可驱动）；
3. 打印转换后的关节/连杆名与限位，供 coffee_scene_cfg.py 对照。

用法：
  conda activate isaaclab23 && export OMNI_KIT_ACCEPT_EULA=YES
  python convert_v2_usd.py            # 已存在则跳过
  python convert_v2_usd.py --force    # 强制重新转换
"""

import argparse
import os
import re
import shutil
import tempfile

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Convert OpenArm v2.0 URDF to USD")
parser.add_argument("--force", action="store_true", help="re-convert even if the USD already exists")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
DESC = os.environ.get("OPENARM_DESCRIPTION_DIR", "")   # a checkout of enactic/openarm_description
URDF = os.path.join(DESC, "assets/robot/openarm_v2.0/urdf/example/v2.urdf")
OUT_DIR = os.path.join(os.path.dirname(HERE), "assets", "openarm_v2_bimanual")
OUT_NAME = "openarm_v2_bimanual.usd"
OUT_USD = os.path.join(OUT_DIR, OUT_NAME)


def resolve_package_paths(src: str) -> str:
    """package://openarm_description/X → <DESC>/X，写到临时文件并返回其路径。"""
    text = open(src, encoding="utf-8").read()
    text = text.replace("package://openarm_description/", DESC + "/")
    missing = [m for m in re.findall(r'filename="([^"]+)"', text) if not os.path.exists(m)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} mesh(es) not found, e.g. {missing[0]}")
    tmp = os.path.join(tempfile.mkdtemp(prefix="openarm_v2_"), "v2_abs.urdf")
    open(tmp, "w", encoding="utf-8").write(text)
    print(f"[convert] resolved URDF → {tmp}", flush=True)
    return tmp


def main():
    if os.path.exists(OUT_USD) and not args_cli.force:
        print(f"[convert] already exists: {OUT_USD}  (use --force to redo)", flush=True)
    else:
        if args_cli.force and os.path.isdir(OUT_DIR):
            shutil.rmtree(OUT_DIR)
        urdf_abs = resolve_package_paths(URDF)
        cfg = UrdfConverterCfg(
            asset_path=urdf_abs,
            usd_dir=OUT_DIR,
            usd_file_name=OUT_NAME,
            fix_base=True,                                  # 立柱底座固定
            merge_fixed_joints=False,                       # 保留 ee_base_link 等, 便于挂相机/参考系
            convert_mimic_joints_to_normal_joints=True,     # v2 两指是 mimic, 转成普通关节分别驱动
            collider_type="convex_hull",
            self_collision=False,
            force_usd_conversion=True,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                target_type="position",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=400.0, damping=80.0),
            ),
        )
        conv = UrdfConverter(cfg)
        print(f"[convert] USD written → {conv.usd_path}", flush=True)

    # ---- 校验: 载入并打印关节 / 连杆
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sim import SimulationContext

    sim = SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, device=args_cli.device))
    robot = Articulation(ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=OUT_USD),
        actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=400.0, damping=80.0)},
    ))
    sim.reset()
    lims = robot.data.joint_pos_limits[0]
    print(f"[convert] bodies ({len(robot.body_names)}): {robot.body_names}", flush=True)
    print(f"[convert] joints ({len(robot.joint_names)}):", flush=True)
    for i, n in enumerate(robot.joint_names):
        print(f"           {n:34s} [{lims[i,0].item():+.4f}, {lims[i,1].item():+.4f}]", flush=True)
    sim._disable_app_control_on_stop_handle = True


if __name__ == "__main__":
    main()
    simulation_app.close()
