# OpenArm 咖啡 Agent（仿真）

[English](README.md)

一个网页演示：Claude 在 Isaac Lab 的咖啡角里操作仿真的 OpenArm v2 双臂机器人。
在网页上输入指令，比如“做一杯咖啡，煮好后放到绿色出餐垫上”，页面会一步一步显示：

- 每个动作之前模型说的话
- 它调用的工具和参数
- 工具的回复
- 三路机载相机的画面

旁边还有场景的实时 3D 视图。

这个仓库里的东西都只在仿真里跑过，没有在真机上运行过。

![页面：实时 3D 视图和三路机载相机](docs/live3d/final_page.png)

## 包含什么

- **咖啡场景**（`src/coffee_world.py`、`src/sim_server.py`）
  - 机器人是 OpenArm v2 双臂，带头部相机和两个掌内相机。
  - 桌上有咖啡机、电热水壶、两个马克杯、奶壶、纸杯和电子秤，都是光轮（Lightwheel）的素材。
  - Isaac 进程在 `127.0.0.1:8771` 上用 HTTP 提供服务。
- **网页**（`src/web_app.py`、`src/static/`）
  - 用 aiohttp 运行在 `127.0.0.1:8780`。
  - WebSocket 实时推送刚体位姿和三路相机画面，页面用 three.js 画场景。
  - 跑完的任务可以导出成一个 HTML 文件。
- **两种 Agent 后端**
  - Claude Code CLI（无界面模式）：通过 MCP 服务器只开放机器人的工具（`src/openarm_sim_mcp.py`）。
  - Anthropic API（`src/api_backend.py`）：key 在网页上填，或者设环境变量 `ANTHROPIC_API_KEY`。key 只留在服务端，不会发到浏览器。
  - 每次运行都会显示用时、token 数和费用估算。
- **两种工具模式**
  - **仿真模式**（`src/tool_specs.py`、`src/tools.py`）：13 个工具，比如 `find_objects`、`pick`、`place`、`press_button`。这是“开卷”模式：物体位姿直接取自仿真器，抓取时物体会直接吸附在手上。
  - **真机模式**（`src/real_tools.py`、`src/real_bridge.py`）：实验室机器人 GUI（OpenarmGUI）的 12 个工具，名称、参数和文字都和原版一致，跑在仿真的桥接层上。
    - 模型拿不到仿真器里物体的真实位置。
    - 抓取完全靠摩擦。
    - 位置要用双目相机的 `locate` 自己测，测量误差可以在网页上设置。
    - 这个模式需要本机有一份 OpenarmGUI 代码，见下文。
- **真机模式的 harness**（`src/harness_real.py`）
  - 每个部件都可以单独开关：
    - 技能库：`compiled` 版，或者用 `locate` 测尺寸和空位的 `general` 版
    - 任务账本
    - 检查器
    - 图片模式
    - 让手臂让开视野
  - 场景知识写在场景卡里（`src/scene_cards/coffee_corner`）。
  - 随机布局生成器和回归测试（`src/layout_gen.py`、`src/regress_real.py`）用没调过参的新布局给 harness 打分。

## 环境要求

- Linux，NVIDIA 显卡。开发时用的是一张 16 GB 的卡。
- 一个装好 Isaac Sim 5.0 和 Isaac Lab 2.3 的 Python 环境，下文叫 `ISAAC_PYTHON`。
- 另一个给网页用的 Python 环境（3.10 或更新），装好 `requirements-web.txt`，下文叫 `WEB_PYTHON`。
- 已登录的 Claude Code CLI，或者一个 Anthropic API key。
- 光轮的咖啡素材。仓库里没有，原因见 `THIRD_PARTY.md`。
- 可选：要用真机模式的话，还需要一份 OpenarmGUI 代码。

## 安装

```bash
git clone https://github.com/Iverson0630/openarm-agentic-coffee.git
cd openarm-agentic-coffee

python3 -m venv .venv-web && .venv-web/bin/pip install -r requirements-web.txt
export WEB_PYTHON=$PWD/.venv-web/bin/python
export ISAAC_PYTHON=/path/to/your/isaaclab/python

# 光轮素材（需要 7 个，清单在 assets/README.md）
python3 -I scripts/download_lw_coffee_assets.py assets/lightwheel_coffee --tries 40 \
  --only fixtures:coffee_machine,fixtures:electric_kettle,objects:mug,objects:pitcher,objects:paper_cup,objects:digital_scale
```

光轮的接口每次随机返回该类别里的一个素材，已经下过的会跳过。如果清单里的 7 个还没下全，就把 `--tries` 调大。
如果你已经有这些素材，直接把 `LW_COFFEE_ASSETS` 设成它们所在的文件夹就行。

3D 视图用的机器人网格已经在仓库里了。物体的网格需要从素材导出：

```bash
OMNI_KIT_ACCEPT_EULA=YES $ISAAC_PYTHON scripts/export_meshes.py --headless
```

## 运行

```bash
bash scripts/start.sh      # 启动 Isaac 场景和网页，显示 ready 后打开 http://127.0.0.1:8780
bash scripts/stop.sh       # 两个都关掉
```

- Isaac 进程连续 1 小时没有请求会自己退出。
- 设 `R9_OVERVIEW=1` 会多开一个场景相机，导出和录视频时用。
- 运行记录存在 `data/` 下，可以用 `OAC_DATA_DIR` 改到别的地方。
- 只有在网页上点运行、让模型做任务时才花钱。只看场景不花钱。

### 真机模式

1. 启动前把 `OPENARM_GUI_DIR` 设成 OpenarmGUI 代码所在的文件夹。
2. 在网页的“API 设置”里选真机模式。

会从这份代码里读这些东西：
- 直接加载实验室的运动学、轨迹规划和提示文字：`openarm/shared/openarm_kin.py`、`trajectory.py`、`i18n.py`、`openarm/gui/lang_en.py`。
- 工具定义和系统提示从 `openarm/gui/assistant/openarm_mcp.py` 和 `api_agent.py` 里解析出来。

只读，不会写入这份代码。

如果没设 `OPENARM_GUI_DIR`，网页会拒绝在真机模式下开始任务，仿真模式照常能用。

## 测试

```bash
$WEB_PYTHON tests/test_api_backend.py    # API 后端和 key 的处理（离线）
$WEB_PYTHON tests/test_costs.py          # 费用计算（离线）
$WEB_PYTHON tests/test_harness.py        # harness 的开关和接线（离线，需要 OPENARM_GUI_DIR）
$WEB_PYTHON tests/test_real_mode.py      # 真机模式和实验室源码逐项对照（离线，需要 OPENARM_GUI_DIR）
$WEB_PYTHON tests/smoke_test.py --reset  # 在运行中的仿真上跑一遍脚本化的咖啡流程，不调用大模型
```

## 目录

```
src/            所有运行代码：Isaac 场景和服务、网页、Agent 后端、工具、harness、技能
  static/       网页（three.js 视图、中英文切换、机器人网格）
  scene_cards/  general 技能用的场景知识（文字和图片，不含坐标）
  skills/       harness 用的技能说明
scripts/        start.sh、stop.sh、env.sh、素材下载、网格导出、USD 转换、运行视频
experiments/    开发中用过的探测、脚本参考、评估和回归脚本
tests/          离线测试和仿真冒烟测试
assets/         OpenArm v2 的 USD，以及放光轮素材的位置
docs/           开发笔记（中文）、探测结果和截图
```

`docs/dev_notes_zh.md` 是开发日志，记录了每个阶段的设计选择和结果，全部是仿真结果。里面引用的运行数据没有放进仓库。

## 局限

- 只有仿真。真机模式还原的是实验室的工具接口，不是真实的机器人。
- 咖啡只是示意：机器“煮咖啡”时杯子里升起一个棕色圆盘，没有液体模拟。
- 仿真模式下物体位姿直接取自仿真器，抓取是吸附式的简化。
- 只有一张桌子、一套物体。布局生成器会移动、转动物体，也会换要拿的杯子，但不会换成别的物体。

## 许可证

本仓库的代码用 MIT 许可证，见 `LICENSE`。第三方部分及其许可证见 `THIRD_PARTY.md`。

## 致谢

- [Enactic](https://github.com/enactic) 的 OpenArm（机器人模型，Apache-2.0）
- 光轮（Lightwheel）的咖啡素材
- 3D 视图用的 [three.js](https://threejs.org)
- 仿真用的 NVIDIA Isaac Sim 和 Isaac Lab

大部分代码是用 Claude Code（Anthropic）写的。
