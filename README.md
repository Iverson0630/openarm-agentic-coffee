# OpenArm Agentic Coffee (simulation)

[中文说明](README_zh.md)

A browser demo in which Claude operates a simulated OpenArm v2 bimanual robot in an Isaac Lab coffee corner.
You type an instruction such as "make a coffee in the red mug and serve it on the coaster". The page then shows every
step. It shows what the model says before each action, the tool it calls with the arguments, the tool's reply and the
pictures of the three onboard cameras, next to a live 3D view of the scene.

Everything in this repository runs in simulation. No part of it has been run on the real robot.

![The page with the live 3D view and the three onboard cameras](docs/live3d/final_page.png)

## What is in it

- **Coffee world** (`src/coffee_world.py`, `src/sim_server.py`). The OpenArm v2 bimanual robot with a head camera and
  two palm cameras, a coffee machine, an electric kettle, two mugs, a pitcher, a paper cup and a pocket scale on a
  table. The props are Lightwheel assets. The Isaac process serves the world over HTTP on `127.0.0.1:8771`.
- **Web page** (`src/web_app.py`, `src/static/`). aiohttp on `127.0.0.1:8780`. A WebSocket streams the body poses and
  the three camera feeds, and the page draws the scene with three.js. A finished run can be exported as one HTML file.
- **Two agent backends.** The Claude Code CLI in headless mode, with an MCP server that offers only the robot's tools
  (`src/openarm_sim_mcp.py`). Or the Anthropic API (`src/api_backend.py`), with the key entered on the page or set in
  `ANTHROPIC_API_KEY`. The key stays on the server. The page shows the time, the tokens and an estimate of the cost
  of every run.
- **Two tool modes.**
  - *Simulation mode* (`src/tool_specs.py`, `src/tools.py`). 13 tools such as `find_objects`, `pick`, `place` and
    `press_button`. This mode is privileged. Object poses come straight from the simulator, and a grasp attaches the
    object to the hand.
  - *Real-robot mode* (`src/real_tools.py`, `src/real_bridge.py`). The 12 tools of the lab's robot GUI (OpenarmGUI),
    with the same names, arguments and texts, on a simulated bridge. The model never sees the simulator's ground
    truth.
    Grasps hold by friction, and positions come from a stereo `locate` with an error you can set on the page.
    This mode needs a checkout of OpenarmGUI (see below).
- **Harness for the real-robot mode** (`src/harness_real.py`). Each part has its own switch. There are skill
  libraries (`compiled`, or `general` skills that measure sizes and free space with `locate`), a task ledger, a
  checker, picture modes and an arm-parking option. Scene knowledge sits in a scene card
  (`src/scene_cards/coffee_corner`). A random layout generator and a regression runner (`src/layout_gen.py`,
  `src/regress_real.py`) score the harness on layouts it was not tuned on.

## Requirements

- Linux with an NVIDIA GPU. Development used one 16 GB card.
- Isaac Sim 5.0 and Isaac Lab 2.3 in one Python environment. This is `ISAAC_PYTHON` below.
- A second Python environment (3.10 or newer) for the web page, with `pip install -r requirements-web.txt`.
  This is `WEB_PYTHON` below.
- The Claude Code CLI, logged in, or an Anthropic API key.
- The Lightwheel coffee assets. They are not in this repository (see `THIRD_PARTY.md`).
- Optional. A checkout of OpenarmGUI for the real-robot mode.

## Setup

```bash
git clone https://github.com/Iverson0630/openarm-agentic-coffee.git
cd openarm-agentic-coffee

# web environment
python3 -m venv .venv-web && .venv-web/bin/pip install -r requirements-web.txt
export WEB_PYTHON=$PWD/.venv-web/bin/python
export ISAAC_PYTHON=/path/to/your/isaaclab/python

# Lightwheel assets (seven are needed, listed in assets/README.md)
python3 -I scripts/download_lw_coffee_assets.py assets/lightwheel_coffee --tries 40 \
  --only fixtures:coffee_machine,fixtures:electric_kettle,objects:mug,objects:pitcher,objects:paper_cup,objects:digital_scale
```

The registry returns a random asset of a category on each call and skips the ones already downloaded. Raise `--tries`
until the seven assets in `assets/README.md` are there. If you already have them, set `LW_COFFEE_ASSETS` to their
folder instead.

The robot mesh for the 3D view is included. The prop meshes are exported from the assets.

```bash
OMNI_KIT_ACCEPT_EULA=YES $ISAAC_PYTHON scripts/export_meshes.py --headless
```

## Run

```bash
bash scripts/start.sh      # starts the Isaac world and the web page, then prints "ready"
# open http://127.0.0.1:8780
bash scripts/stop.sh       # ends both
```

The Isaac process ends by itself after one hour without requests. `R9_OVERVIEW=1` adds a scene camera for exports
and videos. Run records go to `data/` (set `OAC_DATA_DIR` to put them elsewhere).

The language model costs money only when you start a run on the page. Looking at the scene is free.

### Real-robot mode

Set `OPENARM_GUI_DIR` to a checkout of OpenarmGUI before `start.sh`, then choose the mode under "API 设置" on the page.
The lab's kinematics, trajectory planner and message tables are loaded from that checkout
(`openarm/shared/openarm_kin.py`, `trajectory.py`, `i18n.py`, `openarm/gui/lang_en.py`). The tool definitions and the
system prompt are parsed from `openarm/gui/assistant/openarm_mcp.py` and `api_agent.py`. Nothing in the checkout is
written. Without `OPENARM_GUI_DIR` the page refuses to start a run in this mode, and the simulation mode works as usual.

## Tests

```bash
$WEB_PYTHON tests/test_api_backend.py    # API backend, key handling (offline)
$WEB_PYTHON tests/test_costs.py          # cost accounting (offline)
$WEB_PYTHON tests/test_harness.py        # harness switches and wiring (offline, needs OPENARM_GUI_DIR)
$WEB_PYTHON tests/test_real_mode.py      # real-robot mode against the lab's source (offline, needs OPENARM_GUI_DIR)
$WEB_PYTHON tests/smoke_test.py --reset  # scripted coffee flow on a running simulation, no language model
```

## Repository layout

```
src/            everything that runs (Isaac world and server, web page, agent backends, tools, harness, skills)
  static/       the page (three.js view, i18n, robot mesh)
  scene_cards/  scene knowledge for the general skills (text and pictures, no coordinates)
  skills/       skill notes for the harness
scripts/        start.sh, stop.sh, env.sh, asset download, mesh export, USD conversion, run videos
experiments/    probes, scripted references, evaluation and regression scripts used during development
tests/          offline tests and the simulation smoke test
assets/         OpenArm v2 USD, place for the Lightwheel assets
docs/           development notes (Chinese), probes and screenshots
```

`docs/dev_notes_zh.md` is the development log. It records the design choices and the results of every stage, all in
simulation. The run data it cites is not part of the repository.

## Limitations

- Simulation only. The real-robot mode reproduces the lab's tool interface, not the real robot.
- The coffee is only shown. A brown disc rises in the cup while the machine brews. There is no liquid.
- In the simulation mode object poses come from the simulator and grasps are assisted.
- The scene is one table with one set of props. The layout generator moves and turns them, and it can choose
  the cup, but it never swaps in other objects.

## License

MIT for the code in this repository, see `LICENSE`. Third-party parts and their licences are listed in
`THIRD_PARTY.md`.

## Acknowledgments

OpenArm by [Enactic](https://github.com/enactic) (robot description, Apache-2.0). Lightwheel for the coffee assets.
[three.js](https://threejs.org) for the 3D view. NVIDIA Isaac Sim and Isaac Lab for the simulation.
Most of the code was written with Claude Code (Anthropic).
