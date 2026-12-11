# Third-party material

| Part | Where | Source | Licence |
|---|---|---|---|
| OpenArm v2 bimanual USD | `assets/openarm_v2_bimanual/` | Converted with `scripts/convert_v2_usd.py` from the v2.0 URDF of [enactic/openarm_description](https://github.com/enactic/openarm_description) | Apache-2.0 (the original), the conversion is unchanged geometry |
| Robot mesh for the 3D view | `src/static/meshes/robot.glb` | Exported from the USD above with `scripts/export_meshes.py` | Apache-2.0 (the original) |
| three.js r170, OrbitControls, GLTFLoader, BufferGeometryUtils | `src/static/vendor/` | [mrdoob/three.js](https://github.com/mrdoob/three.js) | MIT, see `src/static/vendor/LICENSE` |
| Lightwheel coffee assets | not included | Lightwheel registry API, fetched with `scripts/download_lw_coffee_assets.py` | Not published. The assets are not in this repository. Check Lightwheel's terms before you use them. |
| Pictures of the scene | `src/scene_cards/`, `docs/` | Renders of the simulated scene (Isaac Sim) with the assets above | Same terms as this repository for the pictures |

The real-robot mode reads files of the OpenarmGUI repository at run time (`src/real_lab.py`, `src/real_specs.py`).
No file of that repository is copied here. `src/real_tools.py` and `src/real_bridge.py` re-implement the behaviour of
its assistant tools on a simulated robot.

Isaac Sim and Isaac Lab are not included. Install them yourself under their own licences.
