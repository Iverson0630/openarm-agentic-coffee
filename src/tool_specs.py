"""Tool definitions of the simulated OpenArm coffee demo (MCP server name "openarm"). Standard library only.

The first group has the names, arguments and meaning of the lab's assistant tools (OpenarmGUI
openarm/gui/assistant/openarm_mcp.py), so prompts can later go to the real robot. Rotations, locate,
calibrate_camera, move_joints and execute_trajectory are not offered here. The second group are module tools
of this simulation (perception from the simulator, skills and a replayed button press).
"""

INSTRUCTIONS = """\
You control a SIMULATED OpenArm v2 bimanual robot (two 7-DOF arms with pinch grippers) in a coffee corner
(Isaac Sim). Nothing here reaches the real robot.
Frame (metres): origin at the base of the robot's body column, +x forward, +y to the robot's left, +z up.
Coffee: put a cup under the machine's spout, press the start button, the machine brews for about 10 s while the
cup fills (the coffee is only shown, there is no liquid), then serve the cup on the green serving coaster.
"""

_ARM = {"type": "string", "enum": ["left", "right"]}
_SIDE_TARGET = {"type": "object", "properties": {
    "x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"},
    "gripper": {"type": "number", "minimum": 0, "maximum": 1}}, "additionalProperties": False}

READ = {"readOnlyHint": True}
MOVE = {"readOnlyHint": False, "destructiveHint": False}

TOOLS = [
    # ---------------------------------------------------------------- the lab's tools (same names)
    {"name": "observe", "annotations": READ,
     "description": "One call for everything you need before acting: both arms' grasp points, gripper openings and "
                    "whether a hand holds something, the objects on the table with their positions, the coffee "
                    "machine's state, plus the head and both palm camera pictures (the scene camera instead of the "
                    "palm cameras when the simulation runs with one).",
     "inputSchema": {"type": "object", "properties": {"max_width": {"type": "integer", "default": 512}},
                     "additionalProperties": False}},
    {"name": "look", "annotations": READ,
     "description": "Current frames from the camera slots: 1 head (头部), 2 left palm camera (左掌, inside the left hand, looking along the fingers), 3 right palm camera (右掌), "
                    "4 scene camera (only when the simulation runs with one, off by default). Omit slots to get all "
                    "available cameras. Each image costs context.",
     "inputSchema": {"type": "object", "properties": {
         "slots": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 4}},
         "max_width": {"type": "integer", "default": 512}}, "additionalProperties": False}},
    {"name": "get_robot_state", "annotations": READ,
     "description": "Joint angles, grasp-point positions, gripper openings, held objects, saved poses and the "
                    "coffee machine state, as JSON.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "move_to", "annotations": MOVE,
     "description": "Move one or both arms' grasp points to ABSOLUTE targets, then return the new state and camera "
                    "views. Each arm target is a dict, every key optional (left out = keep): x, y, z in metres, "
                    "gripper 0 closed .. 1 open (applied on arrival; closing on an object holds it). The hand keeps "
                    "pointing down. If a target is out of reach nothing moves. speed_cm_s max 15.",
     "inputSchema": {"type": "object", "properties": {"left": _SIDE_TARGET, "right": _SIDE_TARGET,
                                                       "speed_cm_s": {"type": "number", "default": 10}},
                     "additionalProperties": False}},
    {"name": "move_grasp_point", "annotations": MOVE,
     "description": "Move one arm's grasp point by a small relative offset in cm (cap 8 cm per axis). frame "
                    "'world' (x forward, y left, z up) or 'gripper' (+z runs from the fingertips back toward the "
                    "wrist). Refuses without moving if the target is out of reach.",
     "inputSchema": {"type": "object", "properties": {
         "arm": _ARM, "dx_cm": {"type": "number", "default": 0}, "dy_cm": {"type": "number", "default": 0},
         "dz_cm": {"type": "number", "default": 0}, "frame": {"type": "string", "enum": ["world", "gripper"],
                                                             "default": "world"}},
         "required": ["arm"], "additionalProperties": False}},
    {"name": "set_gripper", "annotations": MOVE,
     "description": "Open or close a gripper: 0 = fully closed, 1 = fully open. After closing, the reply says "
                    "whether the gripper is HOLDING an object or closed on nothing. Opening releases a held object.",
     "inputSchema": {"type": "object", "properties": {"arm": _ARM, "open_fraction": {"type": "number", "minimum": 0,
                                                                                       "maximum": 1}},
                     "required": ["arm", "open_fraction"], "additionalProperties": False}},
    {"name": "go_to_pose", "annotations": MOVE,
     "description": "Move an arm to a saved pose. Saved poses: 'ready' (the start pose, hands in front of the "
                    "body above the table).",
     "inputSchema": {"type": "object", "properties": {"arm": _ARM, "name": {"type": "string", "enum": ["ready"]}},
                     "required": ["arm", "name"], "additionalProperties": False}},
    {"name": "hold_all", "annotations": {"readOnlyHint": False, "destructiveHint": False},
     "description": "Immediately freeze both arms where they are. Always allowed.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    # ---------------------------------------------------------------- module tools of this simulation
    {"name": "find_objects", "annotations": READ,
     "description": "Perception module: every object on the table with its bottom-centre position, size and state "
                    "(on the table, held, under the spout, on the serving coaster, how full of coffee), the "
                    "spout, the drip tray, the start button and the serving coaster. Text only, no pictures.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "pick", "annotations": MOVE,
     "description": "Grasp skill: open the gripper, move above the object, descend, close, lift about 10 cm. "
                    "object: mug_red, mug_cream, paper_cup or pitcher. arm 'auto' takes the arm on the object's "
                    "side. The reply says whether the hand now HOLDS the object.",
     "inputSchema": {"type": "object", "properties": {
         "object": {"type": "string", "enum": ["mug_red", "mug_cream", "paper_cup", "pitcher"]},
         "arm": {"type": "string", "enum": ["auto", "left", "right"], "default": "auto"}},
         "required": ["object"], "additionalProperties": False}},
    {"name": "place", "annotations": MOVE,
     "description": "Place skill for the object in a hand: carry it above the target, lower it until it stands, "
                    "release, move the hand away. target: 'under_spout' (on the drip tray of the coffee machine), "
                    "'serving_spot' (the green coaster), or 'table' with x and y in metres (bottom centre).",
     "inputSchema": {"type": "object", "properties": {
         "target": {"type": "string", "enum": ["under_spout", "serving_spot", "table"]},
         "x": {"type": "number"}, "y": {"type": "number"}, "arm": _ARM},
         "required": ["target"], "additionalProperties": False}},
    {"name": "press_button", "annotations": MOVE,
     "description": "Replayed fixed motion (as the lab replays lid and button motions): press the coffee machine's "
                    "start button with an empty hand and pull back. Pressing start begins brewing (about 10 s); "
                    "coffee goes into whatever cup stands under the spout, or into the drip tray if none does.",
     "inputSchema": {"type": "object", "properties": {"name": {"type": "string", "enum": ["start"],
                                                                "default": "start"},
                                                       "arm": _ARM}, "additionalProperties": False}},
    {"name": "wait", "annotations": READ,
     "description": "Let simulated time pass (1 to 30 s), for example while the machine brews. Returns the machine "
                    "state, the cups' coffee levels and the head camera picture.",
     "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number", "minimum": 1, "maximum": 30}},
                     "required": ["seconds"], "additionalProperties": False}},
]

NAMES = [t["name"] for t in TOOLS]
LABELS_ZH = {"observe": "观察", "look": "看相机", "get_robot_state": "读机器人状态", "move_to": "移动到",
             "move_grasp_point": "微调抓取点", "set_gripper": "夹爪开合", "go_to_pose": "回到姿态",
             "hold_all": "全部停住", "find_objects": "找物体", "pick": "抓取", "place": "放置",
             "press_button": "按按钮", "wait": "等待"}
LABELS_EN = {"observe": "Observe", "look": "Look", "get_robot_state": "Read robot state", "move_to": "Move to",
             "move_grasp_point": "Nudge grasp point", "set_gripper": "Gripper", "go_to_pose": "Go to pose",
             "hold_all": "Hold all", "find_objects": "Find objects", "pick": "Pick", "place": "Place",
             "press_button": "Press button", "wait": "Wait"}


def check_args(name, args):
    """Small schema check (types, enums, required, unknown keys). Returns an error text or None."""
    spec = next((t for t in TOOLS if t["name"] == name), None)
    if spec is None:
        return f"unknown tool {name}"
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    props = spec["inputSchema"].get("properties", {})
    for k in spec["inputSchema"].get("required", []):
        if k not in args:
            return f"missing argument {k}"
    kinds = {"string": str, "number": (int, float), "integer": int, "array": list, "object": dict, "boolean": bool}
    for k, v in args.items():
        if k not in props:
            return f"unknown argument {k} (allowed: {', '.join(props) or 'none'})"
        p = props[k]
        t = p.get("type")
        if v is None:
            continue
        if t and not isinstance(v, kinds[t]) or (t in ("number", "integer") and isinstance(v, bool)):
            return f"argument {k} must be of type {t}"
        if "enum" in p and v not in p["enum"]:
            return f"argument {k} must be one of {p['enum']}"
        if t == "object":
            sub = p.get("properties", {})
            for kk in v:
                if kk not in sub:
                    return f"unknown key {kk} in {k} (allowed: {', '.join(sub)})"
    return None
