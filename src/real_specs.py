"""Tool definitions of the real-robot mode, parsed from the lab's MCP server (standard library only, simulation only).

The lab's assistant tools live in OpenarmGUI openarm/gui/assistant/openarm_mcp.py (read-only). That file needs the
MCP SDK and a running GUI, so it is parsed here, never imported or run:
  * the 12 tools in their order, each with the docstring as description (as the lab's MCP server sends it, the raw
    docstring of Python 3.11, the lab environment), a JSON input schema built from the signature the way pydantic
    writes it for the lab's server, and the READ / MOVE annotations
  * INSTRUCTIONS, verbatim
  * SYSTEM_EXTRA of api_agent.py (the lab's API route appends it to INSTRUCTIONS), verbatim
check_args is the lab's valid_input (api_agent.py): required keys present, no unknown keys, plain JSON types for the
fields that have one. Union-typed fields are checked by the tool itself, as in the lab.
"""
import ast
import hashlib
import os

import paths

LAB_GUI = paths.OPENARM_GUI_DIR          # set OPENARM_GUI_DIR, the real-robot mode is off without it
MCP_FILE = os.path.join(LAB_GUI, 'openarm', 'gui', 'assistant', 'openarm_mcp.py')
API_AGENT_FILE = os.path.join(LAB_GUI, 'openarm', 'gui', 'assistant', 'api_agent.py')
HERE = os.path.dirname(os.path.abspath(__file__))
AVAILABLE = bool(LAB_GUI) and os.path.isfile(MCP_FILE) and os.path.isfile(API_AGENT_FILE)


def _module_ast(path):
    with open(path, encoding='utf-8') as f:
        return ast.parse(f.read(), filename=path)


def _string_const(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def _annotation_schema(ann):
    """JSON schema of a parameter annotation, as pydantic writes it for the lab's MCP server."""
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):        # X | None
        return {'anyOf': [{'type': 'null'} if isinstance(s, ast.Constant) and s.value is None else _annotation_schema(s)
                          for s in (ann.left, ann.right)]}
    if isinstance(ann, ast.Name):
        return {'int': {'type': 'integer'}, 'float': {'type': 'number'}, 'str': {'type': 'string'},
                'bool': {'type': 'boolean'}, 'dict': {'type': 'object', 'additionalProperties': True},
                'list': {'type': 'array', 'items': {}}}[ann.id]
    if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
        if ann.value.id == 'list':
            return {'type': 'array', 'items': _annotation_schema(ann.slice)}
        if ann.value.id == 'dict':
            _k, v = ann.slice.elts
            return {'type': 'object', 'additionalProperties': _annotation_schema(v)}
    raise ValueError(f'annotation not handled: {ast.unparse(ann)}')


def _title(name):
    return ' '.join(w.capitalize() for w in name.split('_'))


def _tool_annotations(deco):
    named = {'READ': {'readOnlyHint': True, 'openWorldHint': False},
             'MOVE': {'readOnlyHint': False, 'destructiveHint': True, 'openWorldHint': True}}
    for kw in getattr(deco, 'keywords', []):
        if kw.arg != 'annotations':
            continue
        v = kw.value
        if isinstance(v, ast.Name):
            return dict(named[v.id])
        if isinstance(v, ast.Call):
            keys = {'read_only_hint': 'readOnlyHint', 'destructive_hint': 'destructiveHint',
                    'open_world_hint': 'openWorldHint', 'idempotent_hint': 'idempotentHint'}
            return {keys.get(k.arg, k.arg): ast.literal_eval(k.value) for k in v.keywords}
    return {}


def _lab_tools():
    tree = _module_ast(MCP_FILE)
    out = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        deco = next((d for d in node.decorator_list if isinstance(d, ast.Call) and ast.unparse(d.func) == 'mcp.tool'),
                    None)
        if deco is None:
            continue
        a = node.args
        defaults = [None] * (len(a.args) - len(a.defaults)) + list(a.defaults)
        props, required = {}, []
        for arg, default in zip(a.args, defaults):
            sch = dict(_annotation_schema(arg.annotation))
            sch['title'] = _title(arg.arg)
            if default is None:
                required.append(arg.arg)
            else:
                sch['default'] = ast.literal_eval(default)
            props[arg.arg] = sch
        schema = {'type': 'object', 'properties': props, 'title': f'{node.name}Arguments'}
        if required:
            schema['required'] = required
        out.append({'name': node.name, 'description': ast.get_docstring(node, clean=False) or '',
                    'inputSchema': schema, 'annotations': _tool_annotations(deco)})
    return out


if AVAILABLE:
    TOOLS = _lab_tools()
    INSTRUCTIONS = _string_const(_module_ast(MCP_FILE), 'INSTRUCTIONS')
    SYSTEM_EXTRA = _string_const(_module_ast(API_AGENT_FILE), 'SYSTEM_EXTRA')
else:                                    # no OpenarmGUI checkout: the simulation mode still works
    TOOLS, INSTRUCTIONS, SYSTEM_EXTRA = [], '', ''
NAMES = [t['name'] for t in TOOLS]
PREAMBLE_FILE = os.path.join(HERE, 'agent_prompt_real.md')

LABELS_ZH = {'observe': '观察', 'move_to': '移动到', 'get_robot_state': '读机器人状态', 'look': '看相机',
             'locate': '测位置', 'calibrate_camera': '相机标定', 'move_grasp_point': '微调抓取点',
             'move_joints': '转关节', 'set_gripper': '夹爪开合', 'go_to_pose': '回到姿态',
             'execute_trajectory': '执行轨迹', 'hold_all': '全部停住'}
LABELS_EN = {'observe': 'Observe', 'move_to': 'Move to', 'get_robot_state': 'Read robot state', 'look': 'Look',
             'locate': 'Locate', 'calibrate_camera': 'Camera calibration', 'move_grasp_point': 'Nudge grasp point',
             'move_joints': 'Move joints', 'set_gripper': 'Gripper', 'go_to_pose': 'Go to pose',
             'execute_trajectory': 'Trajectory', 'hold_all': 'Hold all'}


def system_prompt(lang_line='', extra='', general=False):
    """System prompt of a real-mode run, the same for both backends: this demo's preamble (simulation notice and
    scene, no positions), then the lab's INSTRUCTIONS and SYSTEM_EXTRA verbatim, then the harness's text for the tools
    its switches add (harness_real.prompt_extra), then the page's language line."""
    pre_file = PREAMBLE_FILE.replace('agent_prompt_real.md', 'agent_prompt_real_general.md') if general else PREAMBLE_FILE
    with open(pre_file, encoding='utf-8') as f:      # general: no scene paragraph, the scene card comes in extra
        pre = f.read().rstrip()
    parts = [pre, INSTRUCTIONS.rstrip(), SYSTEM_EXTRA.strip()]
    if extra:
        parts.append(extra.strip())
    if lang_line:
        parts.append(lang_line)
    return '\n\n'.join(parts) + '\n'


def check_args(name, args):
    """The lab's valid_input (api_agent.py) with a reason. None if the call may run."""
    spec = next((t for t in TOOLS if t['name'] == name), None)
    if spec is None:
        return f'unknown tool {name}'
    if not isinstance(args, dict):
        return 'arguments must be a JSON object'
    schema = spec['inputSchema']
    props = schema.get('properties', {})
    for k in schema.get('required', []):
        if k not in args:
            return f'missing argument {k}'
    for k in args:
        if k not in props:
            return f'unknown argument {k} (allowed: {", ".join(props) or "none"})'
    kinds = {'string': str, 'number': (int, float), 'integer': int, 'boolean': bool, 'array': list, 'object': dict}
    for k, v in args.items():
        want = props[k].get('type')
        if v is None or want not in kinds:
            continue
        if not isinstance(v, kinds[want]) or (want in ('number', 'integer') and isinstance(v, bool)):
            return f'argument {k} must be of type {want}'
    return None


def source_hashes():
    out = {}
    if not AVAILABLE:
        return out
    for p in (MCP_FILE, API_AGENT_FILE):
        with open(p, 'rb') as f:
            out[os.path.relpath(p, LAB_GUI)] = hashlib.sha1(f.read()).hexdigest()[:12]
    return out
