#!/usr/bin/env python3
"""Offline tests of the real-robot mode (simulation only, no Isaac, no API calls, no money).

    python tests/test_real_mode.py

A. The tool definitions parsed from the lab's openarm_mcp.py and api_agent.py (real_specs.py).
B. Every constant copied from the lab's code (real_bridge.py) against the lab's source.
C. The bridge and the 12 tools on a fake kinematic world (joints follow their targets, a fake object can stop the
   fingers, a synthetic head camera sees a table): replies, refusals, the HOLDING verdict, locate's error and refusals.
D. The MCP server in real mode against a fake simulation: 12 tools, the lab's content order, nothing hidden leaks.
E. The API backend in real mode: tool list, input check, tool_result content.
F. The web app: settings, the mode switch sent to the simulation, run records, the system prompt, the export.
"""
import ast
import asyncio
import base64
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import real_bridge as B  # noqa: E402
import real_specs as RS  # noqa: E402
import real_tools as RT  # noqa: E402

LAB = RS.LAB_GUI
RESULTS = []
TMP = tempfile.mkdtemp(prefix='r9_real_test_')


def check(name, cond, info=''):
    RESULTS.append((name, bool(cond)))
    print(('PASS ' if cond else 'FAIL ') + name + ('' if cond else f'  -> {str(info)[:400]}'), flush=True)


# ------------------------------------------------------------------------------------------------ A. specs
def test_specs():
    tree = ast.parse(open(RS.MCP_FILE).read())
    lab_tools = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and any(isinstance(d, ast.Call) and ast.unparse(d.func) == 'mcp.tool' for d in n.decorator_list)]
    check('12 tools, in the lab file\'s order', RS.NAMES == [n.name for n in lab_tools] and len(RS.NAMES) == 12, RS.NAMES)
    check('descriptions are the lab docstrings verbatim',
          all(t['description'] == ast.get_docstring(n, clean=False) for t, n in zip(RS.TOOLS, lab_tools)))
    src = open(RS.MCP_FILE).read()
    check('INSTRUCTIONS verbatim', RS.INSTRUCTIONS.startswith('You control an OpenArm v2 bimanual robot')
          and 'Done means verified' in RS.INSTRUCTIONS and RS.INSTRUCTIONS.splitlines()[0] in src)
    check('SYSTEM_EXTRA verbatim', 'a grasp counts only when the gripper reports HOLDING' in RS.SYSTEM_EXTRA)
    sch = {t['name']: t['inputSchema'] for t in RS.TOOLS}
    check('locate schema: points required, list of lists of numbers',
          sch['locate']['required'] == ['points'] and sch['locate']['properties']['points']['items']['items']['type'] == 'number')
    check('move_to schema: left/right object or null, speed default 10',
          sch['move_to']['properties']['left']['anyOf'][1] == {'type': 'null'}
          and sch['move_to']['properties']['speed_cm_s']['default'] == 10.0 and 'required' not in sch['move_to'])
    check('annotations: observe read-only, move_to destructive, hold_all not destructive',
          RS.TOOLS[0]['annotations'].get('readOnlyHint') is True
          and RS.TOOLS[1]['annotations'].get('destructiveHint') is True
          and RS.TOOLS[-1]['annotations'] == {'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True})
    check('check_args: valid call passes', RS.check_args('set_gripper', {'arm': 'left', 'open_fraction': 0.5}) is None)
    check('check_args: missing required', 'missing' in (RS.check_args('set_gripper', {'arm': 'left'}) or ''))
    check('check_args: unknown key', 'unknown argument' in (RS.check_args('observe', {'foo': 1}) or ''))
    check('check_args: wrong plain type', 'type' in (RS.check_args('set_gripper', {'arm': 'left', 'open_fraction': 'x'}) or ''))
    check('check_args: bool is not a number', RS.check_args('set_gripper', {'arm': 'left', 'open_fraction': True}) is not None)
    check('check_args: union fields left to the tool (as the lab)', RS.check_args('move_to', {'left': 'nonsense'}) is None)
    sp = RS.system_prompt('The page the person watches is in English.')
    check('system prompt: preamble, lab INSTRUCTIONS and SYSTEM_EXTRA verbatim, language line last',
          sp.startswith('You are the assistant of a SIMULATED') and RS.INSTRUCTIONS.rstrip() in sp
          and RS.SYSTEM_EXTRA.strip() in sp and sp.rstrip().endswith('in English.'))
    check('system prompt: no positions of objects', not any(s in sp for s in ('0.40', '0.03', 'bottom centre')))


# ------------------------------------------------------------------------------------------------ B. constants
def _consts(path, names, extra=None):
    tree = ast.parse(open(path).read())
    env = {'math': math, **(extra or {})}
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                ids = [t.id] if isinstance(t, ast.Name) else [e.id for e in getattr(t, 'elts', []) if isinstance(e, ast.Name)]
                if any(i in names for i in ids):
                    val = eval(compile(ast.Expression(node.value), path, 'eval'), env)
                    if len(ids) == 1:
                        out[ids[0]] = val
                        env[ids[0]] = val
                    else:
                        for i, v in zip(ids, val):
                            out[i] = v
                            env[i] = v
    return out


def test_constants():
    srv = _consts(os.path.join(LAB, 'openarm/robot/server.py'),
                  {'JOINT_LIMITS', 'JOINT_LIMITS_BY_SIDE', 'LIMIT_MARGIN', 'GRIPPER_DEFAULT', 'DEFAULT_KP', 'DEFAULT_KD',
                   'GRIP_SQUEEZE', 'GRIP_KP', 'GRIP_KD', 'GRIP_TAU_MIN', 'GRIP_TAU_MAX', 'GRIP_TAU_DEFAULT'})
    check('server: joint limits (7 arm joints) and left mirror',
          srv['JOINT_LIMITS'][:7] == B.JOINT_LIMITS and srv['JOINT_LIMITS_BY_SIDE']['left'][:7] == B.JOINT_LIMITS_BY_SIDE['left'],
          (srv['JOINT_LIMITS'], B.JOINT_LIMITS))
    check('server: limit margin, gripper ends', srv['LIMIT_MARGIN'] == B.LIMIT_MARGIN and srv['GRIPPER_DEFAULT'] == B.GRIPPER_ENDS)
    check('server: arm gains', srv['DEFAULT_KP'] == B.DEFAULT_KP and srv['DEFAULT_KD'] == B.DEFAULT_KD)
    check('server: gripper law', abs(srv['GRIP_SQUEEZE'] - B.GRIP_SQUEEZE) < 1e-12 and srv['GRIP_KP'] == B.GRIP_KP
          and srv['GRIP_KD'] == B.GRIP_KD and srv['GRIP_TAU_DEFAULT'] == B.GRIP_TAU_DEFAULT)
    br = _consts(os.path.join(LAB, 'openarm/gui/assistant/claude_bridge.py'),
                 {'MAX_STEP_M', 'MAX_STEP_DEG', 'MAX_JOINT_STEP_DEG', 'STEP_M_RANGE', 'STEP_DEG_RANGE',
                  'JOINT_STEP_DEG_RANGE', 'IK_OK_M', 'BLOCKED_CM', 'HOLD_GAP'})
    check('bridge: step caps, IK tolerance, BLOCKED and HOLDING thresholds',
          all(br[k] == getattr(B, k) for k in br) and len(br) == 9, br)
    sd = _consts(os.path.join(LAB, 'openarm/gui/camera/stereo_depth.py'),
                 {'MIN_DEPTH_M', 'MAX_DEPTH_M', 'MIN_SCORE', 'MIN_TEXTURE'})
    cd = _consts(os.path.join(LAB, 'openarm/gui/camera/camera_depth.py'), {'MARK_WIDTH', 'MAX_POINTS'})
    cs = _consts(os.path.join(LAB, 'openarm/gui/camera/cameras.py'), {'N_SLOTS'})
    check('depth service thresholds', sd['MIN_DEPTH_M'] == B.MIN_DEPTH_M and sd['MAX_DEPTH_M'] == B.MAX_DEPTH_M
          and sd['MIN_SCORE'] == B.MIN_SCORE and sd['MIN_TEXTURE'] == B.MIN_TEXTURE and cd['MARK_WIDTH'] == B.MARK_WIDTH
          and cd['MAX_POINTS'] == B.MAX_POINTS and cs['N_SLOTS'] == B.N_SLOTS)
    lam = B.gripper_command(0.0)
    check('gripper law: closed goal is squeezed 15 deg past closed', abs(lam - math.radians(15)) < 1e-9, lam)
    check('gripper law: open goal stays open', abs(B.gripper_command(-0.75) + 0.75) < 1e-12)
    bias, sigma = B.locate_error_model(7, 2.0)
    check('error model: bias 0.87 x level, noise 0.5 x level RMS', abs(np.linalg.norm(bias) - 0.0174) < 1e-9
          and abs(sigma * math.sqrt(3) - 0.01) < 1e-12)


# ------------------------------------------------------------------------------------------------ C. fake world
NAMES = ([f'openarm_left_joint{i}' for i in range(1, 8)] + [f'openarm_right_joint{i}' for i in range(1, 8)]
         + ['openarm_left_finger_joint1', 'openarm_left_finger_joint2', 'openarm_right_finger_joint1',
            'openarm_right_finger_joint2'])
READY = [-1.0, -0.15, 0, 1.3, 0, 0.4, 0, 1.0, 0.15, 0, 1.3, 0, -0.4, 0, 0.7854, 0.7854, -0.7854, -0.7854]


class FakeData:
    def __init__(self):
        n = len(NAMES)
        self.joint_pos = torch.tensor([READY], dtype=torch.float32)
        self.joint_vel = torch.zeros((1, n))
        self.default_joint_pos = self.joint_pos.clone()
        self.joint_pos_target = self.joint_pos.clone()
        self.joint_stiffness = torch.full((1, n), 400.0)
        self.joint_damping = torch.full((1, n), 80.0)
        self.joint_effort_limits = torch.full((1, n), 40.0)


class FakeShapeView:
    max_shapes = 1


class FakeSimView:
    def create_rigid_body_view(self, path):
        return FakeShapeView()


class FakePhysxView:
    """One collision shape per link, as PhysX material properties (static, dynamic, restitution)."""
    LINKS = ['world', 'openarm_body_link0'] + [f'openarm_{s}_{n}' for s in ('left', 'right') for n in
                                               ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6',
                                                'ee_base_link', 'ee_link1', 'ee_link2')]

    def __init__(self):
        self.link_paths = [[f'/World/envs/env_0/Robot/{n}' for n in self.LINKS]]
        self.props = torch.tensor([[[0.5, 0.5, 0.0]] * len(self.LINKS)])

    def get_material_properties(self):
        return self.props.clone()

    def set_material_properties(self, props, ids):
        self.props = props.clone()


class FakeRobot:
    def __init__(self):
        self.joint_names = list(NAMES)
        self.data = FakeData()
        self.root_physx_view = FakePhysxView()
        self._physics_sim_view = FakeSimView()

    def set_joint_position_target(self, t, joint_ids):
        self.data.joint_pos_target[0, joint_ids] = t[0]

    def write_joint_stiffness_to_sim(self, v, joint_ids=None):
        self.data.joint_stiffness[0, joint_ids] = v[0] if isinstance(v, torch.Tensor) else v

    def write_joint_damping_to_sim(self, v, joint_ids=None):
        self.data.joint_damping[0, joint_ids] = v[0] if isinstance(v, torch.Tensor) else v

    def write_joint_effort_limit_to_sim(self, v, joint_ids=None):
        self.data.joint_effort_limits[0, joint_ids] = v[0] if isinstance(v, torch.Tensor) else v


class FakeSimCtx:
    device = 'cpu'


class FakeWorld:
    """Joints follow their targets (first order, 15/s). A fake object between the left fingers stops them at
    0.28 rad. A synthetic head camera (the user's intrinsics and pose) sees the table plane: the right half of the
    picture is a checkerboard, the left half is blank."""
    dt = 1.0 / 120.0
    FILL_MAX = 0.75

    def __init__(self, image_dir):
        self.robot, self.sim = FakeRobot(), FakeSimCtx()
        self.sim_time, self.image_dir = 0.0, image_dir
        self.has_right_eye = False
        self.real = None
        self.object_in_left = False
        self.brew = {'state': 'idle'}
        self.fill = {'mug_red': 0.0}
        self.cams = ('head', 'left_wrist', 'right_wrist')
        h, w = 240, 320
        self.K = np.array([[183.2498, 0, 160.0], [0, 183.2498, 120.0], [0, 0, 1.0]])
        self.p_cam = np.array([0.08, 0.0, 0.92])
        a = math.radians(35)                       # ROS camera axes in the world: x right (-y), y down, z forward
        zf = np.array([math.cos(a), 0, -math.sin(a)])
        xr = np.array([0, -1.0, 0])
        yd = np.cross(zf, xr)
        self.R_cam = np.stack([xr, yd, zf], 1)
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        d = np.stack([(uu + 0.5 - 160) / 183.2498, (vv + 0.5 - 120) / 183.2498, np.ones_like(uu, dtype=float)], -1)
        dw = d @ self.R_cam.T
        t = (0.55 - self.p_cam[2]) / dw[..., 2]
        self.depth = np.where(t > 0, t, np.inf)
        rgb = np.full((h, w, 3), 200, np.uint8)
        pts = self.p_cam + dw * t[..., None]
        chk = ((np.floor(pts[..., 0] / 0.02) + np.floor(pts[..., 1] / 0.02)) % 2).astype(bool)
        rgb[(uu >= w // 2) & chk] = 40
        self.rgb = rgb

    def run(self, seconds):
        n = max(1, int(round(seconds / self.dt)))
        for _ in range(n):
            if self.real is not None:
                self.real.control_step(self.dt)
            d = self.robot.data
            q = d.joint_pos + (d.joint_pos_target - d.joint_pos) * min(1.0, 15 * self.dt)
            if self.object_in_left:
                q[0, 14] = max(float(q[0, 14]), 0.28)
            q[0, 15] = q[0, 14]                    # finger_joint2 is the rigid mimic of the motor finger
            q[0, 17] = q[0, 16]
            d.joint_vel = (q - d.joint_pos) / self.dt
            d.joint_pos = q
            self.sim_time += self.dt

    def render_fresh(self):
        pass

    def cam_rgb(self, cam):
        return self.rgb.copy()

    def cam_depth(self, cam='head'):
        return self.depth

    def cam_pose(self, cam):
        return self.K, self.p_cam, self.R_cam

    def cam_size(self, cam):
        return 240, 320

    def snapshot(self, tag):
        out = {}
        for c in self.cams:
            p = os.path.join(self.image_dir, f'{tag}_{c}.jpg')
            Image.fromarray(self.rgb).save(p)
            out[c] = (p, p)
        return out

    def _obj_bottom_top(self, name):
        return np.array([0.4, 0.03, 0.55]), 0.611

    def tilt_deg(self, name):
        return 0.0

    def body_axis_xy(self, name):
        return np.array([0.41, 0.03])

    def button_travel(self):
        return 0.0


def test_bridge_and_tools():
    world = FakeWorld(TMP)
    bridge = B.RealBridge(world, seed=11, locate_error_cm=2.0)
    world.real = bridge
    bridge.apply_gains()
    d = world.robot.data
    check('real gains: arm kp 70, wrist kp 10, the motor finger kp 40 and torque cap 1.5 (server law)',
          float(d.joint_stiffness[0, 0]) == 70.0 and float(d.joint_stiffness[0, 6]) == 10.0
          and float(d.joint_stiffness[0, 14]) == 40.0 and float(d.joint_effort_limits[0, 14]) == 1.5)
    props = world.robot.root_physx_view.props
    fl = [i for i, n in enumerate(FakePhysxView.LINKS) if 'ee_link' in n]
    check('finger friction 1.0 on the four finger shapes only', all(float(props[0, i, 0]) == 1.0 for i in fl)
          and float(props[0, 0, 0]) == 0.5, props[0, :, 0].tolist())
    box = RT.RealToolBox(world, bridge)
    tools = box.tools
    world.run(0.5)
    obs = tools.observe()
    texts = [p for p in obs if isinstance(p, str)]
    pics = [p for p in obs if isinstance(p, RT.Picture)]
    check('observe: arm lines, depth line, 3 captioned pictures, no object list',
          texts[0].startswith('control_allowed=True') and 'head depth (stereo matching): calibrated (fit 16.0 mm)' in texts[0]
          and len(pics) == 3 and texts[1].startswith('Camera 1 (头部 camera)') and 'mug' not in texts[0], texts[:2])
    st = json.loads(tools.get_robot_state()[0])
    gp = st['arms']['left']['grasp_point_m']
    check('state: lab fields, ready grasp point of the user\'s pose', set(st) >= {'arms', 'saved_poses', 'cameras',
                                                                            'stereo_depth', 'step_limits'}
          and abs(gp[0] - 0.391) < 0.01 and abs(gp[2] - 0.824) < 0.01, gp)
    # move_to: reachable target in front of the robot, then an unreachable one
    out = tools.move_to(left={'x': 0.42, 'y': 0.15, 'z': 0.72}, speed_cm_s=10)
    res = json.loads(out[0])
    gp = json.loads(tools.get_robot_state()[0])['arms']['left']['grasp_point_m']
    check('move_to reachable: completed and the grasp point is there',
          res['left']['status'] == 'done' and res['left']['result'].startswith('completed')
          and np.linalg.norm(np.array(gp) - [0.42, 0.15, 0.72]) < 0.01, (res, gp))
    out = tools.move_to(left={'x': 1.2, 'y': 0.15, 'z': 0.72})
    check('move_to out of reach: refused by the lab planner, nothing moves', out[0].startswith('NOT DONE:'), out[0][:200])
    out = tools.move_grasp_point('left', dx_cm=9)
    check('move_grasp_point over the 8 cm cap: the lab\'s refusal', out[0].startswith('NOT DONE: A single step') or
          'at most 8 cm' in out[0] or out[0].startswith('NOT DONE'), out[0])
    out = tools.move_grasp_point('left', dz_cm=-3)
    r = json.loads(out[0])
    check('move_grasp_point 3 cm down: completed, head and left wrist pictures follow',
          r['result'].startswith('completed') and sum(isinstance(p, RT.Picture) for p in out) == 2, r.get('result'))
    out = tools.set_gripper('left', 0.0)
    r = json.loads(out[0])
    check('close on nothing: "gripper closed on nothing"', r['result'].endswith('gripper closed on nothing'), r['result'])
    tools.set_gripper('left', 1.0)
    world.object_in_left = True
    out = tools.set_gripper('left', 0.0)
    r = json.loads(out[0])
    check('close on an object: the lab HOLDING verdict with the motor torque',
          'gripper HOLDING an object' in r['result'] and r['arm_state_after']['gripper']['holding'] is True, r['result'])
    line = tools._arm_line('left', json.loads(tools.get_robot_state()[0])['arms']['left'])
    check('observe line says HOLDING_OBJECT', 'HOLDING_OBJECT' in line, line)
    world.object_in_left = False
    tools.set_gripper('left', 1.0)
    out = tools.execute_trajectory('left', [{'dxyz_cm': [0, 0, 4]}, {'dxyz_cm': [2, 0, 4], 'gripper': 0.5}], speed_cm_s=5)
    r = json.loads(out[0])
    check('execute_trajectory: lab planner, done', r['trajectory']['status'] == 'done' and len(r['stops']) >= 1, r.get('trajectory'))
    out = tools.go_to_pose('left', 'ready')
    check('go_to_pose ready (the start pose)', json.loads(out[0])['result'].startswith('completed'))
    out = tools.go_to_pose('left', 'nowhere')
    check('unknown saved pose: the lab\'s refusal with the list', out[0].startswith('NOT DONE') and 'ready' in out[0], out[0])
    out = tools.hold_all()
    check('hold_all', json.loads(out[0])['ok'] is True and json.loads(tools.get_robot_state()[0])['arms']['left']['hold_reason'])
    out = tools.calibrate_camera('add')
    check('calibrate_camera: status only (as R7)', out[0].startswith('NOT DONE') and
          json.loads(tools.calibrate_camera()[0])['calibrated'] is True)
    # locate on the synthetic table: textured right half, blank left half, edge
    K, pc, Rc = world.K, world.p_cam, world.R_cam
    ui, vi = 240, 150
    z = world.depth[vi, ui]
    truth = pc + Rc @ np.array([(ui + 0.5 - 160) / K[0, 0] * z, (vi + 0.5 - 120) / K[1, 1] * z, z])
    pts = [[ui / 319, vi / 239], [60 / 319, 150 / 239], [0.005, 0.5]]
    out = tools.locate(pts)
    res = json.loads(out[0])
    p0 = res['points'][0]
    err = np.array(p0['xyz_m']) - truth - bridge.locate_bias
    check('locate textured point: true point + session bias + noise (under 4 sigma per axis)',
          'xyz_m' in p0 and np.all(np.abs(err) < 4 * bridge.locate_sigma + 0.0006), (p0, truth, bridge.locate_bias))
    check('locate blank point: the lab\'s texture refusal', 'texture' in res['points'][1].get('error', ''), res['points'][1])
    check('locate edge point: the lab\'s edge refusal', 'edge' in res['points'][2].get('error', ''), res['points'][2])
    check('locate reply: marked picture, reported RMS 16 mm', isinstance(out[2], RT.Picture)
          and res['calibration_rms_mm'] == 16.0 and res['depth'] == 'stereo matching in the GUI')
    out = tools.locate([[0.5, 0.5]] * 9)
    check('locate 9 points: refused (max 8)', out[0].startswith('NOT AVAILABLE'), out[0])
    rep = box.call('locate', {'points': [[ui / 319, vi / 239]]}, 'tagX')
    kinds = [c['type'] for c in rep['content']]
    check('toolbox reply: lab order text, caption, image; page pictures incl. locate marks; truth separate',
          kinds == ['text', 'text', 'image'] and 'locate' in rep['pictures'] and 'objects' in rep['truth']
          and 'bias' not in rep['text'] and 'truth' not in json.dumps(rep['content']), (kinds, list(rep['pictures'])))
    rep = box.call('set_gripper', {'arm': 'left'}, 'tagY')
    check('toolbox: invalid arguments -> INVALID_JSON, flagged invalid', rep['invalid'] and rep['text'].startswith('INVALID_JSON'))
    return world, bridge


# ------------------------------------------------------------------------------------------------ D. MCP server
class FakeSim(BaseHTTPRequestHandler):
    calls = []
    mode = 'real'

    def log_message(self, *a):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith('/state'):
            info = {'ready': True, 'mode': FakeSim.mode}
            if FakeSim.mode == 'real':
                info.update(locate_error_cm=FakeSim.level, seed=FakeSim.seed, stereo_right_eye=True)
            return self._send(info)
        return self._send({})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        FakeSim.calls.append((self.path, body))
        if self.path == '/mode':
            FakeSim.mode = body['mode']
            FakeSim.level = body.get('locate_error_cm')
            FakeSim.seed = body.get('seed') or 4242
            return self._send({'ok': True, 'mode': FakeSim.mode, 'locate_error_cm': FakeSim.level, 'seed': FakeSim.seed,
                               'stereo_right_eye': True})
        if self.path == '/tool':
            img = os.path.join(TMP, 'fake_agent.jpg')
            Image.fromarray(np.zeros((24, 32, 3), np.uint8)).save(img)
            if body.get('mode') != FakeSim.mode:
                return self._send({'ok': False, 'text': 'NOT AVAILABLE: wrong mode', 'pictures': {}, 'inline': []})
            text = 'NOT DONE: refused for the test' if body['name'] == 'hold_all' else '{"ok": true}'
            return self._send({'ok': not text.startswith('NOT'), 'text': text,
                               'content': [{'type': 'text', 'text': text}, {'type': 'text', 'text': 'Camera 1 (头部 camera):'},
                                           {'type': 'image', 'path': img}],
                               'pictures': {'head': img}, 'inline': [img],
                               'truth': {'objects': {'mug_red': {'bottom_m': [0.4, 0.03, 0.55], 'top_z_m': 0.61, 'tilt_deg': 0}},
                                         'locate_bias_m': [0.01, 0, 0], 'seed': 4242, 'locate_error_cm': 2.0,
                                         'button_travel_mm': 0.0, 'brew': {'state': 'idle'}}})
        return self._send({'ok': True})


FakeSim.level, FakeSim.seed = 2.0, 4242


def start_fake_sim():
    srv = ThreadingHTTPServer(('127.0.0.1', 0), FakeSim)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f'http://127.0.0.1:{srv.server_address[1]}'


def test_mcp(sim_url):
    run_dir = os.path.join(TMP, 'mcp_run')
    os.makedirs(run_dir, exist_ok=True)
    p = subprocess.Popen([sys.executable, os.path.join(HERE, 'openarm_sim_mcp.py'), '--sim', sim_url, '--run-dir', run_dir,
                          '--mode', 'real'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                         env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})

    def rpc(i, method, params=None):
        p.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': i, 'method': method, 'params': params or {}}) + '\n')
        p.stdin.flush()
        return json.loads(p.stdout.readline())
    init = rpc(1, 'initialize', {'protocolVersion': '2025-06-18'})
    tl = rpc(2, 'tools/list')['result']['tools']
    check('MCP real: no server instructions (the system prompt carries the lab\'s)', 'instructions' not in init['result'])
    check('MCP real: the lab\'s 12 tools with their docstrings', [t['name'] for t in tl] == RS.NAMES
          and tl[0]['description'] == RS.TOOLS[0]['description'])
    r = rpc(3, 'tools/call', {'name': 'observe', 'arguments': {}})['result']
    kinds = [c['type'] for c in r['content']]
    check('MCP real: content in the lab\'s order, no page-pictures line, no truth',
          kinds == ['text', 'text', 'image'] and not any('page pictures' in c.get('text', '') for c in r['content'])
          and 'mug_red' not in json.dumps(r['content']) and r['isError'] is False, kinds)
    r = rpc(4, 'tools/call', {'name': 'hold_all', 'arguments': {}})['result']
    check('MCP real: a refusal is text, not an MCP error (as the lab)', r['isError'] is False
          and r['content'][0]['text'].startswith('NOT DONE'))
    r = rpc(5, 'tools/call', {'name': 'pick', 'arguments': {'object': 'mug_red'}})['result']
    check('MCP real: sim-mode tools do not exist', r['isError'] is True and 'unknown tool' in r['content'][0]['text'])
    p.stdin.close()
    p.wait(timeout=10)
    rows = [json.loads(line) for line in open(os.path.join(run_dir, 'tool_calls.jsonl'))]
    check('MCP real: log keeps page pictures and the truth (hidden from the model)', len(rows) == 2
          and rows[0]['pictures'] and rows[0]['truth_hidden_from_model']['seed'] == 4242 and rows[0]['mode'] == 'real')
    body = [b for path, b in FakeSim.calls if path == '/tool']
    check('MCP real: every call says mode real', all(b.get('mode') == 'real' for b in body))


# ------------------------------------------------------------------------------------------------ E. API backend
class _Run:
    def __init__(self):
        self.steps, self.meta = [], {'instruction': 'x', 'lang': 'zh', 'mode': 'real'}

    def t(self):
        return 0.0

    def push(self, st):
        if 'i' not in st:
            st['i'] = len(self.steps)
            self.steps.append(st)


class _Block:
    def __init__(self, name, inp, bid='toolu_1'):
        self.name, self.input, self.id, self.type = name, inp, bid, 'tool_use'


def test_api_backend(sim_url):
    import api_backend as AB
    agent = AB.ApiAgent(_Run(), 'sk-test', '', 'claude-haiku-5-5', 'low', 'sys', None, mode='real')
    check('API real: the lab\'s 12 tools with eager input streaming', [t['name'] for t in agent.tools] == RS.NAMES
          and all(t['eager_input_streaming'] for t in agent.tools))

    async def fake_call(name, args, n):
        img = os.path.join(TMP, 'fake_agent.jpg')
        return {'ok': False, 'text': 'NOT DONE: x', 'content': [{'type': 'text', 'text': 'NOT DONE: x'},
                                                                {'type': 'text', 'text': 'cap'}, {'type': 'image', 'path': img}],
                'pictures': {'head': img}, 'truth': {'seed': 1}}
    agent.sim_call = fake_call
    res = asyncio.run(agent._call(_Block('move_to', {'left': {'x': 0.4}})))
    kinds = [c['type'] for c in res['content']]
    check('API real: tool_result in the lab\'s order, refusal not an error, truth not sent',
          kinds == ['text', 'text', 'image'] and res['is_error'] is False and 'seed' not in json.dumps(res['content']), kinds)
    check('API real: the page step keeps the truth', agent.run.steps[-1].get('truth') == {'seed': 1})
    res = asyncio.run(agent._call(_Block('set_gripper', {'arm': 'left'})))
    check('API real: the lab\'s input check (missing argument) is an error', res['is_error'] is True
          and 'INVALID_JSON' in res['content'])


# ------------------------------------------------------------------------------------------------ F. web app
def test_web(sim_url):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    sys.argv = [sys.argv[0], '--sim', sim_url]
    import web_app as W
    W.A.sim = sim_url
    W.DATA = os.path.join(TMP, 'data')
    FakeSim.mode = 'sim'
    FakeSim.calls.clear()

    async def main():
        app = web.Application()
        app.add_routes([web.get('/api/settings', W.get_settings), web.post('/api/settings', W.post_settings),
                        web.post('/api/run', W.start_run), web.get('/api/run/{rid}', W.get_run),
                        web.get('/api/config', W.config), web.get('/api/run/{rid}/export', W.export)])
        async with TestClient(TestServer(app)) as c:
            cfg = await (await c.get('/api/config')).json()
            check('web: config lists the modes and the real tools', [m for m, _ in cfg['modes']] == ['sim', 'real']
                  and cfg['real_tools'] == RS.NAMES)
            st = await (await c.get('/api/settings')).json()
            check('web: sim mode by default, locate error 2 cm', st['mode'] == 'sim' and st['locate_error_cm'] == 2.0)
            r = await c.post('/api/settings', json={'mode': 'real', 'locate_error_cm': '3', 'lang': 'zh'})
            d = await r.json()
            modes = [b for path, b in FakeSim.calls if path == '/mode']
            check('web: switching to real mode tells the simulation (new seed, reset)', r.status == 200
                  and d['mode'] == 'real' and d['sim_mode']['mode'] == 'real' and modes[-1] == {'mode': 'real', 'locate_error_cm': 3.0},
                  (d, modes))
            r = await c.post('/api/settings', json={'locate_error_cm': '1.5', 'lang': 'zh'})
            modes = [b for path, b in FakeSim.calls if path == '/mode']
            check('web: a new level in real mode keeps the seed and the scene', modes[-1] == {
                'mode': 'real', 'locate_error_cm': 1.5, 'seed': 4242, 'reset': False}, modes[-1])
            r = await c.post('/api/settings', json={'locate_error_cm': '12', 'lang': 'en'})
            check('web: an error level above 10 cm is refused', r.status == 400 and '10 cm' in (await r.json())['error'])
            W.CLIENT_FACTORY['make'] = None
            calls = {}

            async def fake_claude(run):
                calls['cmd'] = W.claude_cmd(run)
                run.push({'kind': 'user', 't': 0.0, 'text': run.meta['instruction']})
                run.finish('done')
                W.STATE['active'] = None
            W.run_claude = fake_claude
            r = await c.post('/api/run', json={'instruction': '把红杯放到秤上', 'model': 'claude-haiku-5-5', 'effort': 'low'})
            rid = (await r.json())['id']
            await asyncio.sleep(0.2)
            run = W.RUNS[rid]
            m = run.meta
            check('web: the run records mode, error level, seed and the lab file hashes', m['mode'] == 'real'
                  and m['locate_error_cm'] == 1.5 and m['locate_seed'] == 4242 and 'openarm/gui/assistant/openarm_mcp.py'
                  in m['lab_sources_sha1'], m)
            cmd = calls['cmd']
            mcp = json.load(open(cmd[cmd.index('--mcp-config') + 1]))
            prompt = cmd[cmd.index('--system-prompt') + 1]
            margs = mcp['mcpServers']['openarm']['args']
            check('web: Claude Code gets the real-mode MCP server and the lab prompt', '--mode' in margs
                  and margs[margs.index('--mode') + 1] == 'real' and '--harness' in margs and RS.INSTRUCTIONS.rstrip() in prompt
                  and RS.SYSTEM_EXTRA.strip() in prompt and '简体中文' in prompt)
            # page pictures and the truth come from the MCP log, matched by tool and arguments
            with open(os.path.join(run.dir, 'tool_calls.jsonl'), 'w') as f:
                f.write(json.dumps({'name': 'observe', 'args': {}, 'ok': True, 'pictures': {'head': 'a.jpg'},
                                    'truth_hidden_from_model': {'seed': 4242}}) + '\n')
                f.write(json.dumps({'name': 'move_to', 'args': {'left': {'x': 0.4}}, 'ok': False, 'pictures': {'head': 'b.jpg'},
                                    'truth_hidden_from_model': {'seed': 4242, 'n': 2}}) + '\n')
            step = {'kind': 'tool', 't': 1.0, 'name': 'move_to', 'args': {'left': {'x': 0.4}}, 'status': 'running', 'tool_use_id': 't2'}
            run.by_tool['t2'] = step
            W.handle_event(run, {'type': 'user', 'message': {'content': [{'type': 'tool_result', 'tool_use_id': 't2',
                                                                         'content': [{'type': 'text', 'text': 'NOT DONE: x'}]}]}})
            check('web: Claude Code step gets its page pictures and truth from the log', step['pictures'] == {'head': 'b.jpg'}
                  and step['truth'] == {'seed': 4242, 'n': 2} and step['status'] == 'error', step)
            step['truth'] = {'objects': {'mug_red': {'bottom_m': [0.4, 0.03, 0.55], 'tilt_deg': 0.0}}, 'locate_bias_m': [0.01, 0, -0.01],
                             'locate_error_cm': 1.5, 'seed': 4242, 'button_travel_mm': 0.0, 'brew': {'state': 'idle'}}
            run.steps.append(step)
            exp = await (await c.get(f'/api/run/{rid}/export')).text()
            check('web: export says real-robot mode and shows the hidden truth labelled', '真机模式' in exp
                  and '仿真真值（模型看不到）' in exp and '红色马克杯' in exp and '移动到' in exp)
            r = await c.post('/api/settings', json={'mode': 'sim', 'lang': 'zh'})
            check('web: back to sim mode switches the simulation back', FakeSim.mode == 'sim')
    asyncio.run(main())
    sp = W.system_prompt('zh', 'sim')
    check('web: sim mode keeps its own prompt', sp.startswith('You are the assistant of a SIMULATED OpenArm v2 bimanual robot in a coffee')
          and RS.INSTRUCTIONS.rstrip() not in sp)


def main():
    try:
        test_specs()
        test_constants()
        test_bridge_and_tools()
        srv, url = start_fake_sim()
        test_mcp(url)
        test_api_backend(url)
        test_web(url)
        srv.shutdown()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    n_ok = sum(ok for _, ok in RESULTS)
    print(f'[R9] REAL-MODE TESTS {n_ok}/{len(RESULTS)} passed', flush=True)
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == '__main__':
    main()
