"""Real-robot mode: a simulated stand-in for the lab's assistant bridge on the Isaac coffee world (simulation only).

Port of sim_bridge.py of our earlier MuJoCo prototype (R7, not included) to the R9 Isaac world. RealBridge offers the
endpoints of the lab's bridge (OpenarmGUI openarm/gui/assistant/claude_bridge.py) with the same arguments, limits,
refusals and reply fields. real_tools.py builds the agent's tools on top of it, as openarm_mcp.py does on the
real bridge. The lab files these mirror are unchanged since R7 (sha1 in real_lab.file_hashes()).

What is the lab's own code (real_lab.py, read-only). Forward kinematics, the grasp point, the IK step, the trajectory
planner and the English refusal texts.
What is copied from the lab (constants below, checked against the source by test_real_mode.py). The bridge's step
caps, IK tolerance and BLOCKED / HOLDING thresholds, the server's joint limits and limit margin, its setpoint ramp
(max_vel), its arm gains (DEFAULT_KP / DEFAULT_KD) and its gripper law (squeeze 15 deg past closed, kp capped so that
kp * error <= 1.5 N m), the depth service's thresholds.
What is simulated. The robot and the props (Isaac, PhysX), the cameras (RTX renders) and the depth behind locate
(the head camera's depth image plus R7's error model).

Control in real mode (control_step, every physics step of 1/120 s). As the lab's server does at 250 Hz: the setpoint
cmd moves toward the goal at max_vel (1.5 rad/s, the GUI's default speed), the arm joints get the server's MIT gains
as PhysX drive gains, the gripper motor target is squeezed past closed and its torque capped (kp 40 N m/rad, capped
at the GUI's grip-force setting, 1.5 N m by default). In the user's USD only finger_joint1 has a drive, and
finger_joint2 follows it through a PhysX mimic joint, as one motor drives both fingers through a gear. The URDF
importer made that mimic a soft spring. coffee_world._finger_joints makes it rigid (without it finger 2 squeezed
nothing and no cup could be lifted, tests of 2026-12-07 in the README). The finger shapes get friction 1.0.
Trajectories stream their goals every 20 ms of simulated time. The robot links have gravity off in the user's scene,
which stands for the lab's gravity feed-forward. A held cup's weight is not compensated, as on the robot.

Conventions. Joint vectors of one arm have 8 entries, joint1..joint7 and the gripper, in the lab's motor convention
(gripper angle 0 = closed, negative = open). Positions are in the lab's robot frame (m), which is the Isaac world
frame here (probe_real.py: 0.0 mm between the lab's FK and PhysX).
"""
import io
import math

import numpy as np
import torch
from PIL import Image, ImageDraw

import real_lab as L

tx = L.tx
SIDES = ('left', 'right')

# ---------------------------------------------------------------- constants copied from the lab's code
# claude_bridge.py
MAX_STEP_M = 0.08
MAX_STEP_DEG = 30.0
MAX_JOINT_STEP_DEG = 30.0
STEP_M_RANGE = (0.01, 0.30)
STEP_DEG_RANGE = (5.0, 90.0)
JOINT_STEP_DEG_RANGE = (5.0, 90.0)
IK_OK_M = 0.004
BLOCKED_CM = 3.0
HOLD_GAP = 0.08
# robot/server.py
JOINT_LIMITS = [(-1.3963, 3.4907), (-0.17453, 3.3161), (-1.5708, 1.5708), (0.0, 2.4435), (-1.5708, 1.5708),
                (-0.7854, 0.7854), (-1.5708, 1.5708)]
JOINT_LIMITS_BY_SIDE = {'right': JOINT_LIMITS, 'left': [(-3.4907, 1.3963), (-3.3161, 0.17453)] + JOINT_LIMITS[2:]}
LIMIT_MARGIN = 0.02
GRIPPER_ENDS = {'open': -0.75, 'close': 0.0}          # GRIPPER_DEFAULT
DEFAULT_KP = [70.0, 70.0, 70.0, 60.0, 10.0, 10.0, 10.0, 5.0]
DEFAULT_KD = [2.75, 2.5, 2.0, 2.0, 0.7, 0.6, 0.5, 0.1]
GRIP_SQUEEZE = math.radians(15.0)
GRIP_KP = 40.0
GRIP_KD = 0.3
GRIP_TAU_DEFAULT = 1.5
GUI_MAX_VEL = 1.5                                      # rad/s, default of the GUI's speed slider (app.py)
# gui/camera/camera_depth.py, stereo_depth.py, cameras.py
MARK_WIDTH = 768
MAX_POINTS = 8
MIN_DEPTH_M, MAX_DEPTH_M = 0.15, 3.0
MIN_SCORE = 0.6
MIN_TEXTURE = 4.0
N_SLOTS = 4
# simulated head camera: the user's head camera is the left eye, the right eye sits ZED_BASELINE_M to its right
ZED_BASELINE_M = 0.063                                 # ZED Mini stereo baseline, 63 mm (Stereolabs data sheet)
REPORTED_RMS_PER_CM = 8.0                              # calibration_rms_mm reported = 8 mm per cm of error level
                                                       # (R7 reported 16 mm at its default level of 2 cm)
BUTTON_PRESS_SHARE = 0.75                              # the machine registers a press at 75 % of the button travel
FINGER_FRICTION = 1.0                                  # static and dynamic, as the official OpenArm MuJoCo model
                                                       # gives every robot collision geom ("collision" class,
                                                       # friction="1 0.01 0.01"). Not measured on the real pads


class BridgeError(Exception):
    pass


def r3(x):
    return None if x is None else round(float(x), 3)


def deg(x):
    return None if x is None else round(math.degrees(x), 1)


def gripper_command(goal, ends=GRIPPER_ENDS):
    """server.gripper_command: map a goal in [open, close] onto [open, close + squeeze]."""
    lo, hi = ends['open'], ends['close']
    span = hi - lo
    if abs(span) < 1e-6:
        return goal
    squeezed = hi + math.copysign(GRIP_SQUEEZE, span)
    return lo + (goal - lo) * (squeezed - lo) / span


def locate_error_model(seed, level_cm):
    """R7's error model (locate_error.py): a session bias of 0.87 x level in a random direction, Gaussian noise of
    0.5 x level root-mean-square per point (0.87^2 + 0.5^2 = 1, so the level is the RMS of the total error)."""
    level = float(level_cm) / 100.0
    rng = np.random.default_rng([int(seed), 7707])
    v = rng.normal(size=3)
    v /= np.linalg.norm(v)
    return 0.87 * level * v, 0.5 * level / math.sqrt(3.0)


def noise_rng(seed):
    return np.random.default_rng([int(seed), 7708])


class RealBridge:
    """The lab's bridge endpoints on the Isaac world. Methods raise BridgeError with the lab's texts."""

    def __init__(self, world, seed=0, locate_error_cm=2.0, max_vel=GUI_MAX_VEL, grip_tau_max=GRIP_TAU_DEFAULT,
                 step_cm=MAX_STEP_M * 100, step_deg=MAX_STEP_DEG, joint_step_deg=MAX_JOINT_STEP_DEG):
        self.w = world
        self.robot = L.ROBOT
        clamp = lambda v, r: min(max(float(v), r[0]), r[1])
        self.step_m = clamp(step_cm / 100.0, STEP_M_RANGE)
        self.step_deg = clamp(step_deg, STEP_DEG_RANGE)
        self.joint_step_deg = clamp(joint_step_deg, JOINT_STEP_DEG_RANGE)
        self.max_vel = min(max(float(max_vel), 0.05), 3.0)
        self.grip_tau_max = float(grip_tau_max)
        rb = world.robot
        names = list(rb.joint_names)
        self.arm_ids = {s: [names.index(f'openarm_{s}_joint{i}') for i in range(1, 8)] for s in SIDES}
        self.finger_ids = {s: [names.index(f'openarm_{s}_finger_joint1'), names.index(f'openarm_{s}_finger_joint2')]
                           for s in SIDES}
        self.finger_sign = {'left': 1.0, 'right': -1.0}   # Isaac finger angle = sign * (-lab gripper angle)
        self.lo = {s: np.array([a + LIMIT_MARGIN for a, _ in JOINT_LIMITS_BY_SIDE[s]]) for s in SIDES}
        self.hi = {s: np.array([b - LIMIT_MARGIN for _, b in JOINT_LIMITS_BY_SIDE[s]]) for s in SIDES}
        self.set_locate(seed, locate_error_cm)
        self.trajs, self._traj_clock = {}, 0.0
        self.hold_reason = {s: '' for s in SIDES}
        self.goal, self.cmd = {}, {}
        self.sync_to_measured()
        self.poses = {s: {'ready': [float(v) for v in self._start_q(s)] + [GRIPPER_ENDS['open']]} for s in SIDES}
        self.locate_marked = None             # last marked picture of locate, for the page
        self._clear_tank = self._clear_regions()

    # ------------------------------------------------------------ set-up
    def set_locate(self, seed, level_cm):
        self.seed = int(seed)
        self.locate_error_cm = float(level_cm)
        self.locate_reported_rms_mm = round(REPORTED_RMS_PER_CM * self.locate_error_cm, 1)
        self.locate_bias, self.locate_sigma = locate_error_model(self.seed, self.locate_error_cm)
        self._locate_rng = noise_rng(self.seed)

    def _start_q(self, side):
        d = self.w.robot.data.default_joint_pos[0].cpu().numpy()
        return np.array([d[j] for j in self.arm_ids[side]])

    def sync_to_measured(self):
        """Goal and setpoint = the measured joints (after a reset or when the mode is switched on)."""
        for s in SIDES:
            q = self._measured(s)
            self.goal[s] = np.array(q, dtype=float)
            self.cmd[s] = np.array(q, dtype=float)
        self.trajs = {}
        self.hold_reason = {s: '' for s in SIDES}
        self._traj_clock = self.w.sim_time

    def apply_gains(self):
        """The lab server's gains as PhysX drive gains (arm: DEFAULT_KP / KD, gripper: half per finger)."""
        rb = self.w.robot
        dev = self.w.sim.device
        for s in SIDES:
            rb.write_joint_stiffness_to_sim(torch.tensor([DEFAULT_KP[:7]], device=dev), joint_ids=self.arm_ids[s])
            rb.write_joint_damping_to_sim(torch.tensor([DEFAULT_KD[:7]], device=dev), joint_ids=self.arm_ids[s])
            # the gripper motor is finger_joint1 (the only finger joint with a drive), finger_joint2 is its geared
            # mimic (coffee_world._finger_joints makes the mimic rigid): the motor gets the server's whole law
            m = [self.finger_ids[s][0]]
            rb.write_joint_stiffness_to_sim(torch.tensor([[GRIP_KP]], device=dev), joint_ids=m)
            rb.write_joint_damping_to_sim(torch.tensor([[GRIP_KD]], device=dev), joint_ids=m)
            rb.write_joint_effort_limit_to_sim(torch.tensor([[self.grip_tau_max]], device=dev), joint_ids=m)
        self.set_finger_friction(FINGER_FRICTION)

    def _finger_shape_ids(self):
        """Indices of the finger links' collision shapes among the robot's shapes (as Isaac Lab's material randomizer
        counts them: shapes in link order)."""
        rb = self.w.robot
        view = rb.root_physx_view
        ids, k = [], 0
        for path in view.link_paths[0]:
            n = rb._physics_sim_view.create_rigid_body_view(path).max_shapes
            name = path.split('/')[-1]
            if any(name == f'openarm_{s}_ee_link{i}' for s in SIDES for i in (1, 2)):
                ids += list(range(k, k + n))
            k += n
        return ids

    def set_finger_friction(self, mu):
        """Static and dynamic friction of the finger shapes, at run time (PhysX material properties, no USD edit).
        The user's robot USD binds no physics material to the fingers, so they had PhysX's default of 0.5."""
        view = self.w.robot.root_physx_view
        props = view.get_material_properties()
        if not hasattr(self.w, '_finger_props0'):
            self.w._finger_props0 = props.clone()
        ids = self._finger_shape_ids()
        if mu is None:
            props = self.w._finger_props0.clone()
        else:
            props[:, ids, 0] = float(mu)
            props[:, ids, 1] = float(mu)
        view.set_material_properties(props, torch.arange(props.shape[0]))
        self.finger_shapes = ids

    def _clear_regions(self):
        """World boxes of the machine's clear water tank: locate refuses points on it (glare), as R7 refused the
        clear plastic bottle."""
        out = []
        try:
            import omni.usd
            from pxr import Usd, UsdGeom
            stage = omni.usd.get_context().get_stage()
            root = stage.GetPrimAtPath('/World/envs/env_0/CoffeeMachine')
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            for prim in Usd.PrimRange(root):
                p = str(prim.GetPath())
                if prim.IsA(UsdGeom.Mesh) and '/Visuals/' in p and 'Clear' in p:
                    rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    if not rng.IsEmpty():
                        out.append((np.array(rng.GetMin()) - 0.002, np.array(rng.GetMax()) + 0.002))
        except Exception:
            pass
        return out

    # ------------------------------------------------------------ time
    @property
    def t(self):
        return float(self.w.sim_time)

    def advance(self, seconds):
        """Run the world for this long (the page keeps getting frames and poses)."""
        self.w.run(max(self.w.dt, float(seconds)))

    # ------------------------------------------------------------ control, every physics step
    def control_step(self, dt):
        if self.t + 1e-9 >= self._traj_clock:
            self.trajectory_tick()
            self._traj_clock = self.t + L.trajectory.TICK_S
        step = self.max_vel * dt
        rb, dev = self.w.robot, self.w.sim.device
        for s in SIDES:
            delta = self.goal[s] - self.cmd[s]
            self.cmd[s] = self.cmd[s] + np.clip(delta, -step, step)
            rb.set_joint_position_target(torch.from_numpy(np.asarray(self.cmd[s][:7], dtype=np.float32)).unsqueeze(0).to(dev),
                                         joint_ids=self.arm_ids[s])
            # the motor's target: the lab's gripper angle squeezed past closed, as an opening (>= 0 is open). Only
            # finger_joint1 has a drive, finger_joint2 follows it through the (rigid) mimic joint.
            o_star = -gripper_command(float(self.cmd[s][7]))
            tgt = [o_star, o_star]
            ov = getattr(self, 'finger_override', None)
            if ov is not None and ov[0] == s:             # development only (/dev/finger_test)
                tgt = list(ov[1])
            rb.set_joint_position_target(torch.tensor([[self.finger_sign[s] * tgt[0], self.finger_sign[s] * tgt[1]]],
                                                       dtype=torch.float32, device=dev), joint_ids=self.finger_ids[s])

    def _measured(self, side):
        """Measured joints in the lab's convention. The gripper angle is the motor's: finger_joint1."""
        q = self.w.robot.data.joint_pos[0].cpu().numpy()
        arm = [float(q[j]) for j in self.arm_ids[side]]
        return arm + [-self.finger_sign[side] * float(q[self.finger_ids[side][0]])]

    def _torques(self, side):
        """Joint torques of the drive law (PhysX gives no measured value for implicit drives): kp * (target - q)
        - kd * dq, clipped at the effort limit. The gripper's is the motor's (finger_joint1), in the lab's sign."""
        d = self.w.robot.data
        q, dq = d.joint_pos[0].cpu().numpy(), d.joint_vel[0].cpu().numpy()
        kp, kd = d.joint_stiffness[0].cpu().numpy(), d.joint_damping[0].cpu().numpy()
        lim = d.joint_effort_limits[0].cpu().numpy()
        tgt = d.joint_pos_target[0].cpu().numpy()
        tau = np.clip(kp * (tgt - q) - kd * dq, -lim, lim)
        arm = [float(tau[j]) for j in self.arm_ids[side]]
        grip = -self.finger_sign[side] * float(tau[self.finger_ids[side][0]])
        return arm + [grip]

    # ------------------------------------------------------------ server side of one arm
    def _check_arm(self, arm):
        if arm not in SIDES:
            raise BridgeError(tx('没有「{}」臂的状态（可选 left / right；GUI 连上树莓派了吗？）').format(arm))
        return arm

    def _limits(self, arm):
        return self.lo[arm].copy(), self.hi[arm].copy()

    def goals(self, arm):
        return [float(v) for v in self.goal[arm]]

    def apply_goals(self, arm, target):
        """The server's set_goal. None keeps a joint's goal. Goals are clamped to the limits and clear a hold."""
        lo, hi = self._limits(arm)
        for i, q in enumerate(target[:7]):
            if q is not None and math.isfinite(q):
                self.goal[arm][i] = min(max(float(q), lo[i]), hi[i])
        if len(target) > 7 and target[7] is not None and math.isfinite(target[7]):
            self.goal[arm][7] = min(max(float(target[7]), GRIPPER_ENDS['open']), GRIPPER_ENDS['close'])
        self.hold_reason[arm] = ''

    def _prev(self, arm):
        """The server's state message of one arm."""
        lo, hi = self._limits(arm)
        names = [f'joint{i}' for i in range(1, 8)] + ['gripper']
        qs, taus = self._measured(arm), self._torques(arm)
        return {'enabled': True, 'hold_reason': self.hold_reason[arm],
                'lo': list(lo) + [GRIPPER_ENDS['open']], 'hi': list(hi) + [GRIPPER_ENDS['close']],
                'cmd': [float(v) for v in self.cmd[arm]], 'goal': self.goals(arm),
                'motors': [{'name': n, 'q': qv, 'tau': tv} for n, qv, tv in zip(names, qs, taus)],
                'gripper': dict(GRIPPER_ENDS)}

    def arm_state(self, arm):
        """Bridge.arm_state, line by line (as R7)."""
        a = self._prev(arm)
        q = [m['q'] for m in a['motors']]
        names = [m['name'] for m in a['motors']]
        moving = any(abs(c - g) > 0.002 for c, g in zip(a['cmd'], a['goal'])) if a['enabled'] else False
        out = {
            'enabled': a['enabled'], 'hold_reason': a['hold_reason'] or None, 'moving': moving,
            'joints_deg': {n: deg(x) for n, x in zip(names[:7], q[:7])},
            'goal_deg': {n: deg(x) for n, x in zip(names[:7], a['goal'][:7])} if a['enabled'] else None,
            'limits_deg': {n: [deg(lo), deg(hi)] for n, lo, hi in zip(names[:7], a['lo'][:7], a['hi'][:7])},
        }
        g = a['gripper']
        span = g['open'] - g['close']
        frac = lambda x: round((x - g['close']) / span, 2) + 0.0      # + 0.0 turns a negative zero into 0.0
        out['gripper'] = {'open_fraction': frac(q[7]), 'angle_deg': deg(q[7])}
        target, settled = frac(a['goal'][7]), abs(a['cmd'][7] - a['goal'][7]) <= 0.002
        tau = a['motors'][7].get('tau') or 0.0
        out['gripper'].update({
            'target_open_fraction': target, 'torque_nm': round(tau, 2),
            'holding': bool(settled and frac(q[7]) - target >= HOLD_GAP and frac(q[7]) >= 0.05 and abs(tau) >= 0.1)})
        pos, R, _ = self.robot.tcp(arm, q[:7])
        out['grasp_point_m'] = [r3(v) for v in pos]
        out['gripper_down_axis'] = [r3(v) for v in -R[:, 2]]
        err_cm = float(np.linalg.norm(pos - self.robot.tcp(arm, a['cmd'][:7])[0])) * 100
        out['tracking'] = {
            'grasp_point_error_cm': round(err_cm, 1),
            'max_joint_error_deg': round(max(abs(math.degrees(x - c)) for x, c in zip(q[:7], a['cmd'][:7])), 1),
            'blocked': bool(not moving and err_cm >= BLOCKED_CM)}
        return out

    # ------------------------------------------------------------ read-only endpoints
    def cameras(self):
        stereo = self.w.has_right_eye
        h, w = self.w.cam_size('head')
        cams = [('ZED mini head camera, left | right (simulated)' if stereo else 'head camera (simulated)', '头部',
                 [2 * w if stereo else w, h], stereo),
                ('left palm camera (simulated, the lab GUI names this slot 左腕)', '左腕',
                 list(reversed(self.w.cam_size('left_wrist'))), False),
                ('right palm camera (simulated, the lab GUI names this slot 右腕)', '右腕',
                 list(reversed(self.w.cam_size('right_wrist'))), False)]
        out = [{'slot': i + 1, 'source': src, 'key': f'sim:{i + 1}', 'name': name, 'kind': 'camera', 'live': True,
                'fps': 30.0, 'size': size, 'side_by_side_stereo': st}
               for i, (src, name, size, st) in enumerate(cams)]
        out.append({'slot': 4, 'source': 'off', 'key': 'off', 'name': None, 'kind': 'camera', 'live': False,
                    'fps': 0.0, 'size': None, 'side_by_side_stereo': False})
        return out

    def depth_summary(self):
        return {'available': True, 'source': 'stereo matching', 'calibrated': True, 'samples': 8,
                'fit_rms_mm': self.locate_reported_rms_mm}

    def state(self):
        return {
            'gui_connected_to_robot': True,
            'claude_control_allowed': True,
            'keyboard_teleop_active': False,
            'ker_following': False,
            'max_joint_speed_rad_s': self.max_vel,
            'step_limits': {'move_grasp_point_cm': round(self.step_m * 100, 1),
                            'move_grasp_point_rot_deg': round(self.step_deg, 1),
                            'move_joints_deg': round(self.joint_step_deg, 1)},
            'arms': {s: self.arm_state(s) for s in SIDES},
            'saved_poses': {s: list(self.poses[s]) for s in SIDES},
            'trajectories': {s: self.trajectory_status(s) for s in self.trajs},
            'cameras': self.cameras(),
            'stereo_depth': self.depth_summary(),
        }

    # ------------------------------------------------------------ cameras
    def picture(self, slot, stereo='left'):
        if not 1 <= slot <= N_SLOTS:
            raise BridgeError(tx('相机编号 1–{}').format(N_SLOTS))
        self.w.render_fresh()
        if slot == 1:
            left = self.w.cam_rgb('head')
            if stereo == 'left' or not self.w.has_right_eye:
                return Image.fromarray(left)
            return Image.fromarray(np.concatenate([left, self.w.cam_rgb('head_right')], axis=1))
        if slot in (2, 3):
            return Image.fromarray(self.w.cam_rgb('left_wrist' if slot == 2 else 'right_wrist'))
        return None

    def frame(self, slot, max_width=768, stereo='left'):
        img = self.picture(slot, stereo)
        if img is None:
            raise BridgeError(tx('相机 {} 没有画面（来源未选择或未连接）').format(slot))
        max_width = max(160, min(int(max_width), 1280))
        if img.width > max_width:
            img = img.resize((max_width, max(1, round(img.height * max_width / img.width))), Image.LANCZOS)
        return img

    # ------------------------------------------------------------ motion endpoints
    def move_tcp(self, arm, dx=0.0, dy=0.0, dz=0.0, droll=0.0, dpitch=0.0, dyaw=0.0, frame='world'):
        self._check_arm(arm)
        self.stop_trajectory(arm, tx('被新的动作指令取代'))
        d = np.array([dx, dy, dz], dtype=float)
        if np.linalg.norm(d) > self.step_m + 1e-9:
            raise BridgeError(tx('单步平移最多 {:.0f} cm（这次 {:.1f} cm），请分几步走').format(
                self.step_m * 100, np.linalg.norm(d) * 100))
        angs = np.radians([droll, dpitch, dyaw])
        if np.max(np.abs(angs)) > math.radians(self.step_deg) + 1e-9:
            raise BridgeError(tx('单步旋转每个轴最多 {:.0f}°').format(self.step_deg))
        q0 = np.array(self.goals(arm)[:7])
        p0, R0, _ = self.robot.tcp(arm, q0)
        rot = L.rot
        Rd = rot(np.array([0, 0, 1.0]), angs[2]) @ rot(np.array([0, 1.0, 0]), angs[1]) @ rot(np.array([1.0, 0, 0]), angs[0])
        if frame == 'gripper':
            p_goal, R_goal = p0 + R0 @ d, R0 @ Rd
        else:
            p_goal, R_goal = p0 + d, Rd @ R0
        lo, hi = self._limits(arm)
        q, err = q0.copy(), 1.0
        for _ in range(80):
            q, err = self.robot.ik_step(arm, q, p_goal, R_goal, lo, hi)
            if err < 0.0005:
                break
        if not err <= IK_OK_M:
            raise BridgeError(tx('目标位置够不到（超出工作空间、关节限位或接近奇异，残差 {:.0f} mm），没有移动').format(err * 1000))
        eta = float(np.max(np.abs(q - q0))) / self.max_vel
        self.apply_goals(arm, list(q) + [None])
        return {'ok': True, 'target_grasp_point_m': [r3(v) for v in p_goal], 'ik_error_mm': round(err * 1000, 1),
                'eta_s': round(eta, 1)}

    def move_joints(self, arm, joints, relative=True):
        self._check_arm(arm)
        self.stop_trajectory(arm, tx('被新的动作指令取代'))
        names = [f'joint{i}' for i in range(1, 8)]
        q = list(self.goals(arm)[:7])
        q_before = list(q)
        lo, hi = self._limits(arm)
        for name, v in joints.items():
            if name not in names:
                raise BridgeError(tx('没有关节 {}（可选 {}）').format(name, ', '.join(names)))
            i = names.index(name)
            target = q[i] + math.radians(v) if relative else math.radians(v)
            if abs(math.degrees(target - q[i])) > self.joint_step_deg + 1e-6:
                raise BridgeError(tx('{} 单步最多转 {:.0f}°，请分几步走').format(name, self.joint_step_deg))
            if not lo[i] - 1e-6 <= target <= hi[i] + 1e-6:
                raise BridgeError(tx('{} 目标 {:.1f}° 超出限位 [{:.0f}°, {:.0f}°]').format(
                    name, math.degrees(target), math.degrees(lo[i]), math.degrees(hi[i])))
            q[i] = target
        eta = max(abs(a - b) for a, b in zip(q, q_before)) / self.max_vel
        self.apply_goals(arm, q + [None])
        return {'ok': True, 'eta_s': round(eta, 1)}

    def gripper(self, arm, open_fraction):
        self._check_arm(arm)
        self.stop_trajectory(arm, tx('被新的动作指令取代'))
        f = min(max(float(open_fraction), 0.0), 1.0)
        target = GRIPPER_ENDS['close'] + f * (GRIPPER_ENDS['open'] - GRIPPER_ENDS['close'])
        self.apply_goals(arm, [None] * 7 + [target])
        return {'ok': True, 'open_fraction': f}

    def go_to_pose(self, arm, name):
        self._check_arm(arm)
        self.stop_trajectory(arm, tx('被新的动作指令取代'))
        if name == 'zero':
            target = [0.0] * 7 + [None]
        else:
            target = self.poses[arm].get(name)
            if target is None:
                raise BridgeError(tx('没有保存的姿态「{}」；可用：zero, {}').format(
                    name, ', '.join(self.poses[arm]) or tx('（无）')))
        cur = self.goals(arm)
        eta = max(abs(t - c) for t, c in zip(target, cur) if t is not None) / self.max_vel
        self.apply_goals(arm, target)
        return {'ok': True, 'eta_s': round(eta, 1)}

    def hold(self):
        """The GUI's hold-all. Trajectories stop first, then every arm's goal becomes its setpoint."""
        self.stop_trajectories(tx('按了全部保持'))
        for s in SIDES:
            self.goal[s] = self.cmd[s].copy()
            self.hold_reason[s] = 'hold requested by client'
        return {'ok': True}

    # ------------------------------------------------------------ trajectories
    def trajectory(self, arm, waypoints, speed=0.05, dry_run=False):
        self._check_arm(arm)
        lo, hi = self._limits(arm)
        q0 = list(self.goals(arm)[:7])
        grip = (GRIPPER_ENDS['close'], GRIPPER_ENDS['open'], self.goals(arm)[7])
        try:
            plan = L.trajectory.plan(self.robot, arm, q0, lo, hi, waypoints, speed, self.max_vel, grip)
        except L.trajectory.PlanError as e:
            raise BridgeError(tx('{}。没有移动').format(e))
        summary = {'duration_s': plan['duration_s'], 'path_cm': round(plan['path_m'] * 100, 1), 'stops': plan['stops']}
        if dry_run:
            return {'ok': True, 'dry_run': True, **summary}
        self.stop_trajectory(arm, tx('被新的轨迹取代'))
        self.trajs[arm] = {'ticks': plan['ticks'], 't0': self.t, 'status': 'running', 'reason': None,
                           'hold0': self.hold_reason[arm] or None, 'i': 0}
        self._traj_clock = self.t
        return {'ok': True, **summary}

    def trajectory_status(self, arm):
        tr = self.trajs[arm]
        n = len(tr['ticks'])
        return {'status': tr['status'], 'reason': tr['reason'], 'progress': round(tr['i'] / n, 2) if n else 1.0,
                'elapsed_s': round(tr['i'] * L.trajectory.TICK_S, 2),
                'duration_s': round(n * L.trajectory.TICK_S, 2)}

    def stop_trajectory(self, arm, reason):
        tr = self.trajs.get(arm)
        if tr and tr['status'] == 'running':
            tr['status'], tr['reason'] = 'aborted', reason

    def stop_trajectories(self, reason):
        for arm in list(self.trajs):
            self.stop_trajectory(arm, reason)

    def trajectory_tick(self):
        """Bridge.trajectory_tick with simulated time in place of the GUI's clock (as R7)."""
        tick = L.trajectory.TICK_S
        for arm, tr in self.trajs.items():
            if tr['status'] != 'running':
                continue
            elapsed = self.t - tr['t0']
            hold = self.hold_reason[arm]
            if hold and not (hold == tr['hold0'] and elapsed < 0.5):
                self.stop_trajectory(arm, tx('树莓派原地保持：{}').format(hold))
                continue
            i = min(int(elapsed / tick + 1e-6), len(tr['ticks']) - 1)
            for k in range(tr['i'], i):
                if tr['ticks'][k][1] is not None:
                    i = k
                    break
            q, g_angle = tr['ticks'][i]
            self.apply_goals(arm, list(q) + [g_angle])
            tr['i'] = i + 1
            if tr['i'] >= len(tr['ticks']):
                tr['status'] = 'done'

    # ------------------------------------------------------------ locate
    def locate(self, points, slot=None):
        """DepthService.locate for the simulated head camera (R7's rules on the Isaac renders).

        The true surface point comes from the head camera's depth image (distance to the image plane). A point near
        the picture edge, a patch without texture (grey-level standard deviation below 4 in the lab's patch, 11 x 11
        pixels at this 240-pixel height) and a point on the clear water tank are refused with the lab's messages.
        With the right eye on, a point outside the right eye's picture and a patch that looks different there (NCC
        below 0.6 at the true disparity) are refused too. The reported position is the true one plus the session's
        bias and a noise draw.
        """
        if not points or len(points) > MAX_POINTS:
            raise BridgeError(tx('给 1–{} 个点').format(MAX_POINTS))
        if slot is not None:
            if not 1 <= slot <= N_SLOTS:
                raise BridgeError(tx('相机编号 1–{}').format(N_SLOTS))
            if slot != 1:
                raise BridgeError(tx('这个相机槽位没有左右并排的双目画面'))
        self.w.render_fresh()
        rgb = self.w.cam_rgb('head')
        depth = self.w.cam_depth('head')
        h, w = depth.shape
        K, pc, Rc = self.w.cam_pose('head')
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        left = np.asarray(Image.fromarray(rgb).convert('L'), dtype=np.float64)
        right = None
        if self.w.has_right_eye:
            right = np.asarray(Image.fromarray(self.w.cam_rgb('head_right')).convert('L'), dtype=np.float64)
            _K, pr, _R = self.w.cam_pose('head_right')
            baseline = float(np.linalg.norm(pr - pc))
        half = max(5, int(round(10 * h / 720)))
        results, marks = [], []
        for i, pt in enumerate(points):
            try:
                x, y = float(pt[0]), float(pt[1])
                ok_xy = 0 <= x <= 1 and 0 <= y <= 1
            except (TypeError, ValueError, IndexError):
                x = y = -1.0
                ok_xy = False
            try:
                if not ok_xy:
                    raise BridgeError(tx('坐标是左眼图像宽、高的 0–1 比例'))
                u, v = x * (w - 1), y * (h - 1)
                ui, vi = int(round(u)), int(round(v))
                if not (half <= ui < w - half and half <= vi < h - half):
                    raise BridgeError(tx('这个点太靠近画面边缘，没法测距'))
                patch = left[vi - half:vi + half + 1, ui - half:ui + half + 1]
                z = float(depth[vi, ui])
                if not math.isfinite(z) or z <= 0:
                    z = MAX_DEPTH_M * 10
                cam = np.array([(ui + 0.5 - cx) / fx * z, (vi + 0.5 - cy) / fy * z, z])   # ROS camera frame
                world = pc + Rc @ cam
                shiny = any(np.all(world >= a) and np.all(world <= b) for a, b in self._clear_tank)
                if float(patch.std()) < MIN_TEXTURE or shiny:
                    raise BridgeError(tx('这个位置表面没有纹理（纯色或反光），测不出距离：换物体边缘或有图案的点'))
                if not MIN_DEPTH_M * 0.8 <= z <= MAX_DEPTH_M * 1.2:
                    raise BridgeError(tx('算出的距离 {:.2f} m 不在量程内（{}–{} m）').format(z, MIN_DEPTH_M, MAX_DEPTH_M))
                score = None
                if right is not None:
                    ur = int(round(ui - fx * baseline / z))
                    if not half <= ur < w - half:
                        raise BridgeError(tx('这个点在右眼画面之外，没法测距（太靠画面左边缘）'))
                    other = right[vi - half:vi + half + 1, ur - half:ur + half + 1]
                    a, b = patch - patch.mean(), other - other.mean()
                    score = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
                    if score < MIN_SCORE:
                        raise BridgeError(tx('左右眼对不上这个点（相似度 {:.2f}）：可能被遮挡或在右眼视野外').format(score))
                xyz = world + self.locate_bias + self._locate_rng.normal(0.0, 1.0, 3) * self.locate_sigma
                r = {'point': [round(x, 3), round(y, 3)], 'distance_from_camera_m': round(float(np.linalg.norm(cam)), 3),
                     'match_quality': None if score is None else round(score, 3),
                     'xyz_m': [round(float(c), 3) for c in xyz]}
                marks.append((x, y, str(i + 1), True))
            except BridgeError as e:
                r = {'point': list(pt) if isinstance(pt, (list, tuple)) else pt, 'error': str(e)}
                if ok_xy:
                    marks.append((x, y, str(i + 1), False))
            results.append(r)
        img = mark_image(Image.fromarray(rgb), marks)
        self.locate_marked = img
        return {'points': results, 'image': img, 'depth': 'stereo matching in the GUI',
                'frame': 'robot (same as grasp_point_m)', 'calibration_rms_mm': self.locate_reported_rms_mm}

    def calibration_report(self):
        return {'depth': 'stereo matching in the GUI', 'samples': 8, 'calibrated': True,
                'fit_rms_mm': self.locate_reported_rms_mm}

    # ------------------------------------------------------------ privileged (never shown to the agent)
    def truth(self):
        """Ground truth for the page and the run record. Hidden from the model."""
        w = self.w
        out = {'sim_time_s': round(self.t, 3), 'objects': {}, 'locate_bias_m': [round(float(v), 4) for v in self.locate_bias],
               'locate_error_cm': self.locate_error_cm, 'seed': self.seed}
        for name in ('mug_red', 'mug_cream', 'paper_cup', 'pitcher', 'scale', 'kettle'):
            bottom, top = w._obj_bottom_top(name)
            out['objects'][name] = {'bottom_m': [round(float(v), 4) for v in bottom], 'top_z_m': round(float(top), 4),
                                    'tilt_deg': round(w.tilt_deg(name), 1)}
            if name in ('mug_red', 'mug_cream', 'paper_cup', 'pitcher'):
                out['objects'][name]['axis_xy'] = [round(float(v), 4) for v in w.body_axis_xy(name)]
        for s in SIDES:
            q = self._measured(s)
            pos, R, _ = self.robot.tcp(s, q[:7])
            out[f'{s}_grasp_point_m'] = [round(float(v), 4) for v in pos]
            out[f'{s}_gripper_angle_rad'] = round(q[7], 4)
        out['button_travel_mm'] = round(w.button_travel() * 1000, 3)
        try:
            out['start_button_face_m'] = [round(float(v), 4) for v in w.button_pos()]
        except Exception:
            pass
        out['brew'] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in w.brew.items()}
        out['fill_percent'] = {c: round(w.fill[c] / w.FILL_MAX * 100) for c in w.fill}
        return out


def mark_image(img, marks):
    """camera_depth.mark_image with PIL. A numbered cross per point, green if measured and red if not."""
    if img.width > MARK_WIDTH:
        img = img.resize((MARK_WIDTH, round(img.height * MARK_WIDTH / img.width)), Image.LANCZOS)
    else:
        img = img.copy()
    d = ImageDraw.Draw(img)
    for x, y, label, ok in marks:
        cx, cy = x * (img.width - 1), y * (img.height - 1)
        for colour, width in (((0, 0, 0), 4), ((60, 255, 120) if ok else (255, 70, 60), 2)):
            d.line([(cx - 9, cy), (cx + 9, cy)], fill=colour, width=width)
            d.line([(cx, cy - 9), (cx, cy + 9)], fill=colour, width=width)
            d.text((cx + 8, cy - 20), label, fill=colour)
    return img


def jpeg_bytes(img, quality=80):
    buf = io.BytesIO()
    img.convert('RGB').save(buf, 'JPEG', quality=quality)
    return buf.getvalue()
