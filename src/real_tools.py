"""Real-robot mode: the agent's 12 tools on the simulated bridge (runs inside the Isaac process, simulation only).

Tools is a port of sim_tools.py of our earlier MuJoCo prototype (R7, not included), itself a line-by-line re-implementation of the lab's
OpenarmGUI openarm/gui/assistant/openarm_mcp.py (read-only, unchanged since R7). Names, arguments, defaults, texts
and the order of operations follow the lab's file. Differences:
  * Waiting for a motion advances simulated time with the lab's polling intervals (the lab polls in wall time).
  * The HOLDING verdict is on, as on the real robot (R7 had it off by default).
  * A tool returns text parts and pictures. RealToolBox turns them into the /tool reply: "content" keeps the lab's
    order (caption, picture, caption, picture ...) and is what the model gets on both backends, "pictures" are the
    page's full-size pictures of every onboard camera, "truth" is the ground truth for the page and the run record,
    never shown to the model.
"""
import json
import os
import traceback

import numpy as np

import real_bridge as B
import real_specs
from real_bridge import BridgeError

WRIST = {'left': '左腕', 'right': '右腕'}


class Picture:
    def __init__(self, image, tag):
        self.image, self.tag = image, tag


class Tools:
    """One method per tool of the lab's MCP server, on a RealBridge."""

    def __init__(self, bridge):
        self.b = bridge

    # ------------------------------------------------------------ helpers of openarm_mcp.py
    def _state(self):
        return self.b.state()

    def _arm(self, arm):
        return self._state()['arms'].get(arm, {})

    @staticmethod
    def _outcome(a, traj=None):
        if not a:
            return 'unknown (no arm state)'
        tr, g = a.get('tracking') or {}, a.get('gripper') or {}
        if traj and traj.get('status') == 'aborted':
            verdict = f"aborted: {traj.get('reason')}"
        elif a.get('hold_reason'):
            verdict = f"stopped: the server holds the arm ({a['hold_reason']})"
        elif a.get('moving') or a.get('warning'):
            verdict = 'still moving (timeout)'
        elif tr.get('blocked'):
            verdict = (f"stopped_short: grasp point {tr['grasp_point_error_cm']} cm from its target - the arm is "
                       'pressing on something; back off before any other move')
        else:
            verdict = 'completed' + (f" (grasp point within {tr['grasp_point_error_cm']} cm)" if tr else '')
        if g.get('holding'):
            verdict += (f"; gripper HOLDING an object: closed to {g['target_open_fraction']} but the fingers stopped at "
                        f"{g['open_fraction']} ({g.get('torque_nm')} N·m)")
        elif g.get('target_open_fraction') is not None and g['target_open_fraction'] <= 0.15 \
                and (g.get('open_fraction') or 0) <= 0.05 and not a.get('moving'):
            verdict += '; gripper closed on nothing'
        return verdict

    @staticmethod
    def _arm_line(name, a):
        if not a:
            return f'{name}: no state'
        g = a.get('gripper') or {}
        bits = [f'{name}:', 'enabled' if a.get('enabled') else 'DISABLED',
                f"grasp_point_m={a.get('grasp_point_m')}", f"gripper_open={g.get('open_fraction')}"]
        if g.get('holding'):
            bits.append('HOLDING_OBJECT')
        elif g.get('target_open_fraction') is not None and g['target_open_fraction'] <= 0.15 \
                and (g.get('open_fraction') or 0) <= 0.05:
            bits.append('gripper_empty')
        if a.get('gripper_down_axis'):
            bits.append(f"fingers_point={a['gripper_down_axis']}")
        if (a.get('tracking') or {}).get('blocked'):
            bits.append(f"BLOCKED(grasp point {a['tracking']['grasp_point_error_cm']} cm off its setpoint: pressing on something)")
        if a.get('hold_reason'):
            bits.append(f"HOLD({a['hold_reason']})")
        return ' '.join(bits)

    @staticmethod
    def _caption(cam, when=''):
        name = cam.get('name')
        what = f'{name} camera' if name else cam.get('source', '?')
        return f"Camera {cam['slot']} ({what}){when}:"

    @staticmethod
    def _views_for(cams, arm=None):
        live = [c for c in cams if c['live'] and c.get('kind') != 'depth']
        picked = [c for c in live if c.get('side_by_side_stereo') or c.get('name') == '头部']
        names = [WRIST[arm]] if arm in WRIST else list(WRIST.values())
        picked += [c for c in live if c.get('name') in names and c not in picked]
        return picked or live[:1]

    def _view(self, arm=None, max_width=512):
        out = []
        for cam in self._views_for(self.b.cameras(), arm):
            out += [self._caption(cam, ' after the move'),
                    Picture(self.b.frame(cam['slot'], max_width, 'left'), f"cam{cam['slot']}")]
        return out

    def _with_view(self, text, look_after, arm=None):
        if look_after and not text.startswith('NOT DONE'):
            return [text] + self._view(arm)
        return [text]

    def _wait(self, arm, timeout=20.0):
        """Block until the arm's setpoint has reached its goal, with the lab's polling intervals."""
        b = self.b
        t0 = b.t
        b.advance(0.1)
        while b.t - t0 < timeout:
            if not self._arm(arm).get('moving'):
                b.advance(0.15)
                return self._arm(arm)
            b.advance(0.25)
        return {'warning': f'still moving after {timeout:.0f}s', **self._arm(arm)}

    def _act(self, fn, body, arm, wait):
        try:
            res = fn(**body)
            if wait and arm:
                res['arm_state_after'] = self._wait(arm, timeout=max(20.0, res.get('eta_s', 0) * 2 + 5))
                res['result'] = self._outcome(res['arm_state_after'])
            return json.dumps(res, ensure_ascii=False)
        except BridgeError as e:
            return f'NOT DONE: {e}'

    def _observation(self, max_width=512, st=None):
        st = st or self._state()
        head = [f"control_allowed={st.get('claude_control_allowed')} robot_connected={st.get('gui_connected_to_robot')}"]
        head += [self._arm_line(s, st['arms'].get(s)) for s in ('left', 'right') if s in st['arms']]
        d = st.get('stereo_depth') or {}
        if d.get('available'):
            src = d.get('source', 'stereo matching')
            borrowed = ' with the stereo-matching pose: a few cm off until calibrate_camera adds SDK samples' \
                if d.get('pose_from') else ''
            head.append(f"head depth ({src}): calibrated (fit {d.get('fit_rms_mm')} mm{borrowed}) - use locate() for "
                        'positions' if d.get('calibrated') else
                        f"head depth ({src}): camera pose NOT calibrated ({d.get('samples', 0)} samples) - see "
                        'calibrate_camera')
        out = ['\n'.join(head)]
        for cam in st.get('cameras', []):
            if not cam.get('live') or cam.get('kind') == 'depth':
                continue
            out += [self._caption(cam), Picture(self.b.frame(cam['slot'], max_width, 'left'), f"cam{cam['slot']}")]
        return out

    # ------------------------------------------------------------ the 12 tools
    def observe(self, max_width=512):
        return self._observation(max_width)

    def move_to(self, left=None, right=None, speed_cm_s=10.0):
        b = self.b
        targets = {a: t for a, t in (('left', left), ('right', right)) if t}
        if not targets:
            return ['NOT DONE: give a target dict for left and/or right']
        try:
            st = self._state()
            bodies = {}
            for arm, t in targets.items():
                unknown = set(t) - {'x', 'y', 'z', 'rpy_deg', 'gripper'}
                if unknown:
                    return [f'NOT DONE: unknown keys for {arm}: {sorted(unknown)} (allowed: x, y, z, rpy_deg, gripper)']
                cur = (st['arms'].get(arm) or {}).get('grasp_point_m')
                if cur is None:
                    return [f'NOT DONE: no state for the {arm} arm']
                wp = {'xyz': [float(t.get(k, c)) for k, c in zip('xyz', cur)]}
                if t.get('rpy_deg') is not None:
                    wp['rpy_deg'] = t['rpy_deg']
                if t.get('gripper') is not None:
                    wp['gripper'] = t['gripper']
                bodies[arm] = {'arm': arm, 'waypoints': [wp], 'speed': speed_cm_s / 100}
            for arm, body in bodies.items():                # check every arm first: all or nothing
                b.trajectory(**{**body, 'dry_run': True})
            plans = {arm: b.trajectory(**{**body, 'dry_run': False}) for arm, body in bodies.items()}
            deadline = b.t + max(p.get('duration_s', 0) for p in plans.values()) + 15
            while b.t < deadline:
                b.advance(0.2)
                trs = b.state().get('trajectories', {})
                if all(trs.get(arm, {}).get('status') != 'running' for arm in bodies):
                    break
            b.advance(0.15)
            st = self._state()
            trs = st.get('trajectories', {})
            result = {arm: {'path_cm': plans[arm].get('path_cm'), 'duration_s': plans[arm].get('duration_s'),
                            'status': trs.get(arm, {}).get('status'), 'reason': trs.get(arm, {}).get('reason'),
                            'result': self._outcome(st['arms'].get(arm), trs.get(arm))}
                      for arm in bodies}
            return [json.dumps(result, ensure_ascii=False)] + self._observation(st=st)
        except BridgeError as e:
            return [f'NOT DONE: {e}']
        except (TypeError, ValueError) as e:
            return [f'NOT DONE: {type(e).__name__}: {e}']

    def get_robot_state(self):
        return [json.dumps(self._state(), ensure_ascii=False)]

    def look(self, slots=None, max_width=768, stereo='left'):
        cams = self.b.cameras()
        wanted = slots or [c['slot'] for c in cams if c['live'] and c.get('kind') != 'depth']
        if not wanted:
            return ['No camera has a live image. Ask the user to pick sources for the camera slots in the GUI '
                    '(相机 tab).']
        out = []
        for s in wanted:
            cam = next((c for c in cams if c['slot'] == s), None)
            try:
                img = self.b.frame(s, max_width, stereo)
                out += [f"Camera {s} ({cam['source'] if cam else '?'}):", Picture(img, f'cam{s}')]
            except (BridgeError, TypeError) as e:
                out.append(f'Camera {s}: {e}')
        return out

    def locate(self, points, slot=None):
        try:
            res = self.b.locate(points, slot)
        except BridgeError as e:
            return [f'NOT AVAILABLE: {e}']
        image = res.pop('image')
        return [json.dumps(res, ensure_ascii=False), 'Marked points (green = measured, red = failed):',
                Picture(image, 'locate')]

    def calibrate_camera(self, action='status', arm=None, x=None, y=None, slot=None, target_radius_cm=0.0, index=None):
        if action == 'status':
            return [json.dumps(self.b.calibration_report(), ensure_ascii=False)]
        return ['NOT DONE: the simulated head camera keeps one calibration for the whole session; '
                'only action="status" is available']

    def move_grasp_point(self, arm, dx_cm=0, dy_cm=0, dz_cm=0, droll_deg=0, dpitch_deg=0, dyaw_deg=0,
                         frame='world', wait=True, look_after=True):
        body = {'arm': arm, 'dx': dx_cm / 100, 'dy': dy_cm / 100, 'dz': dz_cm / 100,
                'droll': droll_deg, 'dpitch': dpitch_deg, 'dyaw': dyaw_deg, 'frame': frame}
        return self._with_view(self._act(self.b.move_tcp, body, arm, wait), look_after and wait, arm)

    def move_joints(self, arm, joints_deg, relative=True, wait=True, look_after=True):
        try:
            joints = {k: float(v) for k, v in joints_deg.items()}
        except (TypeError, ValueError, AttributeError):
            return ['NOT DONE: joints_deg must map joint names to numbers']
        body = {'arm': arm, 'joints': joints, 'relative': relative}
        return self._with_view(self._act(self.b.move_joints, body, arm, wait), look_after and wait, arm)

    def set_gripper(self, arm, open_fraction, wait=True, look_after=True):
        body = {'arm': arm, 'open_fraction': open_fraction}
        return self._with_view(self._act(self.b.gripper, body, arm, wait), look_after and wait, arm)

    def go_to_pose(self, arm, name, wait=True, look_after=True):
        return self._with_view(self._act(self.b.go_to_pose, {'arm': arm, 'name': name}, arm, wait),
                               look_after and wait, arm)

    def execute_trajectory(self, arm, waypoints, speed_cm_s=5.0, dry_run=False, wait=True, look_after=True):
        b = self.b
        body_wps = []
        for w in waypoints:
            if not isinstance(w, dict):
                return ['NOT DONE: every waypoint must be a dict']
            d = {k: w[k] for k in ('rpy_deg', 'gripper', 'pause_s') if w.get(k) is not None}
            if w.get('xyz_m') is not None:
                d['xyz'] = w['xyz_m']
            if w.get('dxyz_cm') is not None:
                try:
                    d['dxyz'] = [v / 100 for v in w['dxyz_cm']]
                except TypeError:
                    return ['NOT DONE: dxyz_cm must be a list of 3 numbers']
            unknown = set(w) - {'xyz_m', 'dxyz_cm', 'rpy_deg', 'gripper', 'pause_s'}
            if unknown:
                return [f'NOT DONE: unknown waypoint keys {sorted(unknown)}']
            body_wps.append(d)
        try:
            res = b.trajectory(arm, body_wps, speed_cm_s / 100, dry_run)
            if wait and not dry_run:
                deadline = b.t + res.get('duration_s', 0) + 15
                while b.t < deadline:
                    b.advance(0.25)
                    tr = b.state().get('trajectories', {}).get(arm, {})
                    if tr.get('status') != 'running':
                        break
                b.advance(0.15)
                st = self._state()
                res['trajectory'] = st.get('trajectories', {}).get(arm)
                res['arm_state_after'] = st['arms'].get(arm, {})
                res['result'] = self._outcome(res['arm_state_after'], res['trajectory'])
            return self._with_view(json.dumps(res, ensure_ascii=False), look_after and wait and not dry_run, arm)
        except BridgeError as e:
            return [f'NOT DONE: {e}']
        except (TypeError, ValueError) as e:
            return [f'NOT DONE: {type(e).__name__}: {e}']

    def hold_all(self):
        return [self._act(self.b.hold, {}, None, False)]


class RealToolBox:
    """The /tool transport of the real mode: the same reply fields as the sim mode's ToolBox plus "content" (the
    model's view in the lab's order) and "truth" (hidden from the model)."""

    def __init__(self, world, bridge):
        self.w, self.b = world, bridge
        self.tools = Tools(bridge)
        self.calls = 0

    def _extra(self, name, args):
        """Two sensors of this coffee corner for the harness (harness_real.py), not lab tools: the pocket scale and
        letting time pass."""
        if name == 'read_scale':
            if args:
                return ['INVALID_JSON: read_scale takes no arguments']
            return [json.dumps({'grams': self.w.scale_grams(), 'unit': 'g', 'resolution_g': 1}, ensure_ascii=False)]
        s = args.get('seconds') if isinstance(args, dict) else None
        if set(args or {}) - {'seconds'} or not isinstance(s, (int, float)) or isinstance(s, bool):
            return ['INVALID_JSON: wait takes {"seconds": number}']
        s = float(min(max(s, 1.0), 30.0))
        self.b.advance(s)
        return [json.dumps({'waited_s': s}), 'Camera 1 (头部 camera) after the wait:',
                Picture(self.b.frame(1, 512, 'left'), 'cam1')]

    def call(self, name, args, tag=None):
        self.calls += 1
        tag = tag or f'real{self.calls:03d}'
        err = None if name in ('read_scale', 'wait') else real_specs.check_args(name, args or {})
        if err:
            text = f'INVALID_JSON: {err}'
            return {'ok': False, 'text': text, 'content': [{'type': 'text', 'text': text}], 'pictures': {},
                    'inline': [], 'truth': self._truth(), 'invalid': True}
        self.b.locate_marked = None
        self.w.button_peak = 0.0                     # the start button's largest travel during this call (truth only)
        try:
            out = self._extra(name, args or {}) if name in ('read_scale', 'wait') else getattr(self.tools, name)(**(args or {}))
        except BridgeError as e:
            out = [f'NOT AVAILABLE: {e}']
        except Exception as e:                       # a simulator fault is reported like a refused call
            traceback.print_exc()
            out = [f'NOT AVAILABLE: the simulator failed ({type(e).__name__}: {e})']
        content, inline, texts, k = [], [], [], 0
        for item in out:
            if isinstance(item, Picture):
                k += 1
                path = os.path.join(self.w.image_dir, f'{tag}_agent{k}_{item.tag}.jpg')
                with open(path, 'wb') as f:
                    f.write(B.jpeg_bytes(item.image))
                content.append({'type': 'image', 'path': path})
                inline.append(path)
            else:
                content.append({'type': 'text', 'text': str(item)})
                texts.append(str(item))
        first = texts[0] if texts else ''
        ok = not first.startswith(('NOT DONE', 'NOT AVAILABLE', 'INVALID_JSON'))
        pics = self.w.snapshot(tag)
        pictures = {c: p[0] for c, p in pics.items()}
        if self.b.locate_marked is not None:
            path = os.path.join(self.w.image_dir, f'{tag}_locate.jpg')
            self.b.locate_marked.convert('RGB').save(path, quality=88)
            pictures['locate'] = path
        return {'ok': ok, 'text': '\n'.join(texts), 'content': content, 'pictures': pictures, 'inline': inline,
                'truth': self._truth()}

    def _truth(self):
        try:
            t = self.b.truth()
            t['button_travel_peak_mm'] = round(float(getattr(self.w, 'button_peak', 0.0)) * 1000, 3)
            return t
        except Exception as e:
            return {'error': f'{type(e).__name__}: {e}'}


def _np_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)
