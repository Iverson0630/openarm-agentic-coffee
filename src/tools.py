"""The agent's tools on the coffee world (runs inside the Isaac process). Simulation only.

ToolBox.call(name, args, tag) returns {"ok", "text", "pictures": {cam: full path}, "inline": [agent picture paths]}.
"ok" False means the tool refused or failed and nothing (more) moved.
"""
import json
import math
import traceback

import numpy as np

import coffee_world as W
import tool_specs
from coffee_world import RefuseError

SLOTS = {1: 'head', 2: 'left_wrist', 3: 'right_wrist', 4: 'overview'}


class ToolBox:
    def __init__(self, world):
        self.w = world
        self.calls = 0

    # ----------------------------------------------------------------------------------------- dispatch
    def call(self, name, args, tag=None):
        self.calls += 1
        tag = tag or f'call{self.calls:03d}'
        err = tool_specs.check_args(name, args or {})
        if err:
            return {'ok': False, 'text': f'INVALID_JSON: {err}', 'pictures': {}, 'inline': []}
        try:
            text, cams, inline, ok = getattr(self, 't_' + name)(**(args or {}))
        except RefuseError as e:
            text, cams, inline, ok = str(e), self.w.cams, (), False
        except Exception as e:           # a bug must not kill the server, the agent sees the error
            text, cams, inline, ok = f'ERROR: {type(e).__name__}: {e}', self.w.cams, (), False
            traceback.print_exc()
        # every step that takes pictures shows all cameras of the world on the page (the three onboard ones, plus
        # the scene camera when the server runs with --overview 1); `inline` picks what the agent itself sees
        pics = self.w.snapshot(tag) if cams else {}
        return {'ok': ok, 'text': text, 'pictures': {c: p[0] for c, p in pics.items()},
                'inline': [pics[c][1] for c in inline if c in pics]}

    # ----------------------------------------------------------------------------------------- helpers
    def _state_text(self):
        w = self.w
        return '\n'.join(w.arm_lines() + ['Objects (positions from the simulator, robot frame):'] + w.object_table()
                         + w.machine_lines() + [f'simulated time {w.sim_time:.1f} s'])

    def _arm(self, arm):
        if arm not in ('left', 'right'):
            raise RefuseError(f'NOT DONE: arm must be "left" or "right", not {arm!r}')
        return arm

    def _views_after(self, arm=None):
        """Pictures after a tool: the page gets every camera, the agent the main view plus the working wrist. The
        main view is the scene camera when it exists, else the head camera (both wrists too when no arm moved)."""
        if self.w.has_overview:
            inline = ['overview', f'{arm}_wrist'] if arm else ['overview', 'head']
        else:
            inline = ['head', f'{arm}_wrist'] if arm else ['head', 'left_wrist', 'right_wrist']
        return list(self.w.cams), inline

    def _gripper_report(self, side, frac_before=None):
        h = self.w.held[side]
        if h:
            return f'gripper HOLDING an object ({h[0]}), opening {self.w.open_fraction(side):.2f}'
        return f'gripper empty, opening {self.w.open_fraction(side):.2f}'

    def _close(self, side):
        name, frac = self.w._close_and_attach(side)
        if name:
            return f'gripper HOLDING an object ({name}): the fingers stopped at opening {frac:.2f}'
        return f'gripper closed on nothing (opening {frac:.2f})'

    # ----------------------------------------------------------------------------------------- lab tools
    def t_observe(self, max_width=512):
        cams, inline = self._views_after()
        return ('Simulated OpenArm v2 coffee corner (Isaac Sim 5.0, not the real robot).\n' + self._state_text(),
                cams, inline, True)

    def t_look(self, slots=None, max_width=512):
        avail = [s for s in (1, 2, 3, 4) if SLOTS[s] in self.w.cams]
        slots = list(slots or avail)
        want = [SLOTS[s] for s in slots if s in avail]
        text = 'Cameras: ' + (', '.join(f'{s} {SLOTS[s]}' for s in slots if s in avail) or 'none')
        if any(s not in avail for s in slots):
            text += ('. Slot 4 (scene camera) is off in this simulation (it runs without --overview 1). '
                     'Use slots 1 to 3.')
        return text, list(self.w.cams), want, True

    def t_get_robot_state(self):
        w = self.w
        st = w.state_dict()
        st['joints_deg'] = {s: {f'joint{i + 1}': round(math.degrees(float(v)), 1) for i, v in
                                enumerate(w.robot.data.joint_pos[0, w.arm_joint_ids[s]])} for s in ('left', 'right')}
        st['gripper_open_fraction'] = {s: round(w.open_fraction(s), 2) for s in ('left', 'right')}
        st['saved_poses'] = ['ready']
        st['step_limits'] = {'move_grasp_point_cm': W.STEP_CAP_CM, 'move_to_speed_cm_s_max': W.SPEED_MAX * 100}
        st['frame'] = 'robot frame: origin at the base of the body column, +x forward, +y left, +z up, metres'
        return json.dumps(st, ensure_ascii=False), [], [], True

    def t_move_to(self, left=None, right=None, speed_cm_s=10.0):
        w = self.w
        targets, grips = {}, {}
        for side, t in (('left', left), ('right', right)):
            if not t:
                continue
            cur = w.grasp_point(side)
            targets[side] = np.array([float(t.get(k, c)) for k, c in zip('xyz', cur)])
            if t.get('gripper') is not None:
                grips[side] = float(t['gripper'])
        if not targets and not grips:
            raise RefuseError('NOT DONE: give a target dict for left and/or right')
        res = w._move(targets, speed=float(speed_cm_s) / 100) if targets else {}
        for side, g in grips.items():
            if g < 0.5 and not w.held[side]:
                res.setdefault(side, {})['gripper'] = self._close(side)
            else:
                if g >= 0.5 and w.held[side]:
                    name = w._release(side)
                    w.unpin(name)
                    res.setdefault(side, {})['gripper'] = f'released {name}'
                w.grip_target[side] = w._grip_angle(side, g)
                w.run(0.5)
        arm = next(iter(targets or grips))
        cams, inline = self._views_after(arm if len(targets or grips) == 1 else None)
        return json.dumps(res, ensure_ascii=False) + '\n' + '\n'.join(w.arm_lines()), cams, inline, True

    def t_move_grasp_point(self, arm, dx_cm=0.0, dy_cm=0.0, dz_cm=0.0, frame='world'):
        w, side = self.w, self._arm(arm)
        d = np.array([dx_cm, dy_cm, dz_cm], dtype=float)
        if np.any(np.abs(d) > W.STEP_CAP_CM + 1e-9):
            raise RefuseError(f'NOT DONE: an offset exceeds the per-call cap of {W.STEP_CAP_CM:g} cm. Nothing moved.')
        if frame == 'gripper':
            _, q = w._ee_pose(side)
            d = W.quat_apply(q.unsqueeze(0), W.torch.tensor([d], dtype=W.torch.float32, device=w.sim.device))[0].cpu().numpy()
        target = w.grasp_point(side) + d / 100.0
        res = w._move({side: target}, speed=0.06)
        cams, inline = self._views_after(side)
        return json.dumps(res, ensure_ascii=False) + '\n' + '\n'.join(w.arm_lines()), cams, inline, True

    def t_set_gripper(self, arm, open_fraction):
        w, side = self.w, self._arm(arm)
        if open_fraction < 0.5:
            if w.held[side]:
                text = self._gripper_report(side)
            else:
                text = self._close(side)
        else:
            text = ''
            if w.held[side]:
                name = w._release(side)
                w.unpin(name)
                text = f'released {name}; '
            w.grip_target[side] = w._grip_angle(side, open_fraction)
            w.run(0.5)
            text += self._gripper_report(side)
        cams, inline = self._views_after(side)
        return text, cams, inline, True

    def t_go_to_pose(self, arm, name):
        w, side = self.w, self._arm(arm)
        res = w.move_ee_to(side, *w.ready_ee[side])
        cams, inline = self._views_after(side)
        return json.dumps({side: res}, ensure_ascii=False) + '\n' + '\n'.join(w.arm_lines()), cams, inline, True

    def t_hold_all(self):
        w = self.w
        for side in ('left', 'right'):
            w.ee_target[side] = w._ee_pose(side)
        w.run(0.2)
        return 'Both arms hold where they are.', list(w.cams), [], True

    # ----------------------------------------------------------------------------------------- module tools
    def t_find_objects(self):
        w = self.w
        return '\n'.join(['Objects (positions from the simulator, robot frame, metres):'] + w.object_table()
                         + w.machine_lines() + w.arm_lines()), [], [], True

    def t_pick(self, object, arm='auto'):
        w = self.w
        if any(h and h[0] == object for h in w.held.values()):
            raise RefuseError(f'NOT DONE: {object} is already held.')
        bottom, top = w._obj_bottom_top(object)
        if arm == 'auto':
            side = 'left' if bottom[1] >= 0 else 'right'
            if w.held[side] and not w.held['right' if side == 'left' else 'left']:
                side = 'right' if side == 'left' else 'left'
        else:
            side = self._arm(arm)
        if w.held[side]:
            raise RefuseError(f'NOT DONE: the {side} hand already holds {w.held[side][0]}. Place it first.')
        was_under_spout = w.cup_under_spout() == object if object in W.CUPS else False
        gp, quat, pre = w.grasp_plan(object, side)
        w._reach_check(side, gp, quat)
        how = 'in front of'
        try:
            w._reach_check(side, pre, quat)
        except RefuseError:             # too close to the robot for a front approach: come down from above
            pre, how = gp + np.array([0.0, 0.0, 0.10]), 'above'
            w._reach_check(side, pre, quat)
        lines = []
        w.grip_target[side] = w._grip_angle(side, 1.0)
        r1 = w._move({side: pre}, speed=0.12, quats={side: quat})
        lines.append(f"10 cm {how} {object}, fingers forward: {r1[side]['result']}")
        r2 = w._move({side: gp}, speed=0.05)
        lines.append(f"to the grasp: {r2[side]['result']}")
        lines.append(self._close(side))
        ok = w.held[side] is not None and w.held[side][0] == object
        if was_under_spout:     # the spout is above: lift a little, back out toward the robot, then lift
            lines.append(f"lift 2 cm: {w._move({side: gp + np.array([0.0, 0.0, 0.02])}, speed=0.04)[side]['result']}")
            lines.append(f"back 8 cm: {w._move({side: w.grasp_point(side) + np.array([-0.08, 0, 0])}, speed=0.08)[side]['result']}")
            lines.append(f"lift 6 cm: {w._move({side: w.grasp_point(side) + np.array([0, 0, 0.06])}, speed=0.08)[side]['result']}")
        else:
            lines.append(f"lift 8 cm: {w._move({side: gp + np.array([0.0, 0.0, 0.08])}, speed=0.06)[side]['result']}")
        b2, _ = w._obj_bottom_top(object)
        lines.append(f"{object} bottom now at [{b2[0]:.3f}, {b2[1]:.3f}, {b2[2]:.3f}] m, "
                     + ('lifted' if b2[2] > W.TABLE_Z + 0.05 else 'still on the table'))
        lines += w.arm_lines()
        cams, inline = self._views_after(side)
        return ('pick ' + ('succeeded' if ok else 'FAILED: not holding ' + object) + f' ({side} arm)\n'
                + '\n'.join(lines)), cams, inline, ok

    def t_place(self, target, x=None, y=None, arm=None):
        w = self.w
        sides = [s for s in ('left', 'right') if w.held[s]] if arm is None else [self._arm(arm)]
        if not sides or not w.held[sides[0]]:
            raise RefuseError('NOT DONE: no hand holds an object. Pick one first.')
        if len(sides) > 1:
            raise RefuseError('NOT DONE: both hands hold something. Say which arm.')
        side = sides[0]
        name = w.held[side][0]
        if target == 'under_spout':
            xy, support = np.array(w.spout_xy), w.tray_z
        elif target == 'serving_spot':
            xy, support = np.array(W.SERVING_XY), W.TABLE_Z
        else:
            if x is None or y is None:
                raise RefuseError('NOT DONE: target "table" needs x and y in metres.')
            xy, support = np.array([x, y], dtype=float), W.TABLE_Z
        gp_now = w.grasp_point(side)
        bottom, top = w._obj_bottom_top(name)
        axis = w.body_axis_xy(name)
        off = np.array([axis[0], axis[1], bottom[2]]) - gp_now     # body axis at the bottom, relative to the grasp point
        gp_place = np.array([xy[0] - off[0], xy[1] - off[1], support + 0.010 - off[2]])
        # carry high enough to clear the other objects. Under the spout: come down 12 cm in front of the machine and
        # slide in. Elsewhere: come down from above.
        transit_z = W.TABLE_Z + {'under_spout': 0.07, 'serving_spot': 0.05}.get(target, 0.10) - off[2]   # cup bottom above the table
        lift = np.array([gp_now[0], gp_now[1], transit_z])
        if target == 'under_spout':
            front = gp_place - np.array([0.08, 0.0, 0.0])
            path = [('carry to 8 cm in front of the target', np.array([front[0], front[1], transit_z]), 0.10),
                    ('lower', front, 0.06), ('slide in under the spout', gp_place, 0.05)]
        else:
            path = [('carry above the target', np.array([gp_place[0], gp_place[1], transit_z]), 0.10),
                    ('lower', gp_place, 0.05)]
        for p in [lift] + [p for _, p, _ in path]:
            w._reach_check(side, p)
        lines = []
        if transit_z > gp_now[2] + 0.005:
            lines.append(f"lift: {w._move({side: lift}, speed=0.08)[side]['result']}")
        for label, p, v in path:
            lines.append(f"{label}: {w._move({side: p}, speed=v)[side]['result']}")
        # closed loop before letting go: measure where the cup is and shift the hand by the error (up to 3 times)
        for k in range(3):
            ax = w.body_axis_xy(name)
            b, _ = w._obj_bottom_top(name)
            err = np.array([xy[0] - ax[0], xy[1] - ax[1], (support + 0.006) - b[2]])
            if np.linalg.norm(err[:2]) < 0.008 and abs(err[2]) < 0.01:
                break
            try:
                r = w._move({side: w.grasp_point(side) + err}, speed=0.03)[side]['result']
                lines.append(f'correction {k + 1} by {np.linalg.norm(err[:2]) * 100:.1f} cm: {r}')
            except RefuseError as e:
                lines.append(f'no correction: {e}')
                break
        released = w._release(side)
        lines.append(f'opened the gripper on {released}')
        retreat = ([('pull the hand back 10 cm', np.array([-0.10, 0.0, 0.0])), ('raise the hand 6 cm', np.array([0, 0, 0.06]))]
                   if target == 'under_spout' else [('raise the hand 8 cm', np.array([0.0, 0.0, 0.08]))])
        for label, d in retreat:
            try:
                lines.append(f"{label}: {w._move({side: w.grasp_point(side) + d}, speed=0.08)[side]['result']}")
            except RefuseError as e:
                lines.append(f'hand stays: {e}')
                break
        w.unpin(released)            # only now, with the fingers away, physics takes the cup back
        b2, _ = w._obj_bottom_top(name)
        err = float(np.linalg.norm(w.body_axis_xy(name) - xy))
        where = {'under_spout': 'under the spout' if w.cup_under_spout() == name else 'NOT under the spout',
                 'serving_spot': 'on the serving coaster' if err < W.SERVING_R else 'NOT on the serving coaster',
                 'table': 'on the table'}[target]
        upright = 'upright' if b2[2] < support + 0.02 else 'not resting on the surface'
        lines.append(f'{name} bottom at [{b2[0]:.3f}, {b2[1]:.3f}, {b2[2]:.3f}] m, {err * 100:.1f} cm from the target '
                     f'centre, {where}, {upright}')
        lines += w.arm_lines()
        cams, inline = self._views_after(side)
        ok = (target != 'under_spout' or w.cup_under_spout() == name) and (target != 'serving_spot' or err < W.SERVING_R)
        return f'place {name} ({side} arm) ' + ('done' if ok else 'missed the target') + '\n' + '\n'.join(lines), \
            cams, inline, ok

    def t_press_button(self, name='start', arm=None):
        w = self.w
        side = arm or 'left'
        side = self._arm(side)
        if w.held[side]:
            raise RefuseError(f'NOT DONE: the {side} hand holds {w.held[side][0]}. Press with an empty hand.')
        text = w.press_start(side)
        cams, inline = self._views_after(side)
        return text + '\n' + '\n'.join(w.machine_lines()), cams, inline, True

    def t_wait(self, seconds):
        w = self.w
        s = float(min(max(seconds, 1.0), 30.0))
        w.run(s)
        cups = [r for r in w.object_table() if r.startswith(('- mug', '- paper_cup'))]
        return (f'waited {s:.1f} s of simulated time\n' + '\n'.join(w.machine_lines() + cups),
                list(w.cams), ['overview' if w.has_overview else 'head'], True)
