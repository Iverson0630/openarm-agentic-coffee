#!/usr/bin/env python3
"""Offline tests of the real-mode harness (harness_real.py) and its wiring (simulation only, no Isaac, no API calls).

    python tests/test_harness.py
"""
import json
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
from PIL import Image  # noqa: E402

import harness_real as HR  # noqa: E402
import real_specs as RS  # noqa: E402

RESULTS = []
TMP = tempfile.mkdtemp(prefix='r9_harness_test_')


def check(name, cond, info=''):
    RESULTS.append((name, bool(cond)))
    print(('PASS ' if cond else 'FAIL ') + name + ('' if cond else f'  -> {str(info)[:300]}'), flush=True)


class FakeSim(BaseHTTPRequestHandler):
    """/tool in the real mode with a fixed robot state; /truth with a mug held in the left hand."""
    state = {'holding': True, 'grams': 205, 'green': False}
    calls = []

    def log_message(self, *a):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        FakeSim.calls.append(body)
        if self.path == '/truth':
            return self._send({'ok': True, 'truth': {
                'objects': {'mug_red': {'bottom_m': [0.40, 0.10, 0.62], 'axis_xy': [0.40, 0.10], 'tilt_deg': 0.0}},
                'left_grasp_point_m': [0.36, 0.10, 0.65], 'left_gripper_angle_rad': -0.2, 'right_grasp_point_m': [0.4, -0.2, 0.8],
                'right_gripper_angle_rad': -0.75, 'table_z': 0.55, 'scale_g_true': 0.0, 'brew': {'state': 'idle'}}})
        name = body.get('name')
        st = FakeSim.state
        img = os.path.join(TMP, f"img_{len(FakeSim.calls)}.jpg")
        a = np.zeros((240, 320, 3), np.uint8)
        if st['green']:
            a[30:36, 70:76] = (150, 250, 195)
        Image.fromarray(a).save(img)
        if name == 'get_robot_state':
            text = json.dumps({'arms': {'left': {'gripper': {'holding': st['holding'], 'open_fraction': 0.4, 'torque_nm': 1.5},
                                                 'grasp_point_m': [0.36, 0.10, 0.65], 'goal_deg': {f'joint{i}': 0 for i in range(1, 8)}},
                                        'right': {'gripper': {'holding': False, 'open_fraction': 1.0, 'torque_nm': 0.0},
                                                  'grasp_point_m': [0.4, -0.2, 0.8], 'goal_deg': {f'joint{i}': 0 for i in range(1, 8)}}}})
            content = [{'type': 'text', 'text': text}]
        elif name == 'read_scale':
            text = json.dumps({'grams': st['grams']})
            content = [{'type': 'text', 'text': text}]
        else:
            text = '{"ok": true, "result": "completed"}'
            content = [{'type': 'text', 'text': text}, {'type': 'text', 'text': 'Camera 1 (头部 camera) after the move:'},
                       {'type': 'image', 'path': img}, {'type': 'text', 'text': 'Camera 2 (左腕 camera) after the move:'},
                       {'type': 'image', 'path': img}]
        return self._send({'ok': True, 'text': text, 'content': content, 'pictures': {'head': img},
                           'truth': {'seed': 1}, 'sim_t_start': 10.0, 'sim_t_end': 12.5})


class StepStub:
    """A right hand at z 0.7105 holding a cup over the scale (grasp point 0.0615 above the platform when the cup rests).
    block_z: something under the hand stops it there. The scale counts the cup from 1.2 cm above, as the simulation."""

    def __init__(self, block_z):
        self.block, self.z, self.calls = block_z, 0.7105, []

    def tool(self, name, args=None):
        self.calls.append((name, args or {}))
        if name == 'get_robot_state':
            text = json.dumps({'arms': {'right': {'grasp_point_m': [0.5, -0.33, self.z]}}})
        elif name == 'read_scale':
            text = json.dumps({'grams': 312 if self.z - 0.6115 <= 0.012 else 0})
        else:
            target = args['right']['z']
            self.z = max(target, self.block or 0.0)
            text = json.dumps({'right': {'result': f'completed (grasp point within {(self.z - target) * 100 + 0.3:.1f} cm)'}})
        return {'content': [{'type': 'text', 'text': text}]}


class PressStub:
    """look returns a head picture with the machine's light; locate measures nothing (the press stops there)."""

    def __init__(self, image):
        self.image, self.calls = image, []

    def tool(self, name, args=None):
        self.calls.append((name, args or {}))
        if name == 'look':
            return {'content': [{'type': 'text', 'text': 'Camera 1'}, {'type': 'image', 'path': self.image}]}
        return {'content': [{'type': 'text', 'text': json.dumps({'points': [{'point': [0, 0], 'error': 'No texture'}]})}]}


class BackOffStub:
    """get_robot_state gives a grasp point; move_grasp_point is blocked from the n-th call on."""

    def __init__(self, blocked_after, lags=None):
        self.n, self.blocked_after, self.calls, self.lags = 0, blocked_after, [], list(lags or [])

    def tool(self, name, args=None):
        self.calls.append((name, args or {}))
        if name == 'get_robot_state':
            text = json.dumps({'arms': {'left': {'grasp_point_m': [0.47, 0.25, 0.82],
                                                 'joints_deg': {'joint1': 10.0, 'joint4': 48.0},
                                                 'goal_deg': {'joint1': 10.0, 'joint4': 60.0}}}})
        elif name == 'move_grasp_point':
            self.n += 1
            if self.lags:
                res = self.lags.pop(0)
            else:
                res = ('stopped_short: grasp point 4.0 cm from its target - the arm is pressing'
                       if self.n > self.blocked_after else 'completed (grasp point within 0.2 cm)')
            text = json.dumps({'left': {'result': res}})
        else:
            text = json.dumps({'left': {'result': 'completed (grasp point within 0.0 cm)'}})
        return {'content': [{'type': 'text', 'text': text}]}


class LocateStub:
    """locate only: the first three points are on the rim (at rim_z), the rest on the table (at table_z)."""

    def __init__(self, rim_z, table_z):
        self.rim_z, self.table_z, self.calls = rim_z, table_z, []

    def tool(self, name, args=None):
        self.calls.append((name, args or {}))
        pts = (args or {}).get('points') or []
        out = [{'point': p, 'xyz_m': [0.40 + 0.01 * i, 0.05, self.rim_z if i < 3 else self.table_z]}
               for i, p in enumerate(pts)]
        return {'content': [{'type': 'text', 'text': json.dumps({'points': out})}]}


def main():
    srv = ThreadingHTTPServer(('127.0.0.1', 0), FakeSim)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_address[1]}'
    try:
        # switches and specs
        names = lambda sw: [s['name'] for s in HR.extra_specs(sw)]           # noqa: E731
        check('switches off: no extra tools, no prompt text', names({}) == [] and HR.prompt_extra({}) == '')
        check('skills notes: load_skill, wait, read_scale only', names({'skills': 'notes'}) == ['wait', 'read_scale', 'load_skill'])
        check('skills compiled + ledger: 9 extra tools', len(names({'skills': 'compiled', 'ledger': 'on'})) == 9
              and 'skill_pick' in names({'skills': 'compiled'}) and 'ledger_check' in names({'ledger': 'on'}))
        check('normalize: unknown values fall back to the defaults', HR.normalize({'skills': 'x', 'image_width': 99999})
              == {**HR.DEFAULT_SWITCHES, 'image_width': 1280})
        for n in ('pick_side_grasp', 'place_on_surface', 'press_start_button', 'coffee_flow'):
            check(f'note {n} exists', os.path.exists(os.path.join(HR.NOTES_DIR, n + '.md')))
        # session: forwarding, timing, picture filters
        run_dir = os.path.join(TMP, 'run')
        os.makedirs(run_dir)
        s = HR.HarnessSession({'ledger': 'on', 'images': 'head', 'image_width': 256}, url, run_dir)
        r = s.call('move_grasp_point', {'arm': 'left', 'dz_cm': 2}, 1)
        kinds = [c['type'] for c in r['content']]
        check('lab tool forwarded with its simulated time', r['sim_dt'] == 2.5 and r['inner'] == 1 and r['wall_s'] >= 0)
        check('images=head drops the wrist picture and its caption', kinds == ['text', 'text', 'image']
              and not any('左腕' in c.get('text', '') for c in r['content']), kinds)
        img = next(c['path'] for c in r['content'] if c['type'] == 'image')
        check('image_width shrinks the picture', Image.open(img).width == 256, img)
        s2 = HR.HarnessSession({'images': 'min'}, url, run_dir)
        r = s2.call('move_grasp_point', {'arm': 'left', 'dz_cm': 2}, 1)
        check('images=min: no pictures after a motion', [c['type'] for c in r['content']] == ['text'])
        r = s2.call('observe', {}, 2)
        check('images=min keeps the pictures of observe', any(c['type'] == 'image' for c in r['content']))
        check('a harness tool that is off is unknown', s2.call('ledger_read', {}, 3)['invalid'])
        # ledger
        r = s.call('ledger_check', {'id': 'g1'}, 2)
        check('ledger_check before a plan: refused', not r['ok'])
        r = s.call('ledger_plan', {'subgoals': [{'id': 'g1', 'goal': 'x', 'check': {'type': 'made_up'}}]}, 3)
        check('ledger_plan: a check outside the menu is refused', not r['ok'] and 'menu' in r['text'])
        r = s.call('ledger_plan', {'subgoals': [{'id': 'g1', 'goal': 'see', 'check': {'type': 'visual', 'question': 'q'}}]}, 4)
        check('ledger_plan: visual checks refused with checker sensor', not r['ok'] and 'visual' in r['text'])
        plan = [{'id': 'g1', 'goal': 'hold the mug', 'check': {'type': 'holding', 'arm': 'left'}},
                {'id': 'g2', 'goal': 'on the scale', 'check': {'type': 'scale_reads', 'min_g': 150, 'max_g': 400}},
                {'id': 'g3', 'goal': 'brewing', 'check': {'type': 'machine_brewing'}}]
        r = s.call('ledger_plan', {'subgoals': plan}, 5)
        check('ledger_plan: accepted, three open sub-goals', r['ok'] and r['text'].count('[open]') == 3, r['text'])
        r = s.call('ledger_check', {'id': 'g1'}, 6)
        check('holding check passes from the HOLDING reading', 'g1: PASSED' in r['text'], r['text'])
        FakeSim.state['green'] = False
        r = s.call('ledger_check', {'id': 'g3'}, 7)
        check('machine_brewing fails while the light is off', 'g3: FAILED' in r['text'], r['text'])
        FakeSim.state['green'] = True
        r = s.call('ledger_check', {'id': 'g3'}, 8)
        check('machine_brewing passes when the light is green', 'g3: PASSED' in r['text'], r['text'])
        r = s.call('ledger_check', {'id': 'g2'}, 9)
        check('scale check passes at 205 g', 'g2: PASSED' in r['text'], r['text'])
        led = json.load(open(os.path.join(run_dir, 'ledger.json')))
        check('ledger.json holds statuses set by checks only', [g['status'] for g in led['subgoals']] == ['passed', 'passed', 'passed'])
        r = s.call('ledger_plan', {'subgoals': plan}, 10)
        check('ledger_plan cannot rewrite a ledger with passed sub-goals', not r['ok'])
        hidden = [json.loads(line) for line in open(os.path.join(run_dir, 'ledger_truth.jsonl'))]
        check('hidden truth log: holding agrees, scale is a false accept (truth 0 g)',
              hidden[0]['agree'] is True and hidden[-1]['check']['type'] == 'scale_reads' and hidden[-1]['agree'] is False, hidden)
        check('the agent never sees the truth log', all('truth' not in c.get('text', '') or 'Ledger' in c.get('text', '')
                                                        for c in r['content']))
        # completion split
        meta = {'duration_s': 100.0}
        calls = [{'wall_s': 20.0, 'sim_dt': 8.0, 'checker_s': 0.0}, {'wall_s': 10.0, 'sim_dt': 2.0, 'checker_s': 3.0}]
        sp = HR.completion_split(meta, calls)
        check('completion = model + robot + checker, overhead left out', sp['model_s'] == 70.0 and sp['robot_s'] == 10.0
              and sp['checker_s'] == 3.0 and sp['sim_overhead_s'] == 17.0 and sp['completion_s'] == 83.0, sp)
        # truth relations
        tr = {'objects': {'mug_red': {'bottom_m': [0.40, 0.40, 0.55], 'axis_xy': [0.40, 0.40], 'tilt_deg': 2}},
              'table_z': 0.55, 'coaster': [0.40, 0.40, 0.045], 'brew': {'state': 'brewing'}, 'scale_g_true': 200,
              'left_grasp_point_m': [0.3, 0.3, 0.8], 'left_gripper_angle_rad': -0.75}
        check('truth: on_coaster, brewing, scale, released', HR.truth_relation(tr, 'on_coaster') and
              HR.truth_relation(tr, 'machine_brewing') and HR.truth_relation(tr, 'scale_reads', {'min_g': 150}) and
              HR.truth_relation(tr, 'released', {'arm': 'left'}))
        check('tracking_cm reads the lab verdict', HR.tracking_cm('completed (grasp point within 1.4 cm); x') == 1.4
              and HR.tracking_cm('stopped_short: grasp point 3.1 cm from its target') == 3.1)
        # holding truth: a cup held level with the scale top but away from it is held; one standing on the scale is not
        tr0 = {'table_z': 0.546, 'scale_top_z': 0.5755, 'scale_center_xy': [0.55, -0.33], 'left_grasp_point_m': [0.36, 0.10, 0.62],
               'objects': {'mug_red': {'bottom_m': [0.40, 0.10, 0.578], 'axis_xy': [0.40, 0.10], 'tilt_deg': 1.0}}}
        tr1 = {**tr0, 'left_grasp_point_m': [0.50, -0.33, 0.62],
               'objects': {'mug_red': {'bottom_m': [0.55, -0.33, 0.5757], 'axis_xy': [0.55, -0.33], 'tilt_deg': 1.0}}}
        check('holding truth: held level with the scale top counts, standing on the scale does not',
              HR.truth_relation(tr0, 'holding', {'arm': 'left'}) is True
              and HR.truth_relation(tr1, 'holding', {'arm': 'left'}) is False)
        tr2 = {**tr0, 'left_gripper_angle_rad': -0.75, 'objects': {
            'paper_cup': {'bottom_m': [0.40, 0.10, 0.584], 'axis_xy': [0.40, 0.10], 'tilt_deg': 83.3}}}
        tr3 = {**tr0, 'left_gripper_angle_rad': -0.31}
        check('holding truth: a knocked-over cup by an open hand is not held, a gripped lifted mug is',
              HR.truth_relation(tr2, 'holding', {'arm': 'left'}) is False
              and HR.truth_relation({**tr2, 'left_gripper_angle_rad': 0.0}, 'holding', {'arm': 'left'}) is False
              and HR.truth_relation(tr3, 'holding', {'arm': 'left'}) is True
              and HR.truth_relation({**tr3, 'left_gripper_angle_rad': -0.75}, 'holding', {'arm': 'left'}) is False)
        # rim guard: table pixels, table height, refusal of a low rim, grasp height from the table
        tp = HR.table_pixels([[0.433, 0.636], [0.49, 0.636], [0.461, 0.657]])
        check('rim guard: five table pixels in a column below the rim front point',
              len(tp) == 5 and all(p[0] == 0.461 for p in tp) and all(p[1] > 0.657 for p in tp)
              and tp == sorted(tp, key=lambda p: p[1]) and all(0.02 <= c <= 0.98 for p in tp for c in p), tp)
        check('rim guard: table height is the lowest measured point (a point on the cup body is higher)',
              HR.table_height([0.562, 0.60, 0.563]) == 0.562 and HR.table_height([None, None]) is None
              and HR.table_height([0.6, None]) == 0.6)
        for rim_z, want in ((0.585, 'refused'), (0.600, 'grasp')):
            stub = LocateStub(rim_z, 0.562)
            sk = HR.Skills(stub)
            seen = {}
            sk._grasp = lambda axis, top, geo, arm, lift_cm, log, bottom=None: (                  # noqa: E731
                seen.update(top=top, bottom=bottom) or (True, 'picked', log, 'left'))
            ok, text, log, arm = sk.pick([[0.433, 0.636], [0.49, 0.636], [0.461, 0.657]])
            if want == 'refused':
                check('rim guard: a rim 2.3 cm above the table is refused, nothing moves',
                      not ok and 'only 2.3 cm above the table' in text and 'top edge of the rim' in text
                      and [c[0] for c in stub.calls] == ['locate'] and len(stub.calls[0][1]['points']) == 8, text)
            else:
                check('rim guard: a low but plausible rim passes, the grasp height comes from the table',
                      ok and abs(seen['top'] - (0.562 + 0.061)) < 1e-9 and seen['bottom'] == 0.562, (text, seen))
        for mode, want_top in (('max', 0.633), ('table', 0.623)):
            sk = HR.Skills(LocateStub(0.630, 0.562))
            sk.rim_guard = mode
            seen = {}
            sk._grasp = lambda axis, top, geo, arm, lift_cm, log, bottom=None: (                  # noqa: E731
                seen.update(top=top, bottom=bottom) or (True, 'picked', log, 'left'))
            ok, text, log, arm = sk.pick([[0.433, 0.636], [0.49, 0.636], [0.461, 0.657]])
            check(f'rim guard {mode}: a rim above the table-based height gives the grasp at {want_top}',
                  ok and abs(seen['top'] - want_top) < 1e-9 and seen['bottom'] == 0.562, seen)
        check("rim guard default is variant 1 ('table'), and the tool text says so",
              HR.RIM_GUARD == 'table' and 'takes the grasp height from the table' in
              HR.SPEC_BY_NAME['skill_pick']['description'])
        sk = HR.Skills(LocateStub(0.585, 0.562))
        sk.rim_guard = 'off'
        seen = {}
        sk._grasp = lambda axis, top, geo, arm, lift_cm, log, bottom=None: (                      # noqa: E731
            seen.update(top=top, bottom=bottom) or (True, 'picked', log, 'left'))
        ok, text, log, arm = sk.pick([[0.433, 0.636], [0.49, 0.636], [0.461, 0.657]])
        check('rim guard off: the old pick (rim height, no table point)',
              ok and abs(seen['top'] - 0.588) < 1e-9 and seen['bottom'] is None
              and len(sk.sim.calls[0][1]['points']) == 3, seen)
        # start button check against the machine's light, and the press back-off
        img = os.path.join(TMP, 'light.png')
        arr = np.full((240, 320, 3), 45, np.uint8)
        arr[34:38, 70:76] = (225, 130, 128)                     # the red light at u 0.229, v 0.149
        Image.fromarray(arr).save(img)
        lp = HR.light_pixel(img)
        check('press: the red light is found in the head picture', lp and abs(lp[0] - 0.2288) < 0.005 and lp[2] == 'red', lp)
        for pt, refused_want in (([0.18, 0.153], True), ([0.235, 0.15], True), ([0.101, 0.153], False)):
            stub = PressStub(img)
            ok, text, log, arm = HR.Skills(stub).press(pt)
            names = [c[0] for c in stub.calls]
            if refused_want:
                check(f'press: a point at x {pt[0]} (bar or right of the light) is refused before anything moves',
                      not ok and 'flat bar' in text and names == ['look'], (text, names))
            else:
                check('press: a point on the round start button passes the check; the arm goes to ready, then locate',
                      names[:4] == ['look', 'get_robot_state', 'go_to_pose', 'locate'] and 'flat bar' not in text,
                      (text, names))
        stub = BackOffStub(blocked_after=1)
        log = []
        ok = HR.Skills(stub)._back_off('left', log, 6.0)
        check('press back-off: a blocked step stops it and the setpoint is moved to the measured joints',
              ok is False and [c[0] for c in stub.calls].count('move_grasp_point') == 2
              and [c[0] for c in stub.calls][-1] == 'move_joints'
              and stub.calls[-1][1]['joints_deg'] == {'joint4': -12.0}, stub.calls)
        stub = BackOffStub(blocked_after=99, lags=['stopped_short: grasp point 0.4 cm', 'completed (grasp point within 0.2 cm)',
                                                   'completed (grasp point within 0.1 cm)'])
        ok = HR.Skills(stub)._back_off('left', [], 7.0, lag_cm=3.2)
        check('press back-off: a lag that shrinks as the setpoint comes back is not blocked', ok is True, stub.calls)
        stub = BackOffStub(blocked_after=99, lags=['stopped_short: grasp point 4.5 cm', 'completed (grasp point within 0.2 cm)'])
        ok = HR.Skills(stub)._back_off('left', [], 7.0, lag_cm=3.2)
        check('press back-off: a lag that grows while backing off is blocked', ok is False, stub.calls)
        stub = BackOffStub(blocked_after=99, lags=['completed (grasp point within 2.0 cm)', 'completed (grasp point within 0.3 cm)',
                                                   'completed (grasp point within 0.1 cm)'])
        ok = HR.Skills(stub)._back_off('left', [], 7.0, lag_cm=3.0)
        check('press back-off: a completed step 2 cm behind its setpoint after a press is not blocked', ok is True, stub.calls)
        stub = BackOffStub(blocked_after=99)
        ok = HR.Skills(stub)._back_off('left', [], 4.0)
        check('press back-off: free steps of 3 cm, then the rest', ok is True and
              [c[1].get('dz_cm') for c in stub.calls if c[0] == 'move_grasp_point'] == [3.0, 1.0],
              [c for c in stub.calls])
        check('press: at most 3 presses per call, and the tool text warns about driving into the machine',
              HR.PRESS_MAX == 3 and 'do not drive the arm toward the machine' in HR.SPEC_BY_NAME['skill_press']['description']
              and 'round grey button' in HR.SPEC_BY_NAME['skill_press']['description'])
        # stepwise lowering onto the scale: a hand blocked 7 cm up, then a free path where the scale rises
        for block_z, want, h_max in ((0.6855, 'lagged', 0.08), (None, 'scale rose', 0.015)):
            stub = StepStub(block_z)
            h, why = HR.Skills(stub)._lower_in_steps('right', 0.6115, [])
            relief = [c for c in stub.calls if c[0] == 'move_to'][-1][1]['right']['z']
            check(f'stepwise lowering stops on contact ({want})', want in why and 0 <= h <= h_max
                  and (block_z is None or abs(relief - (block_z + 0.002)) < 1e-6), (h, why, relief))
        # MCP server with harness tools
        rd = os.path.join(TMP, 'mcp')
        os.makedirs(rd)
        p = subprocess.Popen([sys.executable, os.path.join(HERE, 'openarm_sim_mcp.py'), '--sim', url, '--run-dir', rd,
                              '--mode', 'real', '--harness', json.dumps({'skills': 'compiled', 'ledger': 'on'})],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                             env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})

        def rpc(i, method, params=None):
            p.stdin.write(json.dumps({'jsonrpc': '2.0', 'id': i, 'method': method, 'params': params or {}}) + '\n')
            p.stdin.flush()
            return json.loads(p.stdout.readline())
        rpc(1, 'initialize')
        tl = [t['name'] for t in rpc(2, 'tools/list')['result']['tools']]
        check('MCP: the lab 12 tools plus the 9 harness tools', tl[:12] == RS.NAMES and len(tl) == 21, tl)
        rpc(3, 'tools/call', {'name': 'move_to', 'arguments': {'left': {'x': 0.4}}})
        rpc(4, 'tools/call', {'name': 'ledger_read', 'arguments': {}})
        p.stdin.close()
        p.wait(timeout=10)
        rows = [json.loads(line) for line in open(os.path.join(rd, 'tool_calls.jsonl'))]
        check('MCP log carries the timing fields', rows[0]['sim_dt'] == 2.5 and 'checker_s' in rows[0] and rows[1]['inner'] == 0, rows)
        # system prompt
        sp_text = RS.system_prompt('LANG', HR.prompt_extra({'skills': 'compiled', 'ledger': 'on'}))
        check('system prompt: lab text, then harness text, then the language line', sp_text.index('Done means verified')
              < sp_text.index('Harness skills') < sp_text.index('Task ledger') < sp_text.index('LANG'))
    finally:
        srv.shutdown()
        shutil.rmtree(TMP, ignore_errors=True)
    n = sum(ok for _, ok in RESULTS)
    print(f'[R9] HARNESS TESTS {n}/{len(RESULTS)} passed', flush=True)
    sys.exit(0 if n == len(RESULTS) else 1)


if __name__ == '__main__':
    main()
