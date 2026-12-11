#!/usr/bin/env python3
"""Isaac process of the agent coffee demo. Keeps the coffee world alive and serves it on 127.0.0.1 (simulation only).

    OMNI_KIT_ACCEPT_EULA=YES <Isaac Lab python> sim_server.py --headless --port 8771
    (scripts/start.sh wraps it in a GPU lock, scripts/lowprio.sh and a hard timeout)

HTTP (local only, keep-alive):
    POST /tool    {"name", "args", "tag", "mode"} -> {"ok", "text", "pictures": {cam: path}, "inline": [paths]}
                  real mode adds "content" (the model's view in the lab's order) and "truth" (hidden from the model).
                  A call whose "mode" (default "sim") differs from the world's mode is refused.
    POST /mode    {"mode": "sim" | "real", "locate_error_cm", "seed", "reset"} switch the tool set and physics
                  (real_bridge.py), the scene goes back to its start unless reset is false
    POST /dev/set_pose  {"name", "x", "y", "yaw_deg"} development only (reference_real.py), never a tool
    POST /reset   scene back to its start
    GET  /live/<cam>.jpg  latest frame of head, left_wrist or right_wrist (320x240, 10 per simulated second),
                  header X-Seq counts the frames. overview too when started with --overview 1
    GET  /live.jpg  the scene camera's latest frame, or the head camera's when there is no scene camera
    GET  /poses   latest pose message: world poses of every robot link, prop link and loose prop (30 per simulated
                  second, header X-Seq), plus the coffee markers. Order and names come from /scene
    GET  /scene   body names in pose order, table boxes, coaster, camera poses and fields of view (once per page)
    GET  /state   JSON snapshot (simulated time, tool running, coffee state, objects, hands)
    GET  /health
The world runs on in real time between tool calls, so brewing continues while the agent thinks.
--overview 0 (default) creates no scene camera at all. --overview 1 adds the 960x600 scene camera (about 1 GB more
VRAM) for exports and videos.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import paths

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description='coffee world server for the agent demo')
parser.add_argument('--port', type=int, default=8771)
parser.add_argument('--data-dir', default=os.path.join(paths.DATA, 'sim'))
parser.add_argument('--speed', type=float, default=1.0, help='simulated seconds per wall second, at most')
parser.add_argument('--idle-exit-s', type=float, default=3600.0, help='end after this long without any request')
parser.add_argument('--overview', type=int, default=0, choices=(0, 1),
                    help='1 adds the 960x600 scene camera (exports, videos), 0 renders only the onboard cameras')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
simulation_app = AppLauncher(args).app

import coffee_world as W  # noqa: E402
import tools as T  # noqa: E402

JOBS = queue.Queue()
CTX = {'world': None, 'busy': '', 'stop': False, 'last_request': time.time(), 'calls': 0, 'scene': None}


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'          # keep-alive: the web page polls poses and frames many times a second
    disable_nagle_algorithm = True         # headers and body are two writes: without TCP_NODELAY each reply waits
                                           # about 45 ms for the client's delayed ACK (measured 2026-12-04)

    def _send(self, code, body, ctype='application/json', seq=None):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        if seq is not None:
            self.send_header('X-Seq', str(seq))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        w = CTX['world']
        path = self.path.split('?')[0]
        if path.startswith('/live/') and path.endswith('.jpg'):
            cam = path[len('/live/'):-len('.jpg')]
            jpg = w.live_jpegs.get(cam) if w is not None else None
            if jpg is None:
                return self._send(404 if w is not None and cam not in w.cams else 503, {'error': f'no frame of {cam}'})
            return self._send(200, jpg, 'image/jpeg', seq=w.live_seq.get(cam, 0))
        if path == '/live.jpg':
            jpg = (w.live_jpegs.get('overview') or w.live_jpegs.get('head')) if w is not None else None
            if jpg is None:
                return self._send(503, {'error': 'no frame yet'})
            return self._send(200, jpg, 'image/jpeg')
        if path == '/poses':
            if w is None or w.pose_json is None:
                return self._send(503, {'error': 'no poses yet'})
            return self._send(200, w.pose_json, seq=w.pose_seq)
        if path == '/scene':
            if CTX['scene'] is None:
                return self._send(503, {'error': 'not ready'})
            return self._send(200, CTX['scene'])
        if self.path.startswith('/state'):
            st = dict(w.snapshot_state) if w is not None else {}
            st.update(ready=w is not None, busy=CTX['busy'], calls=CTX['calls'])
            if w is not None:
                st.update(w.mode_info())
            return self._send(200, st)
        if self.path.startswith('/health'):
            return self._send(200, {'ok': True, 'ready': w is not None})
        return self._send(404, {'error': 'not found'})

    def do_POST(self):
        CTX['last_request'] = time.time()
        try:
            n = int(self.headers.get('Content-Length', 0))
            body = json.loads(self.rfile.read(n) or b'{}')
        except Exception as e:
            return self._send(400, {'error': f'bad request: {e}'})
        if self.path == '/tool':
            job = {'kind': 'tool', 'name': body.get('name'), 'args': body.get('args') or {}, 'tag': body.get('tag'),
                   'mode': body.get('mode') or 'sim', 'done': threading.Event()}
        elif self.path == '/mode':
            job = {'kind': 'mode', 'body': body, 'done': threading.Event()}
        elif self.path == '/dev/set_pose':
            job = {'kind': 'dev_set_pose', 'body': body, 'done': threading.Event()}
        elif self.path == '/dev/move_machine':
            job = {'kind': 'dev_move_machine', 'body': body, 'done': threading.Event()}
        elif self.path == '/dev/set_coaster':
            job = {'kind': 'dev_set_coaster', 'body': body, 'done': threading.Event()}
        elif self.path == '/dev/probe':
            job = {'kind': 'dev_probe', 'body': body, 'done': threading.Event()}
        elif self.path == '/dev/view':
            job = {'kind': 'dev_view', 'body': body, 'done': threading.Event()}
        elif self.path == '/dev/finger_test':
            job = {'kind': 'dev_finger_test', 'body': body, 'done': threading.Event()}
        elif self.path == '/truth':              # privileged ground truth for the harness runner, never for the agent
            job = {'kind': 'truth', 'done': threading.Event()}
        elif self.path == '/reset':
            job = {'kind': 'reset', 'done': threading.Event()}
        elif self.path == '/reload':      # development: reload coffee_world and tools without a restart
            job = {'kind': 'reload', 'done': threading.Event()}
        elif self.path == '/shutdown':
            CTX['stop'] = True
            return self._send(200, {'ok': True})
        else:
            return self._send(404, {'error': 'not found'})
        JOBS.put(job)
        if not job['done'].wait(timeout=900):
            return self._send(504, {'ok': False, 'text': 'NOT AVAILABLE: the simulation did not answer in 900 s'})
        return self._send(200, job['result'])

    def log_message(self, fmt, *a):
        pass


def main():
    os.makedirs(args.data_dir, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    world = W.CoffeeWorld(args, os.path.join(args.data_dir, f'images_{stamp}'), speed=args.speed,
                          overview=bool(args.overview))
    box = T.ToolBox(world)
    real_box = None
    CTX['scene'] = world.scene_info()
    CTX['world'] = world
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'[R9] SIM READY http://127.0.0.1:{args.port} images {world.image_dir} cameras {",".join(world.cams)}',
          flush=True)
    while simulation_app.is_running() and not CTX['stop']:
        try:
            job = JOBS.get_nowait()
        except queue.Empty:
            job = None
        if job is None:
            try:
                world.idle(0.05)
            except Exception:                 # e.g. a hand jammed into the machine made PhysX return NaN poses
                traceback.print_exc()
                world.recover()
                print(f'[R9] physics failed while idle, scene reset (failure {world.physics_failures})', flush=True)
            if time.time() - CTX['last_request'] > args.idle_exit_s:
                print(f'[R9] no request for {args.idle_exit_s:.0f} s, ending', flush=True)
                break
            continue
        t0 = time.time()
        try:
            if job['kind'] == 'reload':
                CTX['busy'] = 'reload'
                import importlib
                importlib.reload(W)
                importlib.reload(T)
                world.__class__ = W.CoffeeWorld
                box = T.ToolBox(world)
                import real_bridge as RB
                import real_specs as RS
                import real_tools as RT
                for mod in (RS, RB, RT):
                    importlib.reload(mod)
                if world.real is not None:
                    world.real.__class__ = RB.RealBridge
                    real_box = RT.RealToolBox(world, world.real)
                world._machine_geometry()
                world.relayout()
                job['result'] = {'ok': True, 'text': 'reloaded coffee_world, tools and the real-mode modules',
                                 'pictures': {}, 'inline': []}
                print('[R9] reloaded', flush=True)
            elif job['kind'] == 'mode':
                b = job['body']
                CTX['busy'] = 'mode'
                info = world.set_mode(b.get('mode', 'sim'), seed=b.get('seed'),
                                      locate_error_cm=float(b.get('locate_error_cm', 2.0)), reset=b.get('reset', True),
                                      grip_tau_max=b.get('grip_tau_max'))
                if world.mode == 'real':
                    import real_tools as RT
                    if real_box is None or real_box.b is not world.real:
                        real_box = RT.RealToolBox(world, world.real)
                CTX['mode'] = info
                world.snapshot_state = {**world.state_dict(), 'timing': getattr(world, 'timing_last', None)}
                job['result'] = {'ok': True, **info}
                print(f'[R9] mode {json.dumps(info)}', flush=True)
            elif job['kind'] == 'dev_set_pose':
                b = job['body']
                CTX['busy'] = 'dev'
                bottom = world.dev_set_pose(b['name'], b['x'], b['y'], b.get('yaw_deg', 0.0))
                job['result'] = {'ok': True, 'bottom_m': bottom}
            elif job['kind'] == 'dev_move_machine':
                b = job['body']
                CTX['busy'] = 'dev'
                job['result'] = {'ok': True, **world.dev_move_machine(b.get('dx', 0.0), b.get('dy', 0.0), b.get('dyaw_deg', 0.0))}
            elif job['kind'] == 'dev_set_coaster':
                b = job['body']
                CTX['busy'] = 'dev'
                job['result'] = {'ok': True, 'coaster_xy': world.dev_set_coaster(b['x'], b['y'])}
            elif job['kind'] == 'dev_probe':
                CTX['busy'] = 'dev'
                job['result'] = {'ok': True, 'probe': world.dev_probe(job['body'].get('steps', 0),
                                                                      job['body'].get('mug_force'))}
            elif job['kind'] == 'dev_finger_test':
                CTX['busy'] = 'dev'
                b = job['body']
                job['result'] = {'ok': True, 'probe': world.dev_finger_test(b['side'], b['openings'], b.get('steps', 120),
                                                                            b.get('mug_force'), b.get('gains'))}
            elif job['kind'] == 'truth':
                job['result'] = {'ok': True, 'truth': world.harness_truth()}
            elif job['kind'] == 'dev_view':
                CTX['busy'] = 'dev'
                b = job['body']
                job['result'] = {'ok': True, 'path': world.dev_view(b['eye'], b['target'], b.get('tag', 'devview'))}
            elif job['kind'] == 'reset':
                CTX['busy'] = 'reset'
                world.reset()
                pics = world.snapshot(f'reset{int(t0)}')
                job['result'] = {'ok': True, 'text': 'scene reset', 'pictures': {c: p[0] for c, p in pics.items()},
                                 'inline': [], 'mode': world.mode}
            elif job['mode'] != world.mode:
                job['result'] = {'ok': False, 'pictures': {}, 'inline': [],
                                 'text': f"NOT AVAILABLE: the simulation runs in the {world.mode} mode, this call is "
                                         f"for the {job['mode']} mode. Switch the mode on the page first."}
            else:
                CTX['busy'] = job['name']
                world.current_tool = job['name']
                CTX['calls'] += 1
                sim_t0 = world.sim_time
                if world.mode == 'real':
                    job['result'] = real_box.call(job['name'], job['args'], job['tag'])
                else:
                    job['result'] = box.call(job['name'], job['args'], job['tag'])
                job['result']['wall_s'] = round(time.time() - t0, 2)
                job['result']['sim_time_s'] = round(world.sim_time, 2)
                job['result']['sim_t_start'] = round(sim_t0, 4)       # simulated time the call took: motion time
                job['result']['sim_t_end'] = round(world.sim_time, 4)
                job['result']['mode'] = world.mode
                print(f"[R9] tool[{world.mode}] {job['name']} {json.dumps(job['args'])} ok={job['result']['ok']} "
                      f"{job['result']['wall_s']} s", flush=True)
        except Exception as e:
            traceback.print_exc()
            job['result'] = {'ok': False, 'text': f'ERROR: {type(e).__name__}: {e}', 'pictures': {}, 'inline': []}
        finally:
            CTX['busy'] = ''
            world.current_tool = ''
            job['done'].set()
    server.shutdown()


if __name__ == '__main__':
    rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        print('[R9] sim server ends', flush=True)
        sys.stdout.flush()
        os._exit(rc)       # a normal Kit exit can hang and keep the GPU lock
