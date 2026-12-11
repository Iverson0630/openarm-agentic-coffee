#!/usr/bin/env python3
"""Checks the live 3D page in headless Chrome (no language model involved). Runs in the web environment.

Needs the demo running (start.sh) and a headless Chrome with remote debugging on --cdp-port, for example
    google-chrome --headless=new --no-first-run --user-data-dir=<tmp dir> --remote-debugging-port=9333 \
        --use-angle=swiftshader --enable-unsafe-swiftshader about:blank
(software WebGL, so the check does not take memory on the GPU that Isaac uses).

    python check_live_view.py --out-dir ../DOCS [--prefix check]

Waits until the 3D view has loaded its meshes and the three camera feeds show frames, measures the pose and frame
rates the page receives, saves a screenshot in the default view and one in the head-camera view, then draws the 3D
scene from the head camera's pose and field of view at 320x240 and puts it next to the head camera's own frame of the
same moment (and a 50/50 blend). If the 3D view tracks the simulation, the arm and the props line up in the blend.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import time
import urllib.request

import websockets
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument('--page', default='http://127.0.0.1:8780/')
ap.add_argument('--sim', default='http://127.0.0.1:8771')
ap.add_argument('--cdp-port', type=int, default=9333)
ap.add_argument('--out-dir', required=True)
ap.add_argument('--prefix', default='check')
ap.add_argument('--width', type=int, default=1600)
ap.add_argument('--height', type=int, default=1240)
ap.add_argument('--rate-s', type=float, default=10.0, help='seconds over which the rates are averaged')
ap.add_argument('--rates-only', action='store_true', help='only measure the rates (for example during a motion)')
a = ap.parse_args()


async def main():
    tabs = json.load(urllib.request.urlopen(f'http://127.0.0.1:{a.cdp_port}/json'))
    ws_url = next(t['webSocketDebuggerUrl'] for t in tabs if t.get('type') == 'page')
    out = {}
    async with websockets.connect(ws_url, max_size=100_000_000) as ws:
        n = [0]

        async def call(method, **params):
            n[0] += 1
            mid = n[0]
            await ws.send(json.dumps({'id': mid, 'method': method, 'params': params}))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get('id') == mid:
                    if 'error' in msg:
                        raise RuntimeError(msg['error'])
                    return msg.get('result', {})

        async def js(expr):
            r = await call('Runtime.evaluate', expression=expr, returnByValue=True, awaitPromise=True)
            return r.get('result', {}).get('value')

        async def shot(name):
            path = os.path.join(a.out_dir, name)
            d = await call('Page.captureScreenshot', format='png')
            with open(path, 'wb') as f:
                f.write(base64.b64decode(d['data']))
            return path

        await call('Emulation.setDeviceMetricsOverride', width=a.width, height=a.height, deviceScaleFactor=1, mobile=False)
        await call('Page.navigate', url=a.page)
        t0 = time.time()
        await asyncio.sleep(2)
        out['webgl'] = await js("""(() => { const g = document.createElement('canvas').getContext('webgl2');
            if (!g) return null; const e = g.getExtension('WEBGL_debug_renderer_info');
            return e ? g.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'webgl2'; })()""")
        ready = False
        while time.time() - t0 < 180:
            ready = await js("""!!(window.view3d && window.view3d.ready) &&
                ['cam_head','cam_left_wrist','cam_right_wrist'].every(i => document.getElementById(i).naturalWidth > 0)""")
            if ready:
                break
            await asyncio.sleep(1)
        out['page_ready_s'] = round(time.time() - t0, 1)
        out['page_ready'] = bool(ready)
        out['view_message'] = await js("document.querySelector('.viewMsg').textContent")
        # rates over a.rate_s seconds, counted by the page itself
        c0 = await js("JSON.stringify({t: performance.now(), s: window.liveStats.total})")
        await asyncio.sleep(a.rate_s)
        c1 = await js("JSON.stringify({t: performance.now(), s: window.liveStats.total})")
        c0, c1 = json.loads(c0), json.loads(c1)
        dt = (c1['t'] - c0['t']) / 1000
        out['rates'] = {'seconds': round(dt, 1), 'poses_per_s': round((c1['s']['poses'] - c0['s']['poses']) / dt, 1),
                        'frames_per_s': [round((f1 - f0) / dt, 1) for f0, f1 in zip(c0['s']['frames'], c1['s']['frames'])]}
        out['bodies'] = await js("window.view3d.bodies.length")
        if a.rates_only:
            print('[R9] LIVE VIEW RATES ' + json.dumps(out, ensure_ascii=False))
            return
        out['screenshot'] = await shot(f'{a.prefix}_page.png')
        await js("window.view3d.setView('head')")
        await asyncio.sleep(1.5)
        out['screenshot_head_view'] = await shot(f'{a.prefix}_page_head_view.png')
        out['head_view_state'] = await js("[window.view3d.mode, window.view3d.camera.fov, "
                                          "window.view3d.headCam ? window.view3d.headCam.userData.helper.visible : null]")
        await js("window.view3d.setView('overview')")
        # 3D scene from the head camera, and the head camera's frame of the same moment
        url = await js("window.view3d.renderHeadView(320, 240)")
        cam = urllib.request.urlopen(a.sim + '/live/head.jpg', timeout=5).read()
        render = Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))).convert('RGB')
        frame = Image.open(io.BytesIO(cam)).convert('RGB').resize(render.size)
        blend = Image.blend(frame, render, 0.5)
        W, H = render.size
        pad, top = 8, 22
        sheet = Image.new('RGB', (3 * W + 4 * pad, H + top + pad), 'white')
        d = ImageDraw.Draw(sheet)
        for i, (im, label) in enumerate([(render, '3D view (head camera pose)'), (frame, 'head camera (Isaac render)'),
                                         (blend, '50/50 blend')]):
            x = pad + i * (W + pad)
            sheet.paste(im, (x, top))
            d.text((x, 5), label, fill=(30, 30, 30))
        sheet = sheet.resize((sheet.width * 2, sheet.height * 2), Image.LANCZOS)
        out['overlay'] = os.path.join(a.out_dir, f'{a.prefix}_3d_vs_head.png')
        sheet.save(out['overlay'])
    print('[R9] LIVE VIEW CHECK ' + json.dumps(out, ensure_ascii=False))


asyncio.run(main())
