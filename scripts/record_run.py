#!/usr/bin/env python3
"""Records one agent run on the page as a sped-up video, plus three stills (simulation). Runs in the web environment.

Needs the demo running (start.sh) and a headless Chrome with remote debugging on --cdp-port, for example
    google-chrome --headless=new --no-first-run --user-data-dir=<tmp dir> --remote-debugging-port=9333 \
        --use-angle=swiftshader --enable-unsafe-swiftshader about:blank

    python record_run.py --out-dir ../DOCS/english --instruction "Make a coffee in the red mug and serve it on the coaster."

It opens the page in English, types the instruction, picks the model and effort, presses Run like a person would and
takes a screenshot every --interval seconds until the run has ended. The frames become an H.264 video (yuv420p,
faststart) sped up so that it lasts about --target-s seconds, with the speed written in a corner. Then it saves
three stills: the whole page after the run, the left half (3D view and the three cameras) and one tool step close up.
--dry-s N only records N seconds without starting a run (to test the video pipeline, spends nothing).
The script refuses to start a run when the page's backend is not --backend, so it never spends on an API key by
surprise.
"""
import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request

import websockets
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument('--page', default='http://127.0.0.1:8780/?lang=en&maxfps=10')
ap.add_argument('--cdp-port', type=int, default=9333)
ap.add_argument('--out-dir', required=True)
ap.add_argument('--frames-dir', default=os.path.join(tempfile.gettempdir(), 'r9_record_frames'))
ap.add_argument('--instruction', default='Make a coffee in the red mug and serve it on the coaster.')
ap.add_argument('--model', default='claude-haiku-5-5')
ap.add_argument('--effort', default='low')
ap.add_argument('--backend', default='claude_code', help='the run starts only if the page uses this backend')
ap.add_argument('--interval', type=float, default=0.25, help='seconds between screenshots')
ap.add_argument('--target-s', type=float, default=40.0, help='length of the video')
ap.add_argument('--max-run-s', type=float, default=1200.0)
ap.add_argument('--dry-s', type=float, default=0.0)
ap.add_argument('--width', type=int, default=1600)
ap.add_argument('--height', type=int, default=1000)
ap.add_argument('--prefix', default='r9_en')
a = ap.parse_args()
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


class Page:
    def __init__(self, ws):
        self.ws, self.n, self.lock = ws, 0, asyncio.Lock()

    async def call(self, method, **params):
        async with self.lock:                  # one request at a time on the socket
            self.n += 1
            mid = self.n
            await self.ws.send(json.dumps({'id': mid, 'method': method, 'params': params}))
            while True:
                msg = json.loads(await self.ws.recv())
                if msg.get('id') == mid:
                    if 'error' in msg:
                        raise RuntimeError(f'{method}: {msg["error"]}')
                    return msg.get('result', {})

    async def js(self, expr):
        r = await self.call('Runtime.evaluate', expression=expr, returnByValue=True, awaitPromise=True)
        return r.get('result', {}).get('value')

    async def shot(self, path, clip=None, fmt='png', quality=None):
        params = {'format': fmt}
        if quality:
            params['quality'] = quality
        if clip:
            params['clip'] = clip
            params['captureBeyondViewport'] = True
        d = await self.call('Page.captureScreenshot', **params)
        with open(path, 'wb') as f:
            f.write(base64.b64decode(d['data']))
        return path


def get_json(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


async def record(page, stop, frames):
    """Screenshot every a.interval seconds until stop is set. frames: list of (t, path)."""
    k = 0
    t_next = time.time()
    while not stop.is_set():
        path = os.path.join(a.frames_dir, f'f{k:05d}.jpg')
        t = time.time()
        try:
            await page.shot(path, fmt='jpeg', quality=82)
            frames.append((t, path))
            k += 1
        except Exception as e:             # a missed frame is not fatal
            print('frame skipped:', e, flush=True)
        t_next += a.interval
        await asyncio.sleep(max(0.0, t_next - time.time()))


def make_video(frames, out_path, t_run):
    """Frames -> H.264 mp4 sped up to about a.target_s seconds, speed written bottom right."""
    span = frames[-1][0] - frames[0][0]
    speed = max(1, round(span / a.target_s))
    while span / speed > 45 and speed < 100:
        speed += 1
    while span / speed < 30 and speed > 1:
        speed -= 1
    label = f'{speed}x speed' if speed > 1 else 'real time'
    font = ImageFont.truetype(FONT, 22)
    cap_dir = a.frames_dir + '_cap'
    os.makedirs(cap_dir, exist_ok=True)
    lines = []
    for i, (t, p) in enumerate(frames):
        im = Image.open(p).convert('RGB')
        d = ImageDraw.Draw(im, 'RGBA')
        w = d.textlength(label, font=font)
        x1, y1 = im.width - 16, im.height - 16
        d.rounded_rectangle([x1 - w - 24, y1 - 38, x1, y1], radius=8, fill=(20, 24, 33, 200))
        d.text((x1 - w - 12, y1 - 33), label, font=font, fill=(255, 255, 255, 255))
        q = os.path.join(cap_dir, f'c{i:05d}.jpg')
        im.save(q, quality=90)
        dur = ((frames[i + 1][0] - t) if i + 1 < len(frames) else a.interval) / speed
        lines += [f"file '{q}'", f'duration {dur:.4f}']
    lines.append(f"file '{q}'")               # the concat demuxer needs the last file twice
    lst = os.path.join(cap_dir, 'list.txt')
    with open(lst, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    for crf in (24, 27, 30, 33):
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst,
                        '-vf', 'fps=30,format=yuv420p', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(crf),
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', out_path], check=True)
        if os.path.getsize(out_path) <= 15 * 1024 * 1024:
            break
    probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration:stream=codec_name,pix_fmt,width,height',
                            '-of', 'json', out_path], capture_output=True, text=True).stdout
    shutil.rmtree(cap_dir, ignore_errors=True)
    return {'speed': speed, 'caption': label, 'frames': len(frames), 'recorded_s': round(span, 1),
            'run_s': round(t_run, 1) if t_run else None, 'crf': crf, 'bytes': os.path.getsize(out_path),
            'probe': json.loads(probe or '{}')}


async def main():
    os.makedirs(a.out_dir, exist_ok=True)
    shutil.rmtree(a.frames_dir, ignore_errors=True)
    os.makedirs(a.frames_dir)
    tabs = get_json(f'http://127.0.0.1:{a.cdp_port}/json')
    ws_url = next(t['webSocketDebuggerUrl'] for t in tabs if t.get('type') == 'page')
    out = {'page': a.page, 'instruction': a.instruction, 'model': a.model, 'effort': a.effort}
    base = a.page.split('?')[0].rstrip('/')
    async with websockets.connect(ws_url, max_size=200_000_000) as ws:
        page = Page(ws)
        await page.call('Emulation.setDeviceMetricsOverride', width=a.width, height=a.height, deviceScaleFactor=1,
                        mobile=False)
        await page.call('Page.navigate', url=a.page)
        t0 = time.time()
        while time.time() - t0 < 180:
            await asyncio.sleep(1)
            if await page.js("!!(window.view3d && window.view3d.ready) && window.R9I18N && "
                             "['cam_head','cam_left_wrist','cam_right_wrist'].every(i => document.getElementById(i).naturalWidth > 0)"):
                break
        out['lang'] = await page.js('window.R9I18N.lang')
        out['backend_on_page'] = await page.js('SETTINGS && SETTINGS.backend')
        await page.js(f"""(() => {{ const i = document.getElementById('instr'); i.value = {json.dumps(a.instruction)};
            const m = document.getElementById('model'); m.value = {json.dumps(a.model)}; m.dispatchEvent(new Event('change'));
            const e = document.getElementById('effort'); e.value = {json.dumps(a.effort)}; e.dispatchEvent(new Event('change')); }})()""")
        await asyncio.sleep(1.0)
        frames, stop = [], asyncio.Event()
        rec = asyncio.create_task(record(page, stop, frames))
        t_run = None
        if a.dry_s > 0:
            await asyncio.sleep(a.dry_s)
        else:
            if out['backend_on_page'] != a.backend:
                stop.set()
                await rec
                raise SystemExit(f"[R9] the page's backend is {out['backend_on_page']!r}, not {a.backend!r}. No run started.")
            await asyncio.sleep(2.0)                          # a moment of the idle page with the instruction typed
            t_click = time.time()
            await page.js("document.getElementById('runBtn').click()")
            rid = None
            while rid is None and time.time() - t_click < 30:
                await asyncio.sleep(0.5)
                rid = await page.js('current')
            out['run_id'] = rid
            meta = {}
            while time.time() - t_click < a.max_run_s:
                await asyncio.sleep(2.0)
                meta = (await asyncio.to_thread(get_json, f'{base}/api/run/{rid}'))['meta']
                if meta.get('status') != 'running':
                    break
            t_run = time.time() - t_click
            out['meta'] = {k: meta.get(k) for k in ('status', 'duration_s', 'num_turns', 'tokens', 'cost_usd', 'model',
                                                    'effort', 'backend', 'lang', 'result_subtype', 'claude_error')}
            await asyncio.sleep(5.0)                          # the final state for a few seconds
        stop.set()
        await rec
        # stills, after the run
        out['still_page'] = await page.shot(os.path.join(a.out_dir, f'{a.prefix}_page_after_run.png'))
        box = await page.js("""(() => { const a = document.getElementById('viewWrap').getBoundingClientRect(),
            b = document.querySelector('#leftPanel .liveinfo').getBoundingClientRect();
            return {x: a.left - 8, y: a.top - 8 + scrollY, width: a.width + 16, height: b.bottom - a.top + 16}; })()""")
        out['still_left'] = await page.shot(os.path.join(a.out_dir, f'{a.prefix}_left_half.png'), clip={**box, 'scale': 2})
        card = await page.js("""(() => {
            const cards = [...document.querySelectorAll('#timeline .card.tool.ok')].filter(c => c.querySelector('.thumbs img'));
            const pick = cards.find(c => c.querySelector('code').textContent === 'place') || cards.find(c => c.querySelector('code').textContent === 'pick') || cards[0];
            if (!pick) return null;
            const d = pick.querySelector('details'); if (d) d.open = true;
            pick.scrollIntoView({block: 'center'});
            return pick.id; })()""")
        if card:
            await asyncio.sleep(1.0)
            cbox = await page.js(f"""(() => {{ const r = document.getElementById('{card}').getBoundingClientRect();
                return {{x: r.left - 6, y: r.top - 6 + scrollY, width: r.width + 12, height: r.height + 12}}; }})()""")
            out['still_card'] = await page.shot(os.path.join(a.out_dir, f'{a.prefix}_step_card.png'), clip={**cbox, 'scale': 2})
            out['still_card_step'] = card
        await page.call('Page.navigate', url='about:blank')
    if len(frames) > 2:
        vid = os.path.join(a.out_dir, f'{a.prefix}_run.mp4' if not a.dry_s else f'{a.prefix}_dry.mp4')
        out['video'] = vid
        out['video_info'] = make_video(frames, vid, t_run)
    with open(os.path.join(a.out_dir, f'{a.prefix}_record.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('[R9] RECORD ' + json.dumps(out, ensure_ascii=False))


asyncio.run(main())
