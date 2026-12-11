"""Video of an R9 LLM pass, stitched from the camera pictures its runs saved. No simulation is needed.

    python make_run_video.py --pass-dir data/regress/llm_pass_p3b --out data/videos/llm_pass_p3b

Writes one clip per layout and one full video (summary card, the 15 clips, end card). A clip starts with a title card
(task, outcome, time, cost, scripted floor on the same layout, cause of failure), then shows every recorded moment in
time order: the head camera large, both palm cameras small, and a caption with the agent's current tool call, what the
model said before it, and the first line of the tool's reply. Pictures are the 320x240 onboard cameras, scaled up.
Moments that only read the robot state are skipped. Durations: see DUR. Captions are Chinese, tool text stays as logged.
"""
import argparse
import json
import os
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 20
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FONT_BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
SC = 2                                   # index of Simplified Chinese in the Noto CJK collections (fc-match)
SIM_DIR = os.path.join(os.environ.get('OAC_DATA_DIR') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'), 'sim')

TASK_CN = {'move': '挪杯子', 'scale': '放到秤上', 'press': '按开始键', 'coffee': '煮咖啡', 'serve': '煮好端到杯垫上'}
MOTION = {'move_to', 'move_grasp_point', 'go_to_pose', 'set_gripper', 'execute_trajectory', 'move_joints', 'hold_all'}
DUR = {'title': 4.0, 'intro': 1.6, 'reply': 2.0, 'motion': 0.35, 'view': 0.6, 'locate': 0.15, 'end': 2.5}
SKIP = {'get_robot_state'}

# Per-pass captions: <pass_dir>/video_captions.json = {"causes": {layout: text}, "end_lines": [text, ...]}.
CAUSE = {}
END_LINES = []
MODEL_CN = {'claude-sonnet-5-5': 'Sonnet 5.5', 'claude-opus-5-5': 'Opus 5.5', 'claude-haiku-5-5': 'Haiku 5.5'}
EFFORT_CN = {'low': '低强度', 'medium': '中等强度', 'high': '高强度'}

PIC = re.compile(r'^(?P<rid>\d{8}_\d{6}_[0-9a-f]{4})_(?P<num>\d{3,4})_(?P<tool>.+?)_'
                 r'(?P<cam>head(?:_agent)?|left_wrist(?:_agent)?|right_wrist(?:_agent)?|locate|agent\d_\w+)\.jpg$')


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size, index=SC)


F_TOP, F_LABEL, F_CAP, F_CAP_EN = font(20, True), font(17), font(21), font(19)
F_T1, F_T2, F_T3 = font(46, True), font(28), font(24)


def wrap(draw, text, fnt, width, max_lines):
    """Greedy wrap by characters (works for Chinese and English), ellipsis on the last line."""
    lines, cur = [], ''
    for ch in text.replace('\n', ' '):
        if draw.textlength(cur + ch, font=fnt) <= width:
            cur += ch
            continue
        lines.append(cur)
        cur = ch.lstrip()
        if len(lines) == max_lines:
            break
    if len(lines) < max_lines and cur:
        lines.append(cur)
    elif len(lines) == max_lines and cur:
        last = lines[-1]
        while last and draw.textlength(last + '…', font=fnt) > width:
            last = last[:-1]
        lines[-1] = last + '…'
    return lines


def index_pictures(run_ids):
    """run id -> {moment key: {'t': first mtime, 'tool': name, 'cams': {cam: path}}}"""
    want, out = set(run_ids), {r: {} for r in run_ids}
    for d in sorted(os.listdir(SIM_DIR)):
        full = os.path.join(SIM_DIR, d)
        if not (d.startswith('images_') and os.path.isdir(full)):
            continue
        for f in os.listdir(full):
            m = PIC.match(f)
            if not m or m['rid'] not in want:
                continue
            p = os.path.join(full, f)
            key = (m['num'], m['tool'])
            mo = out[m['rid']].setdefault(key, {'t': 1e18, 'tool': m['tool'], 'cams': {}})
            mo['t'] = min(mo['t'], os.path.getmtime(p))
            mo['cams'][m['cam']] = p
    return out


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def short_args(args):
    s = json.dumps(args or {}, ensure_ascii=False)
    return s if len(s) <= 70 else s[:67] + '…'


def first_line(text):
    for line in (text or '').splitlines():
        if line.strip():
            return line.strip()
    return ''


def paste(canvas, path, box, label):
    x, y, w, h = box
    if path and os.path.exists(path):
        canvas.paste(Image.open(path).convert('RGB').resize((w, h), Image.BILINEAR), (x, y))
    else:
        ImageDraw.Draw(canvas).rectangle([x, y, x + w, y + h], fill=(45, 45, 45))
    d = ImageDraw.Draw(canvas)
    tw = d.textlength(label, font=F_LABEL)
    d.rectangle([x, y, x + tw + 14, y + 26], fill=(0, 0, 0))
    d.text((x + 7, y + 2), label, font=F_LABEL, fill=(235, 235, 235))


def moment_frame(header, mo, cap1, cap2, ok=None):
    img = Image.new('RGB', (W, H), (24, 24, 28))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 48], fill=(38, 52, 74))
    d.text((16, 11), header[0], font=F_TOP, fill=(255, 255, 255))
    rw = d.textlength(header[1], font=F_TOP)
    d.text((W - 16 - rw, 11), header[1], font=F_TOP, fill=(255, 214, 120))
    cams = mo['cams'] if mo else {}
    main = cams.get('locate') or cams.get('head')
    paste(img, main, (16, 58, 768, 576), '头部相机 · 本次测距的点' if 'locate' in cams else '头部相机（模型看的主画面）')
    paste(img, cams.get('left_wrist'), (840, 58, 384, 288), '左手掌相机')
    paste(img, cams.get('right_wrist'), (840, 354, 384, 288), '右手掌相机')
    y = 644
    for line in wrap(d, cap1, F_CAP, W - 32, 1):
        d.text((16, y), line, font=F_CAP, fill=(235, 235, 235))
        y += 30
    color = (140, 220, 140) if ok else ((255, 150, 140) if ok is False else (200, 200, 210))
    for line in wrap(d, cap2, F_CAP_EN, W - 32, 1):
        d.text((16, y), line, font=F_CAP_EN, fill=color)
    return img


def card(lines):
    """lines: list of (text, font, color); centred block."""
    img = Image.new('RGB', (W, H), (24, 24, 28))
    d = ImageDraw.Draw(img)
    blocks = []
    for text, fnt, color in lines:
        for line in wrap(d, text, fnt, W - 160, 3) or ['']:
            blocks.append((line, fnt, color))
    total = sum(fnt.size + 18 for _, fnt, _ in blocks)
    y = (H - total) // 2
    for line, fnt, color in blocks:
        w = d.textlength(line, font=fnt)
        d.text(((W - w) // 2, y), line, font=fnt, fill=color)
        y += fnt.size + 18
    return img


class Clip:
    def __init__(self, path):
        self.path, self.seconds = path, 0.0
        self.p = subprocess.Popen(
            ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
             '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path], stdin=subprocess.PIPE)

    def add(self, img, seconds):
        n = max(1, round(seconds * FPS))
        raw = img.tobytes()
        for _ in range(n):
            self.p.stdin.write(raw)
        self.seconds += n / FPS

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            sys.exit(f'ffmpeg failed for {self.path}')


def floor_text(rep, layout):
    ent = (rep.get('layouts') or {}).get(layout, {})
    fl = [v for k, v in ent.items() if k != 'llm' and 'heldout_general' in k and isinstance(v, dict)]
    if not fl:
        return '脚本基线：没有数据'
    ok = [v for v in fl if v.get('clean')]
    if ok:
        times = sorted(v['time_s'] for v in ok)
        return f'同一道题，脚本基线（眼睛完美、不用模型）干净成功 {len(ok)}/{len(fl)} 次，用时 {times[len(times) // 2]:.1f} 秒'
    return f'同一道题，脚本基线（眼睛完美、不用模型）也失败了（0/{len(fl)}）'


def build_layout(row, lay, rep, moments, out_path, header_left):
    calls = load(os.path.join(row['run_dir'], 'tool_calls.jsonl'))
    steps = json.load(open(os.path.join(row['run_dir'], 'run.json'))).get('steps', [])
    says = [(s.get('t', 0), (s.get('text') or '').strip()) for s in steps if s.get('kind') == 'say']
    task_cn = TASK_CN.get(row['task'], row['task'])
    split = row.get('split') or {}
    clean = bool(row.get('clean_success'))
    verdict = '结果：干净成功' if clean else ('结果：原始成功（碰动了别的东西）' if row.get('success') else '结果：失败')
    clip = Clip(out_path)
    clip.add(card([
        (f"{row['layout'][:3]} · {task_cn}", F_T1, (255, 255, 255)),
        (f"任务：{lay.get('instruction', '')}", F_T2, (220, 220, 230)),
        (verdict, F_T2, (140, 220, 140) if clean else (255, 150, 140)),
        (f"用时 {split.get('completion_s', 0):.1f} 秒（模型 {split.get('model_s', 0):.1f} + 机器人 {split.get('robot_s', 0):.1f}）"
         f" · 花费 ${row.get('cost_usd', 0):.3f} · 模型回复 {row.get('turns', 0)} 次", F_T3, (200, 200, 210)),
        (floor_text(rep, row['layout']), F_T3, (200, 200, 210)),
        (f"原因：{CAUSE.get(row['layout'], '')}", F_T3, (255, 214, 120)),
    ]), DUR['title'])
    order = sorted(moments.values(), key=lambda m: m['t'])
    last = order[0] if order else None
    for k, c in enumerate(calls, 1):
        t0, t1 = c.get('t', 0), c.get('t', 0) + (c.get('wall_s') or 0) + 0.5
        mine = [m for m in order if t0 - 0.5 <= m['t'] <= t1]
        say = ''
        for ts, text in says:
            if ts <= t0 + 0.05 and text:
                say = text
        header = (header_left, f"{row['layout'][:3]} {task_cn} · 第 {k}/{len(calls)} 次调用")
        call_txt = f"调用 {c.get('name')} {short_args(c.get('args'))}"
        first = mine[0] if mine else last
        clip.add(moment_frame(header, first, f"模型：{say}" if say else '模型：（没有说明）', call_txt), DUR['intro'])
        for m in mine:
            if m['tool'] in SKIP:
                continue
            dur = DUR['motion'] if m['tool'] in MOTION else (DUR['locate'] if m['tool'] == 'locate' else DUR['view'])
            clip.add(moment_frame(header, m, call_txt, f"  内部步骤：{m['tool']}"), dur)
            last = m
        reply = first_line(c.get('text'))
        ok = c.get('ok') is not False and not reply.startswith('NOT DONE')
        clip.add(moment_frame(header, mine[-1] if mine else last, call_txt, f"回复：{reply}", ok), DUR['reply'])
    clip.add(card([(f"{row['layout'][:3]} · {task_cn}", F_T1, (255, 255, 255)),
                   (verdict, F_T2, (140, 220, 140) if clean else (255, 150, 140)),
                   (f"原因：{CAUSE.get(row['layout'], '')}", F_T3, (255, 214, 120))]), DUR['end'])
    clip.close()
    return clip.seconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pass-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='', help='comma-separated layout ids, for a quick test')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'clips'), exist_ok=True)
    rows = load(os.path.join(a.pass_dir, 'results.jsonl'))
    lays = json.load(open(os.path.join(a.pass_dir, 'layouts.json')))
    lays = lays.get('layouts', lays) if isinstance(lays, dict) else lays
    lays = {x['id']: x for x in lays} if isinstance(lays, list) else lays
    rep = json.load(open(os.path.join(a.pass_dir, 'eval_report.json')))
    cap_path = os.path.join(a.pass_dir, 'video_captions.json')
    if os.path.exists(cap_path):
        cap = json.load(open(cap_path))
        CAUSE.update(cap.get('causes') or {})
        END_LINES.extend(cap.get('end_lines') or [])
    if a.only:
        rows = [r for r in rows if r['layout'] in a.only.split(',')]
    pics = index_pictures([r['run_id'] for r in rows])
    cfg = rows[0]
    model_cn = f"{MODEL_CN.get(cfg.get('model'), cfg.get('model'))} {EFFORT_CN.get(cfg.get('effort'), cfg.get('effort') or '')}".strip()
    header_left = f"R9 模型考试 · {cfg['run_id'][4:6]}-{cfg['run_id'][6:8]} · {model_cn} · 没见过的新题 · 仿真"
    clips, total = [], 0.0
    for r in rows:
        path = os.path.join(a.out, 'clips', f"{r['layout']}.mp4")
        sec = build_layout(r, lays.get(r['layout'], {}), rep, pics[r['run_id']], path, header_left)
        clips.append(path)
        total += sec
        print(f"{r['layout']}: {len(pics[r['run_id']])} moments, {sec:.0f} s", flush=True)
    clean = sum(1 for r in rows if r.get('clean_success'))
    floors = [f"{v.get('clean')}/{v.get('runs')}" for k, v in sorted((rep.get('folders') or {}).items())
              if 'heldout_general' in k]
    cost = sum(r.get('cost_usd') or 0 for r in rows)
    model = sum((r.get('split') or {}).get('model_s', 0) for r in rows)
    robot = sum((r.get('split') or {}).get('robot_s', 0) for r in rows)
    intro = Clip(os.path.join(a.out, 'clips', '_intro.mp4'))
    intro.add(card([
        ('R9 · 让模型做 15 道没见过的新题', F_T1, (255, 255, 255)),
        ('仿真里的真机模式：模型只能看相机画面、用测距工具量位置，物体位置拿不到真值', F_T3, (220, 220, 230)),
        (f"Claude {model_cn} + 通用技能（抓、放、按都靠当场测量）· 定位误差 {cfg.get('locate_error_cm', 0):g} cm", F_T3, (220, 220, 230)),
        ('每道题：先看结果卡片，再按时间顺序看相机画面。大图是头部相机，右边两个小图是两只手掌里的相机', F_T3, (200, 200, 210)),
        ('画面是机载相机的 320×240 小图放大，所以比较模糊', F_T3, (160, 160, 170)),
    ]), 6.0)
    intro.close()
    end = Clip(os.path.join(a.out, 'clips', '_end.mp4'))
    end.add(card([
        (f'干净成功 {clean}/{len(rows)}', F_T1, (255, 255, 255)),
        (f"同一批题，脚本基线（眼睛完美、不用模型）两遍分别做成 {' 和 '.join(floors)}", F_T2, (220, 220, 230)),
        (f'一共花费 ${cost:.2f} · 模型思考 {model:.0f} 秒 · 机器人动作 {robot:.0f} 秒', F_T3, (200, 200, 210)),
    ] + [(line, F_T3, (255, 214, 120)) for line in END_LINES] + [
    ]), 7.0)
    end.close()
    if a.only:
        print(f'test clips only, {total:.0f} s')
        return
    lst = os.path.join(a.out, 'clips', '_list.txt')
    with open(lst, 'w') as f:
        for p in [intro.path] + clips + [end.path]:
            f.write(f"file '{os.path.abspath(p)}'\n")
    full = os.path.join(a.out, f"{os.path.basename(os.path.normpath(a.pass_dir))}_full.mp4")
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy',
                    '-movflags', '+faststart', full], check=True)
    print(f'full video {full}: {total + 13:.0f} s')


if __name__ == '__main__':
    main()
