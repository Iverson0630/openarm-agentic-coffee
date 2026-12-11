#!/usr/bin/env python3
"""Web page of the agent coffee demo (simulation only). aiohttp, runs in the web environment (requirements-web.txt).

    python src/web_app.py --port 8780 --sim http://127.0.0.1:8771

The page sends an instruction. Two backends (page panel "API 设置"):
  * Claude Code (default): the local Claude Code CLI headless (no API key needed) with only the simulated robot's
    MCP tools (openarm_sim_mcp.py). Its stream-json output is turned into steps.
  * Anthropic API: api_backend.py runs the agent loop with the official SDK and an API key, same 13 tools, same steps.
Steps go to the page as server-sent events: the agent's sentences, every tool call with its arguments, the reply and
the camera pictures taken after it, and at the end time, turns, tokens and cost. One WebSocket (/api/live/ws) carries
the live view: the world poses of every body about 30 times a second (the page's three.js view places the exported
meshes with them) and the frames of the three onboard cameras about 10 times a second each. A finished run can be exported as
one self-contained HTML file. Runs are kept in data/runs/. The API key never reaches the browser, the
logs or the run records (api_backend.py).
"""
import argparse
import asyncio
import base64
import html
import json
import os
import re
import time
import uuid

from aiohttp import ClientSession, ClientTimeout, web

import api_backend as AB
import harness_real as HR
import paths
import real_specs

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = paths.DATA
PY_OAWM = paths.WEB_PYTHON
MODELS = [('claude-sonnet-5-5', 'Sonnet 5.5（默认）'), ('claude-haiku-5-5', 'Haiku 5.5（最快最便宜）'),
          ('claude-opus-5-5', 'Opus 5.5（最强，最慢）')]
EFFORTS = [('low', '快速 low'), ('medium', '中等 medium'), ('high', '深思 high')]
MODELS_EN = [('claude-sonnet-5-5', 'Sonnet 5.5 (default)'), ('claude-haiku-5-5', 'Haiku 5.5 (fastest, cheapest)'),
             ('claude-opus-5-5', 'Opus 5.5 (strongest, slowest)')]
EFFORTS_EN = [('low', 'low (fast)'), ('medium', 'medium'), ('high', 'high (deep)')]
LANG_LINE = {   # one line after agent_prompt.md, so that the agent writes in the page's language (both backends)
    'en': 'The page the person watches is in English, so write every sentence and the final summary in English.',
    'zh': 'The page the person watches is in Chinese, so write every sentence and the final summary in Chinese '
          '(简体中文).'}


def page_lang(value):
    return 'en' if value == 'en' else 'zh'


def L(lang, zh, en):
    return en if lang == 'en' else zh


def system_prompt(lang, mode='sim', harness=None):
    """sim mode: agent_prompt.md. real mode: agent_prompt_real.md, then the lab's INSTRUCTIONS and SYSTEM_EXTRA
    verbatim (real_specs.system_prompt), then the text of the harness tools that are switched on, the same text for
    both backends. The page's language line comes last."""
    if mode == 'real':
        return real_specs.system_prompt(LANG_LINE[page_lang(lang)], HR.prompt_extra(harness or {}),
                                         general=HR.normalize(harness or {})['skills'] in HR.GENERAL_MODES)
    return open(os.path.join(HERE, 'agent_prompt.md')).read().rstrip() + '\n\n' + LANG_LINE[page_lang(lang)] + '\n'


MODES = [('sim', '仿真模式（默认）'), ('real', '真机模式')]
MODES_EN = [('sim', 'Simulation mode (default)'), ('real', 'Real-robot mode')]
PIC_RE = re.compile(r'\[page pictures\] (\{.*\})\s*$', re.S)

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, default=8780)
ap.add_argument('--host', default='127.0.0.1')
ap.add_argument('--sim', default='http://127.0.0.1:8771')
ap.add_argument('--claude', default='claude')
ap.add_argument('--max-budget-usd', type=float, default=2.0, help='per run, passed to claude')
A = ap.parse_args()


class Run:
    def __init__(self, instruction, model, effort, backend='claude_code', base_url='', lang='zh', budget_usd=None,
                 mode='sim', mode_info=None, harness=None):
        self.id = time.strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:4]
        self.dir = os.path.join(DATA, 'runs', self.id)
        os.makedirs(self.dir, exist_ok=True)
        self.meta = {'id': self.id, 'instruction': instruction, 'model': model, 'effort': effort,
                     'backend': backend, 'started': time.time(), 'status': 'running', 'lang': page_lang(lang),
                     'budget_usd': budget_usd, 'price_source': AB.PRICE_SOURCE, 'mode': mode}
        if mode == 'real':
            mi = mode_info or {}
            self.meta.update(locate_error_cm=mi.get('locate_error_cm'), locate_seed=mi.get('seed'),
                             stereo_right_eye=mi.get('stereo_right_eye'),
                             lab_sources_sha1=real_specs.source_hashes(), harness=HR.normalize(harness))
        self.logged_used = set()       # real mode: lines of tool_calls.jsonl already matched to a step
        if base_url:
            self.meta['base_url_host'] = AB.base_url_host(base_url)     # never user info or path
        self.steps, self.subs, self.proc, self.task, self.by_tool = [], set(), None, None, {}
        self.t0 = time.time()
        # Claude Code turns: usage by message id, the steps each response made, the card with its cost
        self.book, self.msg_steps, self.msg_badge, self.pending_msg, self.stream_msg = UsageBook(model), {}, {}, None, None

    def t(self):
        return round(time.time() - self.t0, 1)

    def push(self, step):
        if 'i' not in step:
            step['i'] = len(self.steps)
            self.steps.append(step)
        for q in list(self.subs):
            q.put_nowait({'type': 'step', 'step': step})

    def notify_meta(self):
        for q in list(self.subs):
            q.put_nowait({'type': 'meta', 'meta': self.meta})

    def finish(self, status, **extra):
        self.meta.update(status=status, ended=time.time(), duration_s=round(time.time() - self.t0, 1), **extra)
        if self.meta.get('mode') == 'real':          # completion time = model + robot (simulated) + checker model
            self.meta['timing'] = HR.completion_split(self.meta, self.tool_log())
        self.save()
        for q in list(self.subs):
            q.put_nowait({'type': 'meta', 'meta': self.meta})

    def tool_log(self):
        out = []
        try:
            with open(os.path.join(self.dir, 'tool_calls.jsonl')) as f:
                for line in f:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        except OSError:
            pass
        return out

    def save(self):
        with open(os.path.join(self.dir, 'run.json'), 'w') as f:
            json.dump({'meta': self.meta, 'steps': self.steps}, f, ensure_ascii=False, indent=1)


RUNS = {}
STATE = {'active': None}
KEYS = AB.KeyStore()                          # the API key lives only here and in the optional key file
SETTINGS = {'backend': 'claude_code', 'base_url': '', 'model': MODELS[0][0], 'effort': 'low',
            'budget_usd': None,        # per run, None = no budget (the Claude Code CLI keeps its own --max-budget-usd cap)
            'mode': 'sim', 'locate_error_cm': 2.0,   # real-robot mode and its locate error level (RMS, cm)
            'harness': dict(HR.DEFAULT_SWITCHES)}     # real mode: switches of the harness components (harness_real.py)
BACKENDS = [('claude_code', 'Claude Code（本机，默认）'), ('api', 'Anthropic API')]
BACKENDS_EN = [('claude_code', 'Claude Code (local, default)'), ('api', 'Anthropic API')]


def load_old_runs():
    root = os.path.join(DATA, 'runs')
    if not os.path.isdir(root):
        return
    for rid in sorted(os.listdir(root)):
        p = os.path.join(root, rid, 'run.json')
        if os.path.exists(p) and rid not in RUNS:
            try:
                d = json.load(open(p))
                r = Run.__new__(Run)
                r.id, r.dir, r.meta, r.steps, r.subs, r.proc, r.by_tool = rid, os.path.dirname(p), d['meta'], d['steps'], set(), None, {}
                r.task, r.logged_used = None, set()
                if r.meta.get('status') == 'running':
                    r.meta['status'] = 'interrupted'
                RUNS[rid] = r
            except Exception:
                pass


# ---------------------------------------------------------------------------------------------- claude
def claude_cmd(run):
    mode = run.meta.get('mode', 'sim')
    args = [os.path.join(HERE, 'openarm_sim_mcp.py'), '--sim', A.sim, '--run-dir', run.dir, '--mode', mode]
    if mode == 'real':
        args += ['--harness', json.dumps(run.meta.get('harness') or {})]
    mcp = {'mcpServers': {'openarm': {'command': PY_OAWM, 'args': args}}}
    mcp_path = os.path.join(run.dir, 'mcp.json')
    with open(mcp_path, 'w') as f:
        json.dump(mcp, f, indent=1)
    prompt = system_prompt(run.meta.get('lang'), mode, run.meta.get('harness'))
    return [A.claude, '-p', run.meta['instruction'], '--output-format', 'stream-json', '--verbose',
            '--model', run.meta['model'], '--effort', run.meta['effort'],
            '--tools', '', '--mcp-config', mcp_path, '--strict-mcp-config',
            '--allowedTools', 'mcp__openarm', '--permission-mode', 'dontAsk', '--permission-prompts', 'none',
            '--include-partial-messages',          # message_delta gives each response's final output tokens (cost)
            '--setting-sources', 'local', '--no-session-persistence',
            '--max-budget-usd', str(A.max_budget_usd), '--system-prompt', prompt]


def _blocks(content):
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    return content or []


def merge_usage(dst, src):
    """Merge one event's usage into a response's usage: counts keep their largest value (the start of a response
    carries its prompt counts and a tiny output count, its message_delta the final output count)."""
    for k, v in (src or {}).items():
        if isinstance(v, dict):
            merge_usage(dst.setdefault(k, {}), v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            dst[k] = max(dst.get(k) or 0, v)
        elif k not in dst:
            dst[k] = v


class UsageBook:
    """Usage of the model responses of one Claude Code run, by message id (one response appears in several events)."""

    def __init__(self, model):
        self.model, self.usage, self.models, self.order = model, {}, {}, []
        self.extra_output, self.extra_cost = 0, 0.0

    def add(self, mid, usage, model=None):
        if mid not in self.usage:
            self.usage[mid] = {}
            self.order.append(mid)
        merge_usage(self.usage[mid], usage)
        if model in AB.PRICES:
            self.models[mid] = model

    def cost(self, mid):
        return AB.request_cost(self.models.get(mid, self.model), self.usage[mid], default_ttl='1h')   # 1-hour writes

    def tokens(self):
        tok = {'input': 0, 'cache_read': 0, 'cache_write': 0, 'output': self.extra_output}
        for u in self.usage.values():
            n = AB.usage_numbers(u)
            for k in ('input', 'cache_read', 'cache_write', 'output'):
                tok[k] += n[k]
        return tok

    def total(self):
        return sum(self.cost(mid) for mid in self.order) + self.extra_cost

    def reconcile(self, result_usage):
        """Without partial messages the assistant events carry only the start of each response, whose output count
        stops short. The result event has the run's totals: missing output tokens are added at the output price of
        the last response's tier."""
        have = sum(AB.usage_numbers(u)['output'] for u in self.usage.values())
        missing = ((result_usage or {}).get('output_tokens') or 0) - have
        if missing > 0 and self.order:
            last = AB.usage_numbers(self.usage[self.order[-1]])
            row = AB.price_row(self.models.get(self.order[-1], self.model),
                               last['input'] + last['cache_read'] + last['cache_write'])
            self.extra_output, self.extra_cost = missing, (missing * row[1] / 1e6 if row else 0.0)


def _turn(run, mid):
    n = AB.usage_numbers(run.book.usage[mid])
    return {'turn': run.book.order.index(mid) + 1, 'tokens': {k: n[k] for k in ('input', 'cache_read', 'cache_write', 'output')},
            'cost_usd': round(run.book.cost(mid), 8)}


def account_message(run, mid, usage, model=None):
    """Usage of one model response seen in the Claude Code stream. Updates the live totals, the response's card if it
    already has its badge, and checks the budget."""
    run.book.add(mid, usage, model)
    total = run.book.total()
    run.meta['live'] = {'tokens': run.book.tokens(), 'cost_estimate_usd': round(total, 8), 'turns': len(run.book.order)}
    if mid in run.msg_badge:                                         # a late message_delta corrects the card
        run.msg_badge[mid]['turn_cost'] = _turn(run, mid)
        run.push(run.msg_badge[mid])
    run.notify_meta()
    budget = run.meta.get('budget_usd')
    if budget and total > budget and not run.meta.get('stop_requested'):
        run.meta.update(stop_requested=True, stop_reason='budget')
        run.push({'kind': 'error', 't': run.t(), 'text': AB.budget_text(run.meta.get('lang'), total, budget)})
        if run.proc is not None and run.proc.returncode is None:
            run.proc.terminate()                                      # the same as the stop button


def finish_message(run):
    """A model response is complete: its cost goes on its first tool card, else on its last card."""
    mid, run.pending_msg = run.pending_msg, None
    if mid is None or mid not in run.book.usage:
        return
    steps = run.msg_steps.get(mid, [])
    tools = [st for st in steps if st.get('kind') == 'tool']
    target = tools[0] if tools else (steps[-1] if steps else None)
    if target is None:
        return
    target['turn_cost'] = _turn(run, mid)
    run.msg_badge[mid] = target
    run.push(target)
    for st in tools[1:]:
        st['turn_same'] = target['turn_cost']['turn']
        run.push(st)


def handle_event(run, ev):
    et = ev.get('type')
    if et == 'stream_event':                     # --include-partial-messages: raw API events, used for the usage only
        e = ev.get('event') or {}
        if e.get('type') == 'message_start':
            m = e.get('message') or {}
            run.stream_msg = m.get('id')
            if run.stream_msg:
                account_message(run, run.stream_msg, m.get('usage'), m.get('model'))
        elif e.get('type') == 'message_delta' and run.stream_msg:
            account_message(run, run.stream_msg, e.get('usage'))
        return
    mid = (ev.get('message') or {}).get('id') if et == 'assistant' else None
    if run.pending_msg is not None and mid != run.pending_msg:
        finish_message(run)
    if et == 'assistant' and mid:
        run.pending_msg = mid
        m = ev.get('message') or {}
        account_message(run, mid, m.get('usage'), m.get('model'))
    if et == 'system' and ev.get('subtype') == 'init':
        servers = ev.get('mcp_servers') or []
        run.meta['claude_model'] = ev.get('model')
        n_tools = len([x for x in ev.get('tools', []) if str(x).startswith('mcp__openarm__')])
        mcp = ', '.join(s.get('name', '') + ' ' + s.get('status', '') for s in servers)
        run.push({'kind': 'start', 't': run.t(), 'text': L(run.meta.get('lang'),
                  f"Claude Code 已启动：模型 {ev.get('model')}，工具 {n_tools} 个，MCP {mcp}",
                  f"Claude Code started: model {ev.get('model')}, {n_tools} tools, MCP {mcp}")})
    elif et == 'assistant':
        for b in _blocks((ev.get('message') or {}).get('content')):
            step = None
            if b.get('type') == 'text' and b.get('text', '').strip():
                step = {'kind': 'say', 't': run.t(), 'text': b['text'].strip()}
            elif b.get('type') == 'thinking' and b.get('thinking', '').strip():
                step = {'kind': 'think', 't': run.t(), 'text': b['thinking'].strip()}
            elif b.get('type') == 'tool_use':
                name = b.get('name', '').replace('mcp__openarm__', '')
                step = {'kind': 'tool', 't': run.t(), 'name': name, 'args': b.get('input') or {}, 'status': 'running',
                        'tool_use_id': b.get('id')}
                run.by_tool[b.get('id')] = step
            if step is not None:
                run.push(step)
                if mid:
                    run.msg_steps.setdefault(mid, []).append(step)
    elif et == 'user':
        for b in _blocks((ev.get('message') or {}).get('content')):
            if b.get('type') != 'tool_result':
                continue
            step = run.by_tool.get(b.get('tool_use_id'))
            if step is None:
                continue
            texts, pics = [], {}
            for c in _blocks(b.get('content')):
                if c.get('type') == 'text':
                    m = PIC_RE.search(c.get('text', ''))
                    if m and run.meta.get('mode', 'sim') == 'sim':
                        try:
                            pics = json.loads(m.group(1))
                        except json.JSONDecodeError:
                            pass
                    else:
                        texts.append(c.get('text', ''))
            status = 'error' if b.get('is_error') else 'ok'
            if run.meta.get('mode') == 'real':
                # the model got the lab's reply only. Page pictures and ground truth come from the MCP server's log
                logged = match_logged_call(run, step)
                pics = logged.get('pictures') or {}
                if logged.get('truth_hidden_from_model') is not None:
                    step['truth'] = logged['truth_hidden_from_model']
                if logged and not logged.get('ok', True):
                    status = 'error'
            step.update(status=status, result='\n'.join(texts).strip(), pictures=pics, t_end=run.t())
            run.push(step)
    elif et == 'result':
        u = ev.get('usage') or {}
        run.book.reconcile(u)
        if run.book.extra_output:
            run.meta['cost_estimate_note'] = f'{run.book.extra_output} output tokens completed from the result totals'
        run.meta['live'] = {'tokens': run.book.tokens(), 'cost_estimate_usd': round(run.book.total(), 8),
                            'turns': len(run.book.order)}
        run.meta.update(result_text=ev.get('result'), num_turns=ev.get('num_turns'),
                        cost_usd=ev.get('total_cost_usd'), cost_estimate_usd=round(run.book.total(), 8),
                        api_s=round((ev.get('duration_api_ms') or 0) / 1000, 1),
                        tokens={'input': u.get('input_tokens'), 'cache_read': u.get('cache_read_input_tokens'),
                                'cache_write': u.get('cache_creation_input_tokens'), 'output': u.get('output_tokens')},
                        claude_error=ev.get('is_error'), result_subtype=ev.get('subtype'))
        run.push({'kind': 'done', 't': run.t(), 'text': ev.get('result') or '', 'subtype': ev.get('subtype'),
                  'is_error': ev.get('is_error')})


def match_logged_call(run, step):
    """Real mode: the line of <run>/tool_calls.jsonl (written by openarm_sim_mcp.py before it answers) that belongs
    to this step. The first unused line with the same tool and arguments, else the first unused one of that tool."""
    path = os.path.join(run.dir, 'tool_calls.jsonl')
    try:
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except (OSError, json.JSONDecodeError):
        return {}
    want = json.dumps(step.get('args') or {}, sort_keys=True)
    order = [i for i, r in enumerate(rows) if i not in run.logged_used and r.get('name') == step.get('name')]
    best = next((i for i in order if json.dumps(rows[i].get('args') or {}, sort_keys=True) == want),
                order[0] if order else None)
    if best is None:
        return {}
    run.logged_used.add(best)
    return rows[best]


def _strip_images(ev):
    s = json.dumps(ev, ensure_ascii=False)
    return re.sub(r'"data": "[A-Za-z0-9+/=]{200,}"', lambda m: f'"data": "<base64 {len(m.group(0))} chars>"', s)


async def run_claude(run):
    cmd = claude_cmd(run)
    with open(os.path.join(run.dir, 'command.json'), 'w') as f:
        prompt_name = ('<agent_prompt_real.md + the lab\'s INSTRUCTIONS and SYSTEM_EXTRA>'
                       if run.meta.get('mode') == 'real' else '<agent_prompt.md>')
        json.dump(cmd[:-1] + [prompt_name], f, indent=1)
    err = open(os.path.join(run.dir, 'claude_stderr.log'), 'w')
    raw = open(os.path.join(run.dir, 'stream.jsonl'), 'w')
    run.push({'kind': 'user', 't': 0.0, 'text': run.meta['instruction']})
    try:
        run.proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=err, cwd=run.dir,
                                                        env=dict(os.environ), limit=64 * 1024 * 1024)
        while True:
            line = await run.proc.stdout.readline()
            if not line:
                break
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get('type') != 'stream_event' or (ev.get('event') or {}).get('type') in ('message_start', 'message_delta'):
                raw.write(_strip_images(ev) + '\n')      # text deltas are not kept in the record
                raw.flush()
            handle_event(run, ev)
        finish_message(run)
        rc = await run.proc.wait()
        status = 'stopped' if run.meta.get('stop_requested') else ('done' if rc == 0 else f'claude exit {rc}')
    except FileNotFoundError:
        status = 'claude CLI not found'
        run.push({'kind': 'error', 't': run.t(), 'text': L(run.meta.get('lang'), f'找不到 Claude Code 命令行：{A.claude}',
                                                            f'Claude Code command line not found: {A.claude}')})
    except Exception as e:
        status = f'error {e}'
        run.push({'kind': 'error', 't': run.t(), 'text': str(e)})
    finally:
        err.close()
        raw.close()
        for st in run.steps:
            if st.get('kind') == 'tool' and st.get('status') == 'running':
                st['status'] = 'cancelled'
        run.finish(status)
        STATE['active'] = None


# ---------------------------------------------------------------------------------------------- export
CAM_ZH = {'overview': '全景', 'head': '头部', 'left_wrist': '左掌', 'right_wrist': '右掌', 'locate': 'locate 标记点'}
CAM_EN = {'overview': 'Overview', 'head': 'Head', 'left_wrist': 'Left palm', 'right_wrist': 'Right palm',
          'locate': 'locate marks'}
OBJ_ZH = {'mug_red': '红色马克杯', 'mug_cream': '米白马克杯', 'paper_cup': '纸杯', 'pitcher': '奶壶', 'scale': '电子秤',
          'kettle': '电热水壶'}


def truth_text(t, lang='zh'):
    """Ground truth of one real-mode step as a few lines (page card and report)."""
    if not isinstance(t, dict) or t.get('error'):
        return str(t)
    en = lang == 'en'
    lines = []
    for k, o in (t.get('objects') or {}).items():
        b = o.get('bottom_m') or [0, 0, 0]
        name = k if en else OBJ_ZH.get(k, k)
        lines.append(f"{name}: " + (f"bottom [{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}] m, tilt {o.get('tilt_deg')}°" if en else
                                    f"底部 [{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}] m，倾斜 {o.get('tilt_deg')}°"))
    for s in ('left', 'right'):
        gp = t.get(f'{s}_grasp_point_m')
        if gp:
            lines.append((f"{s} grasp point [{gp[0]:.3f}, {gp[1]:.3f}, {gp[2]:.3f}] m, gripper {t.get(f'{s}_gripper_angle_rad')} rad"
                          if en else f"{'左' if s == 'left' else '右'}手抓取点 [{gp[0]:.3f}, {gp[1]:.3f}, {gp[2]:.3f}] m，"
                                     f"夹爪 {t.get(f'{s}_gripper_angle_rad')} rad"))
    br = t.get('brew') or {}
    lines.append((f"start button travel {t.get('button_travel_mm')} mm, machine {br.get('state')}, coffee {t.get('fill_percent')}"
                  if en else f"开始键行程 {t.get('button_travel_mm')} mm，咖啡机 {br.get('state')}，咖啡 {t.get('fill_percent')}"))
    bias = t.get('locate_bias_m')
    if bias:
        lines.append((f"locate bias of this session [{bias[0]:+.3f}, {bias[1]:+.3f}, {bias[2]:+.3f}] m "
                      f"(level {t.get('locate_error_cm')} cm, seed {t.get('seed')})") if en else
                     (f"本次 locate 的固定偏差 [{bias[0]:+.3f}, {bias[1]:+.3f}, {bias[2]:+.3f}] m"
                      f"（误差水平 {t.get('locate_error_cm')} cm，种子 {t.get('seed')}）"))
    lines.append(f"sim time {t.get('sim_time_s')} s" if en else f"仿真时间 {t.get('sim_time_s')} s")
    return '\n'.join(lines)


def _data_uri(path):
    try:
        with open(path, 'rb') as f:
            return 'data:image/jpeg;base64,' + base64.b64encode(f.read()).decode()
    except OSError:
        return ''


def export_html(run):
    import tool_specs
    m = run.meta
    lang = page_lang(m.get('lang'))
    en = lang == 'en'
    real = m.get('mode') == 'real'
    cams = CAM_EN if en else CAM_ZH
    specs = real_specs if real else tool_specs
    labels = dict(specs.LABELS_EN if en else specs.LABELS_ZH)
    if real:
        labels.update(HR.LABELS_EN if en else HR.LABELS_ZH)
    esc = html.escape
    parts = []
    for st in run.steps:
        k = st.get('kind')
        if k == 'user':
            parts.append(f'<div class="card user"><div class="who">{L(lang, "指令", "Instruction")}</div><div>{esc(st["text"])}</div></div>')
        elif k == 'say':
            parts.append(f'<div class="card say"><div class="who">Claude · {st["t"]} s</div><div>{esc(st["text"])}</div></div>')
        elif k == 'think':
            parts.append(f'<details class="card think"><summary>{L(lang, "思考", "Thinking")} · {st["t"]} s</summary>'
                         f'<pre>{esc(st["text"])}</pre></details>')
        elif k == 'tool':
            pics = ''.join(f'<figure><img src="{_data_uri(p)}" alt="{c}"><figcaption>{cams.get(c, c)}</figcaption></figure>'
                           for c, p in (st.get('pictures') or {}).items())
            label = labels.get(st['name'], st['name'])
            dur = f"{st.get('t_end', st['t']) - st['t']:.1f} s" if st.get('t_end') is not None else ''
            truth = ''
            if st.get('truth'):
                truth = (f'<details class="truth"><summary>{L(lang, "仿真真值（模型看不到）", "Ground truth (hidden from the model)")}'
                         f'</summary><pre>{esc(truth_text(st["truth"], lang))}</pre></details>')
            parts.append(f'<div class="card tool {esc(st.get("status", ""))}"><div class="who">{esc(label)} · '
                         f'<code>{esc(st["name"])}</code> · {st["t"]} s · {dur}</div>'
                         f'<pre class="args">{esc(json.dumps(st.get("args"), ensure_ascii=False))}</pre>'
                         f'<details><summary>{L(lang, "回复", "Reply")}</summary><pre>{esc(st.get("result", ""))}</pre></details>'
                         f'{truth}<div class="pics">{pics}</div></div>')
        elif k in ('done', 'error'):
            head = L(lang, '结束', 'Finished') if k == 'done' else L(lang, '错误', 'Error')
            parts.append(f'<div class="card {k}"><div class="who">{head} · {st["t"]} s</div>'
                         f'<div>{esc(st.get("text", ""))}</div></div>')
    tok = m.get('tokens') or {}
    cost = ('$%.4f' % m['cost_usd']) if m.get('cost_usd') is not None else '?'
    if m.get('backend') != 'api' and m.get('cost_estimate_usd') is not None:   # our estimate next to Claude Code's own
        cost = L(lang, f"${m['cost_estimate_usd']:.4f}（价目表估算），Claude Code 自报 {cost}",
                 f"${m['cost_estimate_usd']:.4f} (price list), Claude Code's own figure {cost}")
    backend = 'Anthropic API' if m.get('backend') == 'api' else 'Claude Code'
    if en:
        who = 'estimated cost (price list)' if m.get('backend') == 'api' else (
            'cost' if m.get('cost_estimate_usd') is not None else 'Claude Code estimated cost')
        summary = (f"backend {backend} · model {esc(str(m.get('model')))} · effort {esc(str(m.get('effort')))} · "
                   f"status {esc(str(m.get('status')))} · time {m.get('duration_s', '?')} s · turns {m.get('num_turns', '?')} · "
                   f"tokens in {tok.get('input')} / cache read {tok.get('cache_read')} / cache write {tok.get('cache_write')} / "
                   f"out {tok.get('output')} · {who} {cost}")
    else:
        who = 'Anthropic API（按价目表估算）' if m.get('backend') == 'api' else (
            '' if m.get('cost_estimate_usd') is not None else 'Claude Code 估算')
        summary = (f"后端 {backend} · 模型 {esc(str(m.get('model')))} · "
                   f"思考强度 {esc(str(m.get('effort')))} · 状态 {esc(str(m.get('status')))} · "
                   f"用时 {m.get('duration_s', '?')} s · 轮数 {m.get('num_turns', '?')} · tokens 输入 {tok.get('input')} / "
                   f"缓存读 {tok.get('cache_read')} / 缓存写 {tok.get('cache_write')} / 输出 {tok.get('output')} · "
                   f"{who}费用 {cost}")
    css = """body{font-family:system-ui,-apple-system,"Noto Sans SC",sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;
background:#f6f7f9;color:#1d2433}h1{font-size:22px}.meta{color:#56607a;font-size:14px;margin-bottom:8px}.note{font-size:13px;
color:#8a5a00;background:#fff6e0;border:1px solid #f0d9a0;border-radius:8px;padding:8px 12px;margin:10px 0}.card{background:#fff;
border:1px solid #dde2ea;border-radius:10px;padding:10px 14px;margin:10px 0}.who{font-size:12px;color:#56607a;margin-bottom:4px}
.user{border-left:4px solid #3b6fd8}.say{border-left:4px solid #8a63d2}.tool{border-left:4px solid #2e9d6a}.tool.error{border-left-color:#d64545}
.done{border-left:4px solid #1d2433}.error{border-left:4px solid #d64545}pre{white-space:pre-wrap;font-size:12px;background:#f3f5f8;
padding:8px;border-radius:6px;margin:6px 0}.pics{display:flex;gap:8px;flex-wrap:wrap}figure{margin:0}figure img{width:250px;
border-radius:6px;border:1px solid #dde2ea}figcaption{font-size:12px;color:#56607a;text-align:center}code{font-size:12px}"""
    title = L(lang, '咖啡 Agent 运行记录', 'Coffee agent run')
    h1 = L(lang, 'OpenArm 咖啡 Agent 运行记录（仿真）', 'OpenArm coffee agent run (simulation)')
    if real:
        h1 = L(lang, 'OpenArm 咖啡 Agent 运行记录（仿真 · 真机模式）', 'OpenArm coffee agent run (simulation, real-robot mode)')
        summary += L(lang, f" · 真机模式 · locate 误差 {m.get('locate_error_cm')} cm（种子 {m.get('locate_seed')}）",
                     f" · real-robot mode · locate error {m.get('locate_error_cm')} cm (seed {m.get('locate_seed')})")
        tm, hs = m.get('timing') or {}, m.get('harness') or {}
        if hs:
            summary += ' · harness ' + esc(json.dumps(hs, ensure_ascii=False))
        if tm:
            summary += L(lang, f" · 完成时间 {tm.get('completion_s')} s（模型 {tm.get('model_s')} s，机器人 {tm.get('robot_s')} s，"
                               f"检查模型 {tm.get('checker_s')} s；仿真开销 {tm.get('sim_overhead_s')} s 不计）",
                         f" · completion {tm.get('completion_s')} s (model {tm.get('model_s')} s, robot {tm.get('robot_s')} s, "
                         f"checker model {tm.get('checker_s')} s; simulator overhead {tm.get('sim_overhead_s')} s left out)")
        note = L(lang, '仿真演示，不是真机。真机模式：模型拿到的工具、说明和回复与实验室真机一样（12 个工具），物体位置只能用 '
                       'locate 测量（带误差），杯子只靠手指摩擦拿住，按钮要靠手指真的按下去。咖啡只用杯中上升的棕色液面示意。'
                       '"仿真真值"只给人看，模型看不到。',
                 'Simulation demo, not the real robot. Real-robot mode: the model gets the lab robot\'s 12 tools, '
                 'instructions and replies. Positions come only from locate (with error), cups are held by finger '
                 'friction, and the button must really be pushed. The coffee is only shown as a brown level. The ground '
                 'truth is for people only, the model never sees it.')
    else:
        note = L(lang, '仿真演示，不是真机。咖啡只用杯中上升的棕色液面示意，没有液体模拟。抓取是吸附式简化：手指合上后杯子随手移动。'
                       '物体位置直接取自仿真器。',
                 'Simulation demo, not the real robot. The coffee is only shown as a brown level rising in the cup, there '
                 'is no liquid simulation. Grasping is simplified: once the fingers close, the cup follows the hand. Object '
                 'positions come straight from the simulator.')
    when = esc(time.strftime("%Y-%m-%d %H:%M", time.localtime(m.get("started", 0))))
    return (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style></head><body>'
            f'<h1>{h1}</h1><div class="meta">{when} · {L(lang, "运行", "run")} {esc(run.id)}</div>'
            f'<div class="meta">{summary}</div><div class="note">{note}</div>'
            + ''.join(parts) + '</body></html>')


# ---------------------------------------------------------------------------------------------- API backend
async def sim_tool_call(run, name, args, n):
    """One tool call through sim_server.py, as openarm_sim_mcp.py does for the Claude Code path."""
    tag = f'{run.id}_{n:03d}_{name}'
    mode = run.meta.get('mode', 'sim')
    try:
        async with ClientSession(timeout=ClientTimeout(total=900)) as s:
            async with s.post(A.sim + '/tool', json={'name': name, 'args': args, 'tag': tag, 'mode': mode}) as r:
                res = await r.json()
    except Exception as e:
        res = {'ok': False, 'text': f'NOT AVAILABLE: the simulation does not answer ({type(e).__name__})',
               'pictures': {}, 'inline': []}
    try:
        rec = {'t': round(time.time(), 3), 'n': n, 'name': name, 'args': args, 'ok': res.get('ok'),
               'text': res.get('text'), 'pictures': res.get('pictures'), 'sim_time_s': res.get('sim_time_s'),
               'mode': mode}
        if res.get('truth') is not None:
            rec['truth_hidden_from_model'] = res['truth']
        with open(os.path.join(run.dir, 'tool_calls.jsonl'), 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    except OSError:
        pass
    return res


async def harness_tool_call(run, session, name, args, n):
    """Real mode, API backend: one call through harness_real.HarnessSession, logged like the MCP server logs it."""
    t0 = time.time()
    try:
        res = await asyncio.to_thread(session.call, name, args, n)
    except Exception as e:
        res = {'ok': False, 'text': f'NOT AVAILABLE: the harness failed ({type(e).__name__})', 'content': [],
               'pictures': {}}
    try:
        rec = {'t': round(t0, 3), 'wall_s': round(time.time() - t0, 3), 'n': n, 'name': name, 'args': args,
               'ok': res.get('ok'), 'text': res.get('text'), 'pictures': res.get('pictures'),
               'sim_time_s': res.get('sim_time_s'), 'mode': 'real', 'sim_t_start': res.get('sim_t_start'),
               'sim_t_end': res.get('sim_t_end'), 'sim_dt': res.get('sim_dt'), 'checker_s': res.get('checker_s'), 'checker_usd': res.get('checker_usd'),
               'inner': res.get('inner')}
        if res.get('truth') is not None:
            rec['truth_hidden_from_model'] = res['truth']
        with open(os.path.join(run.dir, 'tool_calls.jsonl'), 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    except OSError:
        pass
    return res


CLIENT_FACTORY = {'make': None}               # tests put a mocked client here, None = the real SDK client


async def run_api(run, key, base_url):
    """Agent loop on the Anthropic API (api_backend.ApiAgent). The key stays in this coroutine."""
    run.push({'kind': 'user', 't': 0.0, 'text': run.meta['instruction']})
    mode = run.meta.get('mode', 'sim')
    system = system_prompt(run.meta.get('lang'), mode, run.meta.get('harness'))
    session = None
    call = lambda name, args, n: sim_tool_call(run, name, args, n)          # noqa: E731
    if mode == 'real':                       # every call through the harness session (timing, harness tools)
        session = HR.HarnessSession(run.meta.get('harness'), A.sim, run.dir, run.meta.get('lang'), tag_prefix=run.id)
        call = lambda name, args, n: harness_tool_call(run, session, name, args, n)   # noqa: E731
    agent = AB.ApiAgent(run, key, base_url, run.meta['model'], run.meta['effort'], system, call,
                        client_factory=CLIENT_FACTORY['make'] or AB.default_client, mode=mode, harness=session)
    status = 'error'
    try:
        status = await agent.run_loop()
    except asyncio.CancelledError:
        status = 'stopped'
    finally:
        for st in run.steps:
            if st.get('kind') == 'tool' and st.get('status') == 'running':
                st['status'] = 'cancelled'
        summ = agent.summary()
        run.push({'kind': 'done', 't': run.t(), 'text': summ['result_text'] or {
            'stopped': L(run.meta.get('lang'), '已停止', 'stopped')}.get(status, status)})
        run.finish(status, **summ)
        STATE['active'] = None


def settings_payload():
    return {**SETTINGS, 'base_url': SETTINGS['base_url'], 'key': KEYS.status(), 'backends': BACKENDS,
            'modes': MODES, 'harness_choices': HR.SWITCH_CHOICES, 'sdk': _sdk_version()}


def parse_locate_error(value, lang):
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = -1.0
    if not 0.0 <= v <= 10.0:
        raise ValueError(L(lang, 'locate 误差要在 0 到 10 cm 之间', 'the locate error must be between 0 and 10 cm'))
    return round(v, 2)


async def sim_post(path, body, timeout=180):
    async with ClientSession(timeout=ClientTimeout(total=timeout)) as s:
        async with s.post(A.sim + path, json=body) as r:
            return r.status, await r.json()


async def sync_sim_mode():
    """Bring the simulation into the page's mode and locate error level. Switching the mode puts the scene back to
    its start. A new level in the real mode keeps the seed (the bias keeps its direction) and the scene."""
    status, body, _ = await sim_get('/state', 5)
    st = json.loads(body) if status == 200 else {}
    want, level = SETTINGS['mode'], SETTINGS['locate_error_cm']
    if st.get('mode') == want and (want == 'sim' or st.get('locate_error_cm') == level):
        return {k: st.get(k) for k in ('mode', 'locate_error_cm', 'seed', 'stereo_right_eye', 'locate_reported_rms_mm')}
    req = {'mode': want, 'locate_error_cm': level}
    if st.get('mode') == want == 'real':
        req.update(seed=st.get('seed'), reset=False)
    status, info = await sim_post('/mode', req)
    if status != 200 or not info.get('ok'):
        raise RuntimeError(info.get('text') or info.get('error') or f'HTTP {status}')
    return info


def _sdk_version():
    try:
        import anthropic
        return anthropic.__version__
    except Exception:
        return None


async def get_settings(request):
    return web.json_response(settings_payload())


def parse_budget(value, lang):
    if value in (None, ''):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = -1.0
    if not (v > 0 and v < 1000):
        raise ValueError(L(lang, '预算要填一个大于 0 的美元数，或者留空', 'the budget must be a dollar amount above 0, or empty'))
    return round(v, 4)


async def post_settings(request):
    """Change backend, base URL, model, effort and the key. The key is never sent back, only its masked form."""
    body = await request.json()
    lang = page_lang(body.get('lang'))
    try:
        if body.get('clear_key'):
            KEYS.clear_memory()
        if body.get('api_key'):
            KEYS.set(body['api_key'], save_to_disk=bool(body.get('save_to_disk')), lang=lang)
        if 'base_url' in body:
            SETTINGS['base_url'] = AB.check_base_url(body.get('base_url'), lang)
        if body.get('backend') in [b for b, _ in BACKENDS]:
            SETTINGS['backend'] = body['backend']
        if body.get('model') in [m for m, _ in MODELS]:
            SETTINGS['model'] = body['model']
        if body.get('effort') in [e for e, _ in EFFORTS]:
            SETTINGS['effort'] = body['effort']
        if 'budget_usd' in body:
            SETTINGS['budget_usd'] = parse_budget(body.get('budget_usd'), lang)
        if isinstance(body.get('harness'), dict):
            if STATE['active'] and HR.normalize(body['harness']) != SETTINGS['harness']:
                raise ValueError(L(lang, '有任务在运行，先停止再改 harness 开关', 'a run is in progress, stop it before changing the harness'))
            SETTINGS['harness'] = HR.normalize(body['harness'])
        new_mode = body.get('mode') if body.get('mode') in [m for m, _ in MODES] else SETTINGS['mode']
        new_level = parse_locate_error(body['locate_error_cm'], lang) if body.get('locate_error_cm') not in (None, '') \
            else SETTINGS['locate_error_cm']
        if (new_mode, new_level) != (SETTINGS['mode'], SETTINGS['locate_error_cm']) and STATE['active']:
            raise ValueError(L(lang, '有任务在运行，先停止再切换模式', 'a run is in progress, stop it before switching the mode'))
        SETTINGS['mode'], SETTINGS['locate_error_cm'] = new_mode, new_level
    except (ValueError, OSError) as e:
        return web.json_response({'error': L(lang, f'没有保存：{e}', f'not saved: {e}'), **settings_payload()}, status=400)
    out = settings_payload()
    try:
        out['sim_mode'] = await sync_sim_mode()
    except Exception as e:                  # saved anyway, the next run tries again
        out['sim_mode_error'] = L(lang, f'仿真还没有切换（{type(e).__name__}），下次运行前会再试',
                                  f'the simulation has not switched yet ({type(e).__name__}), the next run tries again')
    return web.json_response(out)


async def test_settings(request):
    """Checks a key (the one typed in, or the active one) with the free models list."""
    body = await request.json()
    lang = page_lang(body.get('lang'))
    key = (body.get('api_key') or '').strip() or KEYS.active()[0]
    try:
        base_url = AB.check_base_url(body.get('base_url', SETTINGS['base_url']), lang)
    except ValueError as e:
        return web.json_response({'ok': False, 'message': str(e)})
    return web.json_response(await AB.test_connection(key, base_url, body.get('model') or SETTINGS['model'],
                                                      client_factory=CLIENT_FACTORY['make'] or AB.default_client,
                                                      lang=lang))


STARTED = time.time()
COST_CACHE = {}       # run id -> estimate recomputed from an older run's stream.jsonl (run records are not rewritten)


def estimate_from_stream(path, model):
    """Estimate of a Claude Code run from its recorded stream, with the same accounting as a live run."""
    if not os.path.exists(path):
        return None
    book, cur = UsageBook(model), None
    with open(path) as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            m, e = ev.get('message') or {}, ev.get('event') or {}
            if ev.get('type') == 'assistant' and m.get('id'):
                book.add(m['id'], m.get('usage'), m.get('model'))
            elif ev.get('type') == 'stream_event' and e.get('type') == 'message_start':
                cur = (e.get('message') or {}).get('id')
                if cur:
                    book.add(cur, e['message'].get('usage'), e['message'].get('model'))
            elif ev.get('type') == 'stream_event' and e.get('type') == 'message_delta' and cur:
                book.add(cur, e.get('usage'))
            elif ev.get('type') == 'result':
                book.reconcile(ev.get('usage'))
    return round(book.total(), 8) if book.order else None


def run_cost(run):
    """(dollars, source) of one run: our estimate, the live total of a running one, or a recomputation."""
    m = run.meta
    if m.get('cost_estimate_usd') is not None:
        return m['cost_estimate_usd'], 'estimate'
    if (m.get('live') or {}).get('cost_estimate_usd') is not None:
        return m['live']['cost_estimate_usd'], 'live'
    if m.get('backend') == 'api' and m.get('cost_usd') is not None:
        return m['cost_usd'], 'estimate'
    if run.id not in COST_CACHE:
        COST_CACHE[run.id] = estimate_from_stream(os.path.join(run.dir, 'stream.jsonl'), m.get('model'))
    return (COST_CACHE[run.id], 'recomputed') if COST_CACHE[run.id] is not None else (None, 'unpriced')


async def costs(request):
    """Estimated spend since this web app started and over all saved runs (list prices, the invoice decides)."""
    load_old_runs()
    out = {'since_start': {'usd': 0.0, 'runs': 0}, 'all_runs': {'usd': 0.0, 'runs': 0, 'unpriced': 0},
           'started': STARTED, 'price_source': AB.PRICE_SOURCE}
    for run in RUNS.values():
        c, _src = run_cost(run)
        if c is None:
            out['all_runs']['unpriced'] += 1
            continue
        out['all_runs']['usd'] += c
        out['all_runs']['runs'] += 1
        if run.meta.get('started', 0) >= STARTED:
            out['since_start']['usd'] += c
            out['since_start']['runs'] += 1
    for k in ('since_start', 'all_runs'):
        out[k]['usd'] = round(out[k]['usd'], 6)
    return web.json_response(out)


async def status(request):
    return web.json_response({'active': STATE['active'], 'backend': SETTINGS['backend']})


# ---------------------------------------------------------------------------------------------- routes
async def index(request):
    return web.FileResponse(os.path.join(HERE, 'static', 'index.html'))


async def config(request):
    return web.json_response({'models': MODELS, 'efforts': EFFORTS, 'backends': BACKENDS, 'sim': A.sim,
                              'models_en': MODELS_EN, 'efforts_en': EFFORTS_EN, 'backends_en': BACKENDS_EN,
                              'modes': MODES, 'modes_en': MODES_EN,
                              'real_tools': real_specs.NAMES, 'labels_real_zh': {**real_specs.LABELS_ZH, **HR.LABELS_ZH},
                              'labels_real_en': {**real_specs.LABELS_EN, **HR.LABELS_EN},
                              'harness_choices': HR.SWITCH_CHOICES, 'harness_default': HR.DEFAULT_SWITCHES,
                              'examples': ['做一杯咖啡，煮好后放到绿色出餐垫上。', '看看桌上有什么，告诉我每样东西在哪。',
                                           '用米白色的杯子接一杯咖啡，留在咖啡机下面就行。',
                                           'Make a coffee in the red mug and serve it on the coaster.'],
                              'examples_en': ['Make a coffee in the red mug and serve it on the coaster.',
                                              'Make a coffee and put it on the green coaster when it is done.',
                                              'Look at the table and tell me where each thing is.',
                                              'Fill the cream mug with coffee and leave it under the machine.']})


async def sim_get(path, timeout=5):
    async with ClientSession(timeout=ClientTimeout(total=timeout)) as s:
        async with s.get(A.sim + path) as r:
            return r.status, await r.read(), r.headers.get('Content-Type', '')


async def live(request):
    try:
        status, body, ctype = await sim_get('/live.jpg', 3)
        return web.Response(body=body, status=status, content_type='image/jpeg' if status == 200 else 'application/json',
                            headers={'Cache-Control': 'no-store'})
    except Exception:
        return web.json_response({'error': 'simulation not reachable'}, status=503)


# ---------------------------------------------------------------------------------------------- live view
LIVE_CAMS = ('head', 'left_wrist', 'right_wrist')
LIVE = {'clients': set(), 'task': None}


async def _broadcast(data):
    for ws in list(LIVE['clients']):
        try:
            if isinstance(data, bytes):
                await ws.send_bytes(data)
            else:
                await ws.send_str(data)
        except Exception:
            LIVE['clients'].discard(ws)


async def live_pump():
    """One loop for all open pages. Polls the simulation's pose message 50 times a second (it makes about 30) and each
    onboard camera 20 times a second (it makes about 10), keep-alive on localhost, about 1 ms per request, and forwards
    only what is new: poses as JSON text, a camera frame as binary (one byte camera index, then the JPEG). Ends when
    the last page closes."""
    seen, pose_seq, next_cam, down = {}, None, 0.0, None
    loop = asyncio.get_running_loop()
    async with ClientSession(timeout=ClientTimeout(total=3)) as s:
        while LIVE['clients']:
            t0 = loop.time()
            try:
                async with s.get(A.sim + '/poses') as r:
                    body = await r.read()
                    if r.status == 200 and r.headers.get('X-Seq') != pose_seq:
                        pose_seq = r.headers.get('X-Seq')
                        await _broadcast(body.decode())
                if t0 >= next_cam:
                    next_cam = t0 + 0.05
                    for i, cam in enumerate(LIVE_CAMS):
                        async with s.get(f'{A.sim}/live/{cam}.jpg') as r:
                            body = await r.read()
                            if r.status == 200 and r.headers.get('X-Seq') != seen.get(cam):
                                seen[cam] = r.headers.get('X-Seq')
                                await _broadcast(bytes([i]) + body)
                if down is not False:
                    down = False
                    await _broadcast(json.dumps({'type': 'sim', 'up': True}))
            except Exception:
                if down is not True:
                    down = True
                    await _broadcast(json.dumps({'type': 'sim', 'up': False}))
                await asyncio.sleep(1.0)
                continue
            await asyncio.sleep(max(0.004, 0.02 - (loop.time() - t0)))      # 50 polls/s, new poses ~30/s


async def live_ws(request):
    ws = web.WebSocketResponse(heartbeat=30)
    await ws.prepare(request)
    LIVE['clients'].add(ws)
    if LIVE['task'] is None or LIVE['task'].done():
        LIVE['task'] = asyncio.get_running_loop().create_task(live_pump())
    try:
        async for _ in ws:                      # the page sends nothing, this only waits for the close
            pass
    finally:
        LIVE['clients'].discard(ws)
    return ws


async def close_live(app):
    """On shutdown: close the open live sockets, otherwise aiohttp waits for them before the process ends."""
    for ws in list(LIVE['clients']):
        await ws.close(code=1001, message=b'server shutdown')
    LIVE['clients'].clear()
    if LIVE['task'] is not None:
        LIVE['task'].cancel()


async def scene_info(request):
    try:
        status, body, _ = await sim_get('/scene', 5)
        return web.Response(body=body, status=status, content_type='application/json')
    except Exception:
        return web.json_response({'error': 'simulation not reachable'}, status=503)


async def sim_state(request):
    try:
        status, body, _ = await sim_get('/state', 3)
        return web.Response(body=body, status=status, content_type='application/json')
    except Exception:
        return web.json_response({'ready': False, 'error': 'simulation not reachable'}, status=503)


async def sim_reset(request):
    if STATE['active']:
        return web.json_response({'error': L(page_lang(request.query.get('lang')), '有任务在运行，先停止',
                                             'a run is in progress, stop it first')}, status=409)
    try:
        async with ClientSession(timeout=ClientTimeout(total=120)) as s:
            async with s.post(A.sim + '/reset', json={}) as r:
                return web.json_response(await r.json(), status=r.status)
    except Exception as e:
        return web.json_response({'error': f'simulation not reachable: {e}'}, status=503)


async def start_run(request):
    body = await request.json()
    text = (body.get('instruction') or '').strip()
    model = body.get('model') or MODELS[0][0]
    effort = body.get('effort') or 'low'
    lang = page_lang(body.get('lang'))
    if not text:
        return web.json_response({'error': L(lang, '指令是空的', 'the instruction is empty')}, status=400)
    if model not in [m for m, _ in MODELS] or effort not in [e for e, _ in EFFORTS]:
        return web.json_response({'error': 'unknown model or effort'}, status=400)
    if STATE['active']:
        return web.json_response({'error': L(lang, '已有任务在运行', 'a run is already in progress')}, status=409)
    backend = body.get('backend') or SETTINGS['backend']
    if backend not in [b for b, _ in BACKENDS]:
        return web.json_response({'error': 'unknown backend'}, status=400)
    key = None
    if backend == 'api':
        key, _source = KEYS.active()
        if not key:
            return web.json_response({'error': L(lang, '还没有设置 API key：在"API 设置"里填入并保存，或者设置环境变量 '
                                                       'ANTHROPIC_API_KEY，或者把后端换回 Claude Code。',
                                                 'no API key yet. Enter and save one under "API settings", set '
                                                 'ANTHROPIC_API_KEY, or switch the backend back to Claude Code.')},
                                     status=400)
    mode = SETTINGS['mode']
    if mode == 'real' and not real_specs.AVAILABLE:
        return web.json_response({'error': L(lang, '真机模式需要实验室的 OpenarmGUI 代码：设置环境变量 OPENARM_GUI_DIR '
                                                   '后重启网页，或者换回仿真模式。',
                                             'the real-robot mode needs the OpenarmGUI code. Set OPENARM_GUI_DIR '
                                             'and restart the page, or switch back to the simulation mode.')},
                                 status=400)
    try:
        info = await sync_sim_mode()                # the simulation runs this mode's tools and physics
    except Exception as e:
        if mode == 'real':
            return web.json_response({'error': L(lang, f'仿真没有切换到真机模式：{type(e).__name__}',
                                                 f'the simulation did not switch to the real-robot mode: {type(e).__name__}')},
                                     status=503)
        info = {'mode': 'sim'}     # as before this mode existed: a sim-mode run starts, its tools report the sim's state
    if backend == 'api':
        run = Run(text, model, effort, backend='api', base_url=SETTINGS['base_url'], lang=lang,
                  budget_usd=SETTINGS['budget_usd'], mode=mode, mode_info=info, harness=SETTINGS['harness'])
        RUNS[run.id] = run
        STATE['active'] = run.id
        run.task = asyncio.get_running_loop().create_task(run_api(run, key, SETTINGS['base_url']))
        return web.json_response({'id': run.id})
    run = Run(text, model, effort, lang=lang, budget_usd=SETTINGS['budget_usd'], mode=mode, mode_info=info,
              harness=SETTINGS['harness'])
    RUNS[run.id] = run
    STATE['active'] = run.id
    asyncio.get_running_loop().create_task(run_claude(run))
    return web.json_response({'id': run.id})


async def stop_run(request):
    run = RUNS.get(request.match_info['rid'])
    if run is not None and run.task is not None and not run.task.done():
        run.meta['stop_requested'] = True
        run.task.cancel()                      # ends the request in flight (the stream closes)
        return web.json_response({'ok': True})
    if run is None or run.proc is None or run.proc.returncode is not None:
        return web.json_response({'error': 'not running'}, status=409)
    run.meta['stop_requested'] = True
    run.proc.terminate()
    return web.json_response({'ok': True})


async def list_runs(request):
    load_old_runs()
    return web.json_response([{k: r.meta.get(k) for k in ('id', 'instruction', 'model', 'effort', 'backend', 'status',
                                                            'started', 'duration_s', 'cost_usd', 'mode')} for r in
                              sorted(RUNS.values(), key=lambda r: r.meta.get('started', 0), reverse=True)])


async def get_run(request):
    load_old_runs()
    run = RUNS.get(request.match_info['rid'])
    if run is None:
        raise web.HTTPNotFound()
    return web.json_response({'meta': run.meta, 'steps': run.steps})


async def events(request):
    run = RUNS.get(request.match_info['rid'])
    if run is None:
        raise web.HTTPNotFound()
    resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache'})
    await resp.prepare(request)
    q = asyncio.Queue()
    for st in run.steps:
        q.put_nowait({'type': 'step', 'step': st})
    q.put_nowait({'type': 'meta', 'meta': run.meta})
    run.subs.add(q)
    try:
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=15)
                await resp.write(f'data: {json.dumps(msg, ensure_ascii=False)}\n\n'.encode())
            except asyncio.TimeoutError:
                await resp.write(b': keepalive\n\n')
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    finally:
        run.subs.discard(q)
    return resp


async def export(request):
    load_old_runs()
    run = RUNS.get(request.match_info['rid'])
    if run is None:
        raise web.HTTPNotFound()
    page = export_html(run)
    path = os.path.join(run.dir, 'report.html')
    with open(path, 'w') as f:
        f.write(page)
    return web.Response(text=page, content_type='text/html', headers={
        'Content-Disposition': f'attachment; filename="coffee_agent_{run.id}.html"'})


async def pic(request):
    p = os.path.realpath(request.query.get('p', ''))
    if not p.startswith(os.path.realpath(DATA) + os.sep) or not p.endswith('.jpg') or not os.path.exists(p):
        raise web.HTTPNotFound()
    return web.FileResponse(p, headers={'Cache-Control': 'max-age=86400'})


def main():
    load_old_runs()
    app = web.Application(client_max_size=4 * 1024 * 1024)
    app.add_routes([web.get('/', index), web.get('/api/config', config), web.get('/api/live.jpg', live),
                    web.get('/api/live/ws', live_ws), web.get('/api/scene', scene_info), web.get('/api/costs', costs),
                    web.get('/api/sim/state', sim_state), web.post('/api/sim/reset', sim_reset),
                    web.post('/api/run', start_run), web.post('/api/run/{rid}/stop', stop_run),
                    web.get('/api/runs', list_runs), web.get('/api/run/{rid}', get_run),
                    web.get('/api/run/{rid}/events', events), web.get('/api/run/{rid}/export', export),
                    web.get('/pic', pic), web.get('/api/status', status),
                    web.get('/api/settings', get_settings), web.post('/api/settings', post_settings),
                    web.post('/api/settings/test', test_settings),
                    web.static('/static', os.path.join(HERE, 'static'))])
    app.on_shutdown.append(close_live)
    print(f'[R9] web page http://{A.host}:{A.port}  (simulation {A.sim})', flush=True)
    web.run_app(app, host=A.host, port=A.port, print=None, shutdown_timeout=5)    # open SSE streams end after 5 s


if __name__ == '__main__':
    import sys
    sys.path.insert(0, HERE)
    main()
