"""Anthropic API backend of the R9 page: API key handling and the agent loop (simulation only).

It mirrors OpenarmGUI/openarm/gui/assistant/api_agent.py (read-only):
  * the same key file ~/.openarm/anthropic_api_key (mode 0600), so the page and the lab GUI share one key;
  * a price table checked against the claude-api skill (see PRICES), an estimate that the invoice overrides;
  * a streamed beta request with adaptive thinking, effort, automatic prompt caching, context editing that clears old
    camera pictures after 60k input tokens, and server-side fallbacks for Opus 5.5 and Sonnet 5.5;
  * eager input streaming with our own input check, refusal and max_tokens handling, Chinese error texts.
The tools are the ones the Claude Code path gets, run through sim_server.py: the demo's 13 in the sim mode
(tool_specs.py), the lab's 12 in the real-robot mode (real_specs.py, with the lab's input check and its result
content in the lab's order). The key goes only to the API endpoint. It is never logged, never sent to the browser, never written into
a run record, and every error text is scrubbed of it.
"""
import asyncio
import base64
import os
import stat
from urllib.parse import urlparse

import tool_specs

KEY_FILE = os.environ.get('R9_KEY_FILE', os.path.expanduser('~/.openarm/anthropic_api_key'))
MAX_TOKENS = 16000
MAX_STEPS = 80                 # tool rounds per instruction, a runaway guard (as in the lab GUI)
CLEAR_TRIGGER_TOKENS = 60000
CLEAR_KEEP_TOOL_USES = 4
# $ per million tokens: input, output, cache read, cache write with the 5-minute TTL, cache write with the 1-hour TTL.
# Source: the claude-api skill, model table and prompt-caching economics (cached 2026-11-03), checked 2026-12-04.
# Cache writes cost 1.25x input with the 5-minute TTL and 2x with the 1-hour TTL. Claude Code writes 1-hour entries
# (its stream-json usage splits them, cache_creation.ephemeral_1h_input_tokens), this page's API loop the default
# 5-minute ones. Claude Haiku 5.5 has a long-prompt tier: a request whose prompt (input + cache write + cache read
# tokens) is above 100K tokens is billed at the second row, judged per request. Sonnet 5.5 cache reads are $0.10
# (the lab GUI's table had $0.20). All numbers here are estimates from list prices, the invoice is authoritative.
PRICE_SOURCE = 'claude-api skill model table (cached 2026-11-03), checked 2026-12-04'
PRICES = {   # model id -> rows of (prompt tokens up to, or None for the rest, (in, out, cache read, write 5m, write 1h))
    'claude-opus-5-5': ((None, (4.00, 20.00, 0.20, 5.00, 8.00)),),
    'claude-sonnet-5-5': ((None, (2.00, 10.00, 0.10, 2.50, 4.00)),),
    'claude-haiku-5-5': ((100_000, (0.10, 0.50, 0.01, 0.125, 0.20)),
                         (None, (0.50, 2.50, 0.05, 0.625, 1.00))),
}
FALLBACK_MODELS = {'claude-opus-5-5', 'claude-sonnet-5-5'}   # a declined request is retried server-side


# ------------------------------------------------------------------------------------------------- key handling
def tr(lang, zh, en):
    """Text in the page's language ('en' or Chinese, the default)."""
    return en if lang == 'en' else zh


def mask(key):
    """sk-ant-…abcd. Never more than the first 7 and the last 4 characters."""
    if not key:
        return ''
    return key[:7] + '…' + key[-4:] if len(key) > 16 else '…' + key[-2:]


class KeyStore:
    """Where the key comes from, in this order: entered on the page (memory), the shared key file, ANTHROPIC_API_KEY."""

    def __init__(self, key_file=KEY_FILE):
        self.key_file = key_file
        self.memory = None

    def file_key(self):
        try:
            with open(self.key_file) as f:
                return f.read().strip() or None
        except OSError:
            return None

    @staticmethod
    def env_key():
        return (os.environ.get('ANTHROPIC_API_KEY') or '').strip() or None

    def active(self):
        for source, key in (('memory', self.memory), ('file', self.file_key()), ('env', self.env_key())):
            if key:
                return key, source
        return None, None

    def set(self, key, save_to_disk=False, lang='zh'):
        key = (key or '').strip()
        if not key or any(c.isspace() for c in key) or len(key) < 20:
            raise ValueError(tr(lang, '这不像一个 API key（太短或含空格）', 'this does not look like an API key (too short or with spaces)'))
        self.memory = key
        if save_to_disk:
            d = os.path.dirname(self.key_file)
            os.makedirs(d, mode=0o700, exist_ok=True)
            fd = os.open(self.key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # never world-readable
            with os.fdopen(fd, 'w') as f:
                f.write(key)
            os.chmod(self.key_file, stat.S_IRUSR | stat.S_IWUSR)

    def clear_memory(self):
        self.memory = None

    def status(self):
        key, source = self.active()
        return {'set': bool(key), 'masked': mask(key), 'source': source,
                'source_zh': {'memory': '本次在网页里输入（只在内存里）',
                              'file': '本机文件 ' + self.key_file.replace(os.path.expanduser('~'), '~', 1),
                              'env': '环境变量 ANTHROPIC_API_KEY'}.get(source, '未设置'),
                'source_en': {'memory': 'entered on the page (memory only)',
                              'file': 'local file ' + self.key_file.replace(os.path.expanduser('~'), '~', 1),
                              'env': 'environment variable ANTHROPIC_API_KEY'}.get(source, 'not set'),
                'key_file': self.key_file.replace(os.path.expanduser('~'), '~', 1),
                'key_file_exists': os.path.exists(self.key_file),
                'env_set': bool(self.env_key())}


def scrub(text, key):
    text = str(text)
    return text.replace(key, mask(key)) if key else text


def base_url_host(base_url):
    """What may be shown or stored about a base URL: scheme and host, no user info or path."""
    if not base_url:
        return ''
    u = urlparse(base_url)
    return f'{u.scheme}://{u.hostname}' + (f':{u.port}' if u.port else '')


def check_base_url(base_url, lang='zh'):
    base_url = (base_url or '').strip()
    if not base_url:
        return ''
    u = urlparse(base_url)
    if u.scheme not in ('http', 'https') or not u.hostname:
        raise ValueError(tr(lang, 'base URL 要以 http:// 或 https:// 开头', 'the base URL must start with http:// or https://'))
    return base_url.rstrip('/')


def default_client(key, base_url):
    import anthropic
    return anthropic.AsyncAnthropic(api_key=key, base_url=base_url or None)


# ------------------------------------------------------------------------------------------------- errors, cost
def explain(e, key=None, lang='zh'):
    """Text for an error in the page's language (Chinese as the lab GUI words it, or English). Scrubbed of the key."""
    import anthropic
    if isinstance(e, anthropic.AuthenticationError):
        msg = tr(lang, 'API key 无效（401）：在"API 设置"里重新填写', 'invalid API key (401). Enter it again under "API settings"')
    elif isinstance(e, anthropic.PermissionDeniedError):
        msg = tr(lang, f'这个 key 没有权限（403）：{e.message}', f'this key has no permission (403). {e.message}')
    elif isinstance(e, anthropic.NotFoundError):
        msg = tr(lang, f'模型或地址不存在（404）：{e.message}', f'model or address not found (404). {e.message}')
    elif isinstance(e, anthropic.RateLimitError):
        msg = tr(lang, '请求太频繁或额度用完（429），稍后再试', 'too many requests or quota used up (429), try again later')
    elif isinstance(e, anthropic.BadRequestError):
        msg = tr(lang, f'请求被拒绝（400）：{e.message}', f'request rejected (400). {e.message}')
    elif isinstance(e, anthropic.APIStatusError):
        msg = tr(lang, f'API 出错（{e.status_code}）：{e.message}', f'API error ({e.status_code}). {e.message}')
    elif isinstance(e, anthropic.APIConnectionError):
        msg = tr(lang, '连不上 API 服务器：检查网络或 base URL', 'cannot reach the API server. Check the network or the base URL')
    else:
        msg = f'{type(e).__name__}: {e}'
    return scrub(msg, key)


def _get(obj, name):
    if obj is None:
        return None
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def usage_numbers(usage):
    """Token counts of one response, from an SDK usage object or a plain dict (Claude Code stream-json).
    cache_write_5m / cache_write_1h are None when the usage does not split the cache writes by TTL."""
    split = _get(usage, 'cache_creation')
    return {'input': _get(usage, 'input_tokens') or 0, 'output': _get(usage, 'output_tokens') or 0,
            'cache_read': _get(usage, 'cache_read_input_tokens') or 0,
            'cache_write': _get(usage, 'cache_creation_input_tokens') or 0,
            'cache_write_5m': (_get(split, 'ephemeral_5m_input_tokens') or 0) if split is not None else None,
            'cache_write_1h': (_get(split, 'ephemeral_1h_input_tokens') or 0) if split is not None else None}


def price_row(model, prompt_tokens):
    """(in, out, cache read, write 5m, write 1h) $/MTok for one request of that prompt size, None if unknown."""
    rows = PRICES.get(model)
    if not rows:
        return None
    for limit, row in rows:
        if limit is None or prompt_tokens <= limit:
            return row
    return rows[-1][1]


def request_cost(model, usage, default_ttl='5m'):
    """Dollars for one response at list prices. An estimate, the invoice is authoritative. default_ttl is the cache
    TTL assumed when the usage does not split its cache writes ('5m' for this page's API loop, '1h' for Claude Code)."""
    n = usage_numbers(usage)
    row = price_row(model, n['input'] + n['cache_read'] + n['cache_write'])
    if row is None:
        return 0.0
    p_in, p_out, p_read, p_w5, p_w1 = row
    if n['cache_write_5m'] is None:
        w5, w1 = (n['cache_write'], 0) if default_ttl == '5m' else (0, n['cache_write'])
    else:
        w5, w1 = n['cache_write_5m'], n['cache_write_1h']
        rest = n['cache_write'] - w5 - w1             # a split that does not add up: the rest at the default TTL
        if rest > 0:
            w5, w1 = (w5 + rest, w1) if default_ttl == '5m' else (w5, w1 + rest)
    return (n['input'] * p_in + n['output'] * p_out + n['cache_read'] * p_read + w5 * p_w5 + w1 * p_w1) / 1e6


def turn_record(turn, usage, cost):
    """What a step card shows for one model response."""
    n = usage_numbers(usage)
    return {'turn': turn, 'tokens': {k: n[k] for k in ('input', 'cache_read', 'cache_write', 'output')},
            'cost_usd': round(cost, 8)}


def budget_text(lang, cost, budget):
    return tr(lang, f'估算费用 ${cost:.4f} 超过了本次运行的预算 ${budget:.4f}，已停止（和点"停止"一样）。',
              f'The estimated cost of ${cost:.4f} passed the budget of ${budget:.4f} for this run, so the run was '
              f'stopped (as with the Stop button).')


def _specs(mode):
    if mode == 'real':
        import real_specs
        return real_specs
    return tool_specs


def api_tools(mode='sim'):
    """The tools of the Claude Code path as API tool definitions: the demo's 13 (sim mode) or the lab's 12 (real
    mode, as the lab's API route builds them from its MCP server)."""
    return [{'name': t['name'], 'description': t['description'], 'input_schema': t['inputSchema'],
             'eager_input_streaming': True} for t in _specs(mode).TOOLS]


async def test_connection(key, base_url='', model='', client_factory=default_client, lang='zh'):
    """Checks a key with the models list (GET /v1/models), which costs no tokens."""
    if not key:
        return {'ok': False, 'message': tr(lang, '还没有 API key：先在上面填入，或设置环境变量 ANTHROPIC_API_KEY',
                                           'no API key yet. Enter one above or set ANTHROPIC_API_KEY')}
    try:
        client = client_factory(key, base_url)
        ids = []
        async for m in client.models.list():
            ids.append(m.id)
            if len(ids) >= 200:
                break
        if lang == 'en':
            msg = f'Connected. This key works and sees {len(ids)} models'
            if model:
                msg += f', including {model}' if model in ids else f', but {model} is not in the list'
            return {'ok': True, 'message': msg + '. The test used no tokens.'}
        msg = f'连接成功，这个 key 可以用，能看到 {len(ids)} 个模型'
        if model:
            msg += f'，包括 {model}' if model in ids else f'，但列表里没有 {model}'
        return {'ok': True, 'message': msg + '。测试没有消耗 token。'}
    except Exception as e:
        return {'ok': False, 'message': explain(e, key, lang)}


# ------------------------------------------------------------------------------------------------- agent loop
class ApiAgent:
    """One instruction through the Messages API. Steps go to run.push in the page's step format."""

    def __init__(self, run, key, base_url, model, effort, system, sim_call, client_factory=default_client,
                 max_steps=MAX_STEPS, mode='sim', harness=None):
        self.run, self.key, self.base_url = run, key, base_url
        self.model, self.effort, self.system = model, effort, system
        self.sim_call, self.client_factory, self.max_steps = sim_call, client_factory, max_steps
        self.mode = mode
        self.specs = _specs(mode)
        self.tools = api_tools(mode)
        self.check = self.specs.check_args
        if harness is not None:              # real mode: the harness tools that its switches turn on (harness_real.py)
            self.tools += [{'name': t['name'], 'description': t['description'], 'input_schema': t['inputSchema'],
                            'eager_input_streaming': True} for t in harness.tool_specs()]
            self.check = harness.check_args
        self.schemas = {t['name']: t['input_schema'] for t in self.tools}
        self.messages = [{'role': 'user', 'content': run.meta['instruction']}]
        self.tokens = {'input': 0, 'cache_read': 0, 'cache_write': 0, 'output': 0}
        self.cost, self.turns, self.calls, self.final_text = 0.0, 0, 0, ''
        self.meta = getattr(run, 'meta', None) or {}
        self.lang = self.meta.get('lang', 'zh')
        self.budget = self.meta.get('budget_usd')

    def _live(self):
        """Running totals for the page, after every model response."""
        self.meta['live'] = {'tokens': dict(self.tokens), 'cost_estimate_usd': round(self.cost, 8), 'turns': self.turns}
        notify = getattr(self.run, 'notify_meta', None)
        if notify:
            notify()

    def _params(self):
        betas = ['context-management-2025-06-27']
        extra = {}
        if self.model in FALLBACK_MODELS:
            betas.append('server-side-fallback-2026-07-01')
            extra['fallbacks'] = 'default'
        return dict(model=self.model, max_tokens=MAX_TOKENS, system=self.system, tools=self.tools,
                    messages=self.messages, output_config={'effort': self.effort},
                    thinking={'type': 'adaptive', 'display': 'summarized'},
                    cache_control={'type': 'ephemeral'}, betas=betas,
                    context_management={'edits': [{
                        'type': 'clear_tool_uses_20250919',
                        'trigger': {'type': 'input_tokens', 'value': CLEAR_TRIGGER_TOKENS},
                        'keep': {'type': 'tool_uses', 'value': CLEAR_KEEP_TOOL_USES},
                        'clear_at_least': {'type': 'input_tokens', 'value': CLEAR_TRIGGER_TOKENS // 3},
                    }]}, **extra)

    def _push(self, kind, text, **kw):
        step = {'kind': kind, 't': self.run.t(), 'text': scrub(text, self.key), **kw}
        self.run.push(step)
        return step

    async def run_loop(self):
        """Returns the run status: done, stopped, refused, error or max_steps."""
        status = 'done'
        via = base_url_host(self.base_url) if self.base_url else ''
        self._push('start', tr(self.lang, f'Anthropic API：模型 {self.model}，思考强度 {self.effort}，工具 {len(self.tools)} 个'
                               + (f'，经由 {via}' if via else ''),
                               f'Anthropic API: model {self.model}, effort {self.effort}, {len(self.tools)} tools'
                               + (f', via {via}' if via else '')))
        try:
            client = self.client_factory(self.key, self.base_url)
            json_retries = 0
            for _ in range(self.max_steps):
                try:
                    async with client.beta.messages.stream(**self._params()) as stream:
                        async for _event in stream:
                            pass
                        response = await stream.get_final_message()
                except ValueError:           # tool input the SDK could not parse at all: ask for the turn again
                    json_retries += 1
                    if json_retries > 2:
                        raise
                    continue
                json_retries = 0
                self.turns += 1
                u = response.usage
                for k, name in (('input', 'input_tokens'), ('cache_read', 'cache_read_input_tokens'),
                                ('cache_write', 'cache_creation_input_tokens'), ('output', 'output_tokens')):
                    self.tokens[k] += getattr(u, name, 0) or 0
                served = getattr(response, 'model', None)       # a server-side fallback bills at its own model
                c = request_cost(served if served in PRICES else self.model, u)
                self.cost += c
                turn = turn_record(self.turns, u, c)
                self._live()
                said = []
                for b in response.content:
                    if b.type == 'thinking' and (getattr(b, 'thinking', '') or '').strip():
                        said.append(self._push('think', b.thinking.strip()))
                    elif b.type == 'text' and b.text.strip():
                        said.append(self._push('say', b.text.strip()))
                        self.final_text = b.text.strip()
                if self.budget and self.cost > self.budget:   # stop before running this response's tool calls
                    self.meta['stop_reason'] = 'budget'
                    step = self._push('error', budget_text(self.lang, self.cost, self.budget))
                    (said[-1] if said else step)['turn_cost'] = turn
                    self.run.push(said[-1] if said else step)
                    return 'stopped'
                if response.stop_reason == 'refusal':
                    self._push('error', tr(self.lang, '模型拒绝了这个请求（安全策略），本轮没有执行任何动作',
                                           'the model refused this request (safety policy). Nothing was done in this turn'))
                    return 'refused'
                tool_uses = [b for b in response.content if b.type == 'tool_use']
                if not tool_uses and said:                    # the cost of this response goes on its last card
                    said[-1]['turn_cost'] = turn
                    self.run.push(said[-1])
                if response.stop_reason == 'max_tokens' and tool_uses:
                    self._push('error', tr(self.lang, '回复被截断，工具指令不完整，没有执行',
                                           'the reply was cut off, the tool call was incomplete and was not run'))
                    return 'error'
                self.messages.append({'role': 'assistant', 'content': response.content})
                if response.stop_reason == 'pause_turn':
                    continue
                if not tool_uses:
                    return status
                results = []
                for k, b in enumerate(tool_uses):                 # the first tool card carries the response's cost
                    results.append(await self._call(b, turn if k == 0 else {'same_turn': turn['turn']}))
                self.messages.append({'role': 'user', 'content': results})
            self._push('error', tr(self.lang, f'连续执行了 {self.max_steps} 轮还没结束，已暂停',
                                   f'not finished after {self.max_steps} turns, paused'))
            return 'max_steps'
        except asyncio.CancelledError:
            self._push('error', tr(self.lang, '已停止', 'stopped'))
            raise
        except Exception as e:
            self._push('error', explain(e, self.key, self.lang))
            return 'error'

    async def _call(self, block, turn=None):
        """Run one tool call through the simulation. Always returns a tool_result."""
        args = block.input if isinstance(block.input, dict) else {}
        step = {'kind': 'tool', 't': self.run.t(), 'name': block.name, 'args': args, 'status': 'running',
                'tool_use_id': block.id}
        if turn:
            step['turn_cost' if 'turn' in turn else 'turn_same'] = turn if 'turn' in turn else turn['same_turn']
        self.run.push(step)
        result = {'type': 'tool_result', 'tool_use_id': block.id}
        err = self.check(block.name, block.input) if isinstance(block.input, dict) else 'not a JSON object'
        if err:
            step.update(status='error', result=tr(self.lang, f'参数不合法，没有执行：{err}', f'invalid arguments, not run: {err}'),
                        pictures={}, t_end=self.run.t())
            self.run.push(step)
            return {**result, 'is_error': True, 'content': f'INVALID_JSON: {err}'}
        self.calls += 1
        res = await self.sim_call(block.name, args, self.calls)

        def image(path):
            try:
                with open(path, 'rb') as f:
                    return {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg',
                                                        'data': base64.b64encode(f.read()).decode()}}
            except OSError:
                return None
        if self.mode == 'real' and res.get('content') is not None:
            # the lab's parts in the lab's order (api_agent.tool_result_content), nothing else
            content = []
            for part in res['content']:
                blk = image(part.get('path', '')) if part.get('type') == 'image' else \
                    {'type': 'text', 'text': part.get('text', '') or '(no output)'}
                if blk:
                    content.append(blk)
            content = content or [{'type': 'text', 'text': '(no output)'}]
            is_error = bool(res.get('invalid'))       # the lab's tools answer a refusal with text, not an error
        else:
            content = [{'type': 'text', 'text': res.get('text', '') or '(no output)'}]
            content += [b for b in (image(p) for p in res.get('inline', [])) if b]
            is_error = not res.get('ok')
        ok = bool(res.get('ok'))
        step.update(status='ok' if ok else 'error', result=res.get('text', ''), pictures=res.get('pictures') or {},
                    t_end=self.run.t())
        if res.get('truth') is not None:
            step['truth'] = res['truth']            # for the page and the record only
        self.run.push(step)
        return {**result, 'content': content, 'is_error': is_error}

    def summary(self):
        return {'num_turns': self.turns, 'cost_usd': round(self.cost, 6), 'cost_is_estimate': True,
                'cost_estimate_usd': round(self.cost, 8), 'price_source': PRICE_SOURCE,
                'tokens': dict(self.tokens), 'result_text': self.final_text, 'tool_calls': self.calls}
