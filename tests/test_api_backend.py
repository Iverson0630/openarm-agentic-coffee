#!/usr/bin/env python3
"""Offline tests of the Anthropic API backend (no API key, no network to Anthropic, no Claude Code, no simulation).

    python tests/test_api_backend.py

A mocked SDK client stands in for the API, a fake tool call for the simulation, a temporary file for
~/.openarm/anthropic_api_key, and a local HTTP server for the models endpoint (real SDK request path through base URL).
The web app is driven in-process with aiohttp's test client, so the running page on 8780 is not touched.
"""
import asyncio
import json
import os
import stat
import sys
import tempfile

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
TMP = tempfile.mkdtemp(prefix='r9_api_test_')
os.environ['R9_KEY_FILE'] = os.path.join(TMP, 'openarm', 'anthropic_api_key')
os.environ.pop('ANTHROPIC_API_KEY', None)
sys.path.insert(0, HERE)
sys.argv = ['web_app.py', '--port', '0', '--sim', 'http://127.0.0.1:9']     # nothing listens on port 9

import anthropic  # noqa: E402
import httpx2  # noqa: E402
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from anthropic.types.beta import (BetaMessage, BetaTextBlock, BetaThinkingBlock, BetaToolUseBlock,  # noqa: E402
                                  BetaUsage)

import api_backend as AB  # noqa: E402
import web_app as W  # noqa: E402

FAKE_KEY = 'sk-ant-api03-TESTONLY-' + 'x' * 40 + 'WXYZ'
RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond)))
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail and not cond else ''))


# ---------------------------------------------------------------------------------------------- mocks
def msg(content, stop, usage=(100, 20, 0, 0)):
    return BetaMessage.model_construct(
        id='msg_test', type='message', role='assistant', model='claude-haiku-5-5', content=content,
        stop_reason=stop, stop_sequence=None,
        usage=BetaUsage.model_construct(input_tokens=usage[0], output_tokens=usage[1],
                                        cache_read_input_tokens=usage[2], cache_creation_input_tokens=usage[3]))


class FakeStream:
    def __init__(self, response, delay=0.0, error=None):
        self.response, self.delay, self.error = response, delay, error

    async def __aenter__(self):
        if self.error:
            raise self.error
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.delay:
            await asyncio.sleep(self.delay)
            self.delay = 0
        raise StopAsyncIteration

    async def get_final_message(self):
        return self.response


class FakeClient:
    """Plays a script of responses, records the request parameters."""

    def __init__(self, script, delay=0.0, error=None):
        self.script, self.delay, self.error, self.requests = list(script), delay, error, []
        outer = self

        class Messages:
            def stream(self, **params):
                outer.requests.append(params)
                return FakeStream(outer.script.pop(0) if outer.script else None, outer.delay, outer.error)

        class Beta:
            messages = Messages()

        self.beta = Beta()


class FakeRun:
    def __init__(self, instruction):
        self.meta = {'instruction': instruction, 'model': 'claude-haiku-5-5', 'effort': 'low'}
        self.steps = []

    def t(self):
        return 0.0

    def push(self, step):
        if 'i' not in step:
            step['i'] = len(self.steps)
            self.steps.append(step)


async def fake_sim(name, args, n):
    return {'ok': True, 'text': f'MOCK {name} reply: mug_red on the table', 'pictures': {}, 'inline': []}


def auth_error():
    req = httpx2.Request('POST', 'https://api.anthropic.com/v1/messages')
    return anthropic.AuthenticationError('invalid x-api-key', response=httpx2.Response(401, request=req),
                                         body={'type': 'error', 'error': {'type': 'authentication_error',
                                                                          'message': 'invalid x-api-key'}})


# ---------------------------------------------------------------------------------------------- tests
def test_keys():
    ks = AB.KeyStore()
    check('no key at start (no file, no env)', ks.active() == (None, None))
    try:
        ks.set('short')
        check('short key refused', False)
    except ValueError as e:
        check('short key refused with a Chinese message', '太短' in str(e))
    ks.set(FAKE_KEY, save_to_disk=True)
    mode = stat.S_IMODE(os.stat(AB.KEY_FILE).st_mode)
    check('key file written with mode 0600', mode == 0o600, oct(mode))
    check('key file holds the key', open(AB.KEY_FILE).read() == FAKE_KEY)
    st = ks.status()
    check('status shows only the masked key', st['masked'] == 'sk-ant-…WXYZ' and FAKE_KEY not in json.dumps(st))
    ks.clear_memory()
    check('after clearing memory the file key is used', ks.active() == (FAKE_KEY, 'file'))
    os.remove(AB.KEY_FILE)
    os.environ['ANTHROPIC_API_KEY'] = FAKE_KEY
    check('ANTHROPIC_API_KEY is honoured', ks.active() == (FAKE_KEY, 'env'))
    os.environ.pop('ANTHROPIC_API_KEY')
    check('base URL host drops user info and path',
          AB.base_url_host('https://user:pw@gw.example.com:8443/v1') == 'https://gw.example.com:8443')


async def test_loop():
    script = [msg([BetaThinkingBlock.model_construct(type='thinking', thinking='I should look first.', signature='s'),
                   BetaTextBlock.model_construct(type='text', text='我先看看桌上有什么。'),
                   BetaToolUseBlock.model_construct(type='tool_use', id='toolu_1', name='find_objects', input={})],
                  'tool_use', usage=(1000, 50, 0, 2000)),
              msg([BetaToolUseBlock.model_construct(type='tool_use', id='toolu_2', name='pick', input={'object': 'cup'})],
                  'tool_use', usage=(10, 30, 3000, 0)),
              msg([BetaTextBlock.model_construct(type='text', text='红杯在桌上，任务完成。')], 'end_turn',
                  usage=(10, 40, 3100, 0))]
    client = FakeClient(script)
    run = FakeRun('看看桌上有什么')
    agent = AB.ApiAgent(run, FAKE_KEY, '', 'claude-haiku-5-5', 'low', 'SYSTEM', fake_sim,
                        client_factory=lambda k, b: client)
    status = await agent.run_loop()
    kinds = [s['kind'] for s in run.steps]
    check('loop ends done', status == 'done', status)
    check('steps: start, think, say, tool, tool, say', kinds == ['start', 'think', 'say', 'tool', 'tool', 'say'], kinds)
    t1, t2 = run.steps[3], run.steps[4]
    check('tool step has name, args, ok status and reply', t1['name'] == 'find_objects' and t1['status'] == 'ok'
          and 'MOCK find_objects' in t1['result'])
    check('invalid tool input is not run and is marked', t2['status'] == 'error' and '参数不合法' in t2['result'])
    p = client.requests[0]
    check('request: 13 tools with the Claude Code schemas', len(p['tools']) == 13 and
          {t['name'] for t in p['tools']} == {t['name'] for t in W.AB.tool_specs.TOOLS})
    check('request: adaptive thinking, effort, eager input streaming, context editing',
          p['thinking']['type'] == 'adaptive' and p['output_config'] == {'effort': 'low'}
          and all(t['eager_input_streaming'] for t in p['tools']) and 'context-management-2025-06-27' in p['betas'])
    check('Haiku gets no fallback, Sonnet/Opus would', 'fallbacks' not in p)
    hist = client.requests[1]['messages']      # the live history: user, assistant, tool results, ...
    check('tool results go back in one user message', hist[2]['role'] == 'user'
          and [b['type'] for b in hist[2]['content']] == ['tool_result'] and hist[2]['content'][0]['tool_use_id'] == 'toolu_1')
    s = agent.summary()
    expect = (1020 * 0.10 + 120 * 0.50 + 6100 * 0.01 + 2000 * 0.125) / 1e6
    check('tokens summed', s['tokens'] == {'input': 1020, 'cache_read': 6100, 'cache_write': 2000, 'output': 120},
          s['tokens'])
    check('cost estimated with the lab price table', abs(s['cost_usd'] - round(expect, 6)) < 1e-9,
          f"{s['cost_usd']} vs {expect}")
    check('no step contains the key', FAKE_KEY not in json.dumps(run.steps, ensure_ascii=False))
    agent2 = AB.ApiAgent(FakeRun('x'), FAKE_KEY, '', 'claude-sonnet-5-5', 'low', 'S', fake_sim,
                         client_factory=lambda k, b: FakeClient([msg([], 'end_turn')]))
    params = agent2._params()
    check('Sonnet 5.5 gets server-side fallbacks', params.get('fallbacks') == 'default'
          and 'server-side-fallback-2026-07-01' in params['betas'])


async def test_refusal_and_auth():
    run = FakeRun('x')
    agent = AB.ApiAgent(run, FAKE_KEY, '', 'claude-haiku-5-5', 'low', 'S', fake_sim,
                        client_factory=lambda k, b: FakeClient([msg([], 'refusal')]))
    check('refusal stops the run with a Chinese message', await agent.run_loop() == 'refused'
          and '拒绝' in run.steps[-1]['text'])
    run = FakeRun('x')
    agent = AB.ApiAgent(run, FAKE_KEY, '', 'claude-haiku-5-5', 'low', 'S', fake_sim,
                        client_factory=lambda k, b: FakeClient([], error=auth_error()))
    status = await agent.run_loop()
    check('invalid key during a run: error step in Chinese', status == 'error' and 'API key 无效' in run.steps[-1]['text'],
          run.steps[-1]['text'])


async def test_stop():
    run = FakeRun('x')
    agent = AB.ApiAgent(run, FAKE_KEY, '', 'claude-haiku-5-5', 'low', 'S', fake_sim,
                        client_factory=lambda k, b: FakeClient([msg([], 'end_turn')], delay=30))
    task = asyncio.create_task(agent.run_loop())
    await asyncio.sleep(0.2)
    task.cancel()
    try:
        await task
        check('stop cancels the request in flight', False)
    except asyncio.CancelledError:
        check('stop cancels the request in flight', run.steps[-1]['text'] == '已停止')


async def test_models_endpoint():
    """Real SDK request path against a local stand-in for GET /v1/models."""
    async def models(request):
        # SDK 2.x sends the key as a bearer token (API version 2026-10-21), older ones as x-api-key
        if request.headers.get('Authorization') != f'Bearer {FAKE_KEY}' and request.headers.get('x-api-key') != FAKE_KEY:
            return web.json_response({'type': 'error', 'error': {'type': 'authentication_error',
                                                                 'message': 'invalid x-api-key'}}, status=401)
        return web.json_response({'data': [{'type': 'model', 'id': 'claude-haiku-5-5', 'display_name': 'Haiku',
                                            'created_at': '2026-01-01T00:00:00Z'}],
                                  'has_more': False, 'first_id': 'claude-haiku-5-5', 'last_id': 'claude-haiku-5-5'})
    app = web.Application()
    app.router.add_get('/v1/models', models)
    srv = TestServer(app, host='127.0.0.1')
    await srv.start_server()
    base = f'http://127.0.0.1:{srv.port}'
    ok = await AB.test_connection(FAKE_KEY, base, 'claude-haiku-5-5')
    check('test connection, valid key: success in Chinese', ok['ok'] and '连接成功' in ok['message'], ok)
    bad = await AB.test_connection('sk-ant-api03-WRONG-' + 'y' * 40, base, 'claude-haiku-5-5')
    check('test connection, invalid key: clear Chinese message', not bad['ok'] and 'API key 无效' in bad['message'], bad)
    none = await AB.test_connection(None, base)
    check('test connection, no key: clear Chinese message', not none['ok'] and '还没有 API key' in none['message'])
    await srv.close()


async def test_web():
    W.DATA = os.path.join(TMP, 'data')                     # run records of the test stay out of data/
    W.KEYS.clear_memory()

    async def fake_tool_call(run, name, args, n):
        return await fake_sim(name, args, n)
    W.sim_tool_call = fake_tool_call
    app = web.Application()
    app.add_routes([web.get('/api/settings', W.get_settings), web.post('/api/settings', W.post_settings),
                    web.post('/api/settings/test', W.test_settings), web.post('/api/run', W.start_run),
                    web.get('/api/run/{rid}', W.get_run), web.get('/api/status', W.status),
                    web.get('/api/run/{rid}/export', W.export), web.post('/api/run/{rid}/stop', W.stop_run)])
    async with TestClient(TestServer(app)) as c:
        st = await (await c.get('/api/settings')).json()
        check('settings: no key, Claude Code backend by default', not st['key']['set'] and st['backend'] == 'claude_code')
        r = await c.post('/api/run', json={'instruction': '做一杯咖啡', 'model': 'claude-haiku-5-5', 'effort': 'low',
                                           'backend': 'api'})
        d = await r.json()
        check('run with API backend and no key: 400 with a Chinese message', r.status == 400 and '还没有设置 API key'
              in d['error'], d)
        r = await c.post('/api/settings', json={'backend': 'api', 'api_key': FAKE_KEY, 'save_to_disk': False,
                                                'base_url': 'ftp://bad'})
        d = await r.json()
        check('bad base URL refused in Chinese', r.status == 400 and 'http://' in d['error'])
        r = await c.post('/api/settings', json={'backend': 'api', 'api_key': FAKE_KEY, 'save_to_disk': False,
                                                'base_url': ''})
        text = await r.text()
        check('saving a key returns only the masked key', r.status == 200 and FAKE_KEY not in text
              and json.loads(text)['key']['masked'] == 'sk-ant-…WXYZ')
        check('memory-only key: no key file written', not os.path.exists(AB.KEY_FILE))
        W.CLIENT_FACTORY['make'] = lambda k, b: FakeClient([
            msg([BetaTextBlock.model_construct(type='text', text='我先找一下物体。'),
                 BetaToolUseBlock.model_construct(type='tool_use', id='toolu_9', name='find_objects', input={})],
                'tool_use'),
            msg([BetaTextBlock.model_construct(type='text', text='完成。')], 'end_turn')])
        r = await c.post('/api/run', json={'instruction': '看看桌上有什么', 'model': 'claude-haiku-5-5', 'effort': 'low',
                                           'backend': 'api'})
        rid = (await r.json())['id']
        for _ in range(50):
            run = await (await c.get(f'/api/run/{rid}')).json()
            if run['meta']['status'] != 'running':
                break
            await asyncio.sleep(0.05)
        m = run['meta']
        check('API run through the web app ends done', m['status'] == 'done' and m['backend'] == 'api', m.get('status'))
        check('API run reports tokens and an estimated cost', m.get('tokens', {}).get('input') == 200
              and m.get('cost_is_estimate') is True and m.get('cost_usd') is not None)
        kinds = [s['kind'] for s in run['steps']]
        check('API run steps in the page format', kinds == ['user', 'start', 'say', 'tool', 'say', 'done'], kinds)
        st = await (await c.get('/api/status')).json()
        check('status endpoint: nothing running afterwards', st['active'] is None)
        exp = await (await c.get(f'/api/run/{rid}/export')).text()
        rec = open(os.path.join(W.DATA, 'runs', rid, 'run.json')).read()
        check('key absent from run record and export', FAKE_KEY not in rec and FAKE_KEY not in exp)
        check('export names the backend and the estimate', 'Anthropic API（按价目表估算）' in exp)
        W.CLIENT_FACTORY['make'] = lambda k, b: FakeClient([], error=auth_error())
        r = await c.post('/api/run', json={'instruction': 'x', 'model': 'claude-haiku-5-5', 'effort': 'low',
                                           'backend': 'api'})
        rid = (await r.json())['id']
        for _ in range(50):
            run = await (await c.get(f'/api/run/{rid}')).json()
            if run['meta']['status'] != 'running':
                break
            await asyncio.sleep(0.05)
        errs = [s['text'] for s in run['steps'] if s['kind'] == 'error']
        check('invalid key in a web run: error step in Chinese', run['meta']['status'] == 'error'
              and any('API key 无效' in e for e in errs), errs)
        W.CLIENT_FACTORY['make'] = lambda k, b: FakeClient([msg([], 'end_turn')], delay=30)
        rid = (await (await c.post('/api/run', json={'instruction': 'x', 'model': 'claude-haiku-5-5', 'effort': 'low',
                                                     'backend': 'api'})).json())['id']
        await asyncio.sleep(0.2)
        stop = await c.post(f'/api/run/{rid}/stop')
        for _ in range(50):
            run = await (await c.get(f'/api/run/{rid}')).json()
            if run['meta']['status'] != 'running':
                break
            await asyncio.sleep(0.05)
        check('stop button ends an API run', stop.status == 200 and run['meta']['status'] == 'stopped',
              run['meta']['status'])


async def main():
    test_keys()
    await test_loop()
    await test_refusal_and_auth()
    await test_stop()
    await test_models_endpoint()
    await test_web()
    n_ok = sum(ok for _, ok in RESULTS)
    print(f'[R9] API TESTS {n_ok}/{len(RESULTS)} passed')
    return n_ok == len(RESULTS)


if __name__ == '__main__':
    sys.exit(0 if asyncio.run(main()) else 1)
