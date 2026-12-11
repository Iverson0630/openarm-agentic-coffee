#!/usr/bin/env python3
"""Offline tests of the cost estimate, the live cost data for the page and the per-run budget. No API key, no network
to Anthropic, no Claude Code, no simulation: nothing is spent.

    python tests/test_costs.py

The Claude Code path is tested by replaying the stream-json events recorded in a real run (if the record is on this
machine) and synthetic events. The API path uses the mocked SDK client of test_api_backend.py.
"""
import asyncio
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')   # the code folder
TMP = tempfile.mkdtemp(prefix='r9_cost_test_')
os.environ['R9_KEY_FILE'] = os.path.join(TMP, 'openarm', 'anthropic_api_key')
os.environ.pop('ANTHROPIC_API_KEY', None)
sys.path.insert(0, HERE)
sys.argv = ['web_app.py', '--port', '0', '--sim', 'http://127.0.0.1:9']

from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from anthropic.types.beta import BetaTextBlock, BetaToolUseBlock, BetaUsage  # noqa: E402

import api_backend as AB  # noqa: E402
import test_api_backend as TA  # noqa: E402  (mocks only, its tests run under __main__)
import web_app as W  # noqa: E402

W.DATA = os.path.join(TMP, 'data')                 # run records of the tests stay out of data/
RECORDED = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures', 'stream_haiku_20261204.jsonl')
RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond)))
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail and not cond else ''))


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


# ---------------------------------------------------------------------------------------------- price table
def test_prices():
    son = AB.price_row('claude-sonnet-5-5', 1000)
    check('Sonnet 5.5 cache read is $0.10 per MTok (was 0.20)', son[2] == 0.10, son)
    check('Opus 5.5 row 4 / 20 / 0.20 / 5.00 / 8.00', AB.price_row('claude-opus-5-5', 10) == (4.00, 20.00, 0.20, 5.00, 8.00))
    check('Haiku 5.5 up to 100K tokens: 0.10 / 0.50 / 0.01 / 0.125 / 0.20',
          AB.price_row('claude-haiku-5-5', 100_000) == (0.10, 0.50, 0.01, 0.125, 0.20))
    check('Haiku 5.5 beyond 100K tokens: 0.50 / 2.50 / 0.05 / 0.625 / 1.00',
          AB.price_row('claude-haiku-5-5', 100_001) == (0.50, 2.50, 0.05, 0.625, 1.00))
    ok = all(close(row[3], 1.25 * row[0]) and close(row[4], 2.0 * row[0])
             for rows in AB.PRICES.values() for _lim, row in rows)
    check('cache writes are 1.25x input (5 min) and 2x input (1 h) in every row', ok)
    check('the price source and date are recorded', '2026-11-03' in AB.PRICE_SOURCE and '2026-12-04' in AB.PRICE_SOURCE)


def test_request_cost():
    u = {'input_tokens': 2, 'cache_creation_input_tokens': 6639, 'cache_read_input_tokens': 0, 'output_tokens': 2,
         'cache_creation': {'ephemeral_5m_input_tokens': 0, 'ephemeral_1h_input_tokens': 6639}}
    check('dict usage with a 1-hour split', close(AB.request_cost('claude-haiku-5-5', u),
                                                  (2 * 0.10 + 2 * 0.50 + 6639 * 0.20) / 1e6))
    sdk = BetaUsage.model_construct(input_tokens=1000, output_tokens=200, cache_read_input_tokens=5000,
                                    cache_creation_input_tokens=3000)
    check('SDK usage without a split: 5-minute writes by default', close(
        AB.request_cost('claude-sonnet-5-5', sdk), (1000 * 2.0 + 200 * 10.0 + 5000 * 0.10 + 3000 * 2.50) / 1e6))
    check('the same usage priced as 1-hour writes when asked', close(
        AB.request_cost('claude-sonnet-5-5', sdk, default_ttl='1h'), (1000 * 2.0 + 200 * 10.0 + 5000 * 0.10 + 3000 * 4.0) / 1e6))
    long = {'input_tokens': 50_000, 'cache_read_input_tokens': 60_000, 'cache_creation_input_tokens': 0, 'output_tokens': 1000}
    check('Haiku long prompt (110K, cache read counted) is billed at the second tier', close(
        AB.request_cost('claude-haiku-5-5', long), (50_000 * 0.50 + 60_000 * 0.05 + 1000 * 2.50) / 1e6))
    edge = {'input_tokens': 40_000, 'cache_read_input_tokens': 60_000, 'cache_creation_input_tokens': 0, 'output_tokens': 0}
    check('exactly 100K prompt tokens stay in the first tier', close(
        AB.request_cost('claude-haiku-5-5', edge), (40_000 * 0.10 + 60_000 * 0.01) / 1e6))
    check('an unknown model costs 0 (shown as unpriced, not guessed)', AB.request_cost('some-other-model', u) == 0.0)


# ---------------------------------------------------------------------------------------------- Claude Code stream
def new_run(lang='en', budget=None):
    run = W.Run('make a coffee', 'claude-haiku-5-5', 'low', lang=lang, budget_usd=budget)
    q = asyncio.Queue()
    run.subs.add(q)
    return run, q


def test_replay_recorded():
    """The record of 2026-12-04 15:15 was made without partial messages: its assistant events carry the usage of each
    response's start. The result event completes the output tokens, and the estimate must then equal Claude Code's own
    total_cost_usd (the price table, 1-hour cache writes and tiers checked against Claude Code's accounting)."""
    if not os.path.exists(RECORDED):
        check('recorded Claude Code stream present (skipped, not on this machine)', True)
        return
    run, q = new_run()
    total, mids, before = None, set(), None
    for line in open(RECORDED):
        ev = json.loads(line)
        if ev.get('type') == 'result':
            total = ev.get('total_cost_usd')
            before = dict(run.meta['live'])
        if ev.get('type') == 'assistant':
            mids.add(ev['message']['id'])
        W.handle_event(run, ev)
    W.finish_message(run)
    est = run.meta.get('cost_estimate_usd')
    check('replay: estimate equals Claude Code total_cost_usd after the result completes the output tokens',
          close(est, total, 1e-8), (est, total))
    check('replay: before the result the live figure counts each response at its start (lower)',
          before['cost_estimate_usd'] < total and run.book.extra_output == 1646 - before['tokens']['output'],
          (before, run.book.extra_output))
    check('replay: prompt token sums equal the run totals (no response missed)',
          before['tokens']['input'] == 22 and before['tokens']['cache_read'] == 132_732
          and before['tokens']['cache_write'] == 19_769, before['tokens'])
    badges = [st['turn_cost'] for st in run.steps if st.get('turn_cost')]
    check('replay: every model response counted once (11 message ids)', run.meta['live']['turns'] == len(mids) == 11,
          (run.meta['live']['turns'], len(mids)))
    check('replay: one cost badge per model response', len(badges) == len(mids) and
          close(sum(b['cost_usd'] for b in badges), before['cost_estimate_usd'], 1e-5), len(badges))
    tool_badged = [st for st in run.steps if st.get('turn_cost') and st['kind'] == 'tool']
    check('replay: responses that called a tool carry the badge on the tool card', len(tool_badged) == 11 - 1,
          len(tool_badged))
    check('replay: a note says the output tokens were completed from the totals', 'completed' in run.meta.get(
        'cost_estimate_note', ''))
    metas = 0
    while not q.empty():
        metas += q.get_nowait().get('type') == 'meta'
    check('replay: the page got a live meta update after every model response', metas >= len(mids), metas)


def test_partial_messages():
    """With --include-partial-messages the message_delta of a response gives its final output tokens."""
    run, _q = new_run()
    start1 = {'input_tokens': 3, 'cache_read_input_tokens': 20_000, 'cache_creation_input_tokens': 800, 'output_tokens': 1,
              'cache_creation': {'ephemeral_5m_input_tokens': 0, 'ephemeral_1h_input_tokens': 800}}
    start2 = {'input_tokens': 2, 'cache_read_input_tokens': 20_800, 'cache_creation_input_tokens': 300, 'output_tokens': 1,
              'cache_creation': {'ephemeral_5m_input_tokens': 0, 'ephemeral_1h_input_tokens': 300}}
    se = lambda e: {'type': 'stream_event', 'event': e, 'parent_tool_use_id': None, 'session_id': 's', 'uuid': 'u'}
    evs = [se({'type': 'message_start', 'message': {'id': 'm1', 'model': 'claude-haiku-5-5', 'usage': start1}}),
           se({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'I look'}})]
    evs += ev_assistant('m1', [{'type': 'text', 'text': 'I look first.'},
                               {'type': 'tool_use', 'id': 'tu1', 'name': 'mcp__openarm__observe', 'input': {}}], start1)
    evs += [se({'type': 'message_delta', 'delta': {'stop_reason': 'tool_use'}, 'usage': {'output_tokens': 500}}),
            se({'type': 'message_stop'}),
            {'type': 'user', 'message': {'content': [{'type': 'tool_result', 'tool_use_id': 'tu1',
                                                      'content': [{'type': 'text', 'text': 'ok'}]}]}},
            se({'type': 'message_start', 'message': {'id': 'm2', 'model': 'claude-haiku-5-5', 'usage': start2}})]
    evs += ev_assistant('m2', [{'type': 'text', 'text': 'Done.'}], start2)
    evs += [se({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 80}}),
            {'type': 'result', 'result': 'Done.', 'num_turns': 2, 'total_cost_usd': 0.0099, 'usage': {'output_tokens': 580}}]
    path = os.path.join(TMP, 'partial_stream.jsonl')
    with open(path, 'w') as f:
        for ev in evs:
            f.write(json.dumps(ev) + '\n')
            W.handle_event(run, ev)
    W.finish_message(run)
    c1 = AB.request_cost('claude-haiku-5-5', {**start1, 'output_tokens': 500}, default_ttl='1h')
    c2 = AB.request_cost('claude-haiku-5-5', {**start2, 'output_tokens': 80}, default_ttl='1h')
    tool = next(st for st in run.steps if st['kind'] == 'tool')
    check('partial messages: the tool card shows the final output tokens of its response',
          tool.get('turn_cost', {}).get('tokens', {}).get('output') == 500, tool.get('turn_cost'))
    check('partial messages: live and final estimate use the final output tokens, nothing to complete',
          close(run.meta['cost_estimate_usd'], c1 + c2, 1e-6) and run.book.extra_output == 0
          and 'cost_estimate_note' not in run.meta, (run.meta.get('cost_estimate_usd'), c1 + c2))
    check('partial messages: text deltas create no steps', len([st for st in run.steps if st['kind'] == 'say']) == 2)
    check('partial messages: an older record is estimated the same way', close(W.estimate_from_stream(path, 'claude-haiku-5-5'),
                                                                                 c1 + c2, 1e-6))


def ev_assistant(mid, blocks, usage, model='claude-haiku-5-5'):
    return [{'type': 'assistant', 'message': {'id': mid, 'model': model, 'content': [b], 'usage': usage}} for b in blocks]


def test_synthetic_stream():
    run, _q = new_run()
    ua = {'input_tokens': 10, 'output_tokens': 100, 'cache_read_input_tokens': 20_000, 'cache_creation_input_tokens': 1000,
          'cache_creation': {'ephemeral_5m_input_tokens': 0, 'ephemeral_1h_input_tokens': 1000}}
    ub = {'input_tokens': 5, 'output_tokens': 50, 'cache_read_input_tokens': 21_000, 'cache_creation_input_tokens': 300,
          'cache_creation': {'ephemeral_5m_input_tokens': 300, 'ephemeral_1h_input_tokens': 0}}
    evs = ev_assistant('msg_A', [{'type': 'text', 'text': 'I look first.'},
                                 {'type': 'tool_use', 'id': 'tu1', 'name': 'mcp__openarm__observe', 'input': {}}], ua)
    evs += [{'type': 'user', 'message': {'content': [{'type': 'tool_result', 'tool_use_id': 'tu1',
                                                      'content': [{'type': 'text', 'text': 'ok'}]}]}}]
    evs += ev_assistant('msg_B', [{'type': 'text', 'text': 'Done.'}], ub)
    evs += [{'type': 'result', 'result': 'Done.', 'num_turns': 2, 'total_cost_usd': 0.0123, 'usage': {}}]
    for ev in evs:
        W.handle_event(run, ev)
    ca, cb = AB.request_cost('claude-haiku-5-5', ua), AB.request_cost('claude-haiku-5-5', ub)
    check('synthetic: two events of one message are counted once', close(run.meta['live']['cost_estimate_usd'], ca + cb, 1e-6),
          run.meta['live'])
    tool = next(st for st in run.steps if st['kind'] == 'tool')
    say_a = next(st for st in run.steps if st.get('text') == 'I look first.')
    say_b = next(st for st in run.steps if st.get('text') == 'Done.' and st['kind'] == 'say')
    check('synthetic: message A badge on its tool card, not on its sentence',
          tool.get('turn_cost', {}).get('turn') == 1 and 'turn_cost' not in say_a)
    check('synthetic: message B (final text) badge on its sentence', say_b.get('turn_cost', {}).get('turn') == 2)
    check('synthetic: both figures kept at the end (estimate and Claude Code total)',
          close(run.meta['cost_estimate_usd'], ca + cb, 1e-6) and run.meta['cost_usd'] == 0.0123)
    check('synthetic: 5-minute and 1-hour writes priced apart',
          close(ca, (10 * 0.10 + 100 * 0.50 + 20_000 * 0.01 + 1000 * 0.20) / 1e6)
          and close(cb, (5 * 0.10 + 50 * 0.50 + 21_000 * 0.01 + 300 * 0.125) / 1e6))


class FakeProc:
    def __init__(self):
        self.returncode, self.terminated = None, 0

    def terminate(self):
        self.terminated += 1


def test_budget_claude_code():
    for lang, word in (('en', 'budget'), ('zh', '预算')):
        run, _q = new_run(lang=lang, budget=0.001)
        run.proc = FakeProc()
        big = {'input_tokens': 10, 'output_tokens': 4000, 'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0}
        for ev in ev_assistant('msg_1', [{'type': 'text', 'text': 'thinking aloud'}], big):   # 4000 x 0.5 = $0.002
            W.handle_event(run, ev)
        for ev in ev_assistant('msg_2', [{'type': 'text', 'text': 'more'}], big):
            W.handle_event(run, ev)
        err = [st for st in run.steps if st['kind'] == 'error']
        check(f'budget ({lang}): Claude Code process stopped once when the estimate passed the budget',
              run.proc.terminated == 1 and run.meta.get('stop_requested') and run.meta.get('stop_reason') == 'budget',
              (run.proc.terminated, run.meta.get('stop_reason')))
        check(f'budget ({lang}): the step list says why', len(err) == 1 and word in err[0]['text'], err)
    run, _q = new_run(budget=None)
    run.proc = FakeProc()
    for ev in ev_assistant('msg_1', [{'type': 'text', 'text': 'x'}], {'input_tokens': 10, 'output_tokens': 400000}):
        W.handle_event(run, ev)
    check('no budget: nothing is stopped', run.proc.terminated == 0 and not run.meta.get('stop_requested'))


async def test_budget_api():
    calls = []

    async def sim(name, args, n):
        calls.append(name)
        return {'ok': True, 'text': 'ok', 'pictures': {}, 'inline': []}

    run = TA.FakeRun('make a coffee')
    run.meta.update(lang='en', budget_usd=0.0015)
    script = [TA.msg([BetaTextBlock.model_construct(type='text', text='First a look.'),
                      BetaToolUseBlock.model_construct(type='tool_use', id='t1', name='find_objects', input={})],
                     'tool_use', usage=(1000, 1000, 0, 0)),             # $0.0001 + $0.0005
              TA.msg([BetaToolUseBlock.model_construct(type='tool_use', id='t2', name='pick', input={'object': 'mug_red'})],
                     'tool_use', usage=(1000, 2000, 0, 0)),             # +$0.0011 -> $0.0017 > budget
              TA.msg([BetaTextBlock.model_construct(type='text', text='never reached')], 'end_turn')]
    agent = AB.ApiAgent(run, TA.FAKE_KEY, '', 'claude-haiku-5-5', 'low', 'system', sim,
                        client_factory=lambda k, b: TA.FakeClient(script))
    status = await agent.run_loop()
    err = [st for st in run.steps if st['kind'] == 'error']
    check('API budget: the run stops as with the stop button', status == 'stopped' and run.meta.get('stop_reason') == 'budget',
          status)
    check("API budget: the response that passed the budget did not run its tool", calls == ['find_objects'], calls)
    check('API budget: the step list says why', err and 'budget' in err[-1]['text'], err)
    live = run.meta.get('live') or {}
    check('API: live totals after every response', close(live.get('cost_estimate_usd'), 0.0017, 1e-9) and live.get('turns') == 2,
          live)
    first_tool = next(st for st in run.steps if st['kind'] == 'tool')
    check('API: the first tool card carries the cost of its response',
          first_tool.get('turn_cost', {}).get('turn') == 1 and close(first_tool['turn_cost']['cost_usd'], 0.0006, 1e-9),
          first_tool.get('turn_cost'))
    s = agent.summary()
    check('API: the summary keeps the estimate and the price source',
          close(s['cost_estimate_usd'], 0.0017, 1e-9) and s['price_source'] == AB.PRICE_SOURCE and s['tool_calls'] == 1)


# ---------------------------------------------------------------------------------------------- totals and settings
def write_run(rid, meta, stream_src=None):
    d = os.path.join(W.DATA, 'runs', rid)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'run.json'), 'w') as f:
        json.dump({'meta': {'id': rid, **meta}, 'steps': []}, f)
    if stream_src:
        shutil.copy(stream_src, os.path.join(d, 'stream.jsonl'))


async def test_totals_and_settings():
    W.RUNS.clear()
    W.COST_CACHE.clear()
    shutil.rmtree(os.path.join(W.DATA, 'runs'), ignore_errors=True)
    old = time.time() - 86400
    write_run('old_estimate', {'backend': 'claude_code', 'model': 'claude-haiku-5-5', 'status': 'done', 'started': old,
                               'cost_estimate_usd': 0.01, 'cost_usd': 0.02})
    write_run('old_api', {'backend': 'api', 'model': 'claude-haiku-5-5', 'status': 'done', 'started': old, 'cost_usd': 0.002})
    expect_stream = 0.0
    if os.path.exists(RECORDED):
        write_run('old_stream', {'backend': 'claude_code', 'model': 'claude-haiku-5-5', 'status': 'done', 'started': old,
                                 'cost_usd': 0.0061}, RECORDED)
        expect_stream = W.estimate_from_stream(RECORDED, 'claude-haiku-5-5')
    write_run('new_live', {'backend': 'claude_code', 'model': 'claude-haiku-5-5', 'status': 'running',
                           'started': time.time() + 1, 'live': {'cost_estimate_usd': 0.0005}})
    write_run('no_cost', {'backend': 'claude_code', 'model': 'claude-haiku-5-5', 'status': 'error', 'started': old})
    app = web.Application()
    app.add_routes([web.get('/api/costs', W.costs), web.get('/api/settings', W.get_settings),
                    web.post('/api/settings', W.post_settings), web.get('/api/run/{rid}/export', W.export)])
    async with TestClient(TestServer(app)) as c:
        d = await (await c.get('/api/costs')).json()
        want_all = 0.01 + 0.002 + expect_stream + 0.0005
        check('totals: all saved runs (estimate, API estimate, recomputed stream, live)',
              close(d['all_runs']['usd'], want_all, 1e-6) and d['all_runs']['unpriced'] == 1, d)
        check('totals: since this web app started counts only the new run',
              close(d['since_start']['usd'], 0.0005, 1e-9) and d['since_start']['runs'] == 1, d['since_start'])
        if expect_stream:
            check('totals: the old run without an estimate is recomputed from its stream (= its Claude Code total)',
                  close(expect_stream, 0.00610632, 1e-7), expect_stream)
        r = await c.post('/api/settings', json={'budget_usd': '0.25', 'lang': 'en'})
        st = await r.json()
        check('settings: budget saved', r.status == 200 and st['budget_usd'] == 0.25, st.get('budget_usd'))
        r = await c.post('/api/settings', json={'budget_usd': '-1', 'lang': 'en'})
        st = await r.json()
        check('settings: a negative budget is refused with a message', r.status == 400 and 'budget' in st.get('error', ''),
              st.get('error'))
        r = await c.post('/api/settings', json={'budget_usd': ''})
        st = await r.json()
        check('settings: an empty budget means none', r.status == 200 and st['budget_usd'] is None)
        exp = await (await c.get('/api/run/old_estimate/export')).text()
        check('export: price-list estimate next to Claude Code\'s own figure', '$0.0100' in exp and '$0.0200' in exp)


async def main():
    test_prices()
    test_request_cost()
    test_replay_recorded()
    test_partial_messages()
    test_synthetic_stream()
    test_budget_claude_code()
    await test_budget_api()
    await test_totals_and_settings()
    n_ok = sum(ok for _, ok in RESULTS)
    print(f'[R9] COST TESTS {n_ok}/{len(RESULTS)} passed')
    shutil.rmtree(TMP, ignore_errors=True)
    return n_ok == len(RESULTS)


if __name__ == '__main__':
    sys.exit(0 if asyncio.run(main()) else 1)
