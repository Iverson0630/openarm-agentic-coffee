#!/usr/bin/env python3
"""LLM cost and time estimate for one pass over a held-out set with the general harness (phase 3, no model calls).

    python llm_estimate_general.py --v2 <llm_pass_v2 folder> --floor <scripted folder> [<folder> ...] [--out file.json]

Unit costs come from the second LLM pass (Claude Code, claude-sonnet-5-5, effort low, compiled skills): a least-squares
line cost = a + b * responses over its 15 runs, and the model time per response. The number of responses per task
type is taken from the scripted floor on the held-out set (its skill calls) plus the calls an agent adds (a look at
the start, the scene card, the final answer), from that number (an agent that does what the floor does) to twice it
(an agent that recovers once or twice, as in pass v2). The general prompt is longer than pass v2's (scene card and
general skill texts); the first response of a run is raised by the extra prompt tokens at the cache-write price.
"""
import collections
import json
import os
import statistics
import sys

import numpy as np

EXTRA_CALLS = 3                 # look at the start, scene_card, final answer
NOMINAL_CALLS = {'move': 2, 'scale': 2, 'press': 1, 'coffee': 6, 'serve': 6}   # pick, place, press, wait, pick, place
NOMINAL_ROBOT_S = {'move': 18.0, 'scale': 20.0, 'press': 6.0, 'coffee': 60.0, 'serve': 60.0}   # used only when no floor
                                                                                                # run reached the goal
# Prices fitted exactly (residual 2e-16 USD) from the 15 runs of pass v2 (stream.jsonl modelUsage: input, output,
# cache read, cache write tokens against costUSD): input 2.00, output 10.00, cache read 0.10, cache write 4.00 USD per
# million tokens (Claude Code writes the 1-hour cache).
CACHE_WRITE_USD_PER_MTOK = 4.00
CACHE_READ_USD_PER_MTOK = 0.10
EXTRA_PROMPT_TOKENS = 350       # general system prompt plus harness tool texts are 1348 characters longer than pass
                                # v2's (12807 against 11459), about 4 characters a token
SCENE_CARD_PICTURE_TOKENS = 3840   # five 960 x 600 reference pictures, width x height / 750 each


def args_list(flag):
    a = sys.argv[1:]
    if flag not in a:
        return []
    out = []
    for x in a[a.index(flag) + 1:]:
        if x.startswith('--'):
            break
        out.append(x)
    return out


def main():
    v2 = args_list('--v2')[0]
    floors = args_list('--floor')
    out = (args_list('--out') or [None])[0]
    rows = [json.loads(line) for line in open(os.path.join(v2, 'results.jsonl'))]
    t = np.array([r['turns'] for r in rows], float)
    c = np.array([r['cost_usd'] for r in rows], float)
    b, a = np.polyfit(t, c, 1)
    model_s_per_turn = float(np.median([r['split']['model_s'] / max(1, r['turns']) for r in rows]))
    calls = collections.defaultdict(list)       # from runs that reached the goal (a whole flow); the task's
    robot = collections.defaultdict(list)       # nominal flow when none did
    for f in floors:
        for line in open(os.path.join(f, 'results.jsonl')):
            r = json.loads(line)
            if not r.get('success'):
                continue
            n = sum(1 for _ in open(os.path.join(r['run_dir'], 'tool_calls.jsonl')))
            calls[r['task']].append(n)
            robot[r['task']].append(r['split']['robot_s'])
    source = {}
    for task, n in NOMINAL_CALLS.items():
        source[task] = 'floor runs that reached the goal' if calls[task] else 'nominal flow (no floor run reached it)'
        if not calls[task]:
            calls[task], robot[task] = [n], [NOMINAL_ROBOT_S[task]]
    mix = collections.Counter()
    for line in open(os.path.join(floors[0], 'results.jsonl')):
        mix[json.loads(line)['task']] += 1
    extra_tok = EXTRA_PROMPT_TOKENS + SCENE_CARD_PICTURE_TOKENS
    first_extra = extra_tok * CACHE_WRITE_USD_PER_MTOK / 1e6        # written once, read again by every later response
    per_task, lo_sum, hi_sum, lo_t, hi_t = {}, 0.0, 0.0, 0.0, 0.0
    for task, n in sorted(mix.items()):
        base = statistics.median(calls[task]) + EXTRA_CALLS
        lo_r, hi_r = base, 2 * base
        lo_c = a + b * lo_r + first_extra + extra_tok * CACHE_READ_USD_PER_MTOK / 1e6 * (lo_r - 1)
        hi_c = a + b * hi_r + first_extra + extra_tok * CACHE_READ_USD_PER_MTOK / 1e6 * (hi_r - 1)
        rt = statistics.median(robot[task])
        per_task[task] = {'layouts': n, 'responses': [round(lo_r, 1), round(hi_r, 1)],
                          'usd_per_run': [round(lo_c, 3), round(hi_c, 3)],
                          'completion_s_if_success': [round(lo_r * model_s_per_turn + rt, 1),
                                                      round(hi_r * model_s_per_turn + rt, 1)],
                          'floor_robot_s_median': round(rt, 2), 'source': source.get(task)}
        lo_sum += n * lo_c
        hi_sum += n * hi_c
        lo_t += n * (lo_r * model_s_per_turn + rt)
        hi_t += n * (hi_r * model_s_per_turn + rt)
    rep = {'fit': {'usd_a': round(float(a), 4), 'usd_per_response': round(float(b), 4),
                   'model_s_per_response': round(model_s_per_turn, 2), 'from': v2},
           'first_response_extra_usd': round(first_extra, 4), 'per_task': per_task,
           'one_pass_usd': [round(lo_sum, 2), round(hi_sum, 2)],
           'one_pass_completion_s_sum': [round(lo_t), round(hi_t)], 'floors': floors}
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    if out:
        with open(out, 'w') as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
