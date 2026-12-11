#!/usr/bin/env python3
"""MCP server (stdio) named "openarm" for the SIMULATED coffee demo. Standard library only.

Claude Code starts it from the run's mcp.json. Every tool call goes to sim_server.py on 127.0.0.1, never to the
robot. Calls are logged to <run dir>/tool_calls.jsonl.

    python3 openarm_sim_mcp.py --sim http://127.0.0.1:8771 --run-dir DIR [--mode sim|real]

--mode sim (default): the demo's 13 tools (tool_specs.py). Replies carry the tool text, the agent's pictures inline
(JPEG) and one line "[page pictures] ..." with the full-size pictures of every camera, which the web page shows.
--mode real: the lab's 12 tools (real_specs.py, parsed from OpenarmGUI openarm_mcp.py), plus the harness tools that
--harness '<json>' switches on (harness_real.py: skills, ledger, checker, picture settings). Every call goes through
harness_real.HarnessSession, which forwards the lab's tools and measures the time of each call (wall time, simulated
time inside the robot tools, checker model time). Replies are the lab's parts in the lab's order (text, caption,
picture, ...). Nothing else goes to the model: the page's pictures and the ground truth are only written to
tool_calls.jsonl, where web_app.py picks them up. As in the lab's server, a refused call is a normal reply that starts
with NOT DONE / NOT AVAILABLE, and only invalid arguments are an MCP error. The lab's INSTRUCTIONS go into the system
prompt (web_app.py), so the server's own instructions are empty in this mode.
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

ap = argparse.ArgumentParser()
ap.add_argument('--sim', default='http://127.0.0.1:8771')
ap.add_argument('--run-dir', default='.')
ap.add_argument('--mode', default='sim', choices=('sim', 'real'))
ap.add_argument('--harness', default='{}', help='real mode: harness switches as JSON (harness_real.py)')
a = ap.parse_args()
N = [0]
SESSION = None

if a.mode == 'real':
    import harness_real  # noqa: E402
    import real_specs as SPECS  # noqa: E402
    SESSION = harness_real.HarnessSession(json.loads(a.harness or '{}'), a.sim, a.run_dir,
                                          tag_prefix=os.path.basename(os.path.abspath(a.run_dir)))
    TOOLS = [{'name': t['name'], 'description': t['description'], 'inputSchema': t['inputSchema'],
              'annotations': t['annotations']} for t in SPECS.TOOLS] + SESSION.tool_specs()
    INSTRUCTIONS = ''
else:
    import tool_specs as SPECS  # noqa: E402
    TOOLS = SPECS.TOOLS
    INSTRUCTIONS = SPECS.INSTRUCTIONS


def send(msg):
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def sim_call(name, args):
    N[0] += 1
    tag = f"{os.path.basename(os.path.abspath(a.run_dir))}_{N[0]:03d}_{name}"
    body = {'name': name, 'args': args, 'tag': tag, 'mode': a.mode}
    req = urllib.request.Request(a.sim + '/tool', data=json.dumps(body).encode(),
                                 method='POST', headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return {'ok': False, 'text': f'NOT AVAILABLE: the simulation does not answer ({e})', 'pictures': {}, 'inline': []}


def _image_block(path):
    try:
        with open(path, 'rb') as f:
            return {'type': 'image', 'data': base64.b64encode(f.read()).decode(), 'mimeType': 'image/jpeg'}
    except OSError:
        return None


def call_tool(name, args):
    t0 = time.time()
    if SESSION is not None:
        N[0] += 1
        res = SESSION.call(name, args, N[0])
    else:
        res = sim_call(name, args)
    pics = res.get('pictures') or {}
    if a.mode == 'real' and res.get('content') is not None:
        content = []
        for part in res['content']:
            if part.get('type') == 'image':
                blk = _image_block(part.get('path', ''))
                if blk:
                    content.append(blk)
            else:
                content.append({'type': 'text', 'text': part.get('text', '')})
        is_error = bool(res.get('invalid'))
    else:
        content = [{'type': 'text', 'text': res.get('text', '')}]
        for path in res.get('inline', []):
            blk = _image_block(path)
            if blk:
                content.append(blk)
        if pics:
            content.append({'type': 'text', 'text': '[page pictures] ' + json.dumps(pics)})
        is_error = not res.get('ok', False)
    try:
        rec = {'t': round(t0, 3), 'wall_s': round(time.time() - t0, 3), 'n': N[0], 'name': name, 'args': args,
               'ok': res.get('ok'), 'text': res.get('text'), 'pictures': pics, 'sim_time_s': res.get('sim_time_s'),
               'mode': a.mode, 'sim_t_start': res.get('sim_t_start'), 'sim_t_end': res.get('sim_t_end'),
               'sim_dt': res.get('sim_dt'), 'checker_s': res.get('checker_s'), 'checker_usd': res.get('checker_usd'), 'inner': res.get('inner')}
        if res.get('truth') is not None:
            rec['truth_hidden_from_model'] = res['truth']
        with open(os.path.join(a.run_dir, 'tool_calls.jsonl'), 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    except OSError:
        pass
    return {'content': content, 'isError': is_error}


def main():
    names = [t['name'] for t in TOOLS]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        method, mid = msg.get('method'), msg.get('id')
        params = msg.get('params') or {}
        if method == 'initialize':
            result = {'protocolVersion': params.get('protocolVersion', '2025-06-18'),
                      'capabilities': {'tools': {'listChanged': False}},
                      'serverInfo': {'name': 'openarm-sim' if a.mode == 'sim' else 'openarm-sim-real', 'version': '0.2'}}
            if INSTRUCTIONS:
                result['instructions'] = INSTRUCTIONS
            send({'jsonrpc': '2.0', 'id': mid, 'result': result})
        elif method == 'tools/list':
            send({'jsonrpc': '2.0', 'id': mid, 'result': {'tools': TOOLS}})
        elif method == 'tools/call':
            name, args = params.get('name'), params.get('arguments') or {}
            if name not in names:
                send({'jsonrpc': '2.0', 'id': mid, 'result': {
                    'content': [{'type': 'text', 'text': f'unknown tool {name}'}], 'isError': True}})
            else:
                send({'jsonrpc': '2.0', 'id': mid, 'result': call_tool(name, args)})
        elif method == 'ping':
            send({'jsonrpc': '2.0', 'id': mid, 'result': {}})
        elif mid is not None and not str(method).startswith('notifications/'):
            send({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': f'method not found: {method}'}})


if __name__ == '__main__':
    main()
