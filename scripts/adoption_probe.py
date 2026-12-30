#!/usr/bin/env python3
"""Adoption validation probe battery for the TensorFold integration branch.

Pre-registered protocol: evidence/research/tensorfold-integration-adoption-validation-20261231.md
(Kearuga repo). Subcommands: full | smoke | miniexact. Writes one JSON object to stdout.
"""
import json, sys, threading, time
sys.path.insert(0, '/opt/bench/recipe/scripts')
import bench_suite

base = 'http://127.0.0.1:8899'
model = 'kearuga-fitq2'


def design_doc(n, tag):
    sents = []
    for i in range(n):
        sents.append('Point %d of the %s design note describes subsystem %d in detail, covering latency budget, memory layout, verification invariants, and failure handling for stage %d of the pipeline. ' % (i + 1, tag, (i * 7) % 40 + 1, i % 9 + 1))
    return ''.join(sents)


def probe(prompt, thinking, max_tokens, draft=True, seed=None):
    try:
        r = bench_suite.chat_stream(base, model, prompt, thinking, max_tokens,
                                    extra=None if draft else {'draft': False}, seed=seed)
        return {k: r.get(k) for k in ('ct', 'completion_tokens', 'finish', 'text_sha', 'content_sha',
                                      'prompt_tokens', 'cached_tokens', 'ttft_s', 'decode_tok_s', 'e2e_tok_s', 'elapsed_s')}
    except Exception as e:
        return {'exception': repr(e)[:300]}


def exactness_cell(name, prompt, thinking, max_tokens):
    nd = probe(prompt, thinking, max_tokens, draft=False)
    df = probe(prompt, thinking, max_tokens, draft=True)
    ct_nd = nd.get('completion_tokens') or nd.get('ct') or 0
    ct_df = df.get('completion_tokens') or df.get('ct') or 0
    return {
        'nodraft': nd, 'drafted': df,
        'exact': bool(nd.get('text_sha')) and nd.get('text_sha') == df.get('text_sha'),
        'ct_equal': ct_nd == ct_df and ct_nd > 0,
        'ct': ct_nd,
    }


def run_exactness(cells):
    out = {}
    allok = True
    for name, (prompt, thinking, mt) in cells.items():
        c = exactness_cell(name, prompt, thinking, mt)
        c['pass'] = c['exact'] and c['ct_equal']
        allok = allok and c['pass']
        out[name] = c
    return {'cells': out, 'EXACT_PASS': allok}


def cmd_full():
    t0 = time.time()
    res = {'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}

    # ---- exactness matrix E1-E5 ----
    doc_med = design_doc(14, 'medB')
    doc_long = design_doc(60, 'longB')
    cells = {
        'E1_prose': ('Adoption probe E1 nonce-xq7. Explain in one paragraph why batching improves GPU utilization.', False, 128),
        'E2_code': (bench_suite.PROMPTS['code_off'][2], False, 256),
        'E3_math': ('Adoption probe E3 nonce-mz2. A bag holds 5 red and 7 blue marbles. Two marbles are drawn without replacement. What is the exact probability both are blue? Show the reasoning briefly.', True, 256),
        'E4_medium': ('Adoption probe E4 nonce-md4. Read this design note. ' + doc_med + ' In three numbered points, summarize its coverage. Begin with point one.', False, 128),
        'E5_long': ('Adoption probe E5 nonce-lg9. Read this design note. ' + doc_long + ' In five numbered points, summarize the note coverage. Begin with point one.', False, 96),
    }
    res['exactness'] = run_exactness(cells)

    # ---- long context (~7000 tokens in 8192 context) ----
    doc_huge = design_doc(185, 'hugeC')
    r = probe('Adoption probe L1 nonce-hu1. Read this design note. ' + doc_huge + ' Say in one word what it covers.', False, 64)
    r['pass'] = 'exception' not in r and (r.get('completion_tokens') or 0) > 0 and (r.get('prompt_tokens') or 0) >= 6000
    res['longctx'] = {'probe': r, 'LONGCTX_PASS': r['pass'], 'prompt_tokens': r.get('prompt_tokens')}

    # ---- tools (non-stream first, streaming-accumulation fallback) ----
    tool_msgs = [{'role': 'user', 'content': 'Adoption probe T1 nonce-tl3. What is the weather in Paris right now? You must use the available tool.'}]
    tool_defs = [{'type': 'function', 'function': {
        'name': 'get_weather',
        'description': 'Get the current weather in a city',
        'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']},
    }}]
    try:
        tpass = False
        detail = {}
        tcs = []
        mode = 'nonstream'
        try:
            tr = bench_suite.http_json(base + '/v1/chat/completions', {
                'model': model, 'messages': tool_msgs, 'max_tokens': 128, 'temperature': 0.0,
                'stream': False, 'tools': tool_defs, 'tool_choice': 'auto'}, timeout=120)
            msg = (tr.get('choices') or [{}])[0].get('message') or {}
            tcs = msg.get('tool_calls') or []
        except Exception:
            mode = 'stream'
            import urllib.request as _ur
            body = {'model': model, 'messages': tool_msgs, 'max_tokens': 128, 'temperature': 0.0,
                    'stream': True, 'stream_options': {'include_usage': True},
                    'tools': tool_defs, 'tool_choice': 'auto'}
            req = _ur.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            acc = {}
            with _ur.urlopen(req, timeout=120) as resp:
                for raw in resp:
                    line = raw.decode('utf-8', 'replace').strip()
                    if not line.startswith('data:'):
                        continue
                    p = line[5:].strip()
                    if p == '[DONE]':
                        break
                    d = json.loads(p)
                    for ch in d.get('choices', []):
                        for tc in ((ch.get('delta') or {}).get('tool_calls') or []):
                            ix = tc.get('index', 0)
                            slot = acc.setdefault(ix, {'name': '', 'arguments': '', 'id': None})
                            if tc.get('id'):
                                slot['id'] = tc['id']
                            fn = tc.get('function') or {}
                            if fn.get('name'):
                                slot['name'] += fn['name']
                            if fn.get('arguments'):
                                slot['arguments'] += fn['arguments']
            tcs = [{'function': {'name': s['name'], 'arguments': s['arguments']}, 'id': s['id']} for _, s in sorted(acc.items())]
        detail['mode'] = mode
        if tcs:
            fn = (tcs[0].get('function') or {})
            detail['name'] = fn.get('name')
            try:
                args = json.loads(fn.get('arguments') or '{}')
                detail['args'] = args
                tpass = fn.get('name') == 'get_weather' and 'city' in args
            except Exception:
                detail['arguments_raw'] = (fn.get('arguments') or '')[:200]
        res['tools'] = {'pass': tpass, 'detail': detail, 'TOOLS_PASS': tpass}
    except Exception as e:
        res['tools'] = {'pass': False, 'exception': repr(e)[:300], 'TOOLS_PASS': False}

    # ---- SSE shape (thinking stream): raw capture, reasoning/content chunk counts + ordering ----
    try:
        import urllib.request as _ur
        body = {
            'model': model,
            'messages': [{'role': 'user', 'content': 'Adoption probe S1 nonce-sv5. Think briefly: what is 17 times 23?'}],
            'max_tokens': 200, 'temperature': 0.0, 'stream': True,
            'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': True},
        }
        req = _ur.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        n_reason = n_content = 0
        first_kind = last_kind = None
        saw_usage = saw_finish = False
        order = []
        with _ur.urlopen(req, timeout=120) as resp:
            for raw in resp:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                p = line[5:].strip()
                if p == '[DONE]':
                    break
                d = json.loads(p)
                if d.get('usage'):
                    saw_usage = True
                for ch in d.get('choices', []):
                    if ch.get('finish_reason'):
                        saw_finish = True
                    delta = ch.get('delta') or {}
                    kind = None
                    if delta.get('reasoning_content'):
                        n_reason += 1
                        kind = 'r'
                    if delta.get('content'):
                        n_content += 1
                        kind = 'c' if kind is None else kind + '+c'
                    if kind:
                        if first_kind is None:
                            first_kind = kind
                        last_kind = kind
                        if not order or order[-1] != kind:
                            order.append(kind)
        sse_ok = n_reason > 0 and n_content > 0 and saw_usage and saw_finish and first_kind == 'r'
        res['sse'] = {'pass': sse_ok, 'reasoning_chunks': n_reason, 'content_chunks': n_content,
                      'first_kind': first_kind, 'last_kind': last_kind, 'order_shape': order[:8],
                      'saw_usage': saw_usage, 'saw_finish': saw_finish, 'SSE_PASS': sse_ok}
    except Exception as e:
        res['sse'] = {'pass': False, 'exception': repr(e)[:300], 'SSE_PASS': False}

    # ---- concurrency C8 with C1 baselines ----
    conc_prompts = []
    for i in range(8):
        conc_prompts.append('Adoption probe C%d nonce-cc%d. Describe use case %d for a vector database in two sentences.' % (i, i * 3 + 1, i + 1))
    baselines = {}
    for i, p in enumerate(conc_prompts):
        baselines[i] = probe(p, False, 64)
    cres = {}
    lock = threading.Lock()

    def one(i, p):
        r = probe(p, False, 64)
        with lock:
            cres[i] = r

    ts = [threading.Thread(target=one, args=(i, p)) for i, p in enumerate(conc_prompts)]
    tstart = time.time()
    [t.start() for t in ts]
    [t.join() for t in ts]
    cdur = time.time() - tstart
    per = {}
    allok = True
    for i in range(8):
        b, c = baselines[i], cres.get(i, {})
        match = bool(b.get('text_sha')) and b.get('text_sha') == c.get('text_sha')
        ok = 'exception' not in c and (c.get('completion_tokens') or 0) > 0 and match
        allok = allok and ok
        per[str(i)] = {'baseline_sha': b.get('text_sha'), 'conc_sha': c.get('text_sha'), 'match': match,
                       'ct': c.get('completion_tokens'), 'finish': c.get('finish')}
    res['concurrency'] = {'per_request': per, 'wall_s': round(cdur, 2), 'CONC_PASS': allok}

    # ---- speed cells ----
    speed = {}
    r = bench_suite.chat_stream(base, model, 'Tell me one interesting fact about the ocean in a few sentences.', False, 128)
    speed['tg128'] = {'decode_tok_s': r.get('decode_tok_s'), 'e2e_tok_s': r.get('e2e_tok_s'),
                      'ct': r.get('completion_tokens'), 'ttft_s': r.get('ttft_s')}
    r = bench_suite.chat_stream(base, model, bench_suite.PROMPTS['code_off'][2], False, 400)
    speed['code_off'] = {'decode_tok_s': r.get('decode_tok_s'), 'e2e_tok_s': r.get('e2e_tok_s'),
                         'ct': r.get('completion_tokens'), 'ttft_s': r.get('ttft_s'), 'finish': r.get('finish')}

    def sc_one(i, outd):
        r = bench_suite.chat_stream(base, model, 'Speed probe C4-%d nonce-sp%d. Write a short Python function reversing a linked list, variant %d.' % (i, i * 11 + 3, i), False, 128)
        outd[i] = r

    outd = {}
    ts = [threading.Thread(target=sc_one, args=(i, outd)) for i in range(4)]
    tstart = time.time()
    [t.start() for t in ts]
    [t.join() for t in ts]
    cdur = time.time() - tstart
    tot = sum((outd[i].get('completion_tokens') or 0) for i in range(4))
    speed['c4'] = {'aggregate_tok_s': round(tot / cdur, 2) if cdur > 0 else None,
                   'total_tokens': tot, 'wall_s': round(cdur, 2),
                   'per_stream': [outd[i].get('decode_tok_s') for i in range(4)]}
    ttft_ladder = {}
    for label, doc_n in (('short', 0), ('med500', 14), ('long2300', 60)):
        if doc_n == 0:
            p = 'TTFT probe nonce-tt1 short. Say hi.'
        else:
            p = 'TTFT probe nonce-tt%d. Read this design note. %s Answer in one word: what does it cover?' % (doc_n, design_doc(doc_n, 'tt'))
        rr = probe(p, False, 8)
        ttft_ladder[label] = {'ttft_s': rr.get('ttft_s'), 'prompt_tokens': rr.get('prompt_tokens'), 'cached_tokens': rr.get('cached_tokens')}
    speed['ttft_ladder'] = ttft_ladder
    res['speed'] = speed

    res['elapsed_total_s'] = round(time.time() - t0, 1)
    print(json.dumps(res, indent=1))


def cmd_smoke():
    r = probe('Adoption smoke nonce-sm8. Reply with the word operational.', False, 16)
    ok = 'exception' not in r and (r.get('completion_tokens') or 0) > 0
    print(json.dumps({'smoke': r, 'SMOKE_PASS': ok}, indent=1))


def cmd_miniexact():
    cells = {
        'E1_prose': ('Adoption probe E1 nonce-xq7. Explain in one paragraph why batching improves GPU utilization.', False, 128),
        'E2_code': (bench_suite.PROMPTS['code_off'][2], False, 256),
    }
    print(json.dumps({'miniexact': run_exactness(cells)}, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'full'
    {'full': cmd_full, 'smoke': cmd_smoke, 'miniexact': cmd_miniexact}[cmd]()
