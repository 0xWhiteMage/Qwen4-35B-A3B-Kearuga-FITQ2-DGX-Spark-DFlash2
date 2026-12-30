#!/usr/bin/env python3
"""Applies the pre-registered adoption-validation gates to the downloaded evidence.
Usage: python3 adoption_verdict.py <evidence-dir>  -> prints verdict JSON.
Gates are verbatim from tensorfold-integration-adoption-validation-20261231.md;
this script only evaluates, it cannot move them.
"""
import json, os, sys

d = sys.argv[1] if len(sys.argv) > 1 else '.'


def load(name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None


def scan_logs():
    bad = {}
    for f in sorted(os.listdir(d)):
        if f.startswith('serve-') and f.endswith('.log'):
            txt = open(os.path.join(d, f), errors='replace').read()
            hits = []
            for marker in ('Qwen4ProjectionShape', 'panic', 'sticky', 'poison'):
                if marker in txt:
                    hits.append(marker)
            if hits:
                bad[f] = hits
    return bad


out = {'gates': {}, 'evidence_dir': d}

# BUILD-OK: binary receipt + commit match
receipt = open(os.path.join(d, 'commit-receipt.txt')).read() if os.path.exists(os.path.join(d, 'commit-receipt.txt')) else ''
want = '9db0059ba2'
head_ok = want in receipt
sha_ok = 'MISSING' not in receipt
out['gates']['BUILD-OK'] = {'pass': head_ok and sha_ok, 'want_commit': want, 'receipt': receipt.strip()[:400]}

# BOOT-MATRIX-OK: four probes exist, smoke passes where applicable, no log markers
boots = {}
for cfg in ('prod', 'baseline', 'fp8', 'unpruned'):
    smoke = load('probe-%s.json' % cfg) or load('probe-%s-mini.json' % cfg)
    boots[cfg] = bool(smoke)
logbad = scan_logs()
smokes = {}
for cfg in ('baseline', 'fp8', 'unpruned'):
    s = load('probe-%s.json' % cfg)
    if s and 'smoke' in s:
        smokes[cfg] = bool(s['smoke'].get('SMOKE_PASS') or s.get('SMOKE_PASS'))
    elif s and 'exactness' in s:
        smokes[cfg] = True  # full battery implies smoke
    else:
        smokes[cfg] = bool(s)
prod = load('probe-prod.json')
smokes['prod'] = bool(prod)
out['gates']['BOOT-MATRIX-OK'] = {'pass': all(boots.values()) and not logbad and all(smokes.values()),
                                  'boots': boots, 'smokes': smokes, 'log_markers': logbad}

# EXACT-PASS: prod exactness every cell
cells = ((prod or {}).get('exactness') or {})
cell_pass = {k: bool(v.get('pass')) for k, v in (cells.get('cells') or {}).items()}
mini = {}
for cfg in ('baseline-mini', 'fp8-mini'):
    m = load('probe-%s.json' % cfg)
    if m and 'miniexact' in m:
        for k, v in (m['miniexact'].get('cells') or {}).items():
            mini['%s:%s' % (cfg, k)] = bool(v.get('pass'))
exact_ok = bool(cell_pass) and all(cell_pass.values()) and cells.get('EXACT_PASS') and all(mini.values())
out['gates']['EXACT-PASS'] = {'pass': bool(exact_ok), 'prod_cells': cell_pass, 'mini_cells': mini}

# LONGCTX-PASS
lc = (prod or {}).get('longctx') or {}
out['gates']['LONGCTX-PASS'] = {'pass': bool(lc.get('LONGCTX_PASS')), 'prompt_tokens': lc.get('prompt_tokens')}

# TOOLS-PASS / SSE-PASS / CONC-PASS
out['gates']['TOOLS-PASS'] = {'pass': bool(((prod or {}).get('tools') or {}).get('TOOLS_PASS')),
                              'detail': ((prod or {}).get('tools') or {}).get('detail')}
out['gates']['SSE-PASS'] = {'pass': bool(((prod or {}).get('sse') or {}).get('SSE_PASS')),
                            'shape': {k: ((prod or {}).get('sse') or {}).get(k) for k in ('reasoning_chunks', 'content_chunks', 'order_shape')}}
out['gates']['CONC-PASS'] = {'pass': bool(((prod or {}).get('concurrency') or {}).get('CONC_PASS'))}

# SPEED-CHECK vs archived references (0.80 block / 0.95 clean)
sp = (prod or {}).get('speed') or {}
tg = (sp.get('tg128') or {}).get('decode_tok_s')
c4 = (sp.get('c4') or {}).get('aggregate_tok_s')
ref = {'tg128': 59.6, 'c4': 107.2}
ratios = {}
if tg:
    ratios['tg128'] = round(tg / ref['tg128'], 3)
if c4:
    ratios['c4'] = round(c4 / ref['c4'], 3)
blocked = any(v < 0.80 for v in ratios.values()) if ratios else True
zone = any(v < 0.95 for v in ratios.values())
out['gates']['SPEED-CHECK'] = {'pass': not blocked, 'measured': {'tg128': tg, 'c4': c4}, 'references': ref,
                               'ratios': ratios, 'zone': 'clean' if not zone else 'needs-explanation' if not blocked else 'blocked',
                               'measured_extra': {'code_off': (sp.get('code_off') or {}).get('decode_tok_s'),
                                                  'ttft_ladder': sp.get('ttft_ladder')}}

# DEVICE-TEST-PASS
fclog = ''
p = os.path.join(d, 'fitq-contract.log')
if os.path.exists(p):
    fclog = open(p, errors='replace').read()
master = ''
p = os.path.join(d, 'master.log')
if os.path.exists(p):
    master = open(p, errors='replace').read()
rc_line = [ln for ln in master.splitlines() if 'fitq-contract rc=' in ln]
rc = None
if rc_line:
    try:
        rc = int(rc_line[0].split('rc=')[1].split()[0])
    except Exception:
        rc = None
fail_in_log = 'FAIL' in fclog or 'error' in fclog.lower() and '0 error' not in fclog.lower()
out['gates']['DEVICE-TEST-PASS'] = {'pass': rc == 0 and not fail_in_log, 'rc': rc, 'log_tail': fclog[-300:]}

passes = [g['pass'] for g in out['gates'].values()]
out['ADOPT_READY'] = all(passes)
out['gate_summary'] = {k: ('PASS' if g['pass'] else 'FAIL') for k, g in out['gates'].items()}
print(json.dumps(out, indent=1))
