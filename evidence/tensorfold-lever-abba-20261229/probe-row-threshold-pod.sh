#!/usr/bin/env bash
# Row-threshold validation probe for the wide-prefill shared-gate fix
# (cuda_fitq_weights.zig parallel() chunked sr projection).
#
# Prediction under test: pre-fix, any prefill chunk wider than 128 rows fails
# with Qwen4ProjectionShape; post-fix, chunks of any admitted width succeed and
# greedy output matches the <=128-row behavior exactly.
#
# Cache note: every probe prompt carries a unique leading nonce so prefix/radix
# caching can never serve a later probe's wide prefill from an earlier probe's
# cached rows — each ladder step genuinely executes its own wide chunk.
#
# Usage on a GB10 pod: BIN=/path/to/tensorfold-binary bash probe-row-threshold-pod.sh
# Point BIN at the binary built from the branch carrying the fix.
set -u
TAG="${TAG:-rowthresh}"
BIN="${BIN:-/opt/bench/tf-src/zig-out/native/bin/tensorfold-native}"
OUT=/opt/bench/results/probe-$TAG
PORT=8899
mkdir -p "$OUT"
rm -f "$OUT"/*
env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 TF_QWEN4_DFLASH_VOCAB=98592 TF_QWEN4_DFLASH_FP8=0 TF_INDEXED_SUFFIX=0 TF_SUFFIX_VOTE=0 TF_EDIT_COPY_DRAFT=0 "$BIN" serve /opt/bench/models/kearuga-fitq2 --name kearuga-fitq2 --host 127.0.0.1 --port $PORT --parallel 4 --context 8192 --embedding-residency auto --drafter /opt/bench/models/dflash2-radixark-bf16 --temperature 0 > "$OUT/serve.log" 2>&1 &
pid=$!
echo "$pid" > "$OUT/pid"
healthy=0
for i in $(seq 1 600); do
  if curl -fsS "http://127.0.0.1:$PORT/health" > "$OUT/health.json" 2>/dev/null; then healthy=1; break; fi
  if ! kill -0 "$pid" 2>/dev/null; then break; fi
  sleep 1
done
echo "healthy=$healthy pid=$pid bin=$BIN" > "$OUT/boot-status.txt"
if [ "$healthy" = 1 ]; then
python3 - <<'PY' > "$OUT/probe.log" 2>&1
import json,sys
sys.path.insert(0,'/opt/bench/recipe/scripts')
import bench_suite
base='http://127.0.0.1:8899'; model='kearuga-fitq2'
filler='speculative decoding verifies every drafted token with the target model while preserving greedy output exactly '
# Unique leading nonce per probe: defeats cross-request prefix reuse so each
# prompt's wide prefill chunk really executes. Ladder prompt length grows with
# reps; pass/fail in prompt_tokens space bisects the row threshold pre-fix and
# must be all-pass post-fix.
def prompt_for(tag, reps):
    return 'Case %s: summarize this text in one word. ' % tag + filler*reps
out={'ladder':[], 'correctness':{}}
def probe(name, prompt, draft, max_tokens=8):
    try:
        r=bench_suite.chat_stream(base,model,prompt,False,max_tokens,extra=None if draft else {'draft':False})
        return {'ct':r.get('completion_tokens'),'finish':r.get('finish'),'sha':r.get('text_sha'),'prompt_tokens':r.get('prompt_tokens'),'cached_tokens':r.get('cached_tokens')}
    except Exception as e:
        return {'exception':repr(e)[:300]}
# Short control first: this must always pass.
out['control'] = probe('control', 'Case ctl: say hi.', False)
# Width ladder, non-drafted: ~30 tokens/rep plus template overhead; reps 2..70
# span roughly 90..2100+ prompt tokens, densely around the predicted 128-row
# threshold and sparsely beyond it.
for reps in (2,3,4,5,6,8,12,20,30,45,70):
    p = prompt_for('lad%d' % reps, reps)
    r = probe('r%d' % reps, p, False)
    r['reps'] = reps
    out['ladder'].append(r)
    if 'exception' in r:
        # server may be sticky-dead; record and stop the ladder
        out['ladder_stopped_at'] = reps
        break
# Correctness: three long-document probes (~70 reps each, unique nonces).
# 1. long_nodraft: fresh wide prefill, non-drafted greedy.
# 2. long_draft_fresh: fresh wide prefill, drafted greedy — proves the drafted
#    path also executes wide chunks (its prefill rows are not cache-served).
# 3. long_draft_sameA: same document as (1) but drafted — hash must equal (1)
#    exactly (lossless verify), even if its prefill is partly cache-served.
pA = prompt_for('docA', 70) + ' Write the word DONE.'
pB = prompt_for('docB', 70) + ' Write the word DONE.'
r_nd  = probe('long_nodraft',      pA, False, 16)
r_df  = probe('long_draft_fresh',  pB, True,  16)
r_ds  = probe('long_draft_sameA',  pA, True,  16)
out['correctness'] = {
    'long_nodraft': r_nd, 'long_draft_fresh': r_df, 'long_draft_sameA': r_ds,
    'exact_match': r_nd.get('sha') is not None and r_nd.get('sha') == r_ds.get('sha')}
print(json.dumps(out, indent=2))
PY
echo "$?" > "$OUT/probe.rc"
fi
kill "$pid" 2>/dev/null || true
sleep 3
kill -9 "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
echo PROBE_ROW_THRESHOLD_DONE
