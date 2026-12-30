#!/usr/bin/env bash
# Extended exactness probe: long-document open-ended completions, drafted vs
# non-drafted, plus a C4 concurrent wide-prefill smoke. Run after
# probe-row-threshold-pod.sh on the same pod (server binary already built).
set -u
TAG="${TAG:-exactext}"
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
import json,sys,threading
sys.path.insert(0,'/opt/bench/recipe/scripts')
import bench_suite
base='http://127.0.0.1:8899'; model='kearuga-fitq2'
# Varied non-repetitive long document: numbered distinct sentences avoid
# degenerate repetition and still fill >1000 tokens, forcing wide chunks.
sents=[]
for i in range(60):
    sents.append('Point %d of the design note describes subsystem %d in detail, covering latency budget, memory layout, verification invariants, and failure handling for stage %d of the pipeline. ' % (i+1, (i*7)%40+1, i%9+1))
doc=''.join(sents)
out={}
def probe(name, prompt, draft, max_tokens):
    try:
        r=bench_suite.chat_stream(base,model,prompt,False,max_tokens,extra=None if draft else {'draft':False})
        return {'ct':r.get('completion_tokens'),'finish':r.get('finish'),'sha':r.get('text_sha'),'prompt_tokens':r.get('prompt_tokens'),'cached_tokens':r.get('cached_tokens'),'text':r.get('text','')[:400]}
    except Exception as e:
        return {'exception':repr(e)[:300]}
# Open-ended instruction -> long greedy completion; unique nonces per probe.
qA='Case extA: read this design note. '+doc+' In five numbered points, summarize the note coverage. Begin with point one.'
qB='Case extB: read this design note. '+doc+' In five numbered points, summarize the note coverage. Begin with point one.'
r_nd = probe('open_nodraft', qA, False, 96)
r_df = probe('open_draft_freshB', qB, True, 96)
r_ds = probe('open_draft_sameA', qA, True, 96)
out['exactness']={'open_nodraft':r_nd,'open_draft_freshB':r_df,'open_draft_sameA':r_ds,
    'exact_match': r_nd.get('sha') is not None and r_nd.get('sha')==r_ds.get('sha'),
    'tokens_compared': r_nd.get('ct')}
# C4 concurrent wide-prefill smoke: four distinct long documents at once.
def one(idx,res):
    q='Case conc%d: read this design note. '%idx+doc+' Say in one word what it covers.'
    res[idx]=probe('conc%d'%idx,q,True,8)
res={}
ts=[threading.Thread(target=one,args=(i,res)) for i in range(4)]
[t.start() for t in ts]
[t.join() for t in ts]
out['c4']={'results':res,'all_ok':all('exception' not in r and (r.get('ct') or 0)>0 for r in res.values())}
print(json.dumps(out,indent=2))
PY
echo "$?" > "$OUT/probe.rc"
fi
kill "$pid" 2>/dev/null || true
sleep 3
kill -9 "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
echo PROBE_EXACTNESS_EXTENDED_DONE
