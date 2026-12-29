#!/usr/bin/env bash
set -u
TAG="${TAG:-c4post-v2}"
OUT="/opt/bench/results/probe-$TAG"
mkdir -p "$OUT"
rm -f "$OUT"/*
LOG="$OUT/serve.log"
price_args=()
if [ "${PRICES:-1}" = 1 ]; then
  price_args+=(TF_QWEN4_DFLASH_PRICES_MS='20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69')
fi
env \
  TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 \
  TF_QWEN4_DFLASH_CUBLAS="${CUBLAS:-1}" TF_QWEN4_DFLASH_VOCAB="${VOCAB:-98592}" \
  "${price_args[@]}" \
  TF_QWEN4_DFLASH_FP8=0 TF_INDEXED_SUFFIX=0 TF_SUFFIX_VOTE=0 TF_EDIT_COPY_DRAFT=0 \
  TF_QWEN4_DFLASH_SHARED_2="${SHARED2:-0}" \
  /opt/bench/tf-src/zig-out/native/bin/tensorfold-native serve /opt/bench/models/kearuga-fitq2 \
    --name kearuga-fitq2 --host 127.0.0.1 --port 8899 --parallel 4 --context 8192 \
    --embedding-residency auto --temperature 0 --drafter /opt/bench/models/dflash2-radixark-bf16 \
    > "$LOG" 2>&1 &
pid=$!
healthy=0
for i in $(seq 1 600); do
  if curl -sf -m 2 http://127.0.0.1:8899/health > "$OUT/health.json" 2>/dev/null; then healthy=1; break; fi
  kill -0 "$pid" 2>/dev/null || break
  sleep 1
done
echo "healthy=$healthy pid=$pid cublas=${CUBLAS:-1} vocab=${VOCAB:-98592} prices=${PRICES:-1} c4draft=${C4DRAFT:-1} c4tok=${C4TOK:-256} order=${ORDER:-nodraft_first} shared2=${SHARED2:-0}" > "$OUT/boot-status.txt"
if [ "$healthy" = 1 ]; then
python3 - <<PY > "$OUT/probe.log" 2>&1
import sys,json,concurrent.futures
sys.path.insert(0,'/opt/bench/recipe/scripts')
import bench_suite
base='http://127.0.0.1:8899'; model='kearuga-fitq2'; out={}
c4draft=${C4DRAFT:-1} == 1
order='${ORDER:-nodraft_first}'
def call(name,prompt,tokens,draft):
 try:
  r=bench_suite.chat_stream(base,model,prompt,False,tokens,extra=None if draft else {'draft':False})
  out[name]={'ct':r.get('completion_tokens'),'finish':r.get('finish'),'sha':r.get('text_sha'),'toks':r.get('decode_tok_s')}
 except Exception as e: out[name]={'exception':repr(e)}
def one(i):
 return bench_suite.chat_stream(base,model,f'Task {i}: Write a complete Python implementation of a thread-safe LRU cache with O(1) get/put, TTL expiry, and stats counters. Clean typed code only.',False,${C4TOK:-256},extra=None if c4draft else {'draft':False})
try:
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
  rows=list(ex.map(one,range(4)))
 out['C4_drafted' if c4draft else 'C4_nodraft']={'ct':[r.get('completion_tokens') for r in rows],'sha':[r.get('text_sha') for r in rows]}
except Exception as e: out['C4_drafted' if c4draft else 'C4_nodraft']={'exception':repr(e)}
p=bench_suite.PROMPTS['code_off'][2]
if order == 'draft_first':
 call('post_draft_first',p,128,True)
 call('post_nodraft_second',p,128,False)
else:
 call('post_nodraft',p,128,False)
 call('post_draft',p,128,True)
print(json.dumps(out,indent=2))
PY
echo "$?" > "$OUT/probe.rc"
fi
kill "$pid" 2>/dev/null || true
sleep 3
kill -9 "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
echo PROBE_C4_POST_DONE
