#!/usr/bin/env bash
set -u
TAG="${TAG:-longprompt-diag}"
BIN="${BIN:-/opt/bench/tf-src/zig-out/native/bin/tensorfold-native-diagnostic}"
OUT=/opt/bench/results/probe-$TAG
PORT=8899
mkdir -p "$OUT"
rm -f "$OUT"/*
env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 TF_QWEN4_DFLASH_VOCAB=98592 TF_QWEN4_DFLASH_FP8=0 TF_INDEXED_SUFFIX=0 TF_SUFFIX_VOTE=0 TF_EDIT_COPY_DRAFT=0 TF_QWEN4_DFLASH_PRICES_MS=20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69 "$BIN" serve /opt/bench/models/kearuga-fitq2 --name kearuga-fitq2 --host 127.0.0.1 --port $PORT --parallel 4 --context 8192 --embedding-residency auto --drafter /opt/bench/models/dflash2-radixark-bf16 --temperature 0 > "$OUT/serve.log" 2>&1 &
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
python3 - <<PY > "$OUT/probe.log" 2>&1
import json,os,sys
sys.path.insert(0,'/opt/bench/recipe/scripts')
import bench_suite
base='http://127.0.0.1:8899'; model='kearuga-fitq2'
words=('speculative decoding verifies every drafted token with the target model while preserving greedy output exactly '.split())
prompt='Write a detailed design note about this system. '+' '.join(words*70)
out={'prompt_words':len(prompt.split())}
def call(name,draft):
 try:
  r=bench_suite.chat_stream(base,model,prompt,False,32,extra=None if draft else {'draft':False})
  out[name]={'ct':r.get('completion_tokens'),'finish':r.get('finish'),'sha':r.get('text_sha'),'toks':r.get('decode_tok_s'),'prompt_tokens':r.get('prompt_tokens')}
 except Exception as e: out[name]={'exception':repr(e)}
order=os.environ.get('ORDER','draft_first')
out['order']=order
if order == 'nodraft_first':
 call('long_nodraft',False)
 call('long_draft',True)
else:
 call('long_draft',True)
 call('long_nodraft',False)
print(json.dumps(out,indent=2))
PY
echo "$?" > "$OUT/probe.rc"
fi
kill "$pid" 2>/dev/null || true
sleep 3
kill -9 "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
echo PROBE_LONG_PROMPT_DONE
