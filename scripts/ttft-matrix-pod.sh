#!/usr/bin/env bash
# TTFT experiment matrix runner — executed after ttft-experiment-pod.sh SETUP-OK.
# Design (pre-registered before measurement):
#   1. prod:        validated production env — TTFT ladder (scaling curve, draft on/off, server prefill_seconds telemetry)
#   2. prodnsys:    same env under nsys — kernel-level timeline for isolated long prompts (1024/2365/7000)
#   3. prodprices:  + TF_QWEN4_DFLASH_PRICES_MS — decode-speed fidelity check (TTFT should be unchanged)
# Results in /opt/bench/results/ttft/.
set -uo pipefail

R=/opt/bench/results/ttft
mkdir -p "$R"
exec > >(tee -a "$R/matrix.log") 2>&1

BIN=/opt/bench/tf-src/zig-out/native/bin/tensorfold-native
PRICES="20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69"

killserver() { pkill -f tensorfold-native 2>/dev/null; sleep 2; }

bootlog_tail() { tail -3 "$R/serve-$1.log" 2>/dev/null; }

# config 1: prod baseline ladder
killserver
echo "== boot prod $(date -u +%H:%M:%SZ)"
env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 \
    TF_QWEN4_DFLASH_VOCAB=98592 TF_QWEN4_DFLASH_FP8=0 TF_INDEXED_SUFFIX=0 TF_SUFFIX_VOTE=0 TF_EDIT_COPY_DRAFT=0 \
    "$BIN" serve /opt/bench/models/kearuga-fitq2 --name kearuga-fitq2 --host 127.0.0.1 --port 8899 \
    --parallel 4 --context 8192 --embedding-residency auto \
    --drafter /opt/bench/models/dflash2-radixark-bf16 --temperature 0 \
    > "$R/serve-prod.log" 2>&1 &
for i in $(seq 1 240); do
  curl -s -m 2 http://127.0.0.1:8899/v1/models > /dev/null 2>&1 && break
  sleep 1
done
echo "boot prod healthy-loop-end at ${i}s"; bootlog_tail prod
sleep 2
python3 /opt/bench/recipe/ttft_probe.py http://127.0.0.1:8899 prod kearuga-fitq2

# config 2: decode-speed check on the same boot (code_off-style, drafted) for the prices comparison baseline
python3 - <<'EOF' > "$R/decode-prod.json" 2>&1
import json, sys
sys.path.insert(0, "/opt/bench/recipe")
from ttft_probe import chat_stream
out = []
for rep in range(3):
    r = chat_stream("http://127.0.0.1:8899", "kearuga-fitq2",
        "Write a complete Python implementation of a persistent trie with path copying, "
        "including insert, lookup, and a small self-test. Output only code.", max_tokens=400)
    r["wall_decode_tps"] = round((r["completion_tokens"] or 1) / max(0.01, r["wall_s"] - r["ttft_s"]), 2)
    out.append(r)
print(json.dumps(out))
EOF
echo "prod decode check done"

# config 3: prod + prices
killserver
echo "== boot prodprices $(date -u +%H:%M:%SZ)"
env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 \
    TF_QWEN4_DFLASH_VOCAB=98592 TF_QWEN4_DFLASH_FP8=0 TF_INDEXED_SUFFIX=0 TF_SUFFIX_VOTE=0 TF_EDIT_COPY_DRAFT=0 \
    TF_QWEN4_DFLASH_PRICES_MS="$PRICES" \
    "$BIN" serve /opt/bench/models/kearuga-fitq2 --name kearuga-fitq2 --host 127.0.0.1 --port 8899 \
    --parallel 4 --context 8192 --embedding-residency auto \
    --drafter /opt/bench/models/dflash2-radixark-bf16 --temperature 0 \
    > "$R/serve-prodprices.log" 2>&1 &
for i in $(seq 1 240); do
  curl -s -m 2 http://127.0.0.1:8899/v1/models > /dev/null 2>&1 && break
  sleep 1
done
echo "boot prodprices healthy-loop-end at ${i}s"; bootlog_tail prodprices
sleep 2
python3 - <<'EOF' > "$R/decode-prodprices.json" 2>&1
import json, sys
sys.path.insert(0, "/opt/bench/recipe")
from ttft_probe import chat_stream
out = []
for rep in range(3):
    r = chat_stream("http://127.0.0.1:8899", "kearuga-fitq2",
        "Write a complete Python implementation of a persistent trie with path copying, "
        "including insert, lookup, and a small self-test. Output only code.", max_tokens=400)
    r["wall_decode_tps"] = round((r["completion_tokens"] or 1) / max(0.01, r["wall_s"] - r["ttft_s"]), 2)
    out.append(r)
print(json.dumps(out))
EOF
echo "prodprices decode check done"

# config 4: nsys capture (if available) — single fresh long prompts on a fresh boot
if command -v nsys > /dev/null 2>&1; then
  killserver
  echo "== boot under nsys $(date -u +%H:%M:%SZ)"
  env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 \
      TF_QWEN4_DFLASH_VOCAB=98592 TF_QWEN4_DFLASH_FP8=0 TF_INDEXED_SUFFIX=0 TF_SUFFIX_VOTE=0 TF_EDIT_COPY_DRAFT=0 \
      nsys profile -o "$R/prefill-trace" --force-overwrite true -t cuda \
      "$BIN" serve /opt/bench/models/kearuga-fitq2 --name kearuga-fitq2 --host 127.0.0.1 --port 8899 \
      --parallel 4 --context 8192 --embedding-residency auto \
      --drafter /opt/bench/models/dflash2-radixark-bf16 --temperature 0 \
      > "$R/serve-nsys.log" 2>&1 &
  for i in $(seq 1 240); do
    curl -s -m 2 http://127.0.0.1:8899/v1/models > /dev/null 2>&1 && break
    sleep 1
  done
  echo "boot nsys healthy-loop-end at ${i}s"
  sleep 2
  python3 - <<'EOF'
import sys, time
sys.path.insert(0, "/opt/bench/recipe")
from ttft_probe import chat_stream, make_prompt
for n in (43, 1024, 2365, 7000):
    time.sleep(3)  # quiesce between prompts so the timeline separates
    r = chat_stream("http://127.0.0.1:8899", "kearuga-fitq2", make_prompt(n, f"zznsys{n}{int(time.time())}"), max_tokens=4)
    print(f"nsys len~{n}: ttft {r['ttft_s']} prefill_seconds {r['prefill_seconds']}", flush=True)
EOF
  sleep 3
  killserver
  sleep 2
  ls -la "$R/prefill-trace"* 2>/dev/null
  # export kernel summary if possible
  nsys stats --report cuda_gpu_kern_sum "$R/prefill-trace.nsys-rep" > "$R/nsys-kern-sum.txt" 2>&1 || \
    nsys stats "$R/prefill-trace.nsys-rep" > "$R/nsys-stats.txt" 2>&1 || true
  echo "nsys capture done"
else
  echo "no nsys available — skipping kernel trace"
fi

echo "== matrix done $(date -u +%H:%M:%SZ)"
touch "$R/MATRIX-DONE"
