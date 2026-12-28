#!/usr/bin/env bash
# TensorFold FITQ2 speed sweep on GB10: info -> serve boot+smoke -> bench suites -> community benchmark
set -u
OUT=/root/models/kearuga-tc-fitq201-plain8dense-exactple
TF=/opt/bench/tfsrc/zig-out/native/bin/tensorfold-native
RES=/root/results/track-a/speed
PORT=8899
mkdir -p "$RES"

echo "=== TF_INFO $(date -u +%FT%TZ) ==="
"$TF" info "$OUT" > "$RES/tf-info.txt" 2>&1
tail -20 "$RES/tf-info.txt"

echo "=== TF_SERVE_BOOT $(date -u +%FT%TZ) ==="
setsid nohup "$TF" serve "$OUT" --host 127.0.0.1 --port "$PORT" --name kearuga-tc-fitq201 \
  > "$RES/tf-serve.log" 2>&1 < /dev/null &
echo $! > "$RES/tf-serve.pid"
echo "serve pid $(cat "$RES/tf-serve.pid")"

ok=0
for i in $(seq 1 200); do
  if curl -sf -m 3 "http://127.0.0.1:$PORT/health" > "$RES/tf-health.json" 2>/dev/null; then
    echo "HEALTHY after $((i*4))s"; ok=1; break
  fi
  if ! kill -0 "$(cat "$RES/tf-serve.pid")" 2>/dev/null; then echo "SERVE_DIED"; tail -30 "$RES/tf-serve.log"; exit 1; fi
  sleep 4
done
[ "$ok" = "1" ] || { echo "SERVE_TIMEOUT"; tail -30 "$RES/tf-serve.log"; exit 1; }
cat "$RES/tf-health.json"; echo

echo "=== TF_SMOKE $(date -u +%FT%TZ) ==="
curl -s -m 120 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"kearuga-tc-fitq201","messages":[{"role":"user","content":"Reply with exactly: OK"}],"max_tokens":32,"temperature":0}' \
  > "$RES/tf-smoke.json" 2>/dev/null
head -c 2000 "$RES/tf-smoke.json"; echo

echo "=== TF_BENCH_DECODE $(date -u +%FT%TZ) ==="
"$TF" bench --url "http://127.0.0.1:$PORT" --suite decode \
  --out "$RES/tf-bench-decode.json" --markdown "$RES/tf-bench-decode.md" > "$RES/tf-bench-decode.log" 2>&1
tail -5 "$RES/tf-bench-decode.log"

echo "=== TF_BENCH_CONC $(date -u +%FT%TZ) ==="
"$TF" bench --url "http://127.0.0.1:$PORT" --suite concurrency --concurrency 1,4 \
  --out "$RES/tf-bench-conc.json" --markdown "$RES/tf-bench-conc.md" > "$RES/tf-bench-conc.log" 2>&1
tail -5 "$RES/tf-bench-conc.log"

echo "=== TF_BENCH_STANDARD $(date -u +%FT%TZ) ==="
"$TF" bench --url "http://127.0.0.1:$PORT" --suite standard \
  --out "$RES/tf-bench-standard.json" --markdown "$RES/tf-bench-standard.md" > "$RES/tf-bench-standard.log" 2>&1
tail -5 "$RES/tf-bench-standard.log"

echo "=== TF_SERVE_SHUTDOWN $(date -u +%FT%TZ) ==="
kill "$(cat "$RES/tf-serve.pid")" 2>/dev/null
sleep 3
echo "=== SWEEP_DONE $(date -u +%FT%TZ) ==="
cat "$RES/tf-bench-decode.md" 2>/dev/null
cat "$RES/tf-bench-conc.md" 2>/dev/null
