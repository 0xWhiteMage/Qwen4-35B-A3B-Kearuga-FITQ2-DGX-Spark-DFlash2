#!/usr/bin/env bash
set -euo pipefail
TAG="$1"
shift
BIN="/opt/bench/tf-kearuga/zig-out/native/bin/tensorfold-native"
PACK="/opt/bench/models/kearuga-fitq2"
SRV_LOG="/opt/bench/results/${TAG}.serve.log"
OUT="/opt/bench/results/${TAG}"
EXTRA_ARGS=("$@")
CONC="${CONC:-1,4}"
EXTRA_PROMPTS="${EXTRA_PROMPTS:-0}"
PORT="${PORT:-8899}"

pkill -f "tensorfold-native serve" 2>/dev/null || true
sleep 2
rm -f "$SRV_LOG"

echo "=== ARM START tag=$TAG utc=$(date -u +%FT%TZ) args=${EXTRA_ARGS[*]} env=$(env | grep -E '^TF_' | sort | tr '\n' ' ') ==="
T0=$(date +%s)
"$BIN" serve "$PACK" \
  --name "kearuga-fitq2" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --temperature 0 \
  "${EXTRA_ARGS[@]}" \
  > "$SRV_LOG" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null || true; wait $SPID 2>/dev/null || true' EXIT

# Wait up to 20 min for health
OK=0
for i in $(seq 1 240); do
  if ! kill -0 $SPID 2>/dev/null; then
    echo "SERVER_DIED tag=$TAG after $(( $(date +%s) - T0 ))s"
    tail -40 "$SRV_LOG"
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    OK=1
    break
  fi
  sleep 5
done
if [ "$OK" -ne 1 ]; then
  echo "SERVER_TIMEOUT tag=$TAG"
  tail -40 "$SRV_LOG"
  exit 1
fi
echo "HEALTH_OK tag=$TAG wall=$(( $(date +%s) - T0 ))s"
grep -E "ready:|serving |warning:|MTP|DFlash|dflash|PLE|populate|fast|projection" "$SRV_LOG" | head -20 || true

PYARGS=(--url "http://127.0.0.1:${PORT}" --model kearuga-fitq2 --tag "$TAG" --log "$SRV_LOG" --out "$OUT" --tf-bin "$BIN" --conc "$CONC")
if [ "$EXTRA_PROMPTS" = "1" ]; then PYARGS+=(--extra-prompts); fi
if [ "${SKIP_CLI_BENCH:-0}" = "1" ]; then PYARGS+=(--skip-cli-bench); fi
python3 /opt/bench/bench_suite.py "${PYARGS[@]}"

kill $SPID 2>/dev/null || true
wait $SPID 2>/dev/null || true
trap - EXIT
echo "=== ARM DONE tag=$TAG utc=$(date -u +%FT%TZ) ==="
