#!/usr/bin/env bash
# ABBA/mirror-order TensorFold lever benchmark on one GB10 pod.
# Boots each arm twice in the order base, fp8, suffix, fp8+suffix, fp8+suffix, suffix, fp8, base.
# ORDER_SPEC may replace that order for a repetition with a different position confound.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TF_BIN="${TF_BIN:-/opt/bench/tf-src/zig-out/native/bin/tensorfold-native}"
PACK_DIR="${PACK_DIR:-/opt/bench/models/kearuga-fitq2}"
DRAFTER_DIR="${DRAFTER_DIR:-/opt/bench/models/dflash2-radixark-bf16}"
OUT="${OUT:-/opt/bench/results/lever-abba-$(date -u +%Y%m%dT%H%M%SZ)}"
PORT="${PORT:-8899}"
MODEL_NAME="${MODEL_NAME:-kearuga-fitq2}"
PARALLEL="${PARALLEL:-4}"
CONTEXT="${CONTEXT:-8192}"
BOOT_TIMEOUT="${BOOT_TIMEOUT:-600}"
PRICES="${TF_QWEN4_DFLASH_PRICES_MS:-20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69}"
VOCAB="${TF_QWEN4_DFLASH_VOCAB:-98592}"

mkdir -p "$OUT"
CURRENT_PID=""
cleanup() {
  if [ -n "$CURRENT_PID" ] && kill -0 "$CURRENT_PID" 2>/dev/null; then
    kill "$CURRENT_PID" 2>/dev/null || true
    sleep 2
    kill -9 "$CURRENT_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

{
  echo "date_utc=$(date -u +%FT%TZ)"
  echo "tf_bin=$TF_BIN"
  echo "pack_dir=$PACK_DIR"
  echo "drafter_dir=$DRAFTER_DIR"
  echo "repo_dir=$REPO_DIR"
  echo "parallel=$PARALLEL context=$CONTEXT vocab=$VOCAB"
  echo "prices=$PRICES"
  uname -a || true
  nvidia-smi || true
  if [ -d /opt/bench/tf-src/.git ]; then git -C /opt/bench/tf-src rev-parse HEAD || true; fi
  if [ -d "$REPO_DIR/.git" ]; then git -C "$REPO_DIR" rev-parse HEAD || true; fi
} > "$OUT/environment.txt" 2>&1

arm_extra() {
  case "$1" in
    base) printf '%s\n' 'TF_QWEN4_DFLASH_FP8=0' 'TF_INDEXED_SUFFIX=0' 'TF_SUFFIX_VOTE=0' 'TF_EDIT_COPY_DRAFT=0' ;;
    fp8) printf '%s\n' 'TF_QWEN4_DFLASH_FP8=1' 'TF_INDEXED_SUFFIX=0' 'TF_SUFFIX_VOTE=0' 'TF_EDIT_COPY_DRAFT=0' ;;
    suffix) printf '%s\n' 'TF_QWEN4_DFLASH_FP8=0' 'TF_INDEXED_SUFFIX=1' 'TF_SUFFIX_VOTE=0' 'TF_EDIT_COPY_DRAFT=0' ;;
    fp8_suffix) printf '%s\n' 'TF_QWEN4_DFLASH_FP8=1' 'TF_INDEXED_SUFFIX=1' 'TF_SUFFIX_VOTE=0' 'TF_EDIT_COPY_DRAFT=0' ;;
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}

run_arm() {
  local arm="$1" rep="$2" id="${1}-r${2}"
  local log="$OUT/$id.serve.log"
  local extras=()
  while IFS= read -r line; do extras+=("$line"); done < <(arm_extra "$arm")

  echo "=== BOOT $id $(date -u +%FT%TZ) ==="
  env \
    TF_QWEN4_PLE_POPULATE=1 \
    TF_QWEN4_AGG_PREFILL=1 \
    TF_QWEN4_DFLASH_CUBLAS=1 \
    TF_QWEN4_DFLASH_VOCAB="$VOCAB" \
    TF_QWEN4_DFLASH_PRICES_MS="$PRICES" \
    "${extras[@]}" \
    "$TF_BIN" serve "$PACK_DIR" \
      --name "$MODEL_NAME" \
      --host 127.0.0.1 \
      --port "$PORT" \
      --parallel "$PARALLEL" \
      --context "$CONTEXT" \
      --embedding-residency auto \
      --temperature 0 \
      --drafter "$DRAFTER_DIR" \
      > "$log" 2>&1 &
  CURRENT_PID=$!
  echo "$CURRENT_PID" > "$OUT/$id.pid"

  local healthy=0 i
  for i in $(seq 1 "$BOOT_TIMEOUT"); do
    if curl -sf -m 2 "http://127.0.0.1:$PORT/health" > "$OUT/$id.health.json" 2>/dev/null; then
      healthy=1
      break
    fi
    if ! kill -0 "$CURRENT_PID" 2>/dev/null; then
      echo "SERVER_DIED $id" >&2
      tail -80 "$log" >&2 || true
      return 1
    fi
    sleep 1
  done
  if [ "$healthy" != 1 ]; then
    echo "SERVER_TIMEOUT $id" >&2
    tail -80 "$log" >&2 || true
    return 1
  fi

  python3 "$REPO_DIR/scripts/bench_suite.py" \
    --url "http://127.0.0.1:$PORT" \
    --model "$MODEL_NAME" \
    --tag "$id" \
    --log "$log" \
    --out "$OUT/$id" \
    --tf-bin "$TF_BIN" \
    --conc 4 \
    --skip-cli-bench \
    --copy-probe \
    > "$OUT/$id.bench.log" 2>&1

  kill "$CURRENT_PID" 2>/dev/null || true
  for i in $(seq 1 30); do
    kill -0 "$CURRENT_PID" 2>/dev/null || break
    sleep 1
  done
  kill -9 "$CURRENT_PID" 2>/dev/null || true
  wait "$CURRENT_PID" 2>/dev/null || true
  CURRENT_PID=""
  echo "=== DONE $id $(date -u +%FT%TZ) ==="
}

ORDER_SPEC="${ORDER_SPEC:-base fp8 suffix fp8_suffix fp8_suffix suffix fp8 base}"
read -r -a ORDER <<< "$ORDER_SPEC"
{
  echo "order_spec=$ORDER_SPEC"
  sha256sum "$TF_BIN" 2>/dev/null || true
} >> "$OUT/environment.txt"
declare -A REPS=()
: > "$OUT/order.txt"
for arm in "${ORDER[@]}"; do
  REPS[$arm]=$(( ${REPS[$arm]:-0} + 1 ))
  rep=${REPS[$arm]}
  echo "$arm-r$rep" >> "$OUT/order.txt"
  run_arm "$arm" "$rep"
done

python3 "$REPO_DIR/scripts/summarize_lever_abba.py" "$OUT" > "$OUT/summary.md"
cat "$OUT/summary.md"
echo "LEVER_ABBA_OK out=$OUT"
