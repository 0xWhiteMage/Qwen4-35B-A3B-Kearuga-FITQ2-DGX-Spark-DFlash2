#!/usr/bin/env bash
# Track B: Clean-Base Qwen/Qwen4-35B-A3B Official QuantMark Flagship (FITQ 2.0.1)
# - Clean base weights ONLY (eligible for Verified + Pareto frontier on kindlingai/quantmark)
# - Built-in v5 7-domain unpacked calibration ONLY (zero Benchmax contamination)
# - Targets <= 24.45 GiB GPU (<= 6.00 GPU bpw sweet-spot cap, under exlr8-v2-bit555's 24.51 GiB)
# - Exact BF16 PLE table (38.15 GiB host mmap, +0 GiB GPU VRAM on QuantMark Pareto axis)
set -euo pipefail

export HF_HOME="${HF_HOME:-/root/hf}"
export HF_XET_HIGH_PERFORMANCE=1

SRC="${SRC:-Qwen/Qwen4-35B-A3B}"
OUT="${OUT:-/root/models/kearuga-qwen4-base-fitq201-qm}"
WORK="${WORK:-/opt/bench/work/qwen4-base-fitq201}"
RESULTS="${RESULTS:-/root/results/track-b}"
TARGET_BPW="${TARGET_BPW:-5.70}"
HEAD_MODE="${HEAD_MODE:-exact}"
STARTS="${STARTS:-2}"
RUN_HEAL="${RUN_HEAL:-1}"
mkdir -p "$(dirname "$OUT")" "$WORK" "$RESULTS"

COMMON_ARGS=(
  --bpw "$TARGET_BPW"
  --fast-conversion
  --table exact
  --embedding exact
  --head "$HEAD_MODE"
  --mtp fq4
  --vision int8
  --max-expert-codes 2
  --starts "$STARTS"
  --role-widths attn=plain8
  --role-widths linear_attn=plain8
  --role-widths shared=plain8
  --role-widths experts=fq5,fq6
)

echo "=== [Track B] DRY-RUN PLAN $(date -u +%FT%TZ) ==="
python3 -m fitq.cli convert "$SRC" "$OUT" "${COMMON_ARGS[@]}" --work "$WORK" --dry-run 2>&1 | tee "$RESULTS/dryrun.log"

echo "=== [Track B] CONVERT v2.0.1 CLEAN BASE $(date -u +%FT%TZ) ==="
python3 -m fitq.cli convert "$SRC" "$OUT" \
  "${COMMON_ARGS[@]}" \
  --work "$WORK" \
  --shard-gb auto \
  -y \
  2>&1 | tee "$RESULTS/convert.log"

echo "=== [Track B] VERIFY $(date -u +%FT%TZ) ==="
python3 -m fitq.cli verify "$OUT" 2>&1 | tee "$RESULTS/verify.log"

echo "=== [Track B] EVAL A16 + A8 (pre-heal) $(date -u +%FT%TZ) ==="
python3 -m fitq.cli eval --orig "$SRC" --quant "$OUT" --activation a16 --out "$RESULTS/eval-preheal-a16.json" 2>&1 | tee "$RESULTS/eval-preheal-a16.log"
python3 -m fitq.cli eval --orig "$SRC" --quant "$OUT" --activation a8  --out "$RESULTS/eval-preheal-a8.json"  2>&1 | tee "$RESULTS/eval-preheal-a8.log"

if [ "$RUN_HEAL" = "1" ]; then
  echo "=== [Track B] REVERSIBLE FITQ HEAL A/B $(date -u +%FT%TZ) ==="
  python3 -m fitq.cli heal "$SRC" "$OUT" \
    --in-place \
    --rollback-out "$RESULTS/preheal-scales.safetensors" \
    --report "$RESULTS/heal-report.json" \
    --work "$WORK/heal" \
    2>&1 | tee "$RESULTS/heal.log"

  python3 -m fitq.cli verify "$OUT" 2>&1 | tee "$RESULTS/verify-postheal.log"
  python3 -m fitq.cli eval --orig "$SRC" --quant "$OUT" --activation a16 --out "$RESULTS/eval-postheal-a16.json" 2>&1 | tee "$RESULTS/eval-postheal-a16.log"
  python3 -m fitq.cli eval --orig "$SRC" --quant "$OUT" --activation a8  --out "$RESULTS/eval-postheal-a8.json"  2>&1 | tee "$RESULTS/eval-postheal-a8.log"
fi

echo "=== [Track B] COMPLETE $(date -u +%FT%TZ) ==="
