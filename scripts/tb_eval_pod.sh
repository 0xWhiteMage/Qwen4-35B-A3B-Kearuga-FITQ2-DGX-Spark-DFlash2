#!/usr/bin/env bash
# Track B QuantMark eval ON POD post-conversion.
# Reference = clean base BF16 (already on pod), quant = conversion output.
set -uo pipefail
QUANT=/root/tb-out/qwen4-clean-fitq201-plain8dense-exactple
ORIG=/opt/bench/hf/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8
RESULTS=/root/results/track-b
TAG=tb-clean-fitq201
ACT=a16
export FITQ_REPO=/opt/bench/fitq
export PYTHONPATH=/opt/bench/fitq
export PYTHONUNBUFFERED=1
export HF_HOME=/opt/bench/hf
export FITQ_EVAL_TOPK_DUMP=$RESULTS/eval-${TAG}-qm-fastcore-${ACT}-topk.npz
OUT=$RESULTS/eval-${TAG}-qm-fastcore-${ACT}.json
LOG=$RESULTS/eval-${TAG}-qm-fastcore-${ACT}.log

echo "=== TB EVAL START $(date -u +%FT%TZ) ===" | tee "$LOG"
python3 /root/tb-eval/run_qm_fitq2.py \
  "$ORIG" \
  "$QUANT" \
  --eval-set /root/tb-eval/qm-fastcore-packed \
  --rows 70 --seq-len 2048 --activation "$ACT" --trust-remote-code \
  --out "$OUT" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "=== TB EVAL END $(date -u +%FT%TZ) RC=$rc ===" | tee -a "$LOG"
