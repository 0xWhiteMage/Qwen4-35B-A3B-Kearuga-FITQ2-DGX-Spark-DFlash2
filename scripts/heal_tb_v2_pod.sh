#!/usr/bin/env bash
# Track B heal v2: lower LR (1.5e-4), 2x batch (8), 2x train/val (512/84), 40 steps, proven resident memory plan
export PYTHONPATH=/opt/bench/fitq
export PYTHONUNBUFFERED=1
export HF_HOME=/opt/bench/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RESULTS=/root/results/track-b
ORIG=/opt/bench/hf/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8
QUANT=/root/tb-out/qwen4-clean-fitq201-plain8dense-exactple
SIDECAR=$RESULTS/heal-rollback-tb-v2.fitsidecar
REPORT=$RESULTS/heal-report-tb-v2.json
LOG=$RESULTS/heal-tb-v2.log
WORK=/root/tb-work/heal-v2
mkdir -p "$WORK"
echo "=== TB HEAL V2 START $(date -u +%FT%TZ) ===" | tee "$LOG"
python3 -m fitq.cli heal "$ORIG" "$QUANT" \
  --in-place \
  --rollback-out "$SIDECAR" \
  --report "$REPORT" \
  --work "$WORK" \
  --lr 1.5e-4 \
  --lr-min 1.5e-5 \
  --weight-decay 5e-2 \
  --batch-rows 8 \
  --train-rows 512 \
  --val-rows 84 \
  --steps 40 \
  --eval-every 10 \
  --warmup-steps 4 \
  --weight-mode resident \
  --ckpt-every 1 \
  --micro-bs 1 \
  --eval-bs 2 \
  --logit-chunk 256 \
  --trust-remote-code \
  2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "=== TB HEAL V2 END $(date -u +%FT%TZ) RC=$rc ===" | tee -a "$LOG"
