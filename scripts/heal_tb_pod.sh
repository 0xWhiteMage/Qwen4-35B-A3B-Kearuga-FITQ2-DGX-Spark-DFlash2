#!/usr/bin/env bash
# Track B heal on pod — resident mode with full ckpt + micro_bs=1 to stay well under 109 GiB cgroup cap
export PYTHONPATH=/opt/bench/fitq
export PYTHONUNBUFFERED=1
export HF_HOME=/opt/bench/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RESULTS=/root/results/track-b
ORIG=/opt/bench/hf/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8
QUANT=/root/tb-out/qwen4-clean-fitq201-plain8dense-exactple
SIDECAR=$RESULTS/heal-rollback-tb.fitsidecar
REPORT=$RESULTS/heal-report-tb.json
LOG=$RESULTS/heal-tb.log
echo "=== TB HEAL START $(date -u +%FT%TZ) ===" | tee "$LOG"
python3 -m fitq.cli heal "$ORIG" "$QUANT" \
  --in-place \
  --rollback-out "$SIDECAR" \
  --report "$REPORT" \
  --weight-mode resident \
  --ckpt-every 1 \
  --micro-bs 1 \
  --eval-bs 2 \
  --logit-chunk 256 \
  --eval-every 10 \
  --trust-remote-code \
  2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "=== TB HEAL END $(date -u +%FT%TZ) RC=$rc ===" | tee -a "$LOG"
