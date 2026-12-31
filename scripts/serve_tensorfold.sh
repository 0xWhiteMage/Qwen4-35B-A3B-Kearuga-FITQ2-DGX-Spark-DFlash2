#!/usr/bin/env bash
# Turnkey TensorFold serving launcher for Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw on one DGX Spark (GB10 / sm_121).
# Use with 0xWhiteMage/TensorFold:serve/kearuga-qwen4-fitq2-dflash2 @ 746bbf692fda40b11292cd95cfa5601094cdb7e1 (= adoption-validated 9db0059ba24447eecc9cefb561790bc8c8022895 [upstream main ad41792ab1 + #12327 + open #12414 + #12418-style pruning + FP8-pruned prototype + the validated wide-prefill fix] + the device-validated fq10 oracle harness fix — test-harness-only, serving binary behavior identical; adopted 31 Dec after GB10 validation, evidence/tensorfold-lever-abba-20261229/adoption-validation/).
# Default MODE=balanced matches the archived 28 Dec GB10 sweep (g5: 111.64 code_off, 59.6 tg128, C4 107.2/119.6 tok/s, exact); focused 29 Dec evidence is in evidence/tensorfold-lever-abba-20261229/.
# TENSORFOLD_FP8=1 is an optional prototype: fresh evidence measured +4-8% serial speed, but it is not upstream-reviewed and remains off by default.
set -euo pipefail

PACK_DIR="${PACK_DIR:-./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw}"
BIN="${TENSORFOLD_BIN:-./zig-out/native/bin/tensorfold-native}"
DRAFTER="${DRAFTER_DIR:-}"
MODE="${MODE:-balanced}" # balanced | single | math | batch | low-vram | plain
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8899}"
NAME="${MODEL_NAME:-kearuga-fitq2}"
USER_CONTEXT="${CONTEXT:-}"
CONTEXT="${CONTEXT:-8192}"
PARALLEL="${PARALLEL:-}"
EMBED_RESIDENCY="${EMBED_RESIDENCY:-auto}"
OPTINS="${TENSORFOLD_OPTINS:-${WAVE3_PATCHED:-1}}" # 1 enables the serving branch's downstream-only #12414 and merged #12418 opt-ins; WAVE3_PATCHED remains as a legacy alias
FP8="${TENSORFOLD_FP8:-}"           # optional prototype arm: 1 exports TF_QWEN4_DFLASH_FP8=1
SUFFIX="${TENSORFOLD_SUFFIX:-}"     # optional prototype arm: 1 exports TF_INDEXED_SUFFIX=1
EDIT_COPY="${TENSORFOLD_EDIT_COPY:-}" # optional experimental arm: 1 exports TF_EDIT_COPY_DRAFT=1

case "$MODE" in
  balanced) PARALLEL="${PARALLEL:-4}"; VOCAB="${TF_QWEN4_DFLASH_VOCAB:-98592}" ;;
  single)   PARALLEL="${PARALLEL:-1}"; VOCAB="${TF_QWEN4_DFLASH_VOCAB:-98592}" ;;
  math)     PARALLEL="${PARALLEL:-1}"; VOCAB="${TF_QWEN4_DFLASH_VOCAB:-65536}" ;;
  batch)    PARALLEL="${PARALLEL:-16}"; VOCAB="${TF_QWEN4_DFLASH_VOCAB:-98592}" ;;
  low-vram) PARALLEL="${PARALLEL:-4}"; if [ -z "$USER_CONTEXT" ]; then CONTEXT=65536; fi; EMBED_RESIDENCY="host"; VOCAB="${TF_QWEN4_DFLASH_VOCAB:-98592}" ;;
  plain)    PARALLEL="${PARALLEL:-16}"; VOCAB="0" ;;
  *) echo "Unknown MODE='$MODE' (expected balanced|single|math|batch|low-vram|plain)" >&2; exit 2 ;;
esac

export TF_QWEN4_PLE_POPULATE="${TF_QWEN4_PLE_POPULATE:-1}"
export TF_QWEN4_AGG_PREFILL="${TF_QWEN4_AGG_PREFILL:-1}"
unset TF_QWEN4_FUSED_ARGMAX   # measured -2.8% slower on GB10 FITQ 2.0
unset TF_QWEN4_DFLASH_SHARED_2 # refused upstream (UnpricedSharedDrafts)

ARGS=(
  serve "$PACK_DIR"
  --name "$NAME"
  --host "$HOST"
  --port "$PORT"
  --parallel "$PARALLEL"
  --context "$CONTEXT"
  --embedding-residency "$EMBED_RESIDENCY"
  --temperature 0
)

if [ "$MODE" = "plain" ] || [ -z "$DRAFTER" ]; then
  if [ "$MODE" != "plain" ]; then
    echo "NOTE: DRAFTER_DIR unset — launching plain decode (set DRAFTER_DIR to RadixArk or incoai DFlash2 for 2x+ speed)." >&2
  fi
  ARGS+=(--no-drafts)
else
  if [ "$OPTINS" = "1" ]; then
    # Downstream-only prototype: fast, served-token parity measured, but draft-projection bits are not byte-pinned to row-dot.
    export TF_QWEN4_DFLASH_CUBLAS="${TF_QWEN4_DFLASH_CUBLAS:-1}"
    export TF_QWEN4_DFLASH_VOCAB="$VOCAB"
    export TF_QWEN4_DFLASH_PRICES_MS="${TF_QWEN4_DFLASH_PRICES_MS:-20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69}"
  else
    # Full-head/full-BF16 ablation. #12413 is merged upstream, so multi-slot prices work here too.
    export TF_QWEN4_DFLASH_CUBLAS=0
    export TF_QWEN4_DFLASH_VOCAB=0
    export TF_QWEN4_DFLASH_PRICES_MS="${TF_QWEN4_DFLASH_PRICES_MS:-20.46,22.47,24.49,26.50,28.51,30.52,32.54,34.55,14.70}"
  fi
  if [ -n "$FP8" ]; then export TF_QWEN4_DFLASH_FP8="$FP8"; fi
  if [ -n "$SUFFIX" ]; then export TF_INDEXED_SUFFIX="$SUFFIX"; fi
  if [ -n "$EDIT_COPY" ]; then export TF_EDIT_COPY_DRAFT="$EDIT_COPY"; fi
  ARGS+=(--drafter "$DRAFTER")
fi

exec "$BIN" "${ARGS[@]}"
