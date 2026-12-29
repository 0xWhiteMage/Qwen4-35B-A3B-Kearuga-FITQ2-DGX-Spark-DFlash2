#!/usr/bin/env bash
# Turnkey TandemEngine serving launcher for Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw (merged upstream in TandemLLM/TandemEngine#195).
# NOTE: CPU tests & golden guards pass; full-model GPU serve on this 5.70 bpw pack is [UNTESTED] until Spark GPU gate runs.
set -euo pipefail

TANDEM_DIR="${TANDEM_DIR:-./TandemEngine}"
PACK_DIR="${PACK_DIR:-./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw}"
DRAFTER="${DRAFTER:-dflash2}"        # dflash2 | mtp | none
DRAFTER_DIR="${DRAFTER_DIR:-}"       # required for DRAFTER=dflash2 (e.g. RadixArk/Qwen4-35B-A3B-Dflash2)
DENSE_FMT="${DENSE_FMT:-bf16}"       # bf16 (exact decoded weights) | fp8 (faster upstream NVFP4 knob, [UNTESTED] on FITQ2)
KV_FP8="${KV_FP8:-0}"                # 0 (BF16 QSA KV, default) | 1 (opt-in FP8 KV for larger context)
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-32768}"
DEFAULT_MAX_TOKENS="${DEFAULT_MAX_TOKENS:-4096}"
VISION="${VISION:-off}"              # PR #195 @ 9f40480d+ also accepts default --vision on cleanly (no-op hook)

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TANDEM_ENGINE_QWEN4_PLE_MODE="${TANDEM_ENGINE_QWEN4_PLE_MODE:-warm}"
export TANDEM_ENGINE_QWEN4_EXPERTS_FMT="${TANDEM_ENGINE_QWEN4_EXPERTS_FMT:-auto}" # repacks fq5/fq6 -> MXFP8
export TANDEM_ENGINE_QWEN4_DENSE_FMT="$DENSE_FMT"
export TANDEM_ENGINE_QWEN4_HC_INT8=0 # DO NOT set 1: Tandem measured 3.5x worse KL and halved DFlash2 acceptance
export TANDEM_ENGINE_QWEN4_KV_FP8="$KV_FP8"

case "$DRAFTER" in
  dflash2)
    if [ -z "$DRAFTER_DIR" ]; then
      echo "ERROR: DRAFTER=dflash2 requires DRAFTER_DIR=/path/to/Qwen4-35B-A3B-Dflash2" >&2
      exit 2
    fi
    export TANDEM_ENGINE_QWEN4_DFLASH2_CKPT="$DRAFTER_DIR"
    export TANDEM_ENGINE_QWEN4_DFLASH2_TAP="${TANDEM_ENGINE_QWEN4_DFLASH2_TAP:-hc_mean}"
    export TANDEM_ENGINE_QWEN4_DFLASH2_PROJ="${TANDEM_ENGINE_QWEN4_DFLASH2_PROJ:-fp8}"
    export TANDEM_ENGINE_QWEN4_DFLASH2_HEAD="${TANDEM_ENGINE_QWEN4_DFLASH2_HEAD:-nvfp4}"
    export TANDEM_ENGINE_QWEN4_DFLASH2_TREE="${TANDEM_ENGINE_QWEN4_DFLASH2_TREE:-auto}"
    export TANDEM_ENGINE_QWEN4_MTP_DEPTH=0
    ;;
  mtp)
    export TANDEM_ENGINE_QWEN4_DFLASH2_CKPT=""
    export TANDEM_ENGINE_QWEN4_MTP_DEPTH="${TANDEM_ENGINE_QWEN4_MTP_DEPTH:-1}"
    ;;
  none)
    export TANDEM_ENGINE_QWEN4_DFLASH2_CKPT=""
    export TANDEM_ENGINE_QWEN4_MTP_DEPTH=0
    ;;
  *) echo "Unknown DRAFTER='$DRAFTER' (expected dflash2|mtp|none)" >&2; exit 2 ;;
esac

cd "$TANDEM_DIR"
exec python -u server/app.py \
  --model "$PACK_DIR" \
  --drafter "$DRAFTER" \
  --vision "$VISION" \
  --host "$HOST" \
  --port "$PORT" \
  --max-len "$MAX_LEN" \
  --default-max-tokens "$DEFAULT_MAX_TOKENS"
