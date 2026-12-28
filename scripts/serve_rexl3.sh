#!/usr/bin/env bash
# Turnkey REXL3 serving launcher for a bridged EXL3 pack from scripts/convert_rexl3.sh.
# NOTE: Serving the bridged 5.70 bpw pack is [UNTESTED] on GB10 hardware.
set -euo pipefail

REXL3_DIR="${REXL3_DIR:-./REXL3}"
OUT="${EXL3_DIR:-/models/qwen4-35b-a3b-kearuga-fitq2-5.7-exl3}"
DRAFT="${DRAFT_DIR:-}"           # optional EXL3 DFlash2 drafter (uses --spec auto --draft "$DRAFT")
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8965}"
SLOTS="${SLOTS:-16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
SPEC="${SPEC:-}"                 # auto | mtp | copy | none (auto-selected below)
PREFIX_CACHE="${PREFIX_CACHE:-on}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
SERVED_NAME="${SERVED_NAME:-default}"
QUEUE_TIMEOUT="${QUEUE_TIMEOUT:-1500}"

ARGS=(
  --model "$OUT"
  --allow-unvalidated-pack
  --host "$HOST"
  --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN"
  --slots "$SLOTS"
  --prefix-cache "$PREFIX_CACHE"
  --no-vision
  --default-reasoning-effort "$REASONING_EFFORT"
  --served-model-name "$SERVED_NAME"
  --queue-timeout "$QUEUE_TIMEOUT"
)

if [ -n "$DRAFT" ]; then
  ARGS+=(--spec "${SPEC:-auto}" --draft "$DRAFT")
else
  ARGS+=(--spec "${SPEC:-mtp}")
fi

if [ -n "${KV_DTYPE:-}" ]; then
  ARGS+=(--kv-dtype "$KV_DTYPE")
fi

exec "$REXL3_DIR/target/release/rexl3-serve" "${ARGS[@]}"
