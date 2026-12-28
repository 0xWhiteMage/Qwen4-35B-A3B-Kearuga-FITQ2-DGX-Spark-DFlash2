#!/usr/bin/env bash
# Turnkey REXL3 FITQ 2.0 -> EXL3 streaming converter (requires REXL3 PR #273 @ 67b29c2+ and >= 150 GiB free disk).
# WARNING: Lossy re-quantization (FITQ fq5/fq6 -> BF16 -> whole-bit EXL3). Re-measure KL/top-1 before citing quality.
set -euo pipefail

REXL3_DIR="${REXL3_DIR:-./REXL3}"
SRC="${PACK_DIR:-/models/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw}"
OUT="${OUT_DIR:-/models/qwen4-35b-a3b-kearuga-fitq2-5.7-exl3}"
PROFILE="${BITS_PROFILE:-balanced}" # balanced (6b) | compact (5b experts) | high (8b)
BITS="${BITS:-}"
BATCH="${BATCH:-32}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
PACK_NAME="${PACK_NAME:-Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw-REXL3}"

if [ -z "$BITS" ]; then
  case "$PROFILE" in
    balanced) BITS="expert=6,attention=6,shared_expert=6,head=6,mtp=6" ;;
    compact)  BITS="expert=5,attention=6,shared_expert=6,head=6,mtp=6" ;;
    high)     BITS="expert=8,attention=8,shared_expert=8,head=8,mtp=8" ;;
    *) echo "Unknown BITS_PROFILE='$PROFILE' (expected balanced|compact|high)" >&2; exit 2 ;;
  esac
fi

mkdir -p "$OUT"
export GB_QUANT_SO="${GB_QUANT_SO:-$REXL3_DIR/target/release/libgb_quant.so}"
export CUDART_SO="${CUDART_SO:-$CUDA_HOME/lib64/libcudart.so}"
export TORCH_THREADS="${TORCH_THREADS:-8}"

"$REXL3_DIR/target/release/rexl3-serve" --pack-layout --model "$SRC" > "$OUT/layout.json"

python3 "$REXL3_DIR/tools/fitq_stream_pack.py" --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --list-groups \
  | awk '{print $1}' | while read -r g; do
      echo "[convert_rexl3] encoding group=$g bits=$BITS"
      python3 "$REXL3_DIR/tools/fitq_stream_pack.py" --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" \
        --group "$g" --bits "$BITS" --batch "$BATCH"
    done

python3 "$REXL3_DIR/tools/fitq_stream_pack.py" --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --ngram
python3 "$REXL3_DIR/tools/fitq_stream_pack.py" --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" \
  --assemble --bits "$BITS" --name "$PACK_NAME"
echo "[convert_rexl3] DONE -> $OUT (re-measure QuantMark KL/top-1 before publishing)"
