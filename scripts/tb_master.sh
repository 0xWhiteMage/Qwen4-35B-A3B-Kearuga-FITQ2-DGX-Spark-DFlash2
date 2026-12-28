#!/usr/bin/env bash
# Track B conversion master v2: paths on /root (loop-backed 242GB fs, 240+ free).
# Overlay (/opt/bench) only holds the read-only input.
set -u
RESULTS=/root/results/track-b
WORK=/root/tb-work
OUT=/root/tb-out/qwen4-clean-fitq201-plain8dense-exactple
SRC=/opt/bench/hf/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8
TARGET_BPW="${TARGET_BPW:-5.7}"
mkdir -p "$RESULTS" "$WORK" "$(dirname "$OUT")"
export HF_HOME=/opt/bench/hf

echo "=== TB_MASTER v2 start $(date -u +%FT%TZ) bpw=$TARGET_BPW ==="
df -h / /root | tail -2

# --- streams-deletion watcher: fires when 'writing:' appears in convert log ---
(
  while true; do
    if grep -aq "writing:" "$RESULTS/convert.log" 2>/dev/null; then
      echo "STREAMS_WATCHER: writing phase detected $(date -u +%FT%TZ), deleting streams" >> "$RESULTS/watcher.log"
      sleep 5
      rm -rf "$WORK/streams" 2>/dev/null
      echo "STREAMS_WATCHER: streams deleted $(date -u +%FT%TZ)" >> "$RESULTS/watcher.log"
      df -h /root | tail -1 >> "$RESULTS/watcher.log"
      break
    fi
    sleep 30
  done
) &
WATCHER_PID=$!
echo "streams watcher pid $WATCHER_PID"

echo "=== TB_CONVERT start $(date -u +%FT%TZ) ==="
python3 -m fitq.cli convert "$SRC" "$OUT" \
  --bpw "$TARGET_BPW" \
  --fast-conversion \
  --table exact \
  --embedding exact \
  --head exact \
  --mtp fq4 \
  --vision int8 \
  --max-expert-codes 2 \
  --starts 2 \
  --role-widths attn=plain8 \
  --role-widths linear_attn=plain8 \
  --role-widths shared=plain8 \
  --role-widths experts=fq5,fq6 \
  --work "$WORK" \
  --shard-gb auto \
  -y \
  > "$RESULTS/convert.log" 2>&1
rc=$?
echo "TB_CONVERT_RC=$rc $(date -u +%FT%TZ)"
kill $WATCHER_PID 2>/dev/null

if [ "$rc" = 0 ]; then
  echo "=== TB_VERIFY start $(date -u +%FT%TZ) ==="
  python3 -m fitq.cli verify "$OUT" > "$RESULTS/verify.log" 2>&1
  echo "TB_VERIFY_RC=$? $(date -u +%FT%TZ)"
fi
echo "=== TB_MASTER done $(date -u +%FT%TZ) ==="
