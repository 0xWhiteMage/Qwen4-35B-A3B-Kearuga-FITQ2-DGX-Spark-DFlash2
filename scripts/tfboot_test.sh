#!/usr/bin/env bash
# Instrumented patient TensorFold boot test on Track B pack
TF=/opt/bench/tfsrc/zig-out/native/bin/tensorfold-native
PACK=/root/tb-out/qwen4-clean-fitq201-plain8dense-exactple
RES=/root/results/track-b/tfboot
mkdir -p "$RES"
LOG=$RES/instr.log
echo "TFBOOT_TEST_START $(date -u +%FT%TZ)" >> "$LOG"

setsid nohup "$TF" serve "$PACK" --host 127.0.0.1 --port 8899 --name kearuga-tb-fitq201 \
  > "$RES/tf-serve.log" 2>&1 < /dev/null &
echo $! > "$RES/tf-serve.pid"
pid=$(cat "$RES/tf-serve.pid")
echo "serve pid $pid" >> "$LOG"

for i in $(seq 1 120); do
  if [ ! -d /proc/$pid ]; then echo "PROC_EXITED at sample $i" >> "$LOG"; break; fi
  rchar=$(awk '/^rchar/ {print $2}' /proc/$pid/io 2>/dev/null)
  rss=$(awk '/VmRSS/ {print $2}' /proc/$pid/status 2>/dev/null)
  cpu=$(ps -o %cpu= -p $pid 2>/dev/null | tr -d ' ')
  nthreads=$(ls /proc/$pid/task 2>/dev/null | wc -l)
  states=$(cat /proc/$pid/task/*/stat 2>/dev/null | awk '{print $3}' | sort | uniq -c | tr '\n' ' ')
  echo "s$i rchar=${rchar} rss_kb=${rss} cpu=${cpu} threads=${nthreads} states=${states}" >> "$LOG"
  # health probe
  if curl -s -m 2 http://127.0.0.1:8899/health 2>/dev/null | grep -q .; then
    echo "HEALTH_OK at sample $i ($(date -u +%FT%TZ))" >> "$LOG"
    curl -s -m 2 http://127.0.0.1:8899/health > "$RES/tf-health.json" 2>/dev/null
    break
  fi
  sleep 30
done
echo "TFBOOT_TEST_END $(date -u +%FT%TZ)" >> "$LOG"
