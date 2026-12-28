#!/usr/bin/env bash
# TB chain v2 — fixed process detection (no regex alternation bugs)
RESULTS=/root/results/track-b
MASTER_PID_FILE=/root/results/track-b/master.pid
echo "TB_CHAIN2 armed $(date -u +%FT%TZ)" >> "$RESULTS/chain.log"
while true; do
  if grep -aq "TB_VERIFY_RC" "$RESULTS/master.log" 2>/dev/null; then break; fi
  if grep -aq "TB_MASTER done" "$RESULTS/master.log" 2>/dev/null; then break; fi
  # death detection: master script AND any fitq conversion python both absent
  m_alive=0; c_alive=0
  pgrep -f "tb_master" >/dev/null 2>&1 && m_alive=1
  pgrep -f "fitq" | while read -r p; do
    grep -q "convert" "/proc/$p/cmdline" 2>/dev/null && echo conv
  done | grep -q conv && c_alive=1
  if [ "$m_alive" = 0 ] && [ "$c_alive" = 0 ]; then
    if ! grep -aq "TB_CONVERT_RC=0" "$RESULTS/master.log" 2>/dev/null; then
      echo "TB_CHAIN2: conversion died without completing $(date -u +%FT%TZ)" >> "$RESULTS/chain.log"
      exit 1
    fi
  fi
  sleep 60
done
vrc=$(grep -a "TB_VERIFY_RC" "$RESULTS/master.log" 2>/dev/null | tail -1 | grep -oE "=[0-9]+" | tr -d "=")
echo "TB_CHAIN2: verify rc='$vrc' $(date -u +%FT%TZ)" >> "$RESULTS/chain.log"
if [ "$vrc" = "0" ]; then
  echo "TB_CHAIN2: firing eval $(date -u +%FT%TZ)" >> "$RESULTS/chain.log"
  bash /root/tb-eval/tb_eval_pod.sh > "$RESULTS/eval-launch.log" 2>&1
  echo "TB_CHAIN2: eval done rc=$? $(date -u +%FT%TZ)" >> "$RESULTS/chain.log"
else
  echo "TB_CHAIN2: verify not clean or missing, eval NOT fired" >> "$RESULTS/chain.log"
fi
