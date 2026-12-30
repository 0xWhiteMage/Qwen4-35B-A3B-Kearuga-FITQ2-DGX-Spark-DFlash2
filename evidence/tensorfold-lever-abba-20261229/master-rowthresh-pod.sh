#!/usr/bin/env bash
# Master orchestration for the row-threshold validation pod run.
# Expects pod_setup_gb10.sh and probe-row-threshold-pod.sh in /root/.
# Writes everything under /root/results/ and tars it to /root/results.tgz.
set -uo pipefail
RES=/root/results
mkdir -p "$RES" "$RES/logs"
exec > "$RES/master-console.log" 2>&1

echo "=== master start $(date -u +%FT%TZ) ==="
uname -a
nvidia-smi | head -12 || true

# 1. Provision: clone integration branch, download pack + drafter, build.
TF_BRANCH=integrate/serve-upstream-20261230 bash /root/pod_setup_gb10.sh > "$RES/setup.log" 2>&1
rc_setup=$?
echo "SETUP_RC=$rc_setup"
for f in /opt/bench/logs/tf-src/*.log; do
  [ -f "$f" ] && { echo "--- tail $f ---"; tail -15 "$f"; }
done > "$RES/setup-tails.log" 2>&1
cp /opt/bench/setup-receipt.txt "$RES/" 2>/dev/null || true

# 2. Probe.
if [ "$rc_setup" = 0 ]; then
  BIN=/opt/bench/tf-src/zig-out/native/bin/tensorfold-native bash /root/probe-row-threshold-pod.sh > "$RES/probe-driver.log" 2>&1
  echo "PROBE_RC=$?"
  cp -r /opt/bench/results/probe-rowthresh "$RES/probe" 2>/dev/null || true
  cp /opt/bench/tf-commit.txt "$RES/" 2>/dev/null || true
else
  echo "setup failed — probe skipped"
fi

# 3. Collect everything.
cp /opt/bench/logs/tf-src/*.log "$RES/logs/" 2>/dev/null || true
echo "=== master end $(date -u +%FT%TZ) ==="
cd /root && tar czf results.tgz results 2>/dev/null
echo MASTER_DONE
touch /root/MASTER_DONE
