#!/usr/bin/env bash
set -u
cd /opt/bench/tf-src || exit 2
cp -f zig-out/native/bin/tensorfold-native /opt/bench/tensorfold-native-diagnostic-4adc 2>/dev/null || true
git checkout -- zig/src/families/qwen4/cuda_draw.zig zig/src/families/qwen4/engine.zig zig/src/families/qwen4/lanes_adapter.zig zig/src/families/qwen4/state.zig zig/src/families/qwen4/dflash2_ops.zig 2>/dev/null || true
git fetch origin prototype/qwen4-dflash2-fp8-pruned || exit 3
git checkout a17aaab15ade21a80a2737fff70022d68b2df993 || exit 4
head=$(git rev-parse HEAD)
echo "head=$head" | tee /opt/bench/build-fp8pruned-status.txt
set +e
/opt/bench/zig-aarch64-linux-0.17.0/zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc > /opt/bench/build-fp8pruned.log 2>&1
rc=$?
set -e
echo "rc=$rc" | tee -a /opt/bench/build-fp8pruned-status.txt
if [ "$rc" = 0 ]; then
  ls -l zig-out/native/bin/tensorfold-native | tee -a /opt/bench/build-fp8pruned-status.txt
  sha256sum zig-out/native/bin/tensorfold-native | tee -a /opt/bench/build-fp8pruned-status.txt
  echo BUILD_FP8PRUNED_OK | tee -a /opt/bench/build-fp8pruned-status.txt
else
  echo BUILD_FP8PRUNED_FAILED | tee -a /opt/bench/build-fp8pruned-status.txt
fi
exit "$rc"
