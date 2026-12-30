#!/usr/bin/env bash
# Adoption validation master: integration branch 9db0059ba2 on a GB10 pod.
# Pre-registered protocol: tensorfold-integration-adoption-validation-20261231.md.
# Runs after pod_setup_gb10.sh (binary + models staged). Collects all evidence
# into /opt/bench/results/adoption/ and prints ADOPTION_MASTER_DONE at the end.
set -u
OUT=/opt/bench/results/adoption
BIN=/opt/bench/tf-src/zig-out/native/bin/tensorfold-native
TESTBIN=/opt/bench/tf-src/zig-out/bin/tf-cuda-test
SRC=/opt/bench/tf-src
PORT=8899
mkdir -p "$OUT"
rm -rf "$OUT"/* 2>/dev/null || true

echo "== adoption master start $(date -u +%FT%TZ) ==" | tee "$OUT/master.log"

# ---- phase 0: commit/binary verification ----
{
  echo "want commit: 9db0059ba2"
  echo "tf-commit.txt: $(cat /opt/bench/tf-commit.txt 2>/dev/null || echo MISSING)"
  echo "src HEAD: $(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo MISSING)"
  sha256sum "$BIN" 2>/dev/null || echo "BIN MISSING"
} | tee "$OUT/commit-receipt.txt"

# ---- phase 1: incremental build of the cuda test runner (device tests) ----
echo "== building cuda-test-runner ==" | tee -a "$OUT/master.log"
(cd "$SRC" && /opt/bench/zig-aarch64-linux-0.17.0/zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc cuda-test-runner > "$OUT/testbuild.log" 2>&1)
echo "testbuild rc=$?" | tee -a "$OUT/master.log"
ls -la "$TESTBIN" >> "$OUT/testbuild.log" 2>&1 || echo "TESTBIN MISSING" >> "$OUT/testbuild.log"

boot() { # name env...
  local name="$1"; shift
  env TF_INDEXED_SUFFIX=0 TF_SUFFIX_VOTE=0 TF_EDIT_COPY_DRAFT=0 "$@" "$BIN" serve /opt/bench/models/kearuga-fitq2 \
    --name kearuga-fitq2 --host 127.0.0.1 --port $PORT --parallel 4 --context 8192 \
    --embedding-residency auto --drafter /opt/bench/models/dflash2-radixark-bf16 --temperature 0 \
    > "$OUT/serve-$name.log" 2>&1 &
  local pid=$!
  echo "$pid" > "$OUT/pid-$name"
  local healthy=0
  for i in $(seq 1 600); do
    if curl -fsS "http://127.0.0.1:$PORT/health" > "$OUT/health-$name.json" 2>/dev/null; then healthy=1; break; fi
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 1
  done
  echo "boot $name healthy=$healthy pid=$pid" | tee -a "$OUT/master.log"
  [ "$healthy" = 1 ]
}

unboot() {
  local name="$1"
  local pid
  pid=$(cat "$OUT/pid-$name" 2>/dev/null || echo "")
  [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
  sleep 3
  [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null || true
  sleep 1
}

runprobe() { # name subcommand
  python3 /opt/bench/recipe/scripts/adoption_probe.py "$2" > "$OUT/probe-$1.json" 2> "$OUT/probe-$1.err"
  echo "probe $1 rc=$? bytes=$(wc -c < "$OUT/probe-$1.json" 2>/dev/null || echo 0)" | tee -a "$OUT/master.log"
}

# ---- phase 2: config 1 prod — full battery ----
if boot prod env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 TF_QWEN4_DFLASH_VOCAB=98592 TF_QWEN4_DFLASH_FP8=0; then
  runprobe prod full
else
  echo "BOOT-PROD-FAILED" | tee -a "$OUT/master.log"
fi
unboot prod

# ---- phase 3: config 2 baseline OPTINS=0 ----
if boot baseline env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=0 TF_QWEN4_DFLASH_VOCAB=0 TF_QWEN4_DFLASH_FP8=0; then
  runprobe baseline smoke
  runprobe baseline-mini miniexact
else
  echo "BOOT-BASELINE-FAILED" | tee -a "$OUT/master.log"
fi
unboot baseline

# ---- phase 4: config 3 fp8-proto ----
if boot fp8 env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 TF_QWEN4_DFLASH_VOCAB=98592 TF_QWEN4_DFLASH_FP8=1; then
  runprobe fp8 smoke
  runprobe fp8-mini miniexact
else
  echo "BOOT-FP8-FAILED" | tee -a "$OUT/master.log"
fi
unboot fp8

# ---- phase 5: config 4 unpruned-cublas ----
if boot unpruned env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 TF_QWEN4_DFLASH_VOCAB=0 TF_QWEN4_DFLASH_FP8=0; then
  runprobe unpruned smoke
else
  echo "BOOT-UNPRUNED-FAILED" | tee -a "$OUT/master.log"
fi
unboot unpruned

# ---- phase 6: device tests ----
if [ -x "$TESTBIN" ]; then
  echo "== tf-cuda-test fitq-contract ==" | tee -a "$OUT/master.log"
  timeout 1200 "$TESTBIN" fitq-contract > "$OUT/fitq-contract.log" 2>&1
  echo "fitq-contract rc=$?" | tee -a "$OUT/master.log"
else
  echo "TESTBIN missing — device tests skipped" | tee -a "$OUT/master.log"
fi

# ---- phase 7: sticky-error scan across all serve logs ----
{
  echo "== serve-log scan =="
  grep -c "Qwen4ProjectionShape" "$OUT"/serve-*.log 2>/dev/null || true
  grep -il "panic\|sticky\|poison" "$OUT"/serve-*.log 2>/dev/null || echo "no panic/sticky lines"
} | tee "$OUT/serve-scan.txt"

echo "== adoption master done $(date -u +%FT%TZ) ==" | tee -a "$OUT/master.log"
echo ADOPTION_MASTER_DONE
