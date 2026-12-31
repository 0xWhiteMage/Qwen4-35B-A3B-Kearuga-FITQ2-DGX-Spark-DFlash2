#!/usr/bin/env bash
# Decode re-merge + large-context prefill experiment — consolidated pod session.
# Pre-registered in Kearuga evidence/research/decode-remerge-longctx-investigation-20261231.md
# Phases: setup (parallel download+build) -> decode A/B + exactness -> ctx256 ladder -> ctx512 attempt.
set -uo pipefail
R=/opt/bench/results/remerge
mkdir -p "$R" /opt/bench/models
cd /opt/bench

echo "== phase: setup start $(date -u +%H:%M:%SZ)" | tee "$R/setup.log"

# zig toolchain
if [ ! -x /opt/bench/zig-aarch64-linux-0.17.0/zig ]; then
  ( wget -q https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz -O /tmp/zig.tar.xz \
    && tar -C /opt/bench -xf /tmp/zig.tar.xz && rm /tmp/zig.tar.xz ) >> "$R/setup.log" 2>&1 &
fi

# source: the candidate branch
if [ ! -d tf-src/.git ]; then
  git clone --depth 50 --branch integrate/decode-remerge-20261231 \
    https://github.com/0xWhiteMage/TensorFold.git tf-src >> "$R/setup.log" 2>&1 &
fi

# models (parallel with everything; throttled unauthenticated — start early)
( if [ ! -f /opt/bench/models/kearuga-fitq2/fitq_manifest.json ]; then
    hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw --local-dir /opt/bench/models/kearuga-fitq2 \
      > "$R/dl-target.log" 2>&1
  fi
  if [ ! -f /opt/bench/models/dflash2-radixark-bf16/model.safetensors ]; then
    hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /opt/bench/models/dflash2-radixark-bf16 \
      > "$R/dl-drafter.log" 2>&1
  fi
  echo done > "$R/DOWNLOADS-OK" ) &

wait
echo "== phase: downloads+clone settled $(date -u +%H:%M:%SZ)" | tee -a "$R/setup.log"

# build
cd /opt/bench/tf-src
if [ ! -x zig-out/native/bin/tensorfold-native ]; then
  echo "== phase: build start $(date -u +%H:%M:%SZ)" | tee -a "$R/setup.log"
  /opt/bench/zig-aarch64-linux-0.17.0/zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc > "$R/build.log" 2>&1
  echo "build rc=$? $(date -u +%H:%M:%SZ)" | tee -a "$R/setup.log"
fi
ls -la zig-out/native/bin/tensorfold-native >> "$R/setup.log" 2>&1 || { echo BUILD-MISSING | tee -a "$R/setup.log"; exit 1; }
sha256sum zig-out/native/bin/tensorfold-native | tee "$R/binary.sha256"
git rev-parse HEAD | tee "$R/tf-commit.txt"

# pinned tokenizer assets
TOKDIR=zig-out/native/share/tensorfold/tokenizers/qwen4-ultra
mkdir -p "$TOKDIR"
for f in tokenizer.json chat_template.jinja; do
  [ -f "$TOKDIR/$f" ] || curl -fL --retry 3 -o "$TOKDIR/$f" "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/$f" >> "$R/setup.log" 2>&1
done
( cd "$TOKDIR"
  echo 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  tokenizer.json' | sha256sum -c - >> "$R/setup.log" 2>&1
  echo '33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0  chat_template.jinja' | sha256sum -c - >> "$R/setup.log" 2>&1 )

# wait for models before serving phases
for i in $(seq 1 1200); do [ -f "$R/DOWNLOADS-OK" ] && break; sleep 5; done
echo "== phase: setup done $(date -u +%H:%M:%SZ)" | tee -a "$R/setup.log"
touch "$R/SETUP-OK"
