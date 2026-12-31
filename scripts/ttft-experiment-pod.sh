#!/usr/bin/env bash
# TTFT/prefill experiment master — runs on a fresh GB10 pod (Pytorch CUDA template).
# Phases: setup (clone+build+models, parallel) -> experiment matrix -> results in /opt/bench/results/ttft/
set -uo pipefail

R=/opt/bench/results/ttft
mkdir -p "$R"
exec > >(tee -a "$R/master.log") 2>&1

echo "== phase: setup start $(date -u +%H:%M:%SZ)"
cd /opt
mkdir -p bench && cd bench

# --- parallel: zig download + repo clone + model download ---
if [ ! -x /opt/bench/zig-aarch64-linux-0.17.0/zig ]; then
  (curl -sL https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz | tar xJ -C /opt/bench) &
fi
if [ ! -d /opt/bench/tf-src/.git ]; then
  (git clone --depth 1 -b serve/kearuga-qwen4-fitq2-dflash2 https://github.com/0xWhiteMage/TensorFold.git /opt/bench/tf-src) &
fi
if [ ! -d /opt/bench/models/kearuga-fitq2 ]; then
  (mkdir -p /opt/bench/models && cd /opt/bench/models && \
   hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw --local-dir kearuga-fitq2 > "$R/dl-target.log" 2>&1; \
   hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2-radixark-bf16 > "$R/dl-drafter.log" 2>&1; \
   echo dl-done) &
fi
wait
echo "== phase: downloads settled $(date -u +%H:%M:%SZ)"
ls /opt/bench/tf-src/zig-out 2>/dev/null; ls /opt/bench/models/ 2>/dev/null
ls /opt/bench/models/kearuga-fitq2/fitq_manifest.json /opt/bench/models/dflash2-radixark-bf16/model.safetensors 2>&1 | head -3

# --- build (product graph) ---
cd /opt/bench/tf-src
if [ ! -x zig-out/native/bin/tensorfold-native ]; then
  echo "== phase: build start $(date -u +%H:%M:%SZ)"
  /opt/bench/zig-aarch64-linux-0.17.0/zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc > "$R/build.log" 2>&1
  echo "build rc=$? $(date -u +%H:%M:%SZ)"
fi
ls -la zig-out/native/bin/tensorfold-native || { echo BUILD-MISSING; exit 1; }
sha256sum zig-out/native/bin/tensorfold-native | tee "$R/binary.sha256"
git rev-parse HEAD | tee "$R/tf-commit.txt"

# --- pinned tokenizer assets (zig build does not install them; docs/recipes/tensorfold.md gotcha) ---
TOKDIR=zig-out/native/share/tensorfold/tokenizers/qwen4-ultra
mkdir -p "$TOKDIR"
for f in tokenizer.json chat_template.jinja; do
  [ -f "$TOKDIR/$f" ] || curl -fL --retry 3 -o "$TOKDIR/$f" "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/$f"
done
( cd "$TOKDIR"
  echo 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  tokenizer.json' | sha256sum -c - || echo TOKENIZER-SHA-FAIL
  echo '33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0  chat_template.jinja' | sha256sum -c - || echo TEMPLATE-SHA-FAIL )

# --- tooling check ---
which nsys && nsys --version | head -1 || echo "no nsys" | tee "$R/nsys-check.txt"
which nsys > /dev/null 2>&1 && nsys --version 2>/dev/null | head -1 | tee "$R/nsys-check.txt" || echo "no-nsys" | tee "$R/nsys-check.txt"

echo "== phase: setup done $(date -u +%H:%M:%SZ)"
touch "$R/SETUP-OK"
