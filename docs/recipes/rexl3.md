# REXL3 recipe — Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw) → EXL3 bridge

REXL3 serves **EXL3 packs only** — it does not load FITQ 2.0 directly. The Kearuga bridge scripts (`tools/fitq_loader.py`, `tools/fitq_stream_pack.py`) decode FITQ 2.0 records on CPU and stream them through REXL3's CUDA EXL3 encoder (`libgb_quant.so`) to emit a pack stock `rexl3-serve` loads.

> **Lossy re-quantization warning.** There is no `fq5`/`fq6` → EXL3 code-preserving transcode. EXL3 linear widths must be whole integers 1–8. Re-measure KL/top-1 after conversion before citing quality numbers.

- **Linked issue:** [REXL3/REXL3#272](https://github.com/REXL3/REXL3/issues/272)
- **Tools PR:** [REXL3/REXL3#273](https://github.com/REXL3/REXL3/pull/273) (`0xWhiteMage/REXL3:engine/fitq-exl3-bridge` @ `67b29c2`, includes `tools/test_fitq_bridge.py` 5/5 OK)
- **Docs PR:** [REXL3/REXL3#274](https://github.com/REXL3/REXL3/pull/274) (`0xWhiteMage/REXL3:engine/fitq2-qwen4-recipe-doc` @ `18aada8`)
- **Status:** **`[PROVEN]`** CPU bridge unit tests (`tools/test_fitq_bridge.py` 5/5 OK, zero-dep fallback verified) + round-trip tests; **`[UNTESTED]`** full-model EXL3 encode + serve on this 5.70 bpw pack. *(PRs `#273` / `#274` pass all CI checks; `license/cla` awaits owner browser click.)*

## Build (Linux + CUDA host, GB10 / `sm_121`)

`libgb_quant.so` must be a CUDA build (not the `gb_quant_no_cuda` stub) matching `rexl3-serve`'s CUDA runtime.

```sh
git clone https://github.com/0xWhiteMage/REXL3.git
cd REXL3
git checkout engine/fitq-exl3-bridge

export CUDA_HOME=/usr/local/cuda-13.0
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export REXL3_CUDA_ARCH=sm_121
export REXL3_COMMIT="$(git rev-parse HEAD)"

env -u REXL3_NO_CUDA -u GB_NO_CUDA -u GB_CUDA_ARCH \
  cargo +1.89.0 build --release --locked -p gb-server --bin rexl3-serve
env -u REXL3_NO_CUDA -u GB_NO_CUDA -u GB_CUDA_ARCH \
  cargo +1.89.0 build --release --locked -p gb-quant --lib
```

Python bridge requires Python 3.11+ with `numpy` and `torch` (CPU torch suffices).

## Convert FITQ 2.0 → EXL3 (turnkey script)

```sh
REXL3_DIR=./REXL3 \
PACK_DIR=/models/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
OUT_DIR=/models/qwen4-35b-a3b-kearuga-fitq2-5.7-exl3 \
BITS_PROFILE=balanced \
  bash scripts/convert_rexl3.sh
# BITS_PROFILE: balanced (all 6b) | compact (expert=5, others 6) | high (all 8b) — or pass BITS=...
```

Manual 5-step flow:

```sh
SRC=/models/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
OUT=/models/qwen4-35b-a3b-kearuga-fitq2-5.7-exl3
mkdir -p "$OUT"

export GB_QUANT_SO="$PWD/target/release/libgb_quant.so"
export CUDART_SO="$CUDA_HOME/lib64/libcudart.so"
export TORCH_THREADS=8

# 1. Pack layout from source config.json (no GPU needed)
./target/release/rexl3-serve --pack-layout --model "$SRC" > "$OUT/layout.json"

# 2. Whole-bit EXL3 widths per role (all default to 8)
BITS="expert=6,attention=6,shared_expert=6,head=6,mtp=6"

# 3. Encode every group (GPU)
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --list-groups \
| awk '{print $1}' | while read -r g; do
    python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" \
      --group "$g" --bits "$BITS" --batch 32
  done

# 4. Exact-BF16 PLE table -> ngram_rows.safetensors (~38.15 GiB, CPU)
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --ngram

# 5. Assemble index, config, sidecar
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" \
  --assemble --bits "$BITS" --name "Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw-REXL3"
```

Plan **≥ 150 GiB free disk** (63.8 GiB source + 64–77 GiB output + ~38 GiB temporary during `--ngram`).

## Serve (turnkey script, DFlash2 preferred)

```sh
REXL3_DIR=./REXL3 \
EXL3_DIR=/models/qwen4-35b-a3b-kearuga-fitq2-5.7-exl3 \
DRAFT_DIR=/models/dflash2-exl3 \
SLOTS=16 MAX_MODEL_LEN=262144 PREFIX_CACHE=on \
  bash scripts/serve_rexl3.sh
```

Or invoke `rexl3-serve` directly (without `DRAFT_DIR`, drop `--draft` and use `--spec mtp`):

```sh
./target/release/rexl3-serve \
  --model "$OUT" \
  --allow-unvalidated-pack \
  --host 127.0.0.1 --port 8965 \
  --max-model-len 262144 \
  --slots 16 \
  --spec auto --draft "$DRAFT" \
  --prefix-cache on \
  --no-vision \
  --default-reasoning-effort high \
  --served-model-name default \
  --queue-timeout 1500
```

### Optimization levers (`crates/server/src/main.rs`)

| Knob | Recommended | Effect & status |
|---|---|---|
| `--spec auto --draft <dflash2-exl3>` | DFlash2 EXL3 drafter | `[UPSTREAM]` on separate `sage-rexl3-5.89` v0.1.4 GB10: code C1/C4 `90.9/179.0 → 103.8/221.2 tok/s`; `[UNTESTED]` on bridged 5.70 bpw pack |
| `--slots` | `16` (or `4`/`8`) | Concurrent lanes sharing the KV pool |
| `--prefix-cache on` | `on` | Reuses KV/GDN prefixes across multi-turn prompts |
| `--kv-dtype` | family default (override opt-in) | Optional KV compression when extending concurrency/context |
| `--prefill-chunk` / `--window-rows` | defaults | Optional prompt-chunk / speculative-window tuning (leave unset unless benchmarking) |
| `--no-vision` | set | Skips vision tower when serving text-only |
| `--allow-unvalidated-pack` | required | Bridged pack is not a release-fingerprinted validated pack |
| `crc32.txt` + `--verify-pack` | optional | Generate via `rexl3-serve --print-crc32 --model "$OUT" > "$OUT/crc32.txt"` |
| Cold-start warm-up | ~50 s | 38.15 GiB `ngram_rows.safetensors` faults into page cache on early requests |
