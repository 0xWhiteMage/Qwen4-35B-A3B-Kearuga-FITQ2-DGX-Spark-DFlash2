# TensorFold recipe — Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw)

Serves **[`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** natively through TensorFold's `families/qwen4` backend on CUDA (DGX Spark GB10 / `sm_121`) with **DFlash2 speculative decoding** (`#12043`). No flag selects FITQ 2.0 — TensorFold detects it from `fitq_manifest.json` and `config.json` (`quantization_config.quant_method == "fitq"`).

- **Serving branch:** `0xWhiteMage/TensorFold:serve/kearuga-qwen4-fitq2-dflash2` @ `746bbf692fda40b11292cd95cfa5601094cdb7e1` (= validated `9db0059ba2` + harness-only oracle fix) — upstream `main` `ad41792ab1` (30 Dec 2026) + draft FITQ 2.0 PR `#12327` + the downstream-only `#12414` cuBLASLt opt-in and `#12418`-style pruned-head behavior, plus the GDN CUDA header fix, the default-off FP8-pruned DFlash2 prototype, and the validated long/wide-prefill projection-shape fix. Adopted 31 Dec 2026 after a GB10 validation battery (4/4 boot corners, 14/14 exactness, 7,481-token long context, speed ratios 1.04/1.01 vs archived); evidence in [`../../evidence/tensorfold-lever-abba-20261229/adoption-validation/`](../../evidence/tensorfold-lever-abba-20261229/). The pre-integration pin is preserved as branch `serve/kearuga-qwen4-fitq2-preintegration-rollback`.
- **Merged upstream:** `#12324` (parallel shard verification; cold boot **2,431 s → 32.7 s** in the archived sweep) and `#12413` (multi-slot lone DFlash2 prices) are now in `ashhart/TensorFold` `main`; the serving branch is rebased onto that main.
- **Still downstream-carried:** `#12327` (Qwen4 FITQ 2.0) remains draft and `#12414` (`TF_QWEN4_DFLASH_CUBLAS`) was withdrawn upstream after the exactness review, so the serving branch carries them downstream. `#12418` (`TF_QWEN4_DFLASH_VOCAB`) is merged upstream; only the FP8-pruned extension remains local. No monolithic patch is needed.
- **Other merged upstream features in the branch:** `#12043` (DFlash2 `--drafter` on FITQ), `#12149` (SIMD FITQ2 decode/FWHT), `#12362` (`TF_QWEN4_PLE_POPULATE=1` for exact-BF16 PLE), `#12200`, `#12263`, `#11440`, `#11041`, `#10256`.
- **Measurement status:** the 28 Dec speed table below is archived data from predecessor branch `eefe98f7a` / upstream `1272373b1b`. Fresh 29 Dec focused lever measurements on the current serving branch are archived in [`../../evidence/tensorfold-lever-abba-20261229/`](../../evidence/tensorfold-lever-abba-20261229/) and summarized in [`../serving-levers.md`](../serving-levers.md); they are not a replacement for the full 36-arm matrix.

## Numeric contract: runtime A8, not exact-activation execution

The current TensorFold FITQ2 CUDA serving path uses direct low-bit weight kernels and **dynamically quantizes BF16 activations to int8 at runtime in 128-wide blocks** (the FITQ A8 route). “Exact” in the benchmark tables means two narrower things only: sensitive tensors are stored exactly (BF16/FP32/plain8 as documented), and archived drafted greedy outputs matched the corresponding non-drafted greedy outputs token-for-token. It does **not** mean exact-activation execution, zero-loss inference, or bit equality to a BF16 model.

An exact-activation FITQ CUDA path is a separate research direction (for example TensorFold `#12465`'s FITQ-on-EXL3 kernels). It is **not** part of this serving recipe yet and currently lacks the Qwen4 mixed fq5/fq6 routed-expert path. Do not describe the recipe below as exact-activation serving.

## 1. Build (Zig 0.17.0 + CUDA 13)

All-in-one serving branch (`0xWhiteMage/TensorFold:serve/kearuga-qwen4-fitq2-dflash2` @ `746bbf692fda40b11292cd95cfa5601094cdb7e1` = validated `9db0059ba24447eecc9cefb561790bc8c8022895` + harness-only oracle fix — upstream `main` `ad41792ab1`, `#12327` FITQ 2.0 support, the downstream-only `#12414` opt-in, `#12418`-style pruned-head support, FP8-pruned DFlash2 support, and the validated wide-prefill fix):

```sh
git clone -b serve/kearuga-qwen4-fitq2-dflash2 https://github.com/0xWhiteMage/TensorFold.git
cd TensorFold
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
# -> zig-out/native/bin/tensorfold-native
```

Do **not** pass `-Dflashnext-qwen4-moe`: FITQ 2.0 routes only through `families/qwen4`, and the `-Dgpu` product set refuses that flag.

**Tokenizer asset gotcha:** `zig build -Dgpu=spark` does **not** install `share/tensorfold/tokenizers/qwen4-ultra/{tokenizer.json,chat_template.jinja}`. Copy both files from `Qwen/Qwen4-35B-A3B` (`tokenizer-compat/`, dereferenced) and verify SHA-256:

- `tokenizer.json`: `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`
- `chat_template.jinja`: `33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0`

## 2. Fetch target pack + DFlash2 drafter

```sh
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./models/kearuga-fitq2
python -m fitq.cli verify ./models/kearuga-fitq2

# Best all-around BF16 DFlash2 drafter (model.safetensors, 754 MiB)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir ./models/dflash2-radixark-bf16

# Optional alternative (slightly faster on math_on: 87.7 vs 86.2 tok/s)
hf download incoai/Qwen4-35B-A3B-DFlash2 \
  --local-dir ./models/dflash2-incoai-bf16
```

Place `./models/kearuga-fitq2` on local NVMe/overlay (avoid FUSE — FUSE slowed shard checks to ~583 MB/s).

## 3. Serve — Best DFlash2 Recipes on One DGX Spark

### A. Best all-around interactive + concurrent (`--parallel 4`, `g5_v98k_rx_par4`)

Turnkey launcher (wraps all profiles below):

```sh
PACK_DIR=./models/kearuga-fitq2 DRAFTER_DIR=./models/dflash2-radixark-bf16 MODE=balanced \
  bash scripts/serve_tensorfold.sh
```

With the serving branch's downstream opt-ins enabled (the turnkey launcher does this by default):

```sh
export TF_QWEN4_PLE_POPULATE=1
export TF_QWEN4_AGG_PREFILL=1
export TF_QWEN4_DFLASH_CUBLAS=1
export TF_QWEN4_DFLASH_VOCAB=98592
export TF_QWEN4_DFLASH_PRICES_MS="20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69"

zig-out/native/bin/tensorfold-native serve ./models/kearuga-fitq2 \
  --name kearuga-fitq2 \
  --drafter ./models/dflash2-radixark-bf16 \
  --parallel 4 \
  --context 65536 \
  --temperature 0
```

*(Add `--embedding-residency host` to move the 0.947 GiB BF16 `embed_tokens` off GPU — lowers effective decoder bpw `6.084 → 5.852` at virtually identical speed: `59.5 tok/s` `tg128`, `106.7` `code_off`, `119.2` C4 code.)*

### B. Same serving branch with the downstream opt-ins disabled

Use this ablation to compare against the full BF16 DFlash2 head and row-dot draft projections. `#12413` is merged upstream, so measured lone prices apply at `--parallel > 1`; the old `--parallel 1` restriction is gone.

```sh
TF_QWEN4_PLE_POPULATE=1 \
TF_QWEN4_DFLASH_CUBLAS=0 \
TF_QWEN4_DFLASH_VOCAB=0 \
TF_QWEN4_DFLASH_PRICES_MS="20.46,22.47,24.49,26.50,28.51,30.52,32.54,34.55,14.70" \
zig-out/native/bin/tensorfold-native serve ./models/kearuga-fitq2 \
  --name kearuga-fitq2 \
  --drafter ./models/dflash2-radixark-bf16 \
  --parallel 4 \
  --context 8192 \
  --temperature 0
```

### C. High-concurrency server (`--parallel 16` or `32`)

Use `--parallel 16` with `TF_QWEN4_AGG_PREFILL=1` (archived best: `187.9 tok/s` C16 DFlash2 + `110.5 tok/s` lone `code_off` with the opt-ins; or `--no-drafts` for `202.0 tok/s` plain C16). `--parallel 32` reached `216.4 tok/s` aggregate (`32/32` OK; `TF_QWEN4_PLE_POPULATE=1` gracefully skips if free room < 40.96 GB).

### Optional prototype / flags to skip / caveats

- **`TF_QWEN4_DFLASH_CUBLAS=1` exactness boundary:** this downstream-only opt-in can change draft-projection bits because cuBLASLt does not use the staged row-dot kernel's reduction order. The archived GB10 receipt showed final committed greedy tokens equal; it did not prove byte equality of draft logits. Target verification still decides every emitted token. TensorFold PR `#12414` was withdrawn because upstream requires a pinned byte-equal reduction even behind an opt-in; use `TENSORFOLD_OPTINS=0` or `TF_QWEN4_DFLASH_CUBLAS=0` for the staged row-dot baseline.
- **Optional prototype `TF_QWEN4_DFLASH_FP8=1`:** with `TF_QWEN4_DFLASH_VOCAB=98592`, the current serving branch quantizes the same 98,592-row pruned head to weight-only FP8. In the fresh focused GB10 ABBA this improved serial workloads by about **+4–8%** (`code ×1.056`, `prose ×1.076`, `json ×1.052`, `copy ×1.040`) with exact drafted output on every boot. It remains prototype-quality and is not the launcher default; admission accounting is conservative and the change has not been proposed upstream.
- **Long/wide-prefill caveat:** the integrated FITQ2 serving path currently has an unfixed long-prefill defect. A fresh non-drafted 1,082-token prompt failed with `Qwen4ProjectionShape` in the GB10 probes. Treat long prompts and long cache-continuation prefills as a known-risk path; exact probe evidence is in [`../../evidence/tensorfold-lever-abba-20261229/`](../../evidence/tensorfold-lever-abba-20261229/).
- **Do NOT set `TF_QWEN4_FUSED_ARGMAX=1`:** measured **−2.8% slower** on GB10 CUDA (`47.48` vs `48.86 tok/s`).
- **Do NOT set `TF_QWEN4_DFLASH_SHARED_2=1`:** refused with `UnpricedSharedDrafts: no shared-round cost table`.
- **Do NOT set `TF_QWEN4_LAZY_MAPS=1`:** refused for FITQ 2.0.
- **Grammar:** build `zig build grammar -Dxgrammar=DIR` (xgrammar v0.2.8) if you need `libtfgrammar.so` for structured output / `tool_choice: "required"`.
- **Full context:** `--context 262144` loads in `53.0 s` and served `106.1 tok/s` C4 (`e8_rx_ctx262k`).

## 4. Archived Measured Speed Table (One DGX Spark, 28 Dec 2026)

These are **archived predecessor-branch results** (`eefe98f7a`, upstream base `1272373b1b`, monolithic Wave 3 prototype). Fresh current-branch lever measurements exist but are deliberately narrower; use both documents together rather than treating either as a full replacement matrix. Full 36-arm matrix and raw receipts: [`../../benchmarks/dflash2-sweep-20261228/`](../../benchmarks/dflash2-sweep-20261228/) and [`../serving-levers.md`](../serving-levers.md). Every drafted run matched `draft: false` byte-exact (`sha=078247baac60`) and CLI `tg128` (`sha=ea032b3e8ed6`).

| Config | Load | `tg128` | `code_off` | `prose_off` | `json_off` | `code_on` | `math_on` | C4 (`cli`/`code`) | C8/C16/C32 (`cli`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior `1.4.10` plain (FUSE) | 2,431 s | 32.1 | — | — | — | — | — | 69.7 / — | — |
| `1.5.0` plain (`c1`) | 21.4 s | 48.8 | 48.86 | 48.95 | 48.84 | — | — | 47.6 / 48.3 | — |
| `1.5.0` DF2 `RadixArk` unpriced (`c5`) | 33.2 s | 49.6 | 77.71 | 51.52 | 63.50 | 54.45 | 61.60 | 47.7 / 68.8 | — |
| `1.5.0` DF2 `RadixArk` full7 prices (`c7`) | 33.2 s | 52.9 | 97.83 | 63.32 | 72.05 | 65.12 | 76.82 | 52.0 / 93.3 | — |
| `+ wave3` `cublasLt` BF16 `248k` (`g0`) | 36.4 s | 55.2 | 102.04 | 66.85 | 74.46 | 67.05 | 80.86 | 55.0 / 95.1 | — |
| **`+ wave3` `cublasLt` + `98,592` `par4` (`g5`)** | **33.6 s** | **59.6** | **111.64** | **72.51** | **80.42** | **74.84** | 80.67 | **107.2 / 119.6** | — |
| `+ wave3` `cublasLt` + `98,592` `incoai` `par1` (`g2`) | 34.0 s | 57.7 | 102.50 | 72.17 | 82.28 | 71.34 | **87.68** | 57.0 / 107.2 | — |
| `+ wave3` `cublasLt` + `65,536` `par1` (`g3`) | 33.8 s | **61.8** | 102.85 | 71.58 | 79.78 | 71.94 | 87.52 | 58.4 / 97.5 | — |
| `+ wave3` `cublasLt` + `98,592` `par16` (`g7`) | 45.5 s | 59.3 | 110.52 | **73.01** | 80.52 | — | — | 107.1 / 119.2 | **149.3 / 187.9** / — |
| `+ wave3` `par4` `--embedding-residency host` `65k` (`g8`) | 37.2 s | 59.5 | 106.72 | 69.34 | 79.26 | 73.58 | 81.01 | 107.0 / 119.2 | — |
| Plain `par16` (`e5`) / DF2 `par32` (`e6`) | 34.3 / 39.4 s | 46.7 / 48.5 | 48.1 / 76.0 | 48.1 / 51.2 | 48.1 / 63.0 | — | — | 110.0 / 121.6 | 156.9 / **202.0** / **216.4** |

## PR `#12327` verification notes

- Commit `a88dee86` brought `build.zig` (600), `engine.zig` (599), `metal_gpu.zig` (599), and `metal_gpu_fast.zig` (463) within the 600-line rule.
- `pr_check.py --base d6ade12a… --pr 12327`: 0 errors, 3 inherited warnings.
- Host test suites green on Zig 0.17.0 (`test-fitq-host`, `test-fitq2-host`, `test-metal-fitq*-host`, `test-qwen4-cuda-fitq-host`, `test-qwen4-metal-admission-host`, `test-qwen4-int8-prefill-host`, `test-qwen4-host`).
- Open maintainer policy gate (`#11417`): clarify whether extending main's existing FITQ 1.0 A8 activation pipeline is accepted before taking `#12327` out of draft.
