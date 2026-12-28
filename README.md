# 🧙‍♂️ Qwen4-35B-A3B Kearuga FITQ 2.0 on a Single DGX Spark

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.2.1-blue.svg" alt="Release v0.2.1"></a>
  <a href="https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw"><img src="https://img.shields.io/badge/%F0%9F%A4%97_HuggingFace-FITQ2_5.70bpw-yellow.svg" alt="HuggingFace Model"></a>
  <a href="https://github.com/kindlingai/quantmark/pull/49"><img src="https://img.shields.io/badge/QuantMark-PR_%2349_MERGED_(%2315%2F164)-brightgreen.svg" alt="QuantMark PR #49 Merged"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License Apache-2.0"></a>
</p>

Unified serving, conversion, evaluation, and upstream-PR repository for **[Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** across all three engines — **TensorFold**, **TandemEngine**, and **REXL3** — on a single 128 GB NVIDIA DGX Spark (GB10 / `sm_121`).

Every claim is tagged **`[PROVEN]`** (measured on our hardware/CI), **`[UPSTREAM]`** (merged upstream, not yet re-measured on this pack), or **`[UNTESTED]`** (implemented on branch, full-model serve not yet run).

* 🏆 **Live Rank #15 / 164 on QuantMark `fast_core`** (`[PROVEN]`, [PR #49 MERGED](https://github.com/kindlingai/quantmark/pull/49), 477 total arms): **93.89%** top-1 match, **0.017444** macro KL (`topk_api_k20` lower bound), **98.27%** fidelity — **#1 FITQ / FITQ 2.0 arm by 22 positions** (+1.43 pt above #37 `qwen4-fitq-launch80`), beating `qwen4-official-fp8` (#18, 93.81% @ 9.05 eff bpw).
* 📦 **Exact-BF16 Host-Mapped PLE Table**: **24.82 GiB** text decoder GPU weights (`eff_bpw` **6.0838**, or **5.852** with verified `--embedding-residency host`) + 0.42 GiB vision + 0.41 GiB MTP = **25.64 GiB GPU**; **38.15 GiB** exact-BF16 PLE n-gram table stays host-mapped in RAM/page cache (**63.82 GiB** on disk).
* ⚡ **DFlash2 Optimized on One GB10** (`[PROVEN]`, TensorFold `1.5.0`, **36/36 exact** vs `draft: false`): cold boot **`2,431 s → 32.7 s`** (warm **`21.0 s`**, 74–116× faster); **`tg128` `60.3 tok/s`** (`61.8` @ `65k` draft head, vs `32.1` prior plain); **`code_off` `111.64 tok/s`** (**+248%** over `32.1`), **`math_on` `87.68`**, **`json_off` `83.32`**, **`code_on` `74.94`**, **`prose_off` `73.01`**; concurrency **C4 `107.2` / `119.8` code**, **C8 `149.3` / `165.8` code**, **C16 `187.9` DF2 / `202.0` plain**, **C32 `216.4 tok/s`**.
* 🚀 **Zero-Loss Optimization Patch**: [`patches/wave3-dflash2-cublaslt-pruned.patch`](patches/wave3-dflash2-cublaslt-pruned.patch) replaces `tf_ink2_rowdot_tiles_bf16_staged` with cached `cublasLt` BF16 `M>=2`, prunes the draft-only `lm_head` to `pruned_vocab.stock` (`98,592` rows, 385 MiB BF16), and enables lone-stream `TF_QWEN4_DFLASH_PRICES_MS` at `--parallel > 1` (`DFLASH_TIME` `7.79 → 5.02 ms`).
* 🔗 **Single Source of Truth**: clean-base `Qwen/Qwen4-35B-A3B` (not ThinkingCap); the 3 earlier split private review repos have been deleted. Upstream PRs run from the public fork branches.

> 📖 **Deep Dive**: Read **[INSIGHTS.md](INSIGHTS.md)** for architectural rationale, why clean-base eliminated the `realmark_sessions` KL tail, why scale healing stayed reverted, and ranked speed levers.
>
> 📋 **One-Page Summary**: See **[summary.md](summary.md)** for exact checkpoint hashes, envelopes, and PR links.
>
> 🤗 **Model Checkpoint**: **[0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** @ `3040b071f8427bf843dc57010d3c8cbe4c60336b` (43 files, 63.84 GiB, Apache-2.0, public).

---

## 📢 Recent Updates

See the complete chronological log in **[CHANGELOG.md](CHANGELOG.md)**.

### 🌟 v0.2.0 Release Highlights (2026-12-28)
* **QuantMark PR #49 MERGED & LIVE**: [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) merged at `2026-12-28T11:41:55Z` (`ac033bba`, rebuilt `dd1f894`). Live rank **#15 / 164** ranked Qwen4 arms (477 total arms) at [kindlingai.github.io/quantmark/models/qwen4/](https://kindlingai.github.io/quantmark/models/qwen4/) — snapshot saved in [`benchmarks/live-leaderboard-20261228.json`](benchmarks/live-leaderboard-20261228.json).
* **36-arm GB10 DFlash2 + levers sweep (`$0.64` on Lium GB10, 36/36 exact)**:
  * Cold load **`2,431 s → 32.7 s`** (warm **`21.0 s`**) via `#12324` parallel shard SHA-256 verify + local overlay.
  * `1.5.0` (`#12327` + `origin/main` `1272373b1b`) plain decode jumped `32.1 → 48.8 tok/s` (+52%).
  * DFlash2 (`#12043`) + measured `TF_QWEN4_DFLASH_PRICES_MS` + [`wave3-dflash2-cublaslt-pruned.patch`](patches/wave3-dflash2-cublaslt-pruned.patch) (`cublasLt` BF16 + `98,592` `pruned_vocab.stock` + lone prices for `parallel>1`) reached **`111.64 tok/s`** `code_off`, **`87.68`** `math_on` (`incoai`), **`83.32`** `json_off`, **`74.94`** `code_on`, **`73.01`** `prose_off`, **`60.3`** `tg128` (`61.8` @ `65k`), **C4 `107.2 / 119.8`**, **C8 `149.3 / 165.8`**, **C16 `187.9` DF2 / `202.0` plain**, **C32 `216.4 tok/s`**.
  * Verified `TF_QWEN4_PLE_POPULATE=1` (`#12362`, `40.96 GB` exact-BF16 in 230–385 ms), `--embedding-residency host` (`eff_bpw` `6.084 → 5.852`, no speed loss), `--context 65536` / `262144`. Rejected `TF_QWEN4_FUSED_ARGMAX=1` (−2.8%) and `TF_QWEN4_DFLASH_SHARED_2=1` (`UnpricedSharedDrafts`).
* **TandemEngine `#195` CI run `52250466730` completed**: all 7 prior `cpu suite` failures PASS (`449/451 ok`, 3,539 tests, `cpu mla exact` PASS); only 2 unrelated runner timeouts remain.
* **Hygiene**: the 3 superseded split private review repos (`TensorFold-kearuga-fitq2`, `TandemLLM-kearuga-fitq2`, `REXL3-kearuga-fitq2`) were deleted.

---

## 📊 Benchmarks & Leaderboard Comparison

### ⚖️ 1. QuantMark `fast_core` Leaderboard (70 rows, 72,743 scored tokens)

Snapshot **2026-12-27 13:57Z** (162 Qwen4 arms, 460 arms overall). `topk_api_k20` is a conservative lower bound on KL and is **not** directly comparable in level to `exact_full_vocab` KL; **top-1 match rate** is token-level and comparable across modes.

| Arm | Format | Effective bpw | `fast_core` top-1 | Macro KL | KL mode |
|---|---|---:|---:|---:|---|
| Qwen4 IQ6R-L V4 DF2 1215 | rad | 6.51 | 94.44% | 0.01887 | `topk_api_k20` |
| Qwen4 EXLR8 v2 (k6) | exlr8-v2 | 6.42 | 94.14% | 0.02457 | `exact_full_vocab` |
| Qwen4 SAGE REXL3 (5.64 bpw) | exl3 | 6.29 | 94.05% | 0.02505 | `exact_full_vocab` |
| Qwen4 EXLR8 v3 (64GB Unified) | exlr8-v2 | 6.23 | 94.01% | 0.02465 | `exact_full_vocab` |
| Qwen4 EXLR8 v2 (5.55 bpw) | exlr8-v2 | 6.01 | 93.97% | 0.02551 | `exact_full_vocab` |
| Qwen4 IQ5R V4 DF2 1215 | rad | 5.59 | 93.92% | 0.02123 | `topk_api_k20` |
| **Kearuga FITQ 2.0 (5.70 bpw, this release)** | **fitq2** | **6.08** | **93.89%** | **0.01744** | `topk_api_k20` |
| Qwen4 EXLR8 v3 (32GB) | exlr8-v2 | 5.83 | 93.85% | 0.02562 | `exact_full_vocab` |
| Qwen4 netprojects (Q6_K_XL) | gguf | 6.94 | 93.83% | 0.02642 | `exact_full_vocab` |
| Qwen4 Official (FP8) | fp8 | 9.05 | 93.81% | 0.02682 | `exact_full_vocab` |
| Qwen4 EXLR8 v2 (k5) | exlr8-v2 | 5.50 | 93.76% | 0.02730 | `exact_full_vocab` |
| Qwen4 Launch80 FITQ | fitq | 5.06 | 92.46% | 0.03746 | `exact_full_vocab` |
| Qwen4 BobClawblaw FITQ 2.0 (4.00 bpw) | fitq2 | 5.00 | 92.11% | 0.04400 | `exact_full_vocab` |

### 📐 2. Per-Domain Official KL (`topk_api_k20` lower bound)

Source: [`benchmarks/qm-trackb-official.json`](benchmarks/qm-trackb-official.json) (fidelity **98.2708%**, token-weighted KL **0.019704**, top-20 coverage **0.9092**, mass coverage **0.9940**).

| Domain | Rows | Scored tokens | Mean KL (lb) | Canary |
|---|---:|---:|---:|:---:|
| `reasoning` | 7 | 4,248 | 0.009632 | — |
| `canary_syslogs` | 7 | 7,234 | 0.010721 | yes |
| `realmark_sessions` | 7 | 5,562 | 0.012758 | — |
| `prose` | 7 | 5,706 | 0.015121 | — |
| `code` | 7 | 2,359 | 0.015582 | — |
| `canary_literary` | 7 | 13,222 | 0.016892 | yes |
| `canary_scientific` | 7 | 13,370 | 0.017305 | yes |
| `agentic` | 7 | 3,235 | 0.018393 | — |
| `multilingual` | 7 | 4,449 | 0.018924 | — |
| `canary_legal` | 7 | 13,358 | 0.039110 | yes |

### 🔬 3. Full-Vocabulary Local Harness & Track A Delta

`fitq.eval` on the same 70 packed rows (dequantized BF16 compute, `activation_route=a16`; see [`benchmarks/BENCHMARKS.json`](benchmarks/BENCHMARKS.json)):

| Metric | Clean-base Track B (this release) | ThinkingCap Track A control (ineligible) |
|---|---:|---:|
| Full-vocab `kl_mean` / `domain_macro` / `row_macro` | 0.024028 / 0.025181 / 0.028562 | 0.024102 / — / 0.027845 *(vs TC teacher)* |
| Full-vocab top-1 / top-5 / domain-macro top-1 | 94.18% / 99.82% / 94.38% | — / — / 94.19% *(vs TC teacher)* |
| `kl_p99` (per token) | 0.31589 | 0.31449 *(vs TC teacher)* |
| Official top-1 vs clean Qwen4 BF16 teacher | **93.887%** | 93.322% *(pre-heal)* → 93.473% *(healed)* |
| `realmark_sessions` official KL | **0.012758** | 0.1031 *(distillation shift)* |

### 🚫 4. Negative Results — Scale Healing (Reverted Byte-Exact)

| Run | Recipe | Internal val KL | Official top-1 | Official `macro_all_kl` | Verdict |
|---|---|---:|---:|---:|---|
| Track B heal v1 | `lr=6e-4`, `batch=4`, 256/42 rows (57 min) | oscillated (+2.0% to −3.5%) | 93.887% → **93.762%** (−0.125 pt) | 0.017444 → 0.017582 | **REVERTED** |
| Track B heal v2 | `lr=1.5e-4`, `batch=8`, 512/84 rows, 40 steps (3.1 h) | 0.019044 → 0.019018 (−0.136%) | 93.887% → **93.797%** (−0.090 pt) | 0.017444 → 0.017579 | **REVERTED** *(full-vocab KL mean −2.09%, macro −4.19%)* |

Both Track B heals were reverted via `fitq heal` rollback sidecar (`exact_sha256=True`, `weights_sha256` `d8685f46…`).

### ⚡ 5. Measured Serving on One DGX Spark GB10 (`[PROVEN]`, 36/36 exact)

TensorFold **1.5.0** native CUDA (`#12327` merged with `origin/main` `1272373b1b`, plus [`patches/wave3-dflash2-cublaslt-pruned.patch`](patches/wave3-dflash2-cublaslt-pruned.patch)). Full 36-arm table & `TF_QWEN4_PROFILE` / OLS breakdown in **[docs/serving-levers.md](docs/serving-levers.md)**; raw receipts in [`benchmarks/dflash2-sweep-20261228/`](benchmarks/dflash2-sweep-20261228/).

| Configuration | Load | `tg128` | `code_off` | `prose_off` | `json_off` | `code_on` | `math_on` | C4 (`cli` / `code`) | C8 / C16 / C32 (`cli`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior `1.4.10` plain (FUSE) | 2,431.0 s | 32.1 | — | — | — | — | — | 69.7 / — | — |
| `1.5.0` plain (`c1`) | 21.4 s | 48.8 | 48.86 | 48.95 | 48.84 | 48.15 | 48.22 | 47.6 / 48.3 | — |
| `1.5.0` DF2 `RadixArk` unpriced (`c5`) | 33.2 s | 49.6 | 77.71 | 51.52 | 63.50 | 54.45 | 61.60 | 47.7 / 68.8 | — |
| **`+ wave3` `cublasLt` + `98,592` `par4` (`g5`)** | **33.6 s** | **59.6** | **111.64** | **72.51** | **80.42** | **74.84** | 80.67 | **107.2 / 119.6** | — |
| `+ wave3` `cublasLt` + `98,592` `incoai` `par1` (`g2`) | 34.0 s | 57.7 | 102.50 | 72.17 | 82.28 | 71.34 | **87.68** | 57.0 / 107.2 | — |
| `+ wave3` `cublasLt` + `65,536` `par1` (`g3`) | 33.8 s | **61.8** | 102.85 | 71.58 | 79.78 | 71.94 | 87.52 | 58.4 / 97.5 | — |
| `+ wave3` `cublasLt` + `98,592` `par16` (`g7`) | 45.5 s | 59.3 | 110.52 | **73.01** | 80.52 | — | — | 107.1 / 119.2 | **149.3 / 187.9** / — |
| Plain `par16` (`e5`) / DF2 `par32` (`e6`) | 34.3 / 39.4 s | 46.7 / 48.5 | 48.1 / 76.0 | 48.1 / 51.2 | 48.1 / 63.0 | — | — | 110.0 / 121.6 | 156.9 / **202.0** / **216.4** |
| `+ wave3` `par4` `--embedding-residency host` `65k` (`g8`) | 37.2 s | 59.5 | 106.72 | 69.34 | 79.26 | 73.58 | 81.01 | 107.0 / 119.2 | — |

---

## 🎛️ Runtime Envelope & Memory Math

| Component | Size (GiB) | Placement |
|---|---:|---|
| Text decoder weights (`fq6` 12,090 · `fq5` 8,390 · `plain8` 393 · `exact` non-PLE) | 24.82 | GPU |
| Vision encoder | 0.42 | GPU (skipped in Tandem/REXL3 profiles) |
| MTP layer-0 (`fq4` 527) | 0.41 | GPU (refused by TensorFold; wired in Tandem `c030685a`) |
| **Total GPU weights (TensorFold native FITQ 2.0)** | **25.64** | **GPU** |
| Exact-BF16 PLE n-gram table | 38.15 | Host-mapped (RAM / page cache) |
| **On-disk total (20 shards + manifest)** | **63.82** | (`68,526,188,961` B) |

- **Effective decoder bpw (QuantMark):** `8 × 24.82 GiB / 35,038,065,792` = **6.0838**.
- **Total-footprint bpw:** `8 × 63.82 GiB / 56,823,261,843` = **9.6476**.
- **Offload lever (`[PROVEN]`):** BF16 `embed_tokens` is `0.947 GiB` (**−0.232 bpw**, `6.0838 → 5.852`) — verified on FITQ 2.0 with `--embedding-residency host` (`g8`, `59.5 tok/s` `tg128`, `106.7` `code_off`, `119.2` C4 code).
- **TandemEngine estimate:** repacks experts to **MXFP8** (~38 GiB experts + 38.15 GiB PLE + ~3 GiB dense ≈ **79 GiB** on 121 GiB GB10).
- **REXL3 bridge disk budget:** **≥ 150 GiB free** (63.8 GiB source + 64–77 GiB EXL3 output + ~38 GiB temp during `--ngram`).

---

## 🚀 Quick Start Guide

### 1. Fetch & verify the pack

```sh
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
python -m fitq.cli verify ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
# Expected: PASS; 33,164 payload hashes; weights_sha256 d8685f46...
```

### 2. Choose your engine (all 3 wired with turnkey scripts)

| Engine | License | Load path | Drafting (DFlash2 preferred) | Optimal launcher | Status on this pack | Full recipe |
|---|---|---|---|---|---|---|
| **TensorFold** | Apache-2.0 | Native FITQ 2.0 CUDA/Metal | **`[PROVEN]`** `RadixArk` / `incoai` DFlash2 + `wave3` (`cublasLt` + `98.6k` head + lone prices) | [`scripts/serve_tensorfold.sh`](scripts/serve_tensorfold.sh) | **`[PROVEN]`** `111.6` code / `60.3` `tg128` / `216.4` C32 | [docs/recipes/tensorfold.md](docs/recipes/tensorfold.md) |
| **TandemEngine** | AGPL-3.0 | Native FITQ 1.0/2.0 → MXFP8 repack (~79 GiB) | `[UNTESTED]` DFlash2 (`fp8` proj / `nvfp4` head) or fixed SM121a MXFP8 MTP (`#195` @ `9f40480d`) | [`scripts/serve_tandem.sh`](scripts/serve_tandem.sh) | `[PROVEN]` CPU suite (6/6) · `[UNTESTED]` Spark GPU gate | [docs/recipes/tandem.md](docs/recipes/tandem.md) |
| **REXL3** | AGPL-3.0 | Lossy FITQ 2.0 → EXL3 streaming bridge (≥150 GiB disk) | `[UNTESTED]` `--spec auto --draft <dflash2-exl3>` or `--spec mtp` | [`scripts/convert_rexl3.sh`](scripts/convert_rexl3.sh) + [`scripts/serve_rexl3.sh`](scripts/serve_rexl3.sh) | `[PROVEN]` CPU bridge tests (5/5) · `[UNTESTED]` GB10 encode/serve | [docs/recipes/rexl3.md](docs/recipes/rexl3.md) |

#### Option A — TensorFold (`[PROVEN]` fastest native FITQ 2.0 + DFlash2 on one GB10)

```sh
# Build with Zig 0.17.0 (with patches/wave3-dflash2-cublaslt-pruned.patch or the split upstream PRs)
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc

# Balanced optimum: 111.64 code_off, 59.6 tg128, C4 107.2/119.6 tok/s, 36/36 exact
PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
DRAFTER_DIR=./Qwen4-35B-A3B-Dflash2 \
MODE=balanced \
  bash scripts/serve_tensorfold.sh
# Modes: balanced (par4, 98.6k) | single (par1, 60.3 tg128) | math (par1, 65k, 87.7 w/ incoai)
#        batch (par16, 187.9 C16) | low-vram (embed=host, eff 5.852 bpw) | plain (202.0 C16)
```

#### Option B — TandemEngine (native loader + MXFP8 SM121a kernels, PR `#195` @ `9f40480d`)

```sh
git clone -b kearuga-qwen4-fitq2 https://github.com/0xWhiteMage/TandemLLM-kearuga.git

# Optimized DFlash2 launch (HC_INT8=0, PLE warm, graphs auto-disabled for host PLE)
TANDEM_DIR=./TandemLLM-kearuga \
PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
DRAFTER=dflash2 \
DRAFTER_DIR=./Qwen4-35B-A3B-Dflash2 \
DENSE_FMT=bf16 \
  bash scripts/serve_tandem.sh
# Set DENSE_FMT=fp8 (upstream NVFP4 +55% lever; [UNTESTED] on FITQ2) or DRAFTER=mtp / KV_FP8=1
```

#### Option C — REXL3 (lossy FITQ 2.0 → EXL3 bridge, PR `#273` @ `67b29c2` & `#274`)

```sh
git clone -b engine/fitq-exl3-bridge https://github.com/0xWhiteMage/REXL3.git
# Build rexl3-serve + CUDA libgb_quant.so (see docs/recipes/rexl3.md), then:

# 1. Convert (lossy re-quantization; BITS_PROFILE=balanced|compact|high; needs >=150 GiB free)
REXL3_DIR=./REXL3 PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
OUT_DIR=./qwen4-fitq2-exl3 BITS_PROFILE=balanced \
  bash scripts/convert_rexl3.sh

# 2. Serve (prefer EXL3 DFlash2 drafter via DRAFT_DIR; falls back to --spec mtp)
REXL3_DIR=./REXL3 EXL3_DIR=./qwen4-fitq2-exl3 DRAFT_DIR=./dflash2-exl3 \
SLOTS=16 MAX_MODEL_LEN=262144 PREFIX_CACHE=on \
  bash scripts/serve_rexl3.sh
```

For ranked speed & quality levers (DFlash 2 `#12043`, parallel verify `#12324`, MTP layer-0, `plain8_u1`, BF16 PLE prefaulting, `--embedding-residency host`), see **[docs/serving-levers.md](docs/serving-levers.md)**.

---

## 🧪 Verification & Benchmarking

- **Container integrity:** `python -m fitq.cli verify <pack>` (33,164 payload hashes; 33,791,728 finite scales; TP=1/2/4).
- **TensorFold throughput:**
  ```sh
  tensorfold bench --url http://127.0.0.1:8899 --model kearuga-tb-fitq201 --suite decode --max-tokens 128 --seed 20261220 --timeout 300
  tensorfold bench --url http://127.0.0.1:8899 --model kearuga-tb-fitq201 --suite concurrency --concurrency 1,4 --max-tokens 128 --seed 20261220 --timeout 300
  ```
- **QuantMark scoring:** `scripts/run_qm_fitq2.py` (full-vocab harness + top-20 dump) → `scripts/score_quantmark_official.py` (official `topk_api_k20` intersection lower bound).
- **TandemEngine CPU suite (PR `#195`):** `python tests/test_qwen4_fitq_decode.py`, `test_qwen4_fitq2_decode.py`, `test_adapter_guards.py`, `test_docs_site.py`, `test_docs_reference.py`, `test_script_suite.py`, `test_memory_reclaim_bugs.py`.

---

## 🧭 Reproducibility Boundaries

| What this repository provides | What it does not establish |
|---|---|
| Public HF pack pins, `SHA256` / manifest hashes, and `fitq verify` receipt | Task-accuracy benchmarks (MMLU / GSM8K / HumanEval / tool-call suites) |
| QuantMark `fast_core` official `topk_api_k20` score (**PR #49 MERGED**, live #15/164) & full-vocab harness JSON | `exact_full_vocab` QuantMark KL leaderboard entry |
| 36-arm TensorFold `1.5.0` GB10 DFlash2 + levers sweep (`36/36` exact), `--context 262144` boot/C4, `--embedding-residency host` | Sustained long-context (64K–262K) prefill/decode latency SLO or multi-node TP |
| Working TandemEngine FITQ 1.0/2.0 loader & passing CPU golden/guard tests | Full-model GPU serving speed or exactness of Tandem's MXFP8 repack path |
| Working REXL3 FITQ 2.0 → EXL3 streaming converter & CPU round-trip tests | Full-model EXL3 pack quality/KL (lossy re-quant) or serving speed |
| Exact scripts for conversion, eval, heal, and TensorFold boot/bench | Bit-identical rebuilds across different CUDA/PyTorch/Zig/GPU driver versions |

---

## 🔗 Upstream PRs & Issues

Full table & coordination notes in **[docs/prs-and-upstreams.md](docs/prs-and-upstreams.md)**.

- QuantMark: [kindlingai/quantmark#49](https://github.com/kindlingai/quantmark/pull/49)
- TensorFold: [#12324](https://github.com/ashhart/TensorFold/pull/12324) (`5553ad7b3`) · [#12413](https://github.com/ashhart/TensorFold/pull/12413) (`9221b2c02`) · [#12414](https://github.com/ashhart/TensorFold/pull/12414) (`6b4b3683b`) · [#12418](https://github.com/ashhart/TensorFold/pull/12418) (`4c5f6d636`) · draft [#12327](https://github.com/ashhart/TensorFold/pull/12327) (`a88dee86`) · [#11417 comment](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433)
- TandemEngine: [TandemLLM/TandemEngine#195](https://github.com/TandemLLM/TandemEngine/pull/195) (`9f40480d`)
- REXL3: [REXL3/REXL3#272](https://github.com/REXL3/REXL3/issues/272) · [#273](https://github.com/REXL3/REXL3/pull/273) (`67b29c2`) · [#274](https://github.com/REXL3/REXL3/pull/274) (`18aada8`)

---

## 🗂️ Repository Map

```text
.
├── README.md                    # Overview, leaderboard, memory math, quick start
├── INSIGHTS.md                  # Architectural rationale, heal negatives, speed headroom
├── CHANGELOG.md                 # Chronological release & PR history
├── summary.md                   # One-page release summary card
├── ATTRIBUTIONS.md              # Credits & BibTeX
├── THIRD_PARTY_NOTICES.md       # Apache-2.0 / CC BY 4.0 / AGPL-3.0 boundary
├── RELEASE_PROVENANCE.json      # Exact source, converter, manifest & integrity pins
├── LICENSE                      # Apache-2.0
├── .gitattributes               # LF line-ending enforcement
├── docs/
│   ├── conversion-recipe.md     # Clean-base FITQ 2.0.2 conversion & heal records
│   ├── serving-levers.md        # Ranked speed/quality levers across all 3 engines
│   ├── prs-and-upstreams.md     # Complete PR/issue/branch index
│   ├── troubleshooting.md       # Real incidents & fixes (tokenizer, FUSE, OOM, etc.)
│   └── recipes/
│       ├── tensorfold.md        # TensorFold CUDA/Metal recipe
│       ├── tandem.md            # TandemEngine native FITQ loader recipe
│       └── rexl3.md             # REXL3 FITQ 2.0 -> EXL3 bridge recipe
├── patches/                     # wave3-dflash2-cublaslt-pruned.patch (cublasLt + 98.6k head)
├── benchmarks/                  # QuantMark live snapshot & JSONs, 36-arm GB10 DFlash2 sweep
└── scripts/                     # Turnkey 3-engine launchers + conversion, eval, heal & bench scripts
    ├── serve_tensorfold.sh      # TensorFold 1.5.0+ DFlash2 + wave3 modes (balanced|single|math|batch|low-vram|plain)
    ├── serve_tandem.sh          # TandemEngine PR #195 launcher (dflash2|mtp|none, bf16|fp8, KV_FP8)
    ├── convert_rexl3.sh         # REXL3 PR #273 FITQ 2.0 -> EXL3 converter (balanced|compact|high)
    └── serve_rexl3.sh           # REXL3 launcher (DFlash2 preferred or MTP)
```

## 🛠️ Troubleshooting

See **[docs/troubleshooting.md](docs/troubleshooting.md)** for verified fixes covering the missing `qwen4-ultra` tokenizer asset, slow serial SHA-256 boot over FUSE, `MTP drafting is off`, `TF_QWEN4_LAZY_MAPS=1`, `fitq heal` `RC=137` cgroup limits, `sm_89` `torch._grouped_mm` fallback, Tandem `ops/start.sh` `QSE_WEIGHTS_FILES`/600 s timeout, and REXL3 `--allow-unvalidated-pack`.

## 🙏 Credits & Licenses

See **[ATTRIBUTIONS.md](ATTRIBUTIONS.md)** and **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**. Authored docs, scripts, and JSON receipts in this repository are **Apache-2.0** (`LICENSE`), matching `Qwen/Qwen4-35B-A3B`, `Morrowmake/fitq` (format spec CC BY 4.0), `kindlingai/quantmark`, and `ashhart/TensorFold`. **TandemEngine** and **REXL3** are separately distributed **AGPL-3.0** projects and are not vendored here. No upstream endorsement is implied.
