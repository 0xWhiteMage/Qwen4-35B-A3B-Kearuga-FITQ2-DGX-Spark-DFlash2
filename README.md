<div align="center">

![Kearuga — Qwen4-35B-A3B Clean Base FITQ 2.0](assets/header.png)

# Qwen4-35B-A3B FITQ 2.0 · DFlash2 recipes for DGX Spark

**Clean-base weights. #1 FITQ family on QuantMark. Measured DFlash2 speed across one unified three-engine recipe.**

[![Hardware](https://img.shields.io/badge/DGX_Spark-GB10_(sm__121)-76b900)](#runtime-footprint-and-requirements)
[![Format](https://img.shields.io/badge/FITQ_2.0-5.70_bpw-7854d8)](#the-stack)
[![Runtime](https://img.shields.io/badge/TensorFold-DFlash2_proven-275cbd)](docs/recipes/tensorfold.md)
[![QuantMark](https://img.shields.io/badge/QuantMark-PR_%2349_merged_(%2315%2F164)-2ea043)](https://github.com/kindlingai/quantmark/pull/49)
[![Weights](https://img.shields.io/badge/Hugging_Face-weights-ffd21e)](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)
[![Checks](https://github.com/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2/actions/workflows/checks.yml/badge.svg)](https://github.com/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2/actions/workflows/checks.yml)
[![Follow on X](https://img.shields.io/badge/X-@0xWhiteMage-000000?logo=x&logoColor=white)](https://x.com/0xWhiteMage)
[![Donate on Ko-fi](https://img.shields.io/badge/Ko--fi-Donate-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/0xwhitemage)

[Why this recipe](#why-this-recipe) · [The stack](#the-stack) · [QuantMark results](#quantmark-results-and-leaderboard) · [Measured serving](#measured-serving-tensorfold-on-one-gb10) · [Quick start](#quick-start) · [Use the API](#use-the-api) · [Upstream PRs](#upstream-prs-and-live-ci-status) · [Credits](#credits-and-licences)

</div>

---

Serve **[Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** — a **clean-base** FITQ 2.0 quantization of `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0) — through one unified repository covering **TensorFold**, **TandemEngine**, and **REXL3** on a single 128 GB NVIDIA DGX Spark / ASUS GX10 (GB10, `sm_121`).

> **Clean base, not ThinkingCap.** This release quantizes unmodified upstream `Qwen/Qwen4-35B-A3B` so it is directly comparable on QuantMark's clean-base leaderboard. The earlier ThinkingCap fine-tune control (`tc-fitq201`) was benchmarked separately to isolate distillation shift and is not the published checkpoint. Every claim below is tagged **`[PROVEN]`** (measured on our GB10/CI), **`[UPSTREAM]`** (merged upstream, not re-measured on this pack), or **`[UNTESTED]`** (implemented on branch, full-model serve pending).

| Engine route | Start here | License | Status on this pack |
| --- | --- | --- | --- |
| **TensorFold** `1.5.0` + DFlash2 + `wave3` | **[TensorFold recipe](docs/recipes/tensorfold.md)** · [`serve_tensorfold.sh`](scripts/serve_tensorfold.sh) | Apache-2.0 | **`[PROVEN]`** 36/36 exact on one GB10 (**111.6** `code_off`, **60.3** `tg128`, **216.4** C32) |
| **TandemEngine** (native FITQ → MXFP8) | **[Tandem recipe](docs/recipes/tandem.md)** · [`serve_tandem.sh`](scripts/serve_tandem.sh) | AGPL-3.0 | **`[PROVEN]`** CPU suite 3/3 green on `#195` · `[UNTESTED]` Spark GPU gate |
| **REXL3** (lossy FITQ 2.0 → EXL3 bridge) | **[REXL3 recipe](docs/recipes/rexl3.md)** · [`convert_rexl3.sh`](scripts/convert_rexl3.sh) · [`serve_rexl3.sh`](scripts/serve_rexl3.sh) | AGPL-3.0 | **`[PROVEN]`** 10/10 CI green on `#273`/`#274` (CLA signed) · `[UNTESTED]` GB10 encode/serve |

### Release at a glance

| GPU / disk storage | QuantMark `fast_core` top-1 | Single-request `code_off` | Concurrent C32 / cold load |
| :---: | :---: | :---: | :---: |
| **24.82 GiB / 63.82 GiB** | **93.89% (#15 / 164)** | **111.64 tok/s** | **216.4 tok/s · 32.7 s** |

> **Scope of the headline figures.** `24.82 GiB` is text-decoder GPU weights (`eff_bpw` **6.0838**, or **5.852** with verified `--embedding-residency host`); the `38.15 GiB` exact-BF16 PLE n-gram table stays host-mapped. QuantMark top-1 is live on [kindlingai.github.io/quantmark/models/qwen4/](https://kindlingai.github.io/quantmark/models/qwen4/) (PR [`#49`](https://github.com/kindlingai/quantmark/pull/49) merged `2026-12-28T11:41:55Z`). Throughput numbers are single-boot greedy GB10 measurements verified **36/36 exact** vs `draft: false`; see [serving levers](docs/serving-levers.md) and raw JSONs in [`benchmarks/dflash2-sweep-20261228/`](benchmarks/dflash2-sweep-20261228/).

---

## Why this recipe

- **#1 FITQ / FITQ 2.0 release on QuantMark.** At **93.89%** `fast_core` top-1 (**0.017444** macro KL, `topk_api_k20`), this release leads the next-best FITQ arm (`#37 qwen4-fitq-launch80`, 92.46%) by **+1.43 pt (22 positions)** and beats `qwen4-official-fp8` (`#18`, 93.81% at 9.05 eff bpw).
- **True DFlash2 speed, not plain fallback.** Combining TensorFold `#12043` (DFlash2 on FITQ), measured OLS round prices, cached `cublasLt` BF16 projections (`#12414`), a stock `98,592`-row pruned BF16 draft head (`#12418`), and lone-stream pricing at `--parallel > 1` (`#12413`) lifted `code_off` from **32.1 tok/s** plain (`1.4.10`) to **111.64 tok/s** (+248%) and cut cold load from **2,431.0 s** to **32.7 s** (**74–116× faster**).
- **One repository, three selectable engines.** Turnkey launchers (`scripts/serve_tensorfold.sh`, `scripts/serve_tandem.sh`, `scripts/convert_rexl3.sh`, `scripts/serve_rexl3.sh`) let users pick native lowest-VRAM FITQ 2.0 (TensorFold), MXFP8-repacked serving (TandemEngine), or EXL3 conversion (REXL3) with source-verified flags.
- **Exact where sensitivity concentrates.** Token embedding, LM head, PLE n-gram table (`38.15 GiB`), norms, routers, and gates remain exact BF16/FP32; routed experts use sensitivity-driven `fq5`/`fq6` trellis quantization (`rot_in`/`rot_out` 128) and dense projections remain `plain8`.
- **Inspect receipts, including failures.** Both Track B `fitq heal` attempts reduced official top-1 (−0.125 pt / −0.090 pt) and were **reverted byte-exact** (`weights_sha256` `d8685f46…`). `TF_QWEN4_FUSED_ARGMAX=1` (−2.8%) and `TF_QWEN4_DFLASH_VOCAB=32768` are recorded as rejected levers, not hidden.

> Deep architectural notes: **[INSIGHTS.md](INSIGHTS.md)** · One-page release card: **[summary.md](summary.md)** · Chronological log: **[CHANGELOG.md](CHANGELOG.md)** · Conversion & heal record: **[docs/conversion-recipe.md](docs/conversion-recipe.md)**.

---

## The stack

```text
OpenAI-compatible client
        │
        ├── TensorFold 1.5.0 [PROVEN]     ── native FITQ 2.0 CUDA (25.64 GiB GPU + 38.15 GiB host PLE)
        │                                    + DFlash2 (RadixArk / incoai) + wave3 patch (#12413/#12414/#12418)
        ├── TandemEngine #195 [CPU green] ── native FITQ 1.0/2.0 loader → MXFP8 repack (~79 GiB on GB10)
        │                                    + DFlash2 (preferred) or fixed SM121a MXFP8 MTP
        └── REXL3 #273/#274 [CI green]    ── lossy FITQ 2.0 → EXL3 bridge (≥150 GiB disk)
                                             + EXL3 DFlash2 (preferred) or MTP
```

| Route | Key components & pins | Drafter | Where to inspect |
| --- | --- | --- | --- |
| **TensorFold** | `1.5.0` (`#12327` merged w/ `origin/main` `1272373b1b`, `#12043`, `#12149`, `#12200`, `#12263`, `#12362`, `#12324`) + [`patches/wave3-dflash2-cublaslt-pruned.patch`](patches/wave3-dflash2-cublaslt-pruned.patch) | [`RadixArk/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2) (`162f0a55c9d0`) default; [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (`c57d1bbcaafd`) math alt | [docs/recipes/tensorfold.md](docs/recipes/tensorfold.md), [docs/serving-levers.md](docs/serving-levers.md) |
| **TandemEngine** | Fork `0xWhiteMage/TandemLLM-kearuga`, branch `kearuga-qwen4-fitq2` (`#195` @ `9f40480d`); all 4 `0xBakeer` Spark boot fixes | DFlash2 (`fp8` proj / `nvfp4` head, `HC_INT8=0`) or fixed SM121a MXFP8 MTP | [docs/recipes/tandem.md](docs/recipes/tandem.md) |
| **REXL3** | Fork `0xWhiteMage/REXL3`, branches `engine/fitq-exl3-bridge` (`#273` @ `67b29c2`) & `engine/fitq2-qwen4-recipe-doc` (`#274` @ `18aada8`) | EXL3 DFlash2 (`--spec auto --draft`) or `--spec mtp` fallback | [docs/recipes/rexl3.md](docs/recipes/rexl3.md) |

---

## QuantMark results and leaderboard

![QuantMark Qwen4 fast_core Frontier](assets/quantmark-frontier.png)

Source: live snapshot [`benchmarks/live-leaderboard-20261228.json`](benchmarks/live-leaderboard-20261228.json) fetched **`2026-12-28T13:11:20Z`** (477 total arms across families, 168 Qwen4 total, **164 ranked `fast_core` arms**; PR [`#49`](https://github.com/kindlingai/quantmark/pull/49) merged `ac033bba`). **Top-1 match rate** is token-level and comparable across modes; `topk_api_k20` macro KL is a conservative lower bound and **not** directly comparable in level to `exact_full_vocab` KL.

| Rank | Arm | Format | Eff. bpw | GPU GiB | Disk GiB | `fast_core` top-1 | Macro KL | KL mode |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 7 | IQ6R long-MTP (Radiance) | `rad` | 7.20 | 29.38 | 67.53 | 94.25% | 0.01875 | `topk_api_k20` |
| 8 | Qwen4 EXLR8 v2 (k6) | `exlr8-v2` | 6.42 | 26.17 | 64.32 | 94.14% | 0.02457 | `exact_full_vocab` |
| 9 | Qwen4 Unsloth (Q8_0) | `gguf` | 8.72 | 35.58 | 55.87 | 94.09% | 0.02465 | `exact_full_vocab` |
| 11 | Qwen4 SAGE REXL3 (5.64 bpw) | `exl3` | 6.29 | 25.65 | 63.81 | 94.05% | 0.02505 | `exact_full_vocab` |
| 12 | Qwen4 EXLR8 v3 (64GB Unified) | `exlr8-v2` | 6.23 | 25.42 | 44.79 | 94.01% | 0.02465 | `exact_full_vocab` |
| 13 | Qwen4 EXLR8 v2 (5.55 bpw) | `exlr8-v2` | 6.01 | 24.51 | 62.66 | 93.97% | 0.02551 | `exact_full_vocab` |
| 14 | IQ5R V4 DF2 1215 | `rad` | 5.59 | 22.80 | 44.26 | 93.92% | 0.02123 | `topk_api_k20` |
| **15** | **Qwen4 Kearuga FITQ 2.0 (5.70 bpw)** | **`fitq2`** | **6.08**\* | **24.82** | **63.82** | **93.89%** | **0.01744** | **`topk_api_k20`** |
| 16 | Qwen4 EXLR8 v3 (32GB) | `exlr8-v2` | 5.83 | 23.77 | 61.92 | 93.85% | 0.02562 | `exact_full_vocab` |
| 17 | Qwen4 netprojects (Q6_K_XL) | `gguf` | 6.94 | 28.31 | 41.47 | 93.83% | 0.02642 | `exact_full_vocab` |
| 18 | Qwen4 Official (FP8) | `fp8` | 9.05 | 36.91 | 56.03 | 93.81% | 0.02682 | `exact_full_vocab` |
| 19 | Qwen4 EXLR8 v2 (k5) | `exlr8-v2` | 5.50 | 22.42 | 60.57 | 93.76% | 0.02730 | `exact_full_vocab` |
| 20 | Qwen4 EXLR8 v2 (4.90 bpw) | `exlr8-v2` | 5.41 | 22.06 | 60.21 | 93.73% | 0.02736 | `exact_full_vocab` |
| 21 | Qwen4 agentionai (AP Q5_K_M) | `gguf` | 6.23 | 25.41 | 45.70 | 93.67% | 0.02794 | `exact_full_vocab` |
| 37 | Qwen4 Launch80 FITQ *(prior #1 FITQ)* | `fitq` | 5.06 | — | — | 92.46% | 0.03746 | `exact_full_vocab` |

*\*`6.0838` default GPU-resident embeddings; drops to **`5.8516`** with verified `--embedding-residency host` (`g8`, zero material speed loss). Official BF16 reference row (100%) occupies rank #1; among quantized arms, Kearuga places **#14 / 163**.*

<details>
<summary><strong>Per-domain official KL (<code>fast_core</code>, 70 rows, 72,743 tokens, <code>topk_api_k20</code> lower bound)</strong></summary>

Source: [`benchmarks/qm-trackb-official.json`](benchmarks/qm-trackb-official.json) — fidelity **98.2708%**, token-weighted KL **0.019704**, top-20 coverage **0.9092**, mass coverage **0.9940**.

| Domain | Rows | Scored tokens | Mean KL (lb) | Canary |
| --- | ---: | ---: | ---: | :---: |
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

</details>

<details>
<summary><strong>Full-vocabulary local harness &amp; Track A ThinkingCap delta</strong></summary>

`fitq.eval` on the same 70 packed rows (dequantized BF16 compute, `activation_route=a16`; [`benchmarks/BENCHMARKS.json`](benchmarks/BENCHMARKS.json)):

| Metric | Clean-base Track B (this release) | ThinkingCap Track A control (ineligible) |
| --- | ---: | ---: |
| Full-vocab `kl_mean` / `domain_macro` / `row_macro` | 0.024028 / 0.025181 / 0.028562 | 0.024102 / — / 0.027845 *(vs TC teacher)* |
| Full-vocab top-1 / top-5 / domain-macro top-1 | 94.18% / 99.82% / 94.38% | — / — / 94.19% *(vs TC teacher)* |
| `kl_p99` (per token) | 0.31589 | 0.31449 *(vs TC teacher)* |
| Official top-1 vs clean Qwen4 BF16 teacher | **93.887%** | 93.322% *(pre-heal)* → 93.473% *(healed)* |
| `realmark_sessions` official KL | **0.012758** | 0.1031 *(distillation shift)* |

</details>

<details>
<summary><strong>Negative results — Track B scale healing (both reverted byte-exact)</strong></summary>

| Run | Recipe | Internal val KL | Official top-1 | Official `macro_all_kl` | Verdict |
| --- | --- | ---: | ---: | ---: | --- |
| Track B heal v1 | `lr=6e-4`, `batch=4`, 256/42 rows (57 min) | oscillated (+2.0% to −3.5%) | 93.887% → **93.762%** (−0.125 pt) | 0.017444 → 0.017582 | **REVERTED** |
| Track B heal v2 | `lr=1.5e-4`, `batch=8`, 512/84 rows, 40 steps (3.1 h) | 0.019044 → 0.019018 (−0.136%) | 93.887% → **93.797%** (−0.090 pt) | 0.017444 → 0.017579 | **REVERTED** *(full-vocab KL mean −2.09%, macro −4.19%)* |

Both Track B heals were restored via `fitq heal` rollback sidecar (`exact_sha256=True`, `weights_sha256` `d8685f46…`).

</details>

---

## Measured serving (TensorFold on one GB10)

![Serving speed on one DGX Spark](assets/serving-performance.png)

All 36 arms ran on one rented Lium NVIDIA DGX Spark GB10 (`sm_121`, 121 GiB unified, `$0.64` total sweep) using TensorFold `1.5.0` (`#12327` merged with `origin/main` `1272373b1b`, plus [`patches/wave3-dflash2-cublaslt-pruned.patch`](patches/wave3-dflash2-cublaslt-pruned.patch)). **36/36 verified exact** vs `draft: false` (`078247baac60`; CLI `tg128` `ea032b3e8ed6`). Raw JSON receipts: [`benchmarks/dflash2-sweep-20261228/`](benchmarks/dflash2-sweep-20261228/).

| Configuration | Load | `tg128` | `code_off` | `prose_off` | `json_off` | `code_on` | `math_on` | C4 (`cli` / `code`) | C8 / C16 / C32 (`cli`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior `1.4.10` plain (FUSE) | 2,431.0 s | 32.1 | — | — | — | — | — | 69.7 / — | — |
| `1.5.0` plain (`c1`) | 21.4 s | 48.8 | 48.86 | 48.95 | 48.84 | 48.15\* | 48.22\* | 47.6 / 48.3 | — |
| `1.5.0` DF2 `RadixArk` unpriced (`c5`) | 33.2 s | 49.6 | 77.71 | 51.52 | 63.50 | 54.45 | 61.60 | 47.7 / 68.8 | — |
| **`+ wave3` `cublasLt` + `98,592` `par4` (`g5`)** | **33.6 s** | **59.6** | **111.64** | **72.51** | **80.42** | **74.84** | 80.67 | **107.2 / 119.6** | — |
| `+ wave3` `cublasLt` + `98,592` `par1` (`g1`) | 34.0 s | 60.3 | 108.10 | 72.20 | **83.32** | **74.94** | 86.24 | 57.6 / 100.8 | — |
| `+ wave3` `cublasLt` + `98,592` `incoai` (`g2`) | 34.0 s | 57.7 | 102.50 | 72.17 | 82.28 | 71.34 | **87.68** | 57.0 / 107.2 | — |
| `+ wave3` `cublasLt` + `65,536` `par1` (`g3`) | 33.8 s | **61.8** | 102.85 | 71.58 | 79.78 | 71.94 | 87.52 | 58.4 / 97.5 | — |
| `+ wave3` `cublasLt` + `98,592` `par16` (`g7`) | 45.5 s | 59.3 | 110.52 | **73.01** | 80.52 | — | — | 107.1 / 119.2 | **149.3 / 187.9** / — |
| Plain `par16` (`e5`) / DF2 `par32` (`e6`) | 34.3 / 39.4 s | 46.7 / 48.5 | 48.1 / 76.0 | 48.1 / 51.2 | 48.1 / 63.0 | — | — | 110.0 / 121.6 | 156.9 / **202.0** / **216.4** |
| `+ wave3` `par4` `embed=host` `65k` (`g8`) | 37.2 s | 59.5 | 106.72 | 69.34 | 79.26 | 73.58 | 81.01 | 107.0 / 119.2 | — |

*\*`code_on` / `math_on` for plain `1.5.0` from `b0_plain_base`.*

![GB10 DFlash2 Speedup Ladder & Round Cost](assets/optimization-progression.png)

**Full 36-arm table, OLS fits (`31.15 + 1.86·(w−1)` ms), `TF_QWEN4_PROFILE` breakdown, and rejected levers (`FUSED_ARGMAX=1`, `DFLASH_SHARED_2=1`, `vocab=32768`):** see **[docs/serving-levers.md](docs/serving-levers.md)**.

---

## Runtime footprint and requirements

- **Target hardware:** one NVIDIA DGX Spark / ASUS GX10, GB10 (`sm_121`), Linux `aarch64`, 128 GB unified memory (`121 GiB` visible).
- **Toolchain:** Zig `0.17.0` exact + CUDA (`nvcc` ≥ 12.8; CUDA 13.0 used) for TensorFold; Python `3.11+` + CUDA for TandemEngine; Rust `1.89.0` + CUDA for REXL3.
- **Disk margins:** `63.82 GiB` for the FITQ 2.0 pack (+ drafter weights); REXL3 lossy conversion requires **≥ 150 GiB free**.

| Component | Size (GiB) | Placement |
| --- | ---: | --- |
| Text decoder weights (`fq6` 12,090 · `fq5` 8,390 · `plain8` 393 · `exact` non-PLE) | 24.82 | GPU (`eff_bpw` **6.0838**; **5.8516** with `embed=host`) |
| Vision encoder | 0.42 | GPU (skipped in Tandem/REXL3 profiles) |
| MTP layer-0 (`fq4` 527) | 0.41 | GPU (refused by TensorFold; wired in Tandem `#195`) |
| **Total GPU weights (TensorFold native FITQ 2.0)** | **25.64** | **GPU** |
| Exact-BF16 PLE n-gram table | 38.15 | Host-mapped (RAM / page cache) |
| **On-disk total (20 shards + manifest)** | **63.82** | `68,526,188,961` bytes (`total_bpw` **9.6476**) |

- **TandemEngine estimate:** repacks routed `fq5`/`fq6` experts to **MXFP8** (~38 GiB experts + 38.15 GiB PLE + ~3 GiB dense ≈ **79 GiB** on GB10).
- **Optional VRAM saver (`[PROVEN]`):** `--embedding-residency host` offloads `0.947 GiB` BF16 `embed_tokens` to host (`−0.232` bpw) with `59.5 tok/s` `tg128` and `119.2 tok/s` C4 code (`g8`).

---

## Quick start

### 1. Download and verify the checkpoint

```bash
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
python -m fitq.cli verify ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
# Expected: PASS; 33,164 payload hashes; weights_sha256 d8685f46...
```

### 2. Choose your engine

#### Option A — TensorFold (`[PROVEN]` fastest native FITQ 2.0 + DFlash2 on one GB10)

```bash
# Build with Zig 0.17.0 (with patches/wave3-dflash2-cublaslt-pruned.patch or split PRs #12413/#12414/#12418)
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc

# Balanced optimum: 111.64 code_off, 59.6 tg128, C4 107.2/119.6 tok/s, 36/36 exact
PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
DRAFTER_DIR=./Qwen4-35B-A3B-DFlash2 \
MODE=balanced \
  bash scripts/serve_tensorfold.sh
# Modes: balanced (par4, 98.6k) | single (par1, 60.3 tg128) | math (par1, 65k, 87.7 w/ incoai)
#        batch (par16, 187.9 C16) | low-vram (embed=host, eff 5.852 bpw) | plain (202.0 C16)
```

Full build/tokenizer/env notes: **[docs/recipes/tensorfold.md](docs/recipes/tensorfold.md)**.

#### Option B — TandemEngine (native loader + MXFP8 SM121a kernels, PR `#195`)

```bash
git clone -b kearuga-qwen4-fitq2 https://github.com/0xWhiteMage/TandemLLM-kearuga.git

TANDEM_DIR=./TandemLLM-kearuga \
PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
DRAFTER=dflash2 \
DRAFTER_DIR=./Qwen4-35B-A3B-DFlash2 \
DENSE_FMT=bf16 \
  bash scripts/serve_tandem.sh
# Optional: DENSE_FMT=fp8 ([UPSTREAM] NVFP4 +55%; [UNTESTED] on FITQ2), DRAFTER=mtp, KV_FP8=1
```

Full notes: **[docs/recipes/tandem.md](docs/recipes/tandem.md)**.

#### Option C — REXL3 (lossy FITQ 2.0 → EXL3 bridge, PRs `#273` & `#274`)

```bash
git clone -b engine/fitq-exl3-bridge https://github.com/0xWhiteMage/REXL3.git
# Build rexl3-serve + CUDA libgb_quant.so (see docs/recipes/rexl3.md), then:

REXL3_DIR=./REXL3 PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
OUT_DIR=./qwen4-fitq2-exl3 BITS_PROFILE=balanced \
  bash scripts/convert_rexl3.sh

REXL3_DIR=./REXL3 EXL3_DIR=./qwen4-fitq2-exl3 DRAFT_DIR=./dflash2-exl3 \
SLOTS=16 MAX_MODEL_LEN=262144 PREFIX_CACHE=on \
  bash scripts/serve_rexl3.sh
```

Full notes: **[docs/recipes/rexl3.md](docs/recipes/rexl3.md)**.

---

## Use the API

All three launchers expose a local OpenAI-compatible HTTP endpoint (do not expose unauthenticated endpoints to the public internet; use localhost + SSH tunnel or an authenticated proxy):

```bash
curl -N http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kearuga-tb-fitq201",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C."}],
    "stream": true,
    "stream_options": {"include_usage": true},
    "max_tokens": 1024,
    "temperature": 0.0
  }'
```

Confirm the served model ID via `/v1/models` (TandemEngine uses `TandemLLM`, default port `8000`; REXL3 uses port `8000` by default). For greedy exactness checks against DFlash2 on TensorFold, send `"draft": false` and compare output tokens SHA-256 against the drafted call.

---

## Reproducibility boundaries

| What this repository provides | What it does not establish |
| --- | --- |
| Public HF checkpoint pins, `SHA256` / manifest hashes, and `fitq verify` receipt | Task-accuracy benchmarks (MMLU / GSM8K / HumanEval / tool-call suites) |
| Live QuantMark `fast_core` `topk_api_k20` entry (**PR #49 merged**, **#15 / 164**) & full-vocab harness JSON | `exact_full_vocab` QuantMark KL leaderboard entry |
| 36-arm TensorFold `1.5.0` GB10 DFlash2 + levers sweep (`36/36` exact), `262k` ctx boot/C4, `embed=host` | Sustained long-context (64K–262K) latency SLO or multi-node TP |
| Working TandemEngine FITQ 1.0/2.0 loader & passing CPU suite (`#195`, 3/3 CPU CI green) | Full-model GPU serving speed or exactness of Tandem's MXFP8 repack path |
| Working REXL3 FITQ 2.0 → EXL3 streaming bridge & passing CI (`#273`/`#274`, 10/10 green, CLA signed) | Full-model EXL3 pack quality/KL (lossy re-quant) or GB10 serving speed |
| Turnkey launchers, conversion/eval/heal scripts, and JSON validation workflow | Bit-identical rebuilds across different CUDA / PyTorch / Zig / GPU driver versions |

---

## Upstream PRs and live CI status

Full coordination log in **[docs/prs-and-upstreams.md](docs/prs-and-upstreams.md)**.

| Repo & PR / Issue | Head | Live status | Next gate |
| --- | --- | --- | --- |
| [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) | `635e3fa` | **MERGED** (`2026-12-28T11:41:55Z`, `ac033bba`) | Live **#15 / 164** Qwen4 |
| [`REXL3/REXL3#273`](https://github.com/REXL3/REXL3/pull/273) | `67b29c290` | **10/10 `SUCCESS`** (CLA signed) | Maintainer review & merge |
| [`REXL3/REXL3#274`](https://github.com/REXL3/REXL3/pull/274) | `18aada84d` | **10/10 `SUCCESS`** (CLA signed) | Maintainer review & merge |
| [`ashhart/TensorFold#12324`](https://github.com/ashhart/TensorFold/pull/12324) | `5553ad7b3` | **`verify`/`fmt`/`pytest`/`fast-gate` `SUCCESS`**; `zig` running | **`ashhart` marked `READY`** |
| [`TandemLLM/TandemEngine#195`](https://github.com/TandemLLM/TandemEngine/pull/195) | `9f40480da` | **`cpu suite`, `cpu mla exact`, `cpu lfm2 stage` `SUCCESS`** | `0xBakeer` Spark GPU gate |
| [`ashhart/TensorFold#12413`](https://github.com/ashhart/TensorFold/pull/12413) | `9221b2c02` | `action_required` (fork workflow hold) | Maintainer CI approval & review |
| [`ashhart/TensorFold#12414`](https://github.com/ashhart/TensorFold/pull/12414) | `6b4b3683b` | `action_required` (fork workflow hold) | Maintainer CI approval & review |
| [`ashhart/TensorFold#12418`](https://github.com/ashhart/TensorFold/pull/12418) | `4c5f6d636` | `action_required` (fork workflow hold) | Maintainer CI approval & review |
| [`ashhart/TensorFold#12327`](https://github.com/ashhart/TensorFold/pull/12327) | `a88dee86a` | **Draft** (`pr_check` 0 errors) | `#11417` A8 policy & `#12365` |

Linked issues: [`REXL3/REXL3#272`](https://github.com/REXL3/REXL3/issues/272) · [`ashhart/TensorFold#11417` comment](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433).

---

## Repository map

```text
assets/                       White Mage banner, serving chart, QuantMark frontier & ladder
docs/
  recipes/tensorfold.md       TensorFold CUDA/Metal recipe (primary proven route)
  recipes/tandem.md           TandemEngine native FITQ → MXFP8 recipe (#195)
  recipes/rexl3.md            REXL3 FITQ 2.0 → EXL3 bridge recipe (#273/#274)
  conversion-recipe.md        Clean-base FITQ 2.0.2 conversion & heal records
  serving-levers.md           Full 36-arm table, OLS fits, CUDA profile & rejected levers
  prs-and-upstreams.md        Complete PR/issue/branch index
  troubleshooting.md          Real incidents & fixes (tokenizer, FUSE, OOM, etc.)
patches/                      wave3-dflash2-cublaslt-pruned.patch (split into #12413/#12414/#12418)
benchmarks/                   Live QuantMark snapshot, official JSONs & 36-arm GB10 receipts
scripts/                      Turnkey 3-engine launchers + conversion, eval, heal & bench scripts
.github/workflows/checks.yml  JSON validity, bash -n, py_compile & relative-link verification
INSIGHTS.md                   Architectural rationale, Track A→B delta & heal negatives
CHANGELOG.md                  Chronological release, PR & measurement history
summary.md                    One-page release summary card
ATTRIBUTIONS.md               Detailed credits & BibTeX
THIRD_PARTY_NOTICES.md        Apache-2.0 / CC BY 4.0 / AGPL-3.0 boundary
RELEASE_PROVENANCE.json       Exact source, converter, manifest & integrity pins
```

## Troubleshooting

Start with **[docs/troubleshooting.md](docs/troubleshooting.md)** for verified fixes covering the missing `qwen4-ultra` tokenizer asset, slow serial SHA-256 over FUSE, `MTP drafting is off`, `TF_QWEN4_LAZY_MAPS=1`, `fitq heal` `RC=137` cgroup limits, `sm_89` `torch._grouped_mm` fallback, Tandem `ops/start.sh` `QSE_WEIGHTS_FILES`/600 s timeout, and REXL3 `--allow-unvalidated-pack`. **Do not swap weights or engines while keeping old benchmark numbers.**

## Credits and licences

| Creator / contributor | Contribution |
| --- | --- |
| **Alibaba Cloud / Qwen Team** | Original `Qwen/Qwen4-35B-A3B` base model, architecture, tokenizer & Apache-2.0 LICENSE |
| **Morrowmake** | [FITQ](https://github.com/Morrowmake/fitq) v2.0.2 format, converter, verifier, calibration corpus & evaluator (tooling Apache-2.0; spec CC BY 4.0) |
| **Kindling AI** | [QuantMark](https://github.com/kindlingai/quantmark) benchmark, public teacher packs, `fast_core` split & live leaderboard (Apache-2.0) |
| **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2)** | `Qwen4-35B-A3B-DFlash2` drafter (`162f0a55c9d0`, Apache-2.0) — default code/balanced drafter |
| **[Inco AI (`incoai`)](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)** | `Qwen4-35B-A3B-DFlash2` drafter (`c57d1bbcaafd`, Apache-2.0, based on RadixArk) — math-on alt; **z-lab** original DFlash research |
| **Ash (`ashhart`) & TensorFold contributors** | [TensorFold](https://github.com/ashhart/TensorFold) serving engine (Apache-2.0) & `#12324` review |
| **`cantkow`** | FITQ 2.0 stack (`#11417`), `TF_QWEN4_PLE_POPULATE=1` (`#12362`), split MTP layer-0 (`#12364`) & Metal 3.2 (`#12365`) |
| **`abliter8-ai`** | DFlash2-on-FITQ startup fix (`#12043`, merged 2026-12-28) |
| **`joshuaswarren`** | Vectorized FITQ 2.0 tile decode & FP64 FWHT (`#12149`) |
| **`amir-ag` & `nvmmonkey`** | Original config verify (`#12263`) & keyed CUDA graph OOM retry (`#12200`) |
| **[`0xBakeer` & TandemLLM contributors](https://github.com/TandemLLM/TandemEngine)** | TandemEngine serving engine (AGPL-3.0) & `#195` Spark boot review |
| **[`am423` & REXL3 contributors](https://github.com/REXL3/REXL3)** | REXL3 serving engine (AGPL-3.0) & `#272`/`#273`/`#274` review |
| **0xWhiteMage / Kearuga** | Quantized release, QuantMark evaluation, 36-arm GB10 DFlash2 sweep, `wave3` patch, upstream PRs & this recipe |
| **NVIDIA, PyTorch, Triton, Zig & Rust contributors** | Hardware, CUDA, compiler & evaluation toolchain |

Authored docs, scripts, charts, and JSON receipts in this repository are **Apache-2.0** (`LICENSE`), matching `Qwen/Qwen4-35B-A3B`, `Morrowmake/fitq` tooling (spec CC BY 4.0), `kindlingai/quantmark`, `RadixArk`/`incoai` DFlash2 drafters, and `ashhart/TensorFold`. **TandemEngine** and **REXL3** are separately distributed **AGPL-3.0** projects and are not vendored here. No upstream endorsement is implied.

See **[ATTRIBUTIONS.md](ATTRIBUTIONS.md)** for full BibTeX citations and **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** for licensing boundaries.
