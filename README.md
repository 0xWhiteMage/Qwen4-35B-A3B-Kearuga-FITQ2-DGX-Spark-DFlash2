# 🧙‍♂️ Qwen4-35B-A3B Kearuga FITQ 2.0 on a Single DGX Spark

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.1.0-blue.svg" alt="Release v0.1.0"></a>
  <a href="https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw"><img src="https://img.shields.io/badge/%F0%9F%A4%97_HuggingFace-FITQ2_5.70bpw-yellow.svg" alt="HuggingFace Model"></a>
  <a href="https://github.com/kindlingai/quantmark/pull/49"><img src="https://img.shields.io/badge/QuantMark-PR_%2349-orange.svg" alt="QuantMark PR #49"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License Apache-2.0"></a>
</p>

Unified serving, conversion, evaluation, and upstream-PR repository for **[Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** across all three engines — **TensorFold**, **TandemEngine**, and **REXL3** — on a single 128 GB NVIDIA DGX Spark (GB10 / `sm_121`).

Every claim is tagged **`[PROVEN]`** (measured on our hardware/CI), **`[UPSTREAM]`** (merged upstream, not yet re-measured on this pack), or **`[UNTESTED]`** (implemented on branch, full-model serve not yet run).

* 🏆 **Best FITQ / FITQ 2.0 arm on QuantMark `fast_core`** (`[PROVEN]`): **93.89%** top-1 match, **0.017444** macro KL (`topk_api_k20` lower bound), **98.27%** fidelity — **+1.43 pt** above the prior best FITQ arm (92.46%) and **+1.78 pt** above the prior best FITQ 2.0 arm (92.11%) on the 2026-12-27 13:57Z snapshot (162 Qwen4 arms).
* 📦 **Exact-BF16 Host-Mapped PLE Table**: **24.82 GiB** text decoder GPU weights (`eff_bpw` **6.0838**) + 0.42 GiB vision + 0.41 GiB MTP = **25.64 GiB GPU**; **38.15 GiB** exact-BF16 PLE n-gram table stays host-mapped in RAM/page cache (**63.82 GiB** on disk).
* ⚡ **Baseline Measured on One GB10** (`[PROVEN]`): TensorFold 1.4.10 CUDA **plain decode** (`--no-drafts`, `accepted=0/0`) measures **32.1 tok/s** `tg128` (TTFT 525.5 ms, ITL p50 30.5 ms) and **69.7 tok/s** aggregate at c=4.
* 🚀 **DFlash 2 Status** (`[UPSTREAM]`): upstream [`ashhart/TensorFold#12043`](https://github.com/ashhart/TensorFold/pull/12043) (merged 2026-12-28) enables `--drafter` (DFlash 2) on FITQ targets; TandemEngine supports `--drafter dflash2` / `--drafter mtp`; REXL3 supports `--spec auto --draft <dflash2-exl3>` / `--spec mtp` on a bridged EXL3 pack. **None of the three has been re-benchmarked with DFlash 2 on this exact 5.70 bpw pack yet.**
* 🔗 **Single Source of Truth**: consolidates the three earlier split private review repos (`TensorFold-kearuga-fitq2`, `TandemLLM-kearuga-fitq2`, `REXL3-kearuga-fitq2`) into one repository. Upstream PRs run from the public fork branches.

> 📖 **Deep Dive**: Read **[INSIGHTS.md](INSIGHTS.md)** for architectural rationale, why clean-base eliminated the `realmark_sessions` KL tail, why scale healing stayed reverted, and ranked speed levers.
>
> 📋 **One-Page Summary**: See **[summary.md](summary.md)** for exact checkpoint hashes, envelopes, and PR links.
>
> 🤗 **Model Checkpoint**: **[0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** @ `3040b071f8427bf843dc57010d3c8cbe4c60336b` (43 files, 63.84 GiB, Apache-2.0, public).

---

## 📢 Recent Updates

See the complete chronological log in **[CHANGELOG.md](CHANGELOG.md)**.

### 🌟 v0.1.0 Release Highlights (2026-12-28)
* **Clean-base FITQ 2.0.2 pack published** (`Qwen/Qwen4-35B-A3B` @ `c93e56b8…` → `final_bpw` 5.70, 20 shards, 33,164 tensors, `weights_sha256` `d8685f46…`, `fitq verify` PASS); flipped public on Hugging Face after review (`3040b071…`, HTTP 200).
* **QuantMark submission opened**: [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) (`validate --check-hf` PASS locally; leaderboard preview includes `qwen4-kearuga-fitq2-5.70bpw` at 93.89% / 6.0838 eff bpw; remote CI awaiting maintainer workflow approval).
* **TensorFold GB10 boot & baseline measured** (after installing the pinned `qwen4-ultra` tokenizer assets): `tg128` 32.1 tok/s, c=4 aggregate 69.7 tok/s, cold load 2,431 s (serial SHA-256 over FUSE → addressed by `#12324` + local NVMe).
* **Upstream engine PRs pushed & cleaned**:
  * TensorFold [`#12324`](https://github.com/ashhart/TensorFold/pull/12324) (parallel shard SHA-256 verify) & draft [`#12327`](https://github.com/ashhart/TensorFold/pull/12327) (`a88dee86` — all 600-line & lean checks clean, `pr_check` 0 errors).
  * TandemEngine [`#195`](https://github.com/TandemLLM/TandemEngine/pull/195) (`7a0cea9` — all 7 prior `cpu suite` failures fixed & verified locally; CI re-running).
  * REXL3 [`#272`](https://github.com/REXL3/REXL3/issues/272) (linked issue), [`#273`](https://github.com/REXL3/REXL3/pull/273) (converter bridge), [`#274`](https://github.com/REXL3/REXL3/pull/274) (recipe doc).
* **Two negative scale-healing runs recorded & reverted byte-exact**: Track B heal v1 (−0.125 pt top-1) and heal v2 (−0.090 pt top-1 despite −2.09% full-vocab KL mean) were reverted to pre-heal (`d8685f46…`).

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

### ⚡ 5. Measured Serving Baseline on One DGX Spark GB10 (`[PROVEN]`)

TensorFold **1.4.10** native CUDA (`families/qwen4`, plain decode, `--no-drafts`, `accepted=0/0`, default context `8192`, 57 lanes, load **2,431.0 s** over FUSE; `tensorfold bench`, seed `20261220`, greedy, 128 output tokens, thinking off). Receipts: [`benchmarks/tf-bench-decode.json`](benchmarks/tf-bench-decode.json), [`benchmarks/tf-bench-conc.json`](benchmarks/tf-bench-conc.json), [`benchmarks/tf-health.json`](benchmarks/tf-health.json).

| Suite (digest) | Case / Concurrency | OK | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `decode` (`ceb1c962bf9f`) | `tg128` | 1/1 | 32.10 | 32.10 | 525.5 / 525.5 | 30.47 / 35.59 |
| `concurrency` (`f1fcd644399d`) | c=1 | 1/1 | 28.95 | 32.48 | 502.9 / 502.9 | — |
| `concurrency` (`f1fcd644399d`) | c=4 | 4/4 | **69.70** | 19.30 | 752.8 / 1,276.3 | — |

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
- **Offload lever:** BF16 `embed_tokens` is `0.947 GiB` (**−0.232 bpw** if placed on host via `--embedding-residency host`, pending FITQ 2.0 validation).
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

### 2. Choose an engine

| Engine | Load path | Drafting / DFlash 2 | Status on this pack | Full recipe |
|---|---|---|---|---|
| **TensorFold** (Apache-2.0) | Native FITQ 2.0 CUDA/Metal | `[PROVEN]` plain (`--no-drafts`); `[UPSTREAM]` DFlash 2 (`#12043`) | `[PROVEN]` 32.1 tok/s `tg128`, 69.7 c=4 | [docs/recipes/tensorfold.md](docs/recipes/tensorfold.md) |
| **TandemEngine** (AGPL-3.0) | Native FITQ 1.0/2.0 → MXFP8 repack | `[UNTESTED]` MTP layer-0 / stock DFlash 2 | `[UNTESTED]` CPU tests PASS | [docs/recipes/tandem.md](docs/recipes/tandem.md) |
| **REXL3** (AGPL-3.0) | Lossy FITQ 2.0 → EXL3 bridge | `[UNTESTED]` MTP / EXL3 DFlash 2 | `[UNTESTED]` CPU round-trips PASS | [docs/recipes/rexl3.md](docs/recipes/rexl3.md) |

* **TensorFold:**
  ```sh
  zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
  zig-out/native/bin/tensorfold-native serve ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
    --name kearuga-fitq2 --parallel 1 --context 8192 --temperature 0 --no-drafts
  ```
* **TandemEngine:**
  ```sh
  export TANDEM_ENGINE_QWEN4_PLE_MODE=warm TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto TANDEM_ENGINE_QWEN4_HC_INT8=0
  python -u server/app.py --model ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
    --drafter mtp --vision off --host 127.0.0.1 --port 8000 --max-len 32768 --default-max-tokens 4096
  ```
* **REXL3:** see [docs/recipes/rexl3.md](docs/recipes/rexl3.md) for the 5-step `--pack-layout` → `--group` → `--ngram` → `--assemble` → `rexl3-serve --allow-unvalidated-pack` flow.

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
| QuantMark `fast_core` official `topk_api_k20` score & full-vocab harness JSON | `exact_full_vocab` QuantMark KL leaderboard entry or maintainer merge of PR `#49` |
| Single-run TensorFold 1.4.10 GB10 plain-decode & c=1/c=4 receipts | DFlash 2 speedup on this exact pack, tuned long-context throughput, or sustained latency SLO |
| Working TandemEngine FITQ 1.0/2.0 loader & passing CPU golden/guard tests | Full-model GPU serving speed or exactness of Tandem's MXFP8 repack path |
| Working REXL3 FITQ 2.0 → EXL3 streaming converter & CPU round-trip tests | Full-model EXL3 pack quality/KL (lossy re-quant) or serving speed |
| Exact scripts for conversion, eval, heal, and TensorFold boot/bench | Bit-identical rebuilds across different CUDA/PyTorch/Zig/GPU driver versions |

---

## 🔗 Upstream PRs & Issues

Full table & coordination notes in **[docs/prs-and-upstreams.md](docs/prs-and-upstreams.md)**.

- QuantMark: [kindlingai/quantmark#49](https://github.com/kindlingai/quantmark/pull/49)
- TensorFold: [ashhart/TensorFold#12324](https://github.com/ashhart/TensorFold/pull/12324) · [ashhart/TensorFold#12327](https://github.com/ashhart/TensorFold/pull/12327) (`a88dee86`) · [#11417 comment](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433)
- TandemEngine: [TandemLLM/TandemEngine#195](https://github.com/TandemLLM/TandemEngine/pull/195) (`7a0cea9`)
- REXL3: [REXL3/REXL3#272](https://github.com/REXL3/REXL3/issues/272) · [#273](https://github.com/REXL3/REXL3/pull/273) · [#274](https://github.com/REXL3/REXL3/pull/274)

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
├── benchmarks/                  # QuantMark official JSONs, BENCHMARKS.json, TF receipts
└── scripts/                     # Reusable conversion, eval, heal, scoring & bench scripts
```

## 🛠️ Troubleshooting

See **[docs/troubleshooting.md](docs/troubleshooting.md)** for verified fixes covering the missing `qwen4-ultra` tokenizer asset, slow serial SHA-256 boot over FUSE, `MTP drafting is off`, `TF_QWEN4_LAZY_MAPS=1`, `fitq heal` `RC=137` cgroup limits, `sm_89` `torch._grouped_mm` fallback, Tandem `ops/start.sh` `QSE_WEIGHTS_FILES`/600 s timeout, and REXL3 `--allow-unvalidated-pack`.

## 🙏 Credits & Licenses

See **[ATTRIBUTIONS.md](ATTRIBUTIONS.md)** and **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**. Authored docs, scripts, and JSON receipts in this repository are **Apache-2.0** (`LICENSE`), matching `Qwen/Qwen4-35B-A3B`, `Morrowmake/fitq` (format spec CC BY 4.0), `kindlingai/quantmark`, and `ashhart/TensorFold`. **TandemEngine** and **REXL3** are separately distributed **AGPL-3.0** projects and are not vendored here. No upstream endorsement is implied.
