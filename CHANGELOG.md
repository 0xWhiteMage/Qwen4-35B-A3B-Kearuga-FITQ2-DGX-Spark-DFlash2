# 📜 Changelog

All notable releases, measurements, PR milestones, and negative results for **Qwen4-35B-A3B Kearuga FITQ 2.0** are recorded here.

---

## [v0.2.4] - 2026-12-29

### 🔀 Upstream Merges Routed Back Into the Recipe
* **TandemEngine [`#195`](https://github.com/TandemLLM/TandemEngine/pull/195) merged upstream** (`main` @ `7d4108c49`): README, recipe, launcher, notices, PR ledger, and summary now clone `TandemLLM/TandemEngine` directly instead of the `0xWhiteMage` fork.
* **TensorFold [`#12324`](https://github.com/ashhart/TensorFold/pull/12324) and [`#12413`](https://github.com/ashhart/TensorFold/pull/12413) merged upstream.** The combined serving branch was rebuilt as `0xWhiteMage/TensorFold:serve/kearuga-qwen4-fitq2-dflash2` @ **`2717db597`**: upstream `main` `b4761efc` + draft `#12327` + reviewed open `#12414` (`bc88bb242c`) / `#12418` (`505a0730a`) opt-ins.
* Post-rebase TensorFold verification: focused suites **66/66 steps / 305/305 tests**, full `test-qwen4-host` **61/61 steps / 755/755 tests**, and `compile-native-cuda-windows` **17/17 steps**.
* Updated user-facing TensorFold docs and `scripts/serve_tensorfold.sh`: no monolithic Wave 3 patch is needed; `TENSORFOLD_OPTINS=1` (legacy alias `WAVE3_PATCHED`) enables `TF_QWEN4_DFLASH_CUBLAS=1` and numeric `TF_QWEN4_DFLASH_VOCAB` (`98592` default in most drafted modes), while `0` runs the full-head/full-BF16 ablation.
* Marked all 28 Dec speed measurements as archived predecessor-branch (`eefe98f7a`) evidence pending a fresh GPU benchmark of `2717db597`; documented that `TF_QWEN4_DFLASH_TIME` existed only in the prototype and is not in the final serving branch.
* Fixed `MODE=low-vram` so it actually defaults to `--context 65536` unless the caller explicitly sets `CONTEXT`; verified mode composition with a stub launcher.

---

## [v0.2.3] - 2026-12-29

### ✨ User-Facing Readability & Asset Polish
* Rewrote `README.md` around clear reader questions and section-to-section hooks: why run it, quality vs FP8, real-world speed profiles, engine picker, quick start, memory footprint, first API request, honest verification scope, upstream PRs, and credits.
* Regenerated all 4 PNG assets (`assets/header.png`, `assets/serving-performance.png`, `assets/quantmark-frontier.png`, `assets/optimization-progression.png`) with plain-English labels, smoothed vignette blending, zero overlaps, and zero internal run codenames.
* Fixed `README.md` `curl` sample model ID (`kearuga-fitq2`, matching `scripts/serve_tensorfold.sh`) and updated stale status notes in `docs/recipes/rexl3.md`, `docs/conversion-recipe.md`, `INSIGHTS.md`, and `summary.md`.
* Removed internal infrastructure/project notes (`Lium`, pod IDs, spend, `Track A/B`, and redundant "clean base" framing) across user-facing docs.

---

## [v0.2.2] - 2026-12-29

### 🎨 Presentation, Visuals, Live CI & Complete Credits
* Rebuilt `README.md` to match the White Mage / Kearuga recipe layout (`thinkingcap-qwen3.8-27b-exl3-tandemllm`): centered hero banner, 8 `shields.io` badges, release-at-a-glance cards, architecture diagram, collapsible `<details>` evidence sections, OpenAI-compatible API example, and explicit reproducibility boundaries.
* Added 4 branded PNG assets rendered straight from verified repository JSON receipts (`assets/header.png`, `assets/serving-performance.png`, `assets/quantmark-frontier.png`, `assets/optimization-progression.png`).
* Updated QuantMark leaderboard table and frontier plot to the live `2026-12-28T13:11:20Z` snapshot (`benchmarks/live-leaderboard-20261228.json`, 477 total arms, 164 ranked Qwen4 arms, **#15 / 164**).
* Synced live PR CI status: REXL3 `#273`/`#274` **10/10 `SUCCESS`** (CLA signed), TensorFold `#12324` marked **`READY`** by `ashhart`, TandemEngine `#195` **3/3 CPU CI jobs `SUCCESS`**.
* Completed contributor credits & Apache-2.0 notices in `README.md`, `ATTRIBUTIONS.md`, and `THIRD_PARTY_NOTICES.md` (adding `RadixArk`, `incoai`, `z-lab`, `0xBakeer`, `am423`, `amir-ag`, and `nvmmonkey`).
* Added `.github/workflows/checks.yml` (JSON validation, README relative-link/asset check, `bash -n`, `py_compile`).

---

## [v0.2.1] - 2026-12-29

### 🔧 Upstream PR Reviews Addressed & `wave3` Split
* **Split `patches/wave3-dflash2-cublaslt-pruned.patch` into 3 standalone TensorFold PRs** (all noreply-authored, `pr_check` 0 errors, 0 new lean findings, 0 new cross-family edges, host tests green):
  * [`ashhart/TensorFold#12413`](https://github.com/ashhart/TensorFold/pull/12413) (`9221b2c02`): lone-stream `TF_QWEN4_DFLASH_PRICES_MS` at `--parallel > 1` (`18/18` pass).
  * [`ashhart/TensorFold#12414`](https://github.com/ashhart/TensorFold/pull/12414) (`6b4b3683b`): cached `cublasLt` BF16 projections (`TF_QWEN4_DFLASH_CUBLAS`, `134/134` env + `30/30` sync pass).
  * [`ashhart/TensorFold#12418`](https://github.com/ashhart/TensorFold/pull/12418) (`4c5f6d636`): opt-in pruned BF16 draft head (`TF_QWEN4_DFLASH_VOCAB`, `98592` stock incl. special tokens, `48/48` pass).
* **TensorFold [`#12324`](https://github.com/ashhart/TensorFold/pull/12324) (`5553ad7b3`):** addressed all `ashhart` review items (noreply email, `fitq2_verify_test.zig` 2-shard lowest-index test `19/19`, `Mode` enum, `CHANGELOG.md` bullet, `pr_check` 0 errors). Coordination note posted on `#12327`.
* **TandemEngine [`#195`](https://github.com/TandemLLM/TandemEngine/pull/195) (`9f40480d`):** addressed all 4 `0xBakeer` Spark boot review items (host-PLE CUDA graph disable before `self_check`, FITQ 1.0 `exact` device placement, default `--vision on` no-op hook, SM121a `mxfp8_moe_sm121_decode` MTP call, shard path-traversal refusal, `/health` format override, unit tests, Qwen4-only `GOLDEN_FP4`). `6/6` CPU test files green; `GOLDEN_V2` untouched.
* **REXL3 [`#273`](https://github.com/REXL3/REXL3/pull/273) (`67b29c2`) & [`#272`](https://github.com/REXL3/REXL3/issues/272):** added `tools/test_fitq_bridge.py` (`5/5 OK`, zero-dep skip verified) and posted omitted `[finding]` fields on `#272`.

### 🚀 Unified 3-Engine Recipe & Turnkey Launchers
* Added [`scripts/serve_tensorfold.sh`](scripts/serve_tensorfold.sh), [`scripts/serve_tandem.sh`](scripts/serve_tandem.sh), [`scripts/convert_rexl3.sh`](scripts/convert_rexl3.sh), and [`scripts/serve_rexl3.sh`](scripts/serve_rexl3.sh) (`bash -n` verified).
* Upgraded `README.md` Quick Start and `docs/recipes/{tensorfold,tandem,rexl3}.md` / `docs/serving-levers.md` so all 3 engines are selectable upfront with source-verified optimal flags and honest `[PROVEN]`/`[UPSTREAM]`/`[UNTESTED]` tags.

---

## [v0.2.0] - 2026-12-28

### 🏆 QuantMark PR #49 Merged & Live
* [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) **merged** at `2026-12-28T11:41:55Z` (`ac033bba`, rebuilt `dd1f894`). Live at [kindlingai.github.io/quantmark/models/qwen4/](https://kindlingai.github.io/quantmark/models/qwen4/).
* **Live rank #15 / 164** ranked Qwen4 `fast_core` arms (477 total arms across families): **93.89%** top-1, **0.017444** macro KL (`topk_api_k20`), **6.0838** eff bpw — **#1 FITQ / FITQ 2.0 arm by 22 positions**, beating `qwen4-official-fp8` (#18, 93.81% @ 9.05 eff bpw). Snapshot: `benchmarks/live-leaderboard-20261228.json`.

### ⚡ GB10 DFlash2 + All-Levers Sweep (36/36 Exact)
* Benchmarked on one NVIDIA DGX Spark GB10 (`sm_121`, 121 GiB unified memory).
* Built TensorFold `1.5.0` (`#12327` merged cleanly with `origin/main` `1272373b1b`, incl. `#12043` DFlash2-on-FITQ, `#12362` exact-BF16 `TF_QWEN4_PLE_POPULATE=1`, `#12149` SIMD fitq2, `#12324` parallel shard verify) on fast local overlay.
* **Cold boot:** `2,431.0 s → 32.7 s` cold / `21.0 s` warm (**74–116× faster**).
* **Plain decode (`1.5.0`):** `32.1 → 48.8 tok/s` (`+52%`; `TF_QWEN4_PROFILE=1` GPU `21.70 ms`: `gdn` 5.34, `head` 4.39, `hc` 4.22, `experts` 3.72, `qsa` 1.86, `shared_expert` 1.40, `router` 0.48, `ple` 0.18 ms). `TF_QWEN4_FAST_PROJ=0` confirmed −21.8% (`38.2 tok/s`).
* **DFlash2 (`RadixArk` vs `incoai`) + measured `TF_QWEN4_DFLASH_PRICES_MS`:** unpriced defaults drafted only `1.5–2.6` of 7 tokens/round; OLS-fitted prices (`35.16 + 2.01·(w−1)`, `R²=0.9907`) jumped `code_off` `77.7 → 97.8 tok/s`, `math_on` `61.6 → 82.3`, `prose_off` `51.5 → 64.1`.
* **Added `patches/wave3-dflash2-cublaslt-pruned.patch`:** cached `cublasLt` BF16 `M>=2` + `pruned_vocab.stock` (`98,592` rows, 385 MiB BF16) + lone prices on `--parallel > 1` + `TF_QWEN4_DFLASH_TIME=1`. Dropped `DFLASH_TIME` from `~9.5 ms → 7.79 ms` (`248k`) → **`5.02 ms`** (`98.6k`, OLS `31.15 + 1.86·(w−1)`).
* **Peak measured numbers (`36/36` exact vs `draft: false` `078247baac60` & `tg128` `ea032b3e8ed6`):**
  * `g5_v98k_rx_par4`: `tg128` **59.6**, `code_off` **111.64**, `prose_off` **72.51**, `json_off` **80.42**, `code_on` **74.84**, `math_on` **80.67**, **C4 `107.2 / 119.6`**.
  * `g1_v98k_rx_par1` / `g2_v98k_in_par1`: `tg128` **60.3**, `json_off` **83.32**, `code_on` **74.94**, `math_on` **87.68** (`incoai`).
  * `g3_v65k_rx_par1`: `tg128` **61.8** (`DFLASH_TIME` `4.39 ms`); `g4_v32k_rx_par1`: regressed across all workloads.
  * Concurrency scaling: **C8 `149.3 / 165.8`**, **C16 `187.9` DF2 / `202.0` plain**, **C32 `216.4 tok/s`** (`32/32` OK).
  * Verified `TF_QWEN4_PLE_POPULATE=1` (`40.96 GB` in 230–385 ms), `--embedding-residency host` (`eff_bpw` `6.084 → 5.852`, `59.5` `tg128` / `106.7` `code_off` / `119.2` C4), `--context 65536` / `262144` (`53.0 s` load).
* **Negative levers recorded:** `TF_QWEN4_FUSED_ARGMAX=1` (`47.48` vs `48.86`, **−2.8%**), `TF_QWEN4_DFLASH_SHARED_2=1` (`UnpricedSharedDrafts`).

### 🧹 Repo & CI Status
* **TandemEngine [`#195`](https://github.com/TandemLLM/TandemEngine/pull/195) (`7a0cea9b`):** CI run `52250466730` completed — **all 7 prior `cpu suite` failures PASS** (`449/451 ok`, 3,539 tests, `cpu mla exact` PASS); only 2 unrelated runner timeouts remain.
* **Deleted** the 3 superseded split private review repos (`TensorFold-kearuga-fitq2`, `TandemLLM-kearuga-fitq2`, `REXL3-kearuga-fitq2`).
* Confirmed repository naming: retained `Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2` (matching `Qwen/Qwen4-35B-A3B`).

---

## [v0.1.0] - 2026-12-28

### 🎉 Unified Recipe Repo & Upstream PRs
* **Consolidated into `Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2`:** merged the three separate private engine recipe repos (`TensorFold-kearuga-fitq2`, `TandemLLM-kearuga-fitq2`, `REXL3-kearuga-fitq2`) into one repo with `README.md`, `INSIGHTS.md`, `CHANGELOG.md`, `summary.md`, `THIRD_PARTY_NOTICES.md`, `docs/`, `benchmarks/`, and sanitized `scripts/`.
* **Layout polish:** added `.gitattributes` (LF enforcement), `docs/troubleshooting.md`, per-domain QuantMark table, reproducibility-boundaries table, and license-boundary notices matching our earlier DGX Spark recipe repositories.
* **TandemEngine [`#195`](https://github.com/TandemLLM/TandemEngine/pull/195) (`7a0cea9`):** fixed all 7 `cpu suite` failures — reverted `engine/methods/serving/build.py` (restoring `GOLDEN_V2` and 4 unrelated adapter hashes), updated `GOLDEN_FP4` only for the 3 Qwen4-family adapters, indexed `docs/qwen4-kearuga-fitq2.md` in `docs/README.md`, added `sys.path` + `scriptmode.run(globals())` to both FITQ decode test files, and cleared `image_cache` before step 3 in `test_memory_reclaim_bugs.py::test_bug2`.
* **TensorFold [`#12327`](https://github.com/ashhart/TensorFold/pull/12327) (`a88dee86`):** brought `build.zig` (600), `engine.zig` (599), `metal_gpu.zig` (599), and `metal_gpu_fast.zig` (463) within the 600-line limit (`pr_check.py` 0 errors, 3 inherited warnings).
* **TensorFold [`#12324`](https://github.com/ashhart/TensorFold/pull/12324) (`386bc96d5`):** opened standalone parallel shard SHA-256 verification PR.
* **REXL3 [`#272`](https://github.com/REXL3/REXL3/issues/272), [`#273`](https://github.com/REXL3/REXL3/pull/273), [`#274`](https://github.com/REXL3/REXL3/pull/274):** split bridge tools and recipe doc into separate PRs with a linked issue (>400 lines).

### 🌐 Public Release & QuantMark Submission
* **Hugging Face flipped PUBLIC:** `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` @ `3040b071f8427bf843dc57010d3c8cbe4c60336b` (43 files, 63.84 GiB, unauthenticated API HTTP 200). Earlier private commits: `584553c7` (initial upload), `bf1b7d34` (after verification fixes: macro-KL label, total bpw 9.65, effective bpw 6.0838, `pipeline_tag: image-text-to-text`, credits/licenses).
* **QuantMark PR opened:** [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) (`635e3fa` on `86f2382`): adds `submissions/qwen4/kearuga/qwen4-kearuga-fitq2-5.70bpw.json` + `PUBLIC_THIRD_PARTY_FITQ_REPOS` allowlist entry. Local `validate --check-hf` & leaderboard preview PASS; remote CI awaiting maintainer workflow approval (`action_required`).

---

## [2026-12-27] - Conversion, Evaluation, Heal Negatives & GB10 Baseline

### 📦 Model Conversion & Official Scoring
* Converted `Qwen/Qwen4-35B-A3B` (`c93e56b8…`) with FITQ 2.0.2 (`d39814ec…`) to `final_bpw` **5.70** (20 shards, 33,164 tensors, `weights_sha256` `d8685f46…`, `fitq verify` PASS) in 5.35 h on one DGX Spark GB10.
* QuantMark `fast_core` (70 rows, 72,743 scored tokens, `topk_api_k20` lower bound): **top-1 93.887%**, **`macro_all_kl` 0.017444**, **fidelity 98.27%** — best FITQ/FITQ 2.0 arm (+1.43 pt over prior best FITQ).
* Full-vocab `fitq.eval` harness (same 70 rows, BF16 compute): `kl_mean` 0.024028, domain-macro 0.025181, row-macro 0.028562, top-1 94.18%, top-5 99.82%, `kl_p99` 0.31589.
* Deleted two obsolete private FITQ 1.0 HF repos (`kxl3-qwen4-v10-fitq`, `Qwen4-35B-A3B-ThinkingCap-Kearuga-FITQ`) after archiving their metadata to clear the 100 GB private quota.

### 🚫 Scale Healing Negative Results (Reverted Byte-Exact)
* **Heal pass 1** (`lr=6e-4`, `batch=4`, 256/42 rows; fixed `RC=137` cgroup OOM via `--weight-mode resident --ckpt-every 1 --micro-bs 1 --eval-bs 2 --logit-chunk 256`): official top-1 `93.887% → 93.762%` (−0.125 pt) → **reverted**.
* **Heal pass 2** (`lr=1.5e-4`, `batch=8`, 512/84 rows, 40 steps): full-vocab KL mean −2.09% / macro −4.19%, yet official top-1 `93.887% → 93.797%` (−0.090 pt) → **reverted**.

### ⚡ TensorFold 1.4.10 GB10 Boot & Baseline
* Resolved first-boot `FileNotFound` by installing the pinned `qwen4-ultra` tokenizer assets (`acfb8b5f…83262e`).
* Second boot reached `HEALTH_OK` in **2,431.0 s** (serial shard SHA-256 over FUSE); smoke returned `"OK"`.
* `tensorfold bench` (seed `20261220`, greedy, 128 tokens, thinking off, `--no-drafts`): `tg128` **32.097 tok/s** (TTFT 525.5 ms, ITL p50 30.47 ms); c=1 agg 28.95 tok/s; **c=4 agg 69.70 tok/s** (4/4 ok).
