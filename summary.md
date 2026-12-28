# 🧙‍♂️ Kearuga Qwen4-35B-A3B FITQ 2.0: Release Summary

## 📌 Published Checkpoint

* **Repository**: [`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw) (**public**, commit `3040b071f8427bf843dc57010d3c8cbe4c60336b`, 43 files)
* **Base model**: `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0) — clean base, no fine-tune/abliteration
* **Converter**: FITQ 2.0.2 (`d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`), `final_bpw` **5.70**, bundled 7-domain v5 calibration (781 rows / 2.10M active tokens)
* **Integrity**: 20 shards, 33,164 tensors, `weights_sha256` `d8685f460c097c10…`, `fitq verify` PASS (pre-heal; heal v1 & v2 reverted)
* **Quality (QuantMark `fast_core`, 70 rows, 72,743 tokens)**:
  * Official `topk_api_k20`: top-1 **93.887%**, `macro_all_kl` **0.017444** (lower bound), fidelity **98.27%**
  * Full-vocab `fitq.eval`: `kl_mean` **0.024028**, domain-macro **0.025181**, top-1 **94.18%**, top-5 **99.82%**, `kl_p99` **0.31589**
  * **Live QuantMark (PR #49 MERGED `2026-12-28T11:41:55Z`, `ac033bba`)**: **#15 / 164** ranked Qwen4 arms (477 total arms), **#1 FITQ/FITQ 2.0 arm by 22 positions** (+1.43 pt over #37 `qwen4-fitq-launch80`), beats `qwen4-official-fp8` (#18, 93.81% @ 9.05 eff bpw)

---

## 🎛️ Hardware & Footprint Profile (DGX Spark GB10 / `sm_121`)

* **Disk**: **63.82 GiB** (`68,526,188,961` B; total-footprint bpw **9.6476**)
* **GPU (TensorFold native FITQ 2.0)**: **24.82 GiB** decoder (`eff_bpw` **6.0838**) + 0.42 GiB vision + 0.41 GiB MTP = **25.64 GiB**
* **Host-mapped RAM**: **38.15 GiB** exact-BF16 PLE n-gram table
* **Measured speed (TensorFold `1.5.0` CUDA + DFlash2 + `wave3` patch, 36/36 exact)**:
  * Cold / warm load: **`32.7 s` / `21.0 s`** (was `2,431.0 s` — **74–116× faster**)
  * `g5_v98k_rx_par4` (`RadixArk`, `98,592` draft head): `tg128` **59.6** (`60.3` par1; `61.8` @ `65k`), `code_off` **111.64**, `prose_off` **72.51**, `json_off` **80.42**, `code_on` **74.84**, `math_on` **80.67** (**87.68** `incoai`)
  * Concurrency: **C4 `107.2` / `119.6` code**, **C8 `149.3` / `165.8` code**, **C16 `187.9` DF2 / `202.0` plain**, **C32 `216.4 tok/s`**
  * `--embedding-residency host` (`65k`): **59.5** `tg128`, **106.7** `code_off`, **119.2** C4 (`eff_bpw` **6.084 → 5.852**)
  * Prior baseline (`1.4.10` plain, `--no-drafts`): `tg128` `32.1 tok/s`, C4 `69.7 tok/s`

---

## 🔗 Active Upstream PRs & Engine Matrix

| Engine / Track | PR / Issue | Commit | Status |
|---|---|---|---|
| QuantMark | [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) | `ac033bba` | **MERGED** (`2026-12-28T11:41:55Z`); live **#15 / 164** Qwen4 |
| TensorFold (parallel verify) | [`ashhart/TensorFold#12324`](https://github.com/ashhart/TensorFold/pull/12324) | `386bc96d5` | Open; GB10 verified **2,431 s → 32.7 s** cold / **21.0 s** warm |
| TensorFold (Qwen4 FITQ 2.0) | [`ashhart/TensorFold#12327`](https://github.com/ashhart/TensorFold/pull/12327) | `a88dee86` | Draft; 600-line & lean clean; held on `#11417` A8 policy & `cantkow` |
| TandemEngine (FITQ 1.0/2.0) | [`TandemLLM/TandemEngine#195`](https://github.com/TandemLLM/TandemEngine/pull/195) | `7a0cea9b` | Open; CI `52250466730`: all 7 prior `cpu suite` failures PASS (`449/451 ok`), 2 runner timeouts, CLA pending |
| REXL3 (FITQ → EXL3 bridge) | [`#272`](https://github.com/REXL3/REXL3/issues/272) / [`#273`](https://github.com/REXL3/REXL3/pull/273) / [`#274`](https://github.com/REXL3/REXL3/pull/274) | `4e87f1c` / `18aada8` | Open; CI green, CLA pending |
