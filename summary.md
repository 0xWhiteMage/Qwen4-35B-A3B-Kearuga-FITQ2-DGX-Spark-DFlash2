# 🧙‍♂️ Kearuga Qwen4-35B-A3B FITQ 2.0: Release Summary

## 📌 Published Checkpoint

* **Repository**: [`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw) (**public**, commit `3040b071f8427bf843dc57010d3c8cbe4c60336b`, 43 files)
* **Base model**: `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0) — clean base, no fine-tune/abliteration
* **Converter**: FITQ 2.0.2 (`d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`), `final_bpw` **5.70**, bundled 7-domain v5 calibration (781 rows / 2.10M active tokens)
* **Integrity**: 20 shards, 33,164 tensors, `weights_sha256` `d8685f460c097c10…`, `fitq verify` PASS (pre-heal; heal v1 & v2 reverted)
* **Quality (QuantMark `fast_core`, 70 rows, 72,743 tokens)**:
  * Official `topk_api_k20`: top-1 **93.887%**, `macro_all_kl` **0.017444** (lower bound), fidelity **98.27%**
  * Full-vocab `fitq.eval`: `kl_mean` **0.024028**, domain-macro **0.025181**, top-1 **94.18%**, top-5 **99.82%**, `kl_p99` **0.31589**
  * Leaderboard snapshot 2026-12-27 13:57Z: **15th/162** incl. BF16 (14th quantized), **best FITQ/FITQ 2.0 arm** (+1.43 pt)

---

## 🎛️ Hardware & Footprint Profile (DGX Spark GB10 / `sm_121`)

* **Disk**: **63.82 GiB** (`68,526,188,961` B; total-footprint bpw **9.6476**)
* **GPU (TensorFold native FITQ 2.0)**: **24.82 GiB** decoder (`eff_bpw` **6.0838**) + 0.42 GiB vision + 0.41 GiB MTP = **25.64 GiB**
* **Host-mapped RAM**: **38.15 GiB** exact-BF16 PLE n-gram table
* **Measured speed (TensorFold 1.4.10 CUDA, plain decode, `--no-drafts`, `accepted=0/0`, default 8,192 context)**:
  * `tg128`: **32.097 tok/s** (TTFT 525.5 ms, ITL p50 30.47 ms / p95 35.59 ms)
  * Concurrency c=1: **28.95 tok/s** agg · **c=4: 69.70 tok/s** agg (4/4 ok)
  * Cold load: **2,431.0 s** (serial SHA-256 over FUSE; `#12324` + NVMe fixes)

---

## 🔗 Active Upstream PRs & Engine Matrix

| Engine / Track | PR / Issue | Commit | Status |
|---|---|---|---|
| QuantMark | [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) | `635e3fa` | Local `validate --check-hf` PASS; awaiting maintainer CI approval |
| TensorFold (parallel verify) | [`ashhart/TensorFold#12324`](https://github.com/ashhart/TensorFold/pull/12324) | `386bc96d5` | Open; `pr_check` 0 errors, host tests green |
| TensorFold (Qwen4 FITQ 2.0) | [`ashhart/TensorFold#12327`](https://github.com/ashhart/TensorFold/pull/12327) | `a88dee86` | Draft; 600-line & lean clean; held on `#11417` A8 policy & `cantkow` |
| TandemEngine (FITQ 1.0/2.0) | [`TandemLLM/TandemEngine#195`](https://github.com/TandemLLM/TandemEngine/pull/195) | `7a0cea9` | Open; all 7 prior `cpu suite` failures fixed; CI running; GPU gate & CLA pending |
| REXL3 (FITQ → EXL3 bridge) | [`#272`](https://github.com/REXL3/REXL3/issues/272) / [`#273`](https://github.com/REXL3/REXL3/pull/273) / [`#274`](https://github.com/REXL3/REXL3/pull/274) | `4e87f1c` / `18aada8` | Open; CI green, CLA pending |
