# Kearuga Qwen4-35B-A3B FITQ 2.0 — Release Summary

## Checkpoint

* **Hugging Face**: [`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw) (commit `3040b071f8427bf843dc57010d3c8cbe4c60336b`, 43 files)
* **Base model**: `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0)
* **Converter**: FITQ 2.0.2 (`d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`), `final_bpw` **5.70**, bundled 7-domain v5 calibration (781 rows / 2.10M active tokens)
* **Integrity**: 20 shards, 33,164 tensors, `weights_sha256` `d8685f460c097c10…`, `fitq verify` PASS
* **QuantMark `fast_core`** (70 rows, 72,743 tokens, live PR [`#49`](https://github.com/kindlingai/quantmark/pull/49) merged 28 Dec 2026):
  * **#15 / 164** ranked Qwen4 arms (**#1 FITQ / FITQ 2.0 arm by 22 places**, +1.43 pt over `#37`, ahead of Official FP8 `#18`)
  * Official `topk_api_k20`: top-1 **93.89%**, `macro_all_kl` **0.017444** (lower bound), fidelity **98.27%**
  * Full-vocab `fitq.eval`: `kl_mean` **0.024028**, domain-macro **0.025181**, top-1 **94.18%**, top-5 **99.82%**, `kl_p99` **0.31589**

---

## Footprint & Speed (one DGX Spark GB10 / `sm_121`)

* **Disk**: **63.82 GiB** (`68.5 GB` decimal; total-footprint bpw **9.65**)
* **GPU weights (TensorFold)**: **24.82 GiB** decoder (`eff_bpw` **6.08**, or **5.85** with `--embedding-residency host`) + 0.42 GiB vision + 0.41 GiB MTP = **25.64 GiB**
* **Host-mapped RAM**: **38.15 GiB** exact-BF16 PLE n-gram table
* **TensorFold `1.5.0` + DFlash2 speed** (greedy output verified exact vs drafting off):
  * Cold / warm start: **`32.7 s` / `21.0 s`** (down from `40.5 min` — **74–116× faster**)
  * Balanced (`MODE=balanced`, 4 slots, `98.6k` head): `tg128` **59.6**, code **111.6**, prose **72.5**, JSON **80.4**, code-thinking **74.8**, math-thinking **80.7** (**87.7** with `incoai`)
  * Concurrent: **C4 `107.2` / `119.6` code**, **C8 `149.3` / `165.1` code**, **C16 `187.9` DF2 / `202.0` plain**, **C32 `216.4 tok/s`**
  * Low-VRAM (`MODE=low-vram`, `65k` ctx, host embeddings): **59.5** `tg128`, **106.7** code, **119.2** C4 code (`eff_bpw` **5.85**)
  * Prior baseline (`1.4.10`, no drafting): `tg128` `32.1 tok/s`, C4 `69.7 tok/s`

---

## Upstream PRs

| Engine / Track | PR / Issue | Status |
|---|---|---|
| QuantMark | [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) | **Merged** — live **#15 / 164** Qwen4 |
| TensorFold (parallel verify) | [`ashhart/TensorFold#12324`](https://github.com/ashhart/TensorFold/pull/12324) | Open — **`READY`** |
| TensorFold (lone draft prices) | [`ashhart/TensorFold#12413`](https://github.com/ashhart/TensorFold/pull/12413) | Open — awaiting CI run |
| TensorFold (`cuBLASLt` BF16 DF2) | [`ashhart/TensorFold#12414`](https://github.com/ashhart/TensorFold/pull/12414) | Open — awaiting CI run |
| TensorFold (pruned BF16 head) | [`ashhart/TensorFold#12418`](https://github.com/ashhart/TensorFold/pull/12418) | Open — awaiting CI run |
| TensorFold (Qwen4 FITQ 2.0) | [`ashhart/TensorFold#12327`](https://github.com/ashhart/TensorFold/pull/12327) | Draft — pending `#11417` |
| TandemEngine (FITQ 1.0/2.0) | [`TandemLLM/TandemEngine#195`](https://github.com/TandemLLM/TandemEngine/pull/195) | Open — CPU CI 3/3 green |
| REXL3 (FITQ → EXL3 bridge) | [`#272`](https://github.com/REXL3/REXL3/issues/272) / [`#273`](https://github.com/REXL3/REXL3/pull/273) / [`#274`](https://github.com/REXL3/REXL3/pull/274) | Open — CI 10/10 green |
