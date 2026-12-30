# Kearuga Qwen4-35B-A3B FITQ 2.0 — Release Summary

## Checkpoint

* **Hugging Face**: [`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw) (47 files, 20 shards)
* **ModelScope**: [`WhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`](https://www.modelscope.cn/models/WhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw) (mirror, 47 files, SHA-256 verified)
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
* **TensorFold `1.5.0` + DFlash2 speed** (greedy output verified exact vs drafting off; **archived 28 Dec predecessor-branch measurements**):
  * Cold / warm start: **`32.7 s` / `21.0 s`** (down from `40.5 min` — **74–116× faster**)
  * Balanced (`MODE=balanced`, 4 slots, `98.6k` head): `tg128` **59.6**, code **111.6**, prose **72.5**, JSON **80.4**, code-thinking **74.8**, math-thinking **80.7** (**87.7** with `incoai`)
  * Concurrent: **C4 `107.2` / `119.6` code**, **C8 `149.3` / `165.1` code**, **C16 `187.9` DF2 / `202.0` plain**, **C32 `216.4 tok/s`**
  * Low-VRAM (`MODE=low-vram`, `65k` ctx, host embeddings): **59.5** `tg128`, **106.7** code, **119.2** C4 code (`eff_bpw` **5.85**)
  * Prior baseline (`1.4.10`, no drafting): `tg128` `32.1 tok/s`, C4 `69.7 tok/s`
* **Fresh 29 Dec focused serving-branch evidence** (`a17aaab15`, narrower than the full matrix): served-token exactness passed every ABBA boot; optional FP8-pruned DFlash2 head measured `code ×1.056`, `prose ×1.076`, `json ×1.052`, `copy ×1.040`, `C4 ×1.009` versus pruned-BF16 base. Suffix drafting was not adopted; width 2–8 CUDA graphing was assessed but not implemented. All arms used the downstream-only cuBLASLt draft-projection opt-in, whose internal bits are not byte-pinned to row-dot. Details: [`evidence/tensorfold-lever-abba-20261229/`](evidence/tensorfold-lever-abba-20261229/).
* **Known TensorFold caveat:** a general long/wide-prefill defect remains unfixed; even a fresh non-drafted 1,082-token prompt failed with `Qwen4ProjectionShape` in the GB10 probe.

---

## Serving forks & branches

| Engine | Repository & branch | Status |
|---|---|---|
| TensorFold | `0xWhiteMage/TensorFold:serve/kearuga-qwen4-fitq2-dflash2` (`a17aaab15`) | Rebased on upstream `main` `b4761efc`; carries open `#12414` plus `#12418`-style pruning and the FP8-pruned prototype; focused 29 Dec measurements archived |
| TandemEngine | `TandemLLM/TandemEngine:main` (`#195` merged) | Merged upstream · GPU gate pending |
| REXL3 | `0xWhiteMage/REXL3:engine/fitq-exl3-bridge` | Fork-only (`#273`/`#274` closed upstream) · GB10 serve pending |
