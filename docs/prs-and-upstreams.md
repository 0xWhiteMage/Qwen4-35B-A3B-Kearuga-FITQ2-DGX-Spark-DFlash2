# Upstream PRs, issues, and branches

All submissions for `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` (`3040b071f8427bf843dc57010d3c8cbe4c60336b`):

| Track | Repository | Ref | Head branch / commit | Status (2026-12-28) |
|---|---|---|---|---|
| **QuantMark** | `kindlingai/quantmark` | [PR #49](https://github.com/kindlingai/quantmark/pull/49) | `0xWhiteMage:add-qwen4-kearuga-fitq2-submission` (`635e3fa`) | **MERGED** (`2026-12-28T11:41:55Z`, merge `ac033bba`, rebuilt `dd1f894`) — live at [kindlingai.github.io/quantmark/models/qwen4/](https://kindlingai.github.io/quantmark/models/qwen4/), **#15 / 164** ranked Qwen4 arms (#1 FITQ/FITQ 2.0 by 22 positions, beats Official FP8 #18) |
| **TensorFold** | `ashhart/TensorFold` | [PR #12324](https://github.com/ashhart/TensorFold/pull/12324) | `0xWhiteMage:perf/fitq2-parallel-shard-verify` (`5553ad7b3`) | OPEN — **`ashhart` marked `READY`** (queued for landing); `verify`/`fmt`/`pytest`/`fast-gate`/`evidence-index`/`changes` `SUCCESS`, `zig` (`No GPU`) `IN_PROGRESS` |
| **TensorFold** | `ashhart/TensorFold` | [PR #12413](https://github.com/ashhart/TensorFold/pull/12413) | `0xWhiteMage:perf/qwen4-dflash2-lone-prices-multislot` (`9221b2c02`) | OPEN — split `wave3` #1: lone-stream `TF_QWEN4_DFLASH_PRICES_MS` at `--parallel > 1`; `29/29` steps (`18/18` pass), `pr_check` 0 errors; `action_required` (awaiting maintainer CI approval) |
| **TensorFold** | `ashhart/TensorFold` | [PR #12414](https://github.com/ashhart/TensorFold/pull/12414) | `0xWhiteMage:perf/qwen4-dflash2-cublaslt` (`6b4b3683b`) | OPEN — split `wave3` #2: cached `cublasLt` BF16 projections (`TF_QWEN4_DFLASH_CUBLAS`); `test-environment-host` `134/134` + `test-qwen4-drafter-sync-host` `30/30`, `pr_check` 0 errors; `action_required` |
| **TensorFold** | `ashhart/TensorFold` | [PR #12418](https://github.com/ashhart/TensorFold/pull/12418) | `0xWhiteMage:perf/qwen4-dflash2-pruned-head` (`4c5f6d636`) | OPEN — split `wave3` #3: opt-in pruned BF16 draft head (`TF_QWEN4_DFLASH_VOCAB`, `98592` stock incl. special tokens); `35/35` steps (`48/48` pass), `pr_check` 0 errors, 0 new cross-family edges; `action_required` |
| **TensorFold** | `ashhart/TensorFold` | [PR #12327](https://github.com/ashhart/TensorFold/pull/12327) | `0xWhiteMage:kearuga-qwen4-fitq2` (`a88dee86a`) | DRAFT — Qwen4 FITQ 2.0 integration; coordination note posted for `#12362`/`#12364`/`#12365` & `#12413`; held pending `#11417` A8 ruling |
| **TensorFold** | `ashhart/TensorFold` | [#11417 comment](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433) | — | POSTED — `cantkow` split `#12362`, `#12364` (merged), and `#12365` (Metal 3.2) |
| **TandemEngine** | `TandemLLM/TandemEngine` | [PR #195](https://github.com/TandemLLM/TandemEngine/pull/195) | `0xWhiteMage/TandemLLM-kearuga:kearuga-qwen4-fitq2` (`9f40480da`) | OPEN — all 4 `0xBakeer` Spark boot review fixes pushed; **`cpu suite`, `cpu mla exact`, `cpu lfm2 stage` all `SUCCESS`**; `gate` awaits Spark GPU report |
| **REXL3** | `REXL3/REXL3` | [Issue #272](https://github.com/REXL3/REXL3/issues/272) | — | OPEN — linked issue with `[finding]` fields added per `am423` review |
| **REXL3** | `REXL3/REXL3` | [PR #273](https://github.com/REXL3/REXL3/pull/273) | `0xWhiteMage:engine/fitq-exl3-bridge` (`67b29c290`) | OPEN — **`10/10` CI checks `SUCCESS`** (incl. **`license/cla` signed**); awaiting maintainer review & merge |
| **REXL3** | `REXL3/REXL3` | [PR #274](https://github.com/REXL3/REXL3/pull/274) | `0xWhiteMage:engine/fitq2-qwen4-recipe-doc` (`18aada84d`) | OPEN — **`10/10` CI checks `SUCCESS`** (incl. **`license/cla` signed**); awaiting maintainer review & merge |

## Related upstream items (merged into our GB10 sweep `1272373b1b`)

- **TensorFold `#12043`** (merged 2026-12-28, `abliter8-ai`): allows DFlash2 `--drafter` startup against FITQ targets — verified live on GB10 (`RadixArk` & `incoai`, 36/36 exact).
- **TensorFold `#12362`** (merged 2026-12-28, `cantkow`): `TF_QWEN4_PLE_POPULATE=1` for exact-BF16 PLE tables — verified live (`40.96 GB` prefaulted in 230–385 ms).
- **TensorFold `#12149`** (merged 2026-12-27, `joshuaswarren`): vectorized FITQ2 tile decode & FP64 FWHT.
- **TensorFold `#12263`** (merged 2026-12-28, `amir-ag`): verify original config when FITQ 2.0 lacks a `source_files` pin.
- **TensorFold `#12200`** (merged 2026-12-28, `nvmmonkey`): keyed CUDA graph OOM retry.
- **REXL3 `#216`** (open): Cyber-Frost-35B (`qwen4_moe`) on one GB10 context.

## Optimization patch (split into upstream PRs `#12413`, `#12414`, `#12418`)

- [`../patches/wave3-dflash2-cublaslt-pruned.patch`](../patches/wave3-dflash2-cublaslt-pruned.patch) (combined patch retained for single-apply builds on `#12327`):
  1. `cuda_dflash2_kernels.zig`: cached `cublasLt` BF16 (`CUBLAS_COMPUTE_32F`) projection for `M>=2` (`TF_QWEN4_DFLASH_CUBLAS=0|1`, default `1`).
  2. `dflash2_ops.zig` / `dflash2_ops_batch.zig`: BF16 pruned draft head via existing `pruned_vocab.zig` (`TF_QWEN4_DFLASH_VOCAB=0|stock|98592|65536|32768`), remapping candidates back to full 248,320 IDs.
  3. `dflash2_prices.zig`: remove `d.entries.len != 1` guard so lone-stream `TF_QWEN4_DFLASH_PRICES_MS` applies on `--parallel > 1` (shared rounds remain untouched).
  4. Optional `TF_QWEN4_DFLASH_TIME=1` timing breakdown (`submit`, `topk+gpu`, `d2h`).

## Superseded private review repos (deleted)

All three earlier split private review repos have been deleted after consolidating into this repository:
- `0xWhiteMage/TensorFold-kearuga-fitq2` (deleted)
- `0xWhiteMage/TandemLLM-kearuga-fitq2` (deleted)
- `0xWhiteMage/REXL3-kearuga-fitq2` (deleted)
