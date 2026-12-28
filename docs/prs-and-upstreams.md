# Upstream PRs, issues, and branches

All submissions for `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` (`3040b071f8427bf843dc57010d3c8cbe4c60336b`):

| Track | Repository | Ref | Head branch / commit | Status (2026-12-28) |
|---|---|---|---|---|
| **QuantMark** | `kindlingai/quantmark` | [PR #49](https://github.com/kindlingai/quantmark/pull/49) | `0xWhiteMage:add-qwen4-kearuga-fitq2-submission` (`635e3fa`) | **MERGED** (`2026-12-28T11:41:55Z`, merge `ac033bba`, rebuilt `dd1f894`) — live at [kindlingai.github.io/quantmark/models/qwen4/](https://kindlingai.github.io/quantmark/models/qwen4/), **#15 / 164** ranked Qwen4 arms (#1 FITQ/FITQ 2.0 by 22 positions, beats Official FP8 #18) |
| **TensorFold** | `ashhart/TensorFold` | [PR #12324](https://github.com/ashhart/TensorFold/pull/12324) | `0xWhiteMage:perf/fitq2-parallel-shard-verify` (`386bc96d5`) | OPEN — parallel shard SHA-256 verify; measured **2,431 s → 32.7 s cold / 21.0 s warm** on GB10 |
| **TensorFold** | `ashhart/TensorFold` | [PR #12327](https://github.com/ashhart/TensorFold/pull/12327) | `0xWhiteMage:kearuga-qwen4-fitq2` (`a88dee86`) | DRAFT — Qwen4 FITQ 2.0 integration; all 600-line & lean checks clean (`pr_check` 0 errors, 3 inherited warnings); held pending `#11417` A8 policy & coordination with `cantkow` |
| **TensorFold** | `ashhart/TensorFold` | [#11417 comment](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433) | — | POSTED — coordination on `#11417` A8 exactness & cantkow slices |
| **TandemEngine** | `TandemLLM/TandemEngine` | [PR #195](https://github.com/TandemLLM/TandemEngine/pull/195) | `0xWhiteMage/TandemLLM-kearuga:kearuga-qwen4-fitq2` (`7a0cea9b`) | OPEN — CI run [`52250466730`](https://github.com/TandemLLM/TandemEngine/actions/runs/52250466730): **all 7 prior `cpu suite` failures PASS** (`449/451 ok`, 3,539 tests, `cpu mla exact` PASS); 2 unrelated runner timeouts (`test_remote_lifecycle.py` hung after `test_busy_and_replace ok` at 900 s; `test_lfm2_moe_stage.py` printed 11/11 `ok` before 2,700 s timeout); `gate` needs GPU report or `gate-maintainer`; owner CLA needed |
| **REXL3** | `REXL3/REXL3` | [Issue #272](https://github.com/REXL3/REXL3/issues/272) | — | OPEN — linked issue (>400 lines) for `#273` and `#274` |
| **REXL3** | `REXL3/REXL3` | [PR #273](https://github.com/REXL3/REXL3/pull/273) | `0xWhiteMage:engine/fitq-exl3-bridge` (`4e87f1c`) | OPEN — FITQ 1.0/2.0 → EXL3 streaming converter; 9/9 CI PASS; `license/cla` pending owner click |
| **REXL3** | `REXL3/REXL3` | [PR #274](https://github.com/REXL3/REXL3/pull/274) | `0xWhiteMage:engine/fitq2-qwen4-recipe-doc` (`18aada8`) | OPEN — recipe doc; 9/9 CI PASS; `license/cla` pending owner click |

## Related upstream items (merged into our GB10 sweep `1272373b1b`)

- **TensorFold `#12043`** (merged 2026-12-28, `abliter8-ai`): allows DFlash2 `--drafter` startup against FITQ targets — verified live on GB10 (`RadixArk` & `incoai`, 36/36 exact).
- **TensorFold `#12362`** (merged 2026-12-28): `TF_QWEN4_PLE_POPULATE=1` for exact-BF16 PLE tables — verified live (`40.96 GB` prefaulted in 230–385 ms).
- **TensorFold `#12149`** (merged 2026-12-27, `joshuaswarren`): vectorized FITQ2 tile decode & FP64 FWHT.
- **TensorFold `#12263`** (merged 2026-12-28, `amir-ag`): verify original config when FITQ 2.0 lacks a `source_files` pin.
- **TensorFold `#12200`** (merged 2026-12-28): keyed CUDA graph OOM retry.
- **REXL3 `#216`** (open): Cyber-Frost-35B (`qwen4_moe`) on one GB10 context.

## Local optimization patch (not yet submitted upstream)

- [`../patches/wave3-dflash2-cublaslt-pruned.patch`](../patches/wave3-dflash2-cublaslt-pruned.patch):
  1. `cuda_dflash2_kernels.zig`: cached `cublasLt` BF16 (`CUBLAS_COMPUTE_32F`) projection for `M>=2` (`TF_QWEN4_DFLASH_CUBLAS=0|1`, default `1`).
  2. `dflash2_ops.zig` / `dflash2_ops_batch.zig`: BF16 pruned draft head via existing `pruned_vocab.zig` (`TF_QWEN4_DFLASH_VOCAB=0|stock|98592|65536|32768`), remapping candidates back to full 248,320 IDs.
  3. `dflash2_prices.zig`: remove `d.entries.len != 1` guard so lone-stream `TF_QWEN4_DFLASH_PRICES_MS` applies on `--parallel > 1` (shared rounds remain untouched).
  4. Optional `TF_QWEN4_DFLASH_TIME=1` timing breakdown (`submit`, `topk+gpu`, `d2h`).

## Superseded private review repos (deleted)

All three earlier split private review repos have been deleted after consolidating into this repository:
- `0xWhiteMage/TensorFold-kearuga-fitq2` (deleted)
- `0xWhiteMage/TandemLLM-kearuga-fitq2` (deleted)
- `0xWhiteMage/REXL3-kearuga-fitq2` (deleted)
