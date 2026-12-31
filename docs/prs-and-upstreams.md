# Upstream PRs, issues, and branches

All submissions for `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` (current public revision `5a176f10fa0fec3be70a9566789ceb372b9ba26f`):

| Track | Repository | Ref | Head branch / commit | Status (2026-12-30) |
|---|---|---|---|---|
| **QuantMark** | `kindlingai/quantmark` | [PR #49](https://github.com/kindlingai/quantmark/pull/49) | `0xWhiteMage:add-qwen4-kearuga-fitq2-submission` (`635e3fa`) | **MERGED** (`2026-12-28T11:41:55Z`, merge `ac033bba`, rebuilt `dd1f894`) — live at [kindlingai.github.io/quantmark/models/qwen4/](https://kindlingai.github.io/quantmark/models/qwen4/), **#15 / 164** ranked Qwen4 arms (#1 FITQ/FITQ 2.0 by 22 positions, beats Official FP8 #18) |
| **TensorFold** | `ashhart/TensorFold` | [PR #12324](https://github.com/ashhart/TensorFold/pull/12324) | `0xWhiteMage:perf/fitq2-parallel-shard-verify` (`5553ad7b3`) | **MERGED** (`2026-12-29T00:36:10Z`, merge commit `406f7822`) — parallel shard verification |
| **TensorFold** | `ashhart/TensorFold` | [PR #12413](https://github.com/ashhart/TensorFold/pull/12413) | `0xWhiteMage:perf/qwen4-dflash2-lone-prices-multislot` (`9221b2c02`) | **MERGED** (`2026-12-28T22:50:19Z`, merge commit `2e93b258`) — lone-stream `TF_QWEN4_DFLASH_PRICES_MS` at `--parallel > 1` |
| **TensorFold** | `ashhart/TensorFold` | [PR #12414](https://github.com/ashhart/TensorFold/pull/12414) | `0xWhiteMage:perf/qwen4-dflash2-cublaslt` (`403efb4fc`) | **CLOSED / WITHDRAWN** (`2026-12-30T10:10:52Z`) — upstream's exactness review required a pinned byte-equal cuBLASLt reduction plus kernel-contract/device byte-equality evidence. cuBLASLt's tensor-core reduction order cannot honestly be pinned byte-equal to the staged row-dot kernel across shapes/library versions, so the switch is not upstream-mergeable. The GB10 receipt proved only served committed-token parity on the reviewed predecessor head (all committed-token hashes and cached counts equal, long greedy draft speedup `1.669×`); it did **not** prove byte equality of draft-projection logits. The implementation remains downstream-only in the Kearuga serving branch |
| **TensorFold** | `ashhart/TensorFold` | [PR #12418](https://github.com/ashhart/TensorFold/pull/12418) | `0xWhiteMage:perf/qwen4-dflash2-pruned-head` (`9b4da9ef1`) | **MERGED** (`2026-12-29T23:01:52Z`, merge commit `832ddf6f`) — opt-in pruned BF16 draft head (`TF_QWEN4_DFLASH_VOCAB`, numeric row cap; `98592` stock incl. special tokens); GB10 CUDA parity receipt passed for unset/zero/prefix/stock-width arms |
| **TensorFold** | `ashhart/TensorFold` | [PR #12327](https://github.com/ashhart/TensorFold/pull/12327) | `0xWhiteMage:kearuga-qwen4-fitq2` (`a88dee86a`) | DRAFT — Qwen4 FITQ 2.0 integration; coordination note posted for `#12362`/`#12364`/`#12365` & `#12413`; held pending `#11417` A8 ruling |
| **TensorFold** | `ashhart/TensorFold` | [#11417 comment](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433) | — | POSTED — `cantkow` split `#12362`, `#12364` (merged), and `#12365` (Metal 3.2) |
| **TandemEngine** | `TandemLLM/TandemEngine` | [PR #195](https://github.com/TandemLLM/TandemEngine/pull/195) | `TandemLLM/TandemEngine:main` (`7d4108c49`) | **MERGED** (`2026-12-28T19:04:58Z`) — upstream `main` now serves FITQ 1.0/2.0 directly; GPU gate on this 5.70 bpw pack pending |
| **REXL3** | `REXL3/REXL3` | [Issue #272](https://github.com/REXL3/REXL3/issues/272) | — | **CLOSED** (`2026-12-28`, out of scope — REXL3 stays EXL3-only) |
| **REXL3** | `REXL3/REXL3` | [PR #273](https://github.com/REXL3/REXL3/pull/273) | `0xWhiteMage:engine/fitq-exl3-bridge` (`67b29c290`) | **CLOSED** (`2026-12-28`, maintained fork-only) |
| **REXL3** | `REXL3/REXL3` | [PR #274](https://github.com/REXL3/REXL3/pull/274) | `0xWhiteMage:engine/fitq2-qwen4-recipe-doc` (`18aada84d`) | **CLOSED** (`2026-12-28`, maintained fork-only) |

## Integrated TensorFold serving branch

`0xWhiteMage/TensorFold:serve/kearuga-qwen4-fitq2-dflash2` is at **`746bbf692fda40b11292cd95cfa5601094cdb7e1`** — fast-forwarded 31 Dec 2026 to the adoption-validated integration branch `9db0059ba2` (upstream `main` merged at `ad41792ab1` + the wide-prefill projection-shape fix + the FITQ test-rot fix) plus the device-validated fq10 oracle harness fix (test-harness-only — serving binary behavior identical; device proof: fitq-contract 85/85 kernels pass gates 1-4, 22/22 controls red as planted, pod evidence in `evidence/ttft-prefill-20261231/fitq-contract-fixed.log`). The pre-integration pin `a17aaab15` is preserved as branch `serve/kearuga-qwen4-fitq2-preintegration-rollback`.

It combines:

1. upstream `ashhart/TensorFold` `main` `b4761efc` (including merged `#12324` and `#12413`),
2. draft `#12327` Qwen4 FITQ 2.0 support, and
3. the downstream-only `#12414` cuBLASLt implementation as an explicit opt-in and `#12418`-style pruned-head behavior (upstream has since merged `#12418`),
4. the CUDA GDN M1 header double-inclusion fix, and
5. the opt-in FP8 DFlash2 prototype (`TF_QWEN4_DFLASH_FP8`, default off), including quantized pruned-head support.

Post-rebase host verification on Zig 0.17.0:

- focused DFlash2/environment suites: **54/54 steps, 98/98 tests**
- `check-native-cuda-host`: **20/20 steps**
- full `test-qwen4-host`: **61/61 steps, 759/759 tests**

The FP8-pruned follow-up prototype (`a17aaab15`, also pushed as
`prototype/qwen4-dflash2-fp8-pruned`) was validated on GB10 and fast-forwarded
into the serving branch. Host verification is 32/32 steps and 92/92 focused
tests plus 20/20 CUDA host check steps. It remains prototype measurement work,
not an upstream PR. Fresh GB10 lever measurements are archived in
[`../evidence/tensorfold-lever-abba-20261229/`](../evidence/tensorfold-lever-abba-20261229/).

## Related upstream items

The original GB10 sweep (`1272373b1b`) already included these upstream fixes; current upstream `main` carries them too:

- **TensorFold `#12043`** (merged 2026-12-28, `abliter8-ai`): allows DFlash2 `--drafter` startup against FITQ targets — verified live on GB10 (`RadixArk` & `incoai`, 36/36 exact).
- **TensorFold `#12362`** (merged 2026-12-28, `cantkow`): `TF_QWEN4_PLE_POPULATE=1` for exact-BF16 PLE tables — verified live (`40.96 GB` prefaulted in 230–385 ms).
- **TensorFold `#12149`** (merged 2026-12-27, `joshuaswarren`): vectorized FITQ2 tile decode & FP64 FWHT.
- **TensorFold `#12263`** (merged 2026-12-28, `amir-ag`): verify original config when FITQ 2.0 lacks a `source_files` pin.
- **TensorFold `#12200`** (merged 2026-12-28, `nvmmonkey`): keyed CUDA graph OOM retry.
- **REXL3 `#216`** (open): Cyber-Frost-35B (`qwen4_moe`) on one GB10 context.

## DFlash2 optimization implementations

The monolithic [`../patches/wave3-dflash2-cublaslt-pruned.patch`](../patches/wave3-dflash2-cublaslt-pruned.patch) is retained only as an archived record of the original 28 Dec measurement prototype. Do **not** apply it to the current serving branch; the branch already carries the final split implementations:

1. **`#12413` — merged upstream:** lone-stream `TF_QWEN4_DFLASH_PRICES_MS` applies at `--parallel > 1`.
2. **`#12414` — withdrawn upstream, downstream-only opt-in:** cached `cuBLASLt` BF16 DFlash2 projections behind `TF_QWEN4_DFLASH_CUBLAS=1`; the code default is `0`, but the Kearuga launcher explicitly opts in.
3. **`#12418` — merged upstream:** pruned BF16 draft head behind numeric `TF_QWEN4_DFLASH_VOCAB`; `0` disables pruning and `98592` selects the stock subset including special tokens. The launcher defaults to `98592` in most drafted modes. The additional FP8-quantized pruned head is local prototype work, not upstream `#12418`.

**cuBLASLt exactness boundary:** `TF_QWEN4_DFLASH_CUBLAS=1` can change draft-projection bits because cuBLASLt uses its own tensor-core tiling/reduction order rather than the staged row-dot kernel's lane-strided FP32/xor-tree order. Archived GB10 evidence compared final committed greedy tokens and found them equal; it did not prove byte equality of draft logits. Target verification still decides every emitted token, but this is precisely why the upstream PR was withdrawn under TensorFold's zero-lossy policy. Set `TENSORFOLD_OPTINS=0` or `TF_QWEN4_DFLASH_CUBLAS=0` for the staged row-dot baseline.

The old optional `TF_QWEN4_DFLASH_TIME=1` instrumentation existed only in the archived Wave 3 prototype and is **not** part of the final serving branch.
