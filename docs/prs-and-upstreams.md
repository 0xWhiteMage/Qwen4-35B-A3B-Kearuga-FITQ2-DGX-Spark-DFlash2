# Upstream PRs, issues, and branches

All submissions for `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` (`3040b071f8427bf843dc57010d3c8cbe4c60336b`):

| Track | Repository | Ref | Head branch / commit | Status (2026-12-28) |
|---|---|---|---|---|
| **QuantMark** | `kindlingai/quantmark` | [PR #49](https://github.com/kindlingai/quantmark/pull/49) | `0xWhiteMage:add-qwen4-kearuga-fitq2-submission` (`635e3fa`) | OPEN — local `validate --check-hf` & leaderboard preview PASS; remote CI awaiting maintainer approval |
| **TensorFold** | `ashhart/TensorFold` | [PR #12324](https://github.com/ashhart/TensorFold/pull/12324) | `0xWhiteMage:perf/fitq2-parallel-shard-verify` (`386bc96d5`) | OPEN — parallel shard SHA-256 verify; `pr_check` 0 errors, `test-fitq*-host` 238/246 pass (8 skip) |
| **TensorFold** | `ashhart/TensorFold` | [PR #12327](https://github.com/ashhart/TensorFold/pull/12327) | `0xWhiteMage:kearuga-qwen4-fitq2` (`a88dee86`) | DRAFT — Qwen4 FITQ 2.0 integration; all 600-line & lean checks clean (`pr_check` 0 errors, 3 inherited warnings); held pending `#11417` A8 policy & coordination with `cantkow` |
| **TensorFold** | `ashhart/TensorFold` | [#11417 comment](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433) | — | POSTED — coordination on `#11417` A8 exactness & cantkow slices |
| **TandemEngine** | `TandemLLM/TandemEngine` | [PR #195](https://github.com/TandemLLM/TandemEngine/pull/195) | `0xWhiteMage/TandemLLM-kearuga:kearuga-qwen4-fitq2` (`7a0cea9`) | OPEN — all 7 prior `cpu suite` failures fixed & pushed; CI re-running; `gate` needs GPU report or `gate-maintainer`; owner CLA needed |
| **REXL3** | `REXL3/REXL3` | [Issue #272](https://github.com/REXL3/REXL3/issues/272) | — | OPEN — linked issue (>400 lines) for `#273` and `#274` |
| **REXL3** | `REXL3/REXL3` | [PR #273](https://github.com/REXL3/REXL3/pull/273) | `0xWhiteMage:engine/fitq-exl3-bridge` (`4e87f1c`) | OPEN — FITQ 1.0/2.0 → EXL3 streaming converter; `license/cla` pending owner click |
| **REXL3** | `REXL3/REXL3` | [PR #274](https://github.com/REXL3/REXL3/pull/274) | `0xWhiteMage:engine/fitq2-qwen4-recipe-doc` (`18aada8`) | OPEN — recipe doc; CI passing, `license/cla` pending owner click |

## Related upstream items (do not duplicate)

- **TensorFold `#12043`** (merged 2026-12-28, `abliter8-ai`): allows DFlash2 `--drafter` startup against FITQ targets. Not in `#12327`'s merge base; absorb on rebase and re-benchmark.
- **TensorFold `#12149`** (merged, `joshuaswarren`): vectorized FITQ2 tile decode & FP64 FWHT.
- **TensorFold `#12223` / `#12263`** (open, `bond-ki-tools` / `amir-ag`): `source_files`-less FITQ 2.0 `config.json` check (our 2.0.2 pack carries `source_files`).
- **TensorFold `#12276`** (open, `tacosta`): bounded pinned PLE staging across prefill chunks.
- **REXL3 `#216`** (open): Cyber-Frost-35B (`qwen4_moe`) on one GB10 context.

## Superseded private review repos

The three earlier split private review copies mirror the public fork branches above and contain no unique recipes after consolidation into this repository:
- `0xWhiteMage/TensorFold-kearuga-fitq2` (mirrors `kearuga-qwen4-fitq2` + `perf/fitq2-parallel-shard-verify`)
- `0xWhiteMage/TandemLLM-kearuga-fitq2` (mirrors `0xWhiteMage/TandemLLM-kearuga:kearuga-qwen4-fitq2`)
- `0xWhiteMage/REXL3-kearuga-fitq2` (mirrors `kearuga-qwen4-fitq2` + `engine/fitq-exl3-bridge` + `engine/fitq2-qwen4-recipe-doc`)

None of the upstream PRs point at them (verified via `gh pr view` on `#12324`, `#12327`, `#195`, `#273`, `#274`). Deletion via `gh repo delete` requires the `delete_repo` OAuth scope (`gh auth refresh -h github.com -s delete_repo`).
