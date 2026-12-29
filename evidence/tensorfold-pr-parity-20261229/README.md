# TensorFold PR CUDA parity receipts, 2026-12-29

This directory contains the exact-head CUDA receipts for upstream TensorFold
PRs #12414 and #12418, measured on a rented NVIDIA GB10 (aarch64, SM121) pod.

## Tested revisions

- #12414 `perf/qwen4-dflash2-cublaslt`: `297c7f787d2d53872707a912e3d3f502c3d7defc`
- #12418 `perf/qwen4-dflash2-pruned-head`: `0da1179a6d0e965d25f81df6b949364dd4346fb4`
- Harness: this repository at `95912718792fbda5090832cd8058a532e2030574` for the parity runs

`exact-binary-receipt.txt` records the git heads, binary sizes, and binary SHA-256
values read back on the pod after the runs.

## Model identity

The target checkpoint was `Qwen/Qwen4-35B-A3B-FP8` at revision
`96ea0a8503cae69ab63ba4710bce595e50d2998e`; shard hashes are in
`target-sha256-check.txt`. The drafter was `RadixArk/Qwen4-35B-A3B-Dflash2` at
`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`.

The served API alias in `environment.json` and server logs is `kearuga-fitq2`
because that harness default was not overridden. It is only the OpenAI API model
name; `pack_dir` and the target hash receipt identify the actual checkpoint.

## Layout

- `results/pr12414-cublas/`: `TF_QWEN4_DFLASH_CUBLAS=0` versus `=1`
- `results/pr12418-vocab/`: unset, zero, 32768-prefix, and 98592-stock vocab caps
- `bench-driver.log`: detached pod driver sequencing
- `setup-pr12418.log`: exact #12418 clone/build receipt
- `exact-binary-receipt.txt`: exact tested heads and binary hashes

The generated-token hashes are server-side hashes of committed token IDs, not
plaintext hashes. Full raw generated text was not needed for the equality
receipt and is not included.
