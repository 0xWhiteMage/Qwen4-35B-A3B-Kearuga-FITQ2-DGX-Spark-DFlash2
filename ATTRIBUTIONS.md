# Credits and licenses

This repository holds documentation, charts, benchmark receipts, and reusable workflow scripts for **Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw** (`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`), a quantized release of **Qwen/Qwen4-35B-A3B** (`c93e56b88723044caa5fb44d752795e41f7a0cc8`). It is not a fine-tune, abliteration, or other weight derivative. No upstream endorsement is implied.

## Model, format, benchmark, and drafters

- **Alibaba Cloud / Qwen Team:** original `Qwen/Qwen4-35B-A3B` model, architecture, tokenizer, and Apache-2.0 LICENSE.
- **Morrowmake:** FITQ (Fewest-Instruction Trellis Quantization) format, converter, verifier, default calibration corpus, and evaluation tooling — <https://github.com/Morrowmake/fitq> (v2.0.2, commit `d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`). Tooling is Apache-2.0; the FITQ 2.0 format specification is CC BY 4.0. The bundled calibration corpus includes permissively licensed third-party data (see `fitq/text/NOTICE.md` in the FITQ repository).
- **Kindling AI:** QuantMark benchmark, public Qwen4 teacher packs (`kindlingai/quantmark-teacher-packs`), `fast_core` split, and live leaderboard — <https://github.com/kindlingai/quantmark> (Apache-2.0).
- **RadixArk:** `RadixArk/Qwen4-35B-A3B-DFlash2` speculative drafter (`162f0a55c9d0`, Apache-2.0, based on `Qwen/Qwen4-35B-A3B`) — primary balanced/code drafter.
- **Inco AI (`incoai`) & z-lab / Z Lab:** `incoai/Qwen4-35B-A3B-DFlash2` speculative drafter (`c57d1bbcaafd`, Apache-2.0, based on `RadixArk/Qwen4-35B-A3B-DFlash2`) and original DFlash architecture/research.
- **0xWhiteMage / Kearuga:** quantized release, QuantMark evaluation, DGX Spark DFlash2 tuning sweep, and unified serving recipes.

## Serving engines and contributors (separately distributed — not vendored here)

- **Ash (`ashhart`) and TensorFold contributors:** TensorFold — <https://github.com/ashhart/TensorFold> (Apache-2.0), plus review.
  - **`cantkow`:** FITQ 2.0 stack, `TF_QWEN4_PLE_POPULATE=1` for exact-BF16 PLE tables, split per-expert BF16 MTP layer-0 weights, and Metal 3.2 FITQ 2.0 kernels.
  - **`abliter8-ai`:** DFlash2-on-FITQ startup fix.
  - **`joshuaswarren`:** vectorized FITQ 2.0 tile decode & FP64 FWHT.
  - **`amir-ag`:** original config verification when FITQ 2.0 lacks a `source_files` pin.
  - **`nvmmonkey`:** keyed CUDA graph OOM eviction/retry.
- **`0xBakeer` and TandemLLM / TandemEngine contributors:** TandemEngine — <https://github.com/TandemLLM/TandemEngine> (AGPL-3.0), plus Spark boot review.
- **`am423` and REXL3 contributors:** REXL3 — <https://github.com/REXL3/REXL3> (AGPL-3.0), plus review.
- **NVIDIA, PyTorch, Triton, Zig, and Rust/Cargo contributors:** hardware and toolchain used for conversion, evaluation, and builds.

## License boundary

- This recipe repository's docs, scripts, charts, and JSON receipts are released under **Apache-2.0** (`LICENSE`).
- Engine source modifications live exclusively in the respective `0xWhiteMage` forks under each engine's own license (TensorFold: Apache-2.0; TandemEngine: AGPL-3.0; REXL3: AGPL-3.0).

## Citation

```bibtex
@misc{kearuga_qwen4_fitq2_2026,
  title = {Kearuga: Qwen4-35B-A3B FITQ 2.0 5.70bpw Release},
  author = {{0xWhiteMage}},
  year = {2026},
  url = {https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw}
}

@software{morrowmake_fitq_2026,
  title = {FITQ: Fewest-Instruction Trellis Quantization},
  author = {{Morrowmake}},
  year = {2026},
  url = {https://github.com/Morrowmake/fitq}
}
```
