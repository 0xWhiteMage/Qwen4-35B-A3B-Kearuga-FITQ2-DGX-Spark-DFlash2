# Credits and licenses

This repository holds documentation, benchmark receipts, and reusable workflow scripts for **Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw** (`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`), a quantized clean-base release of **Qwen/Qwen4-35B-A3B** (`c93e56b88723044caa5fb44d752795e41f7a0cc8`). It is not a fine-tune, abliteration, or other weight derivative. No upstream endorsement is implied.

## Model, format, and benchmark

- **Alibaba Cloud / Qwen Team:** original `Qwen/Qwen4-35B-A3B` model, architecture, tokenizer, and Apache-2.0 LICENSE.
- **Morrowmake:** FITQ (Fewest-Instruction Trellis Quantization) format, converter, verifier, default calibration corpus, and evaluation tooling — <https://github.com/Morrowmake/fitq> (v2.0.2, commit `d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`). Tooling is Apache-2.0; the FITQ 2.0 format specification is CC BY 4.0. The bundled calibration corpus includes permissively licensed third-party data (see `fitq/text/NOTICE.md` in the FITQ repository).
- **Kindling AI:** QuantMark benchmark, public Qwen4 teacher packs (`kindlingai/quantmark-teacher-packs`), `fast_core` split, and leaderboard — <https://github.com/kindlingai/quantmark> (Apache-2.0).
- **0xWhiteMage / Kearuga:** this quantized release, evaluation runs, serving recipes, and upstream engine integration PRs.

## Serving engines (separately distributed software — not vendored here)

- **Ash (`ashhart`) and TensorFold contributors:** TensorFold — <https://github.com/ashhart/TensorFold> (Apache-2.0).
  - **cantkow:** FITQ 2.0 stack proposal (`#11417`) and core/Metal/CUDA FITQ 2.0 commits carried in the Kearuga Qwen4 integration draft (`#12327`).
  - **abliter8-ai:** DFlash2-on-FITQ startup fix (`#12043`, merged 2026-12-28).
  - **joshuaswarren:** vectorized FITQ 2.0 decode/FWHT (`#12149`).
- **TandemLLM / TandemEngine contributors:** TandemEngine — <https://github.com/TandemLLM/TandemEngine> (AGPL-3.0).
- **REXL3 contributors:** REXL3 — <https://github.com/REXL3/REXL3> (AGPL-3.0).
- **NVIDIA, PyTorch, Triton, and Zig contributors:** hardware and toolchain used for conversion, evaluation, and builds.

## License boundary

- This recipe repository's docs, scripts, and JSON receipts are released under **Apache-2.0** (`LICENSE`).
- Engine source modifications live exclusively in the respective forks and upstream pull requests under each engine's own license (TensorFold: Apache-2.0; TandemEngine: AGPL-3.0; REXL3: AGPL-3.0).

```bibtex
@software{morrowmake_fitq_2026,
  title = {FITQ: Fewest-Instruction Trellis Quantization},
  author = {{Morrowmake}},
  year = {2026},
  url = {https://github.com/Morrowmake/fitq}
}
```
