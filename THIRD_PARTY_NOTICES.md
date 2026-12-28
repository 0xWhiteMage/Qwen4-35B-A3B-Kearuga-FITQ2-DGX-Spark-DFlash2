# Third-party scope and notices

This repository contains documentation, benchmark JSON receipts, and reusable workflow scripts authored for the **Qwen4-35B-A3B Kearuga FITQ 2.0** release. It contains **no model weights** and **no vendored engine source code**.

## Base model, format, and benchmark

- **Qwen / Alibaba Cloud:** `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`) is licensed under **Apache-2.0**. The unchanged license text is retained in [LICENSE](LICENSE).
- **Morrowmake (`fitq`):** FITQ 2.0 converter, verifier, evaluator, and bundled calibration corpus (<https://github.com/Morrowmake/fitq>, v2.0.2, `d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`). Tooling is **Apache-2.0**; the FITQ 2.0 format specification is **CC BY 4.0**. Permissively licensed third-party corpus sources are documented in `fitq/text/NOTICE.md` upstream.
- **Kindling AI (`quantmark`):** QuantMark benchmark, public teacher packs (`kindlingai/quantmark-teacher-packs`), `fast_core` split, and leaderboard (<https://github.com/kindlingai/quantmark>) are **Apache-2.0**.

## Separately distributed serving engines (not vendored here)

- **TensorFold** (`ashhart/TensorFold`, **Apache-2.0**): Kearuga's PRs (`#12324`, draft `#12327`) live on `0xWhiteMage/TensorFold`, remain Apache-2.0, and carry credits to `cantkow` (FITQ 2.0 stack `#11417`), `abliter8-ai` (`#12043` DFlash 2 on FITQ), and `joshuaswarren` (`#12149` vectorized decode/FWHT).
- **TandemEngine** (`TandemLLM/TandemEngine`, **AGPL-3.0**): Kearuga's PR (`#195`) lives on `0xWhiteMage/TandemLLM-kearuga` and stays **AGPL-3.0**. This repository's Apache-2.0 license does **not** relicense TandemEngine.
- **REXL3** (`REXL3/REXL3`, **AGPL-3.0**): Kearuga's PRs (`#273`, `#274`) live on `0xWhiteMage/REXL3` and stay **AGPL-3.0**. This repository's Apache-2.0 license does **not** relicense REXL3.

## Toolchain

NVIDIA CUDA, PyTorch, Triton, Zig, and Rust/Cargo binaries are not redistributed here and remain under their respective licenses. No upstream endorsement is implied.
