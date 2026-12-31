# Qwen4-35B-A3B FITQ 2.0 (5.70 bpw) — serving results & levers (updated 2026-12-29)

## Headline GB10 Progression (one NVIDIA DGX Spark GB10 / `sm_121`, 121 GiB)

All runs use **[`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** @ `3040b071…` (`weights_sha256` `d8685f46…`). **36/36** runs verified exact (`draft` vs `draft: false` SHA `078247baac60`; CLI `tg128` SHA `ea032b3e8ed6`). Raw receipts: [`../benchmarks/dflash2-sweep-20261228/`](../benchmarks/dflash2-sweep-20261228/).

> **Measurement status (2026-12-31):** the large table below is archived data from predecessor serving branch `eefe98f7a` and the monolithic Wave 3 prototype. The current serving branch `746bbf692fda40b11292cd95cfa5601094cdb7e1` (= adoption-validated `9db0059ba24447eecc9cefb561790bc8c8022895` + the harness-only fq10 oracle fix, serving behavior identical) is merged with upstream `main` `ad41792ab1` (30 Dec), carries the reviewed split implementations of `#12414`/`#12418`, adds FP8-pruned draft-head support, and carries the validated long/wide-prefill fix (adoption-validated 31 Dec, [`../evidence/tensorfold-lever-abba-20261229/adoption-validation/`](../evidence/tensorfold-lever-abba-20261229/)). Fresh focused lever measurements are in the next section; `TF_QWEN4_DFLASH_TIME` existed only in the prototype and is not in the final serving branch. The 29 Dec focused measurements below ran on pre-integration pin `a17aaab15`; FITQ kernels and dispatch are byte-identical in the adopted branch, so they transfer.

## Current serving-branch lever measurements (2026-12-29)

Fresh GB10 ABBA evidence is archived in
[`../evidence/tensorfold-lever-abba-20261229/`](../evidence/tensorfold-lever-abba-20261229/).
The final run used serving/prototype commit `a17aaab15`, order
`fp8 base fp8_suffix suffix suffix fp8_suffix base fp8`, and passed server-hash
exactness on every boot. Here exactness means final served greedy tokens matched;
it is not proof that draft-projection logits are byte-equal across projection
implementations. All arms used the downstream-only cuBLASLt opt-in and the
98,592-row pruned head; FP8 arms quantized that same pruned head rather than the
full vocabulary.

| arm | code_off tok/s | prose_off | json_off | copy_repeat_off | C4 aggregate | mean ratio vs base |
|---|---:|---:|---:|---:|---:|---|
| base | 107.54 | 68.47 | 78.27 | 225.37 | 111.31 | ×1.000 |
| fp8 (pruned head) | 113.55 | 73.66 | 82.33 | 234.32 | 112.32 | code ×1.056 · prose ×1.076 · json ×1.052 · copy ×1.040 · C4 ×1.009 |
| suffix | 106.09 | 69.20 | 78.72 | 215.98 | 112.55 | code ×0.987 · prose ×1.011 · json ×1.006 · copy ×0.958 · C4 ×1.011 |
| fp8+suffix | 111.12 | 73.79 | 83.11 | 223.69 | 113.59 | code ×1.033 · prose ×1.078 · json ×1.062 · copy ×0.993 · C4 ×1.021 |

Interpretation:

- **Lever 1 — FP8 DFlash2 head/layers:** the FP8-pruned head is a real serial
  speed lever in this evidence. It is available with `TF_QWEN4_DFLASH_FP8=1`,
  remains prototype-quality, and is **not** a launcher default. The first ABBA
  run had accidentally compared a full-vocabulary FP8 head against pruned BF16;
  use only the second run for the head-size-fair comparison.
- **Lever 2 — CUDA graph verify widths 2–8:** assessed but not implemented;
  TensorFold's existing CUDA graph is single-token-only and the DFlash2
  feature/tap rollback path makes multi-token graphing unsafe. See
  [`tensorfold-lever2-cuda-graph-assessment.md`](tensorfold-lever2-cuda-graph-assessment.md).
- **Lever 3 — indexed suffix/copy drafting:** `TF_INDEXED_SUFFIX=1` slightly
  helps acceptance/C4 but costs copy-heavy serial throughput and is inconsistent
  otherwise. It is not adopted. FP8+suffix may be worth an explicit experiment
  for prose/JSON/C4-heavy use, not a general default.
- **Important serving caveat:** fresh probes found a general long/wide-prefill
  defect in the integrated FITQ2 path. Even a fresh non-drafted 1,082-token
  prompt can fail with `Qwen4ProjectionShape`; this is independent of drafting
  and remains unfixed. See the evidence README for exact probes and limits.

| Stage | Config | Cold/Warm load | `tg128` | `code_off` | `prose_off` | `json_off` | `code_on` | `math_on` | C4 (`cli` / `code`) | C8 / C16 / C32 (`cli`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior baseline (`1.4.10`, FUSE) | `--no-drafts --parallel 1` | 2,431.0 s | 32.1 | — | — | — | — | — | 69.7 / — | — |
| `1.5.0` plain (`#12327` + `main` + `#12324`) | `--no-drafts --parallel 1` | 32.7 / 21.4 s | 48.8 | 48.86 | 48.95 | 48.84 | 48.15* | 48.22* | 47.6 / 48.3 | — |
| `1.5.0` + DFlash2 (`RadixArk`, unpriced) | `--drafter RadixArk --parallel 1` | 33.2 s | 49.6 | 77.71 | 51.52 | 63.50 | 54.45 | 61.60 | 47.7 / 68.8 | — |
| `+ TF_QWEN4_DFLASH_PRICES_MS` (scaled) | `--drafter RadixArk --parallel 1` | 33.2 s | 52.6 | 90.57 | 64.10 | 75.45 | 66.32 | 80.75 | 51.5 / 95.5 | — |
| `+ TF_QWEN4_DFLASH_PRICES_MS` (full7) | `--drafter RadixArk --parallel 1` | 33.2 s | 52.9 | 97.83 | 63.32 | 72.05 | 65.12 | 76.82 | 52.0 / 93.3 | — |
| `+ cublasLt BF16` + lone prices `par4` (`f3`) | `--drafter RadixArk --parallel 4` | 33.7 s | 55.7 | 101.82 | 66.04 | 74.65 | 67.61 | 83.07 | 107.1 / **119.8** | — |
| **`+ pruned 98,592 BF16 head` (`g5`)** | **`--drafter RadixArk --parallel 4`** | **33.6 s** | **59.6** | **111.64** | **72.51** | **80.42** | **74.84** | 80.67 | **107.2 / 119.6** | — |
| `+ pruned 98,592 BF16 head` (`g1`, `par1`) | `--drafter RadixArk --parallel 1` | 34.0 s | 60.3 | 108.10 | 72.20 | **83.32** | **74.94** | 86.24 | 57.6 / 100.8 | — |
| `+ pruned 98,592 BF16 head` (`g2`, `incoai`) | `--drafter incoai --parallel 1` | 34.0 s | 57.7 | 102.50 | 72.17 | 82.28 | 71.34 | **87.68** | 57.0 / 107.2 | — |
| `+ pruned 65,536 BF16 head` (`g3`, `par1`) | `--drafter RadixArk --parallel 1` | 33.8 s | **61.8** | 102.85 | 71.58 | 79.78 | 71.94 | 87.52 | 58.4 / 97.5 | — |
| `+ pruned 98,592` (`g7`, `par16`) | `--drafter RadixArk --parallel 16` | 45.5 s | 59.3 | 110.52 | **73.01** | 80.52 | — | — | 107.1 / 119.2 | **149.3 / 187.9** / — |
| Plain `--parallel 16` (`e5`) | `--no-drafts --parallel 16` | 34.3 s | 46.7 | 48.06 | 48.07 | 48.12 | — | — | 110.0 / **121.6** | **156.9 / 202.0** / — |
| DFlash2 `--parallel 32` (`e6`) | `--drafter RadixArk --parallel 32` | 39.4 s | 48.5 | 75.99 | 51.20 | 63.03 | — | — | — / — | 143.0 / 180.8 / **216.4** |
| **`--embedding-residency host` (`g8`)** | `--parallel 4 --context 65536` | 37.2 s | 59.5 | 106.72 | 69.34 | 79.26 | 73.58 | 81.01 | 107.0 / 119.2 | — |
| `--context 262144` (`e8`) | `--parallel 4 --context 262144` | 53.0 s | 47.8 | 77.39 | 51.36 | 63.41 | — | — | 106.1 / 115.0 | — |

*\*`code_on` / `math_on` for plain `1.5.0` from `b0_plain_base` (`c1_plain_cli` ran the 3 off-thinking workloads).*

## Measured DFlash2 Round-Cost Law & Breakdown (GB10, `sm_121`)

OLS fits over `decode_s / rounds` vs `avg_w = 1 + proposed / rounds` (plain `w=1` measured `20.46 ms`):

| DFlash2 configuration | OLS equation | Total overhead vs plain `w=1` | `DFLASH_TIME` (`submit / gpu / d2h`) |
|---|---|---:|---:|
| Stock `rowdot_tiles` (`248,320` vocab, `n=30`, `R²=0.9907`) | `35.16 + 2.01·(w−1)` ms | `14.70 ms` | — |
| **`cublasLt` BF16** (`248,320` vocab, `g0`) | `34.15 + 1.85·(w−1)` ms | `13.69 ms` | `0.00 / 7.79 / 0.01 ms` |
| **`cublasLt` BF16 + pruned `98,592`** (`g5/g1/g2/g7/g8`, `n=23`) | `31.15 + 1.86·(w−1)` ms | **`10.69 ms`** | `0.00 / 5.02 / 0.01 ms` |
| `cublasLt` BF16 + pruned `65,536` (`g3`) | — | — | `0.00 / 4.39 / 0.01 ms` |
| `cublasLt` BF16 + pruned `32,768` (`g4`) | — | — | `0.00 / 3.76 / 0.01 ms` |

- **Archived measurement / current launcher default `TF_QWEN4_DFLASH_PRICES_MS` (opt-ins enabled):** `20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69` — re-fit after rebenchmarking.
- **Full-head/full-BF16 ablation `TF_QWEN4_DFLASH_PRICES_MS`:** `20.46,22.47,24.49,26.50,28.51,30.52,32.54,34.55,14.70` — multi-slot use is now supported upstream by merged `#12413`.
- **Standalone cold-DRAM GB10 micro-bench (`M=8`, L2 flushed):**
  - `cublasLt` BF16: `lm_head` (`248,320×2048`) **4.405 ms** (230.9 GB/s) + 5 DFlash2 layers **2.754 ms** = **7.159 ms total** (216.9 GB/s eff).
  - `cublasLt` FP8 E4M3 `lm_head` (`248,320×2048`): **2.293 ms** (221.9 GB/s) — potential future −0.8 ms over BF16 `98,592` (`1.75 ms`), not wired (requires BF16→FP8 cast kernel).
  - `tf_ink2_df2_topk16`: **0.203 ms** (`248k`) → **0.095 ms** (`98.6k`) → **0.072 ms** (`65.5k`) → **0.048 ms** (`32.8k`).
- **Plain `w=1` per-part CUDA profile (`TF_QWEN4_PROFILE=1`, `21.70 ms` GPU / `2.92 ms` host):**
  - `gdn` 5.34 ms (24.6%) · `head` BF16 4.39 ms (20.2%) · `hc_attention + hc_mlp` 4.22 ms (19.4%) · `experts` (`fq5/fq6`) 3.72 ms (17.1%) · `qsa` 1.86 ms (8.6%) · `shared_expert` 1.40 ms (6.5%) · `router` 0.48 ms (2.2%) · `ple` 0.18 ms (0.8%) · `draw/readout/embed` 0.11 ms (0.5%).
- **Why `10.69 − 5.02 = 5.67 ms` remains:** target verify (`w=2..8`) bypasses `cuda_decode_graph` M=1 fast path and pays extra fixed overhead compared to graphed `w=1`.

## Verdict on Every Tested Lever

| Lever | Result | Keep / Skip |
|---|---|---|
| **Parallel shard SHA-256 (`#12324`) + local overlay** | Boot `2,431.0 s → 32.7 s` cold / `21.0 s` warm (**74–116× faster**) | **KEEP (default)** |
| **DFlash2 `--drafter` (`#12043`, `RadixArk` vs `incoai`)** | `RadixArk` wins `code_off` (`111.6` vs `102.5`), `code_on` (`74.9` vs `71.3`), `json_off` (`83.3` vs `82.3`), `tg128` (`60.3` vs `57.7`); `incoai` wins `math_on` (`87.7` vs `86.2`) | **KEEP (`RadixArk` default, `incoai` alt)** |
| **`TF_QWEN4_DFLASH_PRICES_MS` (measured OLS)** | Unpriced defaults draft only `1.5–2.6` of `7` tokens/round; measured prices jump `code_off` **+26%**, `math_on` **+34%**, `prose_off` **+24%** | **KEEP** |
| **Archived Wave 3 prototype** (`cublasLt` BF16 + pruned `98,592` BF16 head + lone prices for `parallel>1`) | `DFLASH_TIME` `~9.5 ms → 7.79 ms → 5.02 ms`; `code_off` `98.3 → 102.0 → 111.64 tok/s`, `tg128` `52.7 → 55.2 → 60.3 tok/s`; `100%` final-token exact in those runs | **Superseded by `#12413` merged + downstream-only `#12414` and merged `#12418` opt-ins in serving branch `a17aaab15`; fresh focused measurements above** |
| **`TF_QWEN4_PLE_POPULATE=1` (`#12362`, exact-BF16)** | Prefaults **40.96 GB** in **230–385 ms** (par1/4); eliminates cold page faults (auto-skips safely at `par32` when room < table) | **KEEP** |
| **`TF_QWEN4_FAST_PROJ`** | Auto-on (`1`) = **48.9** vs `0` = **38.2 tok/s** (**+28.0%**) | **KEEP (default)** |
| **`TF_QWEN4_AGG_PREFILL=1`** | C16 `187.11` vs `185.93` (+0.6%), TTFT p50 `881.5` vs `887.7 ms` | **KEEP (with `parallel>1`)** |
| **`--embedding-residency host`** | Works on FITQ 2.0 (`g8` / `e7`); `59.5 tok/s` `tg128`, `106.7` `code_off`, `119.2` C4 — frees **0.947 GiB GPU VRAM** (`eff_bpw` **6.084 → 5.852**) | **KEEP (optional VRAM/bpw lever)** |
| **`--context 65536` / `262144`** | Both boot & serve cleanly (`37.2 s` / `53.0 s` load, C4 `107.0` / `106.1 tok/s`) | **KEEP (explicit flag)** |
| **`TF_QWEN4_DFLASH_VOCAB=65536` / `32768`** | `65k` wins `tg128` (`61.8`) & `math_on` (`87.5`) but loses `code_off` (`102.9` vs `111.6`); `32k` loses acceptance across all domains | **`98,592` default; `65,536` optional** |
| **`TF_QWEN4_FUSED_ARGMAX=1`** | **47.48 vs 48.86 tok/s (−2.8% SLOWER)** on CUDA GB10 FITQ 2.0 | **SKIP (`0`)** |
| **`TF_QWEN4_DFLASH_SHARED_2=1`** | Refused: `UnpricedSharedDrafts: no shared-round cost table` | **SKIP (blocked upstream)** |
| **Scale healing v1 / v2** | Both lost on official QuantMark top-1 (−0.125 / −0.090 pt) | **SKIP (reverted)** |
| **MTP layer-0 / Eagle** | Recipe focuses on DFlash2; MTP refused on FITQ2 (`native_host.zig:331`) | **OUT OF SCOPE** |

## TandemEngine & REXL3 Levers (Source-Verified; `[UNTESTED]` on This Pack)

- **TandemEngine (`scripts/serve_tandem.sh`, PR [`#195`](https://github.com/TandemLLM/TandemEngine/pull/195) @ `9f40480d`):**
  - Repacks routed `fq5`/`fq6` experts to **MXFP8** (~38 GiB experts + 38.15 GiB host-mapped PLE + ~3 GiB dense ≈ **79 GiB** on 121 GiB GB10).
  - Recommended knobs: `TANDEM_ENGINE_QWEN4_PLE_MODE=warm`, `TANDEM_ENGINE_QWEN4_HC_INT8=0` (critical — `1` degraded KL 3.5× upstream), `DRAFTER=dflash2` with `PROJ=fp8`/`HEAD=nvfp4`/`TREE=auto`/`TAP=hc_mean`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  - Optional: `DENSE_FMT=fp8` (`[UPSTREAM]` +55% plain decode on NVFP4; `[UNTESTED]` on FITQ2), `KV_FP8=1`, or `DRAFTER=mtp` (SM121a MXFP8 kernel call fixed in `#195` @ `9f40480d`).
  - Full details: [recipes/tandem.md](recipes/tandem.md).
- **REXL3 (`scripts/convert_rexl3.sh` + `scripts/serve_rexl3.sh`, PRs [`#273`](https://github.com/REXL3/REXL3/pull/273) @ `67b29c2` / [`#274`](https://github.com/REXL3/REXL3/pull/274)):**
  - Lossy FITQ 2.0 → EXL3 whole-bit (`1..8`) re-quantization; requires ≥150 GiB free disk and re-scoring KL/top-1 after conversion.
  - Recommended serve flags: `--allow-unvalidated-pack --spec auto --draft <dflash2-exl3> --slots 16 --max-model-len 262144 --prefix-cache on --no-vision` (`[UPSTREAM]` on separate `sage-rexl3-5.89` v0.1.4 GB10, DFlash2 lifted code C1/C4 `90.9/179.0 → 103.8/221.2 tok/s`; fallback `--spec mtp`).
  - Full details: [recipes/rexl3.md](recipes/rexl3.md).
