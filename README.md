# Qwen4-35B-A3B Kearuga FITQ 2.0 on DGX Spark (GB10)

Single recipe repository for serving **[Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** across all three engines — **TensorFold**, **TandemEngine**, and **REXL3** — on a single 128 GB NVIDIA DGX Spark (GB10 / `sm_121`).

Everything here is tagged **`[PROVEN]`** (measured on our hardware/CI), **`[UPSTREAM]`** (merged upstream, not yet re-measured on this pack), or **`[UNTESTED]`** (implemented on branch, full-model serve not yet run).

- **Model (public HF):** [0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw) @ `3040b071f8427bf843dc57010d3c8cbe4c60336b` (43 files, 63.84 GiB, Apache-2.0)
- **QuantMark submission:** [kindlingai/quantmark#49](https://github.com/kindlingai/quantmark/pull/49) (`qwen4-kearuga-fitq2-5.70bpw`)
- **Upstream engine PRs:** [TensorFold#12324](https://github.com/ashhart/TensorFold/pull/12324) · [TensorFold#12327](https://github.com/ashhart/TensorFold/pull/12327) · [TandemEngine#195](https://github.com/TandemLLM/TandemEngine/pull/195) · [REXL3#272](https://github.com/REXL3/REXL3/issues/272) / [#273](https://github.com/REXL3/REXL3/pull/273) / [#274](https://github.com/REXL3/REXL3/pull/274)

> **Why this repo replaces the three split repos.** The earlier private review copies (`TensorFold-kearuga-fitq2`, `TandemLLM-kearuga-fitq2`, `REXL3-kearuga-fitq2`) duplicated engine recipes across three repos. All recipes, benchmarks, conversion scripts, and PR links now live here in one place; upstream PRs continue to run from their public fork branches (`0xWhiteMage/TensorFold`, `0xWhiteMage/TandemLLM-kearuga`, `0xWhiteMage/REXL3`).

---

## Summary & Quality (`[PROVEN]`)

Clean-base `Qwen/Qwen4-35B-A3B` (`c93e56b88723044caa5fb44d752795e41f7a0cc8`, Apache-2.0) quantized with **FITQ 2.0.2** (`d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`) to `final_bpw` **5.70**:

- **Container:** 20 safetensors shards + `fitq_manifest.json`, 33,164 tensors (`fq6` 12,090 · `fq5` 8,390 · `fq4` 527 MTP · `plain8` 393 · `exact` 976 · `signs` 10,788); `weights_sha256` `d8685f460c097c10…`; `fitq verify` PASS.
- **Footprint:** **24.82 GiB** text decoder GPU weights (`eff_bpw` **6.0838**) + 0.42 GiB vision + 0.41 GiB MTP = **25.64 GiB GPU**; **38.15 GiB** host-mapped exact-BF16 PLE n-gram table; **63.82 GiB** on disk (`total_footprint_bpw` **9.6476**).
- **Scale healing:** two reversible `fitq heal` attempts on the clean-base pack regressed on official top-1 (v1 −0.125 pt, v2 −0.090 pt) and were reverted byte-exact; the published pack is pre-heal. Details in [docs/conversion-recipe.md](docs/conversion-recipe.md).

### QuantMark `fast_core` (70 rows, 72,743 scored tokens)

Snapshot 2026-12-27 13:57Z (162 Qwen4 arms, 460 arms total). `topk_api_k20` is a conservative lower bound on KL and is **not** directly comparable in level to `exact_full_vocab` KL; top-1 match rate is token-level and comparable across modes.

| Arm | Format | Effective bpw | `fast_core` top-1 | Macro KL | KL mode |
|---|---|---:|---:|---:|---|
| Qwen4 IQ6R-L V4 DF2 1215 | rad | 6.51 | 94.44% | 0.01887 | `topk_api_k20` |
| Qwen4 EXLR8 v2 (k6) | exlr8-v2 | 6.42 | 94.14% | 0.02457 | `exact_full_vocab` |
| Qwen4 SAGE REXL3 (5.64 bpw) | exl3 | 6.29 | 94.05% | 0.02505 | `exact_full_vocab` |
| Qwen4 EXLR8 v3 (64GB Unified) | exlr8-v2 | 6.23 | 94.01% | 0.02465 | `exact_full_vocab` |
| Qwen4 EXLR8 v2 (5.55 bpw) | exlr8-v2 | 6.01 | 93.97% | 0.02551 | `exact_full_vocab` |
| Qwen4 IQ5R V4 DF2 1215 | rad | 5.59 | 93.92% | 0.02123 | `topk_api_k20` |
| **Kearuga FITQ 2.0 (5.70 bpw, this release)** | **fitq2** | **6.08** | **93.89%** | **0.01744** | `topk_api_k20` |
| Qwen4 EXLR8 v3 (32GB) | exlr8-v2 | 5.83 | 93.85% | 0.02562 | `exact_full_vocab` |
| Qwen4 netprojects (Q6_K_XL) | gguf | 6.94 | 93.83% | 0.02642 | `exact_full_vocab` |
| Qwen4 Official (FP8) | fp8 | 9.05 | 93.81% | 0.02682 | `exact_full_vocab` |
| Qwen4 Launch80 FITQ | fitq | 5.06 | 92.46% | 0.03746 | `exact_full_vocab` |
| Qwen4 BobClawblaw FITQ 2.0 (4.00 bpw) | fitq2 | 5.00 | 92.11% | 0.04400 | `exact_full_vocab` |

- Full-vocab local harness (`fitq.eval`, same 70 rows, BF16 compute): `kl_mean` **0.024028**, domain-macro KL **0.025181**, row-macro KL **0.028562**, top-1 **94.18%**, top-5 **99.82%**, `kl_p99` **0.31589**.
- Raw receipts: [benchmarks/BENCHMARKS.json](benchmarks/BENCHMARKS.json) and [benchmarks/qm-trackb-official.json](benchmarks/qm-trackb-official.json).

---

## Serving Across Engines (DGX Spark GB10)

| Engine | Load path | Drafting / DFlash2 status | Measured on this pack | Recipe |
|---|---|---|---|---|
| **TensorFold** (Apache-2.0) | Native FITQ 2.0 CUDA/Metal (`families/qwen4`) | **`[PROVEN]`** plain decode (`--no-drafts`; MTP refused for FITQ). **`[UPSTREAM]`** `--drafter` (DFlash2) on FITQ targets merged in `ashhart/TensorFold#12043` (2026-12-28) — needs rebase + re-benchmark | **`[PROVEN]`** TensorFold 1.4.10 CUDA, GB10: `tg128` **32.1 tok/s** (TTFT 525.5 ms, ITL p50 30.5 ms), c=4 agg **69.7 tok/s**, load **2,431 s** (serial SHA-256 over FUSE) | [docs/recipes/tensorfold.md](docs/recipes/tensorfold.md) |
| **TandemEngine** (AGPL-3.0) | Native FITQ 1.0/2.0 loader → MXFP8 expert repack (`fitq_loader.py`) | **`[UNTESTED]`** MTP layer-0 wired (`--drafter mtp`); stock `--drafter dflash2` loader supported | **`[UNTESTED]`** full-model serve not yet measured on this 5.70 bpw pack (CPU golden-vector tests PASS) | [docs/recipes/tandem.md](docs/recipes/tandem.md) |
| **REXL3** (AGPL-3.0) | Lossy streaming bridge FITQ 2.0 → EXL3 (`tools/fitq_stream_pack.py`) | **`[UNTESTED]`** `--spec mtp` or `--spec auto --draft <dflash2-exl3>` on bridged EXL3 pack | **`[UNTESTED]`** full-model bridge + serve not yet run (CPU round-trip tests PASS; lossy re-quant) | [docs/recipes/rexl3.md](docs/recipes/rexl3.md) |

### Quick start — fetch the pack

```sh
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
```

Verify integrity: `python -m fitq.cli verify ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` (PASS; 33,164 payload hashes; weights SHA-256 `d8685f46…`).

### Quick start — TensorFold (measured baseline)

```sh
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
zig-out/native/bin/tensorfold-native serve ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --name kearuga-fitq2 --parallel 1 --context 8192 --temperature 0 --no-drafts
```

See [docs/recipes/tensorfold.md](docs/recipes/tensorfold.md) for the pinned `qwen4-ultra` tokenizer asset caveat, optional flags, and how to combine with `#12043` (DFlash2) and `#12324` (parallel SHA-256 shard verification).

### Quick start — TandemEngine

```sh
export TANDEM_ENGINE_QWEN4_PLE_MODE=warm
export TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto
export TANDEM_ENGINE_QWEN4_HC_INT8=0
python -u server/app.py \
  --model ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --drafter mtp --vision off --host 127.0.0.1 --port 8000 \
  --max-len 32768 --default-max-tokens 4096
```

### Quick start — REXL3 (FITQ 2.0 → EXL3 bridge)

```sh
./target/release/rexl3-serve --pack-layout --model "$SRC" > "$OUT/layout.json"
BITS="expert=6,attention=6,shared_expert=6,head=6,mtp=6"
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --list-groups \
| awk '{print $1}' | while read -r g; do
    python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --group "$g" --bits "$BITS" --batch 32
  done
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --ngram
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --assemble --bits "$BITS"
./target/release/rexl3-serve --model "$OUT" --allow-unvalidated-pack --host 127.0.0.1 --port 8965 --max-model-len 262144 --slots 16 --spec mtp --prefix-cache on --no-vision
```

See [docs/recipes/rexl3.md](docs/recipes/rexl3.md) for CUDA build flags and the lossy re-quantization note.

---

## DFlash2 & Next Serving Levers

The measured GB10 baseline (`32.1 tok/s` `tg128`, `69.7 tok/s` c=4) is **plain decode with zero drafting** (`accepted=0/0`). Ranked source-verified levers in [docs/serving-levers.md](docs/serving-levers.md):

1. **`--drafter` (DFlash2) on FITQ targets** (`ashhart/TensorFold#12043`, merged 2026-12-28) — highest speed lever; not yet re-measured on this pack.
2. **Parallel SHA-256 shard verification** (`ashhart/TensorFold#12324`) + moving the pack off FUSE to local NVMe — cuts the 2,431 s cold-load bottleneck.
3. **Per-expert MTP layer-0 loading** in TensorFold (527 `fq4` MTP tensors already sit in the pack; Tandem `c030685a` already wires it).
4. **Vectorized FITQ2 decode/FWHT** (`#12149`, absorbed on rebase) + `plain8_u1` NW=8 prefetch (`#12327`).
5. **Exact-BF16 PLE prefaulting** (extend `TF_QWEN4_PLE_POPULATE=1` past `.scaled_fp8`) and **`--embedding-residency host`** (`−0.232 bpw` if supported on FITQ 2.0).

---

## Upstream PRs & Issues

Full table, fork branches, status, and superseded private review repos: [docs/prs-and-upstreams.md](docs/prs-and-upstreams.md).

- QuantMark: [kindlingai/quantmark#49](https://github.com/kindlingai/quantmark/pull/49)
- TensorFold: [ashhart/TensorFold#12324](https://github.com/ashhart/TensorFold/pull/12324) (parallel shard verify), [ashhart/TensorFold#12327](https://github.com/ashhart/TensorFold/pull/12327) (draft Qwen4 FITQ 2.0), [#11417 comment](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433)
- TandemEngine: [TandemLLM/TandemEngine#195](https://github.com/TandemLLM/TandemEngine/pull/195) (`7a0cea9`)
- REXL3: [REXL3/REXL3#272](https://github.com/REXL3/REXL3/issues/272) (linked issue), [#273](https://github.com/REXL3/REXL3/pull/273) (tools), [#274](https://github.com/REXL3/REXL3/pull/274) (docs)

---

## Repository Layout

```text
.
├── README.md
├── ATTRIBUTIONS.md
├── RELEASE_PROVENANCE.json
├── LICENSE                      # Apache-2.0 (see ATTRIBUTIONS.md for upstream engine licenses)
├── docs/
│   ├── conversion-recipe.md     # FITQ 2.0.2 conversion, footprint, reverted heal negatives
│   ├── serving-levers.md        # Source-verified speed & quality levers across all 3 engines
│   ├── prs-and-upstreams.md     # Complete PR/issue/branch index
│   └── recipes/
│       ├── tensorfold.md        # TensorFold CUDA/Metal recipe
│       ├── tandem.md            # TandemEngine native FITQ loader recipe
│       └── rexl3.md             # REXL3 FITQ 2.0 -> EXL3 bridge recipe
├── benchmarks/                  # QuantMark official scores, full BENCHMARKS.json, TensorFold receipts
└── scripts/                     # Reusable conversion, eval, scoring, heal, and boot-test scripts
```

## Credits & Licenses

See [ATTRIBUTIONS.md](ATTRIBUTIONS.md). This repository is Apache-2.0 (matching `Qwen/Qwen4-35B-A3B`, `Morrowmake/fitq`, `kindlingai/quantmark`, and `ashhart/TensorFold`). **TandemEngine** and **REXL3** are separately distributed **AGPL-3.0** projects and are not vendored here.
