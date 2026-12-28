# Qwen4-35B-A3B FITQ 2.0 (5.70 bpw) — serving results & levers (2026-12-28)

## Measured baseline on one GB10 (TensorFold 1.4.10 CUDA, 2026-12-28)

- Pack: `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` @ `3040b071…` (63.82 GiB on disk, 24.82 GiB decoder GPU weights, 38.15 GiB host-mapped exact-BF16 PLE).
- Config: `tensorfold-native serve`, `--parallel 1` (57 lanes reported), `--context 8192`, greedy, thinking off, **no external drafter** (`--no-drafts`; MTP refused → copied drafts only, `accepted=0/0`), `libtfgrammar.so` absent.
- Load time: **2,431.0 s (40.5 min)** after installing the pinned Qwen4 Ultra tokenizer assets (`share/tensorfold/tokenizers/qwen4-ultra/tokenizer.json`, SHA-256 `acfb8b5f…83262e`).
- `tensorfold bench` (seed `20261220`, 128 output tokens):
  - Single-stream `tg128`: **32.097 tok/s**, TTFT **525.5 ms**, ITL p50 **30.47 ms** / p95 **35.59 ms**.
  - Concurrency c=1: **28.95 tok/s** aggregate (32.48 per-stream, TTFT p50 502.9 ms).
  - Concurrency c=4: **69.70 tok/s** aggregate (19.30 per-stream, TTFT p50 752.8 / p95 1,276.3 ms, e2e p50 7.34 s), 4/4 OK.

## Source-verified serving levers (ranked by impact)

### TensorFold (`ashhart/TensorFold`)

| # | Lever | Source / upstream status | Impact / notes |
|---:|---|---|---|
| 1 | **`--drafter` (DFlash2) on FITQ targets** | Merged **#12043** (2026-12-28 03:48Z) in `zig/src/families/qwen4/dflash2.zig` (uses `cuda_fitq_reader.openOrLayout`, skips borrowing dense `lm_head` when `r.checkpoint.fitq != null`). | Highest speed lever. Our 32.1 tok/s run had `accepted=0/0`. Upstream #12043 reported `73.0 tok/s` avg (`79.7` code, `83.2` JSON) vs `66.4` plain on a forked FITQ 2.0 pack with 4-bit DFlash2; our 2026-12-24 FITQ 1.0 GB10 run saw `162.3 C1 / 199.1 C4` with DFlash2-8bpw. |
| 2 | **Parallel SHA-256 shard verification** | [ashhart/TensorFold#12324](https://github.com/ashhart/TensorFold/pull/12324) (`zig/src/core/fitq2.zig` → `fitq2_verify.zig`). | Fixes the serial shard-hash loop that hashes all 63.82 GiB single-threaded before hashing all 33,164 entries multi-threaded (127.6 GiB total hashed; 2,431 s boot on FUSE). Fail-closed, 0-ULP; keeps `fitq2.zig` at 540 lines. Also move pack off FUSE to local NVMe/overlay to remove the 583 MB/s FUSE penalty. |
| 3 | **Per-expert MTP layer-0 loading** | `native_host.zig:331` currently logs `MTP drafting is off (mtp.layers.0.mlp.experts.gate_up_proj); copied drafts remain`. | Unlocks zero-extra-download drafting using the 527 `fq4` MTP tensors (0.41 GiB) already in the pack (cf. Tandem `c030685a`). |
| 4 | **Vectorized FITQ2 decode & FWHT** | Merged `3cc2d3790` / #12149 (`zig/src/core/fitq2_codes.zig`). | Bit-identical SIMD decode/unpack/FWHT; absorbed by rebasing onto `b70eae4ea`. |
| 5 | **`plain8_u1` NW=8 PDL prefetch + 32-row qtr wave-fill** | Our branch commit `aa79f10bc` (`zig/kernels/cuda/fitq_t8_u1.cuh`). | Re-benchmark after rebuilding from rebased head (pod binary was `1.4.10`). |
| 6 | **Extend `TF_QWEN4_PLE_POPULATE=1` to exact BF16 PLE** | `74d16e55f` / `ple_shards.zig` — currently **NO-OP on `.bf16`** (`packed_ple != .scaled_fp8` returns `null`). | Avoids cold demand faults across the 38.15 GiB host-mapped table (~15 s prefault on 20 GB FP8 table per upstream). |
| 7 | **Explicit `--context` & `libtfgrammar.so`** | `qwen4_cuda.zig:207-211` defaults FITQ2 to `8192`; `tf-serve.log` warned `libtfgrammar.so` missing. | Pass `--context 65536` / `262144` explicitly; build `zig build grammar -Dxgrammar=DIR` (xgrammar v0.2.8) for structured output / `tool_choice: "required"`. |
| 8 | **DFlash2 tuning & runtime flags** | `TF_QWEN4_DFLASH_PRICES_MS`, `TF_QWEN4_DFLASH_SHARED_2=1`, `TF_QWEN4_FUSED_ARGMAX=1`, `TF_QWEN4_AGG_PREFILL=1`, `TF_PLE_READAHEAD=1` (default), `TF_QWEN4_PLE_HOST_MIB`. | Benchmark once #12043 DFlash2 is attached. Note `TF_QWEN4_LAZY_MAPS=1` is refused for FITQ 2.0. |
| 9 | **Policy gate: A8 activation exactness** | `ashhart/TensorFold#11417` (open). | Upstream forbids new runtime BF16→INT8 `A8` activation quantization. Clarify with maintainer whether extending main's existing FITQ 1.0 `fitq_rot.cu` IMMA/A8 pipeline is acceptable or an unquantized BF16 `mma.sync` path is required. |
| 10 | **Context / bpw lever: `--embedding-residency host`** | `input_embedding.zig` (`0.947 GiB` BF16 `embed_tokens` = **0.232 bpw**). | Not yet checked on FITQ 2.0 path; lowers QuantMark decoder effective bpw from 6.08 to ~5.85 if supported. |

Other open upstream context: `#12223` / `#12263` (`source_files`-less FITQ 2.0 `config.json` check — our 2.0.2 pack carries the pin, so unaffected; dead helper dropped on rebase), `#12276` (bounded pinned PLE staging across prefill chunks), `#11013`/`#6811`/`#11595`/`#11485` (open Qwen4 PRs with file overlap).

### TandemEngine (`TandemLLM/TandemEngine`)

- Loader re-packs experts into **MXFP8** (`TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto` → `mxfp8`); memory estimate on 121 GiB GB10: ~38 GiB experts + 38.15 GiB PLE (`TANDEM_ENGINE_QWEN4_PLE_MODE=warm`) + ~3 GiB dense ≈ 79 GiB (fits).
- **MTP layer-0 already wired** (`c030685a`): `--drafter mtp` with `TANDEM_ENGINE_QWEN4_MTP_DEPTH=1` and empty `TANDEM_ENGINE_QWEN4_DFLASH2_CKPT`.
- **`--drafter dflash2`** works via Tandem's stock HF safetensors drafter loader.
- Trade-off: MXFP8 repack characterizes 8-bit-class VRAM/speed rather than native `fq5`/`fq6`. Cold load on a prior FITQ 1.0 pack took 578.6 s on GB10.

### REXL3 (`REXL3/REXL3`)

- Serves **EXL3 only** — `tools/fitq_stream_pack.py` is a **lossy re-quantization** (CPU BF16 decode → whole-bit 1–8 EXL3 via `libgb_quant.so`), so KL/top-1 must be re-measured after conversion.
- Once bridged, the pack runs on REXL3's sealed `qwen4-35b-a3b` runtime (`--spec mtp` or `--spec auto --draft <dflash2-exl3>`, `--prefix-cache on`, `--slots 16`, `--max-model-len 262144`). Reference on a *different* pack (`sage-rexl3-5.89`, v0.1.4, GB10, 2026-12-25): DFlash2 lifted thinking-on code C1/C4 from `90.9/179.0` to `103.8/221.2` tok/s.
