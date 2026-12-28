# Architecture Insights & Optimization Takeaways

> Why `Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` hits `#15 / 164` on QuantMark in `24.8 GiB` of GPU weights, why scale healing stayed disabled, and how DFlash2 reached `111.6 tok/s` on a single DGX Spark.

---

## Executive Summary

| Dimension | Measured Value | Takeaway |
|---|---|---|
| QuantMark `fast_core` top-1 | **93.89%** (`macro_all_kl` **0.017444** lb) | +1.43 pt over prior `#1` FITQ (`#37`), ahead of Official FP8 (`#18`, 93.81%) |
| GPU vs Host Split | **24.82 GiB** decoder / **25.64 GiB** total GPU / **38.15 GiB** host PLE | Exact-BF16 PLE keeps the n-gram table lossless in RAM/page cache |
| Effective Decoder bpw | **6.08** (or **5.85** with host embeddings) | Exact BF16 `embed_tokens` + `lm_head` add overhead above the 5.70 target |
| Scale Healing | v1 **−0.125 pt**, v2 **−0.090 pt** official top-1 | Both reverted byte-exact; pre-heal stays best |
| TensorFold + DFlash2 (GB10) | **111.6 tok/s** code, **87.7 tok/s** math, **216.4 tok/s** C32 | 3.5× faster than `1.4.10` plain (`32.1 tok/s`), greedy output 100% exact |
| TensorFold Cold Start (GB10) | **40.5 min → 32.7 s** (`21.0 s` warm) | Parallel shard SHA-256 (`#12324`) + local NVMe (**74–116× faster**) |

---

## 1. Why FITQ 2.0 Mixed-Precision + Exact-BF16 PLE Works Here

The checkpoint (`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`) quantizes `Qwen/Qwen4-35B-A3B` (`c93e56b8…`) with **FITQ 2.0.2** (`d39814ec…`) using FITQ's bundled 7-domain v5 calibration corpus (781 rows / 2,098,883 active tokens; zero QuantMark benchmark leakage).

- **Sensitivity-driven width map** (`allow_split: true`, `rot_in`/`rot_out` 128, FP32 row scales, dynamic block-128 A8 activation route):
  - **Routed experts:** `fq6` (12,090 tensors, 6.00 bits) and `fq5` (8,390 tensors, 5.00 bits) — puts 6 bits where Hessian sensitivity concentrates, 5 bits elsewhere.
  - **Dense projections & vision:** `plain8` (393 tensors, 8.00 bits) — avoids low-bit distortion on attention, linear-attention, shared-expert, mixer, indexer, and PLE projections.
  - **Sensitive anchors:** `exact` (976 tensors, BF16/FP32) — keeps `embed_tokens`, `lm_head`, norms, routers, gates, biases, and the 20.48B-param PLE n-gram table exact.
  - **MTP layer-0:** `fq4` (527 tensors, 4.00 bits, 0.41 GiB) — keeps the speculative head compact (used by TandemEngine `#195`).
- **Host-mapped PLE trade-off:** exact BF16 PLE takes **38.15 GiB** on disk/host RAM (pushing total-footprint bpw to 9.65), **but keeps GPU weights at 25.64 GiB** — fitting easily on one 121 GiB DGX Spark alongside long KV cache with zero quantization noise in the n-gram lookup table.

---

## 2. Why Scale Healing Stayed Disabled

Two reversible `fitq heal` passes were evaluated and reverted byte-exact:

1. **Pass 1 (`lr=6e-4`, `batch=4`, 256/42 rows):** internal val oscillated (+2.0% to −3.5%); official top-1 dropped **93.887% → 93.762%** (−0.125 pt), macro KL rose `0.017444 → 0.017582`.
2. **Pass 2 (`lr=1.5e-4`, `batch=8`, 512/84 rows, 40 steps):** smoother internal val (`0.019044 → 0.019018`, −0.136%) and **improved full-vocab harness KL** (`0.024028 → 0.023525`, −2.09%; macro −4.19%), **yet official `fast_core` top-1 still dipped 93.887% → 93.797%** (−0.090 pt) and `topk_api_k20` macro KL edged up (`0.017444 → 0.017579`).

**Takeaway:** always keep rollback sidecars and judge post-quant healing on the actual target benchmark metric, not internal validation KL alone.

---

## 3. Fixing TensorFold's 40-Minute Cold Start

TensorFold `1.4.10` originally took **2,431.0 s (40.5 min)** to reach `/health` on FUSE-backed storage:

1. `zig/src/core/fitq2.zig` ran a **single-threaded SHA-256 pass** over all 20 shard files (`63.82 GiB`) before hashing all 33,164 entries in parallel — hashing **127.6 GiB total** on open.
2. FUSE buffered reads (~583 MB/s) amplified the serial pass compared to local NVMe (~2.6 GB/s).
3. Fixing both — PR [`ashhart/TensorFold#12324`](https://github.com/ashhart/TensorFold/pull/12324) (parallel shard hashing, fail-closed, 0-ULP) plus local NVMe placement — dropped cold start to **32.7 s** (`21.0 s` warm).

---

## 4. What Unlocked 111.6 tok/s with DFlash2 on One GB10

After TensorFold `#12043` enabled DFlash2 on FITQ targets, three bottlenecks held single-request decode back:

1. **Unpriced draft depth:** without measured round costs, the planner only proposed `1.5–2.6` of `7` tokens/round. Supplying OLS round costs immediately lifted `code_off` from `77.7 → 97.8 tok/s` and `math_on` from `61.6 → 80.8 tok/s`.
2. **Slow BF16 draft projections & oversized head:** TensorFold's CUDA DFlash2 fallback ran a scalar rowdot kernel over the full `248,320`-row BF16 `lm_head`. Switching `M ≥ 2` projections to cached `cuBLASLt` BF16 ([PR `#12414`](https://github.com/ashhart/TensorFold/pull/12414)) and pruning the draft head to `98,592` stock rows ([PR `#12418`](https://github.com/ashhart/TensorFold/pull/12418), exact via target verify) dropped drafter latency to **`5.02 ms/round`** (total fixed round overhead `14.70 → 10.69 ms`).
3. **Lone-stream pricing under `--parallel > 1`:** removing the `d.entries.len != 1` guard ([PR `#12413`](https://github.com/ashhart/TensorFold/pull/12413)) let lone interactive requests run at full speed (`111.6 tok/s`) even on a 4- or 16-slot server.

**Remaining headroom:** `10.69 − 5.02 = 5.67 ms/round` sits inside ungraphed target verification (`w = 2..8`). Graphing multi-token verify rounds or adding an FP8 draft `lm_head` cast kernel are the cleanest next speedups.

**Cross-engine trade-offs:**
- **TensorFold** runs native `fq5`/`fq6` kernels (lowest VRAM: `25.64 GiB` GPU, measured `111.6 tok/s` code / `216.4 tok/s` C32).
- **TandemEngine** loads `fitq_manifest.json` natively and wires MTP layer-0, but repacks experts into **MXFP8** (~79 GiB total on GB10).
- **REXL3** targets REXL3's `qwen4-35b-a3b` runtime + EXL3 DFlash2 via a **lossy re-quantization** to whole-bit 1–8 EXL3; quality must be re-measured after conversion.

---

## 5. Open Upstream Policy Gate (`#11417`)

On `ashhart/TensorFold#11417`, maintainers prohibit introducing new runtime BF16→INT8 `A8` activation quantization. Before taking draft PR `#12327` out of draft, upstream needs to decide whether extending main's existing FITQ 1.0 `fitq_rot.cu` IMMA/A8 pipeline is acceptable for Qwen4 FITQ 2.0 or whether an unquantized BF16 `mma.sync` path is required.
