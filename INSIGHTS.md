# 🧙‍♂️ Kearuga Qwen4-35B-A3B FITQ 2.0: Architecture Insights & Design Rationale

> Engineering rationale behind the 5.70 bpw clean-base release, the Track A → Track B delta, why scale healing stayed reverted, and where the next GB10 speedups actually live.

---

## 🎯 Executive Summary

| Dimension | Measured Value | Takeaway |
|---|---|---|
| QuantMark `fast_core` top-1 | **93.887%** (`macro_all_kl` **0.017444** lb) | +1.43 pt over prior best FITQ (92.46%), +1.78 pt over best FITQ 2.0 (92.11%) |
| GPU vs Host Split | **24.82 GiB** decoder / **25.64 GiB** total GPU / **38.15 GiB** host PLE | Exact-BF16 PLE keeps the n-gram table lossless in RAM/page cache |
| Effective Decoder bpw | **6.0838** (total footprint **9.6476**) | Exact BF16 `embed_tokens` + `lm_head` add overhead above the 5.70 target |
| Track B Scale Healing | v1 **−0.125 pt**, v2 **−0.090 pt** official top-1 | Both reverted byte-exact; pre-heal stays best |
| TensorFold Plain Decode (GB10) | **32.1 tok/s** `tg128`, **69.7 tok/s** c=4 agg | `accepted=0/0` (zero drafting) — DFlash 2 (`#12043`) is the #1 speed lever |
| TensorFold Cold Load (GB10 FUSE) | **2,431.0 s** (40.5 min) | Double-hashes 63.82 GiB (serial shard loop + parallel entry loop) → `#12324` + NVMe |

---

## 🔬 1. Why FITQ 2.0 Mixed-Precision + Exact-BF16 PLE Works Here

The pack (`0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`) comes from clean-base `Qwen/Qwen4-35B-A3B` (`c93e56b8…`) converted with **FITQ 2.0.2** (`d39814ec…`) using the bundled 7-domain v5 calibration corpus (781 rows / 2,098,883 active tokens; zero QuantMark leakage).

- **Sensitivity-driven width map** (`allow_split: true`, SHA-256 `7b221ffe…`, `rot_in`/`rot_out` 128, FP32 row scales, dynamic block-128 A8 activation route):
  - **Routed experts:** `fq6` (12,090 tensors, 6.00 bits) and `fq5` (8,390 tensors, 5.00 bits) — puts 6 bits where Hessian sensitivity concentrates, 5 bits elsewhere.
  - **Dense projections & vision:** `plain8` (393 tensors, 8.00 bits) — avoids low-bit distortion on attention, linear-attention, shared-expert, mixer, indexer, and PLE projections.
  - **Sensitive anchors:** `exact` (976 tensors, BF16/FP32) — keeps `embed_tokens`, `lm_head`, norms, routers, gates, biases, and the 20.48B-param PLE n-gram table exact.
  - **MTP layer-0:** `fq4` (527 tensors, 4.00 bits, 0.41 GiB) — keeps speculative head compact (used by TandemEngine `c030685a`, currently refused by TensorFold).
- **Host-mapped PLE trade-off:** exact BF16 PLE takes **38.15 GiB** on disk/host RAM (pushing total-footprint bpw to 9.65), **but keeps GPU weights at 25.64 GiB** — fitting comfortably on a 121 GiB GB10 alongside KV cache and leaving zero quantization noise in the n-gram lookup table.

---

## 🧪 2. Track A (ThinkingCap) vs Track B (Clean Base): Distillation Shift vs Quantization

Before committing to the leaderboard-eligible clean-base conversion, Track A quantized the ThinkingCap fine-tune (`tc-fitq201`, ineligible for QuantMark's clean-base rule). Scoring **both** against the official clean Qwen4 BF16 teacher separated fine-tune shift from quantization loss:

- Official top-1: Track A **93.322%** (healed **93.473%**) → Track B **93.887%** (**+0.57 pt**).
- `realmark_sessions` KL: Track A **0.1031** → Track B **0.0128** (**8× lower**).
- In-family full-vocab KL against each model's own teacher was nearly identical (**0.024102** Track A vs **0.024028** Track B).

**Lesson:** the `realmark_sessions` outlier was distillation shift between ThinkingCap and the clean base, not a FITQ 2.0 quantization failure.

---

## 🚫 3. Why Scale Healing Was Reverted on Track B

Two reversible `fitq heal` passes ran on Track B:

1. **v1 (`lr=6e-4`, `batch=4`, 256/42 rows):** internal val oscillated (+2.0% to −3.5%); official top-1 dropped **93.887% → 93.762%** (−0.125 pt), macro KL rose `0.017444 → 0.017582`.
2. **v2 (`lr=1.5e-4`, `batch=8`, 512/84 rows, 40 steps):** smoother internal val (`0.019044 → 0.019018`, −0.136%) and **improved full-vocab harness KL** (`0.024028 → 0.023525`, −2.09%; macro −4.19%), **yet official `fast_core` top-1 still dipped 93.887% → 93.797%** (−0.090 pt) and `topk_api_k20` macro KL edged up (`0.017444 → 0.017579`).

**Decision:** because QuantMark ranks on `top1_match_rate` and both Track B heals reduced it (unlike Track A where PC heal lifted top-1 `+0.151 pt`), both Track B heals were reverted byte-exact via rollback sidecar. Always keep rollback sidecars and judge healing on the target benchmark metric, not internal validation KL alone.

---

## 🐢 4. Root Cause of TensorFold's 2,431 s Cold Load

TensorFold 1.4.10 took **2,431.0 s (40.5 min)** to reach `/health` on the pod's FUSE-backed `/root`:

1. `zig/src/core/fitq2.zig` runs a **single-threaded SHA-256 pass** over all 20 shard files (`63.82 GiB`) before hashing all 33,164 entries in parallel — hashing **127.6 GiB total** on open.
2. The pod's `/root` is gocryptfs FUSE (~583 MB/s buffered reads vs ~2.6 GB/s overlay).
3. Fixing both: PR [`ashhart/TensorFold#12324`](https://github.com/ashhart/TensorFold/pull/12324) parallelizes shard hashing (fail-closed, 0-ULP), and placing the pack on local NVMe eliminates the FUSE read penalty.

---

## ⚡ 5. Where the Remaining Speed Headroom Is

Our GB10 measurement (**32.1 tok/s** `tg128`, **69.7 tok/s** c=4) is **plain decode with `accepted=0/0`**. Ranked levers (full table in [`docs/serving-levers.md`](docs/serving-levers.md)):

1. **DFlash 2 drafting on FITQ targets (`ashhart/TensorFold#12043`, merged 2026-12-28):** biggest missing multiplier on TensorFold — not yet re-measured on this 5.70 bpw pack.
2. **Per-expert MTP layer-0 loading:** 527 `fq4` MTP tensors (0.41 GiB) already exist in the pack; TandemEngine wires them (`c030685a`), TensorFold currently refuses them (`native_host.zig:331`).
3. **Vectorized FITQ 2.0 decode/FWHT (`#12149`) + `plain8_u1` NW=8 prefetch (`#12327`):** re-benchmark after rebuilding on rebased main.
4. **BF16 PLE prefaulting:** extend `TF_QWEN4_PLE_POPULATE=1` beyond `.scaled_fp8` to avoid cold demand faults across 38.15 GiB.
5. **Embedding host-offload (`--embedding-residency host`):** moves `0.947 GiB` BF16 `embed_tokens` to host (**−0.232 bpw**, lowering effective bpw from 6.08 to ~5.85 if supported on FITQ 2.0).

**Cross-engine trade-offs:**
- **TensorFold** runs native `fq5`/`fq6` kernels (lowest VRAM: 25.64 GiB GPU), gated upstream on the `#11417` A8 activation exactness policy.
- **TandemEngine** runs natively from `fitq_manifest.json` and wires MTP layer-0, but repacks experts into **MXFP8** (~79 GiB total on GB10) — so it characterizes MXFP8-class bandwidth, not trellis VRAM.
- **REXL3** gives access to REXL3's sealed `qwen4-35b-a3b` runtime + EXL3 DFlash 2, but requires a **lossy re-quantization** to whole-bit 1–8 EXL3; quality must be re-measured after conversion.

---

## 🔒 6. Open Upstream Policy Gate (`#11417`)

On `ashhart/TensorFold#11417`, maintainers prohibit introducing new runtime BF16→INT8 `A8` activation quantization. Before promoting draft PR `#12327`, confirm whether extending main's existing FITQ 1.0 `fitq_rot.cu` IMMA/A8 pipeline is acceptable for Qwen4 FITQ 2.0 or whether an unquantized BF16 `mma.sync` path is required.
