# Kearuga Qwen4-35B-A3B FITQ 2.0 (5.70 bpw, clean base) — 2026-12-28

**Status:** **PUBLIC on Hugging Face** (`3040b071…`), **QuantMark submission open** (`kindlingai/quantmark#49`), **TensorFold GB10 boot + benchmark validated** (plain decode 32.1 tok/s, c=4 69.7 tok/s, 2,431 s load).
This is the clean-base (`Qwen/Qwen4-35B-A3B`), leaderboard-eligible successor to the 2026-12-24 ThinkingCap FITQ 1.0 packs (archived in the private `0xWhiteMage/Qwen4-35B-A3B-ThinkingCap-Kearuga-FITQ` repository).

## Artifact

- **Hugging Face (public):** `https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` @ `3040b071f8427bf843dc57010d3c8cbe4c60336b` (43 files, 63.84 GiB)
- **QuantMark submission:** `https://github.com/kindlingai/quantmark/pull/49` (`submissions/qwen4/kearuga/qwen4-kearuga-fitq2-5.70bpw.json` + `PUBLIC_THIRD_PARTY_FITQ_REPOS` allowlist entry)
- **Source:** `Qwen/Qwen4-35B-A3B` BF16 @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` (Apache-2.0)
- **Converter:** FITQ 2.0 (`fitq` 2.0.2, commit `d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`), `final_bpw` **5.70**
- **Container:** 20 safetensors shards + `fitq_manifest.json`, 33,164 tensors, `weights_sha256` `d8685f460c097c10…`, manifest signature `671d67e6…`, `fitq verify` PASS
- **Calibration:** FITQ bundled 7-domain v5 corpus (781 rows / 2,098,883 active tokens); zero QuantMark benchmark leakage
- **Width map:** sensitivity-driven auto width map (`allow_split: true`, sha256 `7b221ffe…`), `rot_in`/`rot_out` 128, FP32 row scales, block-128 dynamic A8 activation route

| Code | Bits | Tensors | Role |
|---|---:|---:|---|
| `fq6` | 6.00 | 12,090 | Routed-expert matrices (auto width map) |
| `fq5` | 5.00 | 8,390 | Routed-expert matrices (auto width map) |
| `fq4` | 4.00 | 527 | MTP layer-0 tensors |
| `plain8` | 8.00 | 393 | Dense attention / linear-attn / shared-expert / mixer / indexer / PLE projections & vision |
| `exact` | BF16 / FP32 | 976 | `embed_tokens`, `lm_head`, PLE n-gram table (host), norms, routers, gates, biases |

*(10,788 `signs` tensors are stored separately.)*

## Footprint

| Component | Size (GiB) |
|---|---:|
| Text decoder GPU weights | 24.82 |
| Vision encoder | 0.42 |
| MTP layer | 0.41 |
| **Total GPU weights** | **25.64** |
| Host-mapped PLE n-gram table (exact BF16) | 38.15 |
| **On-disk total (20 shards + manifest)** | **63.82** |

- **Effective decoder bpw (QuantMark):** **6.0838** (`8 × 24.82 GiB / 35,038,065,792` decoder params)
- **Total-footprint bpw:** **9.6476** (`8 × 63.82 GiB / 56,823,261,843` total params)
- **Host-offload lever:** `embed_tokens` BF16 = `248320 × 2048 × 2` = `1,017,118,720` B (0.947 GiB = **0.232 bpw** reduction if placed on host).

## Quality (QuantMark `fast_core`, 70 rows, 72,743 scored tokens)

| Metric | Value | Notes |
|---|---:|---|
| Official top-1 match rate (`topk_api_k20`) | **93.8867%** | 15th/162 incl. BF16 (14th quantized) on 2026-12-27 13:57Z snapshot; **+1.43 pt** over prior best FITQ (92.46%) and **+1.78 pt** over best FITQ2 (92.11%) |
| Official `macro_all_kl` (`topk_api_k20` lower bound) | **0.0174437** | Fidelity `98.2708%`, token-weighted KL `0.0197036` |
| Full-vocab harness `kl_mean` / `domain_macro` / `row_macro` | 0.0240279 / 0.0251807 / 0.0285621 | `fitq.eval` on the same 70 rows |
| Full-vocab top-1 / top-5 / domain-macro top-1 | 94.18% / 99.82% / 94.38% | `kl_p99` 0.31589 |

Per-domain official KL (top-20 lower bound): agentic 0.018393 · canary_legal 0.039110 · canary_literary 0.016892 · canary_scientific 0.017305 · canary_syslogs 0.010721 · code 0.015582 · multilingual 0.018924 · prose 0.015121 · realmark_sessions 0.012758 · reasoning 0.009632.

## Negative results — scale healing (kept for the record)

Both reversible scale-healing passes regressed on official `fast_core` top-1 and were **reverted byte-exact** (`weights_sha256` `d8685f46…`).

| Run | Recipe | Internal val KL | Official top-1 | Official `macro_all_kl` | Verdict |
|---|---|---:|---:|---:|---|
| Track B heal v1 | Default `lr=6e-4`, `batch=4`, 256/42 rows (GB10 resident, `ckpt=40/40L`, `micro_bs=1`, `peak_vram=39.34 GiB`, 57 min) | oscillated (+2.0% to −3.5%) | 93.887% → **93.762%** (−0.125 pt) | 0.017444 → 0.017582 | **REVERTED** |
| Track B heal v2 | `lr=1.5e-4`, `batch=8`, 512/84 rows (`default_calib.jsonl.gz`), 40 steps (3.1 h) | 0.019044 → 0.019018 (−0.136%) | 93.887% → **93.797%** (−0.090 pt) | 0.017444 → 0.017579 | **REVERTED** *(full-vocab KL mean −2.09%, macro −4.19%)* |

Note: on the separate ThinkingCap Track A control (`tc-fitq201`, ineligible for clean-base leaderboard), PC heal (`sm_89`, `torch._grouped_mm` disabled via monkeypatch, 7.55 h) improved official top-1 `93.322% → 93.473%` (+0.151 pt). Track A→B delta (+0.57 pt top-1; `realmark_sessions` KL `0.1031 → 0.0128`) confirmed the realmark tail was distillation-driven, not quantization.

## Credits & licenses

- Base model: `Qwen/Qwen4-35B-A3B` — Apache-2.0
- Quantization format/tooling: FITQ 2.0 — Apache-2.0 (spec CC BY 4.0)
- Benchmark: QuantMark (`kindlingai/quantmark`) — Apache-2.0
- Engine integrations: TensorFold (Apache-2.0), TandemEngine (AGPL-3.0), REXL3 (AGPL-3.0)
