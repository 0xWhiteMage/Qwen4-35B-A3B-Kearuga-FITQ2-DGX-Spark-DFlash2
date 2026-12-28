# 📜 Changelog

All notable releases, measurements, PR milestones, and negative results for **Qwen4-35B-A3B Kearuga FITQ 2.0** are recorded here.

---

## [v0.1.0] - 2026-12-28

### 🎉 Unified Recipe Repo & Upstream PRs
* **Consolidated into `Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2`:** merged the three separate private engine recipe repos (`TensorFold-kearuga-fitq2`, `TandemLLM-kearuga-fitq2`, `REXL3-kearuga-fitq2`) into one repo with `README.md`, `INSIGHTS.md`, `CHANGELOG.md`, `summary.md`, `THIRD_PARTY_NOTICES.md`, `docs/`, `benchmarks/`, and sanitized `scripts/`.
* **Layout polish:** added `.gitattributes` (LF enforcement), `docs/troubleshooting.md`, per-domain QuantMark table, reproducibility-boundaries table, and license-boundary notices matching our earlier DGX Spark recipe repositories.
* **TandemEngine [`#195`](https://github.com/TandemLLM/TandemEngine/pull/195) (`7a0cea9`):** fixed all 7 `cpu suite` failures — reverted `engine/methods/serving/build.py` (restoring `GOLDEN_V2` and 4 unrelated adapter hashes), updated `GOLDEN_FP4` only for the 3 Qwen4-family adapters, indexed `docs/qwen4-kearuga-fitq2.md` in `docs/README.md`, added `sys.path` + `scriptmode.run(globals())` to both FITQ decode test files, and cleared `image_cache` before step 3 in `test_memory_reclaim_bugs.py::test_bug2`.
* **TensorFold [`#12327`](https://github.com/ashhart/TensorFold/pull/12327) (`a88dee86`):** brought `build.zig` (600), `engine.zig` (599), `metal_gpu.zig` (599), and `metal_gpu_fast.zig` (463) within the 600-line limit (`pr_check.py` 0 errors, 3 inherited warnings).
* **TensorFold [`#12324`](https://github.com/ashhart/TensorFold/pull/12324) (`386bc96d5`):** opened standalone parallel shard SHA-256 verification PR.
* **REXL3 [`#272`](https://github.com/REXL3/REXL3/issues/272), [`#273`](https://github.com/REXL3/REXL3/pull/273), [`#274`](https://github.com/REXL3/REXL3/pull/274):** split bridge tools and recipe doc into separate PRs with a linked issue (>400 lines).

### 🌐 Public Release & QuantMark Submission
* **Hugging Face flipped PUBLIC:** `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` @ `3040b071f8427bf843dc57010d3c8cbe4c60336b` (43 files, 63.84 GiB, unauthenticated API HTTP 200). Earlier private commits: `584553c7` (initial upload), `bf1b7d34` (after verification fixes: macro-KL label, total bpw 9.65, effective bpw 6.0838, `pipeline_tag: image-text-to-text`, credits/licenses).
* **QuantMark PR opened:** [`kindlingai/quantmark#49`](https://github.com/kindlingai/quantmark/pull/49) (`635e3fa` on `86f2382`): adds `submissions/qwen4/kearuga/qwen4-kearuga-fitq2-5.70bpw.json` + `PUBLIC_THIRD_PARTY_FITQ_REPOS` allowlist entry. Local `validate --check-hf` & leaderboard preview PASS; remote CI awaiting maintainer workflow approval (`action_required`).

---

## [2026-12-27] - Conversion, Evaluation, Heal Negatives & GB10 Baseline

### 📦 Track B Clean-Base Conversion & Official Scoring
* Converted `Qwen/Qwen4-35B-A3B` (`c93e56b8…`) with FITQ 2.0.2 (`d39814ec…`) to `final_bpw` **5.70** (20 shards, 33,164 tensors, `weights_sha256` `d8685f46…`, `fitq verify` PASS) in 5.35 h on one Lium GB10 pod.
* QuantMark `fast_core` (70 rows, 72,743 scored tokens, `topk_api_k20` lower bound): **top-1 93.887%**, **`macro_all_kl` 0.017444**, **fidelity 98.27%** — best FITQ/FITQ 2.0 arm (+1.43 pt over prior best FITQ).
* Full-vocab `fitq.eval` harness (same 70 rows, BF16 compute): `kl_mean` 0.024028, domain-macro 0.025181, row-macro 0.028562, top-1 94.18%, top-5 99.82%, `kl_p99` 0.31589.
* Deleted two obsolete private FITQ 1.0 HF repos (`kxl3-qwen4-v10-fitq`, `Qwen4-35B-A3B-ThinkingCap-Kearuga-FITQ`) after archiving their metadata to clear the 100 GB private quota.

### 🚫 Scale Healing Negative Results (Reverted Byte-Exact)
* **Track B heal v1** (`lr=6e-4`, `batch=4`, 256/42 rows; fixed `RC=137` cgroup OOM via `--weight-mode resident --ckpt-every 1 --micro-bs 1 --eval-bs 2 --logit-chunk 256`): official top-1 `93.887% → 93.762%` (−0.125 pt) → **reverted**.
* **Track B heal v2** (`lr=1.5e-4`, `batch=8`, 512/84 rows, 40 steps): full-vocab KL mean −2.09% / macro −4.19%, yet official top-1 `93.887% → 93.797%` (−0.090 pt) → **reverted**.
* **Track A control** (`tc-fitq201`, ThinkingCap, ineligible for clean-base leaderboard): PC `sm_89` heal (`torch._grouped_mm` fallback) improved official top-1 `93.322% → 93.473%` (+0.151 pt). Track A→B delta confirmed `realmark_sessions` KL `0.1031 → 0.0128` was distillation-driven.

### ⚡ TensorFold 1.4.10 GB10 Boot & Baseline
* Resolved first-boot `FileNotFound` by installing the pinned `qwen4-ultra` tokenizer assets (`acfb8b5f…83262e`).
* Second boot reached `HEALTH_OK` in **2,431.0 s** (serial shard SHA-256 over FUSE); smoke returned `"OK"`.
* `tensorfold bench` (seed `20261220`, greedy, 128 tokens, thinking off, `--no-drafts`): `tg128` **32.097 tok/s** (TTFT 525.5 ms, ITL p50 30.47 ms); c=1 agg 28.95 tok/s; **c=4 agg 69.70 tok/s** (4/4 ok).
* Pod terminated (`lium ps` clean; pod total billed $7.77).
