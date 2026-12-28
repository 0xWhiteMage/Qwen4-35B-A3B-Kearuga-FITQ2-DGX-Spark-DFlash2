# TensorFold recipe — Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw)

Serves **[0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** natively through TensorFold's `families/qwen4` backend on CUDA (DGX Spark GB10 / `sm_121`) or Metal. No flag selects FITQ 2.0 — TensorFold detects it from `fitq_manifest.json` and `config.json` (`quantization_config.quant_method == "fitq"`).

- **Parallel shard verify PR:** [ashhart/TensorFold#12324](https://github.com/ashhart/TensorFold/pull/12324) (`0xWhiteMage/TensorFold:perf/fitq2-parallel-shard-verify` @ `386bc96d5`)
- **Draft Qwen4 FITQ 2.0 PR:** [ashhart/TensorFold#12327](https://github.com/ashhart/TensorFold/pull/12327) (`0xWhiteMage/TensorFold:kearuga-qwen4-fitq2` @ `a88dee86`, all 600-line & lean checks clean)
- **Related upstream:** [#11417](https://github.com/ashhart/TensorFold/issues/11417#issuecomment-8141165433) (FITQ 2.0 stack & A8 policy gate), `#12043` (merged 2026-12-28: DFlash2 `--drafter` on FITQ targets), `#12149` (merged: vectorized FITQ2 decode/FWHT)

## Build

Requires **Zig 0.17.0** (`.zig-version`) and **CUDA 13 `nvcc`**:

```sh
git clone https://github.com/0xWhiteMage/TensorFold.git
cd TensorFold
git checkout kearuga-qwen4-fitq2
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc
# -> zig-out/native/bin/tensorfold-native
```

Do **not** pass `-Dflashnext-qwen4-moe`: FITQ 2.0 routes only through `families/qwen4`, and the `-Dgpu` product set refuses that flag.

## Fetch the pack

```sh
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
python -m fitq.cli verify ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
```

## Serve (measured baseline, plain decode)

```sh
zig-out/native/bin/tensorfold-native serve ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --name kearuga-fitq2 \
  --parallel 1 \
  --context 8192 \
  --temperature 0 \
  --no-drafts
```

- **Context.** Default for FITQ 2.0 on CUDA is `8192`; pass `--context 0` for trained context or an explicit window (`65536`, `262144`).
- **Drafts / DFlash2.** On the measured tree, MTP drafting is refused for FITQ (`MTP drafting is off … copied drafts remain`), so `--no-drafts` keeps logs clean. Upstream **`#12043`** (merged 2026-12-28) enables `--drafter` (DFlash2) on FITQ targets — re-test with a DFlash2 drafter after rebasing.
- **Tokenizer asset gotcha.** `zig build -Dgpu=spark` does **not** install `share/tensorfold/tokenizers/qwen4-ultra/{tokenizer.json,chat_template.jinja}`. On a source build that hits `FileNotFound`, copy those two files (matching SHA-256 `acfb8b5f…83262e` and `33d8fe1c…eb958e0`) into `zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/`.
- **Optional env vars.** No FITQ-specific env var is required. `TF_QWEN4_FUSED_ARGMAX=1`, `TF_QWEN4_PLE_HOST_MIB=N`, `TF_QWEN4_PROFILE=N`. **`TF_QWEN4_LAZY_MAPS=1` is refused** for FITQ 2.0.
- **Grammar.** Build `zig build grammar -Dxgrammar=DIR` (xgrammar v0.2.8) if you need `libtfgrammar.so` for structured output / `tool_choice: "required"`.

## Measured on one GB10 (`[PROVEN]`, 2026-12-27)

TensorFold 1.4.10 CUDA, plain decode (`--no-drafts`, `accepted=0/0`, default context `8192`, 57 lanes), load `2,431.0 s` (serial SHA-256 over FUSE; addressed by `#12324` + local NVMe). `tensorfold bench` (seed `20261220`, greedy, 128 output tokens, thinking off):

- `tg128`: **32.097 tok/s**, TTFT **525.5 ms**, ITL p50 **30.47 ms** / p95 **35.59 ms**
- Concurrency c=1: **28.95 tok/s** aggregate (32.48 per-stream, TTFT p50 502.9 ms)
- Concurrency c=4: **69.70 tok/s** aggregate (19.30 per-stream, TTFT p50 752.8 / p95 1,276.3 ms, e2e p50 7.34 s), 4/4 ok

Receipts: [../../benchmarks/tf-bench-decode.json](../../benchmarks/tf-bench-decode.json), [../../benchmarks/tf-bench-conc.json](../../benchmarks/tf-bench-conc.json), [../../benchmarks/tf-health.json](../../benchmarks/tf-health.json).

## PR `#12327` verification notes

- Commit `a88dee86` brought `build.zig` (600), `engine.zig` (599), `metal_gpu.zig` (599), and `metal_gpu_fast.zig` (463) within the 600-line rule (`zig/build/metal_fitq2_host.zig`, `metal_gpu_fitq2.zig`, `metal_gpu_loop4hc.zig`).
- `pr_check.py --base d6ade12a… --pr 12327`: 0 errors, 3 inherited warnings.
- Host test suites green on Zig 0.17.0 (`test-fitq-host`, `test-fitq2-host`, `test-metal-fitq*-host`, `test-qwen4-cuda-fitq-host`, `test-qwen4-metal-admission-host`, `test-qwen4-int8-prefill-host`, `test-qwen4-host`).
- Open maintainer policy gate (`#11417`): clarify whether extending main's existing FITQ 1.0 A8 activation pipeline is accepted before taking `#12327` out of draft.
