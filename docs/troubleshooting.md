# Troubleshooting

Real issues encountered during conversion, healing, evaluation, and serving of `Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw`, with exact fixes.

## TensorFold

### `cannot load pinned Qwen4 Ultra release tokenizer assets (FileNotFound)`
`zig build -Dgpu=spark` does **not** install the bundled tokenizer files into `zig-out/native/share/tensorfold/tokenizers/qwen4-ultra/`. Copy `tokenizer.json` (SHA-256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`) and `chat_template.jinja` (`33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0`) there (dereference symlinks if copying from an HF snapshot's `tokenizer-compat/` directory).

### Cold load takes 40+ minutes
TensorFold 1.4.10 hashes all 20 shards **single-threaded** before hashing all 33,164 entries in parallel (127.6 GiB read total). On a FUSE-mounted filesystem (~583 MB/s) this took **2,431 s**. Move the pack to local NVMe and apply [`ashhart/TensorFold#12324`](https://github.com/ashhart/TensorFold/pull/12324) (parallel shard SHA-256 verify).

### `zig build -Dgpu=spark -Dflashnext-qwen4-moe` refused
Do not pass `-Dflashnext-qwen4-moe`: FITQ 2.0 routes only through `families/qwen4`, and the `-Dgpu` product set rejects flags outside it.

### `Qwen4: MTP drafting is off … copied drafts remain`
Expected on the measured tree: TensorFold refuses FITQ-encoded MTP weights (`mtp.layers.0.mlp.experts.gate_up_proj`). Pass `--no-drafts` to silence the warning; for DFlash 2 drafting on FITQ targets, rebase onto upstream `#12043` (merged 2026-12-28).

### `TF_QWEN4_LAZY_MAPS=1` refused / `default context 8192`
`TF_QWEN4_LAZY_MAPS=1` is explicitly refused for FITQ 2.0. CUDA FITQ 2.0 defaults `--context` to `8192`; pass `--context 0` (trained window) or an explicit value (`65536`, `262144`).

### `tensorfold verify` has no pack-verify verb
Booting `tensorfold-native serve` exercises container verification; for standalone integrity checks run `python -m fitq.cli verify <pack>`.

## Conversion & `fitq heal`

### `RC=137` (OOM) during `fitq heal` on GB10 unified memory
`fitq heal`'s auto-planner picked `micro_bs=4, ckpt=21/40L` (`est_vram=97.0 GiB`), hitting a `memory.max=109.0 GiB` container cgroup cap. Pass:
```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  fitq heal ... --weight-mode resident --ckpt-every 1 --micro-bs 1 --eval-bs 2 --logit-chunk 256 --eval-every 10
```
That keeps `peak_vram` at **39.34 GiB** while staying in fast `resident` mode.

### `torch._grouped_mm` error on `sm_89` (RTX 4080)
On PyTorch 2.8, `hasattr(torch, "_grouped_mm")` is true even on `sm_89`, where the kernel requires `sm_90+`. Disable the attribute before calling `fitq heal` to trigger upstream's reference fallback (very slow: ~330 s/step vs ~37 s/step on GB10).

## TandemEngine

### `ops/use-profile.sh` fails `weights_ok` or `ops/start.sh` times out at 600 s
Set `QSE_WEIGHTS_FILES="fitq_manifest.json config.json tokenizer_config.json tiktoken.model"` in the profile, or launch `python -u server/app.py` directly (no 600 s `/health` timeout during decode + MXFP8 repack). Pass `--vision off` (`fitq_loader.py` skips `model.visual.*`).

## REXL3

### Refuses to boot bridged pack / slow first ~50 s
Pass `--allow-unvalidated-pack` (converted packs are not release-fingerprinted). For `--verify-pack`, generate `crc32.txt` with `rexl3-serve --print-crc32 --model "$OUT" > "$OUT/crc32.txt"`. First ~50 s after ready warms the 38.15 GiB `ngram_rows.safetensors` sidecar into page cache. Keep ≥ 150 GiB free during conversion.

## QuantMark

### `--check-hf` fails 401 / CI shows `action_required`
QuantMark requires the HF repo to be **public** (HTTP 200) and listed in `PUBLIC_THIRD_PARTY_FITQ_REPOS` (`render_card.py`). First-time fork PRs stay in `action_required` until a QuantMark maintainer approves the workflow run.
