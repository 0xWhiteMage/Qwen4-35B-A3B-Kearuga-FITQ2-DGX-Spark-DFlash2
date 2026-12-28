# TandemEngine recipe — Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw)

Adds a native FITQ 1.0/2.0 loader to TandemEngine's `qwen4_moe` path (`engine/models/qwen4_moe/fitq_loader.py`). Folder dispatch is automatic via `fitq_manifest.json` (FITQ 2.0) or `model.fitq` (FITQ 1.0) in `engine/models/qwen4_moe/names.py`.

- **Upstream PR:** [TandemLLM/TandemEngine#195](https://github.com/TandemLLM/TandemEngine/pull/195) (`0xWhiteMage/TandemLLM-kearuga:kearuga-qwen4-fitq2` @ `9f40480d`)
- **Status:** **`[PROVEN]`** CPU tests & golden guards (all 4 `0xBakeer` Spark boot review fixes applied); **`[UNTESTED]`** full-model GPU serving speed on this 5.70 bpw pack (queued for Spark GPU gate).

## Fetch the branch & pack

```sh
git clone https://github.com/0xWhiteMage/TandemLLM-kearuga.git
cd TandemLLM-kearuga
git checkout kearuga-qwen4-fitq2

hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
```

## Serve (turnkey optimized launcher)

```sh
TANDEM_DIR=./TandemLLM-kearuga \
PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
DRAFTER=dflash2 \
DRAFTER_DIR=./Qwen4-35B-A3B-Dflash2 \
DENSE_FMT=bf16 \
  bash scripts/serve_tandem.sh
```

Or run `server/app.py` directly:

```sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TANDEM_ENGINE_QWEN4_PLE_MODE=warm      # mmap host PLE table (auto coerces to warm)
export TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto   # repacks routed experts into MXFP8 banks
export TANDEM_ENGINE_QWEN4_DENSE_FMT=bf16     # or fp8 (upstream NVFP4 +55% lever; [UNTESTED] on FITQ2)
export TANDEM_ENGINE_QWEN4_HC_INT8=0          # DO NOT set 1 (3.5x worse KL, halved DFlash2 acceptance)
export TANDEM_ENGINE_QWEN4_DFLASH2_CKPT=./Qwen4-35B-A3B-Dflash2
export TANDEM_ENGINE_QWEN4_DFLASH2_TAP=hc_mean
export TANDEM_ENGINE_QWEN4_DFLASH2_PROJ=fp8
export TANDEM_ENGINE_QWEN4_DFLASH2_HEAD=nvfp4
export TANDEM_ENGINE_QWEN4_DFLASH2_TREE=auto
export TANDEM_ENGINE_QWEN4_MTP_DEPTH=0

python -u server/app.py \
  --model ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --drafter dflash2 \
  --vision off \
  --host 127.0.0.1 --port 8000 \
  --max-len 32768 --default-max-tokens 4096
```

### Optimization levers & PR `#195` (`9f40480d`) fixes

| Knob / Fix | Setting | Effect & status |
|---|---|---|
| **DFlash2 drafter** | `DRAFTER=dflash2`, `PROJ=fp8`, `HEAD=nvfp4`, `TREE=auto`, `TAP=hc_mean` | `[UPSTREAM]` on NVFP4: `99.4` code / `60.0` prose / `178.5` C8 tok/s (`0.0` max prob diff vs PyTorch); `[UNTESTED]` on FITQ2 |
| **Dense projections** | `TANDEM_ENGINE_QWEN4_DENSE_FMT=bf16\|fp8` | `bf16` preserves exact decoded weights; `fp8` lifted upstream NVFP4 plain decode `33.8 → 52.5 tok/s` (+55%, KL `0.0208`) — `[UNTESTED]` on FITQ2 |
| **HC mixers** | `TANDEM_ENGINE_QWEN4_HC_INT8=0` | **`[UPSTREAM]` KEEP `0`** (`1` degraded KL 3.5× and halved DFlash2 acceptance) |
| **Host PLE + graphs** | `TANDEM_ENGINE_QWEN4_PLE_MODE=warm` | PR `#195` `@ 9f40480d` auto-disables CUDA graphs before `self_check` when a FITQ 2.0 manifest has `exact` host PLE shards (avoids `.cpu().numpy()` capture crash) and places FITQ 1.0 `exact` tables on `device` |
| **KV cache** | `TANDEM_ENGINE_QWEN4_KV_FP8=0\|1` | Default `0` (BF16 QSA KV, 25 KiB/tok); `1` is opt-in for extended multi-lane context (`[UNTESTED]` on FITQ2) |
| **MTP fallback** | `DRAFTER=mtp`, `MTP_DEPTH=1` | PR `#195` `@ 9f40480d` fixes `mtp_head.py` to call `tools.k_sm121_mma.mxfp8_moe_sm121_decode` with `_decode_ws` on SM12x CUDA |
| **Vision default** | `--vision on` or `off` | PR `#195` `@ 9f40480d` returns no-op vision hooks for FITQ folders so default `--vision on` boots cleanly |
| **Shard safety & `/health`** | automatic in `#195` `@ 9f40480d` | Rejects `..`, absolute paths, and escaping symlinks in `meta.shards`; reports FITQ `loaded.notes` in `/health` `weights_info.format` |
| **Allocator** | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Reduces fragmentation during decode + MXFP8 repack |
| **Diagnostics** | `QWEN4_FITQ_TRACE=1` | Prints loader stage timings |

- **Experts & memory trade-off.** Routed experts are decoded from `fq5`/`fq6` and repacked into **MXFP8** banks (~38 GiB experts + 38.15 GiB host-mapped PLE + ~3 GiB dense ≈ 79 GiB on a 121 GiB GB10). This characterizes MXFP8-class VRAM/speed, not native 5/6-bit trellis kernels.

### Serving via `ops/start.sh`

`ops/use-profile.sh` expects `model.safetensors.index.json` / `model.safetensors` unless `QSE_WEIGHTS_FILES` is set:

```sh
QSE_WEIGHTS=qwen4-35b-a3b-fitq2-5.7bpw
QSE_WEIGHTS_HF=0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
QSE_WEIGHTS_DIR=/path/to/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
QSE_WEIGHTS_GB=24.82
QSE_WEIGHTS_FILES="fitq_manifest.json config.json tokenizer_config.json tiktoken.model"
QSE_MEM_NEED_GIB=<weights + PLE table + KV>
MEM_CEILING_GIB=<...>
MEM_PEAK_GIB=<...>
TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto
TANDEM_ENGINE_QWEN4_PLE_MODE=auto
TANDEM_ENGINE_QWEN4_HC_INT8=0
TANDEM_ENGINE_QWEN4_MTP_DEPTH=0
TANDEM_ENGINE_QWEN4_DFLASH2_CKPT=
. "${REPO}/ops/profiles/_qwen4.env"
QSE_ENGINE_FLAGS="--model ${QSE_WEIGHTS_DIR} --drafter mtp --vision off"
VISION=off
QSE_PACK_VISION=off
```

Fresh FITQ load (decode + MXFP8 repack) can exceed `ops/start.sh`'s 600 s `/health` timeout; direct `server/app.py` has no timeout.

## Tests & PR `#195` CI fix (`7a0cea9`)

```sh
python tests/test_qwen4_fitq_decode.py
python tests/test_qwen4_fitq2_decode.py
python tests/test_docs_site.py
python tests/test_docs_reference.py
python tests/test_script_suite.py
python tests/test_adapter_guards.py
python tests/test_memory_reclaim_bugs.py
```

Commit `7a0cea9` resolved all 7 `cpu suite` failures from `c59401de`:
- Reverted `engine/methods/serving/build.py` so `GOLDEN_V2` and the 4 unrelated adapters (`inkling2`, `lightonocr`, `minicpm5_moe`, `paddleocr_vl`) keep their original golden hashes.
- Updated `GOLDEN_FP4` in `tests/test_adapter_guards.py` only for `qwen4_moe`, `loop4hc_qwen4_moe`, and `hc_cascade_qwen4_moe`.
- Added `docs/qwen4-kearuga-fitq2.md` to `docs/README.md`.
- Added `sys.path` setup + `scriptmode.run(globals())` to both FITQ decode test files.
- Cleared `image_cache` before step 3 of `test_bug2_image_cache_registered_thread_safe_and_accounted` in `tests/test_memory_reclaim_bugs.py` so step 2 leftovers do not leak into the `memsplit.split` assertion.
