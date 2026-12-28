# TandemEngine recipe — Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw)

Adds a native FITQ 1.0/2.0 loader to TandemEngine's `qwen4_moe` path (`engine/models/qwen4_moe/fitq_loader.py`). Folder dispatch is automatic via `fitq_manifest.json` (FITQ 2.0) or `model.fitq` (FITQ 1.0) in `engine/models/qwen4_moe/names.py`.

- **Upstream PR:** [TandemLLM/TandemEngine#195](https://github.com/TandemLLM/TandemEngine/pull/195) (`0xWhiteMage/TandemLLM-kearuga:kearuga-qwen4-fitq2` @ `7a0cea9`)
- **Status:** **`[PROVEN]`** CPU tests & golden guards; **`[UNTESTED]`** full-model serving speed on this 5.70 bpw pack.

## Fetch the branch & pack

```sh
git clone https://github.com/0xWhiteMage/TandemLLM-kearuga.git
cd TandemLLM-kearuga
git checkout kearuga-qwen4-fitq2

hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
```

## Serve (direct process)

```sh
export TANDEM_ENGINE_QWEN4_PLE_MODE=warm      # mmap host PLE table (auto coerces to warm)
export TANDEM_ENGINE_QWEN4_EXPERTS_FMT=auto   # repacks routed experts into MXFP8 banks
export TANDEM_ENGINE_QWEN4_HC_INT8=0

python -u server/app.py \
  --model ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --drafter mtp \
  --vision off \
  --host 127.0.0.1 --port 8000 \
  --max-len 32768 --default-max-tokens 4096
```

- **Experts & memory trade-off.** Routed experts are decoded from `fq5`/`fq6` and repacked into **MXFP8** banks (~38 GiB experts + 38.15 GiB host-mapped PLE + ~3 GiB dense ≈ 79 GiB on a 121 GiB GB10). This characterizes MXFP8-class VRAM/speed, not native 5/6-bit trellis kernels.
- **PLE table.** Exact BF16 records load into `ShardedSafetensorsNGramTable` (`warm` mmaps read-only in host page cache).
- **MTP / DFlash2.** MTP layer-0 is wired (`c030685a`): set `TANDEM_ENGINE_QWEN4_DFLASH2_CKPT=""` and `TANDEM_ENGINE_QWEN4_MTP_DEPTH=1` with `--drafter mtp`. Stock `--drafter dflash2` uses Tandem's HF safetensors drafter loader.
- **Vision.** Pass `--vision off`; `fitq_loader.py` skips `model.visual.*` (`has_vision=False`).
- **Diagnostics.** `QWEN4_FITQ_TRACE=1` prints loader stage timings.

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
