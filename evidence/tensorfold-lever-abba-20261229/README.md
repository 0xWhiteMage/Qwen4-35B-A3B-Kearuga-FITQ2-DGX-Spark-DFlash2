# TensorFold lever ABBA and post-concurrency probe evidence (2026-12-29)

This directory archives the first end-to-end CUDA lever measurements for the
Qwen4-35B-A3B Kearuga FITQ2 serving branch, plus the minimal post-concurrency
failure probes that explain why the harness orders exactness before the C4
workload.

## Exact software and model pins

- First-run TensorFold serving branch/binary: `457ccfbbfe5dc8210e23a1576bf518abbe1a2f29`
  (`serve/kearuga-qwen4-fitq2-dflash2`, based on upstream `b4761efc0b3eb044d9c5c01f0d205a9941c9683a`).
- FP8-pruned prototype/serving head after validation: `a17aaab15ade21a80a2737fff70022d68b2df993`
  (`Quantize the pruned Qwen4 DFlash2 head`; now the head of `serve/kearuga-qwen4-fitq2-dflash2`).
- Pristine first-run serving binary SHA-256: `c3ee1fbfbc62569254f0afd291b198fa19e9abceb928fe821ebf166d68c86cff`.
- FP8-pruned second-run binary SHA-256: `9b455dfbaa3f244bdc577276b94af85a8d9c23b7014a0e2a61086b2a398074ca`.
- Diagnostic logging binary SHA-256: `4adc845ba79570aad20ac05f24b1f1086b75cc851902258f5a69dc408727d292`.
  It differs only in temporary error-path logging in `state.zig`, `cuda_draw.zig`,
  `engine.zig`, and `lanes_adapter.zig`; it was used for `probe-c4post-diag-*`, not for the first ABBA table.
- Lever harness commits: first run `3697db948254e70a55267fd6aa0806b091b4deb4`;
  FP8-pruned run `cfe47dfe1dcdd0e7feb522484494179f803b6b29`.
- Target: `0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw` revision
  `5a176f10fa0fec3be70a9566789ceb372b9ba26f`.
- Drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` revision
  `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, downloaded tree SHA-256
  `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
- Pod: one rented GB10 (`eager-orbit-6e`), port 8899, one server at a time.

The harness boots each arm with cuBLASLt and the 98,592-row pruned BF16 head
enabled. FP8 arms set `TF_QWEN4_DFLASH_FP8=1`; suffix arms set
`TF_INDEXED_SUFFIX=1` with vote/edit-copy disabled. Exactness is the server-hash
comparison of a drafted request against the same greedy request with
`draft:false`. In the small probe JSON files, `sha` is instead the client-side
hash of decoded text; those probe hashes are comparable to each other but are not
the same hash function as the server's committed-token hash.

## First ABBA result (`results/lever-abba-data`)

Boot order was `base fp8 suffix fp8_suffix fp8_suffix suffix fp8 base`.
Every boot's exactness check passed: drafted committed-token hash
`5d396d047e07` equaled the `draft:false` hash.

| arm | load s mean | exact | code_off tok/s | prose_off | json_off | copy_repeat_off | C4 aggregate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| base | 37.6 | yes | 105.23 | 68.37 | 77.97 | 227.45 | 110.98 |
| fp8 | 39.6 | yes | 103.77 | 69.07 | 78.94 | 221.57 | 111.84 |
| suffix | 41.8 | yes | 108.27 | 69.84 | 76.75 | 220.20 | 112.22 |
| fp8_suffix | 42.0 | yes | 105.68 | 68.51 | 78.44 | 221.21 | 112.91 |

Interpretation caveats:

1. **The first FP8 prototype uses a full-vocabulary FP8 head.** Because the
   harness baseline already uses the 98,592-row pruned BF16 head, this is not a
   like-for-like head comparison: full-vocab FP8 is approximately 1.33× the
   bytes of pruned BF16. The FP8 layers are quantized, but the head comparison is
   unfavorable to FP8. Treat this run as a wiring/end-to-end prototype, not as a
   final verdict on an FP8-pruned head.
2. **The boot order is exactly palindromic.** Base occupies both endpoint
   positions. `copy_repeat_off` is high only at those endpoints (about 227.5)
   while every middle-position arm is about 220–222, so position/order noise is
   confounded with any lever cost. Time-interpolated positional analysis still
   showed copy_repeat near −3% for non-base arms, but this is not strong enough
   evidence to claim a lever regression.
3. **C4 effects are near noise.** Suffix arms do raise accepted/proposed counts
   in the width-one-heavy C4 rounds, but aggregate speed changes are only about
   +1–2%, and the post-C4 latent failure documented below makes C4 a tainted
   measurement cell.
4. No lever is adopted as a default from this evidence.

## FP8-pruned ABBA result (`results/lever-abba-fp8pruned`)

The second run used the FP8-pruned prototype binary at commit `a17aaab15` and a
deliberately non-palindromic order:
`fp8 base fp8_suffix suffix suffix fp8_suffix base fp8`. Its server boots confirm
`Qwen4 DFlash2 pruned draft head: 98592/248320 rows FP8`, so this is the intended
like-for-like successor to the first run's full-vocabulary FP8 prototype. Every
boot again passed exactness (`5d396d047e07` on both drafted and `draft:false`).

| arm | load s mean | exact | code_off tok/s | prose_off | json_off | copy_repeat_off | C4 aggregate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| base | 42.0 | yes | 107.54 | 68.47 | 78.27 | 225.37 | 111.31 |
| fp8 | 42.0 | yes | 113.55 | 73.66 | 82.33 | 234.32 | 112.32 |
| suffix | 42.1 | yes | 106.09 | 69.20 | 78.72 | 215.98 | 112.55 |
| fp8_suffix | 42.0 | yes | 111.12 | 73.79 | 83.11 | 223.69 | 113.59 |

Mean ratios against base: FP8-pruned `code ×1.056`, `prose ×1.076`,
`json ×1.052`, `copy ×1.040`, `C4 ×1.009`; suffix-alone `copy ×0.958` with
otherwise noise-level serial effects; FP8+suffix `code ×1.033`,
`prose ×1.078`, `json ×1.062`, `copy ×0.993`, `C4 ×1.021`.

`positional-analysis.md` interpolates the two base controls at positions 1 and
6. FP8-suffix interior positions retain code gains of ×1.024/×1.043, prose gains
of ×1.074/×1.081, JSON gains of ×1.048/×1.076, and C4 gains of ×1.018/×1.023.
FP8-only occupies both endpoint positions, so the interpolation deliberately
assigns it no corrected ratio; however, its two endpoint measurements are
consistent with each other (code 115.03/112.06, prose 74.21/73.12, copy
234.01/234.63) and both are clearly above both base controls. This is stronger
evidence than the first run, but still a one-machine/one-harness prototype
result rather than a statistically comprehensive benchmark.

Consequences:

1. **FP8-pruned is a real serial-speed lever in this evidence** and is now the
   serving branch head. Keep it available as an opt-in prototype; do not present
   it as an upstream-endorsed default yet. Admission accounting remains
   conservative and the implementation has not been proposed upstream.
2. **Suffix drafting is not adopted.** It improves some acceptance counts and
   slightly helps C4, but the second run shows a consistent copy-repeat cost
   (×0.953/×0.964 position-corrected for suffix-alone) and no consistent serial
   win. FP8+suffix may be useful when C4/prose/JSON matter more than copy-heavy
   workloads, but the evidence is not strong enough for a default.
3. **Lever 2 remains assessed-not-implemented**; see
   `docs/tensorfold-lever2-cuda-graph-assessment.md`.

## Post-C4 and long-prefill failure probes

The first harness attempt failed when the exactness draft followed a long,
drafted four-stream concurrency cell. The valid probes in this directory
establish:

- `probe-c4post-c1v98`: long drafted C4 completes all 4×256 tokens; post-C4
  nodraft passes with 128 tokens and hash `9a61e09eeb936efd`; post-C4 draft
  fails with zero completion tokens and the sticky server error
  `Qwen4 stopped after a device failure; restart the engine`.
- `probe-c4post-c0v0`: the same failure occurs with
  `TF_QWEN4_DFLASH_CUBLAS=0 TF_QWEN4_DFLASH_VOCAB=0`, so it is not caused by the
  cuBLASLt or pruned-vocabulary opt-ins.
- `probe-c4post-draftfirst`: a drafted request immediately after long drafted
  C4 also fails, so reuse of a prior nodraft exactness request is not required.
- `probe-c4post-c4nodraft-v2`: long **non-drafted** C4 followed by nodraft and
  drafted requests passes completely. Non-drafted concurrency does not poison
  later drafting.
- `probe-c4post-drafted-noprices`: omitting the pricing environment still fails
  after long drafted C4. The issue is not solely the priced/shared-head path,
  although timing nondeterminism remains possible.
- `probe-c4post-diag-c1v98`: with the diagnostic logging binary, the first
  concrete lower-level error is
  `qwen4 prefill forward failed: Qwen4ProjectionShape filled=48 end=319 prompt=319`.
  No state-keep refusal, invalid draw token, drain failure, or CUDA sticky error
  appears before it.
- `probe-c4post-diag-t64`: when the drafted C4 requests generate only 64 tokens
  each, the same post sequence passes: post-C4 nodraft and post-C4 draft both
  return 128 tokens with hash `9a61e09eeb936efd`.
- `probe-longprompt-nodraftfirst`: on a fresh boot using the diagnostic binary,
  even a **non-drafted** 1,082-token prompt fails during the first prefill:
  `qwen4 prefill forward failed: Qwen4ProjectionShape filled=0 end=1077 prompt=1082`.
  The engine then becomes sticky-unavailable. This proves a general long/wide
  prefill defect in the integrated FITQ2 serving path, independent of drafting
  and of prompt-cache reuse. It does not identify the exact matrix or row-count
  threshold, but it means the post-C4 sequence is best read as one way to reach
  a long continuation prefill, not as proof of draft-state corruption.

The evidence therefore points first to a long/wide-prefill projection defect.
Drafted long C4 makes that defect visible in a later cache-continuation pass;
concurrency alone, the opt-in projections, drafting itself, and permanent CUDA
device corruption are not sufficient explanations.

Root-cause follow-up (2026-12-31): the defect was statically traced to the FITQ
paired-expert overlap path projecting the exact-BF16 n=1 shared-expert gate at
the full wide-prefill row count, bypassing the runtime's 128-row slicing; the
narrow-projection fast path that could otherwise carry it exists in no kernel
module. A candidate fix (chunking that one projection so every piece executes
the <=128-row path already used by all short-chunk traffic) is commit
`a43287ac5c` on `integrate/serve-upstream-20261230`. It is compile- and
host-test-verified only and **not yet GPU-validated**; none of the probe
conclusions above change. Update (same day): **GPU-validated on a GB10 pod** — wide prefill passes at
every width up to multi-chunk 2305-token prompts (pre-fix fatal above 128
rows), drafted and non-drafted, with a 96-token exact match and a passing C4
concurrent wide-prefill smoke. Full run artifacts are in
`probe-rowthresh-validation/`; probes: `probe-row-threshold-pod.sh`,
`probe-exactness-extended-pod.sh` (both use cache-defeating unique nonces).

`probe-c4post-c4nodraft` (without `-v2`) is omitted from this public evidence
set because its attempted nodraft edit did not actually add `draft:false`; it is
malformed evidence.

The harness workaround is deliberate: exactness runs after the serial workloads
and **before** C4. This preserves the workload measurements and avoids the
latent post-C4 failure. `POST /v1/prompt_cache/flush` is not a valid workaround;
in `results/probe-bisect`, flushing before C4 made drafted C4 requests fail
immediately.

## Inventory

- `results/lever-abba-data`: complete first valid ABBA run, per-boot JSON,
  server logs, client logs, environment, generated `summary.md/json`, and
  `positional-analysis.md` from `scripts/tf_lever_positional.py`.
- `results/lever-abba-fp8pruned`: complete non-palindromic FP8-pruned ABBA run,
  including generated `summary.md/json` and `positional-analysis.md`.
- `results/lever-abba-data-failed1`: incomplete first attempt in which the
  post-C4 exactness draft failed.
- `results/probe-order-fresh`, `probe-cache-sequence`, `probe-bisect`,
  `probe-bisect-noflush`: ordering/cache probes used to isolate the failure.
- `results/probe-c4post-*`: the valid minimal post-C4 reproductions described
  above.
- `results/probe-longprompt-*`: fresh-boot long-prompt discriminator probes.
- `lever-abba-run2.log`: driver log for the complete first ABBA run.
- `lever-abba-fp8pruned.log`, `run-lever-abba-fp8pruned.sh`: driver log and
  runner for the FP8-pruned ABBA.
- `build-fp8pruned.log`, `build-fp8pruned-status.txt`, `build-fp8-pruned-pod.sh`:
  exact FP8-pruned build evidence.
- `diagnostic-instrumentation.diff`: temporary logging-only source diff used to
  build the diagnostic binary. It was reverted and is not part of the serving branch.
- `exact-binary-receipt.txt`: exact binary/source/model receipt for the PR and
  first-run serving binaries.
- `final-binary-receipt.txt`: exact pristine, diagnostic, and FP8-pruned binary
  hashes plus source/harness heads at final archival time.
