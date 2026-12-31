# TensorFold lever 2 assessment: CUDA graphs for DFlash2 verify widths 2–8

Status: **not implemented**. This is an evidence-backed scope decision, not a claim that CUDA graphing is impossible.

The existing CUDA graph implementation (`zig/src/families/qwen4/cuda_decode_graph.zig`) is deliberately narrow: it caches keyed **single-token, single-stream** decode forwards. It refuses exactly the configuration DFlash2 needs:

```zig
if (e.trace != null or e.gpu.profile != null or e.loop4hc != null or e.hc_cascade != null or e.features) return false;
if (slot.state.vision != null or e.c.hidden != 2048 or e.c.streams != 4 or e.c.ple_count > 1) return false;
```

`e.features` is enabled whenever target hidden/tap planes are retained for DFlash2, so even a width-1 verification forward is outside the current fast path. Widths 2–8 add further structural work.

## Required pieces missing today

1. **Multi-row input staging.** The M=1 graph prepares one fixed device embedding row, one fixed PLE row, and one scalar position through `DecodeGraph.prepare`. Multi-row verification needs rows of embeddings, PLE rows, positions, and per-item segment boundaries staged into fixed device buffers before replay.
2. **Feature-ring capture.** `draft_ring.zig`'s keeper copies tap planes into per-slot rings at `(base_pos + row) % featureRows()`. Those destinations change every round and can wrap in two pieces. A CUDA graph cannot encode position-dependent destination offsets unless they are keyed or redirected through fixed intermediate planes.
3. **State topology and rollback.** The M=1 key includes slot buffer, parity, sparse/dense QSA geometry, chunks, output buffer and output offset. Multi-row verification also depends on tokens-per-item, position vectors, KV/GDN state admission, and rejected-draft rollback. Width alone is not a sufficient cache key.
4. **Output selection.** Verification rows are variable and only selected rows are copied/encoded. Baking row selection into a graph requires fixed-width, fixed-selection topologies or post-replay copies wide enough not to erase the benefit.
5. **Capture cost and memory.** Correctly keying by width 2–8, slot/state topology, ring phase, output mode and batch composition creates many graphs. Capturing and retaining them costs startup time and device memory; the benefit must exceed the existing ungraphed launch overhead.
6. **PDL/stream-order interactions.** The forward currently interleaves ordinary kernels, backend copies, feature-ring writes, host preparation, `after.encode`, and submit/completion handling. A correct implementation must preserve TensorFold's uncertainty/completion rules, not merely make replay work in a smoke test.

## Prototype conclusion

A narrow width-keyed prototype would first need fixed multi-row input staging and fixed intermediate feature planes, then post-replay copies into the rings. That is a substantial engine change with correctness risk in exactly the state rollback path speculative decoding depends on. It is not credible to implement and validate within the short rented-pod benchmark window alongside levers 1 and 3.

The useful next experiment is therefore not a blind width-2 graph. It is a measurement of how much time DFlash2 verification spends in launch overhead versus kernels/copies on GB10. If launch overhead is small, lever 2 is low-value regardless of implementation complexity. If it is large, the safest first slice is **width-1 verification with features**, because the existing M=1 machinery already solves most input staging; multi-row widths 2–8 should follow only after that slice is exact.

## 2026-12-31 update: upstream built it; captures collide under multi-lane drafted traffic

Upstream implemented exactly this machinery in `87008ee0e8` (keyed decode graphs w=1..8
verify + PLE readahead overlap) plus `fcbacc2d84`/`ebdb736e98`, cherry-picked onto our
serving branch as `integrate/decode-remerge-20261231` (`a75e6a753b`). Device results
on GB10: exactness cross-binary PASS; decode −4.6% (inside noise; capture-attempt
overhead, not execution regression — eager fallback is the pre-existing path). Verify-width
captures **fail with `UnownedCaptureSource` whenever the drafter is active**
(bisect: cuBLASLt and vocab trim exonerated; no-drafter boots capture cleanly).
Error semantics: a capture is already active on the same driver/context/stream —
concurrent width-keyed capture attempts across 4 lanes collide and starve under
homogeneous traffic. Next: `--parallel 1` collision test; if confirmed, upstream
issue/PR for capture serialization. Full evidence: Kearuga repo
`evidence/research/decode-remerge-results-20261231.md` (+ `remerge-evidence-20261231/`).
