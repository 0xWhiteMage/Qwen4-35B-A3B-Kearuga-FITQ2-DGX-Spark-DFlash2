#!/usr/bin/env python3
"""Score a candidate top-20 dump against the official QuantMark public fast_core teacher pack."""
import json, math, sys, os
from pathlib import Path
import numpy as np

REPO = Path("C:/kearuga-transit/quantmark-repo")
PACK = Path("C:/kearuga-transit/qm-teacher-pack-qwen4")
DUMP = Path(sys.argv[1] if len(sys.argv) > 1 else "C:/kearuga-transit/eval-t4-qm-fastcore-a16-qple-topk.npz")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "C:/kearuga-transit/qm-kearuga-t4-fastcore-official.json")
sys.path.insert(0, str(REPO))
from quant.kl_eval import community_eval as ce  # official bound implementation

manifest = json.loads((PACK / "manifest.json").read_text())
rows = json.loads((PACK / "public_rows.json").read_text())
tokens = np.load(PACK / "public_tokens.npy")
mask = np.load(PACK / "public_mask.npy").astype(bool)
t_ids = np.load(PACK / "teacher_topk_ids.npy")
t_lp = np.load(PACK / "teacher_topk_logprobs.npy")
t_tail = np.load(PACK / "teacher_tail_mass.npy")

d = np.load(DUMP)
c_lp = d["topk_lp"]
c_ids = d["topk_ids"]
dump_mask = d["score_mask"].astype(bool)
# Accept either (rows, 2047,...) or (rows, 2048,...) masks; scored positions are the first pred_len columns.
if dump_mask.shape != mask.shape:
    if dump_mask.ndim == 2 and dump_mask.shape[0] == mask.shape[0] and dump_mask.shape[1] >= mask.shape[1]:
        dump_mask = dump_mask[:, : mask.shape[1]]
    else:
        raise SystemExit(f"mask shape mismatch dump={dump_mask.shape} pack={mask.shape}")
if c_lp.shape[:2] != mask.shape or c_lp.shape[2] < t_ids.shape[2]:
    raise SystemExit(f"candidate shape mismatch {c_lp.shape} vs official {mask.shape}/{t_ids.shape}")
if not np.array_equal(dump_mask, mask):
    raise SystemExit("dump score mask differs from official public_mask")
print(f"official pack: rows={len(rows)} scored={int(mask.sum())} topk={t_ids.shape[2]} candidate={c_lp.shape}")

# Restrict to scored positions, row-major order.
pos = np.argwhere(mask)
cand_ids = c_ids[pos[:, 0], pos[:, 1], :]
cand_lp = c_lp[pos[:, 0], pos[:, 1], :].astype(np.float64)
teach_ids = t_ids[pos[:, 0], pos[:, 1], :]
teach_lp = t_lp[pos[:, 0], pos[:, 1], :].astype(np.float64)
teach_tail = t_tail[pos[:, 0], pos[:, 1]].astype(np.float64)

n, k = teach_ids.shape
s_lp = np.full((n, k), -np.inf, dtype=np.float64)
known = np.zeros((n, k), dtype=bool)
q_extra = np.zeros((n,), dtype=np.float64)
top1_hits = 0
for i in range(n):
    cmap = {int(cid): float(lp) for cid, lp in zip(cand_ids[i], cand_lp[i])}
    tset = set(int(x) for x in teach_ids[i])
    for j, tid in enumerate(teach_ids[i]):
        if int(tid) in cmap:
            known[i, j] = True
            s_lp[i, j] = cmap[int(tid)]
    q_extra[i] = sum(math.exp(float(lp)) for cid, lp in zip(cand_ids[i], cand_lp[i]) if int(cid) not in tset)
    top1_hits += int(int(cand_ids[i, 0]) == int(teach_ids[i, 0]))

kls = ce._compute_intersection_tail_kl_lower_bound(teach_lp, s_lp, teach_tail, known, q_extra)
t_probs = np.exp(teach_lp)
t_topk_sum = np.maximum(1e-300, t_probs.sum(axis=1))
t_known_sum = (t_probs * known).sum(axis=1)
topk_coverage_rate = float(known.mean())
topk_mass_coverage = float(np.clip(t_known_sum / t_topk_sum, 0.0, 1.0).mean())

by_domain = {}
ptr = 0
for di in sorted({r["domain"] for r in rows}):
    idxs = []
    for ri, r in enumerate(rows):
        if r["domain"] != di:
            continue
        npos = int(mask[ri].sum())
        idxs.extend(range(ptr, ptr + npos))
        ptr += npos
    vals = kls[np.asarray(idxs)]
    by_domain[di] = {
        "mean_kl": float(vals.mean()),
        "rows": sum(1 for r in rows if r["domain"] == di),
        "scored_tokens": int(len(idxs)),
        "is_canary": di.startswith("canary_"),
    }
assert ptr == n
macro_raw = float(np.mean([v["mean_kl"] for v in by_domain.values()]))
macro_rounded = float(np.mean([round(v["mean_kl"], 6) for v in by_domain.values()]))
fidelity = 100.0 * math.exp(-macro_raw)
res = {
    "schema_version": "kearuga-quantmark-fastcore/1",
    "teacher_pack": str(PACK),
    "teacher_repo": manifest["teacher_repo"],
    "teacher_revision": manifest["teacher_revision"],
    "teacher_dtype": manifest["teacher_dtype"],
    "split": manifest["split"],
    "scoring_mode": "topk_lower_bound",
    "kl_mode": f"topk_api_k{k}",
    "topk_k": int(k),
    "tail_bound_method": ce.TAIL_BOUND_METHOD,
    "scored_tokens": int(n),
    "macro_all_kl": macro_raw,
    "macro_all_kl_rounded_domains": macro_rounded,
    "fidelity_pct": fidelity,
    "token_weighted_kl_mean": float(kls.mean()),
    "top1_match_rate": float(top1_hits / n),
    "topk_coverage_rate": topk_coverage_rate,
    "topk_mass_coverage": topk_mass_coverage,
    "by_domain": by_domain,
}
OUT.write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "by_domain"}, indent=2))
for dom, v in sorted(by_domain.items()):
    print(f"  {dom:20s} kl={v['mean_kl']:.6f} tokens={v['scored_tokens']}")
