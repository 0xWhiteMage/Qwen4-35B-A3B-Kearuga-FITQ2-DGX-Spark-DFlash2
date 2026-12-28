#!/usr/bin/env python3
"""Run fitq2 eval on QuantMark fast_core while dumping top-20 logprobs/IDs for score_quantmark_official.py.

Leaves /home/user/fitq2-conv2 completely unmodified.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.environ.get("FITQ_REPO", "/home/user/fitq2-conv2"))
import fitq.eval as fe  # noqa: E402
from fitq.eval import (  # noqa: E402
    EvalError,
    _compute_logit_tensors,
    _extract_flip_records,
    _rescale_a8_activation,
    _run_final,
    _with_module_overrides,
    quantize_activation_a8,
)

TOPK_DUMP = os.environ.get("FITQ_EVAL_TOPK_DUMP", "").strip()
_DUMPED_ONCE = False


def _score_logit_pair_with_topk(
    arch,
    h_ref,
    h_cmp,
    ids,
    score_mask,
    score_mask_np,
    ref_head,
    cmp_head,
    *,
    eff_bs,
    logit_chunk,
    dev,
    row_lens=None,
    cmp_head_u=None,
    cmp_head_a8_block=None,
    cmp_final_overrides=None,
    return_top1_prob=False,
    flips_out=None,
    cached_ref_act=None,
    collect_ref_act=None,
    err_label="logit evaluation",
):
    global _DUMPED_ONCE
    n_rows, s_len = int(ids.shape[0]), int(ids.shape[1])
    pred_len = s_len - 1
    out = {
        "kl": np.zeros((n_rows, pred_len), dtype=np.float64),
        "rev_kl": np.zeros((n_rows, pred_len), dtype=np.float64),
        "top1": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "top5": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "hc_mask": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "hc_flip": np.zeros((n_rows, pred_len), dtype=np.bool_),
        "nll_o": np.zeros((n_rows, pred_len), dtype=np.float64),
        "nll_q": np.zeros((n_rows, pred_len), dtype=np.float64),
    }
    if return_top1_prob:
        out["top1_prob"] = np.zeros((n_rows, pred_len), dtype=np.float32)

    dump_active = bool(TOPK_DUMP) and (not _DUMPED_ONCE) and (err_label == "logit evaluation")
    if dump_active:
        out["topk_lp"] = np.zeros((n_rows, pred_len, 20), dtype=np.float32)
        out["topk_ids"] = np.zeros((n_rows, pred_len, 20), dtype=np.int32)

    ref_offset = 0
    for r0 in range(0, n_rows, eff_bs):
        r1 = min(n_rows, r0 + eff_bs)
        b_len = min(s_len, max(row_lens[r0:r1])) if row_lens is not None else s_len
        b_pred = b_len - 1
        active_idx = torch.nonzero(score_mask[r0:r1, :b_pred].reshape(-1), as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            continue
        with _with_module_overrides(cmp_final_overrides):
            cmp_f = _run_final(arch, h_cmp[r0:r1, :b_len])[:, :b_pred, :]
        cmp_flat = cmp_f.reshape(-1, cmp_f.shape[-1])
        tgt_flat = ids[r0:r1, 1:b_len].reshape(-1)
        cmp_act = cmp_flat.index_select(0, active_idx.to(device=cmp_flat.device))
        tgt_act = tgt_flat.index_select(0, active_idx.to(device=tgt_flat.device))
        total_b = int(cmp_act.shape[0])
        if cached_ref_act is not None:
            ref_act = cached_ref_act[ref_offset : ref_offset + total_b].to(device=dev)
            ref_offset += total_b
        else:
            assert h_ref is not None
            ref_f = _run_final(arch, h_ref[r0:r1, :b_len])[:, :b_pred, :]
            ref_flat = ref_f.reshape(-1, ref_f.shape[-1])
            ref_act = ref_flat.index_select(0, active_idx.to(device=ref_flat.device))
            if collect_ref_act is not None:
                collect_ref_act.append(ref_act.detach().cpu())
        cols = {k: [] for k in out}
        b_ok = torch.tensor(True, device=dev)
        for c0 in range(0, total_b, logit_chunk):
            c1 = min(total_b, c0 + logit_chunk)
            ol = arch.logits(ref_act[c0:c1], ref_head).float()
            if cmp_head_u is not None:
                a_h, sc_h = quantize_activation_a8(cmp_act[c0:c1], cmp_head_u, block_size=cmp_head_a8_block)
                ql = arch.logits(_rescale_a8_activation(a_h, sc_h), cmp_head).float()
            else:
                ql = arch.logits(cmp_act[c0:c1], cmp_head).float()
            if dump_active:
                tv, ti = torch.log_softmax(ql, dim=-1).topk(20, dim=-1)
                cols["topk_lp"].append(tv)
                cols["topk_ids"].append(ti)
            res = _compute_logit_tensors(ol, ql, tgt_act[c0:c1], return_top1_prob=return_top1_prob)
            kt, rkt, t1, t5, hm, hf, no, nq, cok = res[:9]
            if flips_out is not None:
                flips_out.extend(_extract_flip_records(ol, ql, kt, hf, active_idx[c0:c1], r0=r0, b_pred=b_pred))
            for k_arr, ten in (
                ("kl", kt), ("rev_kl", rkt), ("top1", t1), ("top5", t5),
                ("hc_mask", hm), ("hc_flip", hf), ("nll_o", no), ("nll_q", nq),
            ):
                cols[k_arr].append(ten)
            if return_top1_prob:
                cols["top1_prob"].append(res[9])
            b_ok = b_ok & cok
        if not bool(b_ok.item()):
            raise EvalError(f"Non-finite or invalid negative KL divergence encountered in {err_label}")
        bm_2d = score_mask_np[r0:r1, :b_pred]
        for k_arr, buf in out.items():
            buf[r0:r1, :b_pred][bm_2d] = torch.cat(cols[k_arr]).detach().cpu().numpy().astype(buf.dtype)
    if cached_ref_act is not None and ref_offset != int(cached_ref_act.shape[0]):
        raise EvalError(f"cached_ref_act length mismatch: consumed {ref_offset} of {cached_ref_act.shape[0]}")
    if dump_active:
        np.savez_compressed(
            TOPK_DUMP,
            topk_lp=out.pop("topk_lp"),
            topk_ids=out.pop("topk_ids"),
            score_mask=score_mask_np,
        )
        print(f"[qm-topk] saved {TOPK_DUMP} ({Path(TOPK_DUMP).stat().st_size} bytes)", flush=True)
        _DUMPED_ONCE = True
    return out


fe._score_logit_pair = _score_logit_pair_with_topk

if __name__ == "__main__":
    raise SystemExit(fe.main(sys.argv[1:]))
