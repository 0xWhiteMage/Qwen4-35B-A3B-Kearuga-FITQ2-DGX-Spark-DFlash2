#!/usr/bin/env python3
"""Summarize tf_lever_abba.sh output without hiding per-boot variance."""
import json, os, statistics, sys

WORKLOADS = ["code_off", "prose_off", "json_off", "copy_repeat_off"]

def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return statistics.mean(xs) if xs else None

def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"

def one(path):
    with open(path) as f:
        d = json.load(f)
    out = {
        "tag": d.get("tag"),
        "load_s": d.get("load_s"),
        "exact": bool((d.get("exactness_check") or {}).get("sha_match")),
        "workload": {},
        "c4_agg": ((d.get("code_conc") or {}).get("4") or {}).get("agg_tok_s"),
    }
    for k in WORKLOADS:
        w = (d.get("workload") or {}).get(k) or {}
        srv = w.get("srv") or {}
        out["workload"][k] = {
            "tok_s": w.get("decode_tok_s"),
            "tokens": w.get("completion_tokens"),
            "accepted": srv.get("accepted"),
            "proposed": srv.get("proposed"),
            "rounds": srv.get("rounds"),
            "srv_tok_s": srv.get("srv_tok_s"),
        }
    return out

def main():
    root = sys.argv[1]
    order = [x.strip() for x in open(os.path.join(root, "order.txt")) if x.strip()]
    boots = []
    for tag in order:
        path = os.path.join(root, tag + ".json")
        if not os.path.exists(path):
            raise SystemExit(f"missing benchmark json: {path}")
        boots.append(one(path))
    arms = {}
    for b in boots:
        arm = b["tag"].rsplit("-r", 1)[0]
        arms.setdefault(arm, []).append(b)

    summary = {"order": order, "arms": {}, "boots": boots}
    for arm, rows in arms.items():
        a = {
            "boots": len(rows),
            "load_s_mean": mean([r["load_s"] for r in rows]),
            "exact_all": all(r["exact"] for r in rows),
            "c4_agg_mean": mean([r["c4_agg"] for r in rows]),
            "workload": {},
        }
        for k in WORKLOADS:
            vals = [r["workload"].get(k, {}) for r in rows]
            acc = sum(v["accepted"] or 0 for v in vals)
            prop = sum(v["proposed"] or 0 for v in vals)
            a["workload"][k] = {
                "tok_s_mean": mean([v["tok_s"] for v in vals]),
                "tok_s_each": [v["tok_s"] for v in vals],
                "accepted": acc,
                "proposed": prop,
                "accept_ratio": (acc / prop) if prop else None,
            }
        summary["arms"][arm] = a

    base = summary["arms"].get("base", {})
    for arm, a in summary["arms"].items():
        a["speedup_vs_base"] = {}
        for k in WORKLOADS:
            av = (a["workload"].get(k) or {}).get("tok_s_mean")
            bv = ((base.get("workload") or {}).get(k) or {}).get("tok_s_mean")
            a["speedup_vs_base"][k] = (av / bv) if av and bv else None
        a["c4_speedup_vs_base"] = (a.get("c4_agg_mean") or 0) / base.get("c4_agg_mean") if a.get("c4_agg_mean") and base.get("c4_agg_mean") else None

    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("# TensorFold lever ABBA summary")
    print()
    print(f"Order: `{', '.join(order)}`")
    print()
    print("| Arm | Boots | Load s | Exact all | code_off tok/s | prose_off | json_off | copy_repeat_off | copy speedup | C4 agg tok/s | C4 speedup |")
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in ["base", "fp8", "suffix", "fp8_suffix"]:
        a = summary["arms"].get(arm)
        if not a:
            continue
        wl = a["workload"]
        print("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            arm,
            a["boots"],
            fmt(a["load_s_mean"], 1),
            "yes" if a["exact_all"] else "NO",
            fmt((wl.get("code_off") or {}).get("tok_s_mean")),
            fmt((wl.get("prose_off") or {}).get("tok_s_mean")),
            fmt((wl.get("json_off") or {}).get("tok_s_mean")),
            fmt((wl.get("copy_repeat_off") or {}).get("tok_s_mean")),
            fmt((a.get("speedup_vs_base") or {}).get("copy_repeat_off"), 3),
            fmt(a.get("c4_agg_mean")),
            fmt(a.get("c4_speedup_vs_base"), 3),
        ))
    print()
    print("| Arm | Workload | tok/s each boot | accepted/proposed | accept ratio |")
    print("| --- | --- | --- | ---: | ---: |")
    for arm in ["base", "fp8", "suffix", "fp8_suffix"]:
        a = summary["arms"].get(arm)
        if not a:
            continue
        for k in WORKLOADS:
            w = (a.get("workload") or {}).get(k) or {}
            each = ", ".join(fmt(x) for x in (w.get("tok_s_each") or []))
            print(f"| {arm} | {k} | {each} | {w.get('accepted', 0)}/{w.get('proposed', 0)} | {fmt(w.get('accept_ratio'), 3)} |")
    print()
    print("Exactness column is the server/hash comparison of drafted generation against `draft:false` on `code_off` for every boot.")

if __name__ == "__main__":
    main()
