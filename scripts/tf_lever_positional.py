#!/usr/bin/env python3
"""Report ordinal-position-corrected lever ABBA ratios.

The control arm must appear exactly twice. Non-control boots between those two
positions are compared with linear interpolation between the control values.
Boots outside the control span are reported raw but receive no corrected ratio:
two control points cannot support trustworthy extrapolation.
"""
import argparse
import json
import pathlib

WORKLOAD_ORDER = ["code_off", "prose_off", "json_off", "copy_repeat_off"]


def load_rows(result_dir):
    root = pathlib.Path(result_dir)
    summary = json.loads((root / "summary.json").read_text())
    rows = []
    for pos, tag in enumerate(summary["order"]):
        data = json.loads((root / f"{tag}.json").read_text())
        row = {"pos": pos, "tag": tag, "arm": tag.rsplit("-r", 1)[0]}
        for key in WORKLOAD_ORDER:
            if key in data.get("workload", {}):
                row[key] = data["workload"][key]["decode_tok_s"]
        conc = data.get("code_conc", {}).get("4")
        if conc:
            row["c4"] = conc["agg_tok_s"]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--control", default="base")
    args = ap.parse_args()
    rows = load_rows(args.result_dir)
    keys = [k for k in WORKLOAD_ORDER if any(k in r for r in rows)]
    if any("c4" in r for r in rows):
        keys.append("c4")
    control_pos = [r["pos"] for r in rows if r["arm"] == args.control]
    if len(control_pos) != 2:
        raise SystemExit(f"control arm {args.control!r} appears {len(control_pos)} times, need exactly 2")
    lo, hi = control_pos

    print("| boot | pos | metric | tok/s | interpolated control | ratio |")
    print("|---|---:|---|---:|---:|---:|")
    for row in rows:
        if row["arm"] == args.control:
            continue
        inside = lo < row["pos"] < hi
        for key in keys:
            if key not in row:
                continue
            c0 = next(r[key] for r in rows if r["pos"] == lo)
            c1 = next(r[key] for r in rows if r["pos"] == hi)
            if inside:
                expected = c0 + (c1 - c0) * (row["pos"] - lo) / (hi - lo)
                ratio = row[key] / expected
                print(f"| {row['tag']} | {row['pos']} | {key} | {row[key]:.2f} | {expected:.2f} | {ratio:.3f} |")
            else:
                print(f"| {row['tag']} | {row['pos']} | {key} | {row[key]:.2f} | outside | — |")


if __name__ == "__main__":
    main()
