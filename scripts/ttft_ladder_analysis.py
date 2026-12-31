#!/usr/bin/env python3
"""Analyze TTFT ladder results: per-length TTFT/prefill_seconds, marginal rates,
fixed-overhead + marginal-rate fit, draft on/off comparison."""
import json
import sys
from collections import defaultdict


def load(path):
    with open(path) as f:
        return json.load(f)


def rows_by_len(rows):
    by = defaultdict(list)
    for r in rows:
        if r.get("prompt_tokens"):
            by[r["prompt_tokens"]].append(r)
    return dict(sorted(by.items()))


def analyze(rows, label):
    by = rows_by_len(rows)
    print(f"\n== {label}")
    print(f"{'ptok':>6} {'ttft_s':>8} {'prefill_s':>10} {'marginal tok/s':>15}")
    prev_n, prev_t = 0, None
    points = []
    for n, rs in by.items():
        ttft = sum(r["ttft_s"] for r in rs) / len(rs)
        pf = [r.get("prefill_seconds") for r in rs if r.get("prefill_seconds") is not None]
        pfm = sum(pf) / len(pf) if pf else None
        marg = ""
        if prev_t is not None:
            marg = f"{(n - prev_n) / max(1e-9, ttft - prev_t):.0f}"
        print(f"{n:>6} {ttft:>8.3f} {(f'{pfm:.3f}' if pfm else '-'):>10} {marg:>15}")
        points.append((n, ttft))
        prev_n, prev_t = n, ttft
    if len(points) >= 2:
        # simple two-point fit on the longest span
        (n0, t0), (n1, t1) = points[0], points[-1]
        r = (t1 - t0) / (n1 - n0)
        f = t0 - r * n0
        print(f"fit: fixed {f*1000:.0f} ms + marginal {1/r:.0f} tok/s ({r*1000:.3f} ms/token)")
    return points


def main():
    path = sys.argv[1]
    d = load(path)
    for ladder_name, rows in d.get("ladders", {}).items():
        analyze(rows, f"{d.get('tag')} / {ladder_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
