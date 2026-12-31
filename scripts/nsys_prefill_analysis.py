#!/usr/bin/env python3
"""Summarize an nsys kernel-export for prefill analysis: aggregate GPU time by kernel
name, and isolate the windows of the three probed long prompts when possible."""
import re
import sys
from collections import defaultdict


def parse_kern_sum(path):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            m = re.match(r"\s*([\d,]+)\s+(\d+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+[\d.]+\s+(.+)$", line)
            if m:
                total_ns = int(m.group(1).replace(",", ""))
                instances = int(m.group(2))
                name = m.group(6).strip()
                rows.append((total_ns, instances, name))
    return rows


def short(name):
    # demangled-ish compression: keep the distinctive kernel token
    name = re.sub(r"<[^>]*>", "", name)
    name = name.split("(")[0].strip()
    return name[-90:]


def main():
    path = sys.argv[1]
    rows = parse_kern_sum(path)
    if not rows:
        print("no kernel rows parsed — check input format")
        return 1
    total = sum(r[0] for r in rows)
    agg = defaultdict(lambda: [0, 0])
    for total_ns, instances, name in rows:
        s = short(name)
        agg[s][0] += total_ns
        agg[s][1] += instances
    print(f"total GPU kernel time: {total/1e9:.3f}s across {sum(r[1] for r in rows)} launches")
    print(f"{'time_ms':>10} {'%':>6} {'count':>7}  kernel")
    for name, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:30]:
        print(f"{t/1e6:10.1f} {100*t/total:6.1f} {n:7d}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
