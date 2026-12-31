#!/usr/bin/env python3
"""TTFT/prefill scaling probe for the TensorFold Qwen4 FITQ2 serving validation.

Measures client-side TTFT vs prompt length with fresh (nonce-prefixed) prompts,
draft on/off, across a lever matrix. Writes ttft-probe-<tag>.json.
"""
import json
import sys
import time
import urllib.request


def chat_stream(base, model, prompt, max_tokens=8, extra=None, timeout=600):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    usage = {}
    runtime = {}
    text_parts = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                evt = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("tensorfold"):
                runtime = evt["tensorfold"]
            for ch in evt.get("choices") or []:
                if ch.get("tensorfold"):
                    runtime = ch["tensorfold"]
                delta = ch.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece and ttft is None:
                    ttft = time.monotonic() - t0
                if piece:
                    text_parts.append(piece)
    wall = time.monotonic() - t0
    return {
        "ttft_s": round(ttft if ttft is not None else wall, 4),
        "wall_s": round(wall, 4),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "prefill_seconds": runtime.get("prefill_seconds"),
        "server_decode_tps": runtime.get("tokens_per_second"),
        "server_seconds": runtime.get("seconds"),
        "chars": len("".join(text_parts)),
    }


def make_prompt(n_tokens_approx, nonce):
    # Nonce-dependent word sequence: identical repeated filler hits the server's
    # prompt-chunk cache ACROSS requests (2048-token chunks of pure filler repeat
    # regardless of the prefix nonce), silently shortening the measured fresh
    # prefill. Seeding the vocabulary on the nonce makes every chunk unique.
    import hashlib
    seed = int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16)
    words = "amber brisk coral dagger ember fjord garnet harbor ivory jasper krill lunar madder nutmeg onyx pepper quartz russet sable topaz umber violet walnut xylem yonder zephyr".split()
    out = [nonce]
    state = seed
    target_chars = int(n_tokens_approx * 3.3)
    total = 0
    while total < target_chars:
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        w = words[(state >> 33) % len(words)]
        out.append(w)
        total += len(w) + 1
    return " ".join(out)


def run_ladder(base, model, lengths, reps, extra=None, tag="run"):
    rows = []
    for n in lengths:
        for rep in range(reps):
            nonce = f"zz{tag}{n}x{rep}{int(time.time()*1000) % 100000}"
            r = chat_stream(base, model, make_prompt(n, nonce), max_tokens=8, extra=extra)
            r["target_len"] = n
            rows.append(r)
            print(f"  len~{n} rep{rep}: ttft {r['ttft_s']}s prompt_tokens {r['prompt_tokens']} cached {r['cached_tokens']}", flush=True)
    return rows


def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8899"
    tag = sys.argv[2] if len(sys.argv) > 2 else "run"
    model = sys.argv[3] if len(sys.argv) > 3 else "kearuga-fitq2"
    # optional 4th arg: comma-separated custom ladder lengths + 5th arg reps
    if len(sys.argv) > 4:
        lengths = [int(x) for x in sys.argv[4].split(",")]
    else:
        lengths = [64, 256, 512, 1024, 2048, 4096, 7000]
    reps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    out = {"tag": tag, "base": base, "ladders": {}}

    print(f"[{tag}] ladder draft-default lengths={lengths} reps={reps}", flush=True)
    out["ladders"]["default"] = run_ladder(base, model, lengths, reps, extra=None, tag=tag + "d")
    print(f"[{tag}] ladder draft-off", flush=True)
    out["ladders"]["nodraft"] = run_ladder(base, model, lengths, reps, extra={"draft": False}, tag=tag + "n")

    import os
    outdir = os.environ.get("TTFT_PROBE_OUT", "/opt/bench/results/ttft")
    os.makedirs(outdir, exist_ok=True)
    path = f"{outdir}/ttft-probe-{tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[{tag}] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
