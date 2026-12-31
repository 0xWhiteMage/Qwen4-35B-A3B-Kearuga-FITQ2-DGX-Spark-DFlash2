#!/usr/bin/env bash
# Measurement matrix for the decode re-merge + large-context prefill experiment.
# Runs after remerge-experiment-pod.sh (SETUP-OK). Phases write evidence incrementally.
set -uo pipefail
R=/opt/bench/results/remerge
BIN=/opt/bench/tf-src/zig-out/native/bin/tensorfold-native
LOG="$R/matrix.log"
echo "== matrix start $(date -u +%H:%M:%SZ)" > "$LOG"

killserver() { pkill -f tensorfold-native 2>/dev/null; sleep 2; }

boot() { # $1=name $2=logfile $3=extra serve args
  killserver
  cd /opt/bench/tf-src
  env TF_QWEN4_PLE_POPULATE=1 TF_QWEN4_AGG_PREFILL=1 TF_QWEN4_DFLASH_CUBLAS=1 \
      TF_QWEN4_DFLASH_VOCAB=98592 TF_QWEN4_DFLASH_FP8=0 TF_INDEXED_SUFFIX=0 TF_SUFFIX_VOTE=0 TF_EDIT_COPY_DRAFT=0 \
      TF_QWEN4_DFLASH_PRICES_MS="20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69" \
      "$BIN" serve /opt/bench/models/kearuga-fitq2 --name kearuga-fitq2 --host 127.0.0.1 --port 8899 \
      --parallel 4 --embedding-residency auto \
      --drafter /opt/bench/models/dflash2-radixark-bf16 --temperature 0 $3 \
      > "$R/$2" 2>&1 &
  for i in $(seq 1 300); do
    curl -s -m 2 http://127.0.0.1:8899/v1/models > /dev/null 2>&1 && break
    sleep 2
  done
  echo "boot $1 rc-loop done $(date -u +%H:%M:%SZ)" >> "$LOG"
}

# ---------- phase A: decode delta + exactness on candidate (context 8192, production) ----------
echo "== phase A: boot cand8192 $(date -u +%H:%M:%SZ)" >> "$LOG"
boot cand8192 serve-cand8192.log "--context 8192"
grep -a "ready: model\|prompt cache\|budget" "$R/serve-cand8192.log" 2>/dev/null | head -4 >> "$LOG"

# A1: exactness spot — adoption probe miniexact (same fixed prompts as the serving-branch
# validation: cross-binary hash comparison) — needs bench_suite.py alongside
if [ -f /opt/bench/recipe/adoption_probe.py ]; then
  ( cd /opt/bench/recipe && timeout 900 python3 adoption_probe.py miniexact > "$R/miniexact-cand.json" 2>&1 ) \
    && echo "miniexact done rc=0" >> "$LOG" || echo "miniexact rc!=0" >> "$LOG"
fi

# A2: decode probe — same 3×400-token shape as decode-prodprices.json baseline
python3 - <<'PYEOF' >> "$LOG" 2>&1
import json, time, urllib.request

def chat(prompt, max_tokens=400, extra=None):
    body = {"model": "kearuga-fitq2", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    if extra: body.update(extra)
    req = urllib.request.Request("http://127.0.0.1:8899/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); ttft = None; runtime = {}; usage = {}; parts = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            p = line[5:].strip()
            if p == "[DONE]": break
            try: evt = json.loads(p)
            except json.JSONDecodeError: continue
            if evt.get("usage"): usage = evt["usage"]
            if evt.get("tensorfold"): runtime = evt["tensorfold"]
            for ch in evt.get("choices") or []:
                if ch.get("tensorfold"): runtime = ch["tensorfold"]
                d = ch.get("delta") or {}
                piece = d.get("content") or d.get("reasoning_content")
                if piece and ttft is None: ttft = time.monotonic() - t0
                if piece: parts.append(piece)
    return {"ttft_s": round(ttft or 0, 4), "wall_s": round(time.monotonic() - t0, 4),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "prefill_seconds": runtime.get("prefill_seconds"), "server_decode_tps": runtime.get("tokens_per_second"),
            "chars": len("".join(parts)), "text": "".join(parts)}

# same prompt as the decode-prodprices.json baseline (3 reps, code-heavy trie task)
base_prompt = ("Write a complete Python implementation of a persistent trie with path copying, "
               "including insert, lookup, and a small self-test. Output only code.")
prompts = [base_prompt, base_prompt, base_prompt]
rows = []
for p in prompts:
    r = chat(p); r["kind"] = "drafted"; rows.append(r)
    print(f"drafted: tps {r['server_decode_tps']} ct {r['completion_tokens']} chars {r['chars']}", flush=True)
# within-candidate exactness: draft: false — once on the same prompt (cached prefix,
# decode equality is the invariant; plus one prose variant for coverage)
nodraft = []
for p in [base_prompt, "Explain step by step how a transformer neural network processes a sentence, for a mathematically literate reader."]:
    r = chat(p, extra={"draft": False}); nodraft.append(r)
    print(f"nodraft: tps {r['server_decode_tps']} ct {r['completion_tokens']} chars {r['chars']}", flush=True)
eq = 1 if rows[0]["text"] == nodraft[0]["text"] else 0
print(f"within-candidate exactness: {eq}/1 trie identical (+prose row for eyeball)", flush=True)
out = {"decode_rows": [{k: v for k, v in r.items() if k != "text"} for r in rows],
       "nodraft_rows": [{k: v for k, v in r.items() if k != "text"} for r in nodraft],
       "exactness_within": eq, "texts_drafted": [rows[0]["text"]],
       "texts_nodraft": [nodraft[0]["text"]]}
json.dump(out, open("/opt/bench/results/remerge/decode-cand.json", "w"), indent=1)
print("decode-cand.json written", flush=True)
PYEOF
echo "== phase A done $(date -u +%H:%M:%SZ)" >> "$LOG"

# ---------- phase B: context 262144 boot + long-prefill ladder ----------
echo "== phase B: boot ctx256k $(date -u +%H:%M:%SZ)" >> "$LOG"
boot ctx256k serve-ctx256k.log "--context 262144"
grep -a "ready: model\|prompt cache\|budget\|error\|refused" "$R/serve-ctx256k.log" 2>/dev/null | head -6 >> "$LOG"
if curl -s -m 2 http://127.0.0.1:8899/v1/models > /dev/null 2>&1; then
  echo "CTX256-BOOT-OK" >> "$LOG"
  TTFT_PROBE_OUT="$R" timeout 1800 python3 /opt/bench/recipe/ttft_probe.py http://127.0.0.1:8899 ctx256 kearuga-fitq2 "2048,8192,16384,32768,65536" 1 >> "$LOG" 2>&1 \
    || echo "ctx256 ladder rc!=0" >> "$LOG"
else
  echo "CTX256-BOOT-FAILED" >> "$LOG"
fi
echo "== phase B done $(date -u +%H:%M:%SZ)" >> "$LOG"

# ---------- phase C: context 524288 attempt ----------
echo "== phase C: boot ctx512k $(date -u +%H:%M:%SZ)" >> "$LOG"
boot ctx512k serve-ctx512k.log "--context 524288"
grep -a "ready: model\|prompt cache\|budget\|error\|refused" "$R/serve-ctx512k.log" 2>/dev/null | head -6 >> "$LOG"
if curl -s -m 2 http://127.0.0.1:8899/v1/models > /dev/null 2>&1; then
  echo "CTX512-BOOT-OK" >> "$LOG"
  TTFT_PROBE_OUT="$R" timeout 1200 python3 /opt/bench/recipe/ttft_probe.py http://127.0.0.1:8899 ctx512 kearuga-fitq2 "8192,32768,65536" 1 >> "$LOG" 2>&1 \
    || echo "ctx512 ladder rc!=0" >> "$LOG"
else
  echo "CTX512-BOOT-FAILED" >> "$LOG"
fi
echo "== phase C done $(date -u +%H:%M:%SZ)" >> "$LOG"

killserver
echo "== matrix done $(date -u +%H:%M:%SZ)" >> "$LOG"
