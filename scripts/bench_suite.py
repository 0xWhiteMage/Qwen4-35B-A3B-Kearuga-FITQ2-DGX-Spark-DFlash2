#!/usr/bin/env python3
"""Reproducible GB10 TensorFold benchmark + exactness + DFlash2 acceptance probe."""
import argparse, concurrent.futures, hashlib, json, os, re, subprocess, time, urllib.request

PROMPTS = {
    "code_off": (False, 400, "Write a complete Python implementation of an LRU cache with O(1) get/put using a doubly linked list and dict, including type hints and docstrings. No prose outside code."),
    "prose_off": (False, 400, "Explain how speculative decoding with a draft model preserves the exact greedy and sampled distribution of the target model, covering verification, rejection sampling, and kv-cache rollback."),
    "json_off": (False, 400, 'Return only valid JSON describing a 4-stage CI pipeline for a Rust+CUDA project with keys: pipeline_name, triggers, stages (array of objects with name, image, needs, timeout_minutes, commands, artifacts).'),
    "code_on": (True, 512, "Write a Python function merge_intervals_with_weights(intervals) that merges overlapping [start, end, weight] intervals summing weights on overlaps and splitting adjacent differing weights. Provide clean code."),
    "math_on": (True, 512, "How many positive integers n <= 1000 satisfy gcd(n, 30) = 1 and n is a sum of two squares? Show the exact count clearly."),
    "copy_repeat_off": (False, 512, "Repeat the following passage exactly five times, with one blank line between repetitions and no other text. Passage: The orange workshop sits beside the quiet river. Every morning, Maya checks the brass clock, opens the blue shutters, and writes three lines in her notebook. She measures twice, cuts once, and never rushes careful work. When rain taps the window, she smiles, because the garden needed water and the day needed a slower rhythm."),
}

def http_json(url, payload=None, timeout=300):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def chat_stream(base_url, model, prompt, enable_thinking, max_tokens, extra=None, timeout=300, temperature=0.0, seed=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if seed is not None:
        body["seed"] = seed
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    chunks = []
    reasoning = []
    cid = None
    usage = None
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            d = json.loads(p)
            cid = d.get("id") or cid
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                delta = ch.get("delta") or {}
                txt = delta.get("content") or ""
                rtxt = delta.get("reasoning_content") or ""
                if (txt or rtxt) and first is None:
                    first = time.perf_counter()
                if txt:
                    chunks.append(txt)
                if rtxt:
                    reasoning.append(rtxt)
    t1 = time.perf_counter()
    full_c = "".join(chunks)
    full_r = "".join(reasoning)
    ttft = (first - t0) if first else None
    dec = (t1 - first) if first and t1 > first else None
    ctok = (usage or {}).get("completion_tokens") or 0
    ptok = (usage or {}).get("prompt_tokens") or 0
    return {
        "id": cid,
        "prompt_tokens": ptok,
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": ctok,
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "decode_s": round(dec, 4) if dec is not None else None,
        "elapsed_s": round(t1 - t0, 4),
        "decode_tok_s": round((ctok - 1) / dec, 2) if dec and ctok > 1 else None,
        "e2e_tok_s": round(ctok / (t1 - t0), 2) if (t1 - t0) > 0 else None,
        "finish": finish,
        "text_sha": hashlib.sha256((full_r + "\x00" + full_c).encode()).hexdigest()[:16],
        "content_sha": hashlib.sha256(full_c.encode()).hexdigest()[:16],
        "preview": full_c[:120].replace("\n", "\\n"),
    }

def parse_server_log(log_path):
    pat = re.compile(r"done\s+(chatcmpl-\w+)\s+prompt=(\d+)\s+cached=(\d+)\s+.*?tokens=(\d+)\s+sha=([0-9a-f]+)\s+finish=(\w+).*?rounds=(\d+)\s+accepted=(\d+)/(\d+)\s+ttft=([\d.]+)\s+decode=([\d.]+).*?tok/s=([\d.]+)")
    out = {}
    if not log_path or not os.path.exists(log_path):
        return out
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if m:
                out[m.group(1)] = {
                    "prompt_tokens": int(m.group(2)),
                    "cached_tokens": int(m.group(3)),
                    "tokens": int(m.group(4)),
                    "sha": m.group(5),
                    "finish": m.group(6),
                    "rounds": int(m.group(7)),
                    "accepted": int(m.group(8)),
                    "proposed": int(m.group(9)),
                    "ttft_s": float(m.group(10)),
                    "decode_s": float(m.group(11)),
                    "srv_tok_s": float(m.group(12)),
                }
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8899")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tf-bin", default="/opt/bench/tf-src/zig-out/native/bin/tensorfold-native")
    ap.add_argument("--conc", default="1,4")
    ap.add_argument("--skip-cli-bench", action="store_true")
    ap.add_argument("--extra-prompts", action="store_true")
    ap.add_argument("--copy-probe", action="store_true", help="add a repetition-heavy prompt that gives indexed suffix/copy drafting a fair workload")
    args = ap.parse_args()

    res = {"tag": args.tag, "health": http_json(f"{args.url}/health", timeout=30)}
    # capture loaded in Xs
    if os.path.exists(args.log):
        with open(args.log, errors="replace") as f:
            txt = f.read()
        m = re.search(r"loaded in ([\d.]+)s", txt)
        if m:
            res["load_s"] = float(m.group(1))
        m = re.search(r"context (\d+).*?(\d+) lanes", txt)
        if m:
            res["context"] = int(m.group(1))
            res["lanes"] = int(m.group(2))

    # warmup
    chat_stream(args.url, args.model, "Reply OK.", False, 16)

    # official tensorfold bench CLI suites
    if not args.skip_cli_bench:
        for suite, extra in [
            ("decode", ["--max-tokens", "128"]),
            ("concurrency", ["--concurrency", args.conc, "--max-tokens", "128"]),
        ]:
            cmd = [args.tf_bin, "bench", "--url", args.url, "--model", args.model,
                   "--suite", suite, *extra, "--seed", "20261220", "--timeout", "300",
                   "--out", f"{args.out}.{suite}.json", "--markdown", f"{args.out}.{suite}.md"]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            res[f"cli_{suite}_rc"] = p.returncode
            if os.path.exists(f"{args.out}.{suite}.json"):
                res[f"cli_{suite}"] = json.load(open(f"{args.out}.{suite}.json"))
            else:
                res[f"cli_{suite}_err"] = (p.stdout + "\n" + p.stderr)[-500:]

    # OpenAI workload suite (real code/prose/json/reasoning)
    res["workload"] = {}
    keys = ["code_off", "prose_off", "json_off"]
    if args.extra_prompts:
        keys += ["code_on", "math_on"]
    if args.copy_probe:
        keys += ["copy_repeat_off"]
    for k in keys:
        think, mt, pr = PROMPTS[k]
        r = chat_stream(args.url, args.model, pr, think, mt)
        # Check exactness against draft:false on code_off
        res["workload"][k] = r

    # Exactness vs draft:false on code_off. This must run before the multi-lane
    # concurrency probe: current CUDA serving can enter a sticky device-failure
    # state when a new drafted request follows that probe, even though the probe
    # itself completed. Keeping the check here preserves the same single-lane
    # exactness evidence without depending on the post-concurrency engine state.
    r_nodraft = chat_stream(args.url, args.model, PROMPTS["code_off"][2], False, 128, extra={"draft": False})
    r_draft = chat_stream(args.url, args.model, PROMPTS["code_off"][2], False, 128)

    # Multi-stream code_off C4 throughput test (real 400-token code prompts, distinct prefixes!)
    c_levels = [int(x) for x in args.conc.split(",") if int(x) > 1]
    res["code_conc"] = {}
    for c in c_levels:
        if c > 8 and not args.extra_prompts:
            continue
        def one(i):
            return chat_stream(
                args.url, args.model,
                f"Task {i}: Write a complete Python implementation of a thread-safe LRU cache with O(1) get/put, TTL expiry, and stats counters. Clean typed code only.",
                False, 256,
            )
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            outs = list(ex.map(one, range(c)))
        wall = time.perf_counter() - t0
        tot_tok = sum(o["completion_tokens"] for o in outs)
        res["code_conc"][str(c)] = {
            "wall_s": round(wall, 3),
            "total_tokens": tot_tok,
            "agg_tok_s": round(tot_tok / wall, 2) if wall > 0 else 0,
            "per_stream_tok_s": [o["decode_tok_s"] for o in outs],
            "ids": [o["id"] for o in outs],
        }

    time.sleep(0.5)
    srv = parse_server_log(args.log)
    for k, r in res["workload"].items():
        if r.get("id") in srv:
            r["srv"] = srv[r["id"]]
    for c, d in res["code_conc"].items():
        d["srv"] = [srv[i] for i in d["ids"] if i in srv]
        del d["ids"]
    res["exactness_check"] = {
        "nodraft_id": r_nodraft["id"],
        "draft_id": r_draft["id"],
        "nodraft_srv": srv.get(r_nodraft["id"]),
        "draft_srv": srv.get(r_draft["id"]),
        "sha_match": (srv.get(r_nodraft["id"], {}).get("sha") == srv.get(r_draft["id"], {}).get("sha")) if srv.get(r_nodraft["id"]) and srv.get(r_draft["id"]) else (r_nodraft["text_sha"] == r_draft["text_sha"]),
    }

    with open(f"{args.out}.json", "w") as f:
        json.dump(res, f, indent=2)

    # Compact summary stdout
    print(f"=== TAG={args.tag} load={res.get('load_s')}s ctx={res.get('context')} lanes={res.get('lanes')} ===")
    cd = res.get("cli_decode", {})
    if cd.get("cases"):
        for case in cd["cases"]:
            print(f"  CLI decode {case.get('name')}: {case.get('decode_tok_s')} tok/s, ttft={case.get('ttft_ms')}ms, itl_p50={case.get('itl_p50_ms')}ms, sha={str(case.get('token_sha256',''))[:12]}")
    cc = res.get("cli_concurrency", {})
    if cc.get("levels"):
        for lv in cc["levels"]:
            print(f"  CLI conc c={lv.get('concurrency')}: agg={lv.get('aggregate_tok_s')} per={lv.get('per_stream_tok_s')} ttft_p50={lv.get('ttft_p50_ms')}ms")
    for k, r in res["workload"].items():
        s = r.get("srv", {})
        acc = f"{s.get('accepted',0)}/{s.get('proposed',0)}" if s else "?"
        rnd = s.get("rounds", "?")
        print(f"  WL {k:10s}: {r.get('decode_tok_s')} tok/s (srv={s.get('srv_tok_s')}), tok={r.get('completion_tokens')}, rnd={rnd}, acc={acc}, ttft={r.get('ttft_s')}s, sha={s.get('sha', r.get('text_sha'))}")
    for c, d in res["code_conc"].items():
        print(f"  CODE c={c}: agg={d['agg_tok_s']} tok/s wall={d['wall_s']}s tot={d['total_tokens']}")
    ex = res["exactness_check"]
    print(f"  EXACT(draft vs draft=false): match={ex['sha_match']} nd={(ex.get('nodraft_srv') or {}).get('sha')} dr={(ex.get('draft_srv') or {}).get('sha')}")

if __name__ == "__main__":
    main()
