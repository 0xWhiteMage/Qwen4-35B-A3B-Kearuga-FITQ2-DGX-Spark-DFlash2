#!/usr/bin/env python3
"""Paired CUDA parity receipt runner for TensorFold DFlash2 review arms.

Boots one binary under several environment arms, sends an identical fixed request
sequence, and compares committed-token hashes, cached-token counts, acceptance and
timing.  The sequence deliberately stops below, at, and above the eight-token
DFlash2 draft-block boundary, repeats warm prompts, and includes fixed-seed sampled
requests.  No GPU facts are inferred here: every reported value is copied from the
server log or the measured client exchange.
"""
import argparse
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from bench_suite import chat_stream, parse_server_log  # noqa: E402

CONTROLLED_ENV = [
    "TF_QWEN4_DFLASH_CUBLAS",
    "TF_QWEN4_DFLASH_VOCAB",
    "TF_QWEN4_DFLASH_FP8",
    "TF_INDEXED_SUFFIX",
    "TF_EDIT_COPY_DRAFT",
    "TF_SUFFIX_VOTE",
]

BASE_PROMPT = (
    "Write a complete Python implementation of a thread-safe LRU cache with O(1) "
    "get/put, TTL expiry, type hints, docstrings, and a short self-test. Return code only."
)
SAMPLED_PROMPT = (
    "Write a compact but complete Python implementation of a reversible integer tokenizer "
    "for ASCII strings, with encode/decode functions and assertions. Return code only."
)
WARM_PROMPT = (
    "Explain concisely how speculative decoding preserves the target model's output while "
    "using a smaller drafter, then give one numerical example. Use exactly four short paragraphs."
)


def case_list():
    """Fixed cases in the exact order sent to every arm."""
    def code_case(name, max_tokens, seed):
        return {
            "name": name,
            "prompt": BASE_PROMPT + f"\nBenchmark case: {name}.",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": seed,
        }

    def sample_case(name, max_tokens, seed):
        return {
            "name": name,
            "prompt": SAMPLED_PROMPT + f"\nBenchmark case: {name}.",
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.95,
            "seed": seed,
        }

    return [
        code_case("greedy_below_block", 7, 4101),
        code_case("greedy_at_block", 8, 4102),
        code_case("greedy_above_block", 9, 4103),
        {
            "name": "greedy_warm",
            "prompt": WARM_PROMPT + "\nBenchmark case: greedy_warm.",
            "max_tokens": 64,
            "temperature": 0.0,
            "seed": 4104,
            "repeat": 2,
        },
        code_case("greedy_long_speed", 192, 4105),
        sample_case("sampled_below_block", 7, 5101),
        sample_case("sampled_above_block", 17, 5102),
        {
            "name": "sampled_warm",
            "prompt": WARM_PROMPT + "\nBenchmark case: sampled_warm.",
            "max_tokens": 64,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.95,
            "seed": 5103,
            "repeat": 2,
        },
    ]


def http_health(url, timeout=2):
    with urllib.request.urlopen(url + "/health", timeout=timeout) as r:
        return json.loads(r.read().decode())


def start_server(args, arm, env_values):
    log_path = os.path.join(args.out, f"{arm}.serve.log")
    env = os.environ.copy()
    for key in CONTROLLED_ENV:
        env.pop(key, None)
    env.update(env_values)
    cmd = [
        args.tf_bin,
        "serve",
        args.pack_dir,
        "--name", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--parallel", str(args.parallel),
        "--context", str(args.context),
        "--temperature", "0",
        "--drafter", args.drafter_dir,
    ]
    lf = open(log_path, "wb")
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    except Exception:
        lf.close()
        raise
    deadline = time.time() + args.boot_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            lf.close()
            tail = ""
            try:
                with open(log_path, errors="replace") as f:
                    tail = f.read()[-5000:]
            except OSError:
                pass
            raise RuntimeError(f"server {arm} exited with {proc.returncode}\n{tail}")
        try:
            http_health(f"http://127.0.0.1:{args.port}")
            lf.close()
            return proc
        except Exception:
            time.sleep(1)
    stop_server(proc)
    lf.close()
    raise RuntimeError(f"server {arm} did not become healthy in {args.boot_timeout}s")


def stop_server(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        proc.terminate()
    deadline = time.time() + 12
    while time.time() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.25)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        proc.kill()
    proc.wait(timeout=10)


def run_probe(args, arm):
    url = f"http://127.0.0.1:{args.port}"
    records = {}
    sequence_meta = []
    for case in case_list():
        repeat = int(case.get("repeat", 1))
        for rep in range(1, repeat + 1):
            for drafted in (True, False):
                extra = {} if drafted else {"draft": False}
                for sample_key in ("top_k", "top_p"):
                    if case.get(sample_key) is not None:
                        extra[sample_key] = case[sample_key]
                key = f"{case['name']}.r{rep}.{'draft' if drafted else 'nodraft'}"
                r = chat_stream(
                    url,
                    args.model,
                    case["prompt"],
                    False,
                    int(case["max_tokens"]),
                    extra=extra,
                    timeout=args.request_timeout,
                    temperature=float(case.get("temperature", 0.0)),
                    seed=int(case["seed"]),
                )
                r["case"] = case["name"]
                r["repeat"] = rep
                r["drafted"] = drafted
                r["request"] = {
                    "max_tokens": int(case["max_tokens"]),
                    "temperature": float(case.get("temperature", 0.0)),
                    "seed": int(case["seed"]),
                    "top_k": case.get("top_k"),
                    "top_p": case.get("top_p"),
                }
                records[key] = r
                sequence_meta.append({"key": key, "id": r.get("id"), "case": case["name"], "repeat": rep, "drafted": drafted})
    # The done lines are written by the serving process; give the final flush a moment.
    time.sleep(0.5)
    log_path = os.path.join(args.out, f"{arm}.serve.log")
    srv = parse_server_log(log_path)
    missing = []
    for key, r in records.items():
        rid = r.get("id")
        if rid in srv:
            r["srv"] = srv[rid]
        else:
            missing.append({"key": key, "id": rid})
    return {"cases": records, "sequence": sequence_meta, "missing_server_rows": missing}


def selected_width(log_path, full_vocab):
    try:
        with open(log_path, errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    matches = re.findall(r"pruned draft head:\s*(\d+)/(\d+)\s+rows BF16", text)
    if not matches:
        return full_vocab
    return int(matches[-1][0])


def summarize_common(records):
    keys = sorted(next(iter(records.values()))["cases"].keys())
    summary = {"keys": keys, "sha_mismatches": [], "cached_mismatches": [], "missing_server_rows": {}}
    arms = sorted(records)
    for arm in arms:
        missing = records[arm].get("missing_server_rows") or []
        if missing:
            summary["missing_server_rows"][arm] = missing
    for key in keys:
        vals = {}
        cached = {}
        for arm in arms:
            row = records[arm]["cases"].get(key, {})
            srv = row.get("srv") or {}
            vals[arm] = srv.get("sha") or row.get("text_sha")
            cached[arm] = srv.get("cached_tokens", row.get("cached_tokens"))
        if len(set(vals.values())) != 1:
            summary["sha_mismatches"].append({"key": key, "sha": vals})
        if len(set(cached.values())) != 1:
            summary["cached_mismatches"].append({"key": key, "cached_tokens": cached})
    return summary


def acceptance(rows):
    accepted = sum((r.get("srv") or {}).get("accepted", 0) for r in rows.values() if r.get("drafted"))
    proposed = sum((r.get("srv") or {}).get("proposed", 0) for r in rows.values() if r.get("drafted"))
    return {"accepted": accepted, "proposed": proposed, "ratio": (accepted / proposed) if proposed else 0.0}


def server_rate(row):
    return ((row or {}).get("srv") or {}).get("srv_tok_s")


def summarize_cublas(records):
    out = summarize_common(records)
    failures = []
    if out["sha_mismatches"]:
        failures.append("committed token hashes differ between CUBLAS off/on")
    if out["cached_mismatches"]:
        failures.append("cached token counts differ between CUBLAS off/on")
    if out["missing_server_rows"]:
        failures.append("one or more requests is missing its server receipt")
    c1 = records["cublas1"]["cases"]
    draft_exactness = []
    for key, row in sorted(c1.items()):
        if not row.get("drafted"):
            continue
        nd_key = key.replace(".draft", ".nodraft")
        nd = c1.get(nd_key)
        if not nd:
            continue
        a = (row.get("srv") or {}).get("sha") or row.get("text_sha")
        b = (nd.get("srv") or {}).get("sha") or nd.get("text_sha")
        if a != b:
            draft_exactness.append({"key": key, "draft_sha": a, "nodraft_sha": b})
    if draft_exactness:
        failures.append("drafted and draft:false committed hashes differ with CUBLAS active")
    acc = {arm: acceptance(records[arm]["cases"]) for arm in sorted(records)}
    long_d = c1.get("greedy_long_speed.r1.draft") or {}
    long_nd = c1.get("greedy_long_speed.r1.nodraft") or {}
    d_rate = server_rate(long_d)
    nd_rate = server_rate(long_nd)
    speedup = (d_rate / nd_rate) if d_rate and nd_rate else None
    if not acc["cublas1"]["proposed"] or acc["cublas1"]["accepted"] <= 0:
        failures.append("no positive draft acceptance with CUBLAS active")
    if speedup is None or speedup <= 1.0:
        failures.append("no measured draft decode speedup with CUBLAS active")
    out.update({
        "mode": "cublas",
        "draft_vs_nodraft_mismatches_cublas1": draft_exactness,
        "acceptance": acc,
        "cublas1_long_decode": {
            "draft_srv_tok_s": d_rate,
            "nodraft_srv_tok_s": nd_rate,
            "speedup": speedup,
        },
        "failures": failures,
        "pass": not failures,
    })
    return out


def summarize_vocab(records, expected):
    out = summarize_common(records)
    failures = []
    if out["sha_mismatches"]:
        failures.append("committed token hashes differ across vocabulary-cap arms")
    if out["cached_mismatches"]:
        failures.append("cached token counts differ across vocabulary-cap arms")
    if out["missing_server_rows"]:
        failures.append("one or more requests is missing its server receipt")
    widths = {}
    acc = {}
    long_rates = {}
    for arm, want in expected.items():
        got = records[arm].get("selected_width")
        widths[arm] = {"expected": want, "observed": got}
        if got != want:
            failures.append(f"selected draft-head width for {arm}: expected {want}, observed {got}")
        acc[arm] = acceptance(records[arm]["cases"])
        long_rates[arm] = server_rate(records[arm]["cases"].get("greedy_long_speed.r1.draft"))
        if not acc[arm]["proposed"] or acc[arm]["accepted"] <= 0:
            failures.append(f"no positive draft acceptance for {arm}")
    out.update({
        "mode": "vocab",
        "selected_width": widths,
        "acceptance": acc,
        "greedy_long_draft_srv_tok_s": long_rates,
        "failures": failures,
        "pass": not failures,
    })
    return out


def write_markdown(path, summary, records):
    lines = []
    lines.append(f"# TensorFold {summary['mode']} parity receipt")
    lines.append("")
    lines.append(f"- verdict: {'PASS' if summary['pass'] else 'FAIL'}")
    if summary.get("failures"):
        lines.append("- failures: " + "; ".join(summary["failures"]))
    lines.append("")
    lines.append("| arm | accepted/proposed | ratio | width | long draft tok/s |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm in sorted(records):
        acc = summary.get("acceptance", {}).get(arm, {})
        width = (summary.get("selected_width", {}).get(arm) or {}).get("observed", "")
        rate = summary.get("greedy_long_draft_srv_tok_s", {}).get(arm, "")
        if summary["mode"] == "cublas":
            rate = ""
        lines.append(f"| {arm} | {acc.get('accepted','?')}/{acc.get('proposed','?')} | {acc.get('ratio',0):.4f} | {width} | {rate} |")
    if summary["mode"] == "cublas" and "cublas1_long_decode" in summary:
        sp = summary["cublas1_long_decode"]
        lines.append("")
        lines.append(f"CUBLAS=1 long greedy decode: draft {sp['draft_srv_tok_s']} tok/s, draft:false {sp['nodraft_srv_tok_s']} tok/s, speedup {sp['speedup']}.")
    lines.append("")
    lines.append("| key | sha equal | cached equal |")
    lines.append("|---|---:|---:|")
    bad_sha = {x["key"] for x in summary.get("sha_mismatches", [])}
    bad_cached = {x["key"] for x in summary.get("cached_mismatches", [])}
    for key in summary.get("keys", []):
        lines.append(f"| {key} | {'no' if key in bad_sha else 'yes'} | {'no' if key in bad_cached else 'yes'} |")
    lines.append("")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cublas", "vocab"], required=True)
    ap.add_argument("--tf-bin", default="/opt/bench/tf-src/zig-out/native/bin/tensorfold-native")
    ap.add_argument("--pack-dir", default="/opt/bench/models/kearuga-fitq2")
    ap.add_argument("--drafter-dir", default="/opt/bench/models/dflash2-radixark-bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="kearuga-fitq2")
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--boot-timeout", type=int, default=720)
    ap.add_argument("--request-timeout", type=int, default=300)
    ap.add_argument("--vocab-prefix", type=int, default=32768)
    ap.add_argument("--vocab-stock", type=int, default=98592)
    ap.add_argument("--full-vocab", type=int, default=248320)
    ap.add_argument("--prices", default="20.46,22.32,24.18,26.04,27.90,29.76,31.62,33.48,10.69")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.mode == "cublas":
        arms = [
            ("cublas0", {"TF_QWEN4_DFLASH_CUBLAS": "0"}),
            ("cublas1", {"TF_QWEN4_DFLASH_CUBLAS": "1"}),
        ]
    else:
        arms = [
            ("vocab_unset", {}),
            ("vocab_zero", {"TF_QWEN4_DFLASH_VOCAB": "0"}),
            ("vocab_prefix", {"TF_QWEN4_DFLASH_VOCAB": str(args.vocab_prefix)}),
            ("vocab_stock", {"TF_QWEN4_DFLASH_VOCAB": str(args.vocab_stock)}),
        ]
    for _, env in arms:
        env["TF_QWEN4_DFLASH_PRICES_MS"] = args.prices

    envtxt = {
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "args": vars(args),
        "arms": {name: env for name, env in arms},
    }
    with open(os.path.join(args.out, "environment.json"), "w") as f:
        json.dump(envtxt, f, indent=2)

    records = {}
    failed_boot = None
    for arm, env in arms:
        print(f"=== BOOT {arm} {dt.datetime.now(dt.timezone.utc).isoformat()} ===", flush=True)
        proc = None
        try:
            proc = start_server(args, arm, env)
            probe = run_probe(args, arm)
            log_path = os.path.join(args.out, f"{arm}.serve.log")
            probe["selected_width"] = selected_width(log_path, args.full_vocab)
            records[arm] = probe
            with open(os.path.join(args.out, f"{arm}.cases.json"), "w") as f:
                json.dump(probe, f, indent=2)
        except Exception as e:
            failed_boot = f"{arm}: {e}"
            print(f"BOOT_OR_PROBE_FAILED {failed_boot}", flush=True)
            break
        finally:
            if proc is not None:
                stop_server(proc)
            time.sleep(2)
        print(f"=== DONE {arm} {dt.datetime.now(dt.timezone.utc).isoformat()} ===", flush=True)

    if failed_boot or len(records) != len(arms):
        summary = {"mode": args.mode, "pass": False, "failures": [failed_boot or "incomplete arms"]}
    elif args.mode == "cublas":
        summary = summarize_cublas(records)
    else:
        expected = {
            "vocab_unset": args.full_vocab,
            "vocab_zero": args.full_vocab,
            "vocab_prefix": args.vocab_prefix,
            "vocab_stock": args.vocab_stock,
        }
        summary = summarize_vocab(records, expected)

    summary["environment"] = envtxt
    with open(os.path.join(args.out, "parity.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_markdown(os.path.join(args.out, "summary.md"), summary, records)
    print(json.dumps({"pass": summary["pass"], "failures": summary.get("failures", [])}, indent=2))
    print(("PR_PARITY_OK" if summary["pass"] else "PR_PARITY_FAIL") + f" out={args.out}")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
