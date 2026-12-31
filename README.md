<div align="center">

![Kearuga — Qwen4-35B-A3B FITQ 2.0 on DGX Spark](assets/header.png)

# Qwen4-35B-A3B · FITQ 2.0 + DFlash2 for DGX Spark

**Outperform Official FP8 in 24.8 GiB of GPU weights — at up to 111.6 tok/s on a single DGX Spark.**

[![Hardware](https://img.shields.io/badge/DGX_Spark-GB10_(sm__121)-76b900)](#will-it-fit-on-my-machine)
[![Format](https://img.shields.io/badge/FITQ_2.0-5.70_bpw-7854d8)](#why-this-release)
[![Speed](https://img.shields.io/badge/DFlash2-111.6_tok%2Fs-275cbd)](#speed-that-feels-instant)
[![QuantMark](https://img.shields.io/badge/QuantMark-%2315%2F164_(%231_FITQ)-2ea043)](https://kindlingai.github.io/quantmark/models/qwen4/)
[![Weights](https://img.shields.io/badge/Hugging_Face-weights-ffd21e)](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)
[![ModelScope](https://img.shields.io/badge/ModelScope-mirror-624aff)](https://www.modelscope.cn/models/WhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)
[![Checks](https://github.com/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2/actions/workflows/checks.yml/badge.svg)](https://github.com/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2/actions/workflows/checks.yml)
[![Follow on X](https://img.shields.io/badge/X-@0xWhiteMage-000000?logo=x&logoColor=white)](https://x.com/0xWhiteMage)
[![Donate on Ko-fi](https://img.shields.io/badge/Ko--fi-Donate-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/0xwhitemage)

[Why this release](#why-this-release) · [Quality](#quality-that-holds-up-against-fp8) · [Speed](#speed-that-feels-instant) · [Engines](#pick-your-engine) · [Quick start](#quick-start) · [Footprint](#will-it-fit-on-my-machine) · [API](#try-your-first-request) · [Credits](#credits-and-licences)

</div>

---

Running a 35B MoE model locally usually forces a painful trade: **give up accuracy for VRAM, or give up speed waiting for tokens.**

This release ends that trade on a single 128 GB **NVIDIA DGX Spark (GB10)**. **[Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)** delivers **#15 of 164** on the live QuantMark Qwen4 leaderboard — **#1 among all FITQ models by 22 places**, ahead of Official FP8 at a third fewer GPU bits — and pairs it with a **byte-exact measured TensorFold DFlash2 recipe**, plus source-routed launchers for **TandemEngine** and **REXL3**.

### At a glance

| GPU weights (decoder) | QuantMark `fast_core` top-1 | Single-request code | Concurrent / Cold start |
| :---: | :---: | :---: | :---: |
| **24.8 GiB** *(6.08 bpw)* | **93.89%** *(#15 / 164 · #1 FITQ)* | **111.6 tok/s** *(exact)* | **216.4 tok/s · 32.7 s** |

---

## Why this release

- **Beats Official FP8 in a fraction of the GPU memory.** `93.89%` top-1 match at `24.8 GiB` GPU decoder weights (`6.08` eff. bpw, or **`5.85`** with host-mapped embeddings) versus Official FP8's `93.81%` at `36.9 GiB` (`9.05` eff. bpw).
- **3.5× faster answers, zero quality compromise.** Tuned DFlash2 drafting lifts single-request coding speed from `32.1` to **`111.6 tok/s`** while keeping greedy output identical to drafting off — and cuts cold start from **40.5 minutes to 32.7 seconds**.
- **Built to drop into your workflow.** One repo gives you turnkey launchers for three engines — **TensorFold** (fastest native FITQ 2.0), **TandemEngine** (MXFP8 serving), and **REXL3** (EXL3 export) — plus every benchmark receipt behind the numbers.
- **Precision only where it pays.** Sensitive layers — embeddings, LM head, norms, routers, gates, and the `38.15 GiB` PLE n-gram table — stay exact BF16/FP32. Dense projections stay `plain8`. Only the bulk routed experts compress (`fq5`/`fq6` by sensitivity).

> Want to see how those numbers stack up against every top quant on the leaderboard? Start with the frontier below.

---

## Quality that holds up against FP8

**Smaller models usually show their cracks first in long reasoning and code.** Here, sensitivity-driven `fq5`/`fq6` expert allocation plus exact anchors keep Qwen4-35B-A3B right on the QuantMark Pareto frontier — **+1.43 points above the previous #1 FITQ release (`#37`)**.

![QuantMark Qwen4 Quality Frontier](assets/quantmark-frontier.png)

Source: live [QuantMark Qwen4 leaderboard](https://kindlingai.github.io/quantmark/models/qwen4/) (PR [`#49`](https://github.com/kindlingai/quantmark/pull/49) merged 28 Dec 2026; snapshot in [`benchmarks/live-leaderboard-20261228.json`](benchmarks/live-leaderboard-20261228.json)).

| Rank | Model | Format | Eff. bpw | GPU GiB | `fast_core` top-1 | Macro KL |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 7 | IQ6R long-MTP (Radiance) | `rad` | 7.20 | 29.38 | 94.25% | 0.01875 *(top-20)* |
| 11 | Qwen4 SAGE REXL3 (5.64 bpw) | `exl3` | 6.29 | 25.65 | 94.05% | 0.02505 *(exact)* |
| 13 | Qwen4 EXLR8 v2 (5.55 bpw) | `exlr8-v2` | 6.01 | 24.51 | 93.97% | 0.02551 *(exact)* |
| 14 | IQ5R V4 DF2 1215 | `rad` | 5.59 | 22.80 | 93.92% | 0.02123 *(top-20)* |
| **15** | **Qwen4 Kearuga FITQ 2.0 (5.70 bpw)** | **`fitq2`** | **6.08**\* | **24.82** | **93.89%** | **0.01744 *(top-20)*** |
| 16 | Qwen4 EXLR8 v3 (32GB) | `exlr8-v2` | 5.83 | 23.77 | 93.85% | 0.02562 *(exact)* |
| 18 | Qwen4 Official (FP8) | `fp8` | 9.05 | 36.91 | 93.81% | 0.02682 *(exact)* |
| 37 | Qwen4 Launch80 FITQ *(prior #1 FITQ)* | `fitq` | 5.06 | — | 92.46% | 0.03746 *(exact)* |

*\*`6.08` default GPU embeddings; **`5.85`** with `--embedding-residency host`. Top-1 match rate is token-level and directly comparable across modes. Top-20 API KL is a lower bound and is not directly comparable in level to full-vocab exact KL.*

<details>
<summary><strong>See full neighbor table, per-domain KL, and evaluation details</strong></summary>

- **Full-vocabulary local evaluation** (`fitq.eval`, 70 `fast_core` rows / 72,743 tokens): `kl_mean` **0.024028**, domain-macro **0.025181**, top-1 **94.18%**, top-5 **99.82%**, `kl_p99` **0.31589** ([`benchmarks/BENCHMARKS.json`](benchmarks/BENCHMARKS.json)).
- **Why scale healing isn't enabled:** both tested reversible scale-healing passes dipped slightly on QuantMark top-1 (−0.125 pt / −0.090 pt) despite lower internal validation KL, so both were reverted byte-exact ([`docs/conversion-recipe.md`](docs/conversion-recipe.md)).
- **Per-domain official KL (`topk_api_k20` lower bound; fidelity 98.27%, token-weighted KL 0.01970):**

| Domain | Tokens | Mean KL (lb) | Domain | Tokens | Mean KL (lb) |
| --- | ---: | ---: | --- | ---: | ---: |
| `reasoning` | 4,248 | 0.009632 | `canary_literary` | 13,222 | 0.016892 |
| `canary_syslogs` | 7,234 | 0.010721 | `canary_scientific` | 13,370 | 0.017305 |
| `realmark_sessions` | 5,562 | 0.012758 | `agentic` | 3,235 | 0.018393 |
| `prose` | 5,706 | 0.015121 | `multilingual` | 4,449 | 0.018924 |
| `code` | 2,359 | 0.015582 | `canary_legal` | 13,358 | 0.039110 |

- **Additional nearby arms (#8–#21):** EXLR8 v2 k6 (`#8`, 94.14% @ 6.42), Unsloth Q8_0 (`#9`, 94.09% @ 8.72), netprojects Q8_0 (`#10`, 94.06% @ 8.72), EXLR8 v3 64U (`#12`, 94.01% @ 6.23), netprojects Q6_K_XL (`#17`, 93.83% @ 6.94), EXLR8 v2 k5 (`#19`, 93.76% @ 5.50), EXLR8 v2 4.90 (`#20`, 93.73% @ 5.41), agentionai AP Q5_K_M (`#21`, 93.67% @ 6.23).

</details>

> Quality gets you in the door. **Speed decides whether you actually enjoy using the model every day.**

---

## Speed that feels instant

**Out of the box, speculative decoding left most of its performance on the table.** In the archived 28 Dec DGX Spark sweep with TensorFold `1.5.0` and DFlash2, this recipe went from **49 tok/s plain** to **111.6 tok/s on code**, **87.7 tok/s on thinking math**, and **216.4 tok/s across 32 concurrent streams** — while every single drafted token matched greedy decoding exactly.

> Measurement status: those full-matrix speeds were recorded on predecessor serving branch `eefe98f7a`. The current serving branch `746bbf692f` (= adoption-validated `9db0059ba2` + harness-only oracle fix) is merged with upstream `main` of 30 Dec and carries the reviewed successors of the same opt-ins plus FP8-pruned draft-head support and the validated long/wide-prefill fix. A focused 29 Dec GB10 rerun passed exactness on every boot and measured another **+4–8% serial speed** from the optional FP8-pruned prototype; it is narrower evidence, not a repeat of the full 36-arm matrix. The 31 Dec adoption validation passed all serving gates — 14/14 exactness, 4/4 boot corners, 7,481-token long context, speed ratios 1.04/1.01 vs archived references.

> **Numeric contract:** “exact” in the speed table means drafted greedy output matched the corresponding non-drafted greedy output token-for-token in those archived runs. The current TensorFold FITQ2 CUDA path still uses runtime block-128 int8 activation quantization (A8); it is **not** exact-activation or zero-loss BF16 serving. The downstream-only `TF_QWEN4_DFLASH_CUBLAS=1` launcher opt-in may also change draft-internal projection bits even when final verified tokens match; use `TENSORFOLD_OPTINS=0` for the staged row-dot baseline. See [the TensorFold recipe](docs/recipes/tensorfold.md#numeric-contract-runtime-a8-not-exact-activation-execution).

![Serving speed on one DGX Spark](assets/serving-performance.png)

### Pick the profile that fits your day

Every launcher mode below maps to a verified configuration in [`scripts/serve_tensorfold.sh`](scripts/serve_tensorfold.sh):

| What you're doing | Launcher mode | Headline speed | Why pick it |
| --- | --- | --- | --- |
| **Everyday coding & chat** *(recommended)* | `MODE=balanced` | **111.6 tok/s** code · **119.6 tok/s** C4 | Best all-around mix of single-user speed and 4-slot headroom |
| **Solo speed & structured JSON** | `MODE=single` | **83.3 tok/s** JSON · **60.3 tok/s** `tg128` | Maximum single-stream responsiveness |
| **Deep math & reasoning** | `MODE=math` *(w/ `incoai`)* | **87.7 tok/s** math · **61.8 tok/s** `tg128` | `65k` pruned head + `incoai` drafter shines on reasoning traces |
| **Shared team server** | `MODE=batch` *(or `plain`)* | **187.9 tok/s** C16 DF2 · **202.0** plain | Up to 16–32 concurrent requests (`216.4 tok/s` at C32) |
| **Tightest GPU footprint** | `MODE=low-vram` | **106.7 tok/s** code · **5.85** eff. bpw | Moves `0.95 GiB` embeddings to host RAM, `65k` context included |

### Where did the 3.5× jump come from?

**If you've ever wondered why DFlash2 felt underwhelming with default settings, this chart shows the whole story.** Each step kept exact greedy output while chipping away at startup time, wasted draft depth, and BF16 projection overhead.

![From 32 to 112 tok/s: what each step added](assets/optimization-progression.png)

- **74–116× faster startup:** parallel shard verification plus local NVMe storage dropped cold start from **40.5 min to 32.7 s** (`21 s` warm).
- **Stop under-drafting:** unpriced defaults only proposed 1.5–2.6 tokens per round. Measured round-cost pricing unlocks full draft depth (+24–34% immediately).
- **Cut draft-round overhead by 4 ms:** cached `cuBLASLt` BF16 projections, a `98,592`-row pruned draft head, and lone-stream pricing under `--parallel > 1` cut drafter cost down to **5.02 ms/round**.

> Want all 36 benchmark runs, OLS equations, CUDA profiling, and rejected knobs (like `TF_QWEN4_FUSED_ARGMAX=1`, which measured −2.8% slower)? Dive into **[docs/serving-levers.md](docs/serving-levers.md)**.

---

## Pick your engine

**Already invested in a serving stack? You don't have to switch.** This single repository ships turnkey launchers and source-verified recipes for all three engines.

```text
Your OpenAI-compatible client
        │
        ├── TensorFold 1.5.0 ── Native FITQ 2.0 CUDA (25.6 GiB GPU + 38.2 GiB host PLE) + DFlash2
        ├── TandemEngine     ── Native FITQ loader → MXFP8 (~79 GiB total) + DFlash2 / MTP
        └── REXL3            ── Lossy FITQ 2.0 → EXL3 bridge (≥150 GiB disk) + EXL3 DFlash2
```

| Engine | Best for | Recipe & launcher | Current status |
| --- | --- | --- | --- |
| **TensorFold** *(Apache-2.0)* | **Lowest VRAM & fastest measured DGX Spark speed** | **[TensorFold recipe](docs/recipes/tensorfold.md)** · [`serve_tensorfold.sh`](scripts/serve_tensorfold.sh) | Serving branch `746bbf692f` (= adoption-validated `9db0059ba2` + harness-only oracle fix) merged with upstream `main` of 30 Dec, adoption-validated 31 Dec on GB10 incl. fitq-contract 85/85 device pass; focused lever evidence archived |
| **TandemEngine** *(AGPL-3.0)* | Users already running Tandem's MXFP8 runtime | **[Tandem recipe](docs/recipes/tandem.md)** · [`serve_tandem.sh`](scripts/serve_tandem.sh) | **#195 merged upstream** · GPU gate pending |
| **REXL3** *(AGPL-3.0)* | Exporting to EXL3 for REXL3's runtime | **[REXL3 recipe](docs/recipes/rexl3.md)** · [`convert_rexl3.sh`](scripts/convert_rexl3.sh) · [`serve_rexl3.sh`](scripts/serve_rexl3.sh) | Fork-only (`#273`/`#274` closed upstream) · GB10 serve pending |

> **TensorFold serving caveat — resolved 31 Dec:** the pre-integration pin `a17aaab15` had a long/wide-prefill defect (a fresh non-drafted 1,082-token prompt failed with `Qwen4ProjectionShape`). The serving branch is now `746bbf692f` (= `9db0059ba2`, which carries the fix and passed adoption validation on GB10 — wide prefill exact to 7,481-token prompts, drafted/non-drafted token-identical — plus the harness-only fq10 oracle fix, device-validated 85/85 on the same day); evidence in [`evidence/tensorfold-lever-abba-20261229/adoption-validation/`](evidence/tensorfold-lever-abba-20261229/). Anyone who cloned the branch before 31 Dec should `git pull` (or check out `serve/kearuga-qwen4-fitq2-preintegration-rollback` only to reproduce the old behavior).

> Ready to spin it up? Copy three commands below and you're serving locally.

---

## Quick start

### 1. Download and verify the weights

```bash
# Hugging Face (primary)
hf download 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local-dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw

# Or ModelScope mirror
modelscope download --model WhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
  --local_dir ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw

# Optional integrity check (33,164 payload hashes; expects PASS / d8685f46...)
python -m fitq.cli verify ./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw
```

### 2. Launch your engine

#### Option A — TensorFold *(recommended, fastest measured on DGX Spark)*

```bash
# 1. Build with Zig 0.17.0 + CUDA 13 (see docs/recipes/tensorfold.md for tokenizer copy note)
git clone -b serve/kearuga-qwen4-fitq2-dflash2 https://github.com/0xWhiteMage/TensorFold.git && cd TensorFold
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc

# 2. Download the DFlash2 drafter (RadixArk default; incoai optional for math)
hf download RadixArk/Qwen4-35B-A3B-DFlash2 --local-dir ./Qwen4-35B-A3B-DFlash2

# 3. Serve — modes: balanced | single | math | batch | low-vram | plain
PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
DRAFTER_DIR=./Qwen4-35B-A3B-DFlash2 \
MODE=balanced \
  bash scripts/serve_tensorfold.sh
```

#### Option B — TandemEngine *(MXFP8 runtime — merged upstream)*

```bash
git clone https://github.com/TandemLLM/TandemEngine.git

TANDEM_DIR=./TandemEngine \
PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
DRAFTER=dflash2 \
DRAFTER_DIR=./Qwen4-35B-A3B-DFlash2 \
DENSE_FMT=bf16 \
  bash scripts/serve_tandem.sh
```

#### Option C — REXL3 *(lossy FITQ 2.0 → EXL3 export)*

```bash
git clone -b engine/fitq-exl3-bridge https://github.com/0xWhiteMage/REXL3.git
# Build rexl3-serve + CUDA libgb_quant.so (see docs/recipes/rexl3.md), then:

REXL3_DIR=./REXL3 PACK_DIR=./Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw \
OUT_DIR=./qwen4-fitq2-exl3 BITS_PROFILE=balanced \
  bash scripts/convert_rexl3.sh

REXL3_DIR=./REXL3 EXL3_DIR=./qwen4-fitq2-exl3 DRAFT_DIR=./dflash2-exl3 \
SLOTS=16 MAX_MODEL_LEN=262144 PREFIX_CACHE=on \
  bash scripts/serve_rexl3.sh
```

---

## Will it fit on my machine?

**Know where every gigabyte goes before you download.** Target hardware is one **NVIDIA DGX Spark / ASUS GX10** (`sm_121`, 128 GB unified memory, `121 GiB` visible), Linux `aarch64`, with `63.8 GiB` free disk (`≥150 GiB` if running the REXL3 converter).

| Component | Size | Placement |
| --- | ---: | --- |
| Text decoder weights (`fq6` / `fq5` experts, `plain8` dense, exact anchors) | **24.82 GiB** | GPU *(effective **6.08 bpw**, or **5.85** with `MODE=low-vram`)* |
| Vision encoder | 0.42 GiB | GPU *(optional; skipped in Tandem/REXL3 launchers)* |
| MTP layer-0 | 0.41 GiB | GPU *(used by TandemEngine MTP fallback)* |
| Exact-BF16 PLE n-gram table | **38.15 GiB** | Host-mapped RAM / page cache |
| **On-disk total (20 shards + manifest)** | **63.82 GiB** | `68.5 GB` decimal |

- **TandemEngine:** repacks experts to MXFP8 (~38 GiB experts + 38.2 GiB host PLE + ~3 GiB dense ≈ **79 GiB total** on GB10).
- **Save ~1 GiB VRAM instantly:** `MODE=low-vram` (TensorFold `--embedding-residency host`) moves `0.95 GiB` BF16 embeddings to host RAM with near-zero speed impact (`106.7 tok/s` code, `119.2 tok/s` C4).

---

## Try your first request

All three launchers expose a local OpenAI-compatible endpoint (keep bound to `localhost`, or place behind SSH/auth before sharing over a network):

```bash
curl -N http://127.0.0.1:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kearuga-fitq2",
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in C."}],
    "stream": true,
    "stream_options": {"include_usage": true},
    "max_tokens": 1024,
    "temperature": 0.0
  }'
```

*TandemEngine and REXL3 default to port `8000` (check `/v1/models` for the served name). On TensorFold, add `"draft": false` to verify greedy output matches drafted decoding token-for-token.*

---

## What's verified — and what's open

Honest scope matters when you're betting your local stack on a recipe:

| Verified here | Not yet measured |
| --- | --- |
| Live QuantMark `fast_core` **#15 / 164** (PR [`#49`](https://github.com/kindlingai/quantmark/pull/49) merged) & full-vocab KL JSON | Task-accuracy suites (MMLU / GSM8K / HumanEval / tool calls) |
| 36-run TensorFold `1.5.0` DGX Spark DFlash2 sweep (all exact), `262k` context boot, host embeddings | Multi-node TP or sustained 64K–262K latency SLO |
| TandemEngine FITQ loader & passing CPU suite (3/3 green) | Full-model TandemEngine GPU speed / MXFP8 exactness |
| REXL3 FITQ 2.0 → EXL3 bridge & passing CI (10/10 green) | Lossy EXL3 pack quality / KL & DGX Spark serving speed |
| Turnkey launchers, conversion/eval scripts, and automated link/JSON CI | Bit-identical rebuilds across different CUDA / Zig / driver versions |

> TensorFold uses the combined `0xWhiteMage/TensorFold` serving branch while `#12327` and `#12414` remain upstream-review dependent; `#12418` is merged upstream, with the FP8-pruned extension still local prototype work. TandemEngine `#195` is merged upstream; REXL3 remains a maintained fork because upstream closed the bridge as out of scope.

---

## Hit a snag? Go deeper here

Hit a missing tokenizer error, slow FUSE cold start, or an OOM during conversion? Start with **[docs/troubleshooting.md](docs/troubleshooting.md)** — every fix comes straight from real runs on this exact model.

<details>
<summary><strong>Browse the full repository map</strong></summary>

```text
assets/                       Header banner, serving chart, QuantMark frontier & speedup ladder
docs/
  recipes/tensorfold.md       TensorFold build, tokenizer & DFlash2 guide
  recipes/tandem.md           TandemEngine native FITQ → MXFP8 guide
  recipes/rexl3.md            REXL3 FITQ 2.0 → EXL3 bridge guide
  conversion-recipe.md        FITQ 2.0.2 conversion settings & reverted heal notes
  serving-levers.md           All 36 DGX Spark runs, OLS fits, CUDA profile & rejected knobs
  troubleshooting.md          Common issues & verified fixes
patches/                      Archived Wave 3 measurement prototype (superseded by split TensorFold PRs)
benchmarks/                   Live QuantMark snapshot, official JSONs & raw DGX Spark receipts
scripts/                      Turnkey launchers + conversion, eval & benchmark scripts
.github/workflows/checks.yml  Automated JSON, link & syntax checks
INSIGHTS.md                   Architecture rationale & optimization takeaways
CHANGELOG.md                  Release & upstream PR history
summary.md                    One-page release summary
ATTRIBUTIONS.md               Credits & BibTeX citations
THIRD_PARTY_NOTICES.md        License boundary (Apache-2.0 / CC BY 4.0 / AGPL-3.0)
RELEASE_PROVENANCE.json       Source, converter, manifest & SHA-256 pins
```

</details>

---

## Credits and licences

This release stands on exceptional open-source work:

| Creator / contributor | Contribution |
| --- | --- |
| **Alibaba Cloud / Qwen Team** | `Qwen/Qwen4-35B-A3B` base model, architecture, tokenizer & Apache-2.0 LICENSE |
| **Morrowmake** | [FITQ](https://github.com/Morrowmake/fitq) v2.0.2 format, converter, verifier & calibration corpus (tooling Apache-2.0; spec CC BY 4.0) |
| **Kindling AI** | [QuantMark](https://github.com/kindlingai/quantmark) benchmark, teacher packs, `fast_core` split & live leaderboard (Apache-2.0) |
| **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2)** | `Qwen4-35B-A3B-DFlash2` drafter (`162f0a55c9d0`, Apache-2.0) — default balanced/code drafter |
| **[Inco AI (`incoai`)](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)** | `Qwen4-35B-A3B-DFlash2` drafter (`c57d1bbcaafd`, Apache-2.0, based on RadixArk) — math alternative; **z-lab** original DFlash research |
| **Ash (`ashhart`) & TensorFold contributors** | [TensorFold](https://github.com/ashhart/TensorFold) serving engine (Apache-2.0) & review |
| **`cantkow`** | FITQ 2.0 stack, `TF_QWEN4_PLE_POPULATE=1`, split MTP & Metal 3.2 kernels |
| **`abliter8-ai`, `joshuaswarren`, `amir-ag`, `nvmmonkey`** | DFlash2-on-FITQ, vectorized FITQ 2.0, config verify & CUDA graph OOM retry |
| **[`0xBakeer` & TandemLLM contributors](https://github.com/TandemLLM/TandemEngine)** | TandemEngine serving engine (AGPL-3.0) & review |
| **[`am423` & REXL3 contributors](https://github.com/REXL3/REXL3)** | REXL3 serving engine (AGPL-3.0) & review |
| **0xWhiteMage / Kearuga** | Quantized weights, QuantMark evaluation, DGX Spark DFlash2 tuning & this recipe |
| **NVIDIA, PyTorch, Triton, Zig & Rust contributors** | Hardware, CUDA, compiler & evaluation toolchain |

Authored docs, scripts, charts, and benchmark receipts are **Apache-2.0** (`LICENSE`). **TandemEngine** and **REXL3** are separately distributed **AGPL-3.0** projects and are not vendored here. No upstream endorsement is implied. Full BibTeX & notices: **[ATTRIBUTIONS.md](ATTRIBUTIONS.md)** · **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.

<div align="center">

<sub>Built by <a href="https://x.com/0xWhiteMage">@0xWhiteMage</a> · If this saved you hours or VRAM, consider supporting more open recipes on <a href="https://ko-fi.com/0xwhitemage">Ko-fi</a>.</sub>

</div>
