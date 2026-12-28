# TensorFold Reproducible Benchmark Receipt

- **Model:** `kearuga-fitq2`
- **TensorFold CLI / Server:** `1.5.0` / `1.5.0`
- **Backend / Device:** `cuda` / `NVIDIA GB10`
- **Suite / Digest:** `concurrency` (`98ed56beed39`)
- **Verdict:** `PASS` (exact=`unavailable`, errors=`0`, token_sha256=`-`)

## Reproducible Command

```sh
tensorfold bench --url 'http://127.0.0.1:8899' --model 'kearuga-fitq2' --suite concurrency --concurrency 1,4,8,16 --max-tokens 128 --seed 20261220 --timeout 300
```

## Concurrent Multi-Stream Throughput

| Concurrency | OK / Total | Failed | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | 0 | 46.18 | 47.7 | 110.1 | 110.1 |
| 4 | 4/4 | 0 | 109.95 | 29.0 | 266.7 | 386.9 |
| 8 | 8/8 | 0 | 156.90 | 20.9 | 429.9 | 705.9 |
| 16 | 16/16 | 0 | 202.02 | 13.6 | 783.3 | 1382.7 |

