# TensorFold Reproducible Benchmark Receipt

- **Model:** `kearuga-fitq2`
- **TensorFold CLI / Server:** `1.5.0` / `1.5.0`
- **Backend / Device:** `cuda` / `NVIDIA GB10`
- **Suite / Digest:** `concurrency` (`e208dd19e572`)
- **Verdict:** `PASS` (exact=`unavailable`, errors=`0`, token_sha256=`-`)

## Reproducible Command

```sh
tensorfold bench --url 'http://127.0.0.1:8899' --model 'kearuga-fitq2' --suite concurrency --concurrency 1,2,4 --max-tokens 128 --seed 20261220 --timeout 300
```

## Concurrent Multi-Stream Throughput

| Concurrency | OK / Total | Failed | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | 0 | 47.91 | 49.5 | 103.0 | 103.0 |
| 2 | 2/2 | 0 | 70.92 | 37.2 | 188.8 | 232.9 |
| 4 | 4/4 | 0 | 107.23 | 28.4 | 284.2 | 421.6 |

