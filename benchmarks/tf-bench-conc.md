# TensorFold Reproducible Benchmark Receipt

- **Model:** `kearuga-tb-fitq201`
- **TensorFold CLI / Server:** `1.4.10` / `1.4.10`
- **Backend / Device:** `cuda` / `NVIDIA GB10`
- **Suite / Digest:** `concurrency` (`f1fcd644399d`)
- **Verdict:** `PASS` (exact=`unavailable`, errors=`0`, token_sha256=`-`)

## Reproducible Command

```sh
tensorfold bench --url 'http://127.0.0.1:8899' --model 'kearuga-tb-fitq201' --suite concurrency --concurrency 1,4 --max-tokens 128 --seed 20261220 --timeout 300
```

## Concurrent Multi-Stream Throughput

| Concurrency | OK / Total | Failed | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | 0 | 28.95 | 32.5 | 502.9 | 502.9 |
| 4 | 4/4 | 0 | 69.70 | 19.3 | 752.8 | 1276.3 |

