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
| 1 | 1/1 | 0 | 47.08 | 48.6 | 104.7 | 104.7 |
| 4 | 4/4 | 0 | 106.20 | 28.3 | 299.0 | 435.3 |
| 8 | 8/8 | 0 | 148.16 | 19.9 | 479.4 | 793.1 |
| 16 | 16/16 | 0 | 187.11 | 12.8 | 881.5 | 1571.6 |

