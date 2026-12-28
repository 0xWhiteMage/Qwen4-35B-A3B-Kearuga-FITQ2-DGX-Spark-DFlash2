# TensorFold Reproducible Benchmark Receipt

- **Model:** `kearuga-fitq2`
- **TensorFold CLI / Server:** `1.5.0` / `1.5.0`
- **Backend / Device:** `cuda` / `NVIDIA GB10`
- **Suite / Digest:** `concurrency` (`7cc70a06df36`)
- **Verdict:** `PASS` (exact=`unavailable`, errors=`0`, token_sha256=`-`)

## Reproducible Command

```sh
tensorfold bench --url 'http://127.0.0.1:8899' --model 'kearuga-fitq2' --suite concurrency --concurrency 1,8,16,32 --max-tokens 128 --seed 20261220 --timeout 300
```

## Concurrent Multi-Stream Throughput

| Concurrency | OK / Total | Failed | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | 0 | 46.38 | 48.6 | 139.5 | 139.5 |
| 8 | 8/8 | 0 | 142.95 | 19.3 | 539.5 | 941.2 |
| 16 | 16/16 | 0 | 180.83 | 12.4 | 907.6 | 1613.0 |
| 32 | 32/32 | 0 | 216.40 | 7.6 | 1713.1 | 3204.8 |

