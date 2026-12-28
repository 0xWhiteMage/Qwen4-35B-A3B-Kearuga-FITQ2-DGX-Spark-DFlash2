# TensorFold Reproducible Benchmark Receipt

- **Model:** `kearuga-fitq2`
- **TensorFold CLI / Server:** `1.5.0` / `1.5.0`
- **Backend / Device:** `cuda` / `NVIDIA GB10`
- **Suite / Digest:** `concurrency` (`6ca58ca22177`)
- **Verdict:** `PASS` (exact=`unavailable`, errors=`0`, token_sha256=`-`)

## Reproducible Command

```sh
tensorfold bench --url 'http://127.0.0.1:8899' --model 'kearuga-fitq2' --suite concurrency --concurrency 1,2,4,8 --max-tokens 128 --seed 20261220 --timeout 300
```

## Concurrent Multi-Stream Throughput

| Concurrency | OK / Total | Failed | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1/1 | 0 | 47.84 | 49.5 | 102.6 | 102.6 |
| 2 | 2/2 | 0 | 70.91 | 37.1 | 181.0 | 225.5 |
| 4 | 4/4 | 0 | 106.51 | 28.3 | 286.4 | 419.4 |
| 8 | 8/8 | 0 | 148.41 | 19.9 | 475.7 | 786.3 |

