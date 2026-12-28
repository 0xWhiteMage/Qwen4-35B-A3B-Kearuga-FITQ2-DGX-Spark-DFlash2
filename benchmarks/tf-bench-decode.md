# TensorFold Reproducible Benchmark Receipt

- **Model:** `kearuga-tb-fitq201`
- **TensorFold CLI / Server:** `1.4.10` / `1.4.10`
- **Backend / Device:** `cuda` / `NVIDIA GB10`
- **Suite / Digest:** `decode` (`ceb1c962bf9f`)
- **Verdict:** `PASS` (exact=`unavailable`, errors=`0`, token_sha256=`ea032b3e8ed6`)

## Reproducible Command

```sh
tensorfold bench --url 'http://127.0.0.1:8899' --model 'kearuga-tb-fitq201' --suite decode --max-tokens 128 --seed 20261220 --timeout 300
```

## Sustained Single-Stream Decode

| Case | Tokens | TTFT (ms) | Decode (tok/s) | ITL p50 (ms) | ITL p95 (ms) | Token SHA-256 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `tg128` | 128 | 525.5 | 32.1 | 30.5 | 35.6 | `ea032b3e8ed6` |

