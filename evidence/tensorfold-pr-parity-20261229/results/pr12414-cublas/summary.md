# TensorFold cublas parity receipt

- verdict: PASS

| arm | accepted/proposed | ratio | width | long draft tok/s |
|---|---:|---:|---:|---:|
| cublas0 | 308/593 | 0.5194 |  |  |
| cublas1 | 298/573 | 0.5201 |  |  |

CUBLAS=1 long greedy decode: draft 59.4 tok/s, draft:false 35.6 tok/s, speedup 1.6685393258426966.

| key | sha equal | cached equal |
|---|---:|---:|
| greedy_above_block.r1.draft | yes | yes |
| greedy_above_block.r1.nodraft | yes | yes |
| greedy_at_block.r1.draft | yes | yes |
| greedy_at_block.r1.nodraft | yes | yes |
| greedy_below_block.r1.draft | yes | yes |
| greedy_below_block.r1.nodraft | yes | yes |
| greedy_long_speed.r1.draft | yes | yes |
| greedy_long_speed.r1.nodraft | yes | yes |
| greedy_warm.r1.draft | yes | yes |
| greedy_warm.r1.nodraft | yes | yes |
| greedy_warm.r2.draft | yes | yes |
| greedy_warm.r2.nodraft | yes | yes |
| sampled_above_block.r1.draft | yes | yes |
| sampled_above_block.r1.nodraft | yes | yes |
| sampled_below_block.r1.draft | yes | yes |
| sampled_below_block.r1.nodraft | yes | yes |
| sampled_warm.r1.draft | yes | yes |
| sampled_warm.r1.nodraft | yes | yes |
| sampled_warm.r2.draft | yes | yes |
| sampled_warm.r2.nodraft | yes | yes |
