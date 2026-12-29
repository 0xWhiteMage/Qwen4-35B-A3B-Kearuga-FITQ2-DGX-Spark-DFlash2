# TensorFold vocab parity receipt

- verdict: PASS

| arm | accepted/proposed | ratio | width | long draft tok/s |
|---|---:|---:|---:|---:|
| vocab_prefix | 289/663 | 0.4359 | 32768 | 54.8 |
| vocab_stock | 302/564 | 0.5355 | 98592 | 65.2 |
| vocab_unset | 302/571 | 0.5289 | 248320 | 59.2 |
| vocab_zero | 303/566 | 0.5353 | 248320 | 59.3 |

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
