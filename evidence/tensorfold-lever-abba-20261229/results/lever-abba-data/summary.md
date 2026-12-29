# TensorFold lever ABBA summary

Order: `base-r1, fp8-r1, suffix-r1, fp8_suffix-r1, fp8_suffix-r2, suffix-r2, fp8-r2, base-r2`

| Arm | Boots | Load s | Exact all | code_off tok/s | prose_off | json_off | copy_repeat_off | copy speedup | C4 agg tok/s | C4 speedup |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 2 | 37.6 | yes | 105.23 | 68.37 | 77.97 | 227.45 | 1.000 | 110.98 | 1.000 |
| fp8 | 2 | 39.6 | yes | 103.77 | 69.07 | 78.94 | 221.57 | 0.974 | 111.84 | 1.008 |
| suffix | 2 | 41.8 | yes | 108.27 | 69.84 | 76.75 | 220.20 | 0.968 | 112.22 | 1.011 |
| fp8_suffix | 2 | 42.0 | yes | 105.68 | 68.51 | 78.44 | 221.21 | 0.973 | 112.91 | 1.017 |

| Arm | Workload | tok/s each boot | accepted/proposed | accept ratio |
| --- | --- | --- | ---: | ---: |
| base | code_off | 102.69, 107.77 | 626/1022 | 0.613 |
| base | prose_off | 69.20, 67.54 | 515/1271 | 0.405 |
| base | json_off | 78.58, 77.35 | 552/1228 | 0.450 |
| base | copy_repeat_off | 227.94, 226.97 | 628/656 | 0.957 |
| fp8 | code_off | 104.10, 103.44 | 620/965 | 0.642 |
| fp8 | prose_off | 68.05, 70.09 | 511/1180 | 0.433 |
| fp8 | json_off | 79.30, 78.59 | 563/1293 | 0.435 |
| fp8 | copy_repeat_off | 221.33, 221.82 | 628/664 | 0.946 |
| suffix | code_off | 109.05, 107.49 | 632/999 | 0.633 |
| suffix | prose_off | 70.13, 69.55 | 511/1099 | 0.465 |
| suffix | json_off | 75.71, 77.80 | 558/1366 | 0.408 |
| suffix | copy_repeat_off | 219.96, 220.44 | 621/645 | 0.963 |
| fp8_suffix | code_off | 106.87, 104.49 | 624/973 | 0.641 |
| fp8_suffix | prose_off | 67.71, 69.32 | 518/1305 | 0.397 |
| fp8_suffix | json_off | 78.99, 77.89 | 567/1415 | 0.401 |
| fp8_suffix | copy_repeat_off | 220.31, 222.11 | 622/646 | 0.963 |

Exactness column is the server/hash comparison of drafted generation against `draft:false` on `code_off` for every boot.
