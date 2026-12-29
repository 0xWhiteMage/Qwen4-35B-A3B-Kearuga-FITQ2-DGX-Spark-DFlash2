# TensorFold lever ABBA summary

Order: `fp8-r1, base-r1, fp8_suffix-r1, suffix-r1, suffix-r2, fp8_suffix-r2, base-r2, fp8-r2`

| Arm | Boots | Load s | Exact all | code_off tok/s | prose_off | json_off | copy_repeat_off | copy speedup | C4 agg tok/s | C4 speedup |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 2 | 42.0 | yes | 107.54 | 68.47 | 78.27 | 225.37 | 1.000 | 111.31 | 1.000 |
| fp8 | 2 | 42.0 | yes | 113.55 | 73.66 | 82.33 | 234.32 | 1.040 | 112.32 | 1.009 |
| suffix | 2 | 42.1 | yes | 106.09 | 69.20 | 78.72 | 215.98 | 0.958 | 112.55 | 1.011 |
| fp8_suffix | 2 | 42.0 | yes | 111.12 | 73.79 | 83.11 | 223.69 | 0.993 | 113.59 | 1.020 |

| Arm | Workload | tok/s each boot | accepted/proposed | accept ratio |
| --- | --- | --- | ---: | ---: |
| base | code_off | 107.64, 107.44 | 628/974 | 0.645 |
| base | prose_off | 68.87, 68.07 | 498/1047 | 0.476 |
| base | json_off | 78.84, 77.69 | 563/1356 | 0.415 |
| base | copy_repeat_off | 223.21, 227.52 | 628/668 | 0.940 |
| fp8 | code_off | 115.03, 112.06 | 633/1029 | 0.615 |
| fp8 | prose_off | 74.21, 73.12 | 527/1353 | 0.390 |
| fp8 | json_off | 83.70, 80.96 | 562/1352 | 0.416 |
| fp8 | copy_repeat_off | 234.01, 234.63 | 628/660 | 0.952 |
| suffix | code_off | 106.38, 105.81 | 625/973 | 0.642 |
| suffix | prose_off | 68.85, 69.55 | 515/1235 | 0.417 |
| suffix | json_off | 77.69, 79.76 | 559/1285 | 0.435 |
| suffix | copy_repeat_off | 214.33, 217.62 | 618/641 | 0.964 |
| fp8_suffix | code_off | 110.14, 112.09 | 627/1001 | 0.626 |
| fp8_suffix | prose_off | 73.81, 73.77 | 528/1342 | 0.393 |
| fp8_suffix | json_off | 82.38, 83.84 | 564/1311 | 0.430 |
| fp8_suffix | copy_repeat_off | 219.73, 227.66 | 620/643 | 0.964 |

Exactness column is the server/hash comparison of drafted generation against `draft:false` on `code_off` for every boot.
