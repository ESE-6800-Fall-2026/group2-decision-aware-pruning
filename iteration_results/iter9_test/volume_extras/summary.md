# Iteration 9 summary

GPU: Tesla T4, 15360 MiB, 580.82.07, 7.5

* Hooks reproduce FastJEV 6: see §5.
* Latency model: per-unit savings rescaled by 1.12; budgets T6 9.82, T8 17.79 ms (merged: {'T11': 'T8', 'T6+prefix': 'T8'}).
* Reused from /content/drive/MyDrive/ese6800_omnijev/results/iter7_t4_float16: 0 files (identical configurations only).
* Selected for test: D = Tien ranked 6 +prefix +comp vs ['FastJEV 11', 'FastJEV-J 13 [our calib]'], F = Tien ranked 8 +prefix +comp (M = Tien ranked 8 +prefix +comp).
* E1 (recalibration-aware selection): S1 = None vs []; median share of damage left after removing the shared shift 0.99.
* E2 (prefix exit): S2 = None vs None; development: FastJEV 6 +prefix +comp +exit: exits ai2d 0.00, pope 99.60%, 1.27x its base; FastJEV 6 +exit: exits ai2d 0.00, pope 100.00%, 1.19x its base; dense +exit: exits ai2d 0.00, pope 100.00%, 1.28x its base.
* E3 (prefix-only FFN skips): timing gate GO; rows ['FastJEV 6 +prefix +comp +prefix FFN 3ms', 'FastJEV 6 +prefix +comp +prefix FFN 6ms'].

## Development, all configurations
| config | family | speedup AI2D / POPE | AI2D acc | Δ vs FastJEV 6 | ECE raw / T | POPE acc | Δ vs FastJEV 6 | ECE raw / T |
|---|---|---|---|---|---|---|---|---|
| dense | reference | 1.00 / 1.00 | 61.6 | -0.8 [-3.2, +1.4] | 5.8 / 6.9 | 80.4 | +1.2 [+0.4, +2.2] | 12.1 / 7.8 |
| S | reference | 0.96 / 0.98 | 61.6 | -0.8 [-3.2, +1.4] | 5.8 / 6.9 | 80.4 | +1.2 [+0.4, +2.2] | 12.1 / 7.8 |
| FastJEV 6 | FastJEV (published) | 1.08 / 1.06 | 62.4 | – | 5.6 / 5.6 | 79.2 | – | 7.0 / 10.6 |
| FastJEV 8 | FastJEV (published) | 1.12 / 1.12 | 62.8 | +0.4 [-1.6, +2.4] | 5.9 / 4.6 | 77.6 | -1.6 [-2.8, -0.6] | 7.7 / 8.6 |
| FastJEV 11 | FastJEV (published) | 1.15 / 1.16 | 60.2 | -2.2 [-5.2, +0.8] | 14.1 / 6.2 | 73.4 | -5.8 [-8.2, -3.6] | 13.0 / 11.1 |
| FastJEV 14 | FastJEV (published) | 1.18 / 1.19 | 25.6 | -36.8 [-42.2, -31.4] | 2.0 / 0.4 | 49.2 | -30.0 [-34.2, -25.8] | 24.5 / 26.8 |
| FastJEV-J 2 [our calib] | FastJEV criterion, our calib | 1.01 / 1.01 | 62.0 | -0.4 [-2.8, +2.0] | 5.5 / 7.6 | 80.0 | +0.8 [+0.2, +1.6] | 10.6 / 8.0 |
| FastJEV-J 4 [our calib] | FastJEV criterion, our calib | 1.07 / 1.03 | 61.4 | -1.0 [-3.6, +1.4] | 3.6 / 4.8 | 80.0 | +0.8 [+0.2, +1.6] | 9.9 / 7.9 |
| FastJEV-J 6 [our calib] | FastJEV criterion, our calib | 1.13 / 1.07 | 60.4 | -2.0 [-4.8, +0.8] | 3.9 / 6.9 | 80.0 | +0.8 [+0.2, +1.6] | 8.3 / 8.5 |
| FastJEV-J 8 [our calib] | FastJEV criterion, our calib | 1.12 / 1.08 | 56.6 | -5.8 [-9.0, -2.8] | 7.5 / 8.9 | 79.8 | +0.6 [+0.0, +1.4] | 8.0 / 7.5 |
| FastJEV-J 9 [our calib] | FastJEV criterion, our calib | 1.13 / 1.10 | 51.8 | -10.6 [-14.8, -6.8] | 5.3 / 5.3 | 78.2 | -1.0 [-2.0, -0.2] | 9.2 / 7.9 |
| FastJEV-J 10 [our calib] | FastJEV criterion, our calib | 1.12 / 1.13 | 45.0 | -17.4 [-22.0, -13.0] | 7.3 / 4.5 | 77.4 | -1.8 [-3.0, -0.8] | 8.4 / 4.8 |
| FastJEV-J 11 [our calib] | FastJEV criterion, our calib | 1.14 / 1.12 | 45.0 | -17.4 [-22.2, -12.8] | 7.5 / 10.5 | 79.4 | +0.2 [-0.6, +1.2] | 5.8 / 7.6 |
| FastJEV-J 12 [our calib] | FastJEV criterion, our calib | 1.12 / 1.13 | 42.8 | -19.6 [-24.6, -15.0] | 5.9 / 4.7 | 78.4 | -0.8 [-1.8, +0.0] | 5.7 / 8.1 |
| FastJEV-J 13 [our calib] | FastJEV criterion, our calib | 1.14 / 1.19 | 44.6 | -17.8 [-22.8, -13.0] | 7.8 / 7.0 | 75.2 | -4.0 [-5.8, -2.2] | 5.7 / 9.2 |
| FastJEV-J 14 [our calib] | FastJEV criterion, our calib | 1.11 / 1.20 | 44.6 | -17.8 [-22.6, -13.0] | 9.5 / 5.0 | 74.4 | -4.8 [-6.8, -3.0] | 5.9 / 7.3 |
| FastJEV 6 +prefix | FastJEV mask + prefix (Iter 5) | 1.14 / 1.17 | 62.2 | -0.2 [-1.8, +1.4] | 4.8 / 5.7 | 78.6 | -0.6 [-1.4, +0.0] | 7.2 / 9.6 |
| FastJEV 8 +prefix | FastJEV mask + prefix (Iter 5) | 1.25 / 1.24 | 62.6 | +0.2 [-2.0, +2.4] | 5.2 / 5.7 | 77.0 | -2.2 [-3.6, -1.0] | 5.8 / 7.9 |
| FastJEV 11 +prefix | FastJEV mask + prefix (Iter 5) | 1.38 / 1.35 | 51.4 | -11.0 [-15.8, -6.6] | 14.3 / 9.3 | 72.2 | -7.0 [-9.8, -4.2] | 9.7 / 9.4 |
| Tien ranked 2 +prefix | flip ranking (Tien Dee) | 1.02 / 1.07 | 61.4 | -1.0 [-3.2, +1.2] | 5.5 / 6.4 | 80.0 | +0.8 [+0.2, +1.6] | 10.5 / 7.4 |
| Tien ranked 4 +prefix | flip ranking (Tien Dee) | 1.09 / 1.10 | 62.0 | -0.4 [-2.4, +1.6] | 5.0 / 6.4 | 78.0 | -1.2 [-2.2, -0.4] | 9.4 / 7.5 |
| Tien ranked 6 +prefix | flip ranking (Tien Dee) | 1.11 / 1.17 | 63.2 | +0.8 [-0.8, +2.6] | 5.2 / 6.1 | 78.0 | -1.2 [-2.4, +0.0] | 8.1 / 7.4 |
| Tien ranked 8 +prefix | flip ranking (Tien Dee) | 1.28 / 1.24 | 62.2 | -0.2 [-2.2, +1.8] | 4.0 / 5.5 | 74.8 | -4.4 [-6.4, -2.6] | 9.7 / 8.3 |
| Tien ranked 6 [branches] | flip ranking (Tien Dee) | 1.07 / 1.09 | 63.0 | +0.6 [-1.0, +2.4] | 5.0 / 4.7 | 79.0 | -0.2 [-1.0, +0.4] | 7.2 / 7.4 |
| tail 6 | sanity | 1.05 / 1.07 | 62.4 | +0.0 [-2.0, +2.0] | 5.4 / 7.8 | 76.6 | -2.6 [-4.2, -1.4] | 7.2 / 8.3 |
| Block Influence 6 | sanity | 1.13 / 1.06 | 50.8 | -11.6 [-16.2, -7.2] | 16.4 / 4.2 | 82.6 | +3.4 [+1.8, +5.2] | 9.6 / 9.0 |
| random 6 (seed 0) | sanity | 1.06 / 1.07 | 55.8 | -6.6 [-10.4, -2.6] | 5.4 / 4.7 | 77.0 | -2.2 [-3.8, -0.8] | 9.5 / 6.1 |
| random 6 (seed 1) | sanity | 1.07 / 1.07 | 42.2 | -20.2 [-24.6, -15.6] | 7.3 / 4.7 | 73.8 | -5.4 [-7.8, -3.2] | 12.8 / 8.0 |
| random 6 (seed 2) | sanity | 1.04 / 1.08 | 35.8 | -26.6 [-32.0, -21.4] | 4.9 / 4.2 | 81.0 | +1.8 [+0.6, +3.2] | 3.5 / 9.2 |
| random 6 (seed 3) | sanity | 1.05 / 1.08 | 59.8 | -2.6 [-6.0, +0.8] | 5.7 / 5.4 | 83.0 | +3.8 [+2.0, +5.6] | 3.8 / 8.8 |
| random 6 (seed 4) | sanity | 1.03 / 1.08 | 44.2 | -18.2 [-23.0, -13.2] | 5.3 / 4.7 | 79.0 | -0.2 [-1.0, +0.4] | 8.3 / 7.2 |
| DP branch @T6 | DP branch | 1.01 / 1.05 | 60.6 | -1.8 [-4.4, +0.8] | 4.5 / 5.8 | 79.8 | +0.6 [+0.0, +1.4] | 10.6 / 6.8 |
| DP both @T6 | DP both | 0.97 / 1.03 | 61.4 | -1.0 [-3.4, +1.2] | 7.2 / 6.4 | 80.6 | +1.4 [+0.4, +2.6] | 11.8 / 7.8 |
| DP phase @T6 | DP phase | 0.94 / 1.04 | 60.6 | -1.8 [-4.4, +0.8] | 5.6 / 4.3 | 80.0 | +0.8 [+0.2, +1.6] | 11.7 / 8.1 |
| DP phase Jw @T6 | DP phase Jw | 0.95 / 1.05 | 61.2 | -1.2 [-3.4, +0.8] | 8.1 / 7.3 | 79.6 | +0.4 [+0.0, +1.0] | 11.4 / 6.5 |
| DP both J² @T6 | DP both J² | 1.00 / 1.07 | 61.2 | -1.2 [-3.6, +1.0] | 5.4 / 7.0 | 79.6 | +0.4 [+0.0, +1.0] | 9.5 / 7.7 |
| DP branch @T8 | DP branch | 0.98 / 1.05 | 57.4 | -5.0 [-8.0, -2.2] | 8.4 / 8.4 | 80.0 | +0.8 [+0.2, +1.6] | 11.2 / 7.8 |
| DP both @T8 | DP both | 1.09 / 1.11 | 60.4 | -2.0 [-4.6, +0.4] | 5.1 / 4.9 | 79.0 | -0.2 [-1.0, +0.6] | 10.1 / 7.0 |
| DP phase @T8 | DP phase | 1.00 / 1.07 | 61.0 | -1.4 [-4.0, +1.2] | 7.6 / 7.6 | 79.4 | +0.2 [-0.4, +1.0] | 10.8 / 6.5 |
| DP phase Jw @T8 | DP phase Jw | 1.09 / 1.08 | 60.0 | -2.4 [-4.6, -0.2] | 5.1 / 7.0 | 79.2 | +0.0 [-0.8, +0.8] | 9.6 / 6.7 |
| DP phase J² @T8 | DP phase J² | 1.08 / 1.08 | 60.6 | -1.8 [-4.6, +0.8] | 3.5 / 6.1 | 79.0 | -0.2 [-0.8, +0.4] | 9.7 / 7.8 |
| DP phase @T6 [POPE-calibrated] | transfer | 1.04 / 1.04 | 58.6 | -3.8 [-7.0, -0.6] | 7.7 / 7.7 | 79.8 | +0.6 [+0.0, +1.4] | 10.8 / 7.4 |
| FastJEV 6 [our hooks] +comp | + compensation | 1.06 / 1.07 | 62.2 | -0.2 [-2.2, +1.6] | 7.1 / 6.2 | 81.0 | +1.8 [+0.8, +3.0] | 10.1 / 8.0 |
| FastJEV 6 +prefix +comp | + compensation | 1.13 / 1.18 | 62.2 | -0.2 [-2.0, +1.6] | 7.1 / 6.1 | 80.8 | +1.6 [+0.4, +2.8] | 10.3 / 8.3 |
| FastJEV 8 +prefix +comp | + compensation | 1.22 / 1.26 | 62.4 | +0.0 [-2.0, +2.0] | 6.6 / 6.8 | 81.4 | +2.2 [+0.8, +3.6] | 9.8 / 9.1 |
| FastJEV 11 +prefix +comp | + compensation | 1.34 / 1.39 | 55.4 | -7.0 [-10.6, -3.4] | 7.1 / 9.9 | 81.0 | +1.8 [+0.0, +3.8] | 9.8 / 7.6 |
| Tien ranked 6 +prefix +comp | + compensation | 1.18 / 1.16 | 62.6 | +0.2 [-1.6, +2.0] | 7.6 / 7.4 | 81.0 | +1.8 [+0.8, +3.0] | 10.7 / 7.8 |
| Tien ranked 8 +prefix +comp | + compensation | 1.19 / 1.28 | 63.6 | +1.2 [-0.6, +3.0] | 8.1 / 9.2 | 81.2 | +2.0 [+0.8, +3.4] | 9.8 / 9.0 |
| DP phase @T6 +comp | + compensation | 1.01 / 1.01 | 62.0 | -0.4 [-2.8, +2.0] | 5.8 / 5.8 | 80.2 | +1.0 [+0.2, +2.0] | 10.9 / 7.5 |
| DP phase @T8 +comp | + compensation | 1.06 / 1.05 | 61.0 | -1.4 [-3.8, +1.0] | 7.8 / 7.8 | 80.2 | +1.0 [+0.2, +2.0] | 11.5 / 9.0 |
| CDS phase @T8 | CDS (E1) | 1.06 / 1.07 | 61.0 | -1.4 [-4.0, +1.0] | 8.0 / 6.0 | 79.8 | +0.6 [-0.2, +1.6] | 12.1 / 7.7 |
| FastJEV 6 +prefix +comp +exit | prefix exit (E2) | 1.17 / 1.76 | 62.2 | -0.2 [-2.0, +1.6] | 7.1 / 6.1 | 81.6 | +2.4 [+1.0, +4.0] | 17.5 / 9.4 |
| FastJEV 6 +exit | prefix exit (E2) | 1.05 / 1.49 | 62.4 | +0.0 [+0.0, +0.0] | 5.6 / 5.6 | 78.0 | -1.2 [-2.2, -0.4] | 20.8 / 10.7 |
| dense +exit | prefix exit (E2) | 1.02 / 1.54 | 61.6 | -0.8 [-3.2, +1.4] | 5.8 / 6.9 | 80.8 | +1.6 [+0.4, +3.0] | 18.2 / 8.9 |
| FastJEV 6 +prefix +comp +prefix FFN 3ms | prefix FFN (E3) | 1.17 / 1.17 | 62.2 | -0.2 [-2.0, +1.6] | 6.2 / 6.0 | 81.0 | +1.8 [+0.4, +3.2] | 8.2 / 7.8 |
| FastJEV 6 +prefix +comp +prefix FFN 6ms | prefix FFN (E3) | 1.18 / 1.17 | 56.4 | -6.0 [-9.6, -2.4] | 9.4 / 5.2 | 84.2 | +5.0 [+3.0, +7.2] | 5.3 / 8.2 |
| FastJEV 6 +recal | FastJEV (published) +recal | 1.08 / 1.06 | 63.0 | +0.6 [-0.8, +2.2] | 5.6 / 5.9 | 79.6 | +0.4 [+0.0, +1.0] | 6.7 / 10.6 |
| FastJEV 8 +recal | FastJEV (published) +recal | 1.12 / 1.12 | 63.2 | +0.8 [-1.2, +2.8] | 4.9 / 4.5 | 80.6 | +1.4 [+0.4, +2.6] | 4.4 / 9.1 |
| FastJEV 11 +recal | FastJEV (published) +recal | 1.15 / 1.16 | 61.4 | -1.0 [-4.2, +2.0] | 15.5 / 5.3 | 84.2 | +5.0 [+2.8, +7.2] | 7.5 / 16.9 |
| FastJEV 14 +recal | FastJEV (published) +recal | 1.18 / 1.19 | 25.2 | -37.2 [-42.6, -31.8] | 2.6 / 2.6 | 49.2 | -30.0 [-34.2, -25.8] | 14.2 / 34.2 |
| FastJEV-J 2 [our calib] +recal | FastJEV criterion, our calib +recal | 1.01 / 1.01 | 61.6 | -0.8 [-3.2, +1.8] | 6.1 / 6.7 | 80.6 | +1.4 [+0.4, +2.4] | 9.7 / 7.8 |
| FastJEV-J 4 [our calib] +recal | FastJEV criterion, our calib +recal | 1.07 / 1.03 | 61.2 | -1.2 [-3.8, +1.6] | 4.4 / 4.8 | 80.6 | +1.4 [+0.4, +2.6] | 9.2 / 7.9 |
| FastJEV-J 6 [our calib] +recal | FastJEV criterion, our calib +recal | 1.13 / 1.07 | 59.2 | -3.2 [-6.0, -0.4] | 5.1 / 7.4 | 81.6 | +2.4 [+1.0, +4.0] | 7.5 / 9.1 |
| FastJEV-J 8 [our calib] +recal | FastJEV criterion, our calib +recal | 1.12 / 1.08 | 56.0 | -6.4 [-9.6, -3.2] | 6.5 / 8.4 | 80.8 | +1.6 [+0.4, +2.8] | 6.8 / 7.9 |
| FastJEV-J 9 [our calib] +recal | FastJEV criterion, our calib +recal | 1.13 / 1.10 | 51.2 | -11.2 [-15.4, -7.2] | 6.3 / 7.4 | 79.8 | +0.6 [-0.4, +1.6] | 7.5 / 8.1 |
| FastJEV-J 10 [our calib] +recal | FastJEV criterion, our calib +recal | 1.12 / 1.13 | 45.2 | -17.2 [-21.6, -12.8] | 7.5 / 6.7 | 79.2 | +0.0 [-0.8, +0.8] | 7.1 / 6.3 |
| FastJEV-J 11 [our calib] +recal | FastJEV criterion, our calib +recal | 1.14 / 1.12 | 44.0 | -18.4 [-23.2, -13.8] | 4.2 / 8.9 | 80.8 | +1.6 [+0.4, +3.0] | 4.4 / 8.3 |
| FastJEV-J 12 [our calib] +recal | FastJEV criterion, our calib +recal | 1.12 / 1.13 | 43.8 | -18.6 [-23.4, -13.8] | 7.2 / 5.9 | 80.2 | +1.0 [-0.2, +2.4] | 3.9 / 9.2 |
| FastJEV-J 13 [our calib] +recal | FastJEV criterion, our calib +recal | 1.14 / 1.19 | 45.6 | -16.8 [-21.8, -12.0] | 8.2 / 6.3 | 76.4 | -2.8 [-4.4, -1.4] | 3.8 / 6.8 |
| FastJEV-J 14 [our calib] +recal | FastJEV criterion, our calib +recal | 1.11 / 1.20 | 46.0 | -16.4 [-21.2, -11.6] | 10.2 / 6.8 | 77.6 | -1.6 [-3.0, -0.4] | 6.6 / 9.3 |
| FastJEV 6 +prefix +recal | FastJEV mask + prefix (Iter 5) +recal | 1.14 / 1.17 | 63.8 | +1.4 [-0.6, +3.2] | 4.6 / 8.6 | 79.2 | +0.0 [-0.6, +0.6] | 6.2 / 9.8 |
| FastJEV 8 +prefix +recal | FastJEV mask + prefix (Iter 5) +recal | 1.25 / 1.24 | 62.4 | +0.0 [-2.2, +2.0] | 4.9 / 6.2 | 79.4 | +0.2 [-0.6, +1.0] | 4.4 / 9.8 |
| FastJEV 11 +prefix +recal | FastJEV mask + prefix (Iter 5) +recal | 1.38 / 1.35 | 50.8 | -11.6 [-16.4, -7.0] | 13.5 / 10.1 | 85.2 | +6.0 [+3.8, +8.4] | 11.4 / 17.4 |
| DP phase @T6 +recal | DP phase +recal | 0.94 / 1.04 | 60.2 | -2.2 [-4.8, +0.2] | 5.4 / 4.5 | 80.0 | +0.8 [+0.2, +1.6] | 11.4 / 7.0 |
| DP phase J² @T6 +recal | DP phase J² +recal | 0.94 / 1.04 | 60.2 | -2.2 [-4.8, +0.2] | 5.4 / 4.5 | 80.0 | +0.8 [+0.2, +1.6] | 11.4 / 7.0 |
| DP phase @T8 +recal | DP phase +recal | 1.00 / 1.07 | 61.2 | -1.2 [-4.0, +1.6] | 6.1 / 6.1 | 80.4 | +1.2 [+0.2, +2.4] | 9.6 / 7.6 |
| DP phase J² @T8 +recal | DP phase J² +recal | 1.08 / 1.08 | 60.8 | -1.6 [-4.2, +1.0] | 3.9 / 5.5 | 79.8 | +0.6 [+0.0, +1.4] | 9.6 / 7.7 |
| FastJEV 6 [our hooks] +comp +recal | + compensation +recal | 1.06 / 1.07 | 63.0 | +0.6 [-1.4, +2.6] | 5.9 / 4.8 | 81.0 | +1.8 [+0.8, +3.0] | 10.7 / 8.0 |
| FastJEV 6 +prefix +comp +recal | + compensation +recal | 1.13 / 1.18 | 63.4 | +1.0 [-1.0, +3.0] | 6.5 / 6.5 | 81.0 | +1.8 [+0.8, +3.0] | 10.2 / 7.9 |
| FastJEV 8 +prefix +comp +recal | + compensation +recal | 1.22 / 1.26 | 63.0 | +0.6 [-1.6, +2.8] | 8.1 / 6.4 | 81.2 | +2.0 [+0.8, +3.4] | 9.8 / 9.0 |
| FastJEV 11 +prefix +comp +recal | + compensation +recal | 1.34 / 1.39 | 56.2 | -6.2 [-9.8, -2.4] | 5.5 / 10.2 | 81.2 | +2.0 [+0.2, +4.0] | 9.5 / 7.1 |
| Tien ranked 6 +prefix +comp +recal | + compensation +recal | 1.18 / 1.16 | 63.4 | +1.0 [-1.0, +3.0] | 6.5 / 7.1 | 81.0 | +1.8 [+0.8, +3.0] | 10.7 / 7.8 |
| Tien ranked 8 +prefix +comp +recal | + compensation +recal | 1.19 / 1.28 | 64.2 | +1.8 [-0.2, +3.8] | 8.8 / 7.0 | 81.2 | +2.0 [+0.8, +3.4] | 9.8 / 9.0 |
| DP phase @T6 +comp +recal | + compensation +recal | 1.01 / 1.01 | 62.2 | -0.2 [-2.6, +2.2] | 6.6 / 6.6 | 80.2 | +1.0 [+0.2, +2.0] | 10.9 / 7.5 |
| DP phase @T8 +comp +recal | + compensation +recal | 1.06 / 1.05 | 61.2 | -1.2 [-3.6, +1.2] | 8.2 / 8.2 | 80.2 | +1.0 [+0.2, +2.0] | 11.5 / 9.0 |
| CDS phase @T6 +recal | CDS (E1) +recal | 0.94 / 1.04 | 60.2 | -2.2 [-4.8, +0.2] | 5.4 / 4.5 | 80.0 | +0.8 [+0.2, +1.6] | 11.4 / 7.0 |
| CDS phase @T8 +recal | CDS (E1) +recal | 1.06 / 1.07 | 61.8 | -0.6 [-3.4, +2.0] | 6.5 / 4.8 | 81.0 | +1.8 [+0.8, +3.0] | 10.5 / 7.6 |
