| model | status A | status B | agree | thr A | thr B | ratio A | ratio B | sat A | sat B | k A | k B | layers A | layers B | Jaccard causal-k | succ B (own set) | succ A-set on B | succ A rule0.25 on B | succ A top10 on B | succ A random on B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openclip-L14 | ok | ok | yes | 51.93 | 52.84 | 3.84 | 4.11 | 10 | 10 | 5 | 5 | 10 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| deit-B16 | no_outliers | no_outliers | yes | 150.31 | 128.48 | 1.69 | 1.54 |  |  |  |  |  |  |  |  |  |  |  |  |
| dinov2-L14 | no_outliers | no_outliers | yes | 91.68 | 89.46 | 1.18 | 1.14 |  |  |  |  |  |  |  |  |  |  |  |  |
| eva02clip-B16 | no_outliers | no_outliers | yes | 194.77 | 201.38 | 1.29 | 1.28 |  |  |  |  |  |  |  |  |  |  |  |  |
| dinov2-B14 | ok | ok | yes | 102.31 | 103.10 | 3.85 | 3.90 | 8 | 8 | 7 | 7 | 8 | 8 | 1.00 | 0.98 | 0.98 | 0.00 | 0.09 | 0.00 |
| eva02clip-L14 | ok | ok | yes | 429.63 | 433.13 | 1.22 | 1.22 | 17 | 17 | 20 | 15 | 4,8,9,10,11,12,13,14,15,16,17 | 4,9,10,11,12,13,14,15,16,17 | 0.75 | 1.00 | 0.99 | 1.00 | 0.88 | 0.00 |
| openclip-B16 | ok | ok | yes | 54.12 | 56.09 | 5.90 | 5.63 | 6 | 6 | 3 | 3 | 6 | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| dinov2-S14 | no_outliers | no_outliers | yes | 21.87 | 21.10 | 1.17 | 1.12 |  |  |  |  |  |  |  |  |  |  |  |  |
| siglip-B16 | ok | ok | yes | 149.84 | 106.11 | 1.48 | 1.39 | 5 | 5 | 7 | 15 | 5 | 4,5 | 0.47 | 1.00 | 0.00 | 0.99 | 0.48 | 0.00 |
| mae-B16 | no_outliers | no_outliers | yes | 165.53 | 170.57 | 1.11 | 1.15 |  |  |  |  |  |  |  |  |  |  |  |  |

A = reg_screen_out, B = reg_screen_pets. Models only in one folder: none
