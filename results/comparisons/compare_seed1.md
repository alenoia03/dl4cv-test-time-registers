| model | status A | status B | agree | thr A | thr B | ratio A | ratio B | sat A | sat B | k A | k B | layers A | layers B | Jaccard causal-k | succ B (own set) | succ A-set on B | succ A rule0.25 on B | succ A top10 on B | succ A random on B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openclip-L14 | ok | ok | yes | 51.93 | 52.74 | 3.84 | 3.96 | 10 | 10 | 5 | 5 | 10 | 10 | 1.00 | 0.95 | 0.95 | 1.00 | 1.00 | 0.00 |
| dinov2-B14 | ok | ok | yes | 102.31 | 101.83 | 3.85 | 3.83 | 8 | 8 | 7 | 7 | 8 | 8 | 1.00 | 0.98 | 0.98 | 0.00 | 0.37 | 0.00 |
| eva02clip-L14 | ok | ok | yes | 429.63 | 445.50 | 1.22 | 1.22 | 17 | 17 | 20 | 15 | 4,8,9,10,11,12,13,14,15,16,17 | 9,10,11,12,13,14,15,16,17 | 0.75 | 0.94 | 0.96 | 1.00 | 0.66 | 0.00 |
| openclip-B16 | ok | ok | yes | 54.12 | 54.44 | 5.90 | 5.90 | 6 | 6 | 3 | 3 | 6 | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| siglip-B16 | ok | ok | yes | 149.84 | 120.72 | 1.48 | 1.47 | 5 | 5 | 7 | 15 | 5 | 4,5 | 0.47 | 1.00 | 0.36 | 1.00 | 0.95 | 0.00 |

A = reg_screen_out, B = reg_screen_seed1. Models only in one folder: ['deit-B16', 'dinov2-L14', 'dinov2-S14', 'eva02clip-B16', 'mae-B16']
