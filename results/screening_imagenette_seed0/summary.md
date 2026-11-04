| model | status | prefix_tokens | detect_method | median_ratio | ashman_d | valley_prom | thr | outlier_patch_pct | sat_layer | n_layers | k | k_rule05 | sel_layers | succ_causal_k | succ_rule05 | succ_rule025 | succ_top10 | succ_weights10 | succ_random10 | best_weight_score | auroc_top10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deit-B16 | no_outliers | 1 |  | 1.69 | 3.09 | 1.06 | 150.31 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dinov2-B14 | ok | 1 |  | 3.85 | 8.24 |  | 102.31 | 0.60 | 8 | 12 | 7 | 3 | 8 | 0.97 | 0.00 | 0.00 | 0.25 | 0.00 | 0.00 | align_top20 | 0.99 |
| dinov2-L14 | no_outliers | 1 |  | 1.18 | 2.75 | 1.22 | 91.68 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dinov2-S14 | no_outliers | 1 |  | 1.17 | 2.76 | nan | 21.87 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| eva02clip-B16 | no_outliers | 1 |  | 1.29 | 2.81 | nan | 194.77 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| eva02clip-L14 | ok | 1 | valley | 1.22 | 2.10 | 5.28 | 429.63 | 1.60 | 17 | 24 | 20 | 5 | 4,8,9,10,11,12,13,14,15,16,17 | 0.96 | 0.10 | 1.00 | 0.75 | 0.00 | 0.00 | fused | 0.99 |
| mae-B16 | no_outliers | 1 |  | 1.11 | 2.78 | nan | 165.53 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| openclip-B16 | ok | 1 |  | 5.90 | 10.63 |  | 54.12 | 3.26 | 6 | 12 | 3 | 2 | 6 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | max_entry | 1.00 |
| openclip-L14 | ok | 1 |  | 3.84 | 5.31 |  | 51.93 | 1.16 | 10 | 24 | 5 | 5 | 10 | 0.98 | 0.98 | 1.00 | 1.00 | 0.00 | 0.00 | peakiness | 1.00 |
| siglip-B16 | ok | 0 | valley | 1.48 | 2.06 | 24.54 | 149.84 | 1.02 | 5 | 12 | 7 | 5 | 5 | 1.00 | 0.17 | 1.00 | 1.00 | 0.00 | 0.00 | max_entry | 1.00 |
