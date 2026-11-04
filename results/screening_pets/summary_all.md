| model | status | prefix_tokens | detect_method | median_ratio | ashman_d | valley_prom | thr | outlier_patch_pct | sat_layer | n_layers | k | k_rule05 | sel_layers | succ_causal_k | succ_rule05 | succ_rule025 | succ_top10 | succ_weights10 | succ_random10 | best_weight_score | auroc_top10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openclip-B16 | ok | 1 | otsu | 5.63 | 10.62 | 147.65 | 56.09 | 3.11 | 6 | 12 | 3 | 2 | 6 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | max_entry | 1.00 |
| openclip-L14 | ok | 1 | otsu | 4.11 | 5.44 | 3.13 | 52.84 | 1.09 | 10 | 24 | 5 | 5 | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | peakiness | 1.00 |
| siglip-B16 | ok | 0 | valley | 1.39 | 1.83 | 51.45 | 106.11 | 1.10 | 5 | 12 | 15 | 5 | 4,5 | 1.00 | 0.00 | 0.99 | 0.48 | 0.00 | 0.00 | max_entry | 1.00 |
| eva02clip-L14 | ok | 1 | valley | 1.22 | 2.19 | 6.22 | 433.13 | 1.67 | 17 | 24 | 15 | 5 | 4,9,10,11,12,13,14,15,16,17 | 1.00 | 0.04 | 0.89 | 0.88 | 0.00 | 0.00 | fused | 0.99 |
| dinov2-B14 | ok | 1 | otsu | 3.90 | 8.33 | 26.43 | 103.10 | 0.62 | 8 | 12 | 7 | 3 | 8 | 0.98 | 0.00 | 0.00 | 0.09 | 0.00 | 0.00 | align_top20 | 0.99 |
| eva02clip-B16 | no_outliers | 1 |  | 1.28 | 2.84 | nan | 201.38 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dinov2-S14 | no_outliers | 1 |  | 1.12 | 2.66 | nan | 21.10 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| dinov2-L14 | no_outliers | 1 |  | 1.14 | 2.55 | 2.04 | 89.46 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| deit-B16 | no_outliers | 1 |  | 1.54 | 2.58 | 1.42 | 128.48 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| mae-B16 | no_outliers | 1 |  | 1.15 | 3.11 | nan | 170.57 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
