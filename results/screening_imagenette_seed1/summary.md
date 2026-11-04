| model | status | prefix_tokens | detect_method | median_ratio | ashman_d | valley_prom | thr | outlier_patch_pct | sat_layer | n_layers | k | k_rule05 | sel_layers | succ_causal_k | succ_rule05 | succ_rule025 | succ_top10 | succ_weights10 | succ_random10 | best_weight_score | auroc_top10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openclip-B16 | ok | 1 | otsu | 5.90 | 10.62 | 121.85 | 54.44 | 3.19 | 6 | 12 | 3 | 2 | 6 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | max_entry | 1.00 |
| openclip-L14 | ok | 1 | otsu | 3.96 | 5.51 | 2.93 | 52.74 | 1.11 | 10 | 24 | 5 | 5 | 10 | 0.95 | 0.95 | 1.00 | 1.00 | 0.00 | 0.00 | peakiness | 1.00 |
| siglip-B16 | ok | 0 | valley | 1.47 | 2.03 | 35.12 | 120.72 | 1.08 | 5 | 12 | 15 | 5 | 4,5 | 1.00 | 0.00 | 1.00 | 0.95 | 0.00 | 0.00 | max_entry | 1.00 |
| eva02clip-L14 | ok | 1 | valley | 1.22 | 2.12 | 5.59 | 445.50 | 1.51 | 17 | 24 | 15 | 5 | 9,10,11,12,13,14,15,16,17 | 0.94 | 0.11 | 1.00 | 0.66 | 0.00 | 0.00 | fused | 0.99 |
| dinov2-B14 | ok | 1 | otsu | 3.83 | 8.31 | 21.40 | 101.83 | 0.61 | 8 | 12 | 7 | 3 | 8 | 0.98 | 0.00 | 0.00 | 0.37 | 0.00 | 0.00 | align_top20 | 0.99 |
