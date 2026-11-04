| model | metric | condition | k | acc | d_acc | d_acc_ci95 | top5 | cos_to_baseline_mean | cos_to_baseline_min | pct_images_with_outlier | mean_max_patch_norm | reg_token_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| siglip-B16 | zero-shot | baseline | 0 | 0.818 |  |  | 0.962 | 1.000 | 1.000 | 100.000 | 224.430 |  |
| siglip-B16 | zero-shot | zero_token | 0 | 0.815 | -0.003 | [-0.008, +0.001] | 0.962 | 0.999 | 0.977 | 100.000 | 225.031 | 41.473 |
| siglip-B16 | zero-shot | causal_k | 15 | 0.811 | -0.007 | [-0.020, +0.005] | 0.956 | 0.973 | 0.906 | 0.000 | 83.518 | 209.175 |
| siglip-B16 | zero-shot | rule_r0.5 | 5 | 0.817 | -0.001 | [-0.008, +0.006] | 0.964 | 0.996 | 0.973 | 99.800 | 144.130 | 147.626 |
| siglip-B16 | zero-shot | rule_r0.25 | 13 | 0.814 | -0.004 | [-0.014, +0.007] | 0.958 | 0.980 | 0.930 | 0.000 | 88.539 | 206.451 |
| siglip-B16 | zero-shot | data_driven_top10 | 10 | 0.818 | 0.000 | [-0.012, +0.012] | 0.958 | 0.981 | 0.923 | 4.600 | 105.090 | 187.686 |
| siglip-B16 | zero-shot | weights_top200 | 200 | 0.807 | -0.011 | [-0.025, +0.003] | 0.956 | 0.961 | 0.848 | 0.000 | 74.376 | 206.187 |
| siglip-B16 | zero-shot | random_matched | 15 | 0.821 | 0.003 | [-0.003, +0.009] | 0.959 | 0.999 | 0.976 | 100.000 | 225.021 | 40.710 |
