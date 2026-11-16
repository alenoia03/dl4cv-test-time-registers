#!/bin/bash
# ksweep_run.sh - sweep of the outlier threshold  mean + K*std  (K = 2 and 4; K = 3 is the existing A.4 run: reg_a4_* / reg_a4x_*).
# Colab (T4), same folder as reg_screen.py, reg_ksweep.py, ksweep_results.py and the earlier run folders
# (reg_blk_ob16_seed0, reg_blk_db14_seed0, reg_deit7_seed0, reg_sig6_seed0, reg_a4_*, reg_a4x_*). Needs: pip -q install open_clip_torch timm
#   !bash ksweep_run.sh                 # K = 2 4
#   !KS="2" bash ksweep_run.sh          # only K = 2
# Per (K, model) two runs, same images / seed / n-causal as the earlier runs:
#   reg_ks<K>_<tag>  : threshold mean + K std at the detection block, its own causal-k set; 'transfer' = OUR set evaluated at that threshold
#   reg_ksx<K>_<tag> : --scan-only at OUR threshold; 'transfer' = the K-sigma set evaluated at OUR threshold
# Models already done in a folder are skipped (reg_screen.py), so the script can be re-run after a Colab disconnect.
# Detection block = n_layers + detect-layer: ob16 12-6=6, db14 12-4=8, deit 12-5=7, sig 12-6=6 (the blocks of the earlier runs).
# CHECK on the first log: '[model] A.4 threshold (mean + 3 std) at the detection block: X (our rule: Y)' - the text says 3 std but X is mean + K std;
# Y must equal our threshold of the earlier run (ob16 22.78, db14 47.59, deit 97.67, sig 38.01). ksweep_results.py also checks that thr is linear in K.
set -u
KS=${KS:-"2 4"}
MODELS=("ob16 openclip-B16 -6 reg_blk_ob16_seed0"
        "db14 dinov2-B14 -4 reg_blk_db14_seed0"
        "deit deit-B16 -5 reg_deit7_seed0"
        "sig siglip-B16 -6 reg_sig6_seed0")
for K in $KS; do
  for spec in "${MODELS[@]}"; do
    read -r tag model dl ours <<< "$spec"
    [ -d "$ours" ] || echo "WARNING: $ours not found: the 'our set at threshold K' rows will be missing"
    echo "=== K=$K  $model (detect-layer $dl) ==="
    python reg_ksweep.py --sigma-k "$K" --models "$model" --detect-layer "$dl" --out-dir "reg_ks${K}_${tag}" --transfer-from "$ours"
    python reg_screen.py --scan-only --models "$model" --detect-layer "$dl" --out-dir "reg_ksx${K}_${tag}" --transfer-from "reg_ks${K}_${tag}"
  done
done
python ksweep_results.py . --out ksweep_results.md
