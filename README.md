# dl4cv-test-time-registers

DL4CV project (Bocconi), group "Tango, Kimchi e Pane Carasau" (Alessandro Noia, Gaia Melis, Carlotta Bordoni).
Paper #23: *Vision Transformers Don't Need Trained Registers* (Jiang et al., NeurIPS 2025).

We study how robust the **register neurons** of the paper are: the MLP neurons that create high-norm outlier patch tokens,
whose activation the test-time register copies to an extra token. The code is model-agnostic (10 pretrained ViTs).
**All results are preliminary**: 1 seed for the neuron selection, 100 held-out images per causal test, 10-class Imagenette for the
collateral-damage measurements.

## Layout
```
src/        reg_screen.py (screening), reg_collateral.py (collateral damage), reg_compare.py (compare two runs),
            reg_weights_test.py / reg_weights_exp2.py (weights-only scores), COLAB_GUIDE.md (step by step on Colab)
results/    JSON/CSV/summary per run (+ *_scores.npz with the per-neuron scores) and notes/
figures/    plots of each run (same sub-folder names as results/)
```

| results/ sub-folder | what it is |
|---|---|
| `screening_imagenette_seed0` | screening of 10 models on Imagenette val (500 images: 400 calibration + 100 held-out), `--data-seed 0` |
| `screening_imagenette_seed1` | same, different image subset (`--data-seed 1 --seed 1`), 5 models with outliers |
| `screening_pets` | same on Oxford-IIIT Pet test (`--dataset pets`), plus transfer of the Imagenette sets (`--transfer-from`) |
| `siglip_threshold_test` | SigLIP-B16 with fixed thresholds 149.84 / 120.72 / 106.11 on the same images |
| `collateral_imagenette`, `collateral_siglip_thr120` | zero-shot / k-NN accuracy, feature drift and attention with and without the register |
| `eva02_hook_ablation` | EVA02-L: hook at the MLP LayerNorm input (legacy, intervention fails) vs at the output-projection input |
| `comparisons` | `reg_compare.py` tables (Imagenette vs Pets, seed 0 vs seed 1) |
| `notes` | written summaries: `robustness_pets.md`, `collateral_results.md` |

## What the code does
- **Outlier detection**: Otsu split of the log patch norms (Ashman D >= 4 and median ratio >= 1.5), plus a valley rule on the
  log-norm histogram. Models without outliers are reported as `no_outliers`.
- **Neuron selection ("causal-k")**: smallest k whose shift succeeds on >= 95% of 50 calibration images; checked on 100 held-out images
  (success = shifted patch norm > thr and all other patches < thr). Baselines: rules r=0.5 / 0.25, data-driven top-10,
  weights-only top-10, random neurons in the same layers.
- **Neuron** = input of the MLP output projection (post-activation; for EVA02 after its internal LayerNorm).
- **Collateral damage**: extra zero token appended at block 0, register token dropped after the last block; CLIP zero-shot (1000-way),
  DINOv2 k-NN, paired bootstrap CI, cosine drift to the baseline features, attention mass on the register.

## Reproduce (Colab T4 or any CUDA GPU)
```
pip install -r requirements.txt
cd src
python reg_screen.py --smoke-test                       # mechanics only, random weights
python reg_screen.py                                    # all 10 models, Imagenette -> reg_screen_out/
python reg_screen.py --dataset pets --out-dir reg_screen_pets --transfer-from reg_screen_out
python reg_screen.py --data-seed 1 --seed 1 --out-dir reg_screen_seed1 --transfer-from reg_screen_out \
       --models openclip-B16,openclip-L14,siglip-B16,eva02clip-L14,dinov2-B14
python reg_screen.py --models siglip-B16 --thr 120.72 --out-dir reg_thr_120
python reg_collateral.py --smoke-test
python reg_collateral.py --models openclip-B16,openclip-L14,siglip-B16,eva02clip-L14,dinov2-B14 --screen-dir reg_screen_out
python reg_compare.py reg_screen_out reg_screen_pets --out compare_pets.md
```
`reg_collateral.py` imports `reg_screen.py`: keep them in the same folder. Datasets are downloaded at run time (Imagenette 320px;
Oxford-IIIT Pet, with a Hugging Face mirror as fallback). More detail in `src/COLAB_GUIDE.md`.

## Known limitations
- EVA02-CLIP-L and SigLIP-B16 have weak outlier/bulk separation (median-norm ratio about 1.2 and 1.4): the automatic threshold, and
  therefore k, changes between runs (see `results/notes/robustness_pets.md`).
- One seed for the neuron selection; 10-class Imagenette (DINOv2 k-NN is at the ceiling, only the cosine drift is informative).
- Only the 5 models with outliers were run for the collateral-damage measurements.
