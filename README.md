# dl4cv-test-time-registers

DL4CV project (Bocconi), group "Tango, Kimchi e Pane Carasau" (Alessandro Noia, Gaia Melis, Carlotta Bordoni).
Paper #23: *Vision Transformers Don't Need Trained Registers* (Jiang et al., NeurIPS 2025).

The paper finds MLP **register neurons** that create high-norm outlier patch tokens in pretrained ViTs and shows that, at test time, an
extra token that receives the maximum activation of those neurons (and zero on the patches) behaves like a trained register.
The authors set the detection threshold, the layer cap and the number of neurons by hand for each model. We ask **how much of this can be
automated on an arbitrary pretrained ViT, and where the automation breaks**, and we measure the side effects with controls and confidence intervals.

**All results are preliminary.** One calibration draw per extraction (a second image subset and Oxford Pets were used to check stability),
100 held-out images per causal test, 10-class Imagenette for the collateral-damage measurements, a free Colab T4 GPU.
We have **not** verified that the work is novel (related work: RegToken, YARD, RegCache and others cite or extend Jiang et al.).

## What we did
1. **Detection.** Otsu split of the log patch norms (median ratio >= 1.5 and Ashman D >= 4) plus a valley rule. The rule is applied to the output of
   *every* block (`detect_scan`): the outliers are born in a middle block and are often diluted at the last one, so the detection block is a
   parameter (`--detect-layer`). Models without outliers on any block are reported as `no_outliers` (DINOv2-S, EVA02-CLIP-B, MAE; in the extension below also DINO-B/16 and DeiT-III-L).
2. **Neuron selection ("causal-k").** Smallest k whose shift moves the outlier on >= 95% of 50 calibration images, then checked on 100 held-out images
   (success = shifted patch norm > threshold and all other patches < threshold, Wilson 95% intervals). Baselines: rules r = 0.5 / 0.25,
   data-driven top-10 (paper's Algorithm 1), weights-only scores, random neurons in the same layers.
3. **Collateral damage.** Extra zero token at block 0, dropped after the last block; CLIP zero-shot (1000-way) or DINOv2/DeiT k-NN on Imagenette val,
   paired bootstrap, cosine drift of the final features, controls (zero token alone, matched random neurons), CLS attention mass.
4. **Patch-level task** (`reg_dense.py`, Oxford-IIIT Pet trimaps): zero-shot foreground/background segmentation from the CLS attention map of the last
   block (mIoU, mAP, three binarisation thresholds) and a linear probe on patch tokens; residual-norm statistics.
5. **Comparison with the authors' configuration.** We read their code (`highest_layer` is inclusive and 0-based, global top-k of the mean |activation| on
   outlier patches), rebuilt their sets from our scores (`make_authors_sets.py`) and evaluated them, together with the 45-neuron DINOv2-L set released
   in their repo, with our causal test, the patch task and the collateral check. The 10-neuron OpenCLIP-B/16 set released on Hugging Face was read from
   the weights file (`extract_released_neurons.py`) and evaluated in the same way.
6. **Threshold sweep.** The outlier threshold mean + K sigma (K = 2, 3, 4; K = 3 is the A.4 rule of Jiang et al.) instead of ours, on OpenCLIP-B, DINOv2-B,
   DeiT-B and SigLIP-B (`reg_ksweep.py`): size, nesting and causal success of the neuron sets at each threshold.
7. **Trained registers.** DINOv2 B/14 and L/14 with 4 *trained* registers (timm `reg4`) against the same models with a test-time register, on the Pets
   patch task (`reg_dense_trained.py`).
8. **More models and outlier score against gain.** Seven further models (DeiT-S, DeiT-III-B/L, DINO-B/16, ViT-B augreg, CLIP OpenAI B/16 and L/14) screened with the
   same pipeline and the same Pets subset (`reg_ext.py`); then the relation between the outlier score and the gain of the register, between models and
   between neuron sets of the same model (`outlier_vs_gain.py`).

## Main findings (see `results/notes/final_table.md` for the full table with intervals)
- - On 17 pretrained ViTs, outliers are detected in 12 and the causal test is passed in 11 (success 0.96-1.00 with k from 5 to 50); random neurons in the same layers succeed on 0.00 in all 12 models with outliers. DeiT-III-B is flagged but not valid (success 0.24 at k=100); five models show no outlier on any block. Detection at the last block misses DINOv2-L and DeiT and is unstable for SigLIP; at the block with the largest outlier/normal ratio the neuron sets are stable across image subsets and datasets (success 0.95-1.00).
- The size k depends on the detection block and threshold (OpenCLIP-B 5, DINOv2-B 5, OpenCLIP-L 10, DINOv2-L 10, SigLIP 20, DeiT 50, EVA02-L 20 on 11 layers).
  The fixed rule r = 0.5 has causal success <= 0.09 on all 12 models with outliers; r = 0.25 ranges from 0.00 to 1.00 over the 11 valid ones.
- Collateral damage with the causal-k sets is small: accuracy changes have intervals containing 0 (SigLIP's upper limit is at 0.000), cosine drift 0.96-0.995;
  weights-only sets cost more.
- With the register, zero-shot attention segmentation improves on all nine models where it can be computed (+0.013 ... +0.157 mIoU; the extra token alone: -0.002 ... +0.004 on the four added models)"; the linear probe
  is at the ceiling. The size of the gain depends strongly on the binarisation threshold; the sign does not.
- DINOv2-L: our 10 neurons (all in block 17) are contained in the authors' released set (45 neurons, blocks 12-17) and match it on causal success, patch task
  and collateral. OpenCLIP-B: the authors' top-10 (blocks 3-5) and our 5 neurons (block 6) have equal causal success with the automatic threshold.

- Threshold sweep (K = 2, 3, 4; 4 models): the neuron sets found with mean + K sigma are nested across K and contained in ours, and pass the causal criterion
  only at their own threshold (at our threshold 0.00-0.03 on OpenCLIP-B and DINOv2-B; exceptions: SigLIP at 2-3 sigma, DeiT at 2 sigma). The functional effect of
  these sets was not tested (`results/notes/ksweep_results.md`).
- Released OpenCLIP-B/16 set (10 neurons, blocks 3-5): identical to the top-10 of our scores in layers <= 5 (10/10), no neuron in common with our causal-k
  (5 neurons, block 6); with the automatic threshold both pass the causal test (0.99 and 1.00), with the authors' threshold 30 the success is 0.40 and 0.59
  (`results/notes/authors_released_ob16.md`).
- Trained registers (Pets, zero-shot, Delta mIoU against the same DINOv2 without registers): DINOv2-B test-time top-10 +0.193, causal-k +0.134, trained registers +0.197;
  DINOv2-L test-time causal-k +0.157, released set +0.156, trained registers +0.144. These are different networks and 224 px (the reg4 models were trained at 518)
  (`results/notes/trained_registers_results.md`).
- Outlier score against gain (9 models with outliers and a recomputable CLS attention): inside a model, sets with less residual outlier norm gain more in 8
  of 9 models; between models the relation is not robust (Spearman +0.72 for the baseline attention mass against Delta mIoU with 9 models, +0.25 with DeiT-III-B included;
  DeiT-III-B was excluded after seeing the data because its causal-k does not reach the 0.95 criterion) (`results/notes/outlier_vs_gain.md`).

## Layout
```
src/        reg_screen.py (screening), reg_collateral.py (collateral damage), reg_dense.py (patch-level task), reg_compare.py (compare two runs),
            make_authors_sets.py (the authors' neuron selection rule), reg_weights_test.py / reg_weights_exp2.py (weights-only scores),
            analysis scripts that rebuild the tables in results/notes from the stored JSON (no GPU): final_table.py, causal_ci.py,
            detect_scan_table.py, detection_sensitivity.py, detection_sensitivity_block.py, authors_comparison.py, authors_sets_results.py,
            reg_ksweep.py / ksweep_run.sh / ksweep_results.py (threshold sweep), extract_released_neurons.py (released OpenCLIP-B set),
            reg_dense_trained.py (trained registers), reg_ext.py (more models), outlier_vs_gain.py (outlier score against gain),
            COLAB_GUIDE.md (step by step on Colab, sections 9b-9t for the later runs)
results/    JSON/CSV/summary per run (+ *_scores.npz with the per-neuron scores) and notes/
figures/    plots of each run (same sub-folder names as results/)
report/     LaTeX sources and PDF of the report (CVPR 2026 template)
src/report_tables.py rebuilds Tables 1 and 2 of the report from the stored JSON (no GPU)
src/make_report_figs.py rebuilds the three figures of the report
```

| results/ sub-folder | what it is |
|---|---|
| `screening_imagenette_seed0`, `screening_imagenette_seed1`, `screening_pets` | first screening of 10 models at the last block: Imagenette (500 images: 400 calibration + 100 held-out), a second subset, Oxford Pets (with transfer of the Imagenette sets) |
| `detect_layer_minus2_other_models`, `dinov2L_detect_layer_minus2`, `dinov2L_resolution` | detection at the penultimate block (the authors' DINOv2-L protocol), DINOv2-L at 448/518 px |
| `detect_scan_5_models`, `detect_scan_dinov2L` | detection rule applied to every block |
| `detect_block_rule` | detection at the block with the largest ratio (OpenCLIP-B 6, OpenCLIP-L 10, DINOv2-B 8, EVA02-L 22), seed 0 / seed 1 / Pets |
| `siglip_block6`, `siglip_threshold_test` | SigLIP-B at block 6 and with fixed thresholds on the last block |
| `deit_detect_layer7`, `deit_detect_layer7_robustness` | DeiT-B at block 7, seed 0 / seed 1 / Pets |
| `collateral_*` | zero-shot / k-NN accuracy, feature drift and attention with and without the register (several models, blocks and evaluation subsets) |
| `dense_pets`, `dense_pets_seed1` | patch-level task on two image subsets of Oxford Pets |
| `authors_sets` | the authors' neuron sets (rebuilt top-k and released DINOv2-L set) in the causal test, patch task and collateral check; `ob16*` = OpenCLIP-B screening with their protocol |
| `eva02_hook_ablation` | EVA02-L: hook at the MLP LayerNorm input (legacy, the intervention fails) vs at the output-projection input |
| `ksweep` | threshold mean + K sigma (K = 2, 4; K = 3 is `a4_causal`): `reg_ks<K>_<model>` selection runs, `reg_ksx<K>_<model>` the K-sigma sets at our threshold |
| `authors_sets/rel_*` | the released OpenCLIP-B/16 set in the causal test (`thr30`, `last` = automatic threshold at the last block, `blk6`), two image subsets (`_s0`, `_s1`); the set itself is `authors_sets/authors_openclipB_released.json` |
| `trained_registers` | DINOv2 with trained registers against test-time registers (`trained_{B,L}.json`, per-image arrays `per_image_{B,L}.npz`, `summary.md`, attention figures) |
| `more_models` | seven further models: `scan_*` (rule on every block), `screen_*` (screening at the chosen block), `dense/` (Pets patch task; `noout_*` = no outliers) |
| `comparisons` | `reg_compare.py` tables |
| `notes` | written summaries: `final_table.md` (one table per model), `robustness_pets.md`, `collateral_results.md`, `dense_results.md`, `ksweep_results.md`, `authors_released_ob16.md`, `trained_registers_results.md`, `outlier_vs_gain.md`, `authors_comparison.md`, `authors_sets_results.md`, `detect_scan_table.md`, `detection_sensitivity*.md`, `causal_ci.md` |

## Reproduce (Colab T4 or any CUDA GPU)
```
pip install -r requirements.txt
cd src
python reg_screen.py --smoke-test                       # mechanics only, random weights
python reg_screen.py                                    # all 10 models, last block, Imagenette -> reg_screen_out/
python reg_screen.py --scan-only                        # only the per-block detection (fast)
# detection block chosen by the rule (see results/notes/detect_scan_table.md)
python reg_screen.py --models openclip-B16 --detect-layer 6 --out-dir reg_blk_ob16_seed0
python reg_screen.py --models openclip-B16 --detect-layer 6 --data-seed 1 --seed 1 --out-dir reg_blk_ob16_seed1 --transfer-from reg_blk_ob16_seed0
python reg_screen.py --models dinov2-L14 --detect-layer -2 --out-dir reg_dinov2L_det2     # authors' protocol for DINOv2-L
python reg_collateral.py --models openclip-B16,dinov2-B14,openclip-L14 --screen-dir reg_blk_seed0_all
python reg_dense.py --models openclip-B16,dinov2-B14,openclip-L14 --screen-dir reg_blk_seed0_all --out-dir reg_dense_out
python make_authors_sets.py --src-dir reg_dinov2L_det2_thr150 --key dinov2-L14 --H 17 --k 50 --deltas 0 --out-dir reg_auth_sets
python final_table.py <folder with the reg_* run folders> --out final_table.md    # rebuilds the table from the stored JSON, no GPU
```
The scripts import each other (`reg_collateral.py` and `reg_dense.py` import `reg_screen.py`): keep them in one folder.
Versions: the library versions of the Colab runs were not logged. Smoke tests: `open_clip_torch` 3.3.0 and 4.2.1, `timm` 1.0.30. The CLS-attention recomputation in `reg_collateral.py` supports both open_clip 3.x and 4.x (checked against `nn.MultiheadAttention` on random weights); with 4.x and the version of the file before 10 Nov, OpenCLIP zero-shot attention columns came out empty.
The exact command lines of every run are in `src/COLAB_GUIDE.md`. Datasets are downloaded at run time (Imagenette 320px; Oxford-IIIT Pet, with a Hugging Face
mirror as fallback). The analysis scripts read the run folders by their original names (`reg_*`), which differ from the `results/` sub-folder names above;
copy or rename accordingly.

## Known limitations
- Chosen detection block picked on the same calibration data it is then used on; one calibration draw per extraction; the two Imagenette / Pets image subsets
  of the patch task overlap partly.
- Imagenette has 10 classes (DINOv2 and DeiT k-NN are at the ceiling, only the cosine drift is informative); the patch task has foreground/background only and one dataset.
- EVA02-CLIP-L and SigLIP-B have weak outlier/bulk separation (median-norm ratio about 1.2 and 1.4): their threshold, and therefore k, is sensitive.
  The detection rule has a narrow margin for EVA02-CLIP-L (see `results/notes/detection_sensitivity_block.md`).
- SigLIP and EVA02 are excluded from the patch task (no recomputable CLS attention in our code).
- The patch task and the collateral check of the authors' OpenCLIP-B set were run on the rebuilt set, which is identical to the released one (checked: 10/10 neurons); our DINOv2-L zero-shot gain is much larger than the paper's
  and we have not established why (different protocol, dataset and metric).
- The `reg_dense_s1` results contain residual-norm fields written by a version of `reg_dense.py` that was not saved; `reg_ext.py` computes them with the same definition (see `src/COLAB_GUIDE.md` 9t).
- Outlier score against gain: 9-10 models, one image subset (data-seed 1), one calibration seed, no correction for multiple comparisons; the inclusion criterion (causal-k success >= 0.95) was fixed after seeing DeiT-III-B.
- The trained-register comparison uses different networks and a resolution (224 px) below the one they were trained at (518 px).
- Novelty not verified.
