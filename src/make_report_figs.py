"""Builds the three figures of the report from files stored in this repo (no GPU). Usage: python make_report_figs.py [--out ../report/fig]
 fig_norms.pdf : OpenCLIP-B/16 log patch norms and outlier/normal ratio per block   <- results/detect_block_rule/ob16_seed0/openclip-B16.json
 fig_qual.pdf  : CLS attention of DINOv2-B/14 on two Pets images                   <- figures/trained_registers/dinov2_B_attn.png (rows 0 and 2)
 fig_gain.pdf  : zero-shot Delta mIoU of the causal-k register on Pets, 9 models    <- the dense JSON listed in report_tables.py (data-seed 1)"""
import json, math, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); R = os.path.join(ROOT, 'results')
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(ROOT, 'report', 'fig')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Nimbus Roman', 'Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
                     'pdf.fonttype': 42, 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': 0.6})
CY, OR = '#1f77b4', '#d95f02'

# ---- fig_norms
j = json.load(open(os.path.join(R, 'detect_block_rule/ob16_seed0/openclip-B16.json')))
cnt, edges = j['norms']['hist_log_norm']; thr = j['norms']['thr']; ratios = j['layers']['outlier_over_normal_norm_ratio']
det = j['args']['detect_layer']
fig, ax = plt.subplots(1, 2, figsize=(3.35, 1.45), gridspec_kw={'width_ratios': [1.05, 1]})
a = ax[0]; a.stairs(np.maximum(np.array(cnt), 0.7), np.array(edges), fill=True, color=CY, alpha=.85, linewidth=0)
a.set_yscale('log'); a.set_ylim(0.7, 6e4)
a.axvline(math.log(thr), color=OR, lw=1.1, ls='--'); a.text(math.log(thr) + 0.05, 3e4, 'auto\nthreshold', color=OR, fontsize=6, va='top')
a.set_xlabel('log patch norm'); a.set_ylabel('patches (log)'); a.set_title('(a) patch norms, block %d' % det, fontsize=6.8, loc='left', pad=3)
b = ax[1]; b.plot(np.arange(len(ratios)), ratios, '-o', color=CY, lw=1.2, ms=2.8); b.set_yscale('log'); b.set_ylim(0.55, 80)
b.axvline(det, color=OR, lw=1.1, ls='--'); b.text(det - 0.3, 70, 'block %d' % det, color=OR, fontsize=6, va='top', ha='right')
b.set_xlabel('block'); b.set_ylabel('outlier / normal norm'); b.set_xticks(range(0, len(ratios), 2)); b.set_title('(b) ratio per block', fontsize=6.8, loc='left', pad=3)
for s in ('top', 'right'): a.spines[s].set_visible(False); b.spines[s].set_visible(False)
fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(os.path.join(OUT, 'fig_norms.pdf')); plt.close(fig)

# ---- fig_qual: crops of the 4x6 attention figure written by reg_dense_trained.py (tile 223x222 px; rows 0 and 2; columns: image, -, DINOv2, causal_k, top-10, trained)
src = Image.open(os.path.join(ROOT, 'figures/trained_registers/dinov2_B_attn.png')).convert('RGB')
XS = {'img': 23, 'base': 523, 'ck': 773, 'k10': 1024, 'tr': 1274}; YS = {0: 64, 2: 537}; W, H = 223, 222
cols = [('img', 'Image'), ('base', 'No register'), ('ck', 'Test-time, auto $k{=}5$'), ('k10', 'Test-time, top-10'), ('tr', 'Trained registers')]
fig, ax = plt.subplots(2, 5, figsize=(7.0, 2.95))
for r, idx in enumerate((0, 2)):
    for c, (key, lab) in enumerate(cols):
        ax[r, c].imshow(src.crop((XS[key], YS[idx], XS[key] + W, YS[idx] + H))); ax[r, c].axis('off')
        if r == 0: ax[r, c].set_title(lab, fontsize=7.5, pad=2)
fig.subplots_adjust(left=0, right=1, top=0.93, bottom=0, wspace=0.03, hspace=0.02); fig.savefig(os.path.join(OUT, 'fig_qual.pdf'), dpi=300); plt.close(fig)

# ---- fig_gain: delta zero-shot mIoU of the causal-k set, valid models with a dense JSON
sys.path.insert(0, HERE)
from report_tables import MANIFEST
g = []
for name, scr, dense, coll, valid in MANIFEST:
    if dense and valid:
        d = json.load(open(os.path.join(R, dense)))
        g.append((name, [c for c in d['conditions'] if c['condition'] == 'causal_k'][0]['d_zs_miou']))
g.sort(key=lambda t: -t[1])
fig, a = plt.subplots(figsize=(3.35, 1.9)); y = np.arange(len(g))[::-1]
a.barh(y, [v for _, v in g], color=CY, height=.62)
for yi, (nme, v) in zip(y, g): a.text(v + 0.003, yi, '%+.3f' % v, va='center', fontsize=6.3)
a.set_yticks(y); a.set_yticklabels([n for n, _ in g]); a.set_xlim(0, 0.19); a.set_xlabel(r'$\Delta$ mIoU, zero-shot (causal-$k$ set)')
for s in ('top', 'right'): a.spines[s].set_visible(False)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, 'fig_gain.pdf')); plt.close(fig)
print('figures written to', OUT, '| gain bars:', [(n.split('/')[0], round(v, 3)) for n, v in g])
