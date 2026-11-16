"""Idea 5: does the amount of outlier (attention mass / norm ratio) predict the gain from the test-time register?  From stored JSON, no GPU.
Reads reg_dense_s1/dense_*.json (reg_dense.py --data-seed 1: per condition zs_miou, zs_ap and 'residual' = max/median patch norm and CLS attention mass on the 3 highest-norm patches).
Gain = condition minus baseline (means over the 1000 evaluation images).
A. BETWEEN models (n = number of models): baseline outlier score vs the gain of the causal-k set. Spearman, Pearson, exact permutation p-value, leave-one-model-out range.
B. WITHIN models: over the sets of each model, Spearman of the residual score vs gain; pooled over models after subtracting each model's mean (demeaned Spearman/Pearson),
   with and without the neutral conditions (zero_token, random_matched) that leave the baseline residual in place.
Usage: python outlier_vs_gain.py reg_dense_s1 [reg_ext_out/dense ...] [--out outlier_vs_gain.md]   (several folders are merged; a model found twice keeps the first)
n is small (models = 5; sets = 3-4 per model): descriptive, not a test of a hypothesis."""
import argparse, glob, itertools, json, math, os
import numpy as np

NEUTRAL = ('zero_token', 'random_matched')


def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind='mergesort'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def pearson(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def perm_p(x, y, n_mc=20000):
    """two-sided permutation p-value of Spearman: exact for n <= 8, otherwise Monte Carlo with 20000 random permutations (fixed seed)"""
    n = len(x); obs = abs(spearman(x, y)); y = np.asarray(y)
    if n <= 8:
        perms = itertools.permutations(range(n))
    else:
        rs = np.random.RandomState(0); perms = (rs.permutation(n) for _ in range(n_mc))
    c = t = 0
    for p in perms:
        t += 1; c += abs(spearman(x, y[list(p)])) >= obs - 1e-12
    return c / t


def load(dirs):
    out = {}
    for p in [q for d in dirs for q in sorted(glob.glob(os.path.join(d, 'dense_*.json')))]:
        j = json.load(open(p))
        if j.get('status') != 'ok':
            continue
        cs = {c['condition']: c for c in j['conditions']}
        if 'baseline' not in cs or 'residual' not in cs['baseline'] or j['model'] in out:
            continue
        out[j['model']] = cs
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dense_dir', nargs='+'); ap.add_argument('--out', default='outlier_vs_gain.md'); a = ap.parse_args()
    D = load(a.dense_dir); models = list(D)
    L = ['# Outlier score vs gain from the test-time register (from %s; %d models)' % (', '.join(a.dense_dir), len(models)), '']
    f = lambda v: 'n/a' if v is None or (isinstance(v, float) and math.isnan(v)) else '%+.2f' % v
    # ---- A
    rows = []
    for m in models:
        b, ck = D[m]['baseline'], D[m].get('causal_k')
        if ck is None:
            continue
        rows.append(dict(m=m, ratio=b['residual']['max_over_median'], mass=b['residual']['attn_mass_top3_norm'], dmiou=ck['zs_miou'] - b['zs_miou'], dap=ck['zs_ap'] - b['zs_ap'],
                         dmass=b['residual']['attn_mass_top3_norm'] - ck['residual']['attn_mass_top3_norm']))
    L += ['## A. Between models: baseline score vs gain of the causal-k set', '| model | baseline max/median | baseline attention mass (3 top patches) | mass removed by causal-k | gain mIoU | gain mAP |', '|---|---|---|---|---|---|']
    for r in rows:
        L.append('| %s | %.2f | %.3f | %.3f | %+.3f | %+.3f |' % (r['m'], r['ratio'], r['mass'], r['dmass'], r['dmiou'], r['dap']))
    L += ['', '| score | outcome | Spearman | Pearson | perm. p | leave-one-model-out Spearman (min..max) |', '|---|---|---|---|---|---|']
    n = len(rows)
    for sn, sk in (('baseline max/median (log)', 'ratio'), ('baseline attention mass', 'mass'), ('mass removed by causal-k', 'dmass')):
        for on, ok in (('gain mIoU', 'dmiou'), ('gain mAP', 'dap')):
            x = np.array([math.log(r[sk]) if sk == 'ratio' else r[sk] for r in rows]); y = np.array([r[ok] for r in rows])
            loo = [spearman(np.delete(x, i), np.delete(y, i)) for i in range(n)]
            L.append('| %s | %s | %s | %s | %.3f | %s..%s |' % (sn, on, f(spearman(x, y)), f(pearson(x, y)), perm_p(x, y), f(min(loo)), f(max(loo))))
    L += ['', 'n = %d models. Permutation p-values (exact for n <= 8, Monte Carlo above); %d score x outcome combinations are shown (no correction for multiple comparisons).' % (n, 6), '']
    # ---- B
    L += ['## B. Within models: sets of the same model, residual score vs gain', '| model | sets | Spearman(max/median, gain mIoU) | Spearman(mass, gain mIoU) | Spearman(max/median, gain mAP) | Spearman(mass, gain mAP) |', '|---|---|---|---|---|---|']
    pts = []
    for m in models:
        b = D[m]['baseline']; S = [c for k, c in D[m].items() if k != 'baseline']
        S = [dict(name=c['condition'], neutral=c['condition'] in NEUTRAL, lr=math.log(c['residual']['max_over_median']), mass=c['residual']['attn_mass_top3_norm'],
                  dmiou=c['zs_miou'] - b['zs_miou'], dap=c['zs_ap'] - b['zs_ap'], model=m) for c in S]
        pts += S
        T = [s for s in S if not s['neutral']]
        L.append('| %s | %d (%s) | %s | %s | %s | %s |' % (m, len(T), ', '.join(s['name'] for s in T), f(spearman([s['lr'] for s in T], [s['dmiou'] for s in T])), f(spearman([s['mass'] for s in T], [s['dmiou'] for s in T])),
                                                     f(spearman([s['lr'] for s in T], [s['dap'] for s in T])), f(spearman([s['mass'] for s in T], [s['dap'] for s in T]))))
    L += ['', '| points used | n | score | outcome | pooled Spearman (model means removed) | pooled Pearson (model means removed) |', '|---|---|---|---|---|---|']
    for lab, sel in (('sets (no neutral conditions)', [p for p in pts if not p['neutral']]), ('sets + zero_token + random_matched', pts)):
        for sn, sk in (('log max/median', 'lr'), ('attention mass', 'mass')):
            for on, ok in (('gain mIoU', 'dmiou'), ('gain mAP', 'dap')):
                x, y = [], []
                for m in models:
                    P = [p for p in sel if p['model'] == m]
                    if len(P) < 2:
                        continue
                    xm, ym = np.mean([p[sk] for p in P]), np.mean([p[ok] for p in P])
                    x += [p[sk] - xm for p in P]; y += [p[ok] - ym for p in P]
                L.append('| %s | %d | %s | %s | %s | %s |' % (lab, len(x), sn, on, f(spearman(x, y)), f(pearson(x, y))))
    L += ['', 'Within a model the sets differ by k and by which neurons; the pooled correlation removes between-model differences. Points are not independent (same images, same baseline).', '',
          '## Limits', '- Only models with outliers and a recomputable CLS attention are included (SigLIP and EVA02-L: no CLS attention in our code; DINOv2-S, EVA02-B, MAE: no outliers, no set to test).',
          '- Gain depends on the binarisation threshold of the zero-shot mIoU (mean of the map); mAP does not.', '- One image subset (data-seed 1), one calibration seed; residual score measured at the screening detection block.']
    open(a.out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
