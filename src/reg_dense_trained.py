"""reg_dense_trained.py - DINOv2 with TRAINED registers (Darcet et al.) against DINOv2 + test-time registers, on the Pets patch task of reg_dense.py.
Needs reg_screen.py, reg_collateral.py, reg_dense.py in the same folder (not modified: this script only reuses their functions).

Same images (Oxford-IIIT Pet test, --data-seed 0 = the 1400 images of the earlier dense runs: 400 probe-train, 1000 evaluation), same preprocessing (224, centre crop),
same two measures as reg_dense.py:
  1. zero-shot foreground segmentation from the last-block CLS attention (mean over heads, patches only: register tokens are excluded), mIoU and mAP;
  2. linear probe on the frozen patch tokens after the last block (the register tokens are excluded as well).
Conditions, per size (B = ViT-B/14, L = ViT-L/14):
  DINOv2 (no registers)                  baseline
  DINOv2 + test-time register            the neuron sets of the screening runs (B: causal_k, data_driven_top10 from reg_blk_db14_seed0;
                                         L: causal_k and the set released by the authors (45 neurons) from reg_auth_sets)
  DINOv2 with 4 trained registers        timm vit_{base,large}_patch14_reg4_dinov2.lvd142m, no intervention
Also reported per condition: max/median patch norm at the same block depth as the screening detection block, CLS attention mass on the 3 highest-norm patches
(uniform = 3/P) and our outlier-detection rule on the pooled patch norms. Paired bootstrap 95% CI over images.
Both DINOv2 variants are run at 224 px (positional embeddings resampled by timm), as in the earlier runs; the trained-register models were trained at 518.
Limits: one dataset (Pets: fg/bg, 2 classes), one seed, one image subset, mIoU depends on the binarisation threshold (the mean of the map); a different pretraining
recipe is a confound: the trained-register model is a different network, not DINOv2 plus registers.

Usage (Colab):  python reg_dense_trained.py --sizes B,L --out-dir reg_trained_out
Smoke test (random weights, no download):  python reg_dense_trained.py --smoke-test
"""
import argparse, json, math, os, sys, time, traceback
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reg_screen as R
import reg_collateral as C
import reg_dense as D

TRAINED = {'dinov2-B14-reg': ('timm', 'vit_base_patch14_reg4_dinov2.lvd142m', None, 224),
           'dinov2-L14-reg': ('timm', 'vit_large_patch14_reg4_dinov2.lvd142m', None, 224)}
R.MODELS.update(TRAINED)
SIZES = {'B': dict(base='dinov2-B14', reg='dinov2-B14-reg', screen='reg_blk_db14_seed0', sets=['causal_k', 'data_driven_top10']),
         'L': dict(base='dinov2-L14', reg='dinov2-L14-reg', screen='reg_auth_sets', sets=['causal_k', 'authors_released'])}


@torch.no_grad()
def run_cond2(probe, X, neurons, register, bs, dev, want_attn):
    """like reg_dense.run_cond but also returns the patch norms at the detection block"""
    A, Fe, PN = [], [], []
    for s in range(0, len(X), bs):
        _, rec = C.forward(probe, X[s:s + bs].to(dev), neurons, register, attn=want_attn, feats=True)
        f = rec['feats']
        Fe.append(F.layer_norm(f, f.shape[-1:]).half().cpu())
        if want_attn and rec['attn'] is not None:
            A.append(rec['attn'].float().cpu())
        PN.append(rec['patch_norms'].float().cpu())
    return dict(feats=torch.cat(Fe), attn=torch.cat(A) if A else None, norms=torch.cat(PN))


def diag(norms, attn):
    n = norms.numpy().astype(np.float64)
    top3 = norms.topk(3, dim=1).indices
    d = R.detect_outliers(n)
    f = lambda v: float(v) if v is not None else None
    return dict(max_over_median=float(np.mean(n.max(1) / np.median(n, 1))),
                attn_mass_top3=(float(attn.gather(1, top3).sum(1).mean()) if attn is not None else None), uniform_mass=3.0 / n.shape[1],
                rule_has_outliers=bool(d['has_outliers']), rule_method=d['method'], rule_median_ratio=f(d['median_ratio']), rule_ashman_d=f(d['ashman_d']),
                rule_valley_prominence=f(d['valley_prominence']))


def eval_model(key, a, pairs, dev, det, want_sets, screen_dir):
    t0 = time.time()
    vm = R.VM(key, a.smoke_test, dev)
    S = int(vm.tf(pairs[0][0]).shape[-1])
    mean, std = D.norm_stats(vm)
    X, M = D.prep(pairs, S, mean, std)
    R.DETECT_LAYER = det                                         # absolute block index = the screening detection block (same depth for the trained-register model)
    probe = R.Probe(vm, X[:1].to(dev))
    g = math.isqrt(probe.P)
    info = dict(model=key, n_layers=probe.L, n_tokens=probe.T, n_prefix_tokens=probe.prefix, grid=g, img_size=S, detect_block=int(probe.det))
    conds = [('baseline', None, False)]
    ks = {'baseline': 0}
    if want_sets:
        a.screen_dir = screen_dir
        thr, sets, _ = C.load_sets(key, screen_dir, a, probe)
        sets, same = C.dedup(sets)
        missing = [n for n in want_sets if n not in sets]
        info['sets_missing'] = missing; info['sets_identical_merged'] = same; info['sets_available'] = list(sets)
        if missing and not a.smoke_test:
            print('WARNING [%s]: sets %s not found in %s/%s.json (available after dedup: %s; identical sets merged: %s) -> skipped' % (key, missing, screen_dir, key, list(sets), same))
            if 'causal_k' in missing:
                raise RuntimeError('causal_k not found in %s/%s.json' % (screen_dir, key))
        for n in want_sets:
            if n in sets:
                conds.append((n, R.as_dict(sets[n], dev), True)); ks[n] = len(sets[n])
        info['screen_thr'] = thr
    ntr = a.n_train
    Xtr, Xte, Mte = X[:ntr], X[ntr:], M[ntr:]
    ytr, ktr = D.patch_labels(M[:ntr], g)
    out = {}
    for name, nd, reg in conds:
        tr = run_cond2(probe, Xtr, nd, reg, a.bs, dev, False)
        te = run_cond2(probe, Xte, nd, reg, a.bs, dev, True)
        params = D.fit_probe(tr['feats'], ytr, ktr, dev)
        pr = D.probe_seg(te['feats'], Mte, g, S, params, dev)
        zs = D.zero_shot_seg(te['attn'], Mte, g, S) if te['attn'] is not None else None
        out[name] = dict(k=ks[name], probe_miou=pr['miou'], zs=zs, diag=diag(te['norms'], te['attn']),
                         attn4=None if te['attn'] is None else te['attn'][:4].clone())
        print('[%s] %-18s probe mIoU %.4f | zero-shot mIoU %s AP %s | max/median norm %.2f | attn mass top-3 %s' % (
            key, name, np.nanmean(pr['miou']), ('%.4f' % np.nanmean(zs['miou'])) if zs else 'n/a', ('%.4f' % np.nanmean(zs['ap'])) if zs else 'n/a',
            out[name]['diag']['max_over_median'], out[name]['diag']['attn_mass_top3']), flush=True)
        del tr, te
    imgs = [C.denorm(Xte[i], vm) for i in range(4)]
    masks = [(Mte[i] == 1).float().numpy() for i in range(4)]
    info['seconds'] = time.time() - t0
    del probe, vm
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return out, info, imgs, masks


def mean_of(v):
    return None if v is None else float(np.nanmean(v))


def compare(rows, ref, other):
    """paired bootstrap of other - ref for the three per-image measures"""
    d = {}
    for nm, g in (('probe_miou', lambda r: r['probe_miou']),
                  ('zs_miou', lambda r: None if r['zs'] is None else r['zs']['miou']),
                  ('zs_ap', lambda r: None if r['zs'] is None else r['zs']['ap'])):
        x, y = g(other), g(ref)
        if x is not None and y is not None:
            m, lo, hi = D.boot_diff(x, y)
            d[nm] = dict(diff=m, ci95=[lo, hi])
    return d


def figure(path, size, imgs, masks, base, reg, g, names):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = [('image', None), ('foreground', None), ('DINOv2', base['baseline'])] + [('+ test-time reg: %s' % n, base[n]) for n in names] + [('trained registers', reg['baseline'])]
    fig, ax = plt.subplots(4, len(cols), figsize=(2.3 * len(cols), 2.3 * 4), squeeze=False)
    for i in range(4):
        for j, (t, c) in enumerate(cols):
            if j == 0:
                ax[i, j].imshow(imgs[i])
            elif j == 1:
                ax[i, j].imshow(masks[i], cmap='gray')
            elif c['attn4'] is not None:
                ax[i, j].imshow(c['attn4'][i].view(g, g), cmap='viridis')
            ax[i, j].axis('off')
            if i == 0:
                ax[i, j].set_title(t, fontsize=7)
    fig.suptitle('DINOv2-%s: CLS attention (Pets)' % size, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sizes', default='B,L')
    p.add_argument('--out-dir', default='reg_trained_out')
    p.add_argument('--data-root', default='/content/data')
    p.add_argument('--n-train', type=int, default=400)
    p.add_argument('--n-eval', type=int, default=1000)
    p.add_argument('--data-seed', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--screen-b', default=None, help='override the screening folder of the B model')
    p.add_argument('--screen-l', default=None, help='override the screening folder of the L model')
    p.add_argument('--smoke-test', action='store_true')
    a = p.parse_args()
    a.weights_n = 0
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.smoke_test:
        a.n_train, a.n_eval, a.bs, a.sizes = 12, 8, 4, 'B'
        if a.out_dir == 'reg_trained_out':
            a.out_dir = 'reg_trained_smoke'
    os.makedirs(os.path.join(a.out_dir, 'figures'), exist_ok=True)
    SIZES['B']['screen'] = a.screen_b or SIZES['B']['screen']; SIZES['L']['screen'] = a.screen_l or SIZES['L']['screen']
    sizes = [s.strip() for s in a.sizes.split(',') if s.strip()]
    bad = [s for s in sizes if s not in SIZES]
    if bad:
        sys.exit('unknown size(s) %s; use B and/or L' % bad)
    import timm
    for s in sizes:
        assert timm.list_pretrained(R.MODELS[SIZES[s]['reg']][1]), 'timm has no pretrained %s' % R.MODELS[SIZES[s]['reg']][1]
    print('device', dev, '| timm', timm.__version__, '| torch', torch.__version__, '| sizes', sizes)
    pairs = D.load_pairs(a)
    print('loaded %d images with masks' % len(pairs))
    lines = ['| model | condition | k | zero-shot mIoU | d vs DINOv2 (CI95) | zero-shot mAP | d vs DINOv2 (CI95) | probe mIoU | d vs DINOv2 (CI95) | max/median norm | attn mass top-3 (uniform %.3f) | outliers (our rule) |' % (3 / 256.0),
             '|' + '---|' * 12]
    lines2 = ['| model | trained registers minus | zero-shot mIoU (CI95) | zero-shot mAP (CI95) | probe mIoU (CI95) |', '|---|---|---|---|---|']
    fmt = lambda d, k: ('%+.3f [%+.3f, %+.3f]' % (d[k]['diff'], *d[k]['ci95'])) if d and k in d else ''
    for sz in sizes:
        cfg = SIZES[sz]
        try:
            det = C.screen_detect_layer(cfg['base'], argparse.Namespace(screen_dir=cfg['screen'], smoke_test=a.smoke_test))
            print('\n=== DINOv2-%s: screening %s, detection block %s' % (sz, cfg['screen'], det))
            base, binfo, imgs, masks = eval_model(cfg['base'], a, pairs, dev, det, cfg['sets'], cfg['screen'])
            reg, rinfo, _, _ = eval_model(cfg['reg'], a, pairs, dev, det, [], None)
        except Exception as e:
            print('[%s] ERROR %r' % (sz, e)); print(traceback.format_exc())
            json.dump(dict(size=sz, status='error', error=repr(e), traceback=traceback.format_exc()), open(os.path.join(a.out_dir, 'trained_%s.error.json' % sz), 'w'), indent=1)
            continue
        names = [n for n in base if n != 'baseline']
        res = dict(size=sz, status='ok', smoke_test=a.smoke_test, dataset='oxford-iiit-pet test (trimaps)', n_train=a.n_train, n_eval=a.n_eval, data_seed=a.data_seed,
                   timm=timm.__version__, torch=torch.__version__, screening_dir=cfg['screen'], base=binfo, trained=rinfo, conditions=[], trained_minus=[])
        allrows = [(cfg['base'], 'baseline', base['baseline'])] + [('%s + test-time register' % cfg['base'], n, base[n]) for n in names] + [(cfg['reg'] + ' (trained registers)', 'baseline', reg['baseline'])]
        for model, cond, r in allrows:
            d = compare(None, base['baseline'], r) if not (model == cfg['base'] and cond == 'baseline') else {}
            res['conditions'].append(dict(model=model, condition=cond, k=r['k'], probe_miou=mean_of(r['probe_miou']),
                                          zs_miou=mean_of(r['zs']['miou']) if r['zs'] else None, zs_ap=mean_of(r['zs']['ap']) if r['zs'] else None,
                                          diag=r['diag'], vs_dinov2=d))
            dg = r['diag']
            lines.append('| %s | %s | %s | %s | %s | %s | %s | %.4f | %s | %.2f | %s | %s |' % (
                model, cond, r['k'], ('%.3f' % mean_of(r['zs']['miou'])) if r['zs'] else '', fmt(d, 'zs_miou'), ('%.3f' % mean_of(r['zs']['ap'])) if r['zs'] else '', fmt(d, 'zs_ap'),
                mean_of(r['probe_miou']), fmt(d, 'probe_miou'), dg['max_over_median'], ('%.3f' % dg['attn_mass_top3']) if dg['attn_mass_top3'] is not None else '',
                ('yes (%s)' % dg['rule_method']) if dg['rule_has_outliers'] else 'no'))
        for n in names:
            d = compare(None, base[n], reg['baseline'])
            res['trained_minus'].append(dict(versus='%s + test-time register (%s)' % (cfg['base'], n), **d))
            lines2.append('| DINOv2-%s | %s + %s | %s | %s | %s |' % (sz, cfg['base'], n, fmt(d, 'zs_miou'), fmt(d, 'zs_ap'), fmt(d, 'probe_miou')))
        d = compare(None, base['baseline'], reg['baseline'])
        lines2.append('| DINOv2-%s | %s (no register) | %s | %s | %s |' % (sz, cfg['base'], fmt(d, 'zs_miou'), fmt(d, 'zs_ap'), fmt(d, 'probe_miou')))
        np.savez_compressed(os.path.join(a.out_dir, 'per_image_%s.npz' % sz), **{
            '%s__%s__%s' % (m.split(' ')[0], c, k): v for m, c, r in allrows for k, v in (('probe_miou', r['probe_miou']),) + ((('zs_miou', r['zs']['miou']), ('zs_ap', r['zs']['ap'])) if r['zs'] else ())})
        try:
            figure(os.path.join(a.out_dir, 'figures', 'dinov2_%s_attn.png' % sz), sz, imgs, masks, base, reg, binfo['grid'], names)
        except Exception as e:
            res['figure_error'] = repr(e)
        json.dump(D.to_py(res), open(os.path.join(a.out_dir, 'trained_%s.json' % sz), 'w'), indent=1)
    txt = '\n'.join(lines + [''] + lines2)
    if a.smoke_test:
        txt = 'SMOKE TEST (random weights): the numbers below mean nothing.\n\n' + txt
    open(os.path.join(a.out_dir, 'summary.md'), 'w').write(txt + '\n')
    print('\n' + txt + '\n\nsaved in', a.out_dir)
    if a.smoke_test:
        errs = [f for f in os.listdir(a.out_dir) if f.endswith('.error.json')]
        print('SMOKE TEST', 'FAILED' if errs else 'PASSED (mechanics only)')
        sys.exit(1 if errs else 0)


if __name__ == '__main__':
    main()
