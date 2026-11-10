"""Dense-task evaluation of test-time registers (third script, needs reg_screen.py and reg_collateral.py in the same folder).

Question: does moving the register neurons onto an extra token improve PATCH-level quantities, not only keep the classification output?
Data: Oxford-IIIT Pet test split with trimaps (foreground / background / boundary). Image and mask get the same resize (short side) + centre crop.
Two tasks, run for each condition (baseline, zero_token, the neuron sets of the screening run, random_matched):
  1. zero-shot foreground segmentation from the last-block CLS attention averaged over heads, as in Jiang et al. (ImageNet-Segmentation protocol):
     the attention map on the patches is upsampled to the input size; mIoU (fg/bg mean, threshold = image mean of the map), pixel accuracy, mAP (per-image average precision).
  2. linear probe on frozen patch tokens (after the last block; per-token LayerNorm, no affine): fg/bg logistic regression trained on n-train images under the SAME condition,
     evaluated on n-eval other images; logits upsampled bilinearly; mIoU and pixel accuracy.
Statistics: per-image values, paired bootstrap 95% CI of the difference to the baseline (resampling images).
Usage:
  python reg_dense.py --smoke-test
  python reg_dense.py --models openclip-B16,dinov2-B14 --screen-dir reg_blk_seed0_all --out-dir reg_dense_blk
Limits: one dataset (Pets: cat/dog vs background, two classes), one seed, models with a CLS token whose last attention can be recomputed (not SigLIP / EVA02);
the sets and the threshold come from the screening run (calibration on Imagenette, or as stated in that run)."""
import argparse, glob, json, math, os, sys, time, traceback
import numpy as np
import torch
import torch.nn.functional as F

import reg_screen as R
import reg_collateral as C


# ----------------------------------------------------------------------------- data
def load_pairs(a):
    """-> list of (PIL image RGB, PIL trimap)"""
    from PIL import Image
    if a.smoke_test:
        rs = np.random.RandomState(0)
        n = a.n_train + a.n_eval
        out = []
        for _ in range(n):
            im = Image.fromarray(rs.randint(0, 255, (96, 128, 3), dtype=np.uint8))
            m = np.ones((96, 128), np.uint8) * 2
            y0, x0 = rs.randint(10, 40), rs.randint(10, 50)
            m[y0:y0 + 40, x0:x0 + 50] = 1
            m[y0 - 2:y0, x0:x0 + 50] = 3
            out.append((im, Image.fromarray(m)))
        return out
    import socket
    import torchvision.datasets as D
    ds, err = None, None
    for _ in range(3):
        try:
            socket.setdefaulttimeout(60)
            ds = D.OxfordIIITPet(a.data_root, split='test', target_types='segmentation', download=True)
            break
        except Exception as e:
            err = e
        finally:
            socket.setdefaulttimeout(None)
    if ds is None:
        sys.exit('ERROR: Oxford-IIIT Pet (images + trimaps) could not be downloaded (%r). The server is sometimes down: retry in a few minutes.' % (err,))
    idx = np.random.RandomState(a.data_seed).permutation(len(ds))[:a.n_train + a.n_eval]
    out = []
    for i in idx:
        im, m = ds[int(i)]
        out.append((im.convert('RGB'), m))
    return out


def norm_stats(vm):
    mean, std = torch.full((3, 1, 1), 0.5), torch.full((3, 1, 1), 0.5)
    for t in getattr(vm.tf, 'transforms', []):
        if t.__class__.__name__ == 'Normalize':
            mean, std = torch.tensor(t.mean).view(3, 1, 1).float(), torch.tensor(t.std).view(3, 1, 1).float()
    return mean, std


def prep(pairs, S, mean, std):
    """resize short side to S (bicubic image / nearest mask) + centre crop S -> X (N,3,S,S) float, M (N,S,S) uint8 with 1 fg, 2 bg, 3 boundary"""
    from PIL import Image
    X, M = [], []
    for im, m in pairs:
        w, h = im.size
        sc = S / min(w, h)
        nw, nh = max(S, int(round(w * sc))), max(S, int(round(h * sc)))
        im2 = im.resize((nw, nh), Image.BICUBIC); m2 = m.resize((nw, nh), Image.NEAREST)
        l, t = (nw - S) // 2, (nh - S) // 2
        im2 = im2.crop((l, t, l + S, t + S)); m2 = m2.crop((l, t, l + S, t + S))
        x = torch.from_numpy(np.asarray(im2, dtype=np.float32) / 255.).permute(2, 0, 1)
        mm = np.asarray(m2).astype(np.uint8)
        if mm.min() == 0:                                  # some loaders give 0/1/2 instead of 1/2/3
            mm = mm + 1
        X.append((x - mean) / std); M.append(torch.from_numpy(mm))
    return torch.stack(X), torch.stack(M)


# ----------------------------------------------------------------------------- features under one condition
@torch.no_grad()
def run_cond(probe, X, neurons, register, thr, bs, dev, want_attn):
    A, Fe, HO = [], [], []
    for s in range(0, len(X), bs):
        _, rec = C.forward(probe, X[s:s + bs].to(dev), neurons, register, attn=want_attn, feats=True)
        f = rec['feats']
        Fe.append(F.layer_norm(f, f.shape[-1:]).half().cpu())
        if want_attn and rec['attn'] is not None:
            A.append(rec['attn'].float().cpu())
        HO.append((rec['patch_norms'] > thr).any(1).float().cpu())
    return dict(feats=torch.cat(Fe), attn=torch.cat(A) if A else None, has_outlier=torch.cat(HO))


# ----------------------------------------------------------------------------- metrics (per image)
def up(v, g, S):
    """(N, g*g) -> (N, S, S) bilinear"""
    return F.interpolate(v.view(-1, 1, g, g).float(), size=(S, S), mode='bilinear', align_corners=False)[:, 0]


def iou_pair(pred, fg, valid):
    """per-image mean of fg and bg IoU on valid pixels; pred, fg, valid: (N,S,S) bool"""
    res, acc = [], []
    for p, f, v in zip(pred, fg, valid):
        p, f = p[v], f[v]
        if v.sum() == 0:
            res.append(float('nan')); acc.append(float('nan')); continue
        i1, u1 = (p & f).sum().item(), (p | f).sum().item()
        i0, u0 = (~p & ~f).sum().item(), (~p | ~f).sum().item()
        ious = [i / u for i, u in ((i1, u1), (i0, u0)) if u > 0]
        res.append(float(np.mean(ious)) if ious else float('nan'))
        acc.append((p == f).float().mean().item())
    return np.array(res), np.array(acc)


def per_image_ap(score, fg, valid, step=2):
    from sklearn.metrics import average_precision_score
    out = []
    for s, f, v in zip(score, fg, valid):
        s, f, v = s[::step, ::step], f[::step, ::step], v[::step, ::step]
        s, f = s[v].numpy(), f[v].numpy()
        out.append(float(average_precision_score(f, s)) if 0 < f.sum() < len(f) else float('nan'))
    return np.array(out)


def zero_shot_seg(attn, M, g, S):
    A = up(attn, g, S)
    fg, valid = (M == 1), (M != 3)
    thr = A.flatten(1).mean(1).view(-1, 1, 1)
    miou, acc = iou_pair(A > thr, fg, valid)
    ap = per_image_ap(A, fg, valid)
    return dict(miou=miou, pixacc=acc, ap=ap)


def patch_labels(M, g):
    """patch-level fg/bg labels and a mask of the patches kept (boundary-free)"""
    fg = (M == 1).float().unsqueeze(1); valid = (M != 3).float().unsqueeze(1)
    pf = F.adaptive_avg_pool2d(fg, g)[:, 0].flatten(1); pv = F.adaptive_avg_pool2d(valid, g)[:, 0].flatten(1)
    lab = (pf / pv.clamp_min(1e-6) > 0.5).long()
    keep = pv > 0.5
    return lab, keep


def fit_probe(Ftr, ytr, keep, dev, iters=100, wd=1e-3):
    X = Ftr.reshape(-1, Ftr.shape[-1])[keep.flatten()].float().to(dev)
    y = ytr.flatten()[keep.flatten()].to(dev)
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
    X = (X - mu) / sd
    W = torch.zeros(X.shape[1], 2, device=dev, requires_grad=True); b = torch.zeros(2, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y) + wd * (W ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return W.detach(), b.detach(), mu, sd


@torch.no_grad()
def probe_seg(Fte, M, g, S, params, dev, bs=32):
    W, b, mu, sd = params
    preds = []
    for s in range(0, len(Fte), bs):
        f = (Fte[s:s + bs].float().to(dev) - mu) / sd
        z = f @ W + b
        d = (z[..., 1] - z[..., 0]).cpu()                              # fg logit - bg logit, (B, P)
        preds.append(up(d, g, S) > 0)
    pred = torch.cat(preds)
    miou, acc = iou_pair(pred, M == 1, M != 3)
    return dict(miou=miou, pixacc=acc)


def boot_diff(a, b, n=2000, seed=0):
    d = (np.asarray(a) - np.asarray(b)); d = d[~np.isnan(d)]
    rs = np.random.RandomState(seed)
    m = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ----------------------------------------------------------------------------- figure
def make_fig(probe, X, M, g, S, thr, nd, path, set_name, dev, n=4):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xb = X[:n].to(dev)
    _, rb = C.forward(probe, xb, attn=True, feats=True)
    _, rr = C.forward(probe, xb, nd, True, attn=True, feats=True)
    def pca(f):
        f = F.layer_norm(f, f.shape[-1:])
        out = []
        for z in f:
            z = z - z.mean(0, keepdim=True)
            U, Sg, V = torch.pca_lowrank(z, q=3, center=False)
            c = z @ V[:, :3]
            c = (c - c.amin(0)) / (c.amax(0) - c.amin(0) + 1e-6)
            out.append(c.view(g, g, 3).cpu())
        return out
    pb, pr = pca(rb['feats']), pca(rr['feats'])
    cols = 6 if rb['attn'] is not None else 4
    fig, ax = plt.subplots(n, cols, figsize=(2.4 * cols, 2.4 * n), squeeze=False)
    for i in range(n):
        ax[i, 0].imshow(C.denorm(X[i], probe.vm)); ax[i, 0].set_title('image', fontsize=8)
        ax[i, 1].imshow((M[i] == 1).float().numpy(), cmap='gray'); ax[i, 1].set_title('foreground mask', fontsize=8)
        c = 2
        if rb['attn'] is not None:
            ax[i, c].imshow(rb['attn'][i].view(g, g).cpu(), cmap='viridis'); ax[i, c].set_title('CLS attn (baseline)', fontsize=8)
            ax[i, c + 1].imshow(rr['attn'][i].view(g, g).cpu(), cmap='viridis'); ax[i, c + 1].set_title('CLS attn (register)', fontsize=8)
            c += 2
        ax[i, c].imshow(pb[i].numpy()); ax[i, c].set_title('feature PCA (baseline)', fontsize=8)
        ax[i, c + 1].imshow(pr[i].numpy()); ax[i, c + 1].set_title('feature PCA (register %s)' % set_name, fontsize=7)
        for k in range(cols):
            ax[i, k].axis('off')
    fig.suptitle('%s: baseline vs test-time register (Pets)' % probe.vm.key, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- one model
def run_model(key, a, pairs, dev, out_dir):
    t0 = time.time()
    vm = R.VM(key, a.smoke_test, dev)
    x0 = vm.tf(pairs[0][0])
    S = int(x0.shape[-1])
    mean, std = norm_stats(vm)
    X, M = prep(pairs, S, mean, std)
    R.DETECT_LAYER = C.screen_detect_layer(key, a)
    probe = R.Probe(vm, X[:1].to(dev))
    g = math.isqrt(probe.P)
    thr, sets, notes = C.load_sets(key, a.screen_dir, a, probe)
    sets, same = C.dedup(sets)
    conds = [('baseline', None, False), ('zero_token', None, True)] + [(n, R.as_dict(v, dev), True) for n, v in sets.items()]
    ntr = a.n_train
    Xtr, Mtr, Xte, Mte = X[:ntr], M[:ntr], X[ntr:], M[ntr:]
    ytr, ktr = patch_labels(Mtr, g)
    res = dict(model=key, status='ok', smoke_test=a.smoke_test, dataset='oxford-iiit-pet test (trimaps)', n_train=ntr, n_eval=len(Xte), img_size=S, grid=g,
               thr=thr, detect_layer=int(probe.det), notes=notes, same_as=same, data_seed=a.data_seed,
               sets={n: dict(k=len(v), layers=sorted({int(l) for l, _ in v})) for n, v in sets.items()},
               limits='Pets: foreground/background only (2 classes); one seed; sets and thr from the screening run; fp32; CLS attention recomputed from the last block input')
    per, rows, base = {}, [], None
    for name, nd, reg in conds:
        tr = run_cond(probe, Xtr, nd, reg, thr, a.bs, dev, False)
        te = run_cond(probe, Xte, nd, reg, thr, a.bs, dev, True)
        params = fit_probe(tr['feats'], ytr, ktr, dev)
        pr = probe_seg(te['feats'], Mte, g, S, params, dev)
        zs = zero_shot_seg(te['attn'], Mte, g, S) if te['attn'] is not None else None
        per[name] = dict(probe=pr, zs=zs, has_out=float(te['has_outlier'].mean()))
        print('[%s] %-18s probe mIoU %.4f | zero-shot mIoU %s AP %s | images with outliers %.1f%%' % (
            key, name, np.nanmean(pr['miou']), ('%.4f' % np.nanmean(zs['miou'])) if zs else 'n/a', ('%.4f' % np.nanmean(zs['ap'])) if zs else 'n/a', 100 * per[name]['has_out']))
    b = per['baseline']
    out_conds = []
    for name, nd, reg in conds:
        p = per[name]
        row = dict(condition=name, k=len(sets[name]) if name in sets else 0, pct_images_with_outlier=100 * p['has_out'],
                   probe_miou=float(np.nanmean(p['probe']['miou'])), probe_pixacc=float(np.nanmean(p['probe']['pixacc'])))
        if p['zs'] is not None:
            row.update(zs_miou=float(np.nanmean(p['zs']['miou'])), zs_pixacc=float(np.nanmean(p['zs']['pixacc'])), zs_ap=float(np.nanmean(p['zs']['ap'])))
        if name != 'baseline':
            row['d_probe_miou'], *row['d_probe_miou_ci95'] = boot_diff(p['probe']['miou'], b['probe']['miou'])
            if p['zs'] is not None:
                row['d_zs_miou'], *row['d_zs_miou_ci95'] = boot_diff(p['zs']['miou'], b['zs']['miou'])
                row['d_zs_ap'], *row['d_zs_ap_ci95'] = boot_diff(p['zs']['ap'], b['zs']['ap'])
        out_conds.append(row)
    res['conditions'] = out_conds
    first = next(iter(sets))
    try:
        make_fig(probe, Xte, Mte, g, S, thr, R.as_dict(sets[first], dev), os.path.join(out_dir, 'figures', key + '_dense.png'), first, dev)
    except Exception as e:
        res['figure_error'] = repr(e)
    res['seconds'] = time.time() - t0
    return res


def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o


def write_summary(results, out_dir):
    f = lambda x, d=3: '' if x is None else ('%.*f' % (d, x))
    ci = lambda v: '' if v is None else '[%+.3f, %+.3f]' % tuple(v)
    L = ['| model | condition | k | % img with outlier | zero-shot mIoU | d (CI95) | zero-shot mAP | d (CI95) | probe mIoU | d (CI95) |', '|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        for c in r['conditions']:
            L.append('| %s | %s | %s | %.1f | %s | %s | %s | %s | %s | %s |' % (
                r['model'], c['condition'], c['k'], c['pct_images_with_outlier'], f(c.get('zs_miou')), ('%+.3f %s' % (c['d_zs_miou'], ci(c['d_zs_miou_ci95']))) if 'd_zs_miou' in c else '',
                f(c.get('zs_ap')), ('%+.3f %s' % (c['d_zs_ap'], ci(c['d_zs_ap_ci95']))) if 'd_zs_ap' in c else '',
                f(c['probe_miou']), ('%+.3f %s' % (c['d_probe_miou'], ci(c['d_probe_miou_ci95']))) if 'd_probe_miou' in c else ''))
    open(os.path.join(out_dir, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', default='openclip-B16,dinov2-B14')
    p.add_argument('--screen-dir', default='reg_screen_out')
    p.add_argument('--out-dir', default='reg_dense_out')
    p.add_argument('--data-root', default='/content/data')
    p.add_argument('--n-train', type=int, default=400, help='images for the linear probe')
    p.add_argument('--n-eval', type=int, default=1000, help='images for both evaluations')
    p.add_argument('--data-seed', type=int, default=0)
    p.add_argument('--seed', type=int, default=0, help='random_matched control')
    p.add_argument('--weights-n', type=int, default=0, help='size of the weights-only set (0 = skip)')
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.smoke_test:
        a.n_train, a.n_eval, a.bs = 12, 8, 4
        if a.out_dir == 'reg_dense_out':
            a.out_dir = 'reg_dense_smoke'
        if a.models == p.get_default('models'):
            a.models = 'openclip-B16,dinov2-S14'
    os.makedirs(os.path.join(a.out_dir, 'figures'), exist_ok=True)
    keys = [k.strip() for k in a.models.split(',') if k.strip()]
    bad = [k for k in keys if k not in R.MODELS]
    if bad:
        sys.exit('unknown model(s) %s; available: %s' % (bad, ', '.join(R.MODELS)))
    if not a.smoke_test and not glob.glob(os.path.join(a.screen_dir, '*.json')):
        sys.exit('ERROR: no screening results in --screen-dir "%s" (unzipped in THIS Colab session? check with !ls)' % a.screen_dir)
    print('device', dev, '| models', keys)
    pairs = load_pairs(a)
    print('loaded %d images with masks' % len(pairs))
    for k in keys:
        jp = os.path.join(a.out_dir, 'dense_' + k + '.json')
        if os.path.exists(jp) and not a.overwrite and not a.smoke_test:
            print('[%s] already done (%s): skipped, use --overwrite' % (k, jp)); continue
        try:
            res = run_model(k, a, pairs, dev, a.out_dir)
        except Exception as e:
            res = dict(model=k, status='error', error=repr(e), traceback=traceback.format_exc())
            print('[%s] ERROR %r' % (k, e)); print(res['traceback'])
        if res.get('status') != 'ok' and os.path.exists(jp):
            jp = jp.replace('.json', '.error.json')
        json.dump(to_py(res), open(jp, 'w'), indent=1)
    results = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out_dir, 'dense_*.json'))) if not f.endswith('.error.json')]
    write_summary(results, a.out_dir)
    print('\nsaved in', a.out_dir)
    if a.smoke_test:
        if any(json.load(open(f)).get('status') != 'ok' for f in glob.glob(os.path.join(a.out_dir, 'dense_*.json'))):
            sys.exit('SMOKE TEST FAILED')
        print('SMOKE TEST PASSED (mechanics only)')


if __name__ == '__main__':
    main()
