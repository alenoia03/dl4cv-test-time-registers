"""reg_ext.py - idea 5 (outlier score vs gain) with MORE models: screening + Pets patch task, same protocol as the 5 models of reg_dense_s1.
Needs reg_screen.py, reg_collateral.py, reg_dense.py, reg_dense_trained.py (run_cond2, diag) in the same folder; none is modified (new models are added to R.MODELS at run time).

For every model in --models (keys below; 'timm' / 'open_clip' names are checked first and unavailable ones skipped with a message):
  1. scan:    reg_screen.py --scan-only (last block) -> detect_scan = our outlier rule on the output of every block.
  2. choice:  detection block = the block flagged by the rule with the largest median-norm ratio (the rule used for final_table.md). No flagged block -> model reported as
              'no_outliers' (a result), no set, no dense run.
  3. screen:  full reg_screen.py at that block (--detect-layer = block - n_layers; Imagenette, 500 calibration + 100 held-out images, seed 0, automatic threshold): neuron sets
              causal_k, rule_r0.5/0.25, data_driven_top10, random control.
  4. dense:   Oxford-IIIT Pet test, --data-seed 1 (the subset of reg_dense_s1), 400 probe-train / 1000 evaluation, 224 px: zero-shot CLS-attention segmentation (mIoU, mAP), linear probe,
              residual outlier score of each condition (max/median patch norm at the detection block, CLS attention mass on the 3 highest-norm patches) -> dense_<key>.json with the
              same fields as reg_dense_s1/dense_*.json, so outlier_vs_gain.py reads both.
Results: <out>/screen_<key>/..., <out>/dense/dense_<key>.json, <out>/ext_summary.md.  Finished models are skipped on re-run (Colab can disconnect).
Usage:  python reg_ext.py --models deit-S16,deit3-B16,dino-B16,augreg-B16,clip-B16-openai,clip-L14-openai --out-dir reg_ext_out
        python reg_ext.py --smoke-test
Models whose CLS attention cannot be recomputed (SigLIP-like heads, EVA02 rope) give attn=None and are not usable here."""
import argparse, glob, json, math, os, sys, time, traceback
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reg_screen as R
import reg_collateral as C
import reg_dense as D
import reg_dense_trained as T

EXTRA = {
    'deit-S16':        ('timm', 'deit_small_patch16_224.fb_in1k',                   None, 224),
    'deit3-B16':       ('timm', 'deit3_base_patch16_224.fb_in1k',                   None, 224),
    'deit3-L16':       ('timm', 'deit3_large_patch16_224.fb_in1k',                  None, 224),
    'dino-B16':        ('timm', 'vit_base_patch16_224.dino',                        None, 224),
    'augreg-B16':      ('timm', 'vit_base_patch16_224.augreg_in21k_ft_in1k',        None, 224),
    'clip-B16-openai': ('openclip', 'ViT-B-16', 'openai', None),
    'clip-L14-openai': ('openclip', 'ViT-L-14', 'openai', None),
}
R.MODELS.update(EXTRA)
DEFAULT = 'deit-S16,deit3-B16,dino-B16,augreg-B16,clip-B16-openai,clip-L14-openai'


def available(key):
    b, name, tag, _ = R.MODELS[key]
    try:
        if b == 'timm':
            import timm
            return bool(timm.list_pretrained(name))
        import open_clip
        return (name, tag) in [(m, t) for m, t in open_clip.list_pretrained()]
    except Exception as e:
        print('  availability check failed for %s: %r (continuing)' % (key, e))
        return True


def run_screen(argv):
    old = sys.argv
    sys.argv = ['reg_screen.py'] + argv
    try:
        R.main()
    except SystemExit as e:
        if e.code not in (0, None):
            print('reg_screen exited with', e.code)
    finally:
        sys.argv = old


def pick_block(jpath):
    """-> (block, n_layers, info) or (None, n_layers, info)"""
    d = json.load(open(jpath))
    sc = d.get('detect_scan') or []
    fl = [s for s in sc if s.get('has_outliers')]
    n = len(sc)
    info = dict(n_blocks=n, flagged=[s['layer'] for s in fl], max_ashman_d=max((s['ashman_d'] for s in sc if s.get('ashman_d') is not None and not math.isnan(s['ashman_d'])), default=None))
    if not fl:
        return None, n, info
    b = max(fl, key=lambda s: s['median_ratio'])
    info.update(block=b['layer'], median_ratio=b['median_ratio'], ashman_d=b['ashman_d'], method=b['method'])
    return b['layer'], n, info


def residual(norms, attn, thr):
    n = norms.numpy().astype(np.float64)
    top3 = norms.topk(3, dim=1).indices
    return dict(max_norm=float(n.max(1).mean()), max_over_median=float(np.mean(n.max(1) / np.median(n, 1))), frac_img_max_over_thr=float((n.max(1) > thr).mean()),
                attn_mass_top3_norm=float(attn.gather(1, top3).sum(1).mean()), uniform_mass=3.0 / n.shape[1])


def dense_model(key, a, pairs, dev, screen_dir, out_path):
    t0 = time.time()
    vm = R.VM(key, a.smoke_test, dev)
    S = int(vm.tf(pairs[0][0]).shape[-1])
    mean, std = D.norm_stats(vm)
    X, M = D.prep(pairs, S, mean, std)
    a.screen_dir = screen_dir
    R.DETECT_LAYER = C.screen_detect_layer(key, a)
    probe = R.Probe(vm, X[:1].to(dev))
    g = math.isqrt(probe.P)
    thr, sets, notes = C.load_sets(key, screen_dir, a, probe)
    sets, same = C.dedup(sets)
    conds = [('baseline', None, False), ('zero_token', None, True)] + [(n, R.as_dict(v, dev), True) for n, v in sets.items()]
    ntr = a.n_train
    Xtr, Xte, Mte = X[:ntr], X[ntr:], M[ntr:]
    ytr, ktr = D.patch_labels(M[:ntr], g)
    per = {}
    for name, nd, reg in conds:
        tr = T.run_cond2(probe, Xtr, nd, reg, a.bs, dev, False)
        te = T.run_cond2(probe, Xte, nd, reg, a.bs, dev, True)
        if te['attn'] is None:
            raise RuntimeError('%s: CLS attention cannot be recomputed for this architecture' % key)
        params = D.fit_probe(tr['feats'], ytr, ktr, dev)
        pr = D.probe_seg(te['feats'], Mte, g, S, params, dev)
        zs = D.zero_shot_seg(te['attn'], Mte, g, S)
        per[name] = dict(probe=pr, zs=zs, res=residual(te['norms'], te['attn'], thr))
        print('[%s] %-18s probe %.4f | zs mIoU %.4f AP %.4f | max/median %.2f | mass top-3 %.3f' % (key, name, np.nanmean(pr['miou']), np.nanmean(zs['miou']), np.nanmean(zs['ap']),
                                                                                              per[name]['res']['max_over_median'], per[name]['res']['attn_mass_top3_norm']), flush=True)
        del tr, te
    b = per['baseline']; rows = []
    for name, nd, reg in conds:
        p = per[name]
        row = dict(condition=name, k=len(sets[name]) if name in sets else 0, pct_images_with_outlier=100 * p['res']['frac_img_max_over_thr'],
                   probe_miou=float(np.nanmean(p['probe']['miou'])), zs_miou=float(np.nanmean(p['zs']['miou'])), zs_pixacc=float(np.nanmean(p['zs']['pixacc'])), zs_ap=float(np.nanmean(p['zs']['ap'])),
                   residual=p['res'])
        if name != 'baseline':
            row['d_zs_miou'], *row['d_zs_miou_ci95'] = D.boot_diff(p['zs']['miou'], b['zs']['miou'])
            row['d_zs_ap'], *row['d_zs_ap_ci95'] = D.boot_diff(p['zs']['ap'], b['zs']['ap'])
            row['d_probe_miou'], *row['d_probe_miou_ci95'] = D.boot_diff(p['probe']['miou'], b['probe']['miou'])
        rows.append(row)
    res = dict(model=key, status='ok', smoke_test=a.smoke_test, dataset='oxford-iiit-pet test (trimaps)', n_train=ntr, n_eval=len(Xte), img_size=S, grid=g, thr=thr, detect_layer=int(probe.det),
               notes=notes, same_as=same, data_seed=a.data_seed, sets={n: dict(k=len(v), layers=sorted({int(l) for l, _ in v})) for n, v in sets.items()}, conditions=rows, seconds=time.time() - t0,
               limits='Pets fg/bg, one seed, 224 px; sets and thr from the screening run (Imagenette)')
    json.dump(D.to_py(res), open(out_path, 'w'), indent=1)
    del probe, vm
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default=DEFAULT)
    p.add_argument('--out-dir', default='reg_ext_out')
    p.add_argument('--data-root', default='/content/data')
    p.add_argument('--n-train', type=int, default=400)
    p.add_argument('--n-eval', type=int, default=1000)
    p.add_argument('--data-seed', type=int, default=1, help='1 = the Pets subset of reg_dense_s1')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--smoke-test', action='store_true')
    a = p.parse_args()
    a.weights_n = 0
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.smoke_test:
        a.n_train, a.n_eval, a.bs, a.models = 12, 8, 4, 'deit-S16'
        if a.out_dir == 'reg_ext_out':
            a.out_dir = 'reg_ext_smoke'
    os.makedirs(os.path.join(a.out_dir, 'dense'), exist_ok=True)
    keys = [k.strip() for k in a.models.split(',') if k.strip()]
    bad = [k for k in keys if k not in R.MODELS]
    if bad:
        sys.exit('unknown model(s) %s; known extra: %s' % (bad, list(EXTRA)))
    pairs = None
    log = []
    for key in keys:
        print('\n=========== %s ===========' % key, flush=True)
        dpath = os.path.join(a.out_dir, 'dense', 'dense_%s.json' % key)
        if os.path.exists(dpath) and not a.smoke_test:
            print('already done, skipping'); log.append((key, 'done earlier', None)); continue
        if not a.smoke_test and not available(key):
            print('NOT AVAILABLE in timm / open_clip of this environment: skipped'); log.append((key, 'not available', None)); continue
        try:
            scan_dir, scr_dir = os.path.join(a.out_dir, 'scan_%s' % key), os.path.join(a.out_dir, 'screen_%s' % key)
            common = ['--models', key, '--seed', str(a.seed)] + (['--smoke-test'] if a.smoke_test else [])
            if not os.path.exists(os.path.join(scan_dir, key + '.json')):
                run_screen(common + ['--scan-only', '--out-dir', scan_dir, '--force'] + (['--n-images', '16', '--n-causal', '4'] if a.smoke_test else []))
            sj = os.path.join(scan_dir, key + '.json')
            if not os.path.exists(sj):
                raise RuntimeError('scan produced no JSON')
            blk, nb, info = pick_block(sj)
            if blk is None and not a.smoke_test:
                print('no block flagged by the rule -> no_outliers (max Ashman D %s)' % info['max_ashman_d'])
                json.dump(dict(model=key, status='no_outliers', scan=info), open(os.path.join(a.out_dir, 'dense', 'noout_%s.json' % key), 'w'), indent=1)
                log.append((key, 'no outliers', info)); continue
            blk = nb - 1 if blk is None else blk
            print('detection block %d of %d (%s)' % (blk, nb, info))
            if not os.path.exists(os.path.join(scr_dir, key + '.json')):
                run_screen(common + ['--detect-layer', str(blk - nb), '--out-dir', scr_dir, '--force'] + (['--n-images', '16', '--n-causal', '4', '--n-k-scan', '4'] if a.smoke_test else []))
            sj2 = os.path.join(scr_dir, key + '.json')
            if not os.path.exists(sj2) or json.load(open(sj2)).get('status') != 'ok':
                raise RuntimeError('screening not ok: %s' % (json.load(open(sj2)).get('status') if os.path.exists(sj2) else 'no JSON'))
            if pairs is None:
                pairs = D.load_pairs(a)
                print('loaded %d Pets images with masks' % len(pairs))
            r = dense_model(key, a, pairs, dev, scr_dir, dpath if not a.smoke_test else os.path.join(a.out_dir, 'dense', 'dense_%s.json' % key))
            log.append((key, 'ok', {**info, 'block': blk}))
        except Exception as e:
            print('[%s] ERROR %r' % (key, e)); print(traceback.format_exc())
            json.dump(dict(model=key, status='error', error=repr(e), traceback=traceback.format_exc()), open(os.path.join(a.out_dir, 'dense', 'error_%s.json' % key), 'w'), indent=1)
            log.append((key, 'error: %r' % e, None))
    L = ['| model | outcome | detection block | median ratio | Ashman D | blocks flagged |', '|---|---|---|---|---|---|']
    for k, o, i in log:
        i = i or {}
        L.append('| %s | %s | %s | %s | %s | %s |' % (k, o, i.get('block', ''), ('%.2f' % i['median_ratio']) if 'median_ratio' in i else '', ('%.2f' % i['ashman_d']) if i.get('ashman_d') is not None and 'block' in i else '',
                                                    ','.join(map(str, i.get('flagged', [])))))
    open(os.path.join(a.out_dir, 'ext_summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n' + '\n'.join(L))
    if a.smoke_test:
        errs = glob.glob(os.path.join(a.out_dir, 'dense', 'error_*.json'))
        print('SMOKE TEST', 'FAILED' if errs else 'PASSED (mechanics only)')
        sys.exit(1 if errs else 0)


if __name__ == '__main__':
    main()
