"""Sweep of the outlier threshold  mean + K*std  (K = 2, 3, 4) -> how stable are the neuron sets and the causal test?  From stored JSON, no GPU.
Run folders under ROOT, for each model tag (names as in COLAB_GUIDE 9o and ksweep_run.sh):
  OURS : reg_blk_ob16_seed0 / reg_blk_db14_seed0 / reg_deit7_seed0 / reg_sig6_seed0     (our automatic threshold, causal-k set)
  SEL  : K=3 -> reg_a4_<tag>,  other K -> reg_ks<K>_<tag>     (threshold mean+K std; its own causal-k set; 'transfer' = OUR set at that threshold)
  CROSS: K=3 -> reg_a4x_<tag>, other K -> reg_ksx<K>_<tag>    (--scan-only at OUR threshold; 'transfer' = the SEL set at OUR threshold)
Usage: python ksweep_results.py ROOT --out ksweep_results.md [--ks 2,3,4]
Missing folders are reported, not fatal. A run that ended with 'no calibration image has outliers' is reported as 'no patch above thr'.
Nesting/containment of sets is a measured property here: causal-k ranks neurons with a score that depends on the mask, so sets need not be nested."""
import json, math, os, argparse

TAGS = [('openclip-B16', 'reg_blk_ob16_seed0', 'ob16', 6), ('dinov2-B14', 'reg_blk_db14_seed0', 'db14', 8),
        ('deit-B16', 'reg_deit7_seed0', 'deit', 7), ('siglip-B16', 'reg_sig6_seed0', 'sig', 6)]
N = 100


def wilson(p, n=N, z=1.96):
    k = round(p * n); ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def cell(v):
    lo, hi = wilson(v['success'])
    return '%.2f [%.2f,%.2f]' % (v['success'], lo, hi)


def folder(kind, k, tag):
    if kind == 'sel':
        return 'reg_a4_' + tag if k == 3 else 'reg_ks%g_%s' % (k, tag)
    return 'reg_a4x_' + tag if k == 3 else 'reg_ksx%g_%s' % (k, tag)


def load(root, d, model):
    p = os.path.join(root, d, model + '.json')
    if not os.path.exists(p):
        return None, 'missing %s' % os.path.join(d, model + '.json')
    return json.load(open(p)), None


def pairs(v):
    return {tuple(p) for p in v['neurons']}


def jac(a, b):
    return len(a & b) / max(len(a | b), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root'); ap.add_argument('--out', default='ksweep_results.md'); ap.add_argument('--ks', default='2,3,4')
    a = ap.parse_args()
    ks = [float(x) for x in a.ks.split(',')]
    t1 = ['| model | block | K | thr (mean+K std) | thr / ours | patches above thr (%) | images with >=1 | k found | target reached | layers | in common with ours | contained in ours | Jaccard vs ours |', '|' + '---|' * 13]
    t2 = ['| model | K | set | success at thr K | success at our thr | residual max other norm (thr K / our thr) | mean target norm (thr K / our thr) |', '|' + '---|' * 7]
    t3 = ['| model | K pair | k | k\' | in common | contained (smaller in larger) | Jaccard |', '|' + '---|' * 7]
    notes = []
    for model, od, tag, blk in TAGS:
        o, err = load(a.root, od, model)
        if o is None or o.get('status') != 'ok':
            notes.append('%s: ours run unusable (%s)' % (model, err or o.get('status')))
            continue
        so, to = o['causal']['causal_k'], o['norms']['thr']
        no = pairs(so)
        sets, thrs = {}, {}
        for k in ks:
            x, err = load(a.root, folder('sel', k, tag), model)
            if x is None:
                t1.append('| %s | %d | %g | %s |' % (model, blk, k, err)); continue
            if x.get('status') == 'error' and 'no calibration image has outliers' in x.get('traceback', ''):
                t1.append('| %s | %d | %g | no patch above thr (run ended with status error: no calibration image above the threshold) |' % (model, blk, k)); continue
            if x.get('status') != 'ok':
                t1.append('| %s | %d | %g | run status %s |' % (model, blk, k, x.get('status'))); continue
            src = x['norms'].get('thr_source')
            want = 'a4' if k == 3 else 'sigma%g' % k
            if src != want:
                notes.append('%s K=%g: thr_source in %s is %r, expected %r -> check the run folder' % (model, k, folder('sel', k, tag), src, want))
            sk = x['causal']['causal_k']
            ns = pairs(sk); sets[k] = ns
            inter = len(ns & no)
            lay = ','.join('%d:%d' % (l, sum(1 for p in ns if p[0] == l)) for l in sorted({p[0] for p in ns}))
            thr = x['norms']['thr']; thrs[k] = thr
            t1.append('| %s | %d | %g | %.2f | %.2f | %.2f | %.2f | %d | %s | %s | %d | %.2f | %.2f |' % (
                model, blk, k, thr, thr / to, 100 * x['norms']['outlier_patch_fraction'], x['norms']['images_with_outliers'],
                len(ns), 'yes' if x['scores']['k_target_reached'] else 'NO', lay, inter, inter / max(len(ns), 1), jac(ns, no)))
            ours_at = (x.get('transfer') or {}).get('sets', {}).get('causal_k')
            xx, err2 = load(a.root, folder('cross', k, tag), model)
            sel_at_ours = ((xx or {}).get('transfer') or {}).get('sets', {}).get('causal_k')
            if xx is not None and (xx.get('transfer') or {}).get('thr_origin', 'this dataset') != 'this dataset':
                notes.append('%s K=%g: cross run used the source threshold (our rule found no outliers on this dataset)' % (model, k))
            if ours_at is not None:
                t2.append('| %s | %g | ours (k=%d) | %s | %s | %.1f / %.1f | %.0f / %.0f |' % (
                    model, k, len(no), cell(ours_at), cell(so), ours_at['max_other_norm'], so['max_other_norm'], ours_at['target_norm'], so['target_norm']))
            dash = lambda v, key: ('%.1f' % v[key]) if v else '-'
            t2.append('| %s | %g | K-sigma (k=%d) | %s | %s | %s / %s | %s / %s |' % (
                model, k, len(ns), cell(sk), cell(sel_at_ours) if sel_at_ours else '- (%s)' % (err2 or 'no transfer'),
                dash(sk, 'max_other_norm'), dash(sel_at_ours, 'max_other_norm'),
                '%.0f' % sk['target_norm'], ('%.0f' % sel_at_ours['target_norm']) if sel_at_ours else '-'))
        if len(thrs) >= 3:                                  # thr = mean + K*std at the SAME block and images -> linear in K; otherwise a run used another block / subset
            (k0, t0), (k1, t1_) = sorted(thrs.items())[:2]
            sd = (t1_ - t0) / (k1 - k0)
            bad = [k for k, t in thrs.items() if abs(t - (t0 + sd * (k - k0))) > 2e-3 * max(abs(t), 1.0)]
            if bad:
                notes.append('%s: thresholds are not linear in K (K=%s deviate) -> some run used another block or image subset' % (model, ','.join('%g' % b for b in bad)))
        kk = [k for k in ks if k in sets]
        for i in range(len(kk)):
            for j in range(i + 1, len(kk)):
                A, B = sets[kk[i]], sets[kk[j]]
                small = min(len(A), len(B))
                t3.append('| %s | %g vs %g | %d | %d | %d | %.2f | %.2f |' % (model, kk[i], kk[j], len(A), len(B), len(A & B), len(A & B) / max(small, 1), jac(A, B)))
    out = ['## Neuron set found with threshold mean + K std (K-sigma) vs our automatic threshold', *t1, '',
           '## Causal success (100 held-out images, Wilson 95%): set x threshold', *t2, '',
           '## Stability of the K-sigma sets across K', *t3]
    if notes:
        out += ['', '## Notes (to check)', *['- ' + n for n in notes]]
    open(a.out, 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))


if __name__ == '__main__':
    main()
