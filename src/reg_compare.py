#!/usr/bin/env python3
"""
reg_compare.py -- compare two reg_screen.py runs of the same models on different datasets (no torch needed).
  python reg_compare.py reg_screen_out reg_screen_pets [--out compare.md]
A = reference run (e.g. Imagenette), B = new dataset. For every model present in both folders it reports:
  detection: status, threshold, median norm ratio (outlier/bulk)   -> do the automatic rules agree on both datasets?
  selection: saturation layer, causal-k k and layers, overlap (Jaccard) of the causal-k neuron sets
  success  : causal-k set chosen ON B and tested on B (held-out)  vs  the causal-k / rule / top-10 / random sets of A tested on B
             (needs the B run to have been made with --transfer-from A)
"""
import argparse, glob, json, os


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, '*.json')):
        r = json.load(open(f))
        if 'model' in r:
            out[r['model']] = r
    return out


def g(r, *path, default=None):
    for p in path:
        if not isinstance(r, dict) or p not in r:
            return default
        r = r[p]
    return r


def fmt(v, nd=2):
    if v is None:
        return ''
    if isinstance(v, float):
        return ('%.' + str(nd) + 'f') % v
    if isinstance(v, (list, tuple)):
        return ','.join(str(x) for x in v)
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir_a'); ap.add_argument('dir_b'); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    A, B = load(a.dir_a), load(a.dir_b)
    keys = [k for k in A if k in B]
    cols = ['model', 'status A', 'status B', 'agree', 'thr A', 'thr B', 'ratio A', 'ratio B', 'sat A', 'sat B', 'k A', 'k B',
            'layers A', 'layers B', 'Jaccard causal-k', 'succ B (own set)', 'succ A-set on B', 'succ A rule0.25 on B',
            'succ A top10 on B', 'succ A random on B']
    rows, notes = [], []
    for k in keys:
        ra, rb = A[k], B[k]
        sa, sb = ra.get('status'), rb.get('status')
        na = {tuple(x) for x in g(ra, 'causal', 'causal_k', 'neurons', default=[])}
        nb = {tuple(x) for x in g(rb, 'causal', 'causal_k', 'neurons', default=[])}
        jac = len(na & nb) / len(na | nb) if (na or nb) else None
        tr = g(rb, 'transfer', 'sets', default={}) or {}
        rnd = next((v['success'] for n, v in tr.items() if n.startswith('random_top10')), None)
        row = [k, sa, sb, 'yes' if sa == sb else 'NO',
               g(ra, 'norms', 'thr'), g(rb, 'norms', 'thr'), g(ra, 'norms', 'median_ratio'), g(rb, 'norms', 'median_ratio'),
               g(ra, 'layers', 'saturation_layer'), g(rb, 'layers', 'saturation_layer'),
               g(ra, 'scores', 'k'), g(rb, 'scores', 'k'), g(ra, 'scores', 'selected_layers'), g(rb, 'scores', 'selected_layers'),
               jac, g(rb, 'causal', 'causal_k', 'success'), g(tr, 'causal_k', 'success'), g(tr, 'rule_r0.25', 'success'),
               g(tr, 'data_driven_top10', 'success'), rnd]
        rows.append(row)
        if sa != sb:
            notes.append('%s: detection DISAGREES (A=%s, B=%s)' % (k, sa, sb))
        if g(rb, 'transfer', 'status') == 'ok' and g(rb, 'transfer', 'thr_origin', default='').startswith('source'):
            notes.append('%s: no outliers detected on B, transfer evaluated with the threshold of A' % k)
    txt = '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n' + '\n'.join('| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in rows)
    txt += '\n\nA = %s, B = %s. Models only in one folder: %s\n' % (a.dir_a, a.dir_b, sorted(set(A) ^ set(B)) or 'none')
    if notes:
        txt += '\n' + '\n'.join('- ' + n for n in notes) + '\n'
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt)


if __name__ == '__main__':
    main()
