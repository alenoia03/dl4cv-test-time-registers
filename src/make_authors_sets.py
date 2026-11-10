"""Build neuron sets with the AUTHORS' selection rule (Jiang et al. 2025, test-time registers) from the scores S stored by reg_screen.py, and inject them into a copy of
the screening JSON so that reg_screen.py (--transfer-from), reg_dense.py and reg_collateral.py (--screen-dir) evaluate them like our own sets.
Authors' rule: S = mean |activation| of each MLP neuron on outlier patches (outliers = patch norm > threshold at the output of the detection block);
set = global top-k of S restricted to layers <= highest_layer (verified in the authors' repo: shared/utils.py filter_layers, inclusive, 0-based = blocks[layer]), i.e. delta 0.
Other deltas (default -1,0,1) write sets with a different cap as diagnostics, named authors_cap<cap>_top<k><tag>.
Usage:
  python make_authors_sets.py --src-dir DIR --key openclip-B16 --H 5 --k 10 --out-dir reg_auth_sets [--deltas -1,0,1]
         [--extra OTHER_DIR/KEY.json:causal_k:ours_blk6_causal_k]     # optionally copy one of our own sets in, to compare under the same threshold/protocol
--src-dir must hold KEY.json and KEY_scores.npz of a run made with the authors' protocol (--detect-layer and --thr as in their config)."""
import argparse, json, os, shutil
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('--src-dir', required=True); p.add_argument('--key', required=True)
p.add_argument('--H', type=int, required=True, help='authors highest_layer'); p.add_argument('--k', type=int, required=True, help='authors top_k')
p.add_argument('--deltas', default='0,1'); p.add_argument('--out-dir', required=True)
p.add_argument('--extra', action='append', default=[], help='JSON_PATH:SET_NAME:NEW_NAME (NEW_NAME must start with ours_)')
p.add_argument('--tag', default='', help='suffix for the set names (e.g. _sp for a run made with --sparsity-filter)')
p.add_argument('--explicit-json', default=None, help='JSON {"layer": [neurons]} with a set released by the authors; written as authors_released')
a = p.parse_args()
outp = os.path.join(a.out_dir, a.key + '.json')
j = json.load(open(outp if os.path.exists(outp) else os.path.join(a.src_dir, a.key + '.json')))   # merge into an existing output JSON
S = np.load(os.path.join(a.src_dir, a.key + '_scores.npz'))['S']
assert j.get('status') == 'ok', j.get('status')
print('%s: S %s, thr %.1f (%s), detect layer %s' % (a.key, S.shape, j['norms']['thr'], j['norms']['thr_source'], j['norm_by_layer']['detect_layer']))
S = np.load(os.path.join(a.src_dir, a.key + '_scores.npz'))['S']
for d in [int(x) for x in a.deltas.split(',')]:
    cap = a.H + d
    M = S.copy(); M[cap + 1:] = -np.inf
    idx = np.argsort(-M, axis=None)[:a.k]
    pairs = [[int(i) // S.shape[1], int(i) % S.shape[1]] for i in idx]
    assert all(l <= cap for l, _ in pairs)
    lay = {}
    for l, _ in pairs: lay[l] = lay.get(l, 0) + 1
    name = 'authors_cap%d_top%d%s' % (cap, a.k, a.tag)
    j['causal'][name] = dict(neurons=pairs, success=-1.0, target_norm=float('nan'), max_other_norm=float('nan'), note='authors rule, layers 0..%d, top-%d of S (success is NOT measured here)' % (cap, a.k))
    print('  %s: layers %s' % (name, dict(sorted(lay.items()))))
if a.explicit_json:
    d = json.load(open(a.explicit_json)); pairs = [[int(l), int(n)] for l, v in d.items() for n in v]
    j['causal']['authors_released'] = dict(neurons=pairs, success=-1.0, target_norm=float('nan'), max_other_norm=float('nan'), note='released by the authors (%s)' % a.explicit_json)
    print('  authors_released: %d neurons, layers %s' % (len(pairs), sorted({l for l, _ in pairs})))
for e in a.extra:
    path, sname, new = e.rsplit(':', 2)
    assert new.startswith('ours_'), 'extra set names must start with ours_'
    o = json.load(open(path))['causal'][sname]
    j['causal'][new] = dict(neurons=o['neurons'], success=-1.0, target_norm=float('nan'), max_other_norm=float('nan'), note='copied from %s:%s' % (path, sname))
    print('  %s: %d neurons from %s' % (new, len(o['neurons']), path))
os.makedirs(a.out_dir, exist_ok=True)
json.dump(j, open(outp, 'w'))
if not os.path.exists(os.path.join(a.out_dir, a.key + '_scores.npz')):
    shutil.copy(os.path.join(a.src_dir, a.key + '_scores.npz'), os.path.join(a.out_dir, a.key + '_scores.npz'))
print('written', os.path.join(a.out_dir, a.key + '.json'))
