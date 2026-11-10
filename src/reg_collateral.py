#!/usr/bin/env python3
"""
reg_collateral.py -- collateral damage of the test-time register (Jiang et al., NeurIPS 2025), measured on the neuron sets found by
reg_screen.py (same folder; this script imports it). Colab: upload reg_screen.py AND reg_collateral.py.

For every model it compares, on the SAME images:
  baseline      the unmodified model
  zero_token    one extra zero token is appended at block 0, NO neuron is shifted (cost of the extra token alone)
  <set>         extra token + shift of a neuron set (copy the max activation of each selected neuron to the extra token, zero it on
                all patch tokens; same operation as reg_screen.apply_shift). The extra token is removed after the last block, so the
                output (CLS / pooled embedding) has the usual shape. Sets (read from <screen-dir>/<model>.json):
                  causal_k, rule_r0.5, rule_r0.25, data_driven_top10   (identical sets are run once)
                  weights_top200   top-N neurons (global, by the best weight-only score) from <screen-dir>/<model>_scores.npz: no data needed
                  random_matched   control: same layers and same k as causal_k, random neurons
Metrics:
  - CLIP-like models (open_clip backend): zero-shot top-1/top-5, 1000-way ImageNet class names with the open_clip templates, on images
    of Imagenette val (10 ImageNet classes) or, with --imagenet-val DIR, on a random subset of the real ImageNet val (ImageFolder, wnid folders).
  - DINOv2 / DeiT / MAE (timm): no text tower -> k-NN accuracy (k=20, cosine) of the CLS feature, train/test from Imagenette, the
    SAME condition applied to train and test images.
  - all models: accuracy difference vs baseline with paired bootstrap 95% CI, cosine between the embedding with/without register,
    % of images that still have a patch above the outlier threshold, norm of the register token at the last block, attention mass of the
    CLS query (last block) on outlier patches (baseline) vs on the register token (timm and open_clip attention only; EVA: not available).
  - figure per model: patch-norm map and CLS attention map, baseline vs register.
Important limits (also written in the JSON): Imagenette has 10 classes, so zero-shot accuracy is near the ceiling and small damage is hard to see
(cosine drift is more sensitive); the thr / sets come from the screening run, not from this data; one seed; Colab T4, fp32.

Usage:
  python reg_collateral.py --smoke-test
  python reg_collateral.py --models openclip-B16,siglip-B16 --screen-dir reg_screen_out --out-dir reg_collateral_out
"""
import argparse, csv, glob, json, math, os, sys, time, traceback
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reg_screen as R

# Imagenette wnid -> index in the 1000 ImageNet-1k classes (sorted wnid order, same as open_clip IMAGENET_CLASSNAMES)
IMAGENETTE_IDX = {'n01440764': 0, 'n02102040': 217, 'n02979186': 482, 'n03000684': 491, 'n03028079': 497,
                  'n03394916': 566, 'n03417042': 569, 'n03425413': 571, 'n03445777': 574, 'n03888257': 701}
SET_NAMES = ['causal_k', 'rule_r0.5', 'rule_r0.25', 'data_driven_top10']


# ----------------------------------------------------------------------------- data
def _pick(n_total, n, seed):
    return np.random.RandomState(seed).permutation(n_total)[:n]


def load_eval(a):
    """-> (list of PIL, labels in 0..999, dataset name, list of PIL knn-train or None, knn-train labels)"""
    from PIL import Image
    if a.smoke_test:
        rs = np.random.RandomState(0)
        mk = lambda n: [Image.fromarray(rs.randint(0, 255, (256, 256, 3), dtype=np.uint8)) for _ in range(n)]
        lab = rs.randint(0, 10, a.n_eval)
        return mk(a.n_eval), np.array([list(IMAGENETTE_IDX.values())[i] for i in lab]), 'smoke', mk(a.n_train), rs.randint(0, 10, a.n_train)
    import torchvision.datasets as D
    if a.imagenet_val:
        ds = D.ImageFolder(a.imagenet_val)
        assert len(ds.classes) == 1000, '--imagenet-val must be a folder with the 1000 wnid sub-folders (found %d)' % len(ds.classes)
        idx = _pick(len(ds), a.n_eval, a.eval_seed)
        pils = [ds[int(i)][0].convert('RGB') for i in idx]
        return pils, np.array([ds.targets[int(i)] for i in idx]), 'imagenet-val(%d imgs)' % len(idx), None, None
    ds = D.Imagenette(a.data_root, split='val', size='320px', download=True)
    to_in = np.array([IMAGENETTE_IDX[w] for w in ds.wnids])
    idx = _pick(len(ds), a.n_eval, a.eval_seed)       # eval_seed=0: the 1000 images used in all earlier collateral runs
    pils = [ds[int(i)][0].convert('RGB') for i in idx]
    labs10 = np.array([ds[int(i)][1] for i in idx])
    dt = D.Imagenette(a.data_root, split='train', size='320px', download=True)     # k-NN train set (non-CLIP models only)
    ti = _pick(len(dt), a.n_train, 1 + a.eval_seed)
    tr = ([dt[int(i)][0].convert('RGB') for i in ti], np.array([dt[int(i)][1] for i in ti]))
    return pils, to_in[labs10], 'imagenette-val(%d imgs, 10 classes, 1000-way zero-shot)' % len(idx), tr[0], tr[1]


# ----------------------------------------------------------------------------- hooks: extra token, shift, attention
def _identity_rope_row(rope):
    """one extra position for a timm/EVA rotary embedding (..., N, 2d) laid out [sin | cos]: sin=0, cos=1 -> no rotation."""
    s = rope.shape[-1] // 2
    row = torch.cat([torch.zeros(s), torch.ones(s)]).to(rope)
    shape = list(rope.shape); shape[-2] = 1
    return row.expand(shape)


def _attn_row0(mod, args):
    """CLS-query attention probabilities (B, N) averaged over heads, recomputed from the block input; None if unsupported."""
    try:
        if isinstance(mod, nn.MultiheadAttention):
            x = args[0]
            if not mod.batch_first:
                x = x.transpose(0, 1)
            B, N, E = x.shape
            W, b = mod.in_proj_weight, mod.in_proj_bias
            q = F.linear(x[:, :1], W[:E], b[:E]); k = F.linear(x, W[E:2 * E], b[E:2 * E])
            H = mod.num_heads
            q = q.reshape(B, 1, H, E // H).transpose(1, 2); k = k.reshape(B, N, H, E // H).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) * (E // H) ** -0.5
        elif type(mod).__name__ == 'Attention' and hasattr(mod, 'qkv') and hasattr(mod, 'scale'):
            x = args[0]
            B, N, C = x.shape
            qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k = mod.q_norm(qkv[0]), mod.k_norm(qkv[1])
            att = (q[:, :, :1] * mod.scale) @ k.transpose(-2, -1)
        else:
            return None
        return att.softmax(-1).mean(1)[:, 0].float()
    except Exception:
        return None


def forward(probe, x, neurons=None, register=False, attn=False, feats=False):
    """One forward pass. neurons: dict layer -> LongTensor (shift onto the extra token; needs register=True).
    -> out (model output), rec: patch_norms (B,P) of the DETECTION block (default last; reg_screen --detect-layer), reg_norm (B,) norm of the extra token at that block or None,
    attn (B, P) CLS attention on patches (and attn_reg (B,) mass on the extra token) if attn=True and supported;
    feats (B, P, D) patch tokens after the last block (before the final norm) if feats=True."""
    vm = probe.vm
    rec, hooks = {'reg_norm': None, 'attn': None, 'attn_reg': None}, []
    last, bf, T, pre = probe.blocks[-1], probe.batch_first, probe.T, probe.prefix
    tdim = 1 if bf else 0
    if register:
        def add_tok(m, args, kwargs):
            h = args[0]
            z = torch.zeros_like(h.narrow(tdim, 0, 1))
            if 'rope' in kwargs and kwargs['rope'] is not None:
                kwargs = dict(kwargs); kwargs['rope'] = torch.cat([kwargs['rope'], _identity_rope_row(kwargs['rope'])], dim=-2)
            return (torch.cat([h, z], dim=tdim),) + tuple(args[1:]), kwargs
        hooks.append(probe.blocks[0].register_forward_pre_hook(add_tok, with_kwargs=True))
        def fix_rope(m, args, kwargs):                                   # EVA02 (timm): rotary embedding is passed to every block
            if kwargs.get('rope') is not None:
                kwargs = dict(kwargs); kwargs['rope'] = torch.cat([kwargs['rope'], _identity_rope_row(kwargs['rope'])], dim=-2)
            return args, kwargs
        for b in probe.blocks[1:]:
            hooks.append(b.register_forward_pre_hook(fix_rope, with_kwargs=True))
        if neurons:
            tgt = torch.full((x.shape[0],), T, dtype=torch.long, device=x.device)       # absolute index of the extra token
            for l, idx in neurons.items():
                def pre_shift(m, args, idx=idx):
                    o2 = R.apply_shift(probe.btd(args[0]).clone(), idx, pre, tgt)
                    return (o2 if bf else o2.transpose(0, 1),) + tuple(args[1:])
                hooks.append(probe.hook_mods[l].register_forward_pre_hook(pre_shift))

    def grab_norms(m, args, out):                                         # block output at the DETECTION layer (default: the last block)
        bt = probe.btd(out[0] if isinstance(out, tuple) else out)
        if register:
            rec['reg_norm'] = bt[:, -1].norm(dim=-1).float()              # extra token = last row
        rec['patch_norms'] = bt[:, pre:pre + probe.P].norm(dim=-1).float()
    def post_last(m, args, out):
        if probe.det == probe.L - 1:
            grab_norms(m, args, out)                                      # before the extra token is dropped
        if feats:                                                         # patch tokens after the last block (extra token is the last row: excluded by the slice)
            ob = out[0] if isinstance(out, tuple) else out
            rec['feats'] = probe.btd(ob)[:, pre:pre + probe.P].float()
        if register:                                                      # drop the extra token after the last block
            o = out[0] if isinstance(out, tuple) else out
            bt = probe.btd(o)[:, :-1]
            o = bt if bf else bt.transpose(0, 1)
            out = (o,) + tuple(out[1:]) if isinstance(out, tuple) else o
        return out
    hooks.append(last.register_forward_hook(post_last))
    if probe.det != probe.L - 1:
        hooks.append(probe.blocks[probe.det].register_forward_hook(grab_norms))
    if attn:
        def pre_att(m, args, kwargs=None):
            a = _attn_row0(m, args)
            if a is not None:
                rec['attn'] = a[:, pre:pre + probe.P]
                rec['attn_reg'] = a[:, -1] if register else None
        hooks.append(last.attn.register_forward_pre_hook(pre_att))
    try:
        with torch.no_grad():
            out = vm.fwd(x)
    finally:
        for h in hooks:
            h.remove()
    return out, rec


def embed(vm, out):
    e = out if vm.backend == 'openclip' else out[:, 0]
    return F.normalize(e.float(), dim=-1)


@torch.no_grad()
def extract(probe, X, neurons, register, thr, bs, dev):
    vm, E, MX, NO, RN = probe.vm, [], [], [], []
    for s in range(0, len(X), bs):
        out, rec = forward(probe, X[s:s + bs].to(dev), neurons, register)
        E.append(embed(vm, out).cpu()); pn = rec['patch_norms']
        MX.append(pn.max(1).values.cpu()); NO.append((pn > thr).sum(1).cpu())
        RN.append(rec['reg_norm'].cpu() if rec['reg_norm'] is not None else torch.full((pn.shape[0],), float('nan')))
    return dict(emb=torch.cat(E), max_norm=torch.cat(MX), n_out=torch.cat(NO), reg_norm=torch.cat(RN))


# ----------------------------------------------------------------------------- classifiers and statistics
@torch.no_grad()
def text_classifier(vm, templates, dev, smoke, emb_dim):
    if smoke:                                                    # no tokenizer download in the sandbox
        g = torch.Generator().manual_seed(0)
        return F.normalize(torch.randn(emb_dim, 1000, generator=g), dim=0)
    import open_clip
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES
    tok = open_clip.get_tokenizer(vm.name)
    W = []
    for s in range(0, 1000, 50):
        texts = [t(c) for c in IMAGENET_CLASSNAMES[s:s + 50] for t in templates]
        e = F.normalize(vm.model.encode_text(tok(texts).to(dev)).float(), dim=-1).view(-1, len(templates), emb_dim if emb_dim else -1)
        W.append(F.normalize(e.mean(1), dim=-1).cpu())
    return torch.cat(W).T                                         # (D,1000)


def knn_predict(ftr, ytr, fte, k=20):
    sim = fte @ ftr.T
    idx = sim.topk(k, dim=1).indices
    votes = torch.zeros(fte.shape[0], int(ytr.max()) + 1)
    votes.scatter_add_(1, torch.as_tensor(ytr)[idx], torch.ones(idx.shape))
    return votes.argmax(1).numpy()


def boot_ci(diff, n=2000, seed=0):
    rs = np.random.RandomState(seed)
    m = [diff[rs.randint(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ----------------------------------------------------------------------------- neuron sets
def load_sets(key, screen_dir, a, probe):
    """-> (thr, {name: [(l,n),...]}, notes). Smoke test: synthetic sets."""
    notes = []
    if a.smoke_test:
        L = probe.L
        g = np.random.RandomState(0)
        s = [(L // 2, int(g.randint(probe.N))) for _ in range(3)]
        return 50.0, {'causal_k': s}, notes
    p = os.path.join(screen_dir, key + '.json')
    if not os.path.exists(p):
        raise FileNotFoundError('%s not found: run reg_screen.py for this model first (or fix --screen-dir)' % p)
    d = json.load(open(p))
    if d.get('status') != 'ok':
        raise RuntimeError('screening status for %s is %r (no outliers / error): nothing to test' % (key, d.get('status')))
    ai = d['arch_info']
    if ai.get('hook_at') == 'mlp_norm_input' or (ai.get('mlp_norm') and ai.get('hook_at') != 'out_proj_input'):
        raise RuntimeError('%s: screening JSON was produced with the legacy hook on the MLP LayerNorm (EVA02; hook_at=%r): rerun reg_screen.py '
                           '(v5+) with the default hook, or point --screen-dir to the new run' % (key, ai.get('hook_at')))
    thr = float(d['norms']['thr'])
    sets = {}
    for nm in SET_NAMES + [k_ for k_ in d['causal'] if k_.startswith(('authors_', 'ours_'))]:   # authors_* / ours_* = sets injected by make_authors_sets.py
        if nm in d['causal']:
            sets[nm] = [(int(l), int(n)) for l, n in d['causal'][nm]['neurons']]
    # weights-only top-N (global, best weight score, layers 0..scope)
    npz = os.path.join(screen_dir, key + '_scores.npz')
    wname = next((k_ for k_ in d['causal'] if k_.startswith('weights_top10(')), None)
    if wname and os.path.exists(npz) and a.weights_n > 0:
        sc = wname[len('weights_top10('):-1]
        z = np.load(npz)
        if 'weights_' + sc in z.files:
            S = torch.tensor(z['weights_' + sc])
            sets['weights_top%d' % a.weights_n] = R.topk_pairs(S, min(a.weights_n, S.numel()), list(range(S.shape[0])))
            notes.append('weights set uses score "%s" over layers 0..%d' % (sc, S.shape[0] - 1))
    # matched random control: same layers, same k as causal_k
    base = sets.get('causal_k') or next(iter(sets.values()))
    g = np.random.RandomState(a.seed)
    sets['random_matched'] = [(l, int(g.randint(probe.N))) for l, _ in base]
    return thr, sets, notes


def dedup(sets):
    seen, out, same = {}, {}, {}
    for n, v in sets.items():
        k = frozenset(map(tuple, v))
        if k in seen:
            same[n] = seen[k]
        else:
            seen[k] = n; out[n] = v
    return out, same


# ----------------------------------------------------------------------------- figure
def denorm(x, vm):
    mean, std = None, None
    for t in getattr(vm.tf, 'transforms', []):
        if t.__class__.__name__ == 'Normalize':
            mean, std = torch.tensor(t.mean).view(3, 1, 1), torch.tensor(t.std).view(3, 1, 1)
    im = x.cpu() * std + mean if mean is not None else (x.cpu() - x.min()) / (x.max() - x.min() + 1e-8)
    return im.clamp(0, 1).permute(1, 2, 0).numpy()


def make_figure(probe, X_fig, neurons, thr, dev, path, set_name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g = math.isqrt(probe.P)
    xb = X_fig.to(dev)
    _, rb = forward(probe, xb, attn=True)
    _, rr = forward(probe, xb, neurons, True, attn=True)
    has_att = rb['attn'] is not None
    n = len(X_fig); cols = 5 if has_att else 3
    fig, ax = plt.subplots(n, cols, figsize=(2.6 * cols, 2.6 * n), squeeze=False)
    for i in range(n):
        ax[i, 0].imshow(denorm(X_fig[i], probe.vm)); ax[i, 0].set_title('image', fontsize=8)
        vmax = float(max(rb['patch_norms'][i].max(), rr['patch_norms'][i].max()))             # same colour scale in both panels
        ax[i, 1].imshow(rb['patch_norms'][i].view(g, g).cpu(), cmap='magma', vmin=0, vmax=vmax); ax[i, 1].set_title('patch norm (baseline), max %.0f' % rb['patch_norms'][i].max(), fontsize=8)
        ax[i, 2].imshow(rr['patch_norms'][i].view(g, g).cpu(), cmap='magma', vmin=0, vmax=vmax); ax[i, 2].set_title('patch norm (register %s), max %.0f' % (set_name, rr['patch_norms'][i].max()), fontsize=7)
        if has_att:
            ax[i, 3].imshow(rb['attn'][i].view(g, g).cpu(), cmap='viridis'); ax[i, 3].set_title('CLS attn (baseline)', fontsize=8)
            ax[i, 4].imshow(rr['attn'][i].view(g, g).cpu(), cmap='viridis')
            ax[i, 4].set_title('CLS attn (register) | mass on reg %.2f' % rr['attn_reg'][i].item(), fontsize=7)
        for c in range(cols):
            ax[i, c].axis('off')
    fig.suptitle('%s: baseline vs test-time register (thr=%.1f)' % (probe.vm.key, thr), fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


@torch.no_grad()
def attn_stats(probe, X, neurons, thr, bs, dev):
    """attention mass of the CLS query (last block): baseline -> on outlier patches; register -> on the register token / on residual outlier patches."""
    mb, mr, mres, mpos = [], [], [], []
    for s in range(0, len(X), bs):
        x = X[s:s + bs].to(dev)
        _, rb = forward(probe, x, attn=True)
        _, rr = forward(probe, x, neurons, True, attn=True)
        if rb['attn'] is None:
            return None
        ob = rb['patch_norms'] > thr
        m = (rb['attn'] * ob).sum(1)[ob.any(1)]
        mb += m.tolist()
        mr += rr['attn_reg'].tolist()
        mpos += (rr['attn'] * ob).sum(1)[ob.any(1)].tolist()          # same positions as the baseline outliers, now with register
        orr = rr['patch_norms'] > thr
        mres += (rr['attn'] * orr).sum(1).tolist()
    f = lambda v: float(np.mean(v)) if len(v) else None
    return dict(n_images=len(X), baseline_mass_on_outlier_patches=f(mb), n_images_with_outliers=len(mb),
                register_mass_on_baseline_outlier_positions=f(mpos), register_mass_on_register_token=f(mr), register_mass_on_residual_outlier_patches=f(mres))


# ----------------------------------------------------------------------------- one model
def screen_detect_layer(key, a):
    """Absolute block index whose output norms defined the outliers in the screening JSON (reg_screen.py with --detect-layer);
    JSONs without norm_by_layer (older runs) used the last block (-1)."""
    p = os.path.join(a.screen_dir, key + '.json')
    if a.smoke_test or not os.path.exists(p):
        return -1
    nb = json.load(open(p)).get('norm_by_layer')
    return int(nb['detect_layer']) if nb and 'detect_layer' in nb else -1


def run_model(key, a, data, dev, out_dir):
    t0 = time.time()
    pils, labels, dname, tr_pils, tr_lab = data
    vm = R.VM(key, a.smoke_test, dev)
    X = torch.stack([vm.tf(im) for im in pils])
    R.DETECT_LAYER = screen_detect_layer(key, a)                          # same block as the screening run that produced thr and the sets
    probe = R.Probe(vm, X[:1].to(dev))
    thr, sets, notes = load_sets(key, a.screen_dir, a, probe)
    sets, same = dedup(sets)
    conds = [('baseline', None, False), ('zero_token', None, True)] + [(n, R.as_dict(v, dev), True) for n, v in sets.items()]
    res = dict(model=key, status='ok', smoke_test=a.smoke_test, dataset=dname, n_eval=len(pils), eval_seed=a.eval_seed, thr=thr, detect_layer=int(probe.det), notes=notes, same_as=same,
               sets={n: dict(k=len(v), layers=sorted({int(l) for l, _ in v})) for n, v in sets.items()},
               limits='Imagenette: 10 classes (ceiling effect); thr and sets from the screening run; single seed; fp32')
    if a.attn_only:                                      # recompute only the attention statistics + figure, keep the rest of an existing JSON
        jp = os.path.join(out_dir, 'collateral_' + key + '.json')
        old = json.load(open(jp)) if os.path.exists(jp) else res
        first = next(iter(sets))
        old['attention'] = attn_stats(probe, X[:a.n_attn], R.as_dict(sets[first], dev), thr, a.bs, dev)
        _, rb = forward(probe, X[:a.n_attn].to(dev))
        has = (rb['patch_norms'] > thr).any(1).nonzero().flatten().tolist()
        pick = (has + list(range(a.n_attn)))[:4]
        try:
            make_figure(probe, X[pick], R.as_dict(sets[first], dev), thr, dev, os.path.join(out_dir, 'figures', key + '_attn.png'), first)
        except Exception as e:
            old['figure_error'] = repr(e)
        return old
    clip_like = vm.backend == 'openclip'
    if not clip_like and tr_pils is None:
        raise RuntimeError('k-NN evaluation (models without text tower) needs the Imagenette train split: do not use --imagenet-val for %s' % key)
    res['metric'] = 'zero-shot 1000-way' if clip_like else 'kNN(k=20) on CLS, train/test with the same condition'
    feats, ftr = {}, {}
    for name, nd, reg in conds:
        feats[name] = extract(probe, X, nd, reg, thr, a.bs, dev)
        if not clip_like:
            Xtr = torch.stack([vm.tf(im) for im in tr_pils]) if 'Xtr' not in ftr else ftr['Xtr']
            ftr['Xtr'] = Xtr
            ftr[name] = extract(probe, Xtr, nd, reg, thr, a.bs, dev)['emb']
        print('[%s] %-18s done (%.0fs)' % (key, name, time.time() - t0), flush=True)
    if clip_like:
        from open_clip.zero_shot_metadata import SIMPLE_IMAGENET_TEMPLATES, OPENAI_IMAGENET_TEMPLATES
        tpl = OPENAI_IMAGENET_TEMPLATES if a.templates == 'openai' else SIMPLE_IMAGENET_TEMPLATES
        Wt = text_classifier(vm, tpl, dev, a.smoke_test, feats['baseline']['emb'].shape[1])
        res['n_templates'] = len(tpl)
    correct, top5 = {}, {}
    for name in feats:
        e = feats[name]['emb']
        if clip_like:
            lg = e @ Wt
            correct[name] = (lg.argmax(1).numpy() == labels)
            top5[name] = np.array([labels[i] in lg[i].topk(5).indices.tolist() for i in range(len(labels))])
        else:
            inv = {v: i for i, v in enumerate(sorted(IMAGENETTE_IDX.values()))}      # ImageNet index -> Imagenette class 0..9
            lte = np.array([inv[int(v)] for v in labels])
            correct[name] = (knn_predict(ftr[name], tr_lab, e) == lte)
    rows = []
    for name in feats:
        f = feats[name]; c = correct[name]
        r = dict(condition=name, k=(len(sets[name]) if name in sets else 0), acc=float(c.mean()),
                 top5=float(top5[name].mean()) if name in top5 else None,
                 cos_to_baseline_mean=float((f['emb'] * feats['baseline']['emb']).sum(1).mean()),
                 cos_to_baseline_min=float((f['emb'] * feats['baseline']['emb']).sum(1).min()),
                 pct_images_with_outlier=float((f['n_out'] > 0).float().mean() * 100),
                 mean_max_patch_norm=float(f['max_norm'].mean()),
                 reg_token_norm=(None if torch.isnan(f['reg_norm']).all() else float(f['reg_norm'].mean())))
        if name != 'baseline':
            d = c.astype(float) - correct['baseline'].astype(float)
            r['d_acc'] = float(d.mean()); r['d_acc_ci95'] = list(boot_ci(d))
        rows.append(r)
    res['conditions'] = rows
    res['attention'] = attn_stats(probe, X[:a.n_attn], R.as_dict(next(iter(sets.values())), dev), thr, a.bs, dev) if sets else None
    if sets and not a.no_fig:
        # figure images: first images that have an outlier at baseline (else the first ones)
        has = (feats['baseline']['n_out'] > 0).nonzero().flatten().tolist()
        pick = (has + list(range(len(X))))[:4]
        first = next(iter(sets))
        try:
            make_figure(probe, X[pick], R.as_dict(sets[first], dev), thr, dev, os.path.join(out_dir, 'figures', key + '_attn.png'), first)
        except Exception as e:
            res['figure_error'] = repr(e)
    res['seconds'] = time.time() - t0
    return res


# ----------------------------------------------------------------------------- smoke checks (mechanics)
def smoke_checks(key, a, dev):
    """On random weights: (1) the extra token adds exactly one token and is removed again; (2) a planted neuron shifted onto the extra token
    makes THAT token's norm explode while the patch norms stay normal (the shift really lands on the extra token, for this layout)."""
    vm = R.VM(key, True, dev)
    pils = [__import__('PIL.Image', fromlist=['x']).fromarray(np.random.RandomState(i).randint(0, 255, (256, 256, 3), dtype=np.uint8)) for i in range(4)]
    X = torch.stack([vm.tf(p) for p in pils])
    probe = R.Probe(vm, X[:1].to(dev))
    l, n = probe.L // 2, 5
    lin = probe.parts[l][1]
    with torch.no_grad():
        lin.weight[:, n] *= 1000.0
    x = X.to(dev)
    o0, r0 = forward(probe, x)
    o1, r1 = forward(probe, x, register=True)
    o2, r2 = forward(probe, x, {l: torch.tensor([n], device=dev)}, True)
    assert o0.shape == o1.shape == o2.shape, (o0.shape, o1.shape, o2.shape)
    assert r1['reg_norm'] is not None and torch.isfinite(o2).all()
    assert r2['reg_norm'].mean() > 5 * r1['reg_norm'].mean(), 'shift did not land on the extra token: %.1f vs %.1f' % (r2['reg_norm'].mean(), r1['reg_norm'].mean())
    print('[smoke %s] extra token: out shape %s | reg token norm %.1f -> %.1f after planted shift | patch norm max %.1f -> %.1f' % (
        key, tuple(o2.shape), r1['reg_norm'].mean(), r2['reg_norm'].mean(), r1['patch_norms'].max(), r2['patch_norms'].max()))
    _, ra = forward(probe, x, attn=True)
    print('[smoke %s] CLS attention capture: %s' % (key, 'ok sum=%.2f' % (ra['attn'].sum(1).mean() + 0) if ra['attn'] is not None else 'not supported'))


# ----------------------------------------------------------------------------- summary
COLS = ['model', 'metric', 'condition', 'k', 'acc', 'd_acc', 'd_acc_ci95', 'top5', 'cos_to_baseline_mean', 'cos_to_baseline_min',
        'pct_images_with_outlier', 'mean_max_patch_norm', 'reg_token_norm']


def write_summary(results, out_dir, smoke):
    rows = []
    for r in results:
        if r.get('status') != 'ok':
            continue
        for c in r['conditions']:
            rows.append(dict(model=r['model'], metric=r['metric'].split(' ')[0], **{k: c.get(k) for k in COLS[2:]}))
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})

    def fmt(v):
        if v is None: return ''
        if isinstance(v, list): return '[%s]' % ', '.join('%+.3f' % x for x in v)
        return '%.3f' % v if isinstance(v, float) else str(v)
    lines = ['| ' + ' | '.join(COLS) + ' |', '|' + '---|' * len(COLS)] + ['| ' + ' | '.join(fmt(r.get(c)) for c in COLS) + ' |' for r in rows]
    txt = '\n'.join(lines)
    if smoke:
        txt = 'SMOKE TEST (random weights): the numbers below mean nothing.\n\n' + txt
    open(os.path.join(out_dir, 'summary.md'), 'w').write(txt + '\n')
    print('\n' + txt)


def to_py(o):
    if isinstance(o, dict): return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    return o


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default='openclip-B16,openclip-L14,siglip-B16,eva02clip-L14,dinov2-B14')
    p.add_argument('--screen-dir', default='reg_screen_out')
    p.add_argument('--out-dir', default='reg_collateral_out')
    p.add_argument('--data-root', default='/content/data')
    p.add_argument('--imagenet-val', default=None, help='folder of the real ImageNet val set (1000 wnid sub-folders); default: Imagenette val')
    p.add_argument('--n-eval', type=int, default=1000)
    p.add_argument('--eval-seed', type=int, default=0, help='seed of the evaluation (and k-NN train) image subset; 0 = the subset used in all earlier runs')
    p.add_argument('--n-train', type=int, default=1000, help='k-NN train images (DINOv2 / DeiT / MAE only)')
    p.add_argument('--n-attn', type=int, default=64)
    p.add_argument('--weights-n', type=int, default=200, help='size of the weights-only set (0 = skip)')
    p.add_argument('--templates', default='simple', choices=['simple', 'openai'], help='7 or 80 zero-shot prompt templates')
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-fig', action='store_true')
    p.add_argument('--attn-only', action='store_true', help='recompute only attention statistics + figure (updates the existing JSON)')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--smoke-test', action='store_true')
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.smoke_test:
        a.n_eval, a.n_train, a.n_attn, a.bs = 12, 24, 8, 4
        if a.out_dir == 'reg_collateral_out':
            a.out_dir = 'reg_collateral_out_smoke'
        if a.models == p.get_default('models'):
            a.models = 'openclip-B16,siglip-B16,eva02clip-B16,dinov2-S14'
    os.makedirs(os.path.join(a.out_dir, 'figures'), exist_ok=True)
    keys = [k.strip() for k in a.models.split(',') if k.strip()]
    bad = [k for k in keys if k not in R.MODELS]
    if bad:
        sys.exit('unknown model(s) %s; available: %s' % (bad, ', '.join(R.MODELS)))
    print('device', dev, '| models', keys)
    if not a.smoke_test:
        have = sorted(glob.glob(os.path.join(a.screen_dir, '*.json')))
        if not have:
            sys.exit('ERROR: no screening results in --screen-dir "%s" (is the folder uploaded/unzipped in THIS Colab session? check with !ls). '
                     'Run reg_screen.py first or upload reg_screen_out.' % a.screen_dir)
        print('screening results found:', ', '.join(os.path.basename(f)[:-5] for f in have))
    if a.smoke_test:
        for k in keys:
            smoke_checks(k, a, dev)
    data = load_eval(a)
    print('eval data:', data[2])
    for k in keys:
        jp = os.path.join(a.out_dir, 'collateral_' + k + '.json')
        if os.path.exists(jp) and not a.overwrite and not a.smoke_test and not a.attn_only:
            print('[%s] already done (%s): skipped, use --overwrite' % (k, jp)); continue
        try:
            res = run_model(k, a, data, dev, a.out_dir)
        except Exception as e:
            res = dict(model=k, status='error', error=repr(e), traceback=traceback.format_exc())
            print('[%s] ERROR %r' % (k, e))
        if res.get('status') != 'ok' and os.path.exists(jp):          # never overwrite a good result with an error
            jp = jp.replace('.json', '.error.json')
        json.dump(to_py(res), open(jp, 'w'), indent=1)
    results = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.out_dir, 'collateral_*.json'))) if not f.endswith('.error.json')]
    write_summary(results, a.out_dir, a.smoke_test)
    print('\nsaved in', a.out_dir)
    if a.smoke_test:
        if any(r.get('status') != 'ok' for r in results if r['model'] in keys):
            sys.exit('SMOKE TEST FAILED')
        print('SMOKE TEST PASSED (mechanics only)')


if __name__ == '__main__':
    main()
