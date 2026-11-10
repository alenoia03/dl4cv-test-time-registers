"""
Nucleo 3 - screening of "register neurons" across ViTs (progetto DL4CV, paper #23: Jiang et al., NeurIPS 2025).

For every model in the list, with NO manually set hyper-parameter, the script does:
  1. outlier detection on the log last-block patch norms: Otsu two-class split with a bimodality check (median ratio and
     Ashman's D); if that finds nothing, a second-mode "valley" rule (upper peak / valley count ratio >= --min-prom). Models
     without a separate high-norm group are reported as "no_outliers" (a result, not an error; check the PNG);
  2. layer analysis: norm of (future) outlier patches vs normal patches at the output of every block -> "saturation layer"
     (first block where the log-ratio reaches --sat-frac of its peak value). Neurons are searched in layers <= that layer;
     --scope all disables this restriction. The per-layer score profile is saved anyway;
  3. data-driven scores (Algorithm 1 of the paper: mean |activation| of each MLP neuron on outlier patches);
     k = smallest number of top-scoring neurons whose shift succeeds on >= --k-target (0.95) of --n-k-scan calibration images
     ("causal-k", capped at --k-max). The r-rules k = #{score >= r*max} (r = 0.5, 0.25) are computed as baselines: raw scores are not
     comparable across layers (neurons right after the outlier appears fire much harder), so r*max can keep too few neurons;
  4. causal test (paper Sec. 3.2): copy each selected neuron's max activation to ONE random patch, zero it on the other
     patches; success = shifted patch norm > thr and every other patch < thr. Held-out sets: causal-k, r-rules, data-driven top-10,
     weights-only top-10, random top-10 (same layers as data-driven top-10); plus a layer scan (top-5 neurons of ONE layer at a time);
  5. weights-only scores (norm / max entry / peakiness / alignment / fused of each neuron's decoder column): AUROC and
     recall against the data-driven top-10 and the data-driven rule set.
Calibration images (steps 1-3) and causal-test images (step 4) are disjoint (first --n-causal images are held out).

Output (in --out-dir): one JSON per model, <model>_scores.npz (data-driven and weight scores of all layers), one PNG per model
(figures/), summary.md and summary.csv.
Models already done are skipped on re-run (Colab sessions can drop); use --overwrite to redo them.

What "neuron activation" means here: the input of the MLP output projection (post-GELU hidden for CLIP/SigLIP/DINOv2/DeiT/MAE;
for EVA02 the hidden after its internal LayerNorm). --hook-at-mlp-norm hooks EVA02 before that LayerNorm instead (legacy, v1-v4 of this
script: it cannot shift outliers because the LayerNorm re-normalises every token). For DINOv2 the decoder columns are scaled by the
LayerScale gain. Flags in the JSON: "mlp_norm", "hook_at", "layerscale".

Usage (Colab, GPU):
  pip -q install open_clip_torch timm
  python reg_screen.py                              # all models in MODELS
  python reg_screen.py --models openclip-B16,dinov2-L14
  python reg_screen.py --list-models
  python reg_screen.py --smoke-test                 # random weights, tiny data, no download: checks that the code runs
Robustness check on another dataset (re-detects, re-selects, and also tests the sets found on Imagenette on the new images):
  python reg_screen.py --dataset pets --out-dir reg_screen_pets --transfer-from reg_screen_out
  python reg_compare.py reg_screen_out reg_screen_pets
A smoke test checks the MECHANICS only (hooks, shapes, file output). Its numbers mean nothing.
"""
import argparse, csv, gc, json, math, os, sys, time, traceback
import numpy as np
import torch
import torch.nn as nn

# key -> (backend, architecture name, pretrained tag, image size or None = model default)
MODELS = {
    'openclip-B16':  ('openclip', 'ViT-B-16',        'laion2b_s34b_b88k',      None),
    'openclip-L14':  ('openclip', 'ViT-L-14',        'laion2b_s32b_b82k',      None),
    'siglip-B16':    ('openclip', 'ViT-B-16-SigLIP', 'webli',                  None),
    'eva02clip-B16': ('openclip', 'EVA02-B-16',      'merged2b_s8b_b131k',     None),
    'eva02clip-L14': ('openclip', 'EVA02-L-14',      'merged2b_s4b_b131k',     None),
    'dinov2-S14':    ('timm', 'vit_small_patch14_dinov2.lvd142m', None, 224),
    'dinov2-B14':    ('timm', 'vit_base_patch14_dinov2.lvd142m',  None, 224),
    'dinov2-L14':    ('timm', 'vit_large_patch14_dinov2.lvd142m', None, 224),
    'deit-B16':      ('timm', 'deit_base_patch16_224.fb_in1k',    None, 224),
    'mae-B16':       ('timm', 'vit_base_patch16_224.mae',         None, 224),
}


# ----------------------------------------------------------------------------- model wrapper
class VM:
    """Vision model + preprocessing + list of transformer blocks + forward function."""

    def __init__(self, key, smoke, dev):
        backend, name, tag, img = MODELS[key]
        if IMG_SIZE is not None:
            if backend == 'timm':
                img = IMG_SIZE                                    # timm resamples the pretrained position embeddings to the new size
            else:
                print('[%s] --img-size is ignored for open_clip models (they keep their native size)' % key)
        self.key, self.backend, self.name, self.tag = key, backend, name, tag
        if backend == 'openclip':
            import open_clip
            m, _, tf = open_clip.create_model_and_transforms(name, pretrained=None if smoke else tag)
            v = m.visual
            self.blocks = list(v.trunk.blocks) if hasattr(v, 'trunk') else list(v.transformer.resblocks)
            self.fwd = m.encode_image
            self.tf = tf
        else:
            import timm
            m = timm.create_model(name, pretrained=not smoke, img_size=img)
            cfg = timm.data.resolve_data_config({'input_size': (3, img, img)}, model=m)
            self.tf = timm.data.create_transform(**cfg)
            self.blocks = list(m.blocks)
            self.fwd = m.forward_features
        self.model = m.eval().to(dev)
        for p in self.model.parameters():
            p.requires_grad_(False)


DETECT_LAYER = -1             # --detect-layer: block whose OUTPUT norms define the outliers (-1 = last block; the official DINOv2-L config uses -2)
IMG_SIZE = None               # --img-size: input resolution override (timm models only)
HOOK_AT_NORM = False          # --hook-at-mlp-norm: legacy behaviour for MLPs with an internal LayerNorm (EVA02); see mlp_parts


def has_mlp_norm(block):
    return isinstance(getattr(block.mlp, 'norm', None), nn.LayerNorm)


def mlp_parts(block):
    """(module whose INPUT is the neuron activation, output projection Linear, LayerNorm whose gain scales the decoder or None).
    Default: the input of the output projection (post-GELU hidden; for EVA02 the hidden AFTER its internal LayerNorm), because the
    MLP output is exactly linear in it: sum over neurons of activation x decoder column. A LayerNorm sitting between the hook and the
    projection re-normalises each token's hidden vector, which cancels shifts/zeroing of single neurons (see EVA02-L result);
    HOOK_AT_NORM=True hooks the input of that LayerNorm instead (kept only for comparison)."""
    mlp = block.mlp
    lin = [m for m in mlp.modules() if isinstance(m, nn.Linear)][-1]
    if HOOK_AT_NORM and has_mlp_norm(block):
        return mlp.norm, lin, mlp.norm
    return lin, lin, None


def layerscale_gain(block):
    for attr in ('ls_2', 'ls2'):
        ls = getattr(block, attr, None)
        g = getattr(ls, 'gamma', None) if ls is not None else None
        if g is not None:
            return g
    return None


def apply_shift(o2, idx, prefix, tgt):
    """Core of the causal intervention on a (B,T,N) tensor (modified in place and returned).
    For the neurons idx: value = signed max over ALL tokens (as in the official repo); zero on every patch token;
    value written on token tgt[b] (absolute token index, >= prefix)."""
    sub = o2[:, :, idx]
    pos, neg = sub.max(1).values, sub.min(1).values
    val = torch.where(pos.abs() >= neg.abs(), pos, neg)                     # (B,k)
    o2[:, prefix:, idx] = 0
    b = torch.arange(o2.shape[0], device=o2.device)[:, None]
    o2[b, tgt[:, None], idx[None, :]] = val
    return o2


class Probe:
    def __init__(self, vm, example):
        self.vm, self.blocks = vm, vm.blocks
        self.L = len(self.blocks)
        self.det = self.L + DETECT_LAYER if DETECT_LAYER < 0 else DETECT_LAYER     # block index of the detection layer
        assert 0 <= self.det < self.L, 'bad --detect-layer'
        parts = [mlp_parts(b) for b in self.blocks]
        self.hook_mods = [p[0] for p in parts]
        self.N = parts[0][1].in_features
        self.parts = parts
        shapes = []
        h = self.blocks[0].register_forward_hook(
            lambda m, i, o: shapes.append(tuple((o[0] if isinstance(o, tuple) else o).shape)))
        with torch.no_grad():
            vm.fwd(example[:1])
        h.remove()
        s = shapes[0]
        self.batch_first = s[0] == 1                                          # example has batch 1
        self.T = s[1] if self.batch_first else s[0]
        self.P = math.isqrt(self.T) ** 2
        self.prefix = self.T - self.P
        assert 0 <= self.prefix <= 8, 'unexpected token layout: T=%d' % self.T

    def btd(self, t):
        return t if self.batch_first else t.transpose(0, 1)

    @torch.no_grad()
    def run(self, x, shift=None, mask=None, norm_layers=None):
        """shift = (dict layer -> LongTensor of neurons, LongTensor target token index per image (absolute));
        mask = bool (B,P) outlier mask -> returns per-layer sum over images-with-outliers of the per-image mean |act| on outlier patches;
        norm_layers = 'all' | 'last' (= the detection layer, default the last block) -> returns patch norms (B,P) of block outputs."""
        out = {'norms': {}, 'acc': {}}
        hooks = []
        for l, b in enumerate(self.blocks):
            if norm_layers == 'all' or (norm_layers == 'last' and l == self.det):
                hooks.append(b.register_forward_hook(
                    lambda m, i, o, l=l: out['norms'].__setitem__(
                        l, self.btd(o[0] if isinstance(o, tuple) else o)[:, self.prefix:].norm(dim=-1).float())))
            hm = self.hook_mods[l]
            if shift is not None and l in shift[0]:
                def pre_shift(m, args, idx=shift[0][l]):
                    o2 = apply_shift(self.btd(args[0]).clone(), idx, self.prefix, shift[1])
                    o2 = o2 if self.batch_first else o2.transpose(0, 1)
                    return (o2,) + tuple(args[1:])
                hooks.append(hm.register_forward_pre_hook(pre_shift))
            if mask is not None:
                def pre_score(m, args, l=l):
                    full = self.btd(args[0]).float()                           # (B,T,N) signed activations, all tokens
                    a = full[:, self.prefix:].abs()                            # (B,P,N)
                    w = mask.float()
                    cnt = w.sum(1)
                    per = (a * w[..., None]).sum(1) / cnt.clamp_min(1)[:, None]
                    if getattr(self, 'sparsity_filter', False):                # authors' optional filter: neuron kept in an image if >= 50% of ALL tokens have activation < 0.5
                        per = per * ((full < 0.5).sum(1) >= 0.5 * full.shape[1]).float()
                    out['acc'][l] = per[cnt > 0].sum(0)
                hooks.append(hm.register_forward_pre_hook(pre_score))
        try:
            self.vm.fwd(x)
        finally:
            for h in hooks:
                h.remove()
        return out


# ----------------------------------------------------------------------------- data
class _HFImages:
    """minimal (image, label) view of a Hugging Face image dataset (needs the `datasets` package, preinstalled on Colab)."""
    def __init__(self, hf):
        self.hf = hf

    def __len__(self):
        return len(self.hf)

    def __getitem__(self, i):
        ex = self.hf[int(i)]
        img = ex['image'] if 'image' in ex else next(v for v in ex.values() if hasattr(v, 'convert'))
        return img, ex.get('label', 0)


def _hf_pets():
    from datasets import load_dataset
    return _HFImages(load_dataset('timm/oxford-iiit-pet', split='test'))


def load_pils(a):
    from PIL import Image
    if a.smoke_test:
        rs = np.random.RandomState(0)
        return [Image.fromarray(rs.randint(0, 255, (256, 256, 3), dtype=np.uint8)) for _ in range(a.n_images)]
    import torchvision.datasets as D
    if a.dataset == 'pets':
        import socket
        socket.setdefaulttimeout(30)                                     # the Oxford server often hangs from Colab: fail fast
        try:
            ds = D.OxfordIIITPet(a.data_root, split='test', download=True)
        except Exception as e:
            print('Oxford-IIIT Pet download failed (%s) -> Hugging Face mirror timm/oxford-iiit-pet' % e)
            socket.setdefaulttimeout(None)
            ds = _hf_pets()
        finally:
            socket.setdefaulttimeout(None)
    elif a.dataset == 'cifar100':                                        # 32 px images upscaled: a strong distribution shift, not natural images
        ds = D.CIFAR100(a.data_root, train=False, download=True)
    else:
        try:
            ds = D.Imagenette(a.data_root, split='val', size='320px', download=True)
        except Exception as e:
            print('Imagenette unavailable (%s) -> OxfordIIITPet test' % e)
            ds = D.OxfordIIITPet(a.data_root, split='test', download=True)
    idx = np.random.RandomState(a.data_seed).permutation(len(ds))[:a.n_images]   # data_seed=0: same images as all earlier runs
    return [ds[int(i)][0].convert('RGB') for i in idx]


# ----------------------------------------------------------------------------- 1. outlier threshold (two-class split of the log-norms)
def outlier_threshold(norms, min_frac=0.001, min_count=5, max_frac=0.2, ratio_min=1.5, d_min=4.0):
    """Otsu split of the sorted log patch norms into "bulk" and "high-norm" class, with the high class limited to
    [max(min_count, min_frac*n), max_frac*n] patches. Real models have intermediate norms between the two groups, so there is no
    empty gap between consecutive values: the split is chosen by between-class variance, not by the largest gap.
    has_outliers = (median norm high class / median norm bulk) >= ratio_min AND Ashman's D >= d_min, where
    D = sqrt(2)|mu1-mu0| / sqrt(var0+var1) on the log-norms (a unimodal sample gives D ~ 2.8; two well separated groups D >> 4).
    thr = geometric mean of the two values at the split. Limit (synthetic tests): needs ~>=0.5% outlier patches at ~5x norm,
    ~>=1-2% at ~3x; with rarer outliers use --thr."""
    lv = np.log(np.sort(np.asarray(norms, dtype=np.float64).ravel()))
    n = len(lv)
    nan = float('nan')
    n_above_min = max(min_count, int(math.ceil(min_frac * n)))
    cs = np.cumsum(lv)
    i = np.arange(n - 1)                                  # split after sorted index i: class 0 = lv[:i+1]
    n0, n1 = i + 1, n - (i + 1)
    m0, m1 = cs[:-1] / n0, (cs[-1] - cs[:-1]) / n1
    ok = (n1 >= n_above_min) & (n1 <= max_frac * n)
    if n < 2 or not ok.any():
        return dict(has_outliers=False, thr=nan, median_ratio=nan, ashman_d=nan, n_above=0, n=n)
    j = int(np.argmax(np.where(ok, n0 * n1 * (m1 - m0) ** 2, -np.inf)))       # Otsu criterion
    lo, hi = lv[:j + 1], lv[j + 1:]
    d = math.sqrt(2) * abs(hi.mean() - lo.mean()) / math.sqrt(lo.var() + hi.var() + 1e-12)
    ratio = float(np.exp(np.median(hi) - np.median(lo)))
    return dict(has_outliers=bool(ratio >= ratio_min and d >= d_min), thr=float(np.exp((lv[j] + lv[j + 1]) / 2)),
                median_ratio=ratio, ashman_d=float(d), n_above=int(n1[j]), n=n)


def valley_from_hist(c, e, min_prom=4.0, min_peak_frac=0.0003, min_mass_frac=0.001, max_frac=0.2, ratio_min=1.5):
    """Second-mode detector on a histogram of log patch norms. Finds the upper peak p (beyond the main mode m) with the highest
    prominence = count(p) / count(valley), valley = lowest smoothed bin between m and p; the high-norm group (bins after the valley)
    must hold between max(5, min_mass_frac*n) patches and max_frac*n, the peak must hold >= max(10, min_peak_frac*n) patches and sit
    >= ratio_min times above the main mode. has_outliers = prominence >= min_prom. thr = right edge of the valley bin.
    Catches small, clearly separate clusters sitting beyond a broad bulk, where the Otsu split can fail."""
    c = np.asarray(c, dtype=np.float64)
    n = c.sum()
    cs = np.convolve(c, [.25, .5, .25], mode='same')
    m = int(np.argmax(cs))
    best = None
    for p in range(m + 2, len(c)):
        v = m + int(np.argmin(cs[m:p + 1]))
        if v >= p:
            continue
        mass = c[v + 1:].sum()
        if cs[p] < max(10, min_peak_frac * n) or mass < max(5, min_mass_frac * n) or mass > max_frac * n:
            continue
        if math.exp(e[p] - e[m]) < ratio_min:
            continue
        prom = cs[p] / max(cs[v], 1.0)
        if best is None or prom > best['valley_prominence']:
            best = dict(valley_prominence=float(prom), thr=float(math.exp(e[v + 1])), mass_fraction=float(mass / n),
                        peak_norm=float(math.exp((e[p] + e[p + 1]) / 2)))
    if best is None:
        return dict(has_outliers=False, valley_prominence=float('nan'), thr=float('nan'), mass_fraction=float('nan'), peak_norm=float('nan'))
    best['has_outliers'] = bool(best['valley_prominence'] >= min_prom)
    return best


def detect_outliers(norms, ratio_min=1.5, d_min=4.0, min_prom=4.0):
    """Otsu two-class split first; if it finds no outliers, the valley (second-mode) rule. Returns the dict of outlier_threshold
    plus method ('otsu' | 'valley' | None) and the valley statistics."""
    g = outlier_threshold(norms, ratio_min=ratio_min, d_min=d_min)
    h, e = np.histogram(np.log(np.asarray(norms, dtype=np.float64).ravel()), bins=60)
    v = valley_from_hist(h, e, min_prom=min_prom)
    g['valley_prominence'], g['valley_thr'], g['valley_mass_fraction'] = v['valley_prominence'], v['thr'], v['mass_fraction']
    g['method'] = 'otsu' if g['has_outliers'] else None
    if not g['has_outliers'] and v['has_outliers']:
        g.update(has_outliers=True, thr=v['thr'], method='valley')
    return g


# ----------------------------------------------------------------------------- 2. layers
def layer_ratios(NL, mask):
    """NL (n,L,P) patch norms at every block output; mask (n,P) outlier patches. -> median(outlier)/median(normal) per layer."""
    if mask.sum() == 0 or (~mask).sum() == 0:
        return None
    return [float(np.median(NL[:, l][mask]) / max(np.median(NL[:, l][~mask]), 1e-12)) for l in range(NL.shape[1])]


def saturation_layers(ratios, sat_frac, L):
    if ratios is None:
        return L - 1, L - 1
    lr = np.log(np.maximum(ratios, 1e-12))
    pk = lr.max()                                          # peak, not last block: the ratio can fall later (normal tokens grow)
    if pk <= 0:
        return L - 1, L - 1
    first = lambda f: int(np.argmax(lr >= f * pk))
    return first(sat_frac), first(0.5)


# ----------------------------------------------------------------------------- 5. weight-only scores
@torch.no_grad()
def weight_scores(probe, layers):
    names = ['norm', 'max_entry', 'peakiness', 'align_top20']
    per = {n: [] for n in names}
    for l in layers:
        _, lin, ln = probe.parts[l]
        W = lin.weight.detach().float()                                      # (D,N); column n = decoder of neuron n
        if ln is not None:
            W = W * ln.weight.detach().float()[None, :]
        g = layerscale_gain(probe.blocks[l])
        if g is not None:
            W = W * g.detach().float()[:, None]
        nrm = W.norm(dim=0)
        mx = W.abs().max(0).values
        Wn = W / nrm.clamp_min(1e-12)
        top = nrm.topk(21).indices
        G = (Wn.T @ Wn[:, top]).abs()
        self_mask = torch.arange(W.shape[1], device=W.device)[:, None] == top[None, :]
        al = G.masked_fill(self_mask, 0).sum(1) / (21 - self_mask.sum(1))
        for n, s in zip(names, [nrm, mx, mx / nrm.clamp_min(1e-12), al]):
            per[n].append((s - s.mean()) / s.std().clamp_min(1e-12))        # z-score within layer -> poolable
    out = {n: torch.stack(v) for n, v in per.items()}
    out['fused'] = (out['norm'] + out['max_entry'] + out['peakiness']) / 3
    return out                                                                # name -> (len(layers), N)


def auroc(score, pos):
    r = score.argsort().argsort().float() + 1
    n1, n0 = pos.sum().item(), (~pos).sum().item()
    return float((r[pos].sum().item() - n1 * (n1 + 1) / 2) / (n1 * n0))


def topk_pairs(S, k, layer_ids=None):
    """S (Ls,N) -> list of (layer, neuron); layer_ids maps row -> real layer index."""
    N = S.shape[1]
    ids = layer_ids if layer_ids is not None else list(range(S.shape[0]))
    return [(int(ids[int(i) // N]), int(i) % N) for i in S.flatten().topk(k).indices]


def as_dict(pairs, dev):
    d = {}
    for l, n in pairs:
        d.setdefault(int(l), []).append(int(n))
    return {l: torch.tensor(v, device=dev) for l, v in d.items()}


# ----------------------------------------------------------------------------- 4. causal test
@torch.no_grad()
def causal_test(probe, imgs, pairs, thr, dev, seed, bs):
    g = torch.Generator().manual_seed(seed)
    neurons = as_dict(pairs, dev)
    ok, tn, on = 0, [], []
    for s in range(0, len(imgs), bs):
        x = imgs[s:s + bs].to(dev)
        tp = torch.randint(0, probe.P, (x.shape[0],), generator=g).to(dev)   # target patch (0-based among patches)
        norms = probe.run(x, shift=(neurons, tp + probe.prefix), norm_layers='last')['norms'][probe.det]
        t = norms.gather(1, tp[:, None])[:, 0]
        o = norms.scatter(1, tp[:, None], -1.0).max(1).values
        ok += int(((t > thr) & (o < thr)).sum().item())
        tn += t.tolist(); on += o.tolist()
    return dict(success=ok / len(imgs), target_norm=float(np.mean(tn)), max_other_norm=float(np.mean(on)))


# ----------------------------------------------------------------------------- transfer of sets found on another dataset
def transfer_eval(probe, ev, key, a, thr_new, has_new, dev):
    """Evaluate the neuron sets stored in <--transfer-from>/<key>.json (found on another dataset) on the held-out images of THIS dataset.
    Threshold: the one detected here if outliers were detected, otherwise the source threshold (flagged)."""
    p = os.path.join(a.transfer_from, key + '.json')
    if not os.path.exists(p):
        return dict(status='no_source_json')
    src = json.load(open(p))
    if src.get('status') != 'ok':
        return dict(status='source_status_%s' % src.get('status'))
    thr_src = float(src['norms']['thr'])
    use = thr_new if has_new else thr_src
    out = dict(status='ok', thr_used=float(use), source_thr=thr_src,
               thr_origin='this dataset' if has_new else 'source dataset (no outliers detected on this dataset)', sets={})
    for name, v in src['causal'].items():
        pairs = [(int(l), int(n)) for l, n in v['neurons']]
        out['sets'][name] = dict(k=len(pairs), source_success=v['success'], **causal_test(probe, ev, pairs, use, dev, a.seed, a.bs))
    print('[%s] transfer of the sets from %s (thr %.1f, %s): %s' % (key, a.transfer_from, use, out['thr_origin'],
          {n: round(v['success'], 2) for n, v in out['sets'].items()}))
    return out


# ----------------------------------------------------------------------------- one model
def screen_model(key, a, pils, dev, out_dir=None):
    t0 = time.time()
    vm = VM(key, a.smoke_test, dev)
    x_all = torch.stack([vm.tf(im) for im in pils])
    probe = Probe(vm, x_all[:1].to(dev))
    probe.sparsity_filter = bool(a.sparsity_filter)
    L, N, prefix, P = probe.L, probe.N, probe.prefix, probe.P
    ev, cal = x_all[:a.n_causal], x_all[a.n_causal:]
    res = dict(model=key, backend=vm.backend, arch=vm.name, pretrained=vm.tag, status='ok', smoke_test=a.smoke_test,
               args=vars(a),
               arch_info=dict(n_layers=L, n_neurons_per_layer=N, n_tokens=probe.T, n_prefix_tokens=prefix, n_patches=P,
                              input_size=list(x_all.shape[1:]), mlp_norm=has_mlp_norm(probe.blocks[0]),
                              hook_at='mlp_norm_input' if probe.parts[0][2] is not None else 'out_proj_input',
                              layerscale=layerscale_gain(probe.blocks[0]) is not None),
               n_calibration=len(cal), n_heldout=len(ev))
    print('[%s] %d layers x %d neurons, %d tokens (%d prefix), input %s' % (key, L, N, probe.T, prefix, tuple(x_all.shape[1:])))

    # ---- pass 1: patch norms at every block output (calibration images)
    NL = []
    for s in range(0, len(cal), a.bs):
        o = probe.run(cal[s:s + a.bs].to(dev), norm_layers='all')['norms']
        NL.append(torch.stack([o[l] for l in range(L)], 1).cpu())             # (B,L,P)
    NL = torch.cat(NL).numpy()
    last = NL[:, probe.det]                                                   # norms of the detection layer (default: last block)
    res['norm_by_layer'] = dict(p50=[float(v) for v in np.percentile(NL, 50, axis=(0, 2))], p99=[float(v) for v in np.percentile(NL, 99, axis=(0, 2))],
                                max=[float(v) for v in NL.max(axis=(0, 2))], detect_layer=int(probe.det))
    scan = []                                                                 # same detection rule on the output of EVERY block (diagnostic, no effect on the run)
    for l_ in range(L):
        g_ = detect_outliers(NL[:, l_], ratio_min=a.ratio_min, d_min=a.d_min, min_prom=a.min_prom)
        scan.append(dict(layer=l_, has_outliers=bool(g_['has_outliers']), method=g_['method'], thr=float(g_['thr']), median_ratio=float(g_['median_ratio']),
                         ashman_d=float(g_['ashman_d']), valley_prominence=float(g_['valley_prominence'])))
    res['detect_scan'] = scan
    print('[%s] detection rule on every block output: outliers at blocks %s (run uses block %d)' % (key, [e['layer'] for e in scan if e['has_outliers']], probe.det))
    pct = np.percentile(last, [50, 90, 99, 100])
    gap = detect_outliers(last, ratio_min=a.ratio_min, d_min=a.d_min, min_prom=a.min_prom)
    if a.smoke_test:                                                          # mechanics only: force some outliers
        gap.update(thr=float(np.quantile(last, 0.9)), has_outliers=True, smoke_forced=True)
    thr = a.thr if a.thr is not None else gap['thr']
    mask = last > thr
    hist, edges = np.histogram(np.log(last.ravel()), bins=60)
    res['norms'] = dict(percentiles_50_90_99_max=[float(v) for v in pct], thr_source='manual' if a.thr is not None else 'auto',
                        **{**gap, 'thr': float(thr), 'auto_thr': gap['thr']}, outlier_patch_fraction=float(mask.mean()),
                        images_with_outliers=float((mask.sum(1) > 0).mean()), mean_outliers_per_image=float(mask.sum(1).mean()),
                        hist_log_norm=[hist.tolist(), edges.tolist()])
    print('[%s] patch norm pct 50/90/99/max = %s | Otsu: median ratio %.2f, Ashman D %.1f | valley prominence %.1f -> thr %.1f, has_outliers=%s (%s), outlier patches %s'
          % (key, np.round(pct, 1), gap['median_ratio'], gap['ashman_d'], gap['valley_prominence'], thr, gap['has_outliers'], gap['method'],
             '%.2f%%' % (100 * mask.mean()) if gap['has_outliers'] or a.thr is not None else 'n/a'))
    res['norms']['max_over_median'] = float(pct[3] / pct[0])
    if not gap['has_outliers'] and a.thr is None and pct[3] / pct[0] >= 3:
        print('[%s] WARNING: no outliers detected automatically, but max/median patch norm = %.1f. Check figures/%s.png; '
              'if the histogram has a separate high-norm group, rerun with --thr <value> --overwrite' % (key, pct[3] / pct[0], key))
    has = a.thr is not None or gap['has_outliers']
    if a.transfer_from:
        res['transfer'] = transfer_eval(probe, ev, key, a, float(thr), has, dev)
    if a.scan_only:                                                           # diagnostic: only detection (+ detect_scan), no layers / scores / causal tests
        res['status'] = 'scan_only'
        res['detected_outliers_at_detect_layer'] = bool(has)
        res['seconds'] = time.time() - t0
        return res, None
    if not has and not a.force:
        res['status'] = 'no_outliers'
        res['seconds'] = time.time() - t0
        return res, None

    # ---- layers
    ratios = layer_ratios(NL, mask)
    sat, birth = saturation_layers(ratios, a.sat_frac, L)
    scope = L - 1 if a.scope == 'all' else sat
    res['layers'] = dict(outlier_over_normal_norm_ratio=ratios, half_jump_layer=birth, saturation_layer=sat, scope_layer=scope, scope=a.scope)

    # ---- pass 2: data-driven scores on all layers
    tot, used = torch.zeros(L, N, device=dev), 0
    for s in range(0, len(cal), a.bs):
        m = torch.from_numpy(mask[s:s + a.bs]).to(dev)
        acc = probe.run(cal[s:s + a.bs].to(dev), mask=m)['acc']
        for l in range(L):
            tot[l] += acc[l]
        used += int((m.sum(1) > 0).sum().item())
    assert used > 0, 'no calibration image has outlier patches'
    S = tot / used
    Sin = S[:scope + 1]
    smax = Sin.max().item()
    ranked = topk_pairs(Sin, min(max(a.k_max, 50), Sin.numel()))              # best-first list shared by every selection rule
    top10, top50 = ranked[:10], ranked[:50]
    # (a) baseline r-rules: k = #{score >= r*max}  (r = --r and 0.25)
    rule_k = {'%g' % r: max(1, min(int((Sin >= r * smax).sum().item()), a.k_max)) for r in (a.r, 0.25)}
    # (b) default "causal-k": smallest k for which some candidate set (global top-k by score, or top-k of ONE layer) shifts the outliers
    #     on >= --k-target of the calibration images; ties -> highest success, then the global set. (Raw scores are not comparable
    #     across layers, so a global top-k alone can be dominated by neurons that react to the outlier instead of creating it.)
    n_scan = min(a.n_k_scan, len(cal))
    grid = [k_ for k_ in (1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100) if k_ <= min(a.k_max, len(ranked))]
    layer_grid = (1,) if a.smoke_test else (1, 2, 3, 5, 7, 10)
    cand_layers = sorted({0, scope // 2, scope}) if a.smoke_test else list(range(scope + 1))
    scan, all_res, best, reached = {}, [], None, False
    for k_ in sorted(set(grid) | set(layer_grid)):
        cands = [('global', ranked[:k_])] if k_ in grid else []
        if k_ in layer_grid:
            cands += [('layer%d' % l, topk_pairs(S[l:l + 1], min(k_, N), [l])) for l in cand_layers]
        seen, here = set(), []
        for cname, pairs in cands:
            if tuple(sorted(pairs)) in seen:
                continue
            seen.add(tuple(sorted(pairs)))
            sc_ = causal_test(probe, cal[:n_scan], pairs, thr, dev, a.seed, a.bs)['success']
            scan['%s@%d' % (cname, k_)] = sc_
            here.append((sc_, -k_, cname, pairs))
        all_res += here
        ok_ = [r for r in here if r[0] >= a.k_target]
        if ok_:
            best, reached = max(ok_, key=lambda r: r[0]), True
            break
    if best is None:
        best = max(all_res, key=lambda r: (r[0], r[1]))                       # target never reached: best success, then smallest k
    sel, sel_source = best[3], best[2]
    k = len(sel)
    sel_layers = sorted({l for l, _ in sel})
    share = [sum(1 for l, _ in top50 if l == j) / len(top50) for j in range(L)]
    res['scores'] = dict(selection='causal_k: smallest k whose shift succeeds on >= k_target of %d calibration images' % n_scan,
                         selection_source=sel_source, k_target=a.k_target, k_target_reached=reached, k=k, k_scan=scan, rule_k=rule_k,
                         selected=[(l, n, float(S[l, n])) for l, n in sel], top10=[(l, n, float(S[l, n])) for l, n in top10],
                         selected_layers=sel_layers, peak_layer=sel[0][0],
                         per_layer_max_score_all_layers=[float(v) for v in S.max(1).values.cpu()],
                         max_score_beyond_scope_over_max_in_scope=(float(S[scope + 1:].max().item() / smax) if scope + 1 < L else None),
                         top50_layer_share=share, images_used=used)
    print('[%s] saturation layer %d/%d (half-jump %d), scope<=%d | causal-k = %d (%s)%s (calibration scan %s) | r-rule k %s | selected layers %s | top3 %s'
          % (key, sat, L - 1, birth, scope, k, sel_source, '' if reached else ' (target NOT reached)', {n_: round(v_, 2) for n_, v_ in scan.items()},
             rule_k, sel_layers, [(l, n, round(float(S[l, n]), 2)) for l, n in sel[:3]]))

    # ---- weights-only scores (same candidate pool: layers <= scope) and agreement with data-driven sets
    layer_ids = list(range(scope + 1))
    W = weight_scores(probe, layer_ids)
    pos10 = torch.zeros(len(layer_ids) * N, dtype=torch.bool, device=dev)
    posk = torch.zeros_like(pos10)
    for l, n in top10:
        pos10[l * N + n] = True
    for l, n in sel:
        posk[l * N + n] = True
    wres = {}
    for name, M in W.items():
        sc = M.flatten()
        rank = sc.argsort(descending=True).argsort().float()
        wres[name] = dict(auroc_top10=auroc(sc, pos10), auroc_rule=auroc(sc, posk) if posk.sum() < posk.numel() else None,
                          mean_pct_top10=float((rank[pos10] / sc.numel() * 100).mean()),
                          recall50_top10=float((rank[pos10] < 50).float().mean()), recall200_top10=float((rank[pos10] < 200).float().mean()))
    best = max(wres, key=lambda n: wres[n]['auroc_top10'])
    res['weights'] = dict(per_score=wres, best_by_auroc_top10=best, n_candidates=int(pos10.numel()))
    print('[%s] weights-only AUROC vs data-driven top-10: %s | best: %s' %
          (key, {n: round(v['auroc_top10'], 3) for n, v in wres.items()}, best))

    # ---- causal test on held-out images
    rng = np.random.RandomState(a.seed)
    sets = {'causal_k': sel}
    for r_, k_ in rule_k.items():
        sets['rule_r%s' % r_] = ranked[:k_]
    sets.update({'data_driven_top10': top10,
                 'weights_top10(%s)' % best: topk_pairs(W[best], min(10, W[best].numel()), layer_ids),
                 'random_top10(same layers as data_driven_top10)': [(l, int(rng.randint(N))) for l, _ in top10]})
    causal = {}
    for name, pairs in sets.items():
        causal[name] = dict(neurons=pairs, **causal_test(probe, ev, pairs, thr, dev, a.seed, a.bs))
        print('[%s] causal %-48s success %.2f | target norm %.1f | max other %.1f' %
              (key, name, causal[name]['success'], causal[name]['target_norm'], causal[name]['max_other_norm']))
    res['causal'] = causal
    # which layers' neurons are sufficient? top-5 neurons of ONE layer at a time (held-out images)
    n_ls = min(50, len(ev))
    res['layer_scan'] = {str(l): dict(neurons=pr, **causal_test(probe, ev[:n_ls], pr, thr, dev, a.seed, a.bs))
                         for l in range(scope + 1) for pr in [topk_pairs(S[l:l + 1], min(5, N), [l])]}
    print('[%s] layer scan (top-5 neurons of a single layer, success on %d held-out images): %s' %
          (key, n_ls, {l: round(v['success'], 2) for l, v in res['layer_scan'].items()}))
    if out_dir:
        np.savez_compressed(os.path.join(out_dir, key + '_scores.npz'), S=S.cpu().numpy(), layer_ratios=np.array(ratios if ratios is not None else []),
                            **{'weights_' + n: W[n].cpu().numpy() for n in W})
    res['seconds'] = time.time() - t0
    aux = dict(NL_last=last, ratios=ratios, S=S.cpu().numpy(), scope=scope, sat=sat, birth=birth, thr=thr)
    # smoke-only cross-checks of the hooks (cheap, first model only is enough but harmless on all)
    if a.smoke_test:
        res['smoke_checks'] = smoke_checks(probe, cal, mask, S, dev, a.bs)
    return res, aux


@torch.no_grad()
def smoke_checks(probe, cal, mask, S, dev, bs):
    """(1) score pass == brute-force per-image mean computed from captured activations; (2) shift hook output as expected."""
    x = cal[:min(bs, len(cal))].to(dev)
    m = torch.from_numpy(mask[:len(x)]).to(dev)
    cap = {}
    l0 = 0
    h = probe.hook_mods[l0].register_forward_pre_hook(lambda mod, args: cap.__setitem__('a', probe.btd(args[0]).clone()))
    probe.vm.fwd(x)
    h.remove()
    a = cap['a'][:, probe.prefix:].abs()
    per = torch.stack([a[b][m[b]].mean(0) for b in range(len(x)) if m[b].any()])
    if getattr(probe, 'sparsity_filter', False):                              # brute-force version of the authors' filter, per image
        keep = torch.stack([((cap['a'][b].float() < 0.5).sum(0) >= 0.5 * cap['a'].shape[1]).float() for b in range(len(x)) if m[b].any()])
        per = per * keep
    sc = probe.run(x, mask=m)['acc'][l0]
    ok_score = bool(torch.allclose(per.sum(0), sc, rtol=1e-3, atol=1e-5))
    idx = torch.tensor([0, 3, 5], device=dev)
    tgt = torch.full((len(x),), probe.prefix + 2, device=dev)
    o2 = apply_shift(cap['a'].clone(), idx, probe.prefix, tgt)
    ref = cap['a'][:, :, idx]
    pos, neg = ref.max(1).values, ref.min(1).values
    val = torch.where(pos.abs() >= neg.abs(), pos, neg)
    ok_shift = bool(torch.allclose(o2[:, probe.prefix + 2, :][:, idx], val)
                    and (o2[:, probe.prefix:, :][:, :, idx].abs().sum(1) - val.abs()).abs().max() < 1e-5
                    and torch.equal(o2[:, :probe.prefix], cap['a'][:, :probe.prefix])
                    and torch.equal(o2[:, :, 1], cap['a'][:, :, 1]))
    return dict(score_pass_matches_bruteforce=ok_score, shift_hook_as_expected=ok_shift)


# ----------------------------------------------------------------------------- figures / summary
def make_figure(res, aux, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    h, e = res['norms']['hist_log_norm']
    ax[0].stairs(h, e)
    ax[0].axvline(math.log(res['norms']['thr']), color='r', ls='--', label='thr = %.1f' % res['norms']['thr'])
    ax[0].set_xlabel('log patch norm (detection layer)'); ax[0].set_ylabel('patches'); ax[0].set_yscale('log'); ax[0].legend()
    ax[0].set_title('median ratio %.2f, Ashman D %.1f' % (res['norms']['median_ratio'], res['norms']['ashman_d']))
    if res.get('layers') and res['layers']['outlier_over_normal_norm_ratio'] is not None:
        r = res['layers']['outlier_over_normal_norm_ratio']
        ax[1].plot(range(len(r)), r, 'o-')
        ax[1].axvline(res['layers']['saturation_layer'], color='r', ls='--', label='saturation layer')
        ax[1].axvline(res['layers']['half_jump_layer'], color='gray', ls=':', label='half-jump layer')
        ax[1].set_yscale('log'); ax[1].set_xlabel('block'); ax[1].set_ylabel('median norm outlier / normal'); ax[1].legend()
    if res.get('scores'):
        p = res['scores']['per_layer_max_score_all_layers']
        ax[2].bar(range(len(p)), p)
        ax[2].axvline(res['layers']['scope_layer'] + 0.5, color='r', ls='--', label='search scope')
        ax[2].set_xlabel('block'); ax[2].set_ylabel('max data-driven score'); ax[2].legend()
        ax[2].set_title('k=%d, selected layers %s' % (res['scores']['k'], res['scores']['selected_layers']))
    fig.suptitle(res['model'] + (' [SMOKE TEST: random weights]' if res['smoke_test'] else ''))
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def summary_rows(results):
    rows = []
    for res in results:
        n = res.get('norms', {})
        r = dict(model=res['model'], status=res['status'], prefix_tokens=res.get('arch_info', {}).get('n_prefix_tokens'),
                 detect_method=n.get('method'), median_ratio=n.get('median_ratio'), ashman_d=n.get('ashman_d'), valley_prom=n.get('valley_prominence'), thr=n.get('thr'), outlier_patch_pct=100 * n['outlier_patch_fraction'] if n and res['status'] == 'ok' else None)
        if res['status'] == 'ok':
            c, w, s = res['causal'], res['weights'], res['scores']
            gk = lambda p: next((v['success'] for k, v in c.items() if k.startswith(p)), None)
            r.update(sat_layer=res['layers']['saturation_layer'], n_layers=res['arch_info']['n_layers'], k=s['k'], k_rule05=s['rule_k'].get('0.5'),
                     sel_layers=','.join(map(str, s['selected_layers'])), succ_causal_k=gk('causal_k'), succ_rule05=gk('rule_r0.5'),
                     succ_rule025=gk('rule_r0.25'), succ_top10=gk('data_driven_top10'),
                     succ_weights10=gk('weights_top10'), succ_random10=gk('random_top10'), best_weight_score=w['best_by_auroc_top10'],
                     auroc_top10=w['per_score'][w['best_by_auroc_top10']]['auroc_top10'])
        rows.append(r)
    return rows


COLS = ['model', 'status', 'prefix_tokens', 'detect_method', 'median_ratio', 'ashman_d', 'valley_prom', 'thr', 'outlier_patch_pct', 'sat_layer', 'n_layers', 'k', 'k_rule05', 'sel_layers',
        'succ_causal_k', 'succ_rule05', 'succ_rule025', 'succ_top10', 'succ_weights10', 'succ_random10', 'best_weight_score', 'auroc_top10']


def write_summary(results, out_dir, smoke):
    rows = summary_rows(results)
    with open(os.path.join(out_dir, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in COLS})
    fmt = lambda v: '' if v is None else ('%.2f' % v if isinstance(v, float) else str(v))
    lines = ['| ' + ' | '.join(COLS) + ' |', '|' + '---|' * len(COLS)]
    lines += ['| ' + ' | '.join(fmt(r.get(c)) for c in COLS) + ' |' for r in rows]
    txt = '\n'.join(lines)
    if smoke:
        txt = 'SMOKE TEST (random weights): the numbers below mean nothing.\n\n' + txt
    open(os.path.join(out_dir, 'summary.md'), 'w').write(txt + '\n')
    print('\n' + txt)


def to_py(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ----------------------------------------------------------------------------- synthetic self-test of the threshold rule (smoke test)
def selftest_gap():
    rs = np.random.RandomState(0)
    LN = lambda m, s, k: np.exp(rs.normal(np.log(m), s, k))
    for _ in range(5):
        # outliers (3%) broad and bridging the bulk, as in real models: no empty gap between the groups
        x = np.concatenate([LN(24, .13, 95700), LN(50, .3, 1000), LN(120, .3, 3300)])
        r = outlier_threshold(x)
        assert r['has_outliers'] and 40 < r['thr'] < 100 and 0.02 < r['n_above'] / r['n'] < 0.06, r
        x = np.concatenate([LN(25, .15, 97000), LN(140, .10, 3000)])                  # disjoint groups
        assert outlier_threshold(x)['has_outliers']
    n_fp = 0
    for k in range(10):
        for x in (LN(25, .1 + .1 * (k % 5), 100000), np.exp(3.2 + rs.gamma(4, .1, 100000)),
                  np.exp(rs.standard_t(3, 100000) * .15 + np.log(25)), np.concatenate([LN(25, .1, 90000), LN(32, .1, 10000)])):
            n_fp += outlier_threshold(x)['has_outliers']
    assert n_fp == 0, n_fp
    for _ in range(5):                                            # ~1% cluster far above a broad bulk with a heavy shoulder (Otsu misses these)
        x = np.concatenate([LN(45, .30, 77000), LN(60, .35, 1500), LN(210, .12, 1000)])
        g = detect_outliers(x)
        assert g['has_outliers'] and 80 < g['thr'] < 190, g
    n_fp = 0
    for k in range(10):
        for x in (LN(25, .1 + .1 * (k % 5), 100000), np.exp(3.2 + rs.gamma(4, .1, 100000)),
                  np.exp(rs.standard_t(3, 100000) * .15 + np.log(25)), np.exp(rs.standard_t(5, 100000) * .25 + np.log(25))):
            n_fp += detect_outliers(x)['has_outliers']
    assert n_fp == 0, n_fp
    print('selftest threshold rule: OK (bridging / disjoint / far-small-cluster mixtures detected; 80 unimodal, skewed, heavy-tail samples not flagged)')


def selftest_registry():
    import open_clip, timm
    pre = set(open_clip.list_pretrained())
    for key, (backend, name, tag, _) in MODELS.items():
        if backend == 'openclip':
            assert (name, tag) in pre, 'open_clip pretrained tag not found: %s / %s' % (name, tag)
        else:
            assert timm.list_pretrained(name), 'timm pretrained name not found: %s' % name
    print('selftest registry: every (model, pretrained tag) exists in the installed open_clip / timm')


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', default='all', help='comma-separated keys (see --list-models) or "all"')
    p.add_argument('--list-models', action='store_true')
    p.add_argument('--out-dir', default=None, help='default: reg_screen_out (reg_screen_smoke with --smoke-test)')
    p.add_argument('--n-images', type=int, default=500)
    p.add_argument('--n-causal', type=int, default=100)
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--scan-only', action='store_true', help='only run the detection (on --detect-layer) and the per-block detect_scan; skip neuron selection and causal tests (fast)')
    p.add_argument('--detect-layer', type=int, default=-1, help='block whose output norms define the outliers (negative = from the end; -1 = last block, default; the official DINOv2-L config uses -2)')
    p.add_argument('--img-size', type=int, default=None, help='input resolution for timm models (DINOv2, DeiT, MAE), e.g. 448 or 518; a multiple of the patch size (14 for DINOv2). '
                   'Default: 224. Slower and more memory (use a smaller --bs)')
    p.add_argument('--r', type=float, default=0.5, help='baseline rule k = #{score >= r*max} (the r=0.25 rule is reported too)')
    p.add_argument('--k-target', type=float, default=0.95, help='causal-k: success rate on calibration images that k must reach')
    p.add_argument('--n-k-scan', type=int, default=50, help='calibration images used to choose k')
    p.add_argument('--k-max', type=int, default=100)
    p.add_argument('--sat-frac', type=float, default=0.9)
    p.add_argument('--scope', choices=['sat', 'all'], default='sat', help='search neurons in layers <= saturation layer, or in all layers')
    p.add_argument('--ratio-min', type=float, default=1.5, help='min median-norm ratio between outlier and bulk class')
    p.add_argument('--d-min', type=float, default=4.0, help="min Ashman's D between the two classes (log-norms)")
    p.add_argument('--min-prom', type=float, default=4.0, help='valley rule: min (upper peak / valley) count ratio of the log-norm histogram')
    p.add_argument('--thr', type=float, default=None, help='manual outlier threshold (overrides the automatic rule)')
    p.add_argument('--force', action='store_true', help='continue even when the automatic rule finds no outliers')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--hook-at-mlp-norm', action='store_true', help='EVA02 only: hook the input of the MLP LayerNorm (legacy; the default hooks the input of the output projection)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data-seed', type=int, default=0, help='seed of the image subset (which images are drawn from the dataset); 0 = the subset used so far. --seed only affects target patches / random control')
    p.add_argument('--data-root', default='/content/data')
    p.add_argument('--dataset', choices=['imagenette', 'pets', 'cifar100'], default='imagenette',
                   help='image set used for detection / calibration / held-out test (default Imagenette val; pets = Oxford-IIIT Pet test)')
    p.add_argument('--transfer-from', default=None, metavar='DIR',
                   help='folder with the JSONs of a previous run (e.g. reg_screen_out): its neuron sets are also evaluated on the held-out images of THIS dataset')
    p.add_argument('--sparsity-filter', action='store_true', help="authors' optional filter in the neuron score (apply_sparsity_filter=True in their notebook): a neuron counts in an image only if >= 50%% of the tokens have activation < 0.5")
    p.add_argument('--smoke-test', action='store_true')
    a = p.parse_args()
    if a.list_models:
        for k, v in MODELS.items():
            print('%-15s %s' % (k, v[1:3]))
        return
    if a.smoke_test:
        a.n_images, a.n_causal, a.bs = 8, 3, 4
        selftest_gap(); selftest_registry()
    out_dir = a.out_dir or ('reg_screen_smoke' if a.smoke_test else 'reg_screen_out')
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    keys = list(MODELS) if a.models == 'all' else [k.strip() for k in a.models.split(',')]
    bad = [k for k in keys if k not in MODELS]
    if bad:
        sys.exit('unknown model key(s): %s (use --list-models)' % bad)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    global HOOK_AT_NORM, IMG_SIZE, DETECT_LAYER
    HOOK_AT_NORM = a.hook_at_mlp_norm
    IMG_SIZE = a.img_size
    DETECT_LAYER = a.detect_layer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev, '| models:', keys, '| out-dir:', out_dir)
    pils = load_pils(a)
    results = []
    for key in keys:
        path = os.path.join(out_dir, key + '.json')
        if os.path.exists(path) and not a.overwrite:
            old = json.load(open(path))
            if old.get('status') in ('ok', 'no_outliers', 'scan_only'):
                print('[%s] already done (%s) -> skipped' % (key, old['status']))
                results.append(old)
                continue
        print('\n=== %s ===' % key)
        try:
            res, aux = screen_model(key, a, pils, dev, out_dir)
            if res['status'] == 'ok' or (aux is None and res['status'] != 'scan_only'):
                try:
                    make_figure(res, aux, os.path.join(out_dir, 'figures', key + '.png'))
                except Exception as e:
                    print('[%s] figure failed: %s' % (key, e))
        except Exception:
            res = dict(model=key, status='error', smoke_test=a.smoke_test, traceback=traceback.format_exc())
            print('[%s] ERROR\n%s' % (key, res['traceback']))
        json.dump(res, open(path, 'w'), indent=1, default=to_py)                # saved right away (Colab can drop)
        results.append(res)
        gc.collect()
        if dev == 'cuda':
            torch.cuda.empty_cache()
    all_res = [json.load(open(os.path.join(out_dir, k + '.json'))) for k in MODELS if os.path.exists(os.path.join(out_dir, k + '.json'))]
    write_summary(all_res, out_dir, a.smoke_test)                           # every model present in out-dir, not only this run's
    errs = [r['model'] for r in results if r['status'] == 'error']
    if errs:
        print('\nmodels with errors (see the "traceback" field in their JSON):', errs)
    print('\nsaved in', out_dir)
    if a.smoke_test:
        bad = [r['model'] for r in results if (r['status'] != ('scan_only' if a.scan_only else 'ok')) or (not a.scan_only and not all(r.get('smoke_checks', {}).values()))]
        print('SMOKE TEST', 'FAILED for: %s' % bad if bad else 'PASSED (mechanics only)')
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
