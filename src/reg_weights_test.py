"""
Gate test for the project "register neurons: automatic / data-free detection".

Question: can the register neurons that Jiang et al. (NeurIPS 2025) find with data (Algorithm 1) be
predicted from the model WEIGHTS ALONE?

  1. Data-driven detection (Algorithm 1, as in the official repo): average |activation| of every MLP neuron on the
     outlier patches (patches whose last-layer norm > thr), over a set of natural images; top-k over layers <= highest.
  2. Weight-only scores for every (layer, neuron): norm / max entry / peakiness / alignment of the decoder column
     (the column of mlp.c_proj.weight that the neuron writes into the residual stream).
  3. Agreement: AUROC / percentile rank / recall of the data-driven set under each weight-only ranking.
  4. Causal test (paper Sec. 3.2): copy each neuron's max activation to ONE random patch and zero it elsewhere.
     Do the high norms follow? Compared for: data-driven set, weight-only set, random set (same layers).

Usage (Colab, GPU):
  pip -q install open_clip_torch
  python reg_weights_test.py                       # ViT-B-16 laion2b_s34b_b88k, 500 Imagenette images
  python reg_weights_test.py --smoke-test          # no weights/dataset: only checks that the code runs
"""
import argparse, json, random
import numpy as np
import torch
import open_clip

# neurons visible in the paper's figures (0-based layers, OpenCLIP ViT-B/16): Fig. 19 and Fig. 25
PAPER_HINTS = {(5, 599), (5, 1869), (5, 1419), (5, 846), (4, 1468), (3, 1074)}


# ----------------------------------------------------------------------------- model / data
def load_model(a, dev):
    model, _, preprocess = open_clip.create_model_and_transforms(
        a.model, pretrained=None if a.smoke_test else a.pretrained, force_quick_gelu=a.quick_gelu)
    return model.eval().to(dev), preprocess


def get_images(a, preprocess):
    """Return a tensor (N,3,224,224) of preprocessed natural images."""
    if a.smoke_test:
        return torch.randn(a.n_images, 3, 224, 224)
    import torchvision.datasets as D
    try:
        ds = D.Imagenette(a.data_root, split='val', size='320px', download=True, transform=preprocess)
    except Exception as e:  # older torchvision / download problem
        print('Imagenette unavailable (%s) -> falling back to OxfordIIITPet test' % e)
        ds = D.OxfordIIITPet(a.data_root, split='test', download=True, transform=preprocess)
    idx = np.random.RandomState(0).permutation(len(ds))[:a.n_images]
    return torch.stack([ds[int(i)][0] for i in idx])


class Probe:
    """Hooks on one open_clip ViT: neuron activations (post-GELU) of layers <= highest, and last-block output."""

    def __init__(self, model, highest):
        self.model, self.blocks = model, model.visual.transformer.resblocks
        gs = model.visual.grid_size
        self.T = gs[0] * gs[1] + 1  # CLS + patches
        self.highest = highest

    def btd(self, t):  # open_clip versions differ: (B,T,D) or (T,B,D)
        return t if t.shape[1] == self.T else t.transpose(0, 1)

    def undo(self, t, like):
        return t if like.shape[1] == self.T else t.transpose(0, 1)

    @torch.no_grad()
    def run(self, x, shift=None, log_acts=False):
        """shift = (dict layer->LongTensor of neurons, LongTensor target patch index per image in 1..T-1)."""
        acts, out, hooks = {}, {}, []
        if log_acts:
            for l in range(self.highest + 1):
                hooks.append(self.blocks[l].mlp.gelu.register_forward_hook(
                    lambda m, i, o, l=l: acts.__setitem__(l, self.btd(o).detach())))
        if shift is not None:
            neurons, target = shift
            for l, idx in neurons.items():
                def hook(m, i, o, idx=idx):
                    o2 = self.btd(o).clone()
                    sub = o2[:, :, idx]                                   # (B,T,k)
                    pos, neg = sub.max(1).values, sub.min(1).values       # sign_max over all tokens, as in the repo
                    val = torch.where(pos.abs() >= neg.abs(), pos, neg)   # (B,k)
                    o2[:, 1:, idx] = 0
                    for b in range(o2.shape[0]):
                        o2[b, target[b], idx] = val[b]
                    return self.undo(o2, o)
                hooks.append(self.blocks[l].mlp.gelu.register_forward_hook(hook))
        hooks.append(self.blocks[-1].register_forward_hook(lambda m, i, o: out.__setitem__('last', self.btd(o).detach())))
        self.model.encode_image(x)
        for h in hooks:
            h.remove()
        return acts, out['last']


# ----------------------------------------------------------------------------- 1. data-driven (Algorithm 1)
@torch.no_grad()
def data_driven_scores(probe, imgs, thr, dev, bs=32):
    L, N = probe.highest + 1, probe.blocks[0].mlp.c_fc.out_features
    total, used, n_out = torch.zeros(L, N, device=dev), 0, []
    for s in range(0, len(imgs), bs):
        x = imgs[s:s + bs].to(dev)
        acts, last = probe.run(x, log_acts=True)
        norms = last[:, 1:].norm(dim=-1)                                  # (B, P) patch norms, CLS excluded
        for b in range(x.shape[0]):
            loc = torch.where(norms[b] > thr)[0] + 1                      # token index of outlier patches
            n_out.append(len(loc))
            if len(loc) == 0:
                continue
            for l in range(L):
                total[l] += acts[l][b, loc].abs().mean(0)
            used += 1
    assert used > 0, 'no image had outlier patches: lower --thr (check the norm percentiles printed above)'
    print('images with >=1 outlier patch: %d/%d | mean #outlier patches/image: %.2f' % (used, len(imgs), np.mean(n_out)))
    return total / used


# ----------------------------------------------------------------------------- 2. weight-only scores
@torch.no_grad()
def weight_scores(probe, dev):
    names = ['norm', 'max_entry', 'peakiness', 'align_top20']
    per = {n: [] for n in names}
    for l in range(probe.highest + 1):
        W = probe.blocks[l].mlp.c_proj.weight.detach().float().to(dev)    # (D, N): column n = decoder of neuron n
        nrm = W.norm(dim=0)
        mx = W.abs().max(0).values
        Wn = W / nrm.clamp_min(1e-8)
        top = nrm.topk(21).indices
        G = (Wn.T @ Wn[:, top]).abs()                                     # (N,21)
        self_mask = torch.arange(W.shape[1], device=dev)[:, None] == top[None, :]
        al = G.masked_fill(self_mask, 0).sum(1) / (21 - self_mask.sum(1))
        for n, s in zip(names, [nrm, mx, mx / nrm.clamp_min(1e-8), al]):
            per[n].append((s - s.mean()) / s.std().clamp_min(1e-8))       # z-score within layer -> poolable
    return {n: torch.stack(v) for n, v in per.items()}                    # name -> (L,N)


def auroc(score, pos):
    r = score.argsort().argsort().float() + 1
    n1, n0 = pos.sum().item(), (~pos).sum().item()
    return ((r[pos].sum().item() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ----------------------------------------------------------------------------- 4. causal shift test
@torch.no_grad()
def causal_test(probe, imgs, neurons, thr, dev, seed=0, bs=32):
    g = torch.Generator().manual_seed(seed)
    ok, tgt_n, oth_n = 0, [], []
    for s in range(0, len(imgs), bs):
        x = imgs[s:s + bs].to(dev)
        target = torch.randint(1, probe.T, (x.shape[0],), generator=g).to(dev)
        _, last = probe.run(x, shift=(neurons, target))
        norms = last.norm(dim=-1)
        for b in range(x.shape[0]):
            t = norms[b, target[b]].item()
            o = torch.cat([norms[b, 1:target[b]], norms[b, target[b] + 1:]]).max().item()
            ok += int(t > thr and o < thr); tgt_n.append(t); oth_n.append(o)
    return ok / len(imgs), float(np.mean(tgt_n)), float(np.mean(oth_n))


def as_dict(pairs, dev):
    d = {}
    for l, n in pairs:
        d.setdefault(int(l), []).append(int(n))
    return {l: torch.tensor(v, device=dev) for l, v in d.items()}


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='ViT-B-16')
    p.add_argument('--pretrained', default='laion2b_s34b_b88k')
    p.add_argument('--quick-gelu', action='store_true', help='the official repo forces QuickGELU; default here: native')
    p.add_argument('--highest-layer', type=int, default=5)
    p.add_argument('--top-k', type=int, default=10)
    p.add_argument('--thr', type=float, default=75., help='outlier norm threshold (paper: 75; repo config: 30)')
    p.add_argument('--n-images', type=int, default=500)
    p.add_argument('--n-causal', type=int, default=100)
    p.add_argument('--data-root', default='/content/data')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--out', default='reg_weights_results.json')
    a = p.parse_args()
    if a.smoke_test:
        a.thr, a.n_images, a.n_causal = 0., 8, 8
    random.seed(0); torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, preprocess = load_model(a, dev)
    probe = Probe(model, a.highest_layer)
    imgs = get_images(a, preprocess)
    L, N = a.highest_layer + 1, model.visual.transformer.resblocks[0].mlp.c_fc.out_features

    # sanity: distribution of last-layer patch norms (is the threshold sensible?)
    _, last = probe.run(imgs[:16].to(dev))
    pn = last[:, 1:].norm(dim=-1).flatten().cpu().numpy()
    print('last-layer patch norm percentiles 50/90/99/max: %s | thr=%g' %
          (np.round(np.percentile(pn, [50, 90, 99, 100]), 1), a.thr))

    # 1. data-driven
    S = data_driven_scores(probe, imgs, a.thr, dev)
    flat = S.flatten()
    order = flat.argsort(descending=True)
    top = [(int(i) // N, int(i) % N) for i in order[:a.top_k]]
    top50 = {(int(i) // N, int(i) % N) for i in order[:50]}
    print('\nData-driven top-%d (layer, neuron, score): %s' % (a.top_k, [(l, n, round(S[l, n].item(), 2)) for l, n in top]))
    print('Paper-figure neurons found in data-driven top-50: %d/%d  (%s)' %
          (len(PAPER_HINTS & top50), len(PAPER_HINTS), sorted(PAPER_HINTS & top50)))

    # 2-3. weight-only scores and agreement
    W = weight_scores(probe, dev)
    pos = torch.zeros(L * N, dtype=torch.bool, device=dev)
    for l, n in top:
        pos[l * N + n] = True
    results = {}
    print('\nAgreement of weight-only rankings with the data-driven top-%d (chance: AUROC 0.5, mean pct 50%%)' % a.top_k)
    print('%-12s %7s %9s %10s %10s' % ('score', 'AUROC', 'mean pct', 'recall@50', 'recall@200'))
    for name, M in W.items():
        sc = M.flatten()
        rank = sc.argsort(descending=True).argsort().float()             # 0 = highest score
        pct = (rank[pos] / (L * N) * 100).mean().item()
        rec = lambda k: (rank[pos] < k).float().mean().item()
        results[name] = dict(auroc=auroc(sc, pos), mean_pct=pct, recall50=rec(50), recall200=rec(200))
        print('%-12s %7.3f %8.1f%% %10.2f %10.2f' % (name, results[name]['auroc'], pct, rec(50), rec(200)))
    best = max(results, key=lambda k: results[k]['auroc'])
    print('best weight-only score by AUROC:', best)

    # 4. causal test
    wset = [(int(i) // N, int(i) % N) for i in W[best].flatten().argsort(descending=True)[:a.top_k]]
    rng = np.random.RandomState(0)
    rset = [(l, int(rng.randint(N))) for l, _ in top]
    sets = {'data-driven': top, 'weight-only(%s)' % best: wset, 'random(same layers)': rset}
    ci = imgs[:a.n_causal]
    print('\nCausal shift test on %d images (success = shifted patch norm > thr AND all other patches < thr)' % len(ci))
    print('%-28s %9s %12s %14s' % ('neuron set', 'success', 'target norm', 'max other norm'))
    causal = {}
    for k, s in sets.items():
        succ, t, o = causal_test(probe, ci, as_dict(s, dev), a.thr, dev)
        causal[k] = dict(success=succ, target_norm=t, max_other_norm=o, neurons=s)
        print('%-28s %9.2f %12.1f %14.1f' % (k, succ, t, o))
    json.dump(dict(args=vars(a), data_driven_top=top, weight_agreement=results, causal=causal), open(a.out, 'w'), indent=1)
    print('\nsaved', a.out)


if __name__ == '__main__':
    main()
