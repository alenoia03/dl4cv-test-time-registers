"""
Experiments 2: how few data (and how many neurons) does register-neuron detection need?
Needs reg_weights_test.py (v1) in the same folder.  Run:  python reg_weights_exp2.py

E1  weight-only ranking: causal success vs k (top-k neurons by weights alone), and how many data-driven neurons they contain
E2  sample efficiency of Algorithm 1: calibration set of n images -> overlap with the reference set + causal success
E3  hybrid: weights as a pre-filter (top X% of all neurons), then Algorithm 1 on n images restricted to the candidates
E4  automatic k: causal success vs k for the data-driven ranking, and simple rules k = #{score >= r * max score}

Causal success = shifted patch norm > thr AND every other patch < thr (v1, paper Sec. 3.2). Success only measures that the
outliers can be moved; it does NOT measure collateral damage (that needs the extra register token + accuracy, a later step).
Calibration images and causal-test images are disjoint here (first --n-causal images are held out for the causal test).
"""
import argparse, json, random
import numpy as np
import torch
from reg_weights_test import (Probe, load_model, get_images, weight_scores, causal_test, as_dict, PAPER_HINTS)


@torch.no_grad()
def per_image_scores(probe, imgs, thr, dev, bs=32):
    L, N = probe.highest + 1, probe.blocks[0].mlp.c_fc.out_features
    P = torch.zeros(len(imgs), L, N)
    has = torch.zeros(len(imgs), dtype=torch.bool)
    for s in range(0, len(imgs), bs):
        x = imgs[s:s + bs].to(dev)
        acts, last = probe.run(x, log_acts=True)
        norms = last[:, 1:].norm(dim=-1)
        for b in range(x.shape[0]):
            loc = torch.where(norms[b] > thr)[0] + 1
            if len(loc) == 0:
                continue
            has[s + b] = True
            for l in range(L):
                P[s + b, l] = acts[l][b, loc].abs().mean(0).cpu()
    return P, has


def topk_pairs(S, k, allowed=None):
    flat = S.flatten().clone()
    if allowed is not None:
        flat[~allowed.flatten().to(flat.device)] = -float('inf')
    N = S.shape[1]
    return [(int(i) // N, int(i) % N) for i in flat.topk(k).indices]


def ms(v):
    return '%.2f±%.2f' % (np.mean(v), np.std(v))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='ViT-B-16')
    p.add_argument('--pretrained', default='laion2b_s34b_b88k')
    p.add_argument('--quick-gelu', action='store_true')
    p.add_argument('--highest-layer', type=int, default=5)
    p.add_argument('--thr', type=float, default=75.)
    p.add_argument('--n-images', type=int, default=500)
    p.add_argument('--n-causal', type=int, default=100)
    p.add_argument('--repeats', type=int, default=5, help='random calibration subsets per n (overlap metric)')
    p.add_argument('--causal-repeats', type=int, default=2, help='of those, how many also get a causal test')
    p.add_argument('--data-root', default='/content/data')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--out', default='reg_exp2_results.json')
    a = p.parse_args()
    if a.smoke_test:
        a.thr, a.n_images, a.n_causal, a.repeats, a.causal_repeats = 0., 40, 8, 2, 1
    random.seed(0); torch.manual_seed(0)
    rng = np.random.RandomState(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, preprocess = load_model(a, dev)
    probe = Probe(model, a.highest_layer)
    imgs = get_images(a, preprocess)
    L, N = a.highest_layer + 1, model.visual.transformer.resblocks[0].mlp.c_fc.out_features
    eval_imgs, calib_imgs = imgs[:a.n_causal], imgs[a.n_causal:]
    res = {}

    P, has = per_image_scores(probe, calib_imgs, a.thr, dev)
    pool = np.where(has.numpy())[0]
    print('calibration pool: %d images with outliers (of %d); causal-test images: %d' % (len(pool), len(calib_imgs), len(eval_imgs)))
    S_ref = P[pool].mean(0)
    ref10 = topk_pairs(S_ref, 10)
    ref_set = set(ref10)
    print('reference top-10 (layer, neuron):', ref10)
    print('paper-figure neurons in reference top-10: %d/6' % len(PAPER_HINTS & ref_set))

    def success(pairs):
        return causal_test(probe, eval_imgs, as_dict(pairs, dev), a.thr, dev)[0]

    W = weight_scores(probe, dev)
    W['fused'] = (W['norm'] + W['max_entry'] + W['peakiness']) / 3

    # ---------------- E4: data-driven ranking, success vs k + automatic rules
    print('\n=== E4  data-driven ranking: causal success vs k ===')
    ks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]
    res['E4'] = {}
    for k in ks:
        s = success(topk_pairs(S_ref, k))
        res['E4'][k] = s
        print('k=%-3d success %.2f' % (k, s))
    smax = S_ref.max().item()
    print('automatic rules  k = #{neurons with score >= r * max score}')
    res['E4_rules'] = {}
    for r in [0.5, 0.25, 0.1, 0.05]:
        k = int((S_ref >= r * smax).sum().item())
        k = max(1, min(k, 500))
        s = success(topk_pairs(S_ref, k))
        res['E4_rules'][r] = (k, s)
        print('r=%.2f -> k=%-4d success %.2f' % (r, k, s))

    # ---------------- E1: weight-only top-k
    print('\n=== E1  weight-only top-k (no data at all) ===')
    print('%-10s %-5s %8s %22s' % ('score', 'k', 'success', 'ref top-10 contained'))
    res['E1'] = {}
    for name in ['max_entry', 'peakiness', 'norm', 'fused']:
        for k in [10, 25, 50, 100, 200, 500]:
            pairs = topk_pairs(W[name], k)
            s, cov = success(pairs), len(ref_set & set(pairs)) / 10
            res['E1']['%s@%d' % (name, k)] = (s, cov)
            print('%-10s %-5d %8.2f %22.1f' % (name, k, s, cov))

    # ---------------- E2: sample efficiency of Algorithm 1
    print('\n=== E2  Algorithm 1 with n calibration images (%d random subsets each) ===' % a.repeats)
    print('%-5s %14s %12s %12s' % ('n', 'overlap@10', 'paper6@10', 'success'))
    res['E2'] = {}
    for n in [1, 2, 5, 10, 20, 50, 100, 200]:
        if n > len(pool):
            continue
        ov, p6, su = [], [], []
        for r in range(a.repeats):
            sel = rng.choice(pool, size=n, replace=False)
            pairs = topk_pairs(P[sel].mean(0), 10)
            ov.append(len(ref_set & set(pairs)) / 10); p6.append(len(PAPER_HINTS & set(pairs)))
            if r < a.causal_repeats:
                su.append(success(pairs))
        res['E2'][n] = dict(overlap=ov, paper6=p6, success=su)
        print('%-5d %14s %12s %12s' % (n, ms(ov), ms(p6), ms(su)))

    # ---------------- E3: hybrid (weights pre-filter + few images)
    print('\n=== E3  hybrid: weight pre-filter (fused score) + Algorithm 1 on n images ===')
    fused = W['fused'].flatten()
    order = fused.argsort(descending=True)
    res['E3'] = {}
    print('%-8s %9s %10s | %s' % ('top X%', 'coverage', '#cands', 'n=1 / 2 / 5 / 10 :  overlap@10 (success)'))
    for X in [1, 2, 5, 10, 100]:
        m = max(1, int(round(L * N * X / 100)))
        allowed = torch.zeros(L * N, dtype=torch.bool)
        allowed[order[:m].cpu()] = True
        allowed = allowed.view(L, N)
        cover = np.mean([bool(allowed[l, n]) for l, n in ref10])
        row = []
        for n in [1, 2, 5, 10]:
            ov, su = [], []
            for r in range(a.repeats):
                sel = rng.choice(pool, size=min(n, len(pool)), replace=False)
                pairs = topk_pairs(P[sel].mean(0), 10, allowed)
                ov.append(len(ref_set & set(pairs)) / 10)
                if r < a.causal_repeats:
                    su.append(success(pairs))
            res['E3']['%d%%@n%d' % (X, n)] = dict(overlap=ov, success=su)
            row.append('%.2f (%.2f)' % (np.mean(ov), np.mean(su)))
        print('%-8s %9.2f %10d | %s' % ('%d%%' % X + (' (=no filter)' if X == 100 else ''), cover, m, '  '.join(row)))

    json.dump(dict(args=vars(a), reference_top10=ref10, results=res), open(a.out, 'w'), indent=1, default=str)
    print('\nsaved', a.out)


if __name__ == '__main__':
    main()
