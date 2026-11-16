"""reg_ksweep.py - run reg_screen.py with an outlier threshold  mean + K*std  (K = --sigma-k, any float) instead of the fixed 3 std of --a4-thr.

reg_screen.py itself is NOT modified: this wrapper reads reg_screen.py (same folder), replaces the two places where the A.4 rule is hard-coded
(threshold = mean + 3 std; the label stored in the JSON) and runs its main(). K=3 reproduces --a4-thr exactly.
It stops BEFORE any computation if the expected code is not found exactly once (i.e. reg_screen.py has changed).

Everything else is identical to reg_screen.py (same arguments, same images, same causal-k selection). --a4-thr is added automatically;
do not pass --thr. In the JSON, norms.thr_source is 'sigma<K>' (e.g. 'sigma2'), so the run folder can be checked against K.

Usage (Colab, same folder as reg_screen.py):
  python reg_ksweep.py --sigma-k 2 --models openclip-B16 --detect-layer -6 --out-dir reg_ks2_ob16 --transfer-from reg_blk_ob16_seed0
Note: the log line '[model] A.4 threshold (mean + 3 std) ...' is printed by reg_screen.py with a fixed text; the value printed IS mean + K std.
If no calibration patch exceeds the threshold (large K) the model ends with status 'error' ('no calibration image has outliers'): that is a result.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, 'reg_screen.py')

# (old, new): each `old` must appear exactly once in reg_screen.py
PATCHES = [
    ("thr_man = float(last.mean() + 3 * last.std())",
     "thr_man = float(last.mean() + SIGMA_K * last.std())"),
    ("('a4' if a.a4_thr else 'manual')",
     "(('sigma%g' % SIGMA_K) if a.a4_thr else 'manual')"),
]


def pop_sigma(argv):
    """removes --sigma-k K / --sigma-k=K from argv; returns K (float) or exits."""
    k = None
    out, i = [], 0
    while i < len(argv):
        t = argv[i]
        if t == '--sigma-k':
            if i + 1 >= len(argv):
                sys.exit('--sigma-k needs a value')
            k, i = float(argv[i + 1]), i + 2
            continue
        if t.startswith('--sigma-k='):
            k = float(t.split('=', 1)[1]); i += 1
            continue
        out.append(t); i += 1
    if k is None:
        sys.exit('missing --sigma-k K (e.g. --sigma-k 2)')
    if not k > 0:
        sys.exit('--sigma-k must be > 0')
    return k, out


def build_source(src):
    for old, _ in PATCHES:
        n = src.count(old)
        if n != 1:
            sys.exit('reg_ksweep: expected exactly 1 occurrence of %r in reg_screen.py, found %d -> reg_screen.py changed, update PATCHES' % (old, n))
    for old, new in PATCHES:
        src = src.replace(old, new)
    return src


def main():
    k, rest = pop_sigma(sys.argv[1:])
    if '--thr' in rest or any(t.startswith('--thr=') for t in rest):
        sys.exit('--thr cannot be combined with --sigma-k')
    if '--a4-thr' not in rest:
        rest.append('--a4-thr')
    src = build_source(open(PATH).read())
    ns = {'__name__': 'reg_screen_ksweep', '__file__': PATH, 'SIGMA_K': k}
    exec(compile(src, PATH, 'exec'), ns)
    sys.argv = [sys.argv[0]] + rest
    print('reg_ksweep: threshold = mean + %g * std of the patch norms at the detection block' % k)
    ns['main']()


if __name__ == '__main__':
    main()
