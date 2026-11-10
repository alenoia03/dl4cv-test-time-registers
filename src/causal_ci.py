"""Wilson 95% intervals for the held-out causal success rates stored in the screening JSONs (n = n_heldout images, one Bernoulli per image).
Usage: python causal_ci.py DIR [DIR ...] [--out causal_ci.md]. Sets: causal_k, rule_r0.25, data_driven_top10, random control, and the
causal_k set of the source run evaluated here (JSON field transfer, present when --transfer-from was used)."""
import json, os, sys, math
args = [a for a in sys.argv[1:] if not a.startswith('--')]
out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'causal_ci.md'
args = [a for a in args if a != out]
def wilson(p, n, z=1.96):
    k = round(p * n)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
fmt = lambda p, n: '%.2f [%.2f, %.2f]' % ((p,) + wilson(p, n))
L = ['# Successo causale held-out con intervalli di Wilson al 95%', '',
     'Ogni cella: successo [IC95 Wilson]. n = immagini held-out della run (di solito 100); una sola estrazione di immagini per run, quindi gli IC misurano solo il rumore del campione di test, non la variabilita della selezione dei neuroni.', '',
     '| run | modello | n | k | causal_k | rule r=0.25 | data-driven top-10 | random (stessi layer) | set della run sorgente valutato qui |', '|---|---|---|---|---|---|---|---|---|']
for d in args:
    run = os.path.basename(d.rstrip('/'))
    for f in sorted(os.listdir(d)):
        if not f.endswith('.json'): continue
        j = json.load(open(os.path.join(d, f)))
        if j.get('status') != 'ok' or 'causal' not in j: continue
        n = j['n_heldout']; c = j['causal']
        rnd = next(v for k, v in c.items() if k.startswith('random_top10'))
        tr = (j.get('transfer') or {}).get('sets', {}).get('causal_k')
        L.append('| %s | %s | %d | %d | %s | %s | %s | %s | %s |' % (run, j['model'], n, len(c['causal_k']['neurons']), fmt(c['causal_k']['success'], n),
                 fmt(c['rule_r0.25']['success'], n), fmt(c['data_driven_top10']['success'], n), fmt(rnd['success'], n),
                 (fmt(tr['success'], n) + ' (k=%d)' % tr['k']) if tr else '-'))
open(out, 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
