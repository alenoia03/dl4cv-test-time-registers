"""Sensitivity of the automatic outlier-detection rule to its three thresholds, from the statistics stored in the screening JSONs
(no GPU, no images). Decision = (median ratio >= ratio_min AND Ashman D >= d_min)  OR  (valley prominence >= min_prom).
Limit: the Otsu class-size constraints and the valley rule's internal parameters are not re-evaluated.
Usage: python detection_sensitivity.py DIR [DIR ...] [--out sensitivity.md]"""
import json, os, sys, math, itertools
args = [a for a in sys.argv[1:] if not a.startswith('--')]
out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else None
if out: args = [a for a in args if a != out]
RATIO, D, PROM = 1.5, 4.0, 4.0
rows = []                                  # (run, model, ratio, D, prom, status)
for d in args:
    for f in sorted(os.listdir(d)):
        if not f.endswith('.json') or f.startswith('collateral'):
            continue
        j = json.load(open(os.path.join(d, f)))
        n = j.get('norms') or {}
        if 'median_ratio' not in n:
            continue
        rows.append((os.path.basename(d.rstrip('/')), j['model'], n['median_ratio'], n['ashman_d'], n.get('valley_prominence', float('nan')), j['status']))
ge = lambda x, t: (not math.isnan(x)) and x >= t
dec = lambda r, d_, p, ratio, D_, prom: (ge(ratio, r) and ge(D_, d_)) or ge(prom, p)
base = {(a, m): dec(RATIO, D, PROM, r, D_, p) for a, m, r, D_, p, s in rows}
assert all(base[(a, m)] == (s == 'ok') for a, m, r, D_, p, s in rows), 'stored status disagrees with the rule at default thresholds'
def same(r, d_, p):
    return all(dec(r, d_, p, ratio, D_, prom) == base[(a, m)] for a, m, ratio, D_, prom, s in rows)
def interval(name, grid):
    ok = [v for v in grid if (same(v, D, PROM) if name == 'ratio_min' else same(RATIO, v, PROM) if name == 'd_min' else same(RATIO, D, v))]
    return (min(ok), max(ok)) if ok else None
g_r = [round(1.0 + 0.05 * i, 2) for i in range(0, 81)]
g_d = [round(1.0 + 0.1 * i, 1) for i in range(0, 81)]
g_p = [round(1.0 + 0.25 * i, 2) for i in range(0, 81)]
L = ['# Sensibilita della regola di rilevamento (statistiche salvate nei JSON; nessuna nuova run)', '',
     'Regola: (rapporto mediano >= ratio_min E D di Ashman >= d_min) OPPURE prominenza della valle >= min_prom. Default: %.1f / %.1f / %.1f.' % (RATIO, D, PROM),
     'Controllo: ai valori di default la regola riproduce lo status salvato in tutte le %d combinazioni (run, modello).' % len(rows), '',
     '## Statistiche per modello e run', '', '| run | modello | status | rapporto | D | prominenza valle |', '|---|---|---|---|---|---|']
for a, m, r, D_, p, s in sorted(rows, key=lambda t: (t[1], t[0])):
    L.append('| %s | %s | %s | %.2f | %.2f | %s |' % (a, m, s, r, D_, 'nan' if math.isnan(p) else '%.2f' % p))
L += ['', '## Intervallo di ogni soglia (le altre due ai default) in cui la classificazione dei modelli NON cambia', '', '| soglia | default | intervallo senza cambiamenti |', '|---|---|---|']
for nm, df, gr in (('ratio_min', RATIO, g_r), ('d_min', D, g_d), ('min_prom', PROM, g_p)):
    iv = interval(nm, gr)
    L.append('| %s | %s | %s |' % (nm, df, '[%s, %s]' % iv if iv else 'nessuno'))
# per-model: closest threshold flip
L += ['', '## Margine per modello (quanto deve cambiare una soglia per ribaltare il verdetto, le altre ai default)', '', '| modello | verdetto | regola che scatta | margine |', '|---|---|---|---|']
best = {}
for a, m, r, D_, p, s in rows:
    best.setdefault(m, []).append((a, r, D_, p, s))
for m, lst in sorted(best.items()):
    a, r, D_, p, s = lst[0]
    notes = []
    verdict = 'outlier' if s == 'ok' else 'nessun outlier'
    if s == 'ok':
        fired = []
        if ge(r, RATIO) and ge(D_, D): fired.append('Otsu')
        if ge(p, PROM): fired.append('valle')
        ms = []
        if 'Otsu' in fired and 'valle' not in fired: ms.append('ratio_min fino a %.2f o d_min fino a %.2f' % (min(x[1] for x in lst), min(x[2] for x in lst)))
        if 'valle' in fired and 'Otsu' not in fired: ms.append('min_prom fino a %.2f' % min(x[3] for x in lst))
        if len(fired) == 2: ms.append('due regole indipendenti')
        L.append('| %s | %s | %s | %s (minimo sulle run) |' % (m, verdict, '+'.join(fired), '; '.join(ms)))
    else:
        pv = [x[3] for x in lst if not math.isnan(x[3])]
        ms = 'in almeno una run: ' + ' o '.join('(ratio_min <= %.2f e d_min <= %.2f)' % (x[1], x[2]) for x in lst) + ', oppure ' + ('min_prom <= %.2f' % max(pv) if pv else 'la regola della valle non trova un secondo picco')
        L.append('| %s | %s | - | per ribaltarlo: %s |' % (m, verdict, ms))
open(out or 'sensitivity.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
