"""Table of the per-block detection scan (field detect_scan of the screening JSONs, runs with reg_screen.py >= v6.4).
Usage: python detect_scan_table.py DIR [DIR ...] [--out detect_scan_table.md]. One row per model (first folder that has it)."""
import json, os, sys, math
args = [a for a in sys.argv[1:] if not a.startswith('--')]
out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'detect_scan_table.md'
args = [a for a in args if a != out]
def ranges(xs):
    xs = sorted(xs); res = []
    for x in xs:
        if res and x == res[-1][1] + 1: res[-1][1] = x
        else: res.append([x, x])
    return ','.join(str(a) if a == b else '%d-%d' % (a, b) for a, b in res) or '-'
fm = lambda x: 'nan' if x != x else '%.2f' % x
rows, seen = [], set()
for d in args:
    for f in sorted(os.listdir(d)):
        if not f.endswith('.json'): continue
        j = json.load(open(os.path.join(d, f)))
        if 'detect_scan' not in j or j['model'] in seen: continue
        seen.add(j['model'])
        sc = j['detect_scan']; L = len(sc)
        fl = [e for e in sc if e['has_outliers']]
        pk = max(fl, key=lambda e: e['median_ratio']) if fl else None
        last = sc[-1]
        rows.append((j['model'], L, ranges([e['layer'] for e in fl]), pk, last, os.path.basename(d.rstrip('/'))))
L_ = ['# Rilevamento per blocco (`detect_scan`): dove compaiono gli outlier', '',
      'Regola di default (rapporto >= 1.5, D >= 4 oppure valle >= 4) applicata alle norme dell\'output di OGNI blocco; 400 immagini di calibrazione Imagenette, seed 0.',
      'Blocchi numerati da 0. "Blocco con rapporto massimo" = tra i blocchi segnalati, quello con il massimo rapporto mediano outlier/normale.', '',
      '| modello | n blocchi | blocchi con outlier | blocco con rapporto massimo | rapporto / D lì | ultimo blocco: segnalato? | rapporto / D all\'ultimo | cartella |', '|---|---|---|---|---|---|---|---|']
for m, L, fl, pk, last, src in sorted(rows):
    L_.append('| %s | %d | %s | %s | %s | %s | %s / %s | %s |' % (m, L, fl, pk['layer'] if pk else '-', ('%s / %s' % (fm(pk['median_ratio']), fm(pk['ashman_d']))) if pk else '-',
              'si' if last['has_outliers'] else 'no', fm(last['median_ratio']), fm(last['ashman_d']), src))
open(out, 'w').write('\n'.join(L_) + '\n'); print('\n'.join(L_))
