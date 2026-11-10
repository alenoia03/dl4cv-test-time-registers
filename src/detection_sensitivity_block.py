"""Margin of the automatic detection rule, at the CHOSEN detection block and over ALL blocks (detect_scan), from stored statistics (no GPU).
Rule: flagged iff (median ratio >= 1.5 AND Ashman D >= 4.0) OR valley prominence >= 4.0.
Margin factor of a block = max( min(ratio/1.5, D/4.0), prominence/4.0 ): >= 1 flagged, < 1 not flagged; it is the factor s by which ALL THREE thresholds
could be scaled together before the verdict flips. Limit: Otsu's class-size constraints and the valley rule's internal parameters are not re-evaluated.
Usage: python detection_sensitivity_block.py ROOT [--out file.md]"""
import json, os, sys
root = sys.argv[1]; out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'sensitivity_block.md'
R0, D0, P0 = 1.5, 4.0, 4.0
nz = lambda x: 0.0 if x != x else x                      # NaN valley prominence = no valley found = 0
ots = lambda e: min(e['median_ratio'] / R0, e['ashman_d'] / D0)
val = lambda e: nz(e['valley_prominence']) / P0
mar = lambda e: max(ots(e), val(e))
dec = lambda e: (e['median_ratio'] >= R0 and e['ashman_d'] >= D0) or nz(e['valley_prominence']) >= P0
ld = lambda d, f: json.load(open(os.path.join(root, d, f)))
CH = [('OpenCLIP-B/16', 'reg_blk_ob16_seed0', 'openclip-B16.json'), ('OpenCLIP-L/14', 'reg_blk_ol14_seed0', 'openclip-L14.json'), ('DINOv2-B/14', 'reg_blk_db14_seed0', 'dinov2-B14.json'),
      ('DeiT-B/16', 'reg_deit7_seed0', 'deit-B16.json'), ('SigLIP-B/16', 'reg_sig6_seed0', 'siglip-B16.json'), ('DINOv2-L/14', 'reg_dinov2L_det2', 'dinov2-L14.json'),
      ('EVA02-CLIP-L/14', 'reg_blk_eva_seed0', 'eva02clip-L14.json')]
SC = [('OpenCLIP-B/16', 'reg_scan5', 'openclip-B16.json'), ('OpenCLIP-L/14', 'reg_scan5', 'openclip-L14.json'), ('DINOv2-B/14', 'reg_scan5', 'dinov2-B14.json'), ('DeiT-B/16', 'reg_screen_det2', 'deit-B16.json'),
      ('SigLIP-B/16', 'reg_scan5', 'siglip-B16.json'), ('DINOv2-L/14', 'reg_scan_dinov2L', 'dinov2-L14.json'), ('EVA02-CLIP-L/14', 'reg_scan5', 'eva02clip-L14.json'),
      ('DINOv2-S/14', 'reg_screen_det2', 'dinov2-S14.json'), ('EVA02-CLIP-B/16', 'reg_screen_det2', 'eva02clip-B16.json'), ('MAE-B/16', 'reg_screen_det2', 'mae-B16.json')]
L = ['# Margine della regola di rilevamento: al blocco scelto e su tutti i blocchi (5 nov 2026; statistiche salvate, nessuna nuova run)', '',
     'Regola: segnalato se (rapporto mediano >= 1.5 E D di Ashman >= 4.0) OPPURE prominenza della valle >= 4.0.',
     '**Fattore di margine** di un blocco = max( min(rapporto/1.5, D/4.0), prominenza/4.0 ): >= 1 segnalato, < 1 non segnalato. E\' il fattore per cui si potrebbero scalare TUTTE E TRE le soglie insieme prima che il verdetto cambi (una soglia alla volta non e\' informativa: la regola e\' un OR e i due rami si coprono a vicenda).',
     'Limiti: le soglie interne di Otsu (dimensione delle classi) e della valle non sono rivalutate; una sola estrazione di 400 immagini (seed 0); i margini sono descrittivi, non intervalli di confidenza.', '',
     '## (a) Al blocco scelto per ogni modello', '',
     '| modello | blocco | rapporto (soglia 1.5) | D (soglia 4.0) | prominenza valle (soglia 4.0) | ramo Otsu | ramo valle | fattore di margine |', '|---|---|---|---|---|---|---|---|']
for m, d, f in CH:
    j = ld(d, f); n = j['norms']; dl = j['args']['detect_layer']; nb = len(j['norm_by_layer']['p50'])
    e = dict(median_ratio=n['median_ratio'], ashman_d=n['ashman_d'], valley_prominence=n['valley_prominence'])
    assert dec(e), m
    L.append('| %s | %d | %.2f | %.2f | %s | %s | %s | %.2f |' % (m, dl % nb, e['median_ratio'], e['ashman_d'], 'nan' if e['valley_prominence'] != e['valley_prominence'] else '%.2f' % e['valley_prominence'],
             'si (%.1fx)' % ots(e) if ots(e) >= 1 else 'no (%.2fx)' % ots(e), 'si (%.1fx)' % val(e) if val(e) >= 1 else 'no (%.2fx)' % val(e), mar(e)))
big = [m for m, d, f in CH if mar(dict(zip(('median_ratio', 'ashman_d', 'valley_prominence'), (ld(d, f)['norms'][k] for k in ('median_ratio', 'ashman_d', 'valley_prominence'))))) >= 10]
L += ['', 'Lettura: al blocco scelto il margine e\' enorme (>= 10) per %s; per gli altri e\' modesto (1.3-2.8): EVA02-CLIP-L/14 passa solo con la regola della valle (rapporto 1.25 e D 2.07 sono sotto le soglie), e per OpenCLIP-L/14 e DeiT-B/16 la valle e\' a 1.1x / 1.0x della soglia (regge il ramo Otsu, 1.5x / 1.6x).' % ', '.join(big), '']
rows = []
for m, d, f in SC:
    sc = ld(d, f)['detect_scan']
    assert all(dec(e) == e['has_outliers'] for e in sc), (m, 'stored has_outliers disagrees with the rule at default thresholds')
    best = max(sc, key=mar)
    rows.append((m, len(sc), sum(dec(e) for e in sc), best['layer'], mar(best), ots(best), val(best)))
L += ['## (b) Su tutti i blocchi: verdetto del modello = "almeno un blocco segnalato" (10 modelli, 400 immagini Imagenette, seed 0)', '',
      'Verifica: ai default la regola riproduce `has_outliers` salvato in ogni blocco di ogni modello (asserzione nello script). Fattore di margine del modello = massimo sui blocchi.', '',
      '| modello | verdetto | blocchi segnalati | blocco con margine massimo | fattore di margine | (ramo Otsu / ramo valle) |', '|---|---|---|---|---|---|']
for m, nb, nf, bl, mg, o, v in rows:
    L.append('| %s | %s | %d/%d | %d | %.2f | %.2f / %.2f |' % (m, 'outlier' if mg >= 1 else 'nessun outlier', nf, nb, bl, mg, o, v))
lo = max(r[4] for r in rows if r[4] < 1); hi = min(r[4] for r in rows if r[4] >= 1)
L += ['', 'Se si scalano insieme le tre soglie del fattore s (rapporto 1.5s, D 4s, valle 4s), un modello e\' segnalato quando il suo margine e\' >= s: nessun verdetto cambia per **%.2f < s <= %.2f** (soglie da %.2f / %.1f / %.1f a %.2f / %.1f / %.1f). Il default s=1 sta dentro, ma la finestra e\' stretta: sopra %.2f EVA02-CLIP-L/14 non e\' piu\' segnalato; sotto %.2f diventerebbero segnalati i modelli senza outlier (il piu\' vicino: %s).' % (
      lo, hi, R0 * lo, D0 * lo, P0 * lo, R0 * hi, D0 * hi, P0 * hi, hi, lo, max((r for r in rows if r[4] < 1), key=lambda r: r[4])[0]), '',
      'Nota: il blocco con margine massimo puo\' differire dal blocco con rapporto mediano massimo usato come blocco scelto (es. OpenCLIP-L/14: 11 contro 10) perche\' il margine include D e la valle.', '']
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
