"""Tables for the authors' neuron sets evaluated with our causal test, dense task and collateral check (reg_auth_* folders). Usage: python authors_sets_results.py ROOT [--out f.md]"""
import json, math, os, sys
root = sys.argv[1]; out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'authors_sets_results.md'
ld = lambda *p: json.load(open(os.path.join(root, *p)))
def wil(p, n, z=1.96):
    d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d; return max(0, c-h), min(1, c+h)
fs = lambda p, n: '%.2f [%.2f, %.2f]' % ((p,) + wil(p, n))
LAB = {'causal_k': 'causal-k della run', 'ours_blk6_causal_k': 'nostro causal-k blocco 6', 'authors_cap5_top10': 'autori: top-10, layer <= 5 (loro config)', 'authors_cap5_top10_sp': 'autori: top-10, layer <= 5, con filtro di sparsita\'',
       'authors_cap6_top10': 'diagnostica: top-10, layer <= 6', 'authors_cap6_top10_sp': 'diagnostica: top-10, layer <= 6, con filtro di sparsita\'', 'data_driven_top10': 'nostro top-10 data-driven',
       'authors_cap17_top50': 'autori: top-50, layer <= 17 (ricostruito)', 'authors_released': 'autori: set rilasciato (45 neuroni)', 'ours_auto_causal_k': 'nostro causal-k (soglia 132.6)',
       'rule_r0.5': 'regola r=0.5', 'rule_r0.25': 'regola r=0.25', 'random_top10(same layers as data_driven_top10)': 'random (stessi layer)', 'weights_top10(max_entry)': 'solo pesi top-10'}
L = ['# Insiemi di neuroni degli autori valutati con il nostro protocollo (5 nov 2026)', '',
     'Protocollo degli autori: OpenCLIP-B/16 rilevamento all\'ultimo blocco, soglia 30, `highest_layer` 5 (inclusivo, 0-based), top-10; DINOv2-L penultimo blocco, soglia 150, `highest_layer` 17, top-50 e set rilasciato di 45 neuroni. I set sono stati costruiti da punteggi S calcolati con il loro protocollo (`make_authors_sets.py`) e valutati sulle stesse immagini held-out dei nostri set. Un solo set di punteggi per modello (seed 0): i set non sono ricalcolati sul seed 1.', '']
L += ['## 1. Test causale (100 immagini held-out, IC95 di Wilson)', '',
      '"Successo" = il neurone spostato fa superare la soglia al token bersaglio e nessun altro patch la supera. **Attenzione per OpenCLIP-B**: con la soglia 30 degli autori all\'ultimo blocco la soglia sta poco sopra il bulk (mediana 23.3, p90 27.6, valle a 45.8), quindi anche patch normali la superano: il criterio non puo\' raggiungere 1 nemmeno per il nostro causal-k (k_target non raggiunto in questa run). I successi di OpenCLIP-B sono quindi confrontabili tra insiemi, non in assoluto.', '']
for model, key, dirs in (('OpenCLIP-B/16 (soglia 30, ultimo blocco)', 'openclip-B16', ['reg_auth_eval_ob16_s0', 'reg_auth_eval_ob16_s1']), ('DINOv2-L/14 (soglia 150, penultimo blocco)', 'dinov2-L14', ['reg_auth_eval_dl_s0', 'reg_auth_eval_dl_s1'])):
    js = [ld(d, key + '.json') for d in dirs]
    L += ['**%s**' % model, '', '| insieme | k | layer | successo s0 | successo s1 | norma bersaglio / max altre (s0) |', '|---|---|---|---|---|---|']
    names = [n for n in js[0]['transfer']['sets'] if n in LAB and not n.endswith('_sp')]
    sp_same = all(js[0]['transfer']['sets'][n]['success'] == js[0]['transfer']['sets'][n[:-3]]['success'] for n in js[0]['transfer']['sets'] if n.endswith('_sp'))
    srcj = ld('reg_auth_sets', key + '.json')
    for n in names:
        a, b = js[0]['transfer']['sets'][n], js[1]['transfer']['sets'][n]
        lay = sorted({l for l, _ in srcj['causal'][n]['neurons']}) if n in srcj['causal'] else []
        L.append('| %s | %d | %s | %s | %s | %.0f / %.0f |' % (LAB[n], a['k'], ','.join(map(str, lay)), fs(a['success'], 100), fs(b['success'], 100), a['target_norm'], a['max_other_norm']))
    if any(n.endswith('_sp') for n in js[0]['transfer']['sets']):
        L += ['', 'Con il filtro di sparsita\' degli autori nel punteggio, i set di OpenCLIP-B sono %s (successo %s).' % ('identici a quelli senza filtro' if sp_same and all(set(map(tuple, srcj['causal'][n]['neurons'])) == set(map(tuple, srcj['causal'][n[:-3]]['neurons'])) for n in srcj['causal'] if n.endswith('_sp')) else 'diversi', 'uguale' if sp_same else 'diverso')]
    L.append('')
L += ['## 2. Compito su patch (Pets, 1000 immagini di valutazione, seed 0 delle immagini; Δ rispetto alla baseline, IC95 bootstrap)', '',
      'Residuo di outlier misurato all\'ultimo blocco (OpenCLIP, soglia 30) e al blocco 22 (DINOv2-L, soglia 150): per OpenCLIP le percentuali di immagini con outlier residuo con soglia 30 non sono confrontabili con quelle al blocco 6 delle tabelle precedenti.', '',
      '| modello | insieme | k | Δ mIoU zero-shot | Δ mAP zero-shot | Δ mIoU probe | % immagini con outlier dopo | max/mediana residuo |', '|---|---|---|---|---|---|---|---|']
for model, key in (('OpenCLIP-B/16', 'openclip-B16'), ('DINOv2-L/14', 'dinov2-L14')):
    j = ld('reg_auth_dense', 'dense_%s.json' % key)
    for c in j['conditions']:
        if c['condition'] in ('baseline',) or c['condition'] not in LAB and c['condition'] != 'zero_token':
            continue
        L.append('| %s | %s | %d | %s | %s | %s | %.1f | %.2f |' % (model, LAB.get(c['condition'], c['condition']), c['k'], '%+.3f [%+.3f, %+.3f]' % (c['d_zs_miou'], *c['d_zs_miou_ci95']),
                 '%+.3f' % c['d_zs_ap'], '%+.3f' % c['d_probe_miou'], c['pct_images_with_outlier'], c['residual']['max_over_median']))
    same = j.get('same_as') or {}
    if same: L.append('| (%s) | insiemi identici: %s | | | | | | |' % (model, '; '.join('%s = %s' % (a, b) for a, b in same.items())))
L += ['', '## 3. Danno collaterale (Imagenette val, 1000 immagini; OpenCLIP zero-shot 1000-way, DINOv2-L k-NN con k=20 al tetto)', '',
      '| modello | insieme | k | Δacc [IC95] | coseno medio / min | % immagini con outlier dopo |', '|---|---|---|---|---|---|']
for model, key in (('OpenCLIP-B/16', 'openclip-B16'), ('DINOv2-L/14', 'dinov2-L14')):
    j = ld('reg_auth_coll', 'collateral_%s.json' % key)
    for c in j['conditions']:
        if c['condition'] == 'baseline': continue
        L.append('| %s | %s | %d | %s | %.3f / %.3f | %.1f |' % (model, LAB.get(c['condition'], c['condition']), c['k'], ('%+.3f [%+.3f, %+.3f]' % (c['d_acc'], *c['d_acc_ci95'])) if 'd_acc' in c else '-', c['cos_to_baseline_mean'], c['cos_to_baseline_min'], c['pct_images_with_outlier']))
L += ['', '## Lettura (descrittiva; un seed di punteggi, una sola estrazione di immagini per metrica)', '',
      '- **DINOv2-L: 10 neuroni fanno quanto 45-50.** Il set rilasciato (45) e la ricostruzione (50) contro il nostro causal-k (10, tutti nel blocco 17): successo causale 1.00 contro 0.98-1.00 (IC sovrapposti), \u0394 mIoU zero-shot +0.156 contro +0.157, \u0394 mAP +0.121 contro +0.122, coseno col baseline 0.985-0.986 per tutti, accuratezza k-NN al tetto. Il nostro set lascia meno outlier residui (0.0% contro 1.4-1.8% delle immagini nel compito denso; 0.0% contro 1.8-8.1% nella verifica di collateral).',
      '- **OpenCLIP-B/16: la loro config e\' un set piu\' grande del nostro e a layer piu\' bassi.** Il top-10 con layer <= 5 sta nei blocchi 3-5 (la nascita degli outlier e\' nel blocco 6), eppure porta il token bersaglio a norma 127 contro 148 del nostro causal-k. Sul compito denso guadagna di piu\' del nostro causal-k (\u0394 mIoU +0.134 contro +0.099; mAP +0.211 contro +0.138) e meno del top-10 con blocco 6 (+0.148; mAP +0.230). Nel collateral i due set da 10 neuroni hanno coseno minimo piu\' basso (0.64-0.66) del causal-k da 5 (0.88), con \u0394acc compatibile con 0 per tutti (IC sovrapposti).',
      '- **Il filtro di sparsita\' degli autori non cambia i set di OpenCLIP-B** (stessi neuroni con e senza filtro).',
      '- **Cautela sul test causale di OpenCLIP-B con soglia 30**: la soglia sta tra p90 (27.6) e la valle (45.8) del blocco finale; anche il causal-k nostro, che a soglia 54.1 ha successo 1.00, qui ha 0.59-0.61. Il confronto tra insiemi vale a parita\' di soglia, ma i valori assoluti dipendono dalla soglia, e le percentuali di immagini con outlier residuo (27-42%) sono gonfiate dallo stesso motivo. Controllo da fare: stessi insiemi valutati con la soglia automatica (54.1 ultimo blocco; 22.8 blocco 6).',
      '- Limiti: gli insiemi di OpenCLIP-B sono ricostruzioni dai nostri punteggi (400 immagini Imagenette), non il set rilasciato su HuggingFace; per DINOv2-L, set rilasciato e ricostruzione danno risultati identici; un solo dataset per il compito denso (Pets); nessuna correzione per confronti multipli.']
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
