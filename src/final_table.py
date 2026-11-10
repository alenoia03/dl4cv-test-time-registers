"""Final per-model table from the stored JSONs (no GPU). Usage: python final_table.py ROOT [--out final_table.md]
ROOT = folder with the reg_* result folders. Wilson 95% intervals on held-out causal success (n=n_heldout, one extraction per run)."""
import json, os, sys, math
root = sys.argv[1]; out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'final_table.md'
def wil(p, n, z=1.96):
    d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return max(0, c-h), min(1, c+h)
def ld(*p):
    f = os.path.join(root, *p); return json.load(open(f)) if os.path.exists(f) else None
# model -> (label, block, {run label: (dir, file)}, collateral (dir, file), dense file)
M = [
 ('OpenCLIP-B/16', 6, {'s0': ('reg_blk_ob16_seed0','openclip-B16.json'), 's1': ('reg_blk_ob16_seed1','openclip-B16.json'), 'Pets': ('reg_blk_ob16_pets','openclip-B16.json')}, ('reg_collateral_blk','collateral_openclip-B16.json'), 'dense_openclip-B16.json'),
 ('OpenCLIP-L/14', 10, {'s0': ('reg_blk_ol14_seed0','openclip-L14.json'), 's1': ('reg_blk_ol14_seed1','openclip-L14.json'), 'Pets': ('reg_blk_ol14_pets','openclip-L14.json')}, ('reg_collateral_blk','collateral_openclip-L14.json'), 'dense_openclip-L14.json'),
 ('DINOv2-B/14', 8, {'s0': ('reg_blk_db14_seed0','dinov2-B14.json'), 's1': ('reg_blk_db14_seed1','dinov2-B14.json'), 'Pets': ('reg_blk_db14_pets','dinov2-B14.json')}, ('reg_collateral_blk','collateral_dinov2-B14.json'), 'dense_dinov2-B14.json'),
 ('DeiT-B/16', 7, {'s0': ('reg_deit7_seed0','deit-B16.json'), 's1': ('reg_deit7_seed1','deit-B16.json'), 'Pets': ('reg_deit7_pets','deit-B16.json')}, ('reg_collateral_deit','collateral_deit-B16.json'), 'dense_deit-B16.json'),
 ('SigLIP-B/16', 6, {'s0': ('reg_sig6_seed0','siglip-B16.json'), 's1': ('reg_sig6_seed1','siglip-B16.json'), 'Pets': ('reg_sig6_pets','siglip-B16.json')}, ('reg_collateral_siglip_b6','collateral_siglip-B16.json'), None),
 ('DINOv2-L/14', 22, {'s0': ('reg_dinov2L_det2','dinov2-L14.json'), 'Pets': ('reg_dinov2L_det2_pets','dinov2-L14.json')}, ('reg_collateral_dinov2L','collateral_dinov2-L14.json'), 'dense_dinov2-L14.json'),
 ('EVA02-CLIP-L/14', 22, {'s0': ('reg_blk_eva_seed0','eva02clip-L14.json')}, ('reg_collateral_out2','collateral_eva02clip-L14.json'), None),
]
NO = [('DINOv2-S/14', 'reg_screen_det2', 'dinov2-S14.json'), ('EVA02-CLIP-B/16', 'reg_screen_det2', 'eva02clip-B16.json'), ('MAE-B/16', 'reg_screen_det2', 'mae-B16.json')]
fs = lambda j, key='causal_k': ('%.2f [%.2f, %.2f]' % ((j['causal'][key]['success'],) + wil(j['causal'][key]['success'], j['n_heldout']))) if j else '-'
L = ['# Tabella finale per modello (5 nov 2026)', '',
 'Tutti i valori letti dai JSON delle run (`reg_*`), nessuna nuova esecuzione. Blocco di rilevamento = blocco con rapporto mediano massimo (regola automatica) tranne DINOv2-L (penultimo blocco, 22) ed EVA02-L (22, solo regola della valle). Blocchi numerati da 0.',
 'Successo = frazione delle 100 immagini held-out in cui il set sposta l\'outlier sul registro (IC95 di Wilson; una estrazione di immagini per run: l\'IC misura solo il rumore del campione di test). s0/s1 = due estrazioni da Imagenette train, Pets = Oxford Pets.', '',
 '## A. Rilevamento, selezione e successo causale', '',
 '| modello | blocco | soglia (s0) | rapporto / D | k (layer) | successo causal-k s0 | s1 | Pets | r=0.25 s0 | top-10 data-driven s0 | random s0 |', '|---|---|---|---|---|---|---|---|---|---|---|']
dets = {}
for lab, blk, runs, coll, dense in M:
    j0 = ld(*runs['s0'])
    n = j0['norms']; sc = j0['scores']
    lay = sorted({a for a, b in j0['causal']['causal_k']['neurons']})
    dets[lab] = j0
    cell = lambda r: fs(ld(*runs[r])) if r in runs else '-'
    L.append('| %s | %d | %.1f | %.2f / %.2f | %d (%s) | %s | %s | %s | %s | %s | %s |' % (lab, blk, n['thr'], n['median_ratio'], n['ashman_d'], sc['k'], ','.join(map(str, lay)),
        fs(j0), cell('s1'), cell('Pets'), fs(j0, 'rule_r0.25'), fs(j0, 'data_driven_top10'),
        fs(j0, next(k for k in j0['causal'] if k.startswith('random')))))
L += ['', 'Modelli senza outlier su nessun blocco (regola di default su tutti i blocchi, `detect_scan`):', '', '| modello | blocchi segnalati | massimo D tra i blocchi (blocco) |', '|---|---|---|']
for lab, d, f in NO:
    j = ld(d, f); sc = j.get('detect_scan')
    if sc:
        fl = [e['layer'] for e in sc if e['has_outliers']]; m = max(sc, key=lambda e: e['ashman_d'])
        L.append('| %s | %s | %.2f (%d) |' % (lab, ','.join(map(str, fl)) or 'nessuno', m['ashman_d'], m['layer']))
    else:
        L.append('| %s | (nessun detect_scan salvato; penultimo blocco: no_outliers) | - |' % lab)
L += ['', '## B. Danno collaterale (1000 immagini Imagenette val, un seed) e guadagno su compito a patch (Pets, seed 1 delle immagini)', '',
      'Collateral: zero-shot 1000-way (CLIP) o k-NN k=20 (DINOv2, DeiT); coseno = feature finali del CLS vs baseline. Guadagno denso: Δ rispetto alla baseline del set causal-k, IC95 bootstrap pairato. EVA02-L: collateral all\'ultimo blocco (set di allora, k=20), non al blocco 22.', '',
      '| modello | k collateral | Δacc [IC95] | coseno medio / min | zero_token cos | random cos | Δ mIoU zero-shot (media) | Δ mAP zero-shot | Δ mIoU probe |', '|---|---|---|---|---|---|---|---|---|']
for lab, blk, runs, coll, dense in M:
    c = ld(*coll); cd = {x['condition']: x for x in c['conditions']}
    ck = cd['causal_k']; zt = cd.get('zero_token', {}); rd = next((v for k, v in cd.items() if k.startswith('random')), {})
    ci = ck.get('d_acc_ci95')
    dn = ld('reg_dense_s1', dense) if dense else None
    if dn:
        dd = next(x for x in dn['conditions'] if x['condition'] == 'causal_k')
        f2 = lambda a: '%+.3f [%+.3f, %+.3f]' % (dd['d_' + a], *dd['d_' + a + '_ci95'])
        dtxt = ' | '.join([f2('zs_miou'), f2('zs_ap'), f2('probe_miou')])
    else:
        dtxt = 'n.d. | n.d. | n.d.'
    L.append('| %s | %d | %s | %.3f / %.3f | %.3f | %.3f | %s |' % (lab, ck['k'], ('%+.3f [%+.3f, %+.3f]' % (ck.get('d_acc', 0), *ci)) if ci else '0 (baseline)', ck['cos_to_baseline_mean'], ck['cos_to_baseline_min'],
        zt.get('cos_to_baseline_mean', float('nan')), rd.get('cos_to_baseline_mean', float('nan')), dtxt))
L += ['', 'n.d. = non disponibile: SigLIP ed EVA02 non hanno attenzione del CLS ricalcolabile nel nostro codice, quindi sono esclusi dal compito denso.',
      'Per DINOv2 (k-NN al tetto, 0.998-0.999) e DeiT l\'accuratezza non discrimina: conta solo il coseno.']
# ---- C. authors' sets
L += ['', '## C. Insiemi di neuroni degli autori accanto ai nostri (5 nov 2026)', '',
      'Insiemi ricostruiti dai nostri punteggi con la loro regola (top-k globale nei layer <= highest_layer, inclusivo, 0-based) e, per DINOv2-L, il set rilasciato nel loro repo. Successo causale: OpenCLIP-B con soglia automatica 54.1 all\'ultimo blocco, DINOv2-L con soglia 150 al penultimo blocco; 100 immagini held-out, seed 0. Denso e collateral come nella sezione B (seed 1 delle immagini non disponibile per questi insiemi: denso seed 0). Dettagli e cautele in `authors_sets_results.md`.', '',
      '| modello | insieme | k | successo causale [IC95] | \u0394 mIoU zero-shot | \u0394 mAP zero-shot | \u0394acc collateral | coseno medio / min |', '|---|---|---|---|---|---|---|---|']
def rows(model, cdir, cfile, ddir, dfile, kdir, kfile, items):
    cs = ld(cdir, cfile)['transfer']['sets']; dn = {x['condition']: x for x in ld(ddir, dfile)['conditions']}; co = {x['condition']: x for x in ld(kdir, kfile)['conditions']}
    same = ld(ddir, dfile).get('same_as') or {}
    for lab, name in items:
        rn = same.get(name, name)
        d_, c_ = dn[rn], co[same.get(name, name)]
        L.append('| %s | %s | %d | %s | %+.3f | %+.3f | %s | %.3f / %.3f |' % (model, lab, cs[name]['k'], fs_(cs[name]['success']), d_['d_zs_miou'], d_['d_zs_ap'],
                 ('%+.3f [%+.3f, %+.3f]' % (c_['d_acc'], *c_['d_acc_ci95'])), c_['cos_to_baseline_mean'], c_['cos_to_baseline_min']))
fs_ = lambda p: '%.2f [%.2f, %.2f]' % ((p,) + wil(p, 100))
rows('OpenCLIP-B/16', 'reg_auth_eval_ob16_thr54_s0', 'openclip-B16.json', 'reg_auth_dense', 'dense_openclip-B16.json', 'reg_auth_coll', 'collateral_openclip-B16.json',
     [('nostro causal-k (blocco 6)', 'causal_k'), ('autori: top-10, layer <= 5', 'authors_cap5_top10'), ('top-10 data-driven (layer <= 6)', 'data_driven_top10')])
rows('DINOv2-L/14', 'reg_auth_eval_dl_s0', 'dinov2-L14.json', 'reg_auth_dense', 'dense_dinov2-L14.json', 'reg_auth_coll', 'collateral_dinov2-L14.json',
     [('nostro causal-k (blocco 17)', 'causal_k'), ('autori: set rilasciato', 'authors_released'), ('autori: top-50 ricostruito, layer <= 17', 'authors_cap17_top50')])
L += ['', 'Nota: le metriche in tabella non dipendono dalla soglia. Denso e collateral di OpenCLIP-B sono stati eseguiti con la soglia 30 degli autori, che influenza solo la percentuale di immagini con outlier residuo (non riportata qui). I \\u0394 del denso sono sulle immagini seed 0; nella sezione B sono sul seed 1 (es. nostro OpenCLIP-B causal-k +0.094 contro +0.099).']
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
