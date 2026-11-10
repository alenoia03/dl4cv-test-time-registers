"""Compare our automatic neuron selection with the authors' configuration (highest_layer, top_k) using the stored scores S (mean |activation| of each MLP neuron
on outlier patches, layers x neurons; Algorithm 1 of the paper). Authors' set = global top-k of S restricted to layers <= highest_layer. The layer-index convention
of `highest_layer` (inclusive or not, 0-based) was NOT verified in the authors' code, so BOTH are reported. Usage: python authors_comparison.py ROOT [--out f.md]"""
import json, os, sys
import numpy as np
root = sys.argv[1]; out = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'authors_comparison.md'
def cfg(dirname, name):
    j = json.load(open(os.path.join(root, dirname, name + '.json'))); z = np.load(os.path.join(root, dirname, name + '_scores.npz'))
    return j, z['S']
def authors_set(S, cap_last_layer, k):
    M = S.copy(); M[cap_last_layer + 1:] = -np.inf          # keep layers 0..cap_last_layer
    idx = np.argsort(-M, axis=None)[:k]
    return [tuple(map(int, np.unravel_index(i, S.shape))) for i in idx]
def comp(ls):
    c = {}
    for l, _ in ls: c[l] = c.get(l, 0) + 1
    return ', '.join('%d:%d' % (l, c[l]) for l in sorted(c))
L = ['# Configurazione degli autori vs selezione automatica (5 nov 2026; nessuna nuova run)', '',
     'Fonte autori: file di configurazione che ci avete incollato (`openclip_base.yaml`: detect_outliers_layer -1, soglia 30, highest_layer 5, top_k 10; `dinov2_large.yaml`: detect_outliers_layer -2, soglia 150, highest_layer 17, top_k 50). Punteggio dei neuroni: media di |attivazione| sulle patch outlier, come l\'Algoritmo 1 (e il nostro array `S`). Il set degli autori e\' qui ricostruito come top-k globale di S nei layer <= highest_layer.',
     '**Verificato nel loro codice** (`shared/utils.py::filter_layers`, `register_neurons.ipynb`): il filtro e\' `layer <= highest_layer` (inclusivo), con `layer` = indice 0-based del blocco (`resblocks[layer]` / `blocks[layer]`), ordinamento globale per punteggio prima del filtro e poi `[:top_k]`. La riga "highest_layer inclusivo" e\' quindi la loro; le altre due sono diagnostiche. Nel loro notebook il punteggio usa `apply_sparsity_filter=True` (non nella nostra ricostruzione) e 100 immagini ImageNet; il filtro per layer minimo (`lowest_layer`) e\' citato nel notebook ma non nei file di configurazione.', '']
def section(title, sdir, name, H, K, ours_dir, ours_name, note):
    j, S = cfg(sdir, name); jo, _ = cfg(ours_dir, ours_name)
    ck = [tuple(n) for n in jo['causal']['causal_k']['neurons']]; dd = [tuple(n) for n in jo['causal']['data_driven_top10']['neurons']]
    flat = np.argsort(-S, axis=None)
    rank = {tuple(map(int, np.unravel_index(i, S.shape))): r for r, i in enumerate(flat)}
    L.extend(['## ' + title, '', note, '',
              '| insieme | neuroni (k) | layer: n. neuroni | sovrapposizione con causal-k nostro | con top-10 data-driven nostro |', '|---|---|---|---|---|'])
    for lab, cap in (('autori, layer 0..%d (diagnostica)' % (H - 1), H - 1), ('autori, layer 0..%d (highest_layer inclusivo)' % H, H), ('autori, layer 0..%d (diagnostica)' % (H + 1), H + 1)):
        a = authors_set(S, cap, K)
        L.append('| %s, top-%d | %d | %s | %d/%d | %d/%d |' % (lab, K, len(a), comp(a), len(set(a) & set(ck)), len(ck), len(set(a) & set(dd)), len(dd)))
    L.append('| nostro causal-k | %d | %s | - | %d/%d |' % (len(ck), comp(ck), len(set(ck) & set(dd)), len(dd)))
    L.append('| nostro data-driven top-10 | %d | %s | %d/%d | - |' % (len(dd), comp(dd), len(set(ck) & set(dd)), len(ck)))
    L.extend(['', 'Rango globale (per punteggio S) dei neuroni del nostro causal-k: ' + ', '.join(str(rank[n]) for n in ck) + '. Soglie: nostra %.1f (blocco %s), autori %s.' % (jo['norms']['thr'], jo['args']['detect_layer'], note.split('soglia autori ')[1].split(';')[0] if 'soglia autori ' in note else '-'), ''])
section('OpenCLIP ViT-B/16 (laion2b_s34b_b88k)', 'reg_screen_out', 'openclip-B16', 5, 10, 'reg_blk_ob16_seed0', 'openclip-B16',
        'Punteggi S calcolati con rilevamento all\'ULTIMO blocco (soglia nostra 54.1; come gli autori, che rilevano all\'ultimo blocco con soglia 30: approssimazione, non avendo S con soglia 30; il set outlier e\' molto separato, rapporto 5.9). Il causal-k nostro e\' quello del blocco 6 (soglia 22.8). soglia autori 30;')
section('DINOv2 ViT-L/14', 'reg_dinov2L_det2', 'dinov2-L14', 17, 50, 'reg_dinov2L_det2', 'dinov2-L14',
        'Punteggi S e causal-k nostri dalla stessa run: penultimo blocco, soglia automatica 132.6 (gli autori usano 150 sullo stesso blocco; non abbiamo S salvato con soglia 150, quindi i punteggi sono approssimati). soglia autori 150;')
REL = {17: [884, 133, 1427, 3464, 2373, 2436, 841, 3574, 2129, 3355, 4047, 3341, 1330, 4031, 844, 944, 464], 16: [2301, 3576, 1940, 3463, 1244, 407, 3152, 2517, 3465],
       15: [1714, 3507, 2492, 2680, 131, 720, 3499, 3062, 2625], 14: [2110, 1510, 1082, 2711, 2464, 147, 543, 581], 13: [2400], 12: [3168]}
jl, SL = cfg('reg_dinov2L_det2_thr150', 'dinov2-L14'); jo, _ = cfg('reg_dinov2L_det2', 'dinov2-L14')
A = {(l, n) for l, v in REL.items() for n in v}
ckL = {tuple(n) for n in jo['causal']['causal_k']['neurons']}; ddL = {tuple(n) for n in jo['causal']['data_driven_top10']['neurons']}
rec = set(authors_set(SL, 17, 50)); rk = {tuple(map(int, np.unravel_index(i, SL.shape))): r for r, i in enumerate(np.argsort(-SL, axis=None))}
rr = sorted(rk[x] for x in A)
L += ['## DINOv2-L: insieme effettivamente rilasciato dagli autori (`dinov2/dinov2/hub/register_neurons.py::LARGE_REGISTER_NEURONS`)', '',
      'Il repo contiene i neuroni usati per il modello `dinov2_vitl14_tt_reg`: %d neuroni nei blocchi %s (per layer: %s). Qui i loro indici (di 4096 per blocco) sono confrontati con i nostri; i pesi timm e ufficiali coincidono, quindi gli indici sono confrontabili.' % (len(A), sorted(REL), ', '.join('%d:%d' % (l, len(REL[l])) for l in sorted(REL))), '',
      '| confronto | risultato |', '|---|---|',
      '| nostro causal-k (k=10, tutti nel blocco 17) contenuto nel set rilasciato | %d/%d |' % (len(ckL & A), len(ckL)),
      '| nostro top-10 data-driven (blocchi 17-18) contenuto nel set rilasciato | %d/%d (i 4 mancanti sono nel blocco 18, oltre il cap 17) |' % (len(ddL & A), len(ddL)),
      '| ricostruzione "top-50 globale nei layer <= 17" dai nostri punteggi: neuroni del set rilasciato recuperati | %d/%d |' % (len(rec & A), len(A)),
      '| rango globale (punteggio S) dei neuroni rilasciati: min / mediana / max | %d / %d / %d |' % (rr[0], rr[len(rr) // 2], rr[-1]),
      '| neuroni del top-50 ricostruito NON nel set rilasciato (layer) | %s |' % ', '.join('%d:%d' % (l, n) for l, n in sorted(rec - A)), '',
      'Dei 6 neuroni del nostro top-50 ricostruito che non sono nel set rilasciato, 3 stanno nei blocchi 0 e 10 (sotto il blocco 12, il primo del set rilasciato: compatibile con un filtro sul layer minimo che nei file di configurazione non compare; ipotesi non verificata) e 3 nei blocchi 13, 15, 17; inoltre 1 neurone rilasciato sta fuori dal nostro top-50 (rango globale 121). Questi scarti sono compatibili con differenze di punteggio (filtro di sparsita\' del loro notebook, 100 immagini ImageNet invece di 400 Imagenette), non verificato. Il set rilasciato ha 45 neuroni, non i 50 di `top_k`.', '']
L += ['## Lettura', '',
      '- **Convenzione verificata**: `highest_layer` e\' inclusivo e 0-based. Quindi per DINOv2-L il loro cap e\' il blocco 17 e per OpenCLIP-B il blocco 5.',
      '- **DINOv2-L: il nostro causal-k (10 neuroni, tutti nel blocco 17) e\' interamente contenuto (10/10) nell\'insieme che gli autori hanno rilasciato (45 neuroni).** La nostra ricostruzione del loro top-50 dai nostri punteggi recupera 44/45 dei neuroni rilasciati: conferma indipendente che il nostro punteggio (media |attivazione| sulle patch outlier) coincide con il loro, e che la convenzione inclusiva e\' quella giusta. Differenza reale: loro 45 neuroni su 6 blocchi (12-17), noi 10 su un blocco.',
      '- **OpenCLIP-B/16: i nostri 5 neuroni stanno nel blocco 6, oltre il cap degli autori (5).** Con il loro cap il top-10 sta nei blocchi 3-5 (0/5 di sovrapposizione col nostro set); la loro soglia 30 e il rilevamento all\'ultimo blocco sono diversi dal nostro (blocco 6). Non sappiamo se il loro insieme sposti gli outlier nel nostro test: va misurato (Colab, sezione 9m). L\'insieme rilasciato per OpenCLIP-B e\' sulla pagina HuggingFace (`amildravid4292/clip-vitb16-test-time-registers`) e non e\' raggiungibile da qui.',
      '- Il top-10 data-driven nostro e\' per costruzione limitato ai layer fino alla saturazione (6 per OpenCLIP-B, 18 per DINOv2-L): la sovrapposizione col loro top-10 quando il cap arriva a quel layer e\' una conseguenza della definizione.',
      '- Differenze di procedura rimaste: loro `top_k` e `highest_layer` fissati a mano per modello; noi k causale (5 e 10) e blocco di rilevamento automatico. Punteggio: loro con filtro di sparsita\' nel notebook (opzione `--sparsity-filter` ora disponibile nel nostro screening), 100 immagini ImageNet; noi 400 immagini Imagenette, senza filtro. Il loro `norm_map` include il token CLS tra i possibili "registri" di rilevamento; il nostro solo le patch.', '']
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
