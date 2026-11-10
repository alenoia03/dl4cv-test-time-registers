# Tabella finale per modello (5 nov 2026)

Tutti i valori letti dai JSON delle run (`reg_*`), nessuna nuova esecuzione. Blocco di rilevamento = blocco con rapporto mediano massimo (regola automatica) tranne DINOv2-L (penultimo blocco, 22) ed EVA02-L (22, solo regola della valle). Blocchi numerati da 0.
Successo = frazione delle 100 immagini held-out in cui il set sposta l'outlier sul registro (IC95 di Wilson; una estrazione di immagini per run: l'IC misura solo il rumore del campione di test). s0/s1 = due estrazioni da Imagenette train, Pets = Oxford Pets.

## A. Rilevamento, selezione e successo causale

| modello | blocco | soglia (s0) | rapporto / D | k (layer) | successo causal-k s0 | s1 | Pets | r=0.25 s0 | top-10 data-driven s0 | random s0 |
|---|---|---|---|---|---|---|---|---|---|---|
| OpenCLIP-B/16 | 6 | 22.8 | 30.59 / 14.55 | 5 (6) | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 0.00 [0.00, 0.04] |
| OpenCLIP-L/14 | 10 | 27.0 | 12.25 / 6.00 | 10 (9,10) | 0.98 [0.93, 0.99] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 0.10 [0.06, 0.17] | 0.98 [0.93, 0.99] | 0.00 [0.00, 0.04] |
| DINOv2-B/14 | 8 | 47.6 | 42.58 / 6.82 | 5 (7,8) | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 0.03 [0.01, 0.08] | 1.00 [0.96, 1.00] | 0.00 [0.00, 0.04] |
| DeiT-B/16 | 7 | 97.7 | 4.66 / 6.34 | 50 (0,4,5,6,7) | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 0.53 [0.43, 0.62] | 0.00 [0.00, 0.04] | 0.00 [0.00, 0.04] |
| SigLIP-B/16 | 6 | 38.0 | 18.69 / 12.05 | 20 (4,5) | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 0.25 [0.18, 0.34] | 0.00 [0.00, 0.04] | 0.00 [0.00, 0.04] |
| DINOv2-L/14 | 22 | 132.6 | 11.19 / 23.33 | 10 (17) | 0.98 [0.93, 0.99] | - | 0.95 [0.89, 0.98] | 0.03 [0.01, 0.08] | 0.81 [0.72, 0.87] | 0.00 [0.00, 0.04] |
| EVA02-CLIP-L/14 | 22 | 432.1 | 1.25 / 2.07 | 20 (4,8,9,10,11,12,13,14,15,16,17) | 0.96 [0.90, 0.98] | - | - | 1.00 [0.96, 1.00] | 0.74 [0.65, 0.82] | 0.00 [0.00, 0.04] |

Modelli senza outlier su nessun blocco (regola di default su tutti i blocchi, `detect_scan`):

| modello | blocchi segnalati | massimo D tra i blocchi (blocco) |
|---|---|---|
| DINOv2-S/14 | nessuno | 2.82 (5) |
| EVA02-CLIP-B/16 | nessuno | 2.99 (6) |
| MAE-B/16 | nessuno | 2.82 (9) |

## B. Danno collaterale (1000 immagini Imagenette val, un seed) e guadagno su compito a patch (Pets, seed 1 delle immagini)

Collateral: zero-shot 1000-way (CLIP) o k-NN k=20 (DINOv2, DeiT); coseno = feature finali del CLS vs baseline. Guadagno denso: Δ rispetto alla baseline del set causal-k, IC95 bootstrap pairato. EVA02-L: collateral all'ultimo blocco (set di allora, k=20), non al blocco 22.

| modello | k collateral | Δacc [IC95] | coseno medio / min | zero_token cos | random cos | Δ mIoU zero-shot (media) | Δ mAP zero-shot | Δ mIoU probe |
|---|---|---|---|---|---|---|---|---|
| OpenCLIP-B/16 | 5 | -0.005 [-0.017, +0.007] | 0.961 / 0.878 | 1.000 | 1.000 | +0.094 [+0.089, +0.098] | +0.134 [+0.125, +0.143] | +0.003 [+0.002, +0.004] |
| OpenCLIP-L/14 | 10 | +0.000 [-0.005, +0.006] | 0.995 / 0.960 | 0.992 | 0.992 | +0.013 [+0.012, +0.015] | +0.058 [+0.055, +0.061] | -0.000 [-0.001, +0.000] |
| DINOv2-B/14 | 5 | +0.000 [+0.000, +0.000] | 0.988 / 0.912 | 0.991 | 0.991 | +0.133 [+0.128, +0.138] | +0.144 [+0.138, +0.149] | +0.001 [-0.000, +0.001] |
| DeiT-B/16 | 50 | -0.001 [-0.003, +0.000] | 0.980 / 0.834 | 0.997 | 0.997 | +0.055 [+0.051, +0.059] | +0.042 [+0.038, +0.046] | -0.001 [-0.003, -0.000] |
| SigLIP-B/16 | 20 | -0.011 [-0.023, +0.000] | 0.973 / 0.915 | 0.999 | 0.998 | n.d. | n.d. | n.d. |
| DINOv2-L/14 | 10 | -0.001 [-0.003, +0.000] | 0.985 / 0.905 | 0.982 | 0.982 | +0.156 [+0.149, +0.163] | +0.121 [+0.117, +0.125] | -0.002 [-0.002, -0.001] |
| EVA02-CLIP-L/14 | 20 | -0.009 [-0.022, +0.004] | 0.982 / 0.914 | 0.999 | 0.999 | n.d. | n.d. | n.d. |

n.d. = non disponibile: SigLIP ed EVA02 non hanno attenzione del CLS ricalcolabile nel nostro codice, quindi sono esclusi dal compito denso.
Per DINOv2 (k-NN al tetto, 0.998-0.999) e DeiT l'accuratezza non discrimina: conta solo il coseno.

## C. Insiemi di neuroni degli autori accanto ai nostri (5 nov 2026)

Insiemi ricostruiti dai nostri punteggi con la loro regola (top-k globale nei layer <= highest_layer, inclusivo, 0-based) e, per DINOv2-L, il set rilasciato nel loro repo. Successo causale: OpenCLIP-B con soglia automatica 54.1 all'ultimo blocco, DINOv2-L con soglia 150 al penultimo blocco; 100 immagini held-out, seed 0. Denso e collateral come nella sezione B (seed 1 delle immagini non disponibile per questi insiemi: denso seed 0). Dettagli e cautele in `authors_sets_results.md`.

| modello | insieme | k | successo causale [IC95] | Δ mIoU zero-shot | Δ mAP zero-shot | Δacc collateral | coseno medio / min |
|---|---|---|---|---|---|---|---|
| OpenCLIP-B/16 | nostro causal-k (blocco 6) | 5 | 1.00 [0.96, 1.00] | +0.099 | +0.138 | -0.005 [-0.017, +0.007] | 0.961 / 0.878 |
| OpenCLIP-B/16 | autori: top-10, layer <= 5 | 10 | 0.99 [0.95, 1.00] | +0.134 | +0.211 | -0.011 [-0.024, +0.003] | 0.950 / 0.641 |
| OpenCLIP-B/16 | top-10 data-driven (layer <= 6) | 10 | 1.00 [0.96, 1.00] | +0.148 | +0.230 | -0.001 [-0.013, +0.011] | 0.977 / 0.664 |
| DINOv2-L/14 | nostro causal-k (blocco 17) | 10 | 0.98 [0.93, 0.99] | +0.157 | +0.122 | -0.001 [-0.003, +0.000] | 0.985 / 0.905 |
| DINOv2-L/14 | autori: set rilasciato | 45 | 1.00 [0.96, 1.00] | +0.156 | +0.120 | -0.001 [-0.003, +0.000] | 0.986 / 0.911 |
| DINOv2-L/14 | autori: top-50 ricostruito, layer <= 17 | 50 | 1.00 [0.96, 1.00] | +0.156 | +0.121 | -0.001 [-0.003, +0.000] | 0.984 / 0.909 |

Nota: le metriche in tabella non dipendono dalla soglia. Denso e collateral di OpenCLIP-B sono stati eseguiti con la soglia 30 degli autori, che influenza solo la percentuale di immagini con outlier residuo (non riportata qui). I \u0394 del denso sono sulle immagini seed 0; nella sezione B sono sul seed 1 (es. nostro OpenCLIP-B causal-k +0.094 contro +0.099).
