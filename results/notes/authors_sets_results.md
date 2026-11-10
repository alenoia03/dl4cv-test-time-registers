# Insiemi di neuroni degli autori valutati con il nostro protocollo (5 nov 2026)

Protocollo degli autori: OpenCLIP-B/16 rilevamento all'ultimo blocco, soglia 30, `highest_layer` 5 (inclusivo, 0-based), top-10; DINOv2-L penultimo blocco, soglia 150, `highest_layer` 17, top-50 e set rilasciato di 45 neuroni. I set sono stati costruiti da punteggi S calcolati con il loro protocollo (`make_authors_sets.py`) e valutati sulle stesse immagini held-out dei nostri set. Un solo set di punteggi per modello (seed 0): i set non sono ricalcolati sul seed 1.

## 1. Test causale (100 immagini held-out, IC95 di Wilson)

"Successo" = il neurone spostato fa superare la soglia al token bersaglio e nessun altro patch la supera. **Attenzione per OpenCLIP-B**: con la soglia 30 degli autori all'ultimo blocco la soglia sta poco sopra il bulk (mediana 23.3, p90 27.6, valle a 45.8), quindi anche patch normali la superano: il criterio non puo' raggiungere 1 nemmeno per il nostro causal-k (k_target non raggiunto in questa run). I successi di OpenCLIP-B sono quindi confrontabili tra insiemi, non in assoluto.

**OpenCLIP-B/16 (soglia 30, ultimo blocco)**

| insieme | k | layer | successo s0 | successo s1 | norma bersaglio / max altre (s0) |
|---|---|---|---|---|---|
| causal-k della run | 5 | 6 | 0.59 [0.49, 0.68] | 0.61 [0.51, 0.70] | 148 / 29 |
| regola r=0.5 | 2 | 6 | 0.00 [0.00, 0.04] | 0.00 [0.00, 0.04] | 88 / 67 |
| regola r=0.25 | 5 | 6 | 0.59 [0.49, 0.68] | 0.61 [0.51, 0.70] | 148 / 29 |
| nostro top-10 data-driven | 10 | 4,5,6 | 0.42 [0.33, 0.52] | 0.42 [0.33, 0.52] | 130 / 31 |
| solo pesi top-10 | 10 | 2,3,4,5,6 | 0.57 [0.47, 0.66] | 0.62 [0.52, 0.71] | 148 / 30 |
| random (stessi layer) | 10 | 4,5,6 | 0.00 [0.00, 0.04] | 0.00 [0.00, 0.04] | 24 / 142 |
| autori: top-10, layer <= 5 (loro config) | 10 | 3,4,5 | 0.40 [0.31, 0.50] | 0.40 [0.31, 0.50] | 127 / 31 |
| diagnostica: top-10, layer <= 6 | 10 | 4,5,6 | 0.42 [0.33, 0.52] | 0.42 [0.33, 0.52] | 130 / 31 |
| nostro causal-k blocco 6 | 5 | 6 | 0.59 [0.49, 0.68] | 0.61 [0.51, 0.70] | 148 / 29 |

Con il filtro di sparsita' degli autori nel punteggio, i set di OpenCLIP-B sono identici a quelli senza filtro (successo uguale).

**DINOv2-L/14 (soglia 150, penultimo blocco)**

| insieme | k | layer | successo s0 | successo s1 | norma bersaglio / max altre (s0) |
|---|---|---|---|---|---|
| causal-k della run | 10 | 17 | 0.98 [0.93, 0.99] | 1.00 [0.96, 1.00] | 559 / 72 |
| regola r=0.5 | 4 | 17,18 | 0.00 [0.00, 0.04] | 0.00 [0.00, 0.04] | 448 / 384 |
| regola r=0.25 | 9 | 17,18 | 0.04 [0.02, 0.10] | 0.03 [0.01, 0.08] | 529 / 264 |
| nostro top-10 data-driven | 10 | 17,18 | 0.97 [0.92, 0.99] | 0.97 [0.92, 0.99] | 540 / 109 |
| random (stessi layer) | 10 | 17,18 | 0.00 [0.00, 0.04] | 0.00 [0.00, 0.04] | 51 / 567 |
| autori: top-50, layer <= 17 (ricostruito) | 50 | 0,10,12,13,14,15,16,17 | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 547 / 68 |
| autori: set rilasciato (45 neuroni) | 45 | 12,13,14,15,16,17 | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | 549 / 68 |
| nostro causal-k (soglia 132.6) | 10 | 17 | 0.98 [0.93, 0.99] | 1.00 [0.96, 1.00] | 559 / 72 |

## 2. Compito su patch (Pets, 1000 immagini di valutazione, seed 0 delle immagini; Δ rispetto alla baseline, IC95 bootstrap)

Residuo di outlier misurato all'ultimo blocco (OpenCLIP, soglia 30) e al blocco 22 (DINOv2-L, soglia 150): per OpenCLIP le percentuali di immagini con outlier residuo con soglia 30 non sono confrontabili con quelle al blocco 6 delle tabelle precedenti.

| modello | insieme | k | Δ mIoU zero-shot | Δ mAP zero-shot | Δ mIoU probe | % immagini con outlier dopo | max/mediana residuo |
|---|---|---|---|---|---|---|---|
| OpenCLIP-B/16 | zero_token | 0 | -0.000 [-0.001, -0.000] | -0.001 | +0.001 | 100.0 | 5.83 |
| OpenCLIP-B/16 | causal-k della run | 5 | +0.099 [+0.094, +0.104] | +0.138 | +0.002 | 27.2 | 1.26 |
| OpenCLIP-B/16 | regola r=0.5 | 2 | -0.024 [-0.026, -0.022] | +0.021 | +0.001 | 100.0 | 2.68 |
| OpenCLIP-B/16 | nostro top-10 data-driven | 10 | +0.148 [+0.142, +0.155] | +0.230 | +0.002 | 41.1 | 1.26 |
| OpenCLIP-B/16 | autori: top-10, layer <= 5 (loro config) | 10 | +0.134 [+0.128, +0.141] | +0.211 | +0.004 | 30.8 | 1.26 |
| (OpenCLIP-B/16) | insiemi identici: rule_r0.25 = causal_k; authors_cap6_top10 = data_driven_top10; ours_blk6_causal_k = causal_k; authors_cap5_top10_sp = authors_cap5_top10; authors_cap6_top10_sp = data_driven_top10 | | | | | | |
| DINOv2-L/14 | zero_token | 0 | +0.009 [+0.008, +0.011] | -0.007 | -0.002 | 100.0 | 11.22 |
| DINOv2-L/14 | causal-k della run | 10 | +0.157 [+0.151, +0.164] | +0.122 | -0.001 | 0.0 | 1.33 |
| DINOv2-L/14 | regola r=0.5 | 4 | +0.080 [+0.076, +0.084] | +0.005 | -0.002 | 100.0 | 8.20 |
| DINOv2-L/14 | regola r=0.25 | 9 | +0.115 [+0.110, +0.121] | +0.032 | -0.001 | 99.8 | 6.08 |
| DINOv2-L/14 | nostro top-10 data-driven | 10 | +0.129 [+0.123, +0.135] | +0.067 | -0.001 | 84.1 | 3.46 |
| DINOv2-L/14 | autori: top-50, layer <= 17 (ricostruito) | 50 | +0.156 [+0.150, +0.162] | +0.121 | -0.001 | 0.2 | 1.34 |
| DINOv2-L/14 | autori: set rilasciato (45 neuroni) | 45 | +0.156 [+0.150, +0.162] | +0.120 | -0.001 | 1.4 | 1.38 |
| (DINOv2-L/14) | insiemi identici: ours_auto_causal_k = causal_k | | | | | | |

## 3. Danno collaterale (Imagenette val, 1000 immagini; OpenCLIP zero-shot 1000-way, DINOv2-L k-NN con k=20 al tetto)

| modello | insieme | k | Δacc [IC95] | coseno medio / min | % immagini con outlier dopo |
|---|---|---|---|---|---|
| OpenCLIP-B/16 | zero_token | 0 | +0.001 [+0.000, +0.003] | 1.000 / 0.997 | 100.0 |
| OpenCLIP-B/16 | causal-k della run | 5 | -0.005 [-0.017, +0.007] | 0.961 / 0.878 | 31.2 |
| OpenCLIP-B/16 | regola r=0.5 | 2 | -0.017 [-0.031, -0.004] | 0.978 / 0.943 | 100.0 |
| OpenCLIP-B/16 | nostro top-10 data-driven | 10 | -0.001 [-0.013, +0.011] | 0.977 / 0.664 | 42.0 |
| OpenCLIP-B/16 | autori: top-10, layer <= 5 (loro config) | 10 | -0.011 [-0.024, +0.003] | 0.950 / 0.641 | 34.8 |
| OpenCLIP-B/16 | weights_top200 | 200 | -0.032 [-0.048, -0.015] | 0.900 / 0.682 | 29.8 |
| OpenCLIP-B/16 | random_matched | 5 | +0.003 [+0.000, +0.007] | 1.000 / 0.997 | 100.0 |
| DINOv2-L/14 | zero_token | 0 | -0.001 [-0.003, +0.000] | 0.982 / 0.878 | 100.0 |
| DINOv2-L/14 | causal-k della run | 10 | -0.001 [-0.003, +0.000] | 0.985 / 0.905 | 0.0 |
| DINOv2-L/14 | regola r=0.5 | 4 | -0.001 [-0.003, +0.000] | 0.980 / 0.873 | 100.0 |
| DINOv2-L/14 | regola r=0.25 | 9 | -0.001 [-0.003, +0.000] | 0.981 / 0.891 | 99.5 |
| DINOv2-L/14 | nostro top-10 data-driven | 10 | -0.001 [-0.003, +0.000] | 0.985 / 0.903 | 85.6 |
| DINOv2-L/14 | autori: top-50, layer <= 17 (ricostruito) | 50 | -0.001 [-0.003, +0.000] | 0.984 / 0.909 | 1.8 |
| DINOv2-L/14 | autori: set rilasciato (45 neuroni) | 45 | -0.001 [-0.003, +0.000] | 0.986 / 0.911 | 8.1 |
| DINOv2-L/14 | weights_top200 | 200 | -0.001 [-0.003, +0.000] | 0.981 / 0.891 | 0.0 |
| DINOv2-L/14 | random_matched | 10 | -0.001 [-0.003, +0.000] | 0.982 / 0.876 | 100.0 |

## Lettura (descrittiva; un seed di punteggi, una sola estrazione di immagini per metrica)

- **DINOv2-L: 10 neuroni fanno quanto 45-50.** Il set rilasciato (45) e la ricostruzione (50) contro il nostro causal-k (10, tutti nel blocco 17): successo causale 1.00 contro 0.98-1.00 (IC sovrapposti), Δ mIoU zero-shot +0.156 contro +0.157, Δ mAP +0.121 contro +0.122, coseno col baseline 0.985-0.986 per tutti, accuratezza k-NN al tetto. Il nostro set lascia meno outlier residui (0.0% contro 1.4-1.8% delle immagini nel compito denso; 0.0% contro 1.8-8.1% nella verifica di collateral).
- **OpenCLIP-B/16: la loro config e' un set piu' grande del nostro e a layer piu' bassi.** Il top-10 con layer <= 5 sta nei blocchi 3-5 (la nascita degli outlier e' nel blocco 6), eppure porta il token bersaglio a norma 127 contro 148 del nostro causal-k. Sul compito denso guadagna di piu' del nostro causal-k (Δ mIoU +0.134 contro +0.099; mAP +0.211 contro +0.138) e meno del top-10 con blocco 6 (+0.148; mAP +0.230). Nel collateral i due set da 10 neuroni hanno coseno minimo piu' basso (0.64-0.66) del causal-k da 5 (0.88), con Δacc compatibile con 0 per tutti (IC sovrapposti).
- **Il filtro di sparsita' degli autori non cambia i set di OpenCLIP-B** (stessi neuroni con e senza filtro).
- **Cautela sul test causale di OpenCLIP-B con soglia 30**: la soglia sta tra p90 (27.6) e la valle (45.8) del blocco finale; anche il causal-k nostro, che a soglia 54.1 ha successo 1.00, qui ha 0.59-0.61. Il confronto tra insiemi vale a parita' di soglia, ma i valori assoluti dipendono dalla soglia, e le percentuali di immagini con outlier residuo (27-42%) sono gonfiate dallo stesso motivo. Controllo da fare: stessi insiemi valutati con la soglia automatica (54.1 ultimo blocco; 22.8 blocco 6).
- Limiti: gli insiemi di OpenCLIP-B sono ricostruzioni dai nostri punteggi (400 immagini Imagenette), non il set rilasciato su HuggingFace; per DINOv2-L, set rilasciato e ricostruzione danno risultati identici; un solo dataset per il compito denso (Pets); nessuna correzione per confronti multipli.
