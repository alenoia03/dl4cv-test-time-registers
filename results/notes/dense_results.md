# Compito su patch: effetto del test-time register sulle mappe di attenzione e sulle feature delle patch (5 nov 2026)
Script `reg_dense.py`; risultati in `reg_dense_out` (Colab). Dati: Oxford-IIIT Pet test con trimap (pet / sfondo / bordo ignorato); 1400 immagini (seed 0), 400 per il probe, 1000 per la valutazione; ridimensionamento lato corto a 224 + crop centrale, uguale per immagine e maschera. Set di neuroni e soglia dagli screening: OpenCLIP-B16 blocco 6, OpenCLIP-L14 blocco 10, DINOv2-B14 blocco 8, DeiT-B16 blocco 7 (da Imagenette, seed 0). Un seed, fp32.

Due misure per condizione:
1. **Segmentazione zero-shot** dall'attenzione del CLS (media sulle head, ultimo blocco, ricalcolata dall'input dell'ultimo blocco), come nel paper: mappa sulle patch riportata a 224x224 per interpolazione bilineare; mIoU (media di fg e bg, soglia = media della mappa), accuratezza di pixel e mAP (AP per immagine, mediato). Nessun addestramento.
2. **Probe lineare** (regressione logistica fg/bg) sulle feature delle patch dopo l'ultimo blocco (LayerNorm per token senza parametri), addestrato su 400 immagini nella stessa condizione, valutato su 1000 altre.
Differenze rispetto alla baseline: bootstrap pairato sulle immagini (IC95).

## Risultati (valutazione su 1000 immagini; Δ rispetto alla baseline, IC95)
| modello | condizione | k | % img con outlier | zero-shot mIoU | Δ | zero-shot mAP | Δ | probe mIoU | Δ |
|---|---|---|---|---|---|---|---|---|---|
| OpenCLIP-B16 | baseline | 0 | 100 | 0.398 | | 0.559 | | 0.945 | |
| | zero_token | 0 | 100 | 0.397 | -0.000 [-0.001, -0.000] | 0.558 | -0.001 [-0.001, -0.000] | 0.946 | +0.001 [0.000, 0.001] |
| | **causal_k** | 5 | 0.0 | 0.497 | **+0.099 [+0.094, +0.104]** | 0.696 | **+0.138 [+0.129, +0.146]** | 0.947 | +0.002 [0.000, +0.004] |
| | rule_r0.5 | 2 | 100 | 0.374 | -0.024 [-0.026, -0.022] | 0.580 | +0.021 [+0.020, +0.023] | 0.947 | +0.001 [0.000, +0.003] |
| | data_driven_top10 | 10 | 0.0 | 0.546 | +0.148 [+0.142, +0.155] | 0.788 | +0.230 [+0.220, +0.239] | 0.948 | +0.002 [+0.001, +0.004] |
| | random_matched | 5 | 100 | 0.397 | -0.000 | 0.558 | -0.001 | 0.946 | +0.001 |
| OpenCLIP-L14 | baseline | 0 | 100 | 0.438 | | 0.602 | | 0.943 | |
| | zero_token | 0 | 100 | 0.438 | -0.000 [-0.001, +0.000] | 0.600 | -0.002 [-0.003, -0.001] | 0.943 | -0.000 |
| | **causal_k** (= top-10) | 10 | 0.4 | 0.451 | **+0.013 [+0.012, +0.014]** | 0.658 | **+0.056 [+0.053, +0.059]** | 0.943 | +0.000 [-0.000, +0.001] |
| | rule_r0.5 | 5 | 99.8 | 0.449 | +0.011 [+0.010, +0.012] | 0.651 | +0.049 [+0.046, +0.051] | 0.943 | -0.000 |
| | rule_r0.25 | 6 | 96.3 | 0.450 | +0.012 [+0.012, +0.013] | 0.654 | +0.052 [+0.049, +0.054] | 0.943 | -0.000 |
| | random_matched | 10 | 100 | 0.438 | -0.000 | 0.600 | -0.002 [-0.003, -0.001] | 0.943 | -0.000 |
| DINOv2-B14 | baseline | 0 | 100 | 0.535 | | 0.719 | | 0.966 | |
| | zero_token | 0 | 100 | 0.524 | -0.011 [-0.012, -0.010] | 0.694 | -0.025 [-0.026, -0.023] | 0.965 | -0.001 [-0.001, -0.000] |
| | **causal_k** | 5 | 0.0 | 0.669 | **+0.134 [+0.129, +0.139]** | 0.864 | **+0.145 [+0.139, +0.151]** | 0.966 | +0.000 [-0.001, +0.001] |
| | rule_r0.5 (= r0.25) | 3 | 90.3 | 0.638 | +0.103 [+0.101, +0.106] | 0.847 | +0.128 [+0.125, +0.132] | 0.967 | +0.001 [0.000, +0.002] |
| | data_driven_top10 | 10 | 0.0 | 0.728 | +0.193 [+0.187, +0.199] | 0.949 | +0.231 [+0.225, +0.236] | 0.966 | -0.000 |
| | random_matched | 5 | 100 | 0.524 | -0.011 | 0.694 | -0.025 | 0.965 | -0.001 |
| DeiT-B16 | baseline | 0 | 100 | 0.269 | | 0.434 | | 0.934 | |
| | zero_token | 0 | 100 | 0.272 | +0.004 [+0.003, +0.004] | 0.436 | +0.001 | 0.933 | -0.001 [-0.002, -0.001] |
| | **causal_k** | 50 | 0.0 | 0.327 | **+0.058 [+0.054, +0.063]** | 0.477 | **+0.043 [+0.039, +0.047]** | 0.933 | -0.002 [-0.003, -0.000] |
| | rule_r0.5 | 12 | 100 | 0.283 | +0.014 [+0.013, +0.016] | 0.448 | +0.014 | 0.934 | -0.001 [-0.001, +0.000] |
| | rule_r0.25 | 27 | 41.5 | 0.304 | +0.036 [+0.033, +0.038] | 0.463 | +0.028 | 0.934 | -0.001 [-0.002, -0.000] |
| | data_driven_top10 | 10 | 100 | 0.278 | +0.010 [+0.009, +0.011] | 0.444 | +0.010 | 0.934 | -0.001 |
| | random_matched | 50 | 100 | 0.271 | +0.002 [+0.002, +0.003] | 0.434 | -0.000 | 0.934 | -0.000 |
| DINOv2-L14 (--detect-layer -2, blocco 22) | baseline | 0 | 100 | 0.560 | | 0.816 | | 0.962 | |
| | zero_token | 0 | 100 | 0.569 | +0.009 [+0.008, +0.011] | 0.810 | -0.007 [-0.009, -0.004] | 0.961 | -0.002 [-0.002, -0.001] |
| | **causal_k** | 10 | 0.0 | 0.718 | **+0.157 [+0.151, +0.164]** | 0.939 | **+0.122 [+0.118, +0.127]** | 0.961 | -0.001 [-0.002, -0.001] |
| | rule_r0.5 | 4 | 100 | 0.640 | +0.080 [+0.076, +0.084] | 0.821 | +0.005 [+0.003, +0.007] | 0.961 | -0.002 [-0.002, -0.001] |
| | rule_r0.25 | 9 | 99.8 | 0.675 | +0.115 [+0.110, +0.121] | 0.848 | +0.032 [+0.030, +0.035] | 0.961 | -0.001 [-0.002, -0.001] |
| | data_driven_top10 | 10 | 90.0 | 0.689 | +0.129 [+0.123, +0.135] | 0.883 | +0.067 [+0.063, +0.072] | 0.961 | -0.001 [-0.002, -0.001] |
| | random_matched | 10 | 100 | 0.569 | +0.009 [+0.008, +0.011] | 0.810 | -0.007 [-0.009, -0.005] | 0.961 | -0.001 [-0.002, -0.001] |

## Lettura
- **Segmentazione zero-shot**: il registro con il set causal-k migliora mIoU e mAP su tutti i modelli (IC95 lontani da 0); guadagno grande per DINOv2-B e OpenCLIP-B, piccolo per OpenCLIP-L e DeiT. I controlli neutri (zero_token, random_matched) restano vicini alla baseline, quindi il guadagno viene dai neuroni spostati. Su DINOv2-B il solo token extra peggiora (-0.011 mIoU, -0.025 mAP): rispetto a zero_token il guadagno del causal-k è +0.145 mIoU, +0.170 mAP.
- **Probe lineare**: nessun effetto apprezzabile (|Δ| ≤ 0.002, mIoU 0.93-0.97): il probe è al tetto (con griglia 14-16 patch il massimo realistico è ~0.95-0.97) e non discrimina. Coerente con i guadagni di linear probing molto piccoli del paper.
- **Rimozione parziale**: dove il set lascia outlier (DINOv2-B r=0.5: 90% di immagini; DeiT r=0.25: 41.5%) il guadagno è parziale, in ordine con la quota di immagini ripulite. Su OpenCLIP-B la regola r=0.5 (k=2, outlier ancora al 100%) peggiora il mIoU (-0.024) ma migliora la mAP (+0.021): metriche in disaccordo, da non interpretare.
- **Set più grande o meglio scelto?** Su OpenCLIP-B e DINOv2-B il top-10 data-driven (k=10, outlier a 0%) guadagna più del causal-k (k=5): OpenCLIP-B +0.148 contro +0.099 mIoU; DINOv2-B +0.193 contro +0.134. Il causal-k è il set minimo che porta l'outlier sotto soglia, ma non è il migliore per l'attenzione. Ipotesi NON verificata: restano token con norma sotto soglia ma ancora attrattori (non misurata in questa run). Su DINOv2-L, a parità di k=10, il causal-k batte il top-10 (+0.157 contro +0.129 mIoU; mAP +0.122 contro +0.067), e il top-10 lascia il 90% di immagini con outlier; su DeiT il top-10 lascia il 100% di outlier e guadagna poco (+0.010). Quindi "più neuroni = meglio" non vale in generale: contano quali neuroni e quanti outlier restano.
- **Figure qualitative** (`figures/*_dense.png`): su DINOv2-B l'attenzione baseline è concentrata su pochi token (angolo in alto a sinistra e alcune patch isolate); con il registro si distribuisce sul soggetto. Nel pannello "register" resta un'attenzione alta sulla patch in alto a sinistra in più immagini, e la PCA delle feature cambia anche sullo sfondo: non è un effetto limitato ai soli outlier. Su DINOv2-L la baseline concentra l'attenzione su un solo token isolato (angolo o sfondo) e con il registro l'attenzione segue il soggetto; il token isolato non resta.

## Confronto con il paper (cautela)
Il paper (Jiang et al.) riporta segmentazione zero-shot su ImageNet-Segmentation (4276 immagini): DINOv2-L 38.3 → 38.9 mIoU, OpenCLIP 34.7 → 40.0. Il nostro protocollo è diverso (Pets, due classi, soglia sulla media della mappa, 1000 immagini): la direzione per OpenCLIP-B coincide (+0.099 in nostra scala), l'entità non è confrontabile. Il guadagno di DINOv2 che otteniamo (+0.134 per B/14, +0.157 per L/14 in mIoU) è molto più grande di quello riportato per L/14 (+0.6 punti): non lo presentiamo come riproduzione, e le cause (soglia sulla media, dataset più semplice, attenzione baseline dominata da pochi token) non sono verificate.

## Limiti
Un solo dataset e due classi; un seed di calibrazione; un solo sottoinsieme di immagini; soglia di binarizzazione fissa (media della mappa); il probe è al tetto; set e soglia calibrati su Imagenette; modelli senza CLS attention ricalcolabile esclusi (SigLIP, EVA02); nessun compito di profondità o di object discovery (LOST) come nel paper.

## Secondo sottoinsieme di immagini, soglie alternative e norma residua (5 nov, pomeriggio) — `reg_dense_s1` (`--data-seed 1`)
Stesso protocollo, altre 1400 immagini di Pets (estrazione indipendente: si sovrappone in parte con la prima, 1400 su 3669), 400 per il probe e 1000 per la valutazione. Set e soglie invariati (dagli screening). DINOv2-L completato (stessa cartella).

**Stabilità** (Δ zero-shot mIoU del causal-k rispetto alla baseline, seed 0 → seed 1): OpenCLIP-B +0.099 → +0.094; DINOv2-B +0.134 → +0.133; OpenCLIP-L +0.013 → +0.013; DeiT +0.058 → +0.055. Δ mAP: +0.138 → +0.134; +0.145 → +0.144; +0.056 → +0.058; +0.043 → +0.042. Probe lineare invariato (|Δ| ≤ 0.002 su entrambi). Le differenze tra i due sottoinsiemi sono ≤ 0.009. Limite: i sottoinsiemi non sono disgiunti.

**Dipendenza dalla soglia di binarizzazione** (Δ mIoU del causal-k, seed 1; media della mappa / Otsu per immagine / top 30% dei pixel):
| modello | soglia media (principale) | Otsu | top 30% |
|---|---|---|---|
| OpenCLIP-B16 | +0.094 | +0.146 | +0.033 |
| DINOv2-B14 | +0.133 | +0.290 | +0.040 |
| OpenCLIP-L14 | +0.013 | +0.028 | +0.013 |
| DeiT-B16 | +0.055 | +0.025 | +0.035 |
Il segno è positivo con tutte e tre le soglie, ma l'entità dipende molto dalla soglia (DINOv2-B: da +0.040 a +0.290). Le cifre di mIoU vanno quindi presentate con la soglia usata e accompagnate dalla mAP, che non dipende dalla soglia (Δ mAP: +0.134, +0.144, +0.058, +0.042).

**Norma residua e attenzione** (seed 1; norma al blocco di rilevamento; massa di attenzione del CLS sulle 3 patch a norma più alta, uniforme = 3/P ≈ 0.012-0.015):
| modello | baseline: max/mediana · massa top-3 | causal-k: max/mediana · massa | top-10 data-driven: max/mediana · massa | rule_r0.5: max/mediana · massa |
|---|---|---|---|---|
| OpenCLIP-B16 | 31.7 · 0.319 | 2.89 · 0.073 | 1.37 · 0.048 | 14.1 · 0.453 |
| DINOv2-B14 | 56.8 · 0.335 | 1.98 · 0.052 | 1.32 · 0.026 | 7.35 · 0.215 |
| OpenCLIP-L14 | 19.6 · 0.083 | 2.40 · 0.030 | (= causal-k) | 4.70 · 0.041 |
| DeiT-B16 | 6.56 · 0.310 | 1.36 · 0.041 | 4.14 · 0.369 | 3.63 · 0.377 |
- Nelle baseline le 3 patch a norma più alta ricevono il 31-34% dell'attenzione del CLS per OpenCLIP-B, DINOv2-B e DeiT (circa 20 volte l'uniforme), ma solo l'8% per OpenCLIP-L. L'ordine dei guadagni (DINOv2-B +0.133, OpenCLIP-B +0.094, DeiT +0.055, OpenCLIP-L +0.013) è coerente con questa quota, ma non strettamente monotono (DeiT ha una massa simile e un guadagno minore): è una spiegazione plausibile, non provata.
- Dopo il causal-k il rapporto massimo/mediana scende a 1.4-2.9 e la massa sulle 3 patch a norma più alta a 0.03-0.07 (da 0.08-0.34).
- Sul punto del top-10: su OpenCLIP-B e DINOv2-B il top-10 data-driven lascia una norma residua più bassa del causal-k (max/mediana 1.37 contro 2.89; 1.32 contro 1.98) e una massa più bassa (0.048 contro 0.073; 0.026 contro 0.052), e ha il guadagno maggiore. Coerente con l'ipotesi che dopo il causal-k restino token con norma sotto soglia ancora attrattori; è una correlazione su 2 modelli, non una prova causale.
- La regola r=0.5 che non rimuove gli outlier (OpenCLIP-B, DeiT) aumenta la massa sulle patch a norma alta (0.45 contro 0.32; 0.38 contro 0.31), cioè sposta l'attenzione verso i token che restano.

**DINOv2-L14 sul secondo sottoinsieme** (seed 1; tra parentesi seed 0): causal-k (k=10) Δ mIoU +0.156 [+0.149, +0.163] (+0.157), Δ mAP +0.121 (+0.122); top-10 data-driven +0.128 (+0.129), outlier residui nell'89% delle immagini; rule_r0.25 +0.113 (+0.115); rule_r0.5 +0.079 (+0.080); zero_token e random +0.009 (mIoU), -0.008 (mAP); probe 0.958-0.960, nessun effetto. Soglie alternative (causal-k): Otsu +0.325, top 30% +0.026 (come per gli altri modelli, il segno è positivo, l'entità dipende dalla soglia). Norma residua: baseline max/mediana 11.0, massa sulle 3 patch a norma più alta 0.391 (uniforme 0.012); causal-k 1.33 e 0.022; top-10 3.42 e 0.051; rule_r0.25 6.06 e 0.093; rule_r0.5 8.19 e 0.188.

**Relazione tra norma residua e guadagno, dentro ogni modello** (seed 1; set = causal-k, regole, top-10; senza baseline e controlli neutri): ordinando i set per rapporto massimo/mediana residuo, l'ordine dei guadagni di mIoU è esattamente inverso in tutti e 5 i modelli (Spearman -1.00 con n=3-4 set per modello; con la massa di attenzione sulle 3 patch: -1.00 in 4 modelli e -0.80 su DeiT). Esempi: OpenCLIP-B top-10 (1.37) +0.140 > causal-k (2.89) +0.094 > r=0.5 (14.1) -0.024; DINOv2-L causal-k (1.33) +0.156 > top-10 (3.42) +0.128 > r=0.25 (6.06) +0.113 > r=0.5 (8.19) +0.079. Con 3-4 set per modello è un'osservazione descrittiva, non un test; su OpenCLIP-L i guadagni sono quasi uguali (0.012-0.013) e l'ordine non è informativo. Messo insieme tra modelli il legame con la massa di attenzione è debole (Spearman -0.44, n=17): i modelli differiscono per altri motivi.
Lettura: il guadagno sulle mappe dipende da quanto della norma anomala resta dopo l'intervento, non dal numero di neuroni spostati. Il set minimo del causal-k (soglia sul solo successo) può quindi lasciare un guadagno sul tavolo (OpenCLIP-B, DINOv2-B) o essere il migliore (DINOv2-L, DeiT).
