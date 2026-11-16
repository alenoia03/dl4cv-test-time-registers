# Punteggio outlier contro guadagno, con più modelli (idea 5 di Gaia; 16 nov 2026)

Script: `reg_ext.py` (screening + compito su patch per modelli nuovi), `outlier_vs_gain.py` (analisi). Dati: `reg_ext_out/` (Colab), `reg_dense_s1/` (5 modelli precedenti). Colab, timm 1.0.x / open_clip.

## Domanda
La quantità di outlier presente prima dell'intervento (o rimossa dal set causal-k) prevede il guadagno del registro test-time sulla segmentazione zero-shot, tra modelli? E dentro un modello, i set che lasciano meno norma residua guadagnano di più?

## Protocollo
- Modelli nuovi: DeiT-S/16, DeiT-III-B/16, DeiT-III-L/16, DINO-B/16 (timm `vit_base_patch16_224.dino`), ViT-B/16 augreg (in21k→in1k), CLIP OpenAI B/16 e L/14 (open_clip `openai`). Tutti a 224 px.
- Per ogni modello: scan della regola outlier su ogni blocco; blocco di rilevamento = blocco segnalato col rapporto mediano massimo (come `final_table.md`); screening completo a quel blocco (Imagenette, 500 immagini di calibrazione, 100 held-out, seed 0, soglia automatica); compito Pets con `--data-seed 1` (stesso sottoinsieme di `reg_dense_s1`; 400 immagini per il probe, 1000 di valutazione). Misure come `dense_results.md`: segmentazione zero-shot da attenzione CLS (mIoU con soglia = media della mappa, mAP), probe lineare, residuo (max/mediana della norma delle patch al blocco di rilevamento; massa di attenzione CLS sulle 3 patch a norma più alta).
- Gli IC95 per ogni Δ sono nei JSON (`d_zs_miou_ci95` ecc.), non riportati qui.
- Nota di tracciabilità: i JSON di `reg_dense_s1` contengono i campi `residual` e le soglie alternative, ma il `reg_dense.py` presente nella cartella e nel repo (18869 byte, 10 nov) non li produce: il codice che li ha generati non è tracciato. `reg_ext.py` calcola `residual` con la stessa definizione (controllo su DINOv2-B: max/mediana 56.76 contro 56.75, massa 0.333 contro 0.335 su due sottoinsiemi diversi). Per il report va citato `reg_ext.py`.

## Esiti dello screening dei modelli nuovi
| modello | esito | blocco | rapporto mediano / D di Ashman | soglia | patch sopra soglia | k causal-k (layer) | successo causal-k held-out |
|---|---|---|---|---|---|---|---|
| DeiT-S/16 | outlier | 5 | 3.26 / 4.65 | 35.3 | 2.90% | 15 (0,3,4,5) | 1.00 |
| ViT-B/16 augreg | outlier | 6 | 7.97 / 10.08 | 34.7 | 2.07% | 20 (3,4,5,6) | 1.00 |
| CLIP OpenAI B/16 | outlier | 7 | 17.57 / 8.29 | 14.9 | 5.14% | 15 (4,5,6,7) | 1.00 |
| CLIP OpenAI L/14 | outlier | 12 | 25.01 / 10.43 | 33.0 | 0.96% | 15 (11,12) | 1.00 |
| DeiT-III-B/16 | rilevato ma non valido | 10 | 1.94 / 4.01 | 477.7 | 20.0% | 100 (0-9, tetto k_max) | 0.24 (target 0.95 non raggiunto) |
| DINO-B/16 | no_outliers | - | D massimo 2.91 | - | - | - | - |
| DeiT-III-L/16 | no_outliers | - | D massimo 3.82 | - | - | - | - |

Il 20% di patch sopra soglia, il rapporto debole e il causal-k che non raggiunge il target a k=100 indicano che DeiT-III-B non ha outlier sparsi riproducibili con lo spostamento di neuroni. Nella run il suo `ext_summary.md` è stato sovrascritto da una seconda esecuzione (bug di log, già corretto in `reg_ext.py`); i valori sopra sono letti dai JSON di screening.

## Compito su patch, modelli nuovi (Δ rispetto alla baseline del modello; baseline in parentesi)
| modello | condizione | k | % img con outlier dopo | Δ mIoU zero-shot | Δ mAP zero-shot | Δ probe | max/mediana | massa att. top-3 |
|---|---|---|---|---|---|---|---|---|
| deit-S16 | baseline | 0 | 100.0 | (0.280) | (0.445) | (0.947) | 5.16 | 0.186 |
| deit-S16 | zero_token | 0 | 100.0 | +0.004 | +0.004 | +0.000 | 5.22 | 0.180 |
| deit-S16 | causal_k | 15 | 0.0 | +0.056 | +0.044 | +0.001 | 1.37 | 0.016 |
| deit-S16 | rule_r0.5 | 4 | 98.8 | +0.021 | +0.022 | +0.001 | 3.05 | 0.144 |
| deit-S16 | rule_r0.25 | 10 | 13.7 | +0.042 | +0.039 | +0.001 | 1.55 | 0.085 |
| deit-S16 | random_matched | 15 | 100.0 | +0.002 | +0.003 | +0.001 | 5.24 | 0.181 |
| augreg-B16 | baseline | 0 | 100.0 | (0.391) | (0.579) | (0.940) | 9.17 | 0.425 |
| augreg-B16 | zero_token | 0 | 100.0 | -0.000 | -0.001 | +0.001 | 9.16 | 0.421 |
| augreg-B16 | causal_k | 20 | 0.0 | +0.062 | +0.058 | -0.001 | 1.97 | 0.235 |
| augreg-B16 | rule_r0.5 | 8 | 100.0 | -0.003 | +0.008 | +0.001 | 4.67 | 0.436 |
| augreg-B16 | rule_r0.25 | 19 | 4.7 | +0.048 | +0.050 | -0.001 | 2.15 | 0.281 |
| augreg-B16 | data_driven_top10 | 10 | 100.0 | +0.013 | +0.014 | +0.000 | 3.99 | 0.377 |
| augreg-B16 | random_matched | 20 | 100.0 | +0.000 | +0.000 | +0.001 | 9.14 | 0.422 |
| clip-B16-openai | baseline | 0 | 100.0 | (0.349) | (0.545) | (0.945) | 22.76 | 0.334 |
| clip-B16-openai | zero_token | 0 | 100.0 | -0.002 | +0.002 | +0.000 | 22.77 | 0.285 |
| clip-B16-openai | causal_k | 15 | 0.0 | +0.133 | +0.148 | +0.003 | 1.56 | 0.020 |
| clip-B16-openai | rule_r0.5 | 3 | 100.0 | -0.014 | +0.006 | +0.002 | 13.88 | 0.389 |
| clip-B16-openai | rule_r0.25 | 8 | 99.6 | -0.028 | +0.038 | +0.003 | 6.21 | 0.516 |
| clip-B16-openai | data_driven_top10 | 10 | 21.3 | -0.025 | +0.032 | +0.001 | 3.38 | 0.461 |
| clip-B16-openai | random_matched | 15 | 100.0 | -0.002 | +0.001 | -0.000 | 22.79 | 0.284 |
| clip-L14-openai | baseline | 0 | 100.0 | (0.403) | (0.584) | (0.937) | 29.24 | 0.315 |
| clip-L14-openai | zero_token | 0 | 100.0 | +0.000 | +0.000 | -0.000 | 29.29 | 0.313 |
| clip-L14-openai | causal_k | 15 | 0.0 | +0.064 | +0.062 | +0.000 | 2.31 | 0.018 |
| clip-L14-openai | rule_r0.5 | 4 | 100.0 | +0.013 | +0.004 | +0.000 | 15.71 | 0.262 |
| clip-L14-openai | rule_r0.25 | 10 | 97.0 | +0.022 | +0.007 | +0.001 | 6.22 | 0.187 |
| clip-L14-openai | random_matched | 15 | 100.0 | +0.000 | -0.000 | -0.000 | 29.29 | 0.313 |
| deit3-B16 | baseline | 0 | 100.0 | (0.319) | (0.454) | (0.931) | 2.37 | 0.050 |
| deit3-B16 | zero_token | 0 | 100.0 | +0.000 | -0.001 | +0.014 | 2.60 | 0.057 |
| deit3-B16 | causal_k | 100 | 29.1 | +0.161 | +0.209 | +0.022 | 1.58 | 0.039 |
| deit3-B16 | rule_r0.5 | 2 | 100.0 | +0.018 | +0.018 | +0.015 | 2.04 | 0.062 |
| deit3-B16 | rule_r0.25 | 10 | 72.2 | +0.053 | +0.058 | +0.015 | 1.74 | 0.051 |
| deit3-B16 | random_matched | 100 | 100.0 | +0.000 | -0.001 | +0.013 | 2.58 | 0.056 |

## Analisi tra modelli e dentro i modelli (9 modelli: i 5 precedenti + DeiT-S, augreg-B, CLIP OpenAI B e L; DeiT-III-B escluso)
Criterio di inclusione: il set causal-k raggiunge il successo 0.95 nel test causale. Il criterio è stato fissato dopo aver visto i dati di DeiT-III-B: va dichiarato così nel report.

## A. Between models: baseline score vs gain of the causal-k set
| model | baseline max/median | baseline attention mass (3 top patches) | mass removed by causal-k | gain mIoU | gain mAP |
|---|---|---|---|---|---|
| deit-B16 | 6.56 | 0.310 | 0.270 | +0.055 | +0.042 |
| dinov2-B14 | 56.75 | 0.335 | 0.282 | +0.133 | +0.144 |
| dinov2-L14 | 11.03 | 0.391 | 0.369 | +0.156 | +0.121 |
| openclip-B16 | 31.68 | 0.319 | 0.245 | +0.094 | +0.134 |
| openclip-L14 | 19.61 | 0.083 | 0.053 | +0.013 | +0.058 |
| augreg-B16 | 9.17 | 0.425 | 0.190 | +0.062 | +0.058 |
| clip-B16-openai | 22.76 | 0.334 | 0.315 | +0.133 | +0.148 |
| clip-L14-openai | 29.24 | 0.315 | 0.297 | +0.064 | +0.062 |
| deit-S16 | 5.16 | 0.186 | 0.170 | +0.056 | +0.044 |

| score | outcome | Spearman | Pearson | perm. p | leave-one-model-out Spearman (min..max) |
|---|---|---|---|---|---|
| baseline max/median (log) | gain mIoU | +0.48 | +0.34 | 0.196 | +0.36..+0.69 |
| baseline max/median (log) | gain mAP | +0.78 | +0.68 | 0.018 | +0.71..+0.86 |
| baseline attention mass | gain mIoU | +0.72 | +0.64 | 0.037 | +0.60..+0.95 |
| baseline attention mass | gain mAP | +0.57 | +0.39 | 0.119 | +0.45..+0.74 |
| mass removed by causal-k | gain mIoU | +0.83 | +0.83 | 0.009 | +0.76..+0.93 |
| mass removed by causal-k | gain mAP | +0.60 | +0.55 | 0.095 | +0.50..+0.71 |

n = 9 models. Permutation p-values (exact for n <= 8, Monte Carlo above); 6 score x outcome combinations are shown (no correction for multiple comparisons).

## B. Within models: sets of the same model, residual score vs gain
| model | sets | Spearman(max/median, gain mIoU) | Spearman(mass, gain mIoU) | Spearman(max/median, gain mAP) | Spearman(mass, gain mAP) |
|---|---|---|---|---|---|
| deit-B16 | 4 (causal_k, rule_r0.5, rule_r0.25, data_driven_top10) | -1.00 | -0.80 | -1.00 | -0.80 |
| dinov2-B14 | 3 (causal_k, rule_r0.5, data_driven_top10) | -1.00 | -1.00 | -1.00 | -1.00 |
| dinov2-L14 | 4 (causal_k, rule_r0.5, rule_r0.25, data_driven_top10) | -1.00 | -1.00 | -1.00 | -1.00 |
| openclip-B16 | 3 (causal_k, rule_r0.5, data_driven_top10) | -1.00 | -1.00 | -1.00 | -1.00 |
| openclip-L14 | 3 (causal_k, rule_r0.5, rule_r0.25) | -1.00 | -1.00 | -1.00 | -1.00 |
| augreg-B16 | 4 (causal_k, rule_r0.5, rule_r0.25, data_driven_top10) | -1.00 | -1.00 | -1.00 | -1.00 |
| clip-B16-openai | 4 (causal_k, rule_r0.5, rule_r0.25, data_driven_top10) | -0.40 | -1.00 | -0.80 | -0.20 |
| clip-L14-openai | 3 (causal_k, rule_r0.5, rule_r0.25) | -1.00 | -1.00 | -1.00 | -1.00 |
| deit-S16 | 3 (causal_k, rule_r0.5, rule_r0.25) | -1.00 | -1.00 | -1.00 | -1.00 |

| points used | n | score | outcome | pooled Spearman (model means removed) | pooled Pearson (model means removed) |
|---|---|---|---|---|---|
| sets (no neutral conditions) | 31 | log max/median | gain mIoU | -0.85 | -0.84 |
| sets (no neutral conditions) | 31 | log max/median | gain mAP | -0.86 | -0.88 |
| sets (no neutral conditions) | 31 | attention mass | gain mIoU | -0.94 | -0.92 |
| sets (no neutral conditions) | 31 | attention mass | gain mAP | -0.84 | -0.81 |
| sets + zero_token + random_matched | 49 | log max/median | gain mIoU | -0.80 | -0.84 |
| sets + zero_token + random_matched | 49 | log max/median | gain mAP | -0.93 | -0.91 |
| sets + zero_token + random_matched | 49 | attention mass | gain mIoU | -0.90 | -0.89 |
| sets + zero_token + random_matched | 49 | attention mass | gain mAP | -0.71 | -0.75 |

Within a model the sets differ by k and by which neurons; the pooled correlation removes between-model differences. Points are not independent (same images, same baseline).

## Sensibilità: con DeiT-III-B incluso (10 modelli)
DeiT-III-B ha baseline max/mediana 2.37, massa 0.050, causal-k a k=100 e guadagno +0.161 mIoU / +0.209 mAP, quindi è un punto fuori dalla relazione.

## A. Between models: baseline score vs gain of the causal-k set
| model | baseline max/median | baseline attention mass (3 top patches) | mass removed by causal-k | gain mIoU | gain mAP |
|---|---|---|---|---|---|
| deit-B16 | 6.56 | 0.310 | 0.270 | +0.055 | +0.042 |
| dinov2-B14 | 56.75 | 0.335 | 0.282 | +0.133 | +0.144 |
| dinov2-L14 | 11.03 | 0.391 | 0.369 | +0.156 | +0.121 |
| openclip-B16 | 31.68 | 0.319 | 0.245 | +0.094 | +0.134 |
| openclip-L14 | 19.61 | 0.083 | 0.053 | +0.013 | +0.058 |
| augreg-B16 | 9.17 | 0.425 | 0.190 | +0.062 | +0.058 |
| clip-B16-openai | 22.76 | 0.334 | 0.315 | +0.133 | +0.148 |
| clip-L14-openai | 29.24 | 0.315 | 0.297 | +0.064 | +0.062 |
| deit-S16 | 5.16 | 0.186 | 0.170 | +0.056 | +0.044 |
| deit3-B16 | 2.37 | 0.050 | 0.012 | +0.161 | +0.209 |

| score | outcome | Spearman | Pearson | perm. p | leave-one-model-out Spearman (min..max) |
|---|---|---|---|---|---|
| baseline max/median (log) | gain mIoU | +0.08 | -0.07 | 0.838 | -0.05..+0.48 |
| baseline max/median (log) | gain mAP | +0.30 | -0.02 | 0.413 | +0.20..+0.78 |
| baseline attention mass | gain mIoU | +0.25 | +0.14 | 0.491 | +0.12..+0.72 |
| baseline attention mass | gain mAP | +0.14 | -0.19 | 0.708 | +0.02..+0.57 |
| mass removed by causal-k | gain mIoU | +0.33 | +0.26 | 0.350 | +0.23..+0.83 |
| mass removed by causal-k | gain mAP | +0.16 | -0.11 | 0.659 | +0.05..+0.60 |

n = 10 models. Permutation p-values (exact for n <= 8, Monte Carlo above); 6 score x outcome combinations are shown (no correction for multiple comparisons).

| points used | n | score | outcome | pooled Spearman (model means removed) | pooled Pearson (model means removed) |
|---|---|---|---|---|---|
| sets (no neutral conditions) | 34 | log max/median | gain mIoU | -0.79 | -0.77 |
| sets (no neutral conditions) | 34 | log max/median | gain mAP | -0.79 | -0.77 |
| sets (no neutral conditions) | 34 | attention mass | gain mIoU | -0.88 | -0.84 |
| sets (no neutral conditions) | 34 | attention mass | gain mAP | -0.78 | -0.70 |
| sets + zero_token + random_matched | 54 | log max/median | gain mIoU | -0.76 | -0.79 |
| sets + zero_token + random_matched | 54 | log max/median | gain mAP | -0.88 | -0.84 |
| sets + zero_token + random_matched | 54 | attention mass | gain mIoU | -0.83 | -0.83 |
| sets + zero_token + random_matched | 54 | attention mass | gain mAP | -0.66 | -0.68 |

## Lettura (solo ciò che i dati mostrano)
- Tra modelli la relazione tra punteggio baseline e guadagno NON è robusta. Con 9 modelli: massa baseline contro Δ mIoU Spearman +0.72 (p 0.037), max/mediana contro Δ mAP +0.78 (p 0.018), massa rimossa dal causal-k contro Δ mIoU +0.83 (p 0.009); leave-one-out tutti positivi. Con 5 modelli il valore era +1.00 (massa baseline, mIoU): è sceso con più modelli. Con DeiT-III-B incluso le stesse quantità vanno a +0.25, +0.30 e +0.33, tutte non significative. La differenza dipende da un solo punto, e l'esclusione è stata decisa dopo averlo visto: non si può presentare il risultato a 9 modelli come conferma. Sono inoltre 6 combinazioni punteggio x esito senza correzione per confronti multipli.
- Né il rapporto max/mediana né la massa baseline ordinano in modo coerente i modelli per entrambe le misure di guadagno (mIoU e mAP danno ordini diversi tra modelli; mAP non dipende dalla soglia di binarizzazione).
- Dentro un modello l'osservazione è più stabile: in 8 modelli su 9 (esclusi i DeiT-III) l'ordine dei set per norma residua è l'inverso dell'ordine dei guadagni (Spearman -1.00 per max/mediana e mIoU). L'eccezione è CLIP OpenAI B/16 (max/mediana -0.40 con mIoU; massa -0.20 con mAP): i set `rule_r0.25` e top-10 hanno Δ mIoU negativo (-0.028, -0.025) ma Δ mAP positivo, e la massa sulle patch rimaste sale (0.516 e 0.461 contro 0.334 della baseline). Messi insieme, tolta la media di modello, i Spearman sono tra -0.84 e -0.94 su 31 set (9 modelli) e tra -0.78 e -0.88 su 34 (con DeiT-III-B); i punti non sono indipendenti (stesse immagini, stessa baseline).
- Quindi, in base ai dati: quanto outlier resta dopo l'intervento ordina i set dentro un modello; quanto ce n'era prima non prevede in modo affidabile il guadagno tra modelli.

## Limiti / cosa NON è stato testato
- 9-10 modelli, un solo dataset (Pets, 2 classi), un solo sottoinsieme di immagini (data-seed 1), un seed di calibrazione; set e soglie da Imagenette.
- Modelli senza CLS attention ricalcolabile (SigLIP, EVA02-L) non inclusi; DINOv2-S, EVA02-B, MAE, DINO-B/16 e DeiT-III-L non hanno outlier (nessun set da testare): il caso "nessun outlier, nessun guadagno" non è misurato come punto dell'analisi.
- Il guadagno di mIoU dipende dalla soglia di binarizzazione (media della mappa); non rieseguito con Otsu/top-30% per i modelli nuovi.
- Né correzione per confronti multipli né modello a effetti misti. Il p-value di permutazione è esatto per n <= 8 e Monte Carlo (20000 permutazioni, seed 0) per n > 8.
- Il criterio di inclusione (successo causale 0.95) è stato fissato dopo aver visto DeiT-III-B.
