# Danno collaterale del test-time register: risultati (3 nov 2026)

Fonte: `reg_collateral_out2/` (script `reg_collateral.py` v3, set di neuroni da `reg_screen_out/` con hook corretto `out_proj_input`).
Dati: 1000 immagini Imagenette val (10 classi ImageNet), seed 0. CLIP-like: zero-shot 1000-way (7 template). DINOv2: k-NN (k=20) sul CLS, 1000 immagini train.
Δacc = differenza vs baseline, IC bootstrap 95% appaiato. Nessuna correzione per confronti multipli (~35 intervalli). I numeri di 4 modelli su 5 sono identici a una run precedente (riproducibili).
PRELIMINARE: 5 modelli, un solo seed, un solo dataset di 10 classi; non dice nulla sulla novità del lavoro (NON verificata).

## Insieme `causal_k` (k più piccolo che sposta gli outlier sul 95% delle immagini di calibrazione)
| modello | k (layer) | acc base | Δacc [IC95] | coseno medio/min | immagini con outlier residuo | token zero da solo (Δacc) | casuali stesso k (Δacc) |
|---|---|---|---|---|---|---|---|
| OpenCLIP B/16 | 3 (6) | 0.788 | -0.004 [-0.014, +0.006] | 0.986 / 0.954 | 0% | +0.001 | +0.002 |
| OpenCLIP L/14 | 5 (10) | 0.822 | +0.001 [-0.005, +0.007] | 0.995 / 0.965 | 5.7% | +0.003 | +0.003 |
| SigLIP B/16 | 7 (5) | 0.818 | +0.001 [-0.008, +0.010] | 0.993 / 0.958 | 0% | -0.003 | +0.001 |
| EVA02-CLIP L/14 | 20 (11 layer, 4-17) | 0.861 | -0.009 [-0.022, +0.004] | 0.982 / 0.914 | 0% | -0.001 | -0.003 |
| DINOv2 B/14 (k-NN, al tetto 0.999) | 7 (8) | 0.999 | 0.000 | 0.985 / 0.939 | 0% | 0.000 | 0.000 |

## Insieme solo-pesi `weights_top200` (nessun dato, top-200 neuroni per score dei pesi)
| modello | Δacc [IC95] | coseno medio/min | outlier residuo |
|---|---|---|---|
| OpenCLIP B/16 | -0.032 [-0.048, -0.015] | 0.900 / 0.682 | 0% |
| OpenCLIP L/14 | -0.003 [-0.011, +0.004] | 0.994 / 0.975 | 0% |
| SigLIP B/16 | -0.011 [-0.025, +0.003] | 0.961 / 0.848 | 0% |
| EVA02-CLIP L/14 | -0.019 [-0.034, -0.004] | 0.920 / 0.751 | 1.4% |
| DINOv2 B/14 | -0.001 [-0.003, 0.000] | 0.928 / 0.646 | 0% |

Lettura: con `causal_k` nessun danno rilevabile (IC ampi circa ±1 punto, EVA02-L ±1.3); i soli pesi costano di più (Δ negativo in tutti i 4 modelli CLIP, significativo su B/16 ed EVA02-L, coseno più basso). Altre righe: `rule_r0.5` fallisce quasi sempre (outlier ancora presenti: B/16 100%, EVA02-L 91%, DINOv2 99.5%); `rule_r0.25` su EVA02-L: Δ -0.014 [-0.026, -0.002]; `data_driven_top10` EVA02-L: 22% di outlier residui.

## Attenzione (ultimo blocco, query CLS, media sulle teste, 64 immagini; EVA02 non supportato)
| modello | massa su patch outlier (baseline) | massa sulle STESSE posizioni con registro | massa sul token registro |
|---|---|---|---|
| OpenCLIP B/16 | 0.265 | 0.240 | 0.031 |
| OpenCLIP L/14 | 0.061 | 0.029 | 0.028 |
| SigLIP B/16 | 0.392 | 0.260 | 0.115 |
| DINOv2 B/14 | 0.100 | 0.007 | 0.195 |
Osservazione (non spiegata): in B/16 e SigLIP l'attenzione resta in gran parte sulle posizioni degli ex-outlier anche se la loro norma scende; il registro riceve poca attenzione. Solo DINOv2 sposta l'attenzione sul registro.

## Limiti
- Imagenette: 10 classi (DINOv2 k-NN al tetto: vale solo il coseno). Soglia e set vengono dallo screening, non da questi dati.
- EVA02-L: rilevamento degli outlier debole (rapporto mediano 1.22, Ashman D 2.1, solo regola della valle); dopo il registro la norma massima media resta alta (355 vs 539).
- Un seed, fp32, T4. Nessuna correzione per confronti multipli.

## SigLIP-B16: set da 7 neuroni (soglia 150) vs set da 15 neuroni (soglia 121)
Stessi 1000 immagini, stessi prompt, 1 seed. Il set da 15 viene da `reg_thr_120` (vedi `robustness_pets.md`: k dipende dalla soglia). Baseline, zero_token e weights_top200 sono identici nelle due run (controllo di coerenza).

| condizione | k | layer | acc | Δacc [IC95 bootstrap] | coseno medio (min) | media norma massima patch | massa attenzione sul registro | massa su vecchie posizioni outlier |
|---|---|---|---|---|---|---|---|---|
| baseline | 0 | - | 0.818 | - | 1.000 | 224.4 | - | 0.39-0.40 |
| causal_k, thr 150 | 7 | 5 | 0.819 | +0.001 [-0.008, +0.010] | 0.9925 (0.958) | 126.6 | 0.115 | 0.260 |
| causal_k, thr 121 | 15 | 4,5 | 0.811 | -0.007 [-0.020, +0.005] | 0.9727 (0.906) | 83.5 | 0.281 | 0.090 |
| random matched (k=15) | 15 | 4,5 | 0.821 | +0.003 [-0.003, +0.009] | 0.9987 (0.976) | 225.0 | - | - |

- Accuratezza: in entrambi i casi l'IC include 0; con 1000 immagini e 10 classi non distinguiamo i due set.
- Deriva delle feature: il set da 15 è più invasivo (coseno 0.973 vs 0.993), ma resta ben sopra il minimo di weights_top200 (0.961).
- Attenzione (64 immagini, una run): col set da 7 la massa sulle vecchie posizioni degli outlier resta 0.26 e sul registro solo 0.115; col set da 15 il registro raccoglie 0.281 e le vecchie posizioni 0.090. Interpretazione NON verificata: a soglia 150 il set da 7 sposta solo parte del meccanismo di attenzione, perché token con norma sotto 150 continuano ad attrarre attenzione.
- `pct_images_with_outlier` di rule_r0.5 e data_driven_top10 dipende dalla soglia usata nella valutazione (35.6% → 99.8% e 0% → 4.6%): non è confrontabile tra le due run.
- Limiti: un seed, 10 classi, una sola metrica di accuratezza.
