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

## DINOv2-L (rilevamento sul penultimo blocco, set da `reg_dinov2L_det2`: soglia 132.6, k=10 nel blocco 17)
k-NN (k=20) sul CLS, 1000 immagini Imagenette val (10 classi: tetto), un seed. Le norme delle patch sono misurate sul blocco 22 (quello della soglia).
| condizione | k | acc | coseno medio (min) | % immagini con outlier | media norma massima patch | norma del token extra |
|---|---|---|---|---|---|---|
| baseline | 0 | 0.999 | 1.000 | 100 | 567 | - |
| token zero (senza neuroni) | 0 | 0.998 | 0.982 (0.878) | 100 | 555 | 46 |
| causal_k | 10 | 0.998 | 0.985 (0.905) | **0** | **68** | 532 |
| rule r=0.5 | 4 | 0.998 | 0.980 (0.873) | 100 | 393 | 410 |
| rule r=0.25 | 9 | 0.998 | 0.981 (0.891) | 99.7 | 288 | 485 |
| data-driven top-10 | 10 | 0.998 | 0.985 (0.903) | 91.6 | 171 | 513 |
| solo pesi top-200 (align_top20, blocchi 6-18) | 200 | 0.998 | 0.981 (0.891) | 0 | 68 | 522 |
| random matched | 10 | 0.998 | 0.982 (0.876) | 100 | 555 | 46 |
- L'accuratezza k-NN è al tetto (0.999 → 0.998 in tutte le condizioni, anche con solo il token zero): non discrimina. Ha informazione solo il coseno.
- Il coseno col baseline è quasi lo stesso nei controlli (token zero 0.982, random 0.982) e con causal_k (0.985): la deriva è dominata dall'aggiunta del token extra, non dallo spostamento dei neuroni. Non misuriamo qui se il token extra da solo sia un danno rilevante.
- Il set solo-pesi da 200 neuroni rimuove gli outlier tanto quanto causal_k (0% immagini con outlier, norma massima 68) senza danno aggiuntivo rispetto al controllo token zero (coseno 0.981): su DINOv2-L i soli pesi bastano con k grande (diverso dagli altri modelli; un modello, un seed).
- Attenzione del CLS all'ultimo blocco (64 immagini): massa sulle patch outlier nel baseline 0.344; col registro 0.329 va sul token extra e 0.0004 resta sulle vecchie posizioni degli outlier (0.0 sulle patch outlier residue).

## DeiT-B16 (rilevamento sul blocco 7, set da `reg_deit_det7`: soglia 97.7, k=50 nei blocchi 0, 4, 5, 6, 7)
k-NN (k=20) sul CLS, 1000 immagini Imagenette val (tetto), un seed. Norme delle patch sul blocco 7.
| condizione | k | acc | coseno medio (min) | % immagini con outlier | media norma massima patch | norma del token extra |
|---|---|---|---|---|---|---|
| baseline | 0 | 0.999 | 1.000 | 100 | 305 | - |
| token zero | 0 | 0.999 | 0.997 (0.976) | 100 | 304 | 40 |
| causal_k | 50 | 0.998 | **0.980 (0.834)** | **0** | **62** | 331 |
| rule r=0.5 | 12 | 0.999 | 0.994 (0.975) | 100 | 170 | 218 |
| rule r=0.25 | 27 | 0.998 | 0.991 (0.966) | 45.6 | 97 | 290 |
| data-driven top-10 | 10 | 0.999 | 0.995 (0.976) | 100 | 194 | 198 |
| solo pesi top-200 (max_entry, blocchi 0-7) | 200 | 0.998 | 0.982 (**0.612**) | 0 | 61 | 343 |
| random matched (k=50) | 50 | 0.999 | 0.997 (0.979) | 100 | 304 | 40 |
- Accuratezza al tetto: non discrimina.
- Qui lo spostamento dei neuroni ha un costo misurabile sulle feature: coseno 0.980 (min 0.834) con causal_k contro 0.997 del controllo con solo token zero e dei neuroni casuali. Con k=50 neuroni in 5 blocchi (incluso il blocco 0) si tocca di più il calcolo normale; i soli pesi (200 neuroni) arrivano a un coseno minimo di 0.61.
- Attenzione del CLS all'ultimo blocco (64 immagini): baseline 0.543 sulle patch outlier; col registro 0.337 va sul token extra e 0.205 resta sulle vecchie posizioni degli outlier (0.0 sulle patch outlier residue).
- Un seed, 10 classi; non è stato misurato se la deriva sia dannosa per un task a valle.

## SigLIP-B16 con il set del blocco 6 (k=20), 4 nov — `reg_collateral_siglip_b6`
Soglia 38.0 misurata sull'output del blocco 6; set causal-k k=20 (blocchi 4, 5) da `reg_sig6_seed0`; 1000 immagini Imagenette val, zero-shot 1000-way (7 template), baseline acc 0.818. Un seed, fp32.
| condizione | k | acc | Δacc (IC95 bootstrap pairato) | cos medio / min | % immagini con outlier (blocco 6, soglia 38) |
|---|---|---|---|---|---|
| baseline | 0 | 0.818 | | 1.000 | 100 |
| zero_token | 0 | 0.815 | -0.003 [-0.008, +0.001] | 0.999 / 0.977 | 100 |
| **causal-k** | 20 | 0.807 | **-0.011 [-0.023, +0.000]** | 0.973 / 0.915 | **0.1** |
| regola r=0.5 | 5 | 0.817 | -0.001 [-0.008, +0.006] | 0.996 / 0.973 | 100 |
| regola r=0.25 | 13 | 0.814 | -0.004 [-0.014, +0.007] | 0.980 / 0.930 | 78.1 |
| data-driven top-10 | 10 | 0.818 | 0.000 [-0.012, +0.012] | 0.981 / 0.923 | 100 |
| solo pesi (max_entry) | 200 | 0.807 | -0.011 [-0.025, +0.003] | 0.961 / 0.848 | 0.0 |
| random (stessi layer) | 20 | 0.821 | +0.003 [-0.003, +0.009] | 0.998 / 0.979 | 100 |
- Confronto con il set k=15 (soglia 120.7 sull'ultimo blocco, `collateral_siglip_thr120`): acc Δ -0.007 [-0.020, +0.005], cos 0.973 / 0.906. Con k=20: Δ -0.011, limite superiore dell'IC a 0.000 (al bordo), cos 0.973 / 0.915. Le due stime non sono distinguibili su 1000 immagini (differenza di 4 immagini); il drift di rappresentazione è praticamente lo stesso.
- Stabilità: i set r=0.5, r=0.25, top-10 e solo-pesi sono gli stessi dell'altra run, quindi acc e cos sono identici; cambia solo la colonna "% con outlier", perché ora è misurata sul blocco 6 con soglia 38 e non sull'ultimo blocco con soglia 120 (valori non confrontabili tra le due run).
- Al blocco 6, solo causal-k (k=20) e solo-pesi (k=200) eliminano gli outlier (0.1% e 0.0% delle immagini); r=0.25 ne lascia nel 78% delle immagini e top-10 nel 100% (norma massima media 54 e 71, contro 30 di causal-k).
- Attenzione al CLS (64 immagini, ultimo blocco): massa sul token register 0.32 (con k=15: 0.28); massa del baseline sulle patch outlier 0.40.
- Limiti: la perdita di accuratezza al limite della significatività (IC fino a 0.000) non va letta come "nessun danno" né come danno certo; Imagenette ha 10 classi (ceiling) e un solo seed.

## Collateral sul blocco di rilevamento scelto (OpenCLIP-B16, DINOv2-B14, OpenCLIP-L14), 4 nov — `reg_collateral_blk`
Stesso protocollo dei collateral precedenti (1000 immagini Imagenette val; OpenCLIP zero-shot 1000-way, DINOv2 k-NN k=20), set e soglia dai seed 0 di `reg_blk_*` (blocchi 6, 8, 10). Confronto con `reg_collateral_out2` (ultimo blocco). Un seed, fp32; "ceiling" su Imagenette.
| modello | blocco | k causal-k | Δacc (IC95) | cos medio / min | % immagini con outlier dopo | controllo random Δacc / cos |
|---|---|---|---|---|---|---|
| openclip-B16 | ultimo (soglia 54.1) | 3 | -0.004 [-0.014, +0.006] | 0.986 / 0.954 | 0.0 | +0.002 / 1.000 |
| openclip-B16 | 6 (soglia 22.8) | 5 | -0.005 [-0.017, +0.007] | 0.961 / 0.878 | 0.0 | +0.003 / 1.000 |
| dinov2-B14 | ultimo (soglia 102.3) | 7 | 0.000 [0.000, 0.000] | 0.985 / 0.939 | 0.0 | 0.000 / 0.991 |
| dinov2-B14 | 8 (soglia 47.6) | 5 | 0.000 [0.000, 0.000] | 0.988 / 0.912 | 0.0 | 0.000 / 0.991 |
| openclip-L14 | ultimo (soglia 51.9) | 5 | +0.001 [-0.005, +0.007] | 0.995 / 0.965 | 5.7 | +0.003 / 0.992 |
| openclip-L14 | 10 (soglia 27.0) | 10 | 0.000 [-0.005, +0.006] | 0.995 / 0.960 | 0.7 | +0.003 / 0.992 |
- In nessun caso l'accuracy cambia in modo distinguibile da zero (tutti gli IC95 contengono 0; DINOv2 a ~0.999 è al soffitto). Il set più grande del blocco scelto non costa accuracy aggiuntiva.
- Il drift di rappresentazione resta piccolo: cos medio 0.96-0.995. L'unico peggioramento visibile è OpenCLIP-B (0.986 → 0.961, minimo 0.878 contro 0.954) con k=5 invece di 3; zero_token e random restano a 0.997-1.000 (OpenCLIP) e 0.991 (DINOv2).
- Solo-pesi top-200: invariato rispetto alle run precedenti (OpenCLIP-B Δ -0.032, IC [-0.048, -0.015], cos 0.90): costo reale, a differenza del set causal-k.
- Attenzione CLS: la massa sul token register al blocco scelto è 0.114 (OpenCLIP-B; ultimo blocco 0.031), 0.167 (DINOv2-B; 0.195), 0.041 (OpenCLIP-L; 0.028). Non c'è uno schema univoco.
- Regola r=0.25 su OpenCLIP-L al blocco 10: lascia outlier nel 93% delle immagini (ultimo blocco: 0%), coerente con il suo calo di successo nel test causale.
- Limiti: ceiling di Imagenette, un seed, soglia/set dal solo seed 0; nessun controllo su un compito di densità (segmentazione, ecc.).

## DeiT-B16 (blocco 7): collateral su più sottoinsiemi di valutazione e con il set di Pets, 5 nov — `reg_coll_deit_*`
k-NN (k=20) su CLS, 1000 immagini Imagenette val per sottoinsieme (`--eval-seed` 0, 1, 2; il seed cambia anche il train del k-NN); set causal-k k=50 dallo screening `reg_deit7_seed0` (= set seed 1) e da `reg_deit7_pets` (41/50 neuroni in comune). La run `s0_e0` riproduce esattamente `reg_collateral_deit` (stessi numeri).
| set | eval-seed | acc baseline | causal-k Δacc (IC95) | cos medio / min causal-k | cos r=0.25 (k=27) | cos random (k=50) | % con outlier dopo causal-k |
|---|---|---|---|---|---|---|---|
| seed 0 | 0 | 0.999 | -0.001 [-0.003, 0.000] | 0.980 / 0.834 | 0.991 | 0.997 | 0.0 |
| seed 0 | 1 | 0.998 | 0.000 [0.000, 0.000] | 0.980 / 0.891 | 0.991 | 0.997 | 0.0 |
| seed 0 | 2 | 0.998 | 0.000 [0.000, 0.000] | 0.980 / 0.860 | 0.991 | 0.997 | 0.0 |
| Pets | 0 | 0.999 | -0.001 [-0.003, 0.000] | 0.983 / 0.800 | 0.991 | 0.997 | 0.0 |
| Pets | 1 | 0.998 | 0.000 [0.000, 0.000] | 0.984 / 0.905 | 0.991 | 0.997 | 0.0 |
- Accuracy: ceiling (k-NN 0.998-0.999 su 10 classi); Δacc tra -0.001 e 0.000 in tutte le condizioni, quindi non distingue le condizioni. L'unica misura informativa è il drift di rappresentazione.
- Drift: cos medio 0.980-0.984 per causal-k (min 0.80-0.91, variabile con le immagini), stabile tra sottoinsiemi e tra set seed 0 / Pets; zero-token e random restano a 0.997. r=0.25 (k=27) ha drift minore (0.991) ma lascia outlier nel 44-49% delle immagini; il top-10 data-driven (cos 0.995) li lascia nel 100%.
- Attenzione CLS: massa sul token register 0.33-0.35, massa del baseline sulle patch outlier 0.54-0.57.
- Limiti: ceiling di Imagenette, i sottoinsiemi di valutazione si sovrappongono parzialmente (3925 immagini in val), set dalla stessa famiglia di screening; nessun compito di densità.
