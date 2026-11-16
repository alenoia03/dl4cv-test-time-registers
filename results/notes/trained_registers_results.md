# Registri addestrati (DINOv2 reg4) contro registro test-time, compito su patch Pets (11 nov 2026)

Idea 4 di Gaia. Script: `reg_dense_trained.py` (riusa `reg_screen.py`, `reg_collateral.py`, `reg_dense.py`, non modificati). Colab, timm 1.0.31. Dati: `reg_trained_out/` (`summary.md`, `trained_{B,L}.json`, `per_image_{B,L}.npz`, `figures/dinov2_{B,L}_attn.png`).

## Protocollo
- Immagini: Oxford-IIIT Pet test, data-seed 0, 1400 immagini (400 per il probe, 1000 di valutazione), 224 px, stesso preprocessing delle run `dense_results.md`.
- Misure: segmentazione zero-shot fg/bg dall'attenzione CLS dell'ultimo blocco (media sulle teste, solo patch; i registri sono esclusi) con mIoU e mAP per immagine; probe lineare sulle patch dell'ultimo blocco (registri esclusi). IC95 = bootstrap appaiato sulle immagini (2000 ricampionamenti).
- Condizioni: DINOv2 senza registri (`vit_{base,large}_patch14_dinov2`), DINOv2 + registro test-time (set dalle run di screening: B `reg_blk_db14_seed0`, blocco di rilevamento 8; L `reg_auth_sets`, blocco 22, soglia 150), DINOv2 con 4 registri addestrati (`vit_{base,large}_patch14_reg4_dinov2.lvd142m`, nessun intervento). Norme misurate allo stesso blocco di rilevamento (8 / 22).
- Controllo di riproducibilità: le righe DINOv2 e DINOv2 + test-time coincidono con `dense_results.md` e `authors_sets_results.md` (B causal-k +0.134 / +0.145, top-10 +0.193 / +0.231; L causal-k +0.157 / +0.122, set rilasciato +0.156 / +0.120).

## Risultati (Δ rispetto a DINOv2 senza registri, IC95)
| modello | condizione | k | mIoU zero-shot | Δ | mAP zero-shot | Δ | mIoU probe | Δ | max/mediana norma | massa att. CLS su 3 patch (uniforme 0.012) |
|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2-B/14 | baseline | 0 | 0.535 | | 0.719 | | 0.9657 | | 56.76 | 0.333 |
| | + test-time causal-k | 5 | 0.669 | +0.134 [+0.129, +0.139] | 0.864 | +0.145 [+0.139, +0.151] | 0.9657 | +0.000 [-0.001, +0.001] | 1.98 | 0.040 |
| | + test-time data-driven top-10 | 10 | 0.728 | +0.193 [+0.187, +0.199] | 0.949 | +0.231 [+0.225, +0.236] | 0.9655 | -0.000 [-0.001, +0.001] | 1.32 | 0.020 |
| | registri addestrati | - | 0.732 | +0.197 [+0.191, +0.203] | 0.954 | +0.235 [+0.229, +0.241] | 0.9659 | +0.000 [-0.002, +0.002] | 1.34 | 0.020 |
| DINOv2-L/14 | baseline | 0 | 0.560 | | 0.816 | | 0.9622 | | 11.02 | 0.366 |
| | + test-time causal-k | 10 | 0.718 | +0.157 [+0.151, +0.164] | 0.939 | +0.122 [+0.118, +0.127] | 0.9608 | -0.001 [-0.002, -0.001] | 1.33 | 0.014 |
| | + test-time set rilasciato | 45 | 0.716 | +0.156 [+0.150, +0.162] | 0.936 | +0.120 [+0.116, +0.125] | 0.9613 | -0.001 [-0.002, -0.000] | 1.37 | 0.014 |
| | registri addestrati | - | 0.705 | +0.144 [+0.137, +0.152] | 0.922 | +0.106 [+0.101, +0.111] | 0.9565 | -0.006 [-0.007, -0.004] | 1.37 | 0.012 |

Registri addestrati meno condizione test-time (differenza appaiata):
| modello | contro | mIoU zero-shot | mAP zero-shot | mIoU probe |
|---|---|---|---|---|
| B | causal-k | +0.063 [+0.060, +0.066] | +0.090 [+0.087, +0.093] | +0.000 [-0.002, +0.002] |
| B | top-10 | +0.004 [+0.001, +0.007] | +0.004 [+0.002, +0.007] | +0.000 [-0.002, +0.002] |
| L | causal-k | -0.013 [-0.017, -0.009] | -0.016 [-0.021, -0.012] | -0.004 [-0.006, -0.002] |
| L | set rilasciato | -0.011 [-0.015, -0.007] | -0.014 [-0.018, -0.010] | -0.005 [-0.007, -0.003] |

## Lettura (solo ciò che i dati mostrano)
- Senza registri, circa un terzo dell'attenzione CLS (0.33 su B, 0.37 su L) cade su 3 patch a norma massima; con i registri addestrati e con il registro test-time la massa su quelle 3 patch è 0.012-0.040 (l'uniforme è 0.012). La regola outlier non trova outlier in nessuna delle condizioni con registro; max/mediana va da 1.32 a 1.98 (solo il causal-k di B è ancora a 1.98, quindi lascia un residuo).
- DINOv2-B: il registro test-time con il top-10 data-driven dà Δ mIoU +0.193 contro +0.197 dei registri addestrati (differenza +0.004 [+0.001, +0.007], mAP +0.004): quasi uguale. Con il causal-k (5 neuroni) il guadagno è +0.134, cioè 0.063 sotto i registri addestrati.
- DINOv2-L: il causal-k (+0.157) e il set rilasciato (+0.156) sono sopra i registri addestrati (+0.144), di 0.011-0.013 mIoU e 0.014-0.016 mAP.
- Il probe sulle patch non cambia in B (Δ 0.000, tetto 0.966); in L i registri addestrati sono a -0.006 [-0.007, -0.004] e i set test-time a -0.001: differenze di un ordine inferiore al punto, vicine al tetto.
- Le differenze tra condizioni test-time e addestrate sono piccole in assoluto (≤ 0.016 salvo B causal-k) rispetto al guadagno rispetto a DINOv2 senza registri (0.106-0.235).

## Cosa NON è stato testato / limiti
- I modelli con registri addestrati sono reti diverse da quelle senza (altro addestramento): il confronto non isola l'effetto dei registri; non si può dire quale delle due strade sia "migliore" in generale.
- 224 px per tutti; i modelli reg4 sono addestrati a 518 (embedding posizionali ricampionati da timm). Non verificato se a 518 le differenze cambino.
- Un solo dataset (Pets, 2 classi), un seed, un sottoinsieme di immagini; gli IC95 misurano solo la variabilità tra immagini, non tra seed o dataset né tra insiemi di neuroni.
- mIoU zero-shot dipende dalla binarizzazione (soglia = media della mappa); mAP e mIoU danno però lo stesso ordine.
- La massa di attenzione sulle 3 patch top-norma non è rinormalizzata per i modelli con registri addestrati (parte dell'attenzione va ai registri).
- Non misurati: accuratezza di classificazione / danno collaterale per i registri addestrati, altre dimensioni (S, G), altri compiti densi (profondità, segmentazione multiclasse).
