# Set di neuroni OpenCLIP-B/16 rilasciato dagli autori contro il nostro (11 nov 2026)

Idea 1 di Gaia ("la procedura trova gli stessi neuroni degli autori?"), parte OpenCLIP-B. Il set è stato letto dai pesi del modello HF `amildravid4292/clip-vitb16-test-time-registers` (chiave `neuron_dict` dello state dict; Colab, 11 nov): file `authors_openclipB_released.json`. Indici verificati nel loro codice come attivazione dopo la GELU (`mlp.gelu`, 3072 per blocco, layer 0-based): stesso spazio dei nostri indici (ingresso di `c_proj`). Valutazione: `reg_screen.py --scan-only --transfer-from reg_auth_sets` (set iniettato con `make_authors_sets.py --explicit-json`), 100 immagini held-out, due sottoinsiemi (data-seed 0 e 1), Imagenette. Dati: `reg_rel_{thr30,last,blk6}_s{0,1}`.

## 1. Il set rilasciato
10 neuroni: blocco 3: 1074, 763; blocco 4: 1468, 2028, 2053, 2027; blocco 5: 599, 1869, 1419, 846.

## 2. Sovrapposizione
| confronto | in comune | Jaccard |
|---|---|---|
| ricostruzione degli autori: top-10 dei nostri punteggi nei layer <= 5 (`authors_cap5_top10`, anche con filtro di sparsità) | 10/10 | 1.00 |
| ricostruzione con cap 6 (`authors_cap6_top10`) | 5/10 | 0.33 |
| nostro top-10 data-driven (blocchi 4-6) | 5/10 | 0.33 |
| **nostro causal-k (5 neuroni, tutti nel blocco 6)** | **0/5** | 0.00 |
| top-10 per soli pesi (`max_entry`) | 0/10 | 0.00 |

Il top-10 dei punteggi nei layer <= 5 coincide con il set rilasciato anche usando i punteggi della nostra run al blocco 6 (soglia 22.78), non solo quelli con il protocollo degli autori (ultimo blocco, soglia 30). Rango globale dei neuroni rilasciati nei punteggi del protocollo degli autori: 7, 14, 17, 30, 32, 37, 38, 78, 93, 95 (12 blocchi x 3072); nei nostri: 7, 12, 14, 30, 31, 35, 37, 73, 84, 86.

## 3. Test causale (successo, 100 immagini held-out, Wilson 95%; seed 0 / seed 1)
| condizione | set rilasciato (k=10) | nostro causal-k (k=5, blocco 6) | nostro top-10 data-driven |
|---|---|---|---|
| soglia 30, ultimo blocco (autori) | 0.40 [0.31,0.50] / 0.40 | 0.59 [0.49,0.68] / 0.61 | 0.42 / 0.42 |
| soglia automatica, ultimo blocco (54.1) | 0.99 [0.95,1.00] / 0.99 | 1.00 [0.96,1.00] / 1.00 | 1.00 / 1.00 |
| soglia automatica, blocco 6 (22.8) | 0.99 [0.95,1.00] / 0.99 | 1.00 [0.96,1.00] / 1.00 | 1.00 / 1.00 |
Random (stessi layer): 0.00 in tutte le condizioni. Il set rilasciato dà gli stessi numeri della ricostruzione `authors_cap5_top10` perché è lo stesso insieme di neuroni (non è una conferma indipendente). Con soglia 30 anche il nostro causal-k è sotto 1 (la soglia sta poco sopra il bulk, vedi `authors_sets_results.md`). Norma massima residua delle altre patch al blocco 6, soglia 22.78: 5.9 (set rilasciato, k=10) contro 12.5 (nostro causal-k, k=5); il motivo non è stato isolato (k diverso).

## 4. Compito denso e danno collaterale
Non rieseguiti: il set rilasciato è identico a `authors_cap5_top10`, già valutato in `authors_sets_results.md` (§2-3): Δ mIoU zero-shot +0.134, Δ mAP +0.211 (nostro causal-k +0.099 / +0.138), Δacc collaterale -0.011 [-0.024, +0.003], coseno minimo 0.641. Valgono tali e quali anche per il set rilasciato, con i limiti lì indicati (residui misurati con soglia 30).

## Lettura (solo ciò che i dati mostrano)
- Il set rilasciato è esattamente quello che la regola degli autori (top-10, layer <= 5) produce dai nostri punteggi: i nostri punteggi (media |attivazione| sulle patch outlier) coincidono con i loro nell'ordinamento che conta, e `highest_layer` = 5 inclusivo è confermato anche per i pesi pubblicati.
- Il nostro causal-k (5 neuroni nel blocco 6) e il set rilasciato (blocchi 3-5) non hanno neuroni in comune, ma entrambi spostano gli outlier con le soglie automatiche (1.00 contro 0.99): neuroni diversi, stesso esito nel test causale.
- A soglia 30 il set rilasciato è sotto il nostro causal-k (0.40 contro 0.59-0.61); alle soglie automatiche la differenza scompare. Questo è coerente con un effetto della soglia, già osservato, non testato con altre soglie.

## Cosa NON è stato testato
- Se i 10 neuroni rilasciati coincidano con il risultato dell'Algoritmo 1 con i loro dati (ImageNet, 100 immagini, filtro di sparsità): qui coincidono con il top-10 sui nostri 400 Imagenette.
- L'effetto con registri veri (token aggiunti come fanno gli autori) invece del nostro spostamento su una patch esistente; un solo dataset; due sottoinsiemi di immagini.
