# Configurazione degli autori vs selezione automatica (5 nov 2026; nessuna nuova run)

Fonte autori: file di configurazione che ci avete incollato (`openclip_base.yaml`: detect_outliers_layer -1, soglia 30, highest_layer 5, top_k 10; `dinov2_large.yaml`: detect_outliers_layer -2, soglia 150, highest_layer 17, top_k 50). Punteggio dei neuroni: media di |attivazione| sulle patch outlier, come l'Algoritmo 1 (e il nostro array `S`). Il set degli autori e' qui ricostruito come top-k globale di S nei layer <= highest_layer.
**Verificato nel loro codice** (`shared/utils.py::filter_layers`, `register_neurons.ipynb`): il filtro e' `layer <= highest_layer` (inclusivo), con `layer` = indice 0-based del blocco (`resblocks[layer]` / `blocks[layer]`), ordinamento globale per punteggio prima del filtro e poi `[:top_k]`. La riga "highest_layer inclusivo" e' quindi la loro; le altre due sono diagnostiche. Nel loro notebook il punteggio usa `apply_sparsity_filter=True` (non nella nostra ricostruzione) e 100 immagini ImageNet; il filtro per layer minimo (`lowest_layer`) e' citato nel notebook ma non nei file di configurazione.

## OpenCLIP ViT-B/16 (laion2b_s34b_b88k)

Punteggi S calcolati con rilevamento all'ULTIMO blocco (soglia nostra 54.1; come gli autori, che rilevano all'ultimo blocco con soglia 30: approssimazione, non avendo S con soglia 30; il set outlier e' molto separato, rapporto 5.9). Il causal-k nostro e' quello del blocco 6 (soglia 22.8). soglia autori 30;

| insieme | neuroni (k) | layer: n. neuroni | sovrapposizione con causal-k nostro | con top-10 data-driven nostro |
|---|---|---|---|---|
| autori, layer 0..4 (diagnostica), top-10 | 10 | 0:1, 1:1, 3:3, 4:5 | 0/5 | 2/10 |
| autori, layer 0..5 (highest_layer inclusivo), top-10 | 10 | 3:2, 4:4, 5:4 | 0/5 | 5/10 |
| autori, layer 0..6 (diagnostica), top-10 | 10 | 4:2, 5:3, 6:5 | 5/5 | 10/10 |
| nostro causal-k | 5 | 6:5 | - | 5/10 |
| nostro data-driven top-10 | 10 | 4:2, 5:3, 6:5 | 5/5 | - |

Rango globale (per punteggio S) dei neuroni del nostro causal-k: 0, 1, 2, 3, 4. Soglie: nostra 22.8 (blocco 6), autori 30.

## DINOv2 ViT-L/14

Punteggi S e causal-k nostri dalla stessa run: penultimo blocco, soglia automatica 132.6 (gli autori usano 150 sullo stesso blocco; non abbiamo S salvato con soglia 150, quindi i punteggi sono approssimati). soglia autori 150;

| insieme | neuroni (k) | layer: n. neuroni | sovrapposizione con causal-k nostro | con top-10 data-driven nostro |
|---|---|---|---|---|
| autori, layer 0..16 (diagnostica), top-50 | 50 | 0:5, 5:1, 9:1, 10:2, 12:1, 13:3, 14:11, 15:13, 16:13 | 0/10 | 0/10 |
| autori, layer 0..17 (highest_layer inclusivo), top-50 | 50 | 0:2, 10:1, 12:1, 13:2, 14:7, 15:10, 16:9, 17:18 | 10/10 | 6/10 |
| autori, layer 0..18 (diagnostica), top-50 | 50 | 0:1, 13:1, 14:7, 15:7, 16:6, 17:14, 18:14 | 10/10 | 10/10 |
| nostro causal-k | 10 | 17:10 | - | 6/10 |
| nostro data-driven top-10 | 10 | 17:6, 18:4 | 6/10 | - |

Rango globale (per punteggio S) dei neuroni del nostro causal-k: 5, 6, 7, 9, 10, 13, 14, 15, 16, 18. Soglie: nostra 132.6 (blocco -2), autori 150.

## DINOv2-L: insieme effettivamente rilasciato dagli autori (`dinov2/dinov2/hub/register_neurons.py::LARGE_REGISTER_NEURONS`)

Il repo contiene i neuroni usati per il modello `dinov2_vitl14_tt_reg`: 45 neuroni nei blocchi [12, 13, 14, 15, 16, 17] (per layer: 12:1, 13:1, 14:8, 15:9, 16:9, 17:17). Qui i loro indici (di 4096 per blocco) sono confrontati con i nostri; i pesi timm e ufficiali coincidono, quindi gli indici sono confrontabili.

| confronto | risultato |
|---|---|
| nostro causal-k (k=10, tutti nel blocco 17) contenuto nel set rilasciato | 10/10 |
| nostro top-10 data-driven (blocchi 17-18) contenuto nel set rilasciato | 6/10 (i 4 mancanti sono nel blocco 18, oltre il cap 17) |
| ricostruzione "top-50 globale nei layer <= 17" dai nostri punteggi: neuroni del set rilasciato recuperati | 44/45 |
| rango globale (punteggio S) dei neuroni rilasciati: min / mediana / max | 5 / 36 / 121 |
| neuroni del top-50 ricostruito NON nel set rilasciato (layer) | 0:3919, 0:4095, 10:475, 13:1039, 15:2523, 17:185 |

Dei 6 neuroni del nostro top-50 ricostruito che non sono nel set rilasciato, 3 stanno nei blocchi 0 e 10 (sotto il blocco 12, il primo del set rilasciato: compatibile con un filtro sul layer minimo che nei file di configurazione non compare; ipotesi non verificata) e 3 nei blocchi 13, 15, 17; inoltre 1 neurone rilasciato sta fuori dal nostro top-50 (rango globale 121). Questi scarti sono compatibili con differenze di punteggio (filtro di sparsita' del loro notebook, 100 immagini ImageNet invece di 400 Imagenette), non verificato. Il set rilasciato ha 45 neuroni, non i 50 di `top_k`.

## Lettura

- **Convenzione verificata**: `highest_layer` e' inclusivo e 0-based. Quindi per DINOv2-L il loro cap e' il blocco 17 e per OpenCLIP-B il blocco 5.
- **DINOv2-L: il nostro causal-k (10 neuroni, tutti nel blocco 17) e' interamente contenuto (10/10) nell'insieme che gli autori hanno rilasciato (45 neuroni).** La nostra ricostruzione del loro top-50 dai nostri punteggi recupera 44/45 dei neuroni rilasciati: conferma indipendente che il nostro punteggio (media |attivazione| sulle patch outlier) coincide con il loro, e che la convenzione inclusiva e' quella giusta. Differenza reale: loro 45 neuroni su 6 blocchi (12-17), noi 10 su un blocco.
- **OpenCLIP-B/16: i nostri 5 neuroni stanno nel blocco 6, oltre il cap degli autori (5).** Con il loro cap il top-10 sta nei blocchi 3-5 (0/5 di sovrapposizione col nostro set); la loro soglia 30 e il rilevamento all'ultimo blocco sono diversi dal nostro (blocco 6). Non sappiamo se il loro insieme sposti gli outlier nel nostro test: va misurato (Colab, sezione 9m). L'insieme rilasciato per OpenCLIP-B e' sulla pagina HuggingFace (`amildravid4292/clip-vitb16-test-time-registers`) e non e' raggiungibile da qui.
- Il top-10 data-driven nostro e' per costruzione limitato ai layer fino alla saturazione (6 per OpenCLIP-B, 18 per DINOv2-L): la sovrapposizione col loro top-10 quando il cap arriva a quel layer e' una conseguenza della definizione.
- Differenze di procedura rimaste: loro `top_k` e `highest_layer` fissati a mano per modello; noi k causale (5 e 10) e blocco di rilevamento automatico. Punteggio: loro con filtro di sparsita' nel notebook (opzione `--sparsity-filter` ora disponibile nel nostro screening), 100 immagini ImageNet; noi 400 immagini Imagenette, senza filtro. Il loro `norm_map` include il token CLS tra i possibili "registri" di rilevamento; il nostro solo le patch.

