# Controlli sul report, 2 dic 2026

## Numeri del report contro il repo
- Tab. 1 (12 modelli) e Tab. 2 (causal-k contro r=0.5 / r=0.25 / top-10 / random) sono rigenerate dai JSON con `src/report_tables.py` (output: `report_tables.md`). Tutte le celle del report coincidono con l'output dello script (blocco, rapporto/D, k, successo causale, Δ mIoU / mAP / probe, Δ accuratezza, coseno).
- Ogni riga nasce da un JSON di screening (`results/detect_block_rule`, `siglip_block6`, `deit_detect_layer7_robustness`, `dinov2L_detect_layer_minus2/det2`, `more_models/screen_*`), da un JSON del compito su patch (`dense_pets_seed1`, `more_models/dense`, data-seed 1) e, dove c'è, da uno di danno collaterale (`collateral_*`). La mappa è nel MANIFEST dello script.
- r=0.5: successo <= 0.09 su tutti i 12 modelli (<= 0.03 su 11). Vedi `verifica_json_26nov.md`.
- Costanti del codice (`reg_screen.py`): rapporto minimo 1.5, D minimo 4.0, prominenza 4.0, k-target 0.95, n-k-scan 50, k-max 100: uguali al report.
- Figure del report: `src/make_report_figs.py` (fig_norms da `detect_block_rule/ob16_seed0`; fig_qual da `figures/trained_registers/dinov2_B_attn.png`, ritagli identici pixel per pixel ai riquadri usati nel poster; fig_gain dai JSON densi).
- Non rieseguito nessun codice che richieda GPU.

## Bibliografia
Tutte le voci verificate il 2 dic su pagina ufficiale / arXiv. Hong et al. (arXiv 2607.16824), Baxevanakis et al. (arXiv 2603.25803) e Wu et al. (arXiv 2605.05206) sono state lette solo dalle pagine abstract, non dai PDF completi; per Wu non è stata letta la lista completa degli autori.

## Addendum 3 dic 2026 - revisione di Gaia (verificata punto per punto prima di modificare)
- A.4 di Jiang et al. (arXiv 2506.08010v5, HTML): soglia "three standard deviations above the mean patch norm"; top_layer = "layer at which outliers first emerge"; "sweeping top_k until the outliers are suppressed". Confermato -> abstract/intro non dicono piu' "set by hand" senza citare A.4; aggiunto paragrafo con ksweep (results/notes/ksweep_results.md).
- RegToken: accettato a ECCV 2026 (pagina poster ECCV, repo e project page); bib passata a @inproceedings. RegToken critica la selezione euristica (verificato sul PDF arXiv 2607.16824 il 3 dic: caption Fig. 1 "rely on heuristic layer and channel selection", Sez. 4.1 "architecture-specific hyper-parameters and manually chosen layer windows"); frase in Related Work aggiornata.
- "Every choice automatic": corretto in conclusioni; DINOv2-L usa il blocco 22 degli autori (regola: 19, nessuna run completa). EVA02-L NON e' un'eccezione: i blocchi segnalati sono 22 (rapporto 1.246) e 23 (1.222), il massimo e' 22 (results/detect_scan_5_models/eva02clip-L14.json); la dicitura precedente "exceptions: DINOv2-L and EVA02-CLIP-L" era un errore e' stata rimossa. Collateral EVA02-L misurato all'ultimo blocco (23), set k=20: ora nella didascalia di Tab. 1.
- Overlap: screening usa permutazione seed 0 di Imagenette val (500 img: 400 calibrazione + 100 held-out), collateral usa le prime 1000 della stessa permutazione (reg_collateral.py, eval_seed=0) -> 500/1000 in comune; dichiarato nei limiti.
- Costanti globali: aggiunti sat-frac 0.9 (reg_screen.py --sat-frac) e griglia k {1,2,3,5,7,10,15,20,30,50,100} (reg_screen.py riga 517).
- Fig. 2(a): il JSON (detect_block_rule/ob16_seed0, detect_layer 6) era GIA' al blocco 6 con soglia 22.78; era sbagliata solo l'etichetta ("last block") -> corretta in figura e didascalia.
- Darcet et al.: "only appear after a sufficiently long training of a sufficiently big transformer", DINO eccezione (verificato su ar5iv/arXiv 2309.16588); frase aggiunta con DeiT-III-L onestamente segnalato come non spiegato.
- "is is" rimosso; "h in R^{4d}" -> "4d units in the standard MLP, 2730 per block in EVA02-CLIP-L" (arch_info.n_neurons_per_layer = 2730).
- Pagine: corpo 5 pagine (conclusioni a p. 5) + bibliografia (p. 5-6) + appendice (p. 7).

## Addendum 4 dic 2026 - revisione di Carlotta (verificata prima di modificare)
- Didascalia Fig. 1 allineata a Sez. 3.1 (eccezione: blocco di DINOv2-L).
- Sez. 5.2: il confronto "nostro top-10 (+0.148) vs autori (+0.134)" NON isola k: entrambi k=10, cambiano i layer (nostro top-10: 4,5,6; autori: 3,4,5; results/authors_sets, dense_openclip-B16.json). Il confronto su k e' causal-k (k=5, +0.099) vs top-10 (k=10, +0.148), stessi punteggi. Frase riscritta; etichetta tabella "blocks 4-6".
- Sez. 4: dichiarato che le 1000 immagini del collateral includono le 500 di calibrazione/held-out (stessa permutazione seed 0).
- Intro: soglia OpenCLIP-B 30 nel codice rilasciato (config `openclip_base.yaml`), 75 nel testo del paper (Jiang et al., Sez. 3.2); vedi claude/novelty_gaia_10nov.md e claude/a4_comparison_results.md.
