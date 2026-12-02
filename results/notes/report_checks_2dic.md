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
