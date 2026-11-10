# Rilevamento per blocco (`detect_scan`): dove compaiono gli outlier

Regola di default (rapporto >= 1.5, D >= 4 oppure valle >= 4) applicata alle norme dell'output di OGNI blocco; 400 immagini di calibrazione Imagenette, seed 0.
Blocchi numerati da 0. "Blocco con rapporto massimo" = tra i blocchi segnalati, quello con il massimo rapporto mediano outlier/normale.

| modello | n blocchi | blocchi con outlier | blocco con rapporto massimo | rapporto / D lì | ultimo blocco: segnalato? | rapporto / D all'ultimo | cartella |
|---|---|---|---|---|---|---|---|
| deit-B16 | 12 | 5-8 | 7 | 4.66 / 6.34 | no | 1.69 / 3.09 | reg_screen_det2 |
| dinov2-B14 | 12 | 7-11 | 8 | 42.58 / 6.82 | si | 3.85 / 8.24 | reg_scan5 |
| dinov2-L14 | 24 | 17-22 | 19 | 28.26 / 33.62 | no | 1.18 / 2.75 | reg_scan_dinov2L |
| dinov2-S14 | 12 | - | - | - | no | 1.17 / 2.76 | reg_screen_det2 |
| eva02clip-B16 | 12 | - | - | - | no | 1.29 / 2.81 | reg_screen_det2 |
| eva02clip-L14 | 24 | 22-23 | 22 | 1.25 / 2.07 | si | 1.22 / 2.10 | reg_scan5 |
| mae-B16 | 12 | - | - | - | no | 1.11 / 2.78 | reg_screen_det2 |
| openclip-B16 | 12 | 5-11 | 6 | 30.59 / 14.55 | si | 5.90 / 10.63 | reg_scan5 |
| openclip-L14 | 24 | 10-23 | 10 | 12.25 / 6.00 | si | 3.84 / 5.31 | reg_scan5 |
| siglip-B16 | 12 | 0-1,5-11 | 6 | 18.69 / 12.05 | si | 1.48 / 2.06 | reg_scan5 |
