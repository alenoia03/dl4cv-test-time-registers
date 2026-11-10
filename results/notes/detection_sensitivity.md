# Sensibilita della regola di rilevamento (statistiche salvate nei JSON; nessuna nuova run)

Regola: (rapporto mediano >= ratio_min E D di Ashman >= d_min) OPPURE prominenza della valle >= min_prom. Default: 1.5 / 4.0 / 4.0.
Controllo: ai valori di default la regola riproduce lo status salvato in tutte le 25 combinazioni (run, modello).

## Statistiche per modello e run

| run | modello | status | rapporto | D | prominenza valle |
|---|---|---|---|---|---|
| reg_screen_out | deit-B16 | no_outliers | 1.69 | 3.09 | 1.06 |
| reg_screen_pets | deit-B16 | no_outliers | 1.54 | 2.58 | 1.42 |
| reg_screen_out | dinov2-B14 | ok | 3.85 | 8.24 | nan |
| reg_screen_pets | dinov2-B14 | ok | 3.90 | 8.33 | 26.43 |
| reg_screen_seed1 | dinov2-B14 | ok | 3.83 | 8.31 | 21.40 |
| reg_screen_out | dinov2-L14 | no_outliers | 1.18 | 2.75 | 1.22 |
| reg_screen_pets | dinov2-L14 | no_outliers | 1.14 | 2.55 | 2.04 |
| reg_screen_out | dinov2-S14 | no_outliers | 1.17 | 2.76 | nan |
| reg_screen_pets | dinov2-S14 | no_outliers | 1.12 | 2.66 | nan |
| reg_screen_out | eva02clip-B16 | no_outliers | 1.29 | 2.81 | nan |
| reg_screen_pets | eva02clip-B16 | no_outliers | 1.28 | 2.84 | nan |
| reg_screen_out | eva02clip-L14 | ok | 1.22 | 2.10 | 5.28 |
| reg_screen_pets | eva02clip-L14 | ok | 1.22 | 2.19 | 6.22 |
| reg_screen_seed1 | eva02clip-L14 | ok | 1.22 | 2.12 | 5.59 |
| reg_screen_out | mae-B16 | no_outliers | 1.11 | 2.78 | nan |
| reg_screen_pets | mae-B16 | no_outliers | 1.15 | 3.11 | nan |
| reg_screen_out | openclip-B16 | ok | 5.90 | 10.63 | nan |
| reg_screen_pets | openclip-B16 | ok | 5.63 | 10.62 | 147.65 |
| reg_screen_seed1 | openclip-B16 | ok | 5.90 | 10.62 | 121.85 |
| reg_screen_out | openclip-L14 | ok | 3.84 | 5.31 | nan |
| reg_screen_pets | openclip-L14 | ok | 4.11 | 5.44 | 3.13 |
| reg_screen_seed1 | openclip-L14 | ok | 3.96 | 5.51 | 2.93 |
| reg_screen_out | siglip-B16 | ok | 1.48 | 2.06 | 24.54 |
| reg_screen_pets | siglip-B16 | ok | 1.39 | 1.83 | 51.45 |
| reg_screen_seed1 | siglip-B16 | ok | 1.47 | 2.03 | 35.12 |

## Intervallo di ogni soglia (le altre due ai default) in cui la classificazione dei modelli NON cambia

| soglia | default | intervallo senza cambiamenti |
|---|---|---|
| ratio_min | 1.5 | [1.0, 3.8] |
| d_min | 4.0 | [3.1, 5.3] |
| min_prom | 4.0 | [2.25, 5.25] |

## Margine per modello (quanto deve cambiare una soglia per ribaltare il verdetto, le altre ai default)

| modello | verdetto | regola che scatta | margine |
|---|---|---|---|
| deit-B16 | nessun outlier | - | per ribaltarlo: in almeno una run: (ratio_min <= 1.69 e d_min <= 3.09) o (ratio_min <= 1.54 e d_min <= 2.58), oppure min_prom <= 1.42 |
| dinov2-B14 | outlier | Otsu | ratio_min fino a 3.83 o d_min fino a 8.24 (minimo sulle run) |
| dinov2-L14 | nessun outlier | - | per ribaltarlo: in almeno una run: (ratio_min <= 1.18 e d_min <= 2.75) o (ratio_min <= 1.14 e d_min <= 2.55), oppure min_prom <= 2.04 |
| dinov2-S14 | nessun outlier | - | per ribaltarlo: in almeno una run: (ratio_min <= 1.17 e d_min <= 2.76) o (ratio_min <= 1.12 e d_min <= 2.66), oppure la regola della valle non trova un secondo picco |
| eva02clip-B16 | nessun outlier | - | per ribaltarlo: in almeno una run: (ratio_min <= 1.29 e d_min <= 2.81) o (ratio_min <= 1.28 e d_min <= 2.84), oppure la regola della valle non trova un secondo picco |
| eva02clip-L14 | outlier | valle | min_prom fino a 5.28 (minimo sulle run) |
| mae-B16 | nessun outlier | - | per ribaltarlo: in almeno una run: (ratio_min <= 1.11 e d_min <= 2.78) o (ratio_min <= 1.15 e d_min <= 3.11), oppure la regola della valle non trova un secondo picco |
| openclip-B16 | outlier | Otsu | ratio_min fino a 5.63 o d_min fino a 10.62 (minimo sulle run) |
| openclip-L14 | outlier | Otsu | ratio_min fino a 3.84 o d_min fino a 5.31 (minimo sulle run) |
| siglip-B16 | outlier | valle | min_prom fino a 24.54 (minimo sulle run) |
