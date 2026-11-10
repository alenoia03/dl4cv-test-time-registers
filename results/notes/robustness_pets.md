# Robustezza: Oxford Pets e secondo sottoinsieme di Imagenette — risultati PRELIMINARI

Setup: `reg_screen.py` v6.1, `--dataset pets --transfer-from reg_screen_out`, seed 0, 400 immagini di calibrazione + 100 held-out, hook = input della proiezione di uscita MLP. Solo i 5 modelli con outlier su Imagenette. Un solo seed, un solo dataset aggiuntivo: non sono intervalli di confidenza.

## Rilevamento (A = Imagenette, B = Pets)
| modello | status A/B | thr A | thr B | ratio A | ratio B | sat layer A/B |
|---|---|---|---|---|---|---|
| openclip-B16 | ok/ok | 54.1 | 56.1 | 5.90 | 5.63 | 6/6 |
| openclip-L14 | ok/ok | 51.9 | 52.8 | 3.84 | 4.11 | 10/10 |
| dinov2-B14 | ok/ok | 102.3 | 103.1 | 3.85 | 3.90 | 8/8 |
| eva02clip-L14 | ok/ok | 429.6 | 433.1 | 1.22 | 1.22 | 17/17 |
| siglip-B16 | ok/ok | 149.8 | 106.1 | 1.48 | 1.39 | 5/5 |

Il rilevamento concorda in 5/5 (stesso verdetto e stesso saturation layer). Le soglie coincidono entro ~3% per 4 modelli su 5. SigLIP fa eccezione (150 vs 106, -29%): separazione debole (Ashman D 1.8-2.1, ratio < 1.5), metodo `valley`.

## Selezione dei neuroni (causal-k)
| modello | k A/B | Jaccard | successo set B (proprio) | successo set A su B | random su B |
|---|---|---|---|---|---|
| openclip-B16 | 3/3 | 1.00 | 1.00 | 1.00 | 0.00 |
| openclip-L14 | 5/5 | 1.00 | 1.00 | 1.00 | 0.00 |
| dinov2-B14 | 7/7 | 1.00 | 0.98 | 0.98 | 0.00 |
| eva02clip-L14 | 20/15 | 0.75 | 1.00 | 0.99 | 0.00 |
| siglip-B16 | 7/15 | 0.47 | 1.00 | **0.00** | 0.00 |

- Tre modelli (OpenCLIP B/L, DINOv2-B): insiemi identici, trasferimento perfetto.
- EVA02-L: insiemi diversi (k 20 vs 15) ma il set Imagenette funziona su Pets (0.99), nonostante il rilevamento debole (ratio 1.22).
- SigLIP: il set Imagenette NON si trasferisce (0.00). Nel test di trasferimento il target sale a 165 > thr_B=106, ma il massimo degli altri token è 127 > 106, quindi il criterio "solo un token sopra soglia" fallisce. Il set proprio di Pets (k=15, layer 4,5) funziona (1.00). Quindi per SigLIP né soglia né k sono stabili tra dataset; la regola r=0.25 invece si trasferisce (0.99).
- Il controllo random (stessi layer del top10) dà 0.00 ovunque.
- Le regole euristiche non sono stabili: r=0.5 fallisce su openclip-B16 (0.00), siglip (0.00), eva02 (0.04); r=0.25 fallisce su dinov2-B14 (0.00). Il top-10 data-driven è instabile (siglip 0.48, dinov2 0.09).

## Cosa NON si può concludere
- (Aggiornato 4 nov: i 5 modelli senza outlier sono stati ricontrollati su Pets, vedi sotto.)
- Il test held-out è su 100 immagini.
- La soglia di SigLIP dipende dal dataset: il confronto su SigLIP va letto come "definizione di outlier instabile", non come robustezza.
- La novità del lavoro NON è verificata (vedi `novelty_check.md`).

## Aggiornamento 4 nov: 5 modelli senza outlier su Pets + secondo sottoinsieme di Imagenette
**Modelli senza outlier (Pets).** deit-B16, dinov2-S14, dinov2-L14, eva02clip-B16, mae-B16: `no_outliers` anche su Pets (5/5, stesso verdetto di Imagenette). Rapporti mediani 1.12-1.54, Ashman D 2.55-3.11 (< 4). DeiT ha rapporto 1.54 (>= 1.5) ma D = 2.58, quindi è escluso dal criterio D. Rilevamento concordante ora su 10/10 modelli.

**Seconda estrazione di Imagenette** (`--data-seed 1 --seed 1`, 5 modelli con outlier; immagini diverse, stesso dataset). Risultati in `compare_seed1.md`.
| modello | thr A (seed 0) / B (seed 1) | k A / B | Jaccard A-B | successo set A su B | successo set B (proprio) | random |
|---|---|---|---|---|---|---|
| openclip-B16 | 54.1 / 54.4 | 3 / 3 | 1.00 | 1.00 | 1.00 | 0.00 |
| openclip-L14 | 51.9 / 52.7 | 5 / 5 | 1.00 | 0.95 | 0.95 | 0.00 |
| dinov2-B14 | 102.3 / 101.8 | 7 / 7 | 1.00 | 0.98 | 0.98 | 0.00 |
| eva02clip-L14 | 429.6 / 445.5 | 20 / 15 | 0.75 | 0.96 | 0.94 | 0.00 |
| siglip-B16 | 149.8 / 120.7 | 7 / 15 | 0.47 | **0.36** | 1.00 | 0.00 |

- Jaccard tra le tre run (Imagenette-0, Pets, Imagenette-1): OpenCLIP-B/L e DINOv2-B 1.00 ovunque. SigLIP: Pets e Imagenette-1 selezionano lo stesso set (k=15, layer 4,5, J=1.00); la run originale (k=7, layer 5) è l'anomala. EVA02-L: k=20 nella run originale, k=15 nelle altre due (J tra Pets e Imagenette-1 = 0.88).
- SigLIP: la soglia automatica varia tra le tre run (150 / 121 / 106) e k varia con essa. Spiegazione plausibile, NON verificata: con soglia più bassa il vincolo "tutti gli altri token < soglia" è più stretto e servono più neuroni. Il test per verificarlo è rilanciare SigLIP con `--thr` fisso.
- Regola r=0.25 e top-10: r=0.25 si trasferisce su SigLIP/EVA02 (1.00) ma fallisce su DINOv2-B (0.00) in entrambe le run; il top-10 data-driven oscilla (DINOv2-B 0.09 / 0.37, EVA02-L 0.88 / 0.66).
- Il successo dei set propri è 0.94-1.00; la variabilità tra run è dell'ordine di pochi punti, compatibile con un test su 100 immagini (nessun intervallo di confidenza calcolato).

Limiti aggiornati: la seconda estrazione ha un overlap residuo con la prima (circa 60 immagini su 500 attese per caso); seed unico per la selezione; EVA02-L ha rilevamento debole (rapporto 1.22).

## Test della soglia su SigLIP-B16 (4 nov): stesse immagini (data-seed 0), solo `--thr` cambia
| thr (fissa) | k causal-k | layer | successo held-out | set k=7 della run originale valutato a questa soglia |
|---|---|---|---|---|
| 149.84 (controllo) | 7 | 5 | 1.00 | 1.00 |
| 120.72 | 15 | 4,5 | 1.00 | 0.37 |
| 106.11 | 15 | 4,5 | 0.99 | 0.00 |

- Il controllo a 149.84 riproduce la run originale (stesso set, Jaccard 1.00).
- Il set a 120.72 coincide con quello trovato sulla seconda estrazione di Imagenette (J=1.00); quello a 106.11 coincide con quello di Pets (J=1.00). Quindi la differenza tra le run è spiegata dalla soglia automatica (150 / 121 / 106) e non dal campione di immagini. Il set a 7 neuroni è incluso in quello a 15 (J = 7/15).
- Lettura: per SigLIP "i register neurons" dipendono dalla soglia, perché la separazione tra outlier e bulk è debole (rapporto mediano ~1.4, Ashman D < 2.1). Il metodo causal-k va quindi presentato con k come funzione della soglia, e non come proprietà del modello.
- Non verificato: se il set da 15 neuroni funziona anche con soglia 150 (non è stato testato direttamente). Il danno collaterale di SigLIP in `collateral_results.md` è stato calcolato con il set da 7 neuroni (soglia 150): con soglia 120 il set è diverso.

## DINOv2-L a risoluzione più alta (4 nov): `no_outliers` anche a 448 e 518 px
Run con `--img-size`, 200 immagini (150 calibrazione), Imagenette, seed 0, `vit_large_patch14_dinov2.lvd142m` (timm, senza registri); norma misurata sull'output dell'ultimo blocco.
| input | token | mediana / p99 / max delle norme | massimo / mediana | rapporto mediano | D Ashman | prominenza valle | status |
|---|---|---|---|---|---|---|---|
| 224 (Imagenette, 500 img) | 257 | 83.7 / 109.8 / 153.1 | 1.83 | 1.18 | 2.75 | 1.22 | no_outliers |
| 448 | 1025 | 95.3 / 117.1 / 143.7 | 1.51 | 1.14 | 2.47 | nan | no_outliers |
| 518 | 1370 | 96.3 / 118.2 / 145.3 | 1.51 | 1.14 | 2.45 | nan | no_outliers |
- L'istogramma delle log-norme è unimodale; a 518 px c'è solo una piccola spalla verso norme BASSE (circa 200 patch), non alte.
- Quindi la risoluzione non spiega la discrepanza con il paper (configurazione per DINOv2-L nel handoff: soglia 150, top_layer 17, top_k 45; con soglia 150 nel nostro setup resta sopra soglia al più qualche patch isolata).
- Ipotesi ancora aperte, NON verificate: (a) la norma nel paper/repo è misurata in un altro punto (altro layer, dopo/prima della LayerNorm finale) o con un altro preprocessing; (b) un altro checkpoint DINOv2-L; (c) gli outlier compaiono solo con altre immagini. Per controllare (a) serve leggere `shared/algorithms.py`, `dinov2/dinov2_state.py` e `configs/` del repo degli autori (non raggiungibili dal sandbox).

## DINOv2-L: outlier visibili sul penultimo blocco (4 nov) — il `no_outliers` era un artefatto del punto di misura
Il repo degli autori (`configs/dinov2_large.yaml`) usa `detect_outliers_layer: -2`, soglia 150, `highest_layer: 17`, `top_k: 50`. Con `--detect-layer -2` (norme sull'output del blocco 22 di 24, 224 px, 500 immagini Imagenette, seed 0):
| | ultimo blocco (23) | penultimo blocco (22) |
|---|---|---|
| mediana / p99 / max delle norme | 83.7 / 109.8 / 153.1 | 50.9 / 68.1 / 592.2 |
| rapporto mediano / D di Ashman | 1.18 / 2.75 (no_outliers) | **11.19 / 23.33** (Otsu, prominenza valle 165) |
| soglia | - | 132.6 automatica; 150 manuale (paper) |
| patch outlier | - | 0.41% (circa 1.04 per immagine) |
- Gli outlier (norma ~500-590 contro ~51) nascono tra i blocchi 16 e 17 (rapporto 1.5 → 12.3), raggiungono il massimo al blocco 19 (rapporto 28) e l'ultimo blocco ne riduce la norma (max 153 al blocco 23). Il rilevamento sull'ultimo blocco non li vede.
- Saturation layer 18 (scope: neuroni nei blocchi <= 18). causal-k: **k=10, tutti nel blocco 17** (stesso `highest_layer` del paper), successo held-out 0.98 con soglia automatica e 0.98 con soglia 150; random 0.00; r=0.5 → 0.00, r=0.25 → 0.03/0.04; data-driven top-10 0.81 (soglia 132.6) e 0.97 (soglia 150); solo pesi (align_top20) top-10 → 0.00.
- Conseguenza: i verdetti `no_outliers` degli altri modelli sono validi solo per la misura sull'ultimo blocco. Da ricontrollare con `--detect-layer -2` (e con `detect_scan`, che ora salva l'esito della regola su ogni blocco).
- Limiti: un seed, 100 immagini held-out, Imagenette.

## Aggiornamento 4 nov (sera): i 4 modelli senza outlier con `--detect-layer -2` + `detect_scan`, DINOv2-L su Pets
**Regola applicata all'output di ogni blocco** (`detect_scan`, 500 immagini Imagenette):
| modello | penultimo blocco | blocchi con outlier secondo la regola | massimo D tra i blocchi |
|---|---|---|---|
| dinov2-S14 | no_outliers (rapporto 1.21, D 2.21) | nessuno | 2.82 (blocco 5) |
| eva02clip-B16 | no_outliers (1.32, 2.74) | nessuno | 2.99 (blocco 6) |
| mae-B16 | no_outliers (1.13, 2.81) | nessuno | 2.82 (blocco 9) |
| **deit-B16** | no_outliers (1.93, 3.23) | **5, 6, 7, 8** | **6.34 (blocco 7; rapporto 4.66)** |
- DINOv2-S, EVA02-CLIP-B e MAE: `no_outliers` confermato su tutti i blocchi (e su Imagenette e Pets).
- DeiT-B16: token ad alta norma tra i blocchi 5 e 8 (rapporto p99/mediana 3.2, 5.0, 5.6, 5.2 nei blocchi 5, 6, 7, 8; al blocco 7: mediana 46.6, p99 261, max 371; rapporto mediano 4.66, D 6.34, soglia automatica 97.7). Dopo il blocco 8 la norma del bulk cresce (mediana 58 → 112 al blocco 11) mentre la coda resta (p99 ~300-330), quindi la bimodalità si perde (rapporto 1.7-2.1, D ~3.1). Il verdetto `no_outliers` su DeiT valeva solo per l'ultimo blocco. Da fare: `--detect-layer 7`.
- Conseguenza generale: il rilevamento dipende dal blocco in cui si misura. I verdetti degli altri modelli con outlier (OpenCLIP, SigLIP, EVA02-L, DINOv2-B) sono stati ottenuti sull'ultimo blocco e `detect_scan` non esiste per quelle run: non sappiamo se altri blocchi darebbero un verdetto diverso o soglie diverse.
- La tabella di sensibilità (`detection_sensitivity.md`) è calcolata sulle statistiche dell'ULTIMO blocco: non include questo effetto.

**DINOv2-L su Pets (`--dataset pets --detect-layer -2 --transfer-from reg_dinov2L_det2`)**: status ok; soglia automatica 151.6 (Imagenette 132.6; paper 150), rapporto 11.07, D 27.9, 0.40% di patch outlier; saturation layer 18; causal-k k=10 (layer 17,18; su Imagenette k=10, layer 17), successo 0.95; il set di Imagenette valutato su Pets: **1.00**; r=0.5: 0.00; r=0.25: 0.05; top-10 data-driven 0.95; random 0.00; solo pesi 0.00. Un seed, 100 immagini held-out.

## DeiT-B16 con `--detect-layer 7` (4 nov, sera)
500 immagini Imagenette, seed 0, `deit_base_patch16_224.fb_in1k`, norme sull'output del blocco 7 (il blocco con D massimo in `detect_scan`).
- Rilevamento: Otsu, rapporto 4.66, D 6.34, soglia automatica 97.7; 4.06% delle patch sopra soglia (circa 8 per immagine, contro circa 1 per DINOv2-L). Distribuzione bimodale ma il gruppo alto è largo (norme circa 150-400), senza un picco stretto; prominenza della valle 4.04.
- Il rapporto outlier/normale per blocco sale da 1.04 (blocco 4) a 1.89, 3.91 e 4.66 (blocchi 5, 6, 7), poi scende (4.44, 3.98, 2.98, 2.32): saturation layer 7, scope = blocchi <= 7.
- causal-k: **k=50, blocchi 0, 4, 5, 6, 7** (nessun layer singolo basta: la scansione per layer dà 0.00 fino a k=10 per ogni layer; globale: 0.00 fino a k=20, 0.80 con k=30, 1.00 con k=50). La griglia di k è `1,2,3,5,7,10,15,20,30,50,100`: quindi il k minimo sta tra 31 e 50. Successo held-out 1.00; r=0.5: 0.00 (k=12); r=0.25: 0.53 (k=27); data-driven top-10: 0.00; solo pesi top-10: 0.00; random: 0.00.
- Meccanismo diverso dagli altri modelli: molti outlier per immagine e un insieme di neuroni distribuito su 5 blocchi, non pochi neuroni in un solo blocco.
- Limiti: un seed, 100 immagini held-out, solo Imagenette, nessun controllo su Pets; il blocco 7 è scelto a posteriori dal `detect_scan` sugli stessi dati.

## Rilevamento per blocco (`detect_scan`) sui modelli con outlier (4 nov, sera) — tabella in `detect_scan_table.md`
La run `--scan-only` sull'ultimo blocco riproduce esattamente soglia e rapporto delle run precedenti (OpenCLIP-B 54.1 / 5.90, OpenCLIP-L 51.9 / 3.84, SigLIP 149.8 / 1.48, EVA02-L 429.6 / 1.22, DINOv2-B 102.3 / 3.85): riproducibilità ok.
| modello | blocchi con outlier | blocco con rapporto massimo (rapporto / D) | ultimo blocco (rapporto / D) |
|---|---|---|---|
| openclip-B16 | 5-11 (di 12) | 6 (30.6 / 14.6) | 5.90 / 10.63 |
| openclip-L14 | 10-23 (di 24) | 10 (12.3 / 6.0) | 3.84 / 5.31 |
| siglip-B16 | 0-1, 5-11 | 6 (18.7 / 12.1) | **1.48 / 2.06** (solo regola della valle) |
| eva02clip-L14 | 22-23 (di 24) | 22 (1.25 / 2.07) | 1.22 / 2.10 |
| dinov2-B14 | 7-11 | 8 (42.6 / 6.8) | 3.85 / 8.24 |
| deit-B16 | 5-8 | 7 (4.66 / 6.34) | 1.69 / 3.09 (non segnalato) |
- Schema comune: gli outlier nascono a metà rete (blocco 5-6 nei ViT-B/16, 8 in DINOv2-B, 10 in OpenCLIP-L, 17 in DINOv2-L), raggiungono il rapporto massimo pochi blocchi dopo e poi la separazione dal bulk si riduce (le norme del bulk crescono, o l'ultimo blocco attenua gli outlier, come in DINOv2). Il blocco con la separazione migliore coincide con (o è vicino a) il saturation layer trovato dallo screening (6, 10, 5, 8, 7 per OpenCLIP-B, OpenCLIP-L, SigLIP, DINOv2-B, DeiT; DINOv2-L 18).
- **SigLIP**: sull'ultimo blocco la separazione è debole (rapporto 1.48, D 2.06) e la soglia è instabile (150 / 121 / 106 tra run). Nei blocchi 5-10 è invece netta (rapporto 7.7-18.7, D 9.9-12.1, prominenza valle 148-179). Ipotesi, NON verificata: l'instabilità di soglia e di k di SigLIP dipende dal blocco di misura. I blocchi 0 e 1 sono segnalati dalla sola regola della valle (rapporto 1.15-1.19, D < 2.3, soglia sopra il p99): probabili falsi positivi, da controllare.
- **EVA02-L**: segnalata solo nei blocchi 22-23 con la regola della valle (prominenza 5.3, rapporto 1.25, D 2.1): resta un caso marginale a qualsiasi blocco.
- DINOv2-L: la scansione per blocco non esiste (run precedente alla modifica); dai rapporti per blocco calcolati con la maschera del penultimo blocco il picco è al blocco 19 (28.3) e il saturation layer è 18.
- Limiti: una sola estrazione di immagini (400), regola con soglie di default; `detect_scan` dice dove la regola scatta, non quanto la scelta del blocco cambi i set di neuroni.

## SigLIP con `--detect-layer 6` (4 nov, sera) — verifica dell'ipotesi sull'instabilità
Tre run con norme misurate sull'output del blocco 6 (il blocco con rapporto massimo in `detect_scan`): Imagenette seed 0 (`reg_sig6_seed0`), Imagenette `--data-seed 1` (`reg_sig6_seed1`), Pets (`reg_sig6_pets`); 400 immagini di calibrazione, 100 held-out.
| run | soglia (Otsu) | rapporto / D | % patch outlier | saturation layer | k | layer scelti | successo causal-k | r=0.25 | top-10 data-driven | random |
|---|---|---|---|---|---|---|---|---|---|---|
| Imagenette seed 0 | 38.01 | 18.69 / 12.05 | 1.16% | 5 | 20 | 4, 5 | 1.00 | 0.25 | 0.00 | 0.00 |
| Imagenette seed 1 | 39.08 | 18.68 / 13.34 | 1.14% | 5 | 20 | 4, 5 | 1.00 | 0.27 | 0.00 | 0.00 |
| Pets | 39.71 | 17.59 / 12.86 | 1.15% | 5 | 20 | 4, 5 | 1.00 | 0.16 | 0.00 | 0.00 |
- Soglia: 38.0 / 39.1 / 39.7 (variazione ~4%), contro 150 / 121 / 106 all'ultimo blocco (variazione ~40%). Rapporto 17.6-18.7 e D 12-13 su tutte e tre. Metodo sempre Otsu (non la regola della valle).
- Il set causal-k (k=20, blocchi 4 e 5) è **identico** nelle tre run (Jaccard 1.00); trasferito da seed 0 a seed 1 e a Pets il successo resta 1.00 (Wilson CI su 100 immagini ~[0.96, 1.00]). La curva k→successo è la stessa: 0.00 fino a k=10, 0.36-0.42 a k=15 su Imagenette (0.16 su Pets), 1.00 a k=20.
- Confronto con le run sull'ultimo blocco: il set k=20 ha Jaccard 0.75 con quello k=15 e 0.35 con quello k=7. I k diversi (7 / 15) erano quindi in parte un effetto della soglia instabile sull'ultimo blocco; il set dipende anche dal criterio di successo (soglia sul blocco di misura), quindi i set non sono direttamente confrontabili.
- Baseline: r=0.25 qui ottiene solo 0.16-0.27 contro 1.00 di causal-k (su Pets 0.16, e il k=13 della regola è meno di 20); top-10 data-driven e solo-pesi 0.00. Per SigLIP al blocco 6, causal-k serve davvero.
- Conclusione: l'instabilità di soglia e di k di SigLIP dipendeva dal blocco di misura (ultimo blocco: rapporto 1.48, D 2.06). Verificato su 3 run, **non** ancora: collateral damage a k=20, altri valori di blocco (5, 7), altri modelli con una regola di scelta del blocco (il blocco 6 è stato scelto a posteriori dallo `detect_scan` sugli stessi dati).

## DINOv2-L: `detect_scan` (`reg_scan_dinov2L`, `--scan-only`, ultimo blocco = 23)
- Blocchi con outlier: 17-22 (di 24; 0-23). Rapporto mediano / D per blocco: 17: 12.4 / 14.8; 18: 22.8 / 38.5; **19: 28.3 / 33.6 (massimo)**; 20: 20.0 / 30.1; 21: 14.8 / 25.0; 22: 11.2 / 23.3. Soglia automatica (Otsu): 34, 77, 103, 103, 111, 133.
- L'ultimo blocco (23) non è segnalato (rapporto 1.18, D 2.75): coerente con l'attenuazione degli outlier da parte dell'ultimo blocco (max 592 → 153). Il blocco -2 usato dagli autori (22) è segnalato, ma non è il più netto: il picco di separazione è al blocco 19, saturation layer 18.
- Con questa riga la tabella `detect_scan_table.md` ora copre 10 modelli (3 senza outlier su nessun blocco: DINOv2-S, EVA02-B, MAE).

## Rilevamento sul blocco con rapporto massimo, tutti i modelli con outlier (4 nov, pomeriggio) — cartelle `reg_blk_*`
Regola: `--detect-layer` = blocco con rapporto mediano massimo in `detect_scan` (OpenCLIP-B16 6, DINOv2-B14 8, OpenCLIP-L14 10, EVA02-L14 22). Tre run per modello (Imagenette seed 0, `--data-seed 1`, Pets, set trasferito dal seed 0); EVA02-L solo seed 0. Il blocco è scelto a posteriori sugli stessi dati di calibrazione; 100 immagini held-out.
| modello (blocco) | ultimo blocco: soglia / rapporto / k / layer | blocco scelto: soglia (seed0 / seed1 / Pets) | rapporto / D | k | layer | successo causal-k (seed0 / seed1 / Pets) | Jaccard set tra run |
|---|---|---|---|---|---|---|---|
| openclip-B16 (6) | 54.1 / 5.90 / 3 / 6 | 22.8 / 22.8 / 22.9 | 30.6 / 14.6 | 5 | 6 | 1.00 / 1.00 / 1.00 | 1.00 |
| dinov2-B14 (8) | 102.3 / 3.85 / 7 / 8 | 47.6 / 47.1 / 49.3 | 42.6 / 6.8 | 5 | 7, 8 | 1.00 / 1.00 / 1.00 | 1.00 |
| openclip-L14 (10) | 51.9 / 3.84 / 5 / 10 | 27.0 / 27.1 / 28.0 | 12.3 / 6.0 | 10 | 9, 10 | 0.98 / 1.00 / 1.00 | 1.00 |
| eva02clip-L14 (22) | 429.6 / 1.22 / 20 / 4, 8-17 | 432.1 (solo valle) | 1.25 / 2.07 | 20 | 4, 8-17 | 0.96 | (non ripetuta) |
- **Stabilità:** sul blocco scelto soglia e set sono stabili tra immagini e dataset (soglia entro ~4%, set identico, successo trasferito 1.00 su OpenCLIP-B e DINOv2-B, 0.98-1.00 su OpenCLIP-L). Per questi tre modelli lo erano già sull'ultimo blocco (k 3/3/3, 7/7/7, 5/5/5): la scelta del blocco non era necessaria per la stabilità, a differenza di SigLIP (k 7/15/15 → 20/20/20).
- **k cambia con il blocco:** OpenCLIP-B 3 → 5, DINOv2-B 7 → 5, OpenCLIP-L 5 → 10. Jaccard tra set ultimo blocco e blocco scelto: 0.60, 0.50, 0.50 (OpenCLIP-B e L: il set vecchio è contenuto nel nuovo; DINOv2-B: no, 4 neuroni in comune). Il k minimo dipende dal blocco e dalla soglia con cui si definisce il successo, quindi non è una proprietà del modello da sola.
- **Baseline r=0.25:** OpenCLIP-B resta 1.00. OpenCLIP-L passa da 1.00 (ultimo blocco) a 0.04-0.10 (blocco 10): il confronto "la regola semplice basta" dipende dal blocco di misura. DINOv2-B: 0.00 all'ultimo blocco, 0.02-0.10 al blocco 8 (fallisce in entrambi). Il data-driven top-10 ha successo 1.00 su OpenCLIP-B, DINOv2-B e OpenCLIP-L (0.98 sul seed 0), il random 0.00 ovunque.
- **EVA02-L:** soglia 432 (regola della valle, rapporto 1.25, D 2.07), k=20 con gli stessi layer dell'ultimo blocco (Jaccard 1.00), successo 0.96, r=0.25 1.00, top-10 data-driven 0.74. Resta un caso marginale: l'insieme è molto distribuito (11 layer) e il rilevamento si appoggia solo alla valle.
- Limiti: blocco scelto a posteriori; un solo seed di calibrazione per set (i seed 1 e Pets sono run indipendenti di selezione, ma stessa regola di blocco); Wilson CI su 100 immagini ~[0.96, 1.00] per successo 1.00; collateral non ancora ripetuto sul blocco scelto per questi modelli.

## DeiT-B16 al blocco 7: seconda estrazione di immagini e Pets (4 nov, sera) — `reg_deit7_seed0/seed1/pets`
La run seed 0 rifatta in una nuova sessione riproduce la precedente (`reg_deit_det7`): soglia 97.67, k=50, stessi 50 neuroni (50/50 in comune), blocchi 0, 4, 5, 6, 7.
| run | soglia | rapporto / D | % patch outlier | k | successo causal-k | r=0.25 (k=27) | top-10 | random |
|---|---|---|---|---|---|---|---|---|
| Imagenette seed 0 | 97.7 | 4.66 / 6.34 | 4.1 | 50 | 1.00 | 0.53 | 0.00 | 0.00 |
| Imagenette seed 1 | 98.1 | 4.71 / 6.43 | 3.9 | 50 | 1.00 | 0.42 | 0.00 | 0.00 |
| Pets | 98.0 | 4.72 / 6.29 | 3.7 | 50 | 1.00 | 0.48 | 0.00 | 0.00 |
- Soglia stabile (~0.4%), k=50 in tutte e tre (scansione: 0.00 fino a k=20, 0.72-0.80 a k=30, 1.00 a k=50). Il k minimo sta quindi tra 31 e 50 (griglia). Set causal-k: Jaccard 1.00 tra seed 0 e seed 1, 0.82 tra seed 0 e Pets (e tra seed 1 e Pets): 41 neuroni su 50 in comune.
- Il set del seed 0 trasferito: successo 1.00 su seed 1 e su Pets (Wilson CI su 100 immagini ~[0.96, 1.00]). La regola r=0.25 prende 0.42-0.53 e il top-10 data-driven 0.00: per DeiT servono molti neuroni e la regola semplice non basta.
- Limiti: blocco 7 scelto a posteriori dal `detect_scan`; k a griglia grossolana; un seed di calibrazione per estrazione; collateral di DeiT misurato solo sul seed 0 (`collateral_results.md`).
