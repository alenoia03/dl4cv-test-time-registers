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
