# Verifica sui JSON del 26 nov: controllo random e regola r=0.5 (nessuna nuova run)

Fonti: `reg_ext_out/screen_*/summary.md` (5 modelli aggiunti), `reg_blk_ob16_seed0/openclip-B16.json`, `reg_blk_db14_seed0/dinov2-B14.json`, `reg_auth_sets/dinov2-L14.json` (campo `causal.rule_r0.5`), `final_table.md`. Successo causale su 100 immagini held-out, seed 0.

## Controllo random (neuroni casuali negli stessi layer): `succ_random10`
- 5 modelli di `reg_ext.py`: DeiT-S 0.00, augreg-B 0.00, CLIP OpenAI B 0.00, CLIP OpenAI L 0.00, DeiT-III-B 0.00.
- 7 modelli di `final_table.md`: 0.00 in tutti.
- Quindi "0.00 in tutti i 12 modelli con outlier" è confermato dai dati. (Il controllo "random_matched" del compito denso è un'altra cosa: misura l'outlier rimasto, non il successo causale.)

## Regola r = 0.5 (tieni i neuroni con punteggio >= 0.5 x massimo): `succ_rule05` / `causal.rule_r0.5.success`
| modello | k della regola | successo r=0.5 |
|---|---|---|
| OpenCLIP-B/16 | 2 | 0.00 |
| DINOv2-B/14 | 3 | 0.03 |
| DINOv2-L/14 | 4 | 0.00 |
| DeiT-S/16 | 4 | 0.01 |
| augreg ViT-B/16 | 8 | 0.00 |
| CLIP OpenAI B/16 | 3 | 0.00 |
| CLIP OpenAI L/14 | 4 | 0.00 |
| DeiT-III-B/16 | 2 | 0.00 |

Massimo 0.03 su questi 8 modelli. Non trovati nei file che avevo allora: OpenCLIP-L, DeiT-B, SigLIP-B, EVA02-L (vedi l'aggiornamento del 2 dic in fondo).
Con r = 0.25 il successo non è coerente: 0.03-1.00 sui 7 modelli di `final_table.md` (OpenCLIP-B 1.00, EVA02-L 1.00, DeiT-B 0.53, SigLIP 0.25, OpenCLIP-L 0.10, DINOv2-B 0.03, DINOv2-L 0.03).

## Errata
Nei due documenti `script_presentazione.md` e `spiegazione_script.md` il 26 nov avevo scritto un avviso di correzione dicendo che la frase "r=0.5, successo <= 0.10" non era supportata e che il random "in tutti i 12" andava riverificato. Quell'avviso era sbagliato: avevo cercato solo nelle tabelle markdown. Vale questa nota: la frase originale è corretta, e il random a 0.00 è confermato su 12. Il testo delle due sezioni modificate (r=0.25 da 0.03 a 1.00; r=0.5 con outlier residuo nel 98.8-100% delle immagini sui 4 modelli recenti) resta vero ma meno forte del dato.

## Aggiornamento 2 dic 2026 (letto dai JSON del repo, `causal.rule_r0.5.success`)
I quattro modelli "non trovati" erano nel repo: OpenCLIP-L 0.02, DeiT-B 0.00, SigLIP-B 0.00, EVA02-L 0.09 (JSON `detect_block_rule/ol14_seed0`, `deit_detect_layer7_robustness/seed0`, `siglip_block6/seed0`, `detect_block_rule/eva_seed0`). Con DeiT-III-B (0.00) la regola r=0.5 ha successo <= 0.09 su tutti i 12 modelli con outlier (<= 0.03 su 11 di essi; l'unico sopra è EVA02-L, 0.09). Con r=0.25 il successo va da 0.00 a 1.00 sugli 11 modelli validi (in più rispetto ai 7 sopra: CLIP OpenAI B 0.00, CLIP OpenAI L 0.03, DeiT-S 0.85, augreg 0.97). Il limite "<= 0.10" della frase originale è dunque supportato su tutti i modelli, non solo su 8. Tabella completa: `results/notes/report_tables.md` (generata da `src/report_tables.py`).
