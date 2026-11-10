# Margine della regola di rilevamento: al blocco scelto e su tutti i blocchi (5 nov 2026; statistiche salvate, nessuna nuova run)

Regola: segnalato se (rapporto mediano >= 1.5 E D di Ashman >= 4.0) OPPURE prominenza della valle >= 4.0.
**Fattore di margine** di un blocco = max( min(rapporto/1.5, D/4.0), prominenza/4.0 ): >= 1 segnalato, < 1 non segnalato. E' il fattore per cui si potrebbero scalare TUTTE E TRE le soglie insieme prima che il verdetto cambi (una soglia alla volta non e' informativa: la regola e' un OR e i due rami si coprono a vicenda).
Limiti: le soglie interne di Otsu (dimensione delle classi) e della valle non sono rivalutate; una sola estrazione di 400 immagini (seed 0); i margini sono descrittivi, non intervalli di confidenza.

## (a) Al blocco scelto per ogni modello

| modello | blocco | rapporto (soglia 1.5) | D (soglia 4.0) | prominenza valle (soglia 4.0) | ramo Otsu | ramo valle | fattore di margine |
|---|---|---|---|---|---|---|---|
| OpenCLIP-B/16 | 6 | 30.59 | 14.55 | 262.17 | si (3.6x) | si (65.5x) | 65.54 |
| OpenCLIP-L/14 | 10 | 12.25 | 6.00 | 4.38 | si (1.5x) | si (1.1x) | 1.50 |
| DINOv2-B/14 | 8 | 42.58 | 6.82 | 11.01 | si (1.7x) | si (2.8x) | 2.75 |
| DeiT-B/16 | 7 | 4.66 | 6.34 | 4.04 | si (1.6x) | si (1.0x) | 1.58 |
| SigLIP-B/16 | 6 | 18.69 | 12.05 | 175.00 | si (3.0x) | si (43.8x) | 43.75 |
| DINOv2-L/14 | 22 | 11.19 | 23.33 | 165.25 | si (5.8x) | si (41.3x) | 41.31 |
| EVA02-CLIP-L/14 | 22 | 1.25 | 2.07 | 5.27 | no (0.52x) | si (1.3x) | 1.32 |

Lettura: al blocco scelto il margine e' enorme (>= 10) per OpenCLIP-B/16, SigLIP-B/16, DINOv2-L/14; per gli altri e' modesto (1.3-2.8): EVA02-CLIP-L/14 passa solo con la regola della valle (rapporto 1.25 e D 2.07 sono sotto le soglie), e per OpenCLIP-L/14 e DeiT-B/16 la valle e' a 1.1x / 1.0x della soglia (regge il ramo Otsu, 1.5x / 1.6x).

## (b) Su tutti i blocchi: verdetto del modello = "almeno un blocco segnalato" (10 modelli, 400 immagini Imagenette, seed 0)

Verifica: ai default la regola riproduce `has_outliers` salvato in ogni blocco di ogni modello (asserzione nello script). Fattore di margine del modello = massimo sui blocchi.

| modello | verdetto | blocchi segnalati | blocco con margine massimo | fattore di margine | (ramo Otsu / ramo valle) |
|---|---|---|---|---|---|
| OpenCLIP-B/16 | outlier | 7/12 | 6 | 65.54 | 3.64 / 65.54 |
| OpenCLIP-L/14 | outlier | 14/24 | 11 | 1.52 | 1.52 / 0.99 |
| DINOv2-B/14 | outlier | 5/12 | 11 | 5.12 | 2.06 / 5.12 |
| DeiT-B/16 | outlier | 4/12 | 7 | 1.58 | 1.58 / 1.01 |
| SigLIP-B/16 | outlier | 9/12 | 7 | 44.69 | 3.02 / 44.69 |
| DINOv2-L/14 | outlier | 6/24 | 19 | 44.88 | 8.41 / 44.88 |
| EVA02-CLIP-L/14 | outlier | 2/24 | 23 | 1.32 | 0.53 / 1.32 |
| DINOv2-S/14 | nessun outlier | 0/12 | 5 | 0.71 | 0.71 / 0.00 |
| EVA02-CLIP-B/16 | nessun outlier | 0/12 | 6 | 0.75 | 0.75 / 0.00 |
| MAE-B/16 | nessun outlier | 0/12 | 9 | 0.70 | 0.70 / 0.00 |

Se si scalano insieme le tre soglie del fattore s (rapporto 1.5s, D 4s, valle 4s), un modello e' segnalato quando il suo margine e' >= s: nessun verdetto cambia per **0.75 < s <= 1.32** (soglie da 1.12 / 3.0 / 3.0 a 1.98 / 5.3 / 5.3). Il default s=1 sta dentro, ma la finestra e' stretta: sopra 1.32 EVA02-CLIP-L/14 non e' piu' segnalato; sotto 0.75 diventerebbero segnalati i modelli senza outlier (il piu' vicino: EVA02-CLIP-B/16).

Nota: il blocco con margine massimo puo' differire dal blocco con rapporto mediano massimo usato come blocco scelto (es. OpenCLIP-L/14: 11 contro 10) perche' il margine include D e la valle.

