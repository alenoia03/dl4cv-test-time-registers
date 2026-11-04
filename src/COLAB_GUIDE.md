# Nucleo 3 – screening dei ViT su Colab (istruzioni passo passo)

Serve solo un account Google. Non bisogna scrivere codice: si copiano 5 celle. File necessario: `reg_screen.py`.

## 0. Preparazione (una volta)
1. Vai su colab.research.google.com → **Nuovo notebook**.
2. Menu **Runtime → Cambia tipo di runtime → T4 GPU → Salva**.
3. Scarica `reg_screen.py` dal progetto (cartella `claude/`) sul tuo computer.

## 1. Cella 1 – installa le librerie
Incolla ed esegui (▶):
```
!pip -q install open_clip_torch timm
```
Se compare un avviso su "riavviare la sessione", ignoralo.

## 2. Cella 2 – carica lo script
```
from google.colab import files
files.upload()
```
Clicca "Scegli file" e seleziona `reg_screen.py`. Deve comparire "Saving reg_screen.py".

## 3. Cella 3 – prova rapida (smoke test, senza scaricare nulla)
```
!python reg_screen.py --smoke-test
```
Controlla che l'ultima riga sia **`SMOKE TEST PASSED (mechanics only)`**. Verifica solo che il codice giri (pesi casuali): i numeri stampati non hanno alcun significato. Se vedi `FAILED` o un errore, copia tutto l'output e mandalo ad Alessandro; non andare avanti.

## 4. Cella 4 – esperimento vero
Ognuno lancia **solo i modelli assegnati** (proposta di divisione, modificabile):

| Chi | Modelli |
|---|---|
| A | `openclip-B16,openclip-L14` |
| B | `siglip-B16,eva02clip-B16,eva02clip-L14` |
| C | `dinov2-S14,dinov2-B14,dinov2-L14,deit-B16,mae-B16` |

Esempio per A (cambia solo la lista dopo `--models`):
```
!python reg_screen.py --models openclip-B16,openclip-L14
```
- La prima volta scarica i pesi e circa 300 MB di immagini (Imagenette): è normale.
- Per ogni modello compaiono righe `[nome-modello] ...`. Alla fine una tabella e `saved in reg_screen_out`.
- Se la sessione cade o si ferma: riapri Colab, rifai le Celle 1, 2 e rilancia **lo stesso comando della Cella 4**. I modelli già finiti vengono saltati.
- Se compare `CUDA out of memory`: aggiungi `--bs 8` al comando.
- Se un modello stampa `ERROR`, gli altri continuano comunque. Il testo dell'errore è nel suo file `.json` (campo `traceback`): mandalo ad Alessandro.
- Tempi: non li ho cronometrati su T4. I modelli L/14 sono i più lenti; se uno impiega più di ~30 minuti, scrivimelo.

## 5. Cella 5 – scarica i risultati
```
!zip -qr reg_screen_out.zip reg_screen_out
from google.colab import files
files.download('reg_screen_out.zip')
```
Metti i file `.json` nella cartella `results/` del repo e le immagini `.png` in `figures/`. Mandami anche `summary.md`.

## 6. Danno collaterale (secondo script: `reg_collateral.py`)
Serve **dopo** lo screening: legge i JSON di `reg_screen_out` (neuroni scelti e soglia) e misura cosa cambia con/senza registro.
1. Carica **entrambi** i file nella stessa cartella: `reg_screen.py` e `reg_collateral.py` (prima `!rm -f reg_screen*.py reg_collateral*.py`).
2. Carica anche la cartella dei risultati dello screening: `!unzip -q reg_screen_out.zip` (se hai fatto lo zip nella Cella 5, caricalo con `files.upload()`).
3. Smoke test: `!python reg_collateral.py --smoke-test` (alla fine deve stampare `SMOKE TEST PASSED`).
4. Run vera (modelli con registro funzionante; ~10-25 min in tutto su T4, non cronometrato):
```
!python reg_collateral.py --models openclip-B16,openclip-L14,siglip-B16,eva02clip-L14,dinov2-B14
```
5. Scarica: `!zip -qr reg_collateral_out.zip reg_collateral_out` e poi `files.download('reg_collateral_out.zip')`.
Se un modello dà `CUDA out of memory`, aggiungi `--bs 8`. Se la sessione cade, rilancia lo stesso comando: i modelli già finiti vengono saltati.

## 7. Controllo di robustezza su un altro dataset (Oxford Pets)
Verifica che rilevamento e neuroni trovati su Imagenette valgano anche su altre immagini.
1. Carica `reg_screen.py` (nuova versione) e `reg_compare.py` (`!rm -f reg_screen*.py reg_compare*.py` prima) e la cartella `reg_screen_out` della run su Imagenette (`reg_screen_out.zip` + `!unzip -q reg_screen_out.zip`; controlla con `!ls reg_screen_out`: devono esserci i JSON).
2. Smoke test: `!python reg_screen.py --smoke-test`.
3. Run (scarica circa 800 MB di immagini la prima volta):
```
!python reg_screen.py --dataset pets --out-dir reg_screen_pets --transfer-from reg_screen_out
!python reg_compare.py reg_screen_out reg_screen_pets --out compare_pets.md
```
Per i modelli da fare per primi: `--models openclip-B16,openclip-L14,siglip-B16,eva02clip-L14,dinov2-B14` (quelli con outlier), poi tutti gli altri senza `--models`.
4. Scarica `reg_screen_pets` e `compare_pets.md` (zip + `files.download`).

## 8. Secondo seed su Imagenette (stabilità di soglia, k e insiemi)
`--data-seed` cambia le immagini estratte dal dataset (con 0 si ottiene lo stesso sottoinsieme delle run precedenti). `--seed` cambia solo il patch bersaglio e il controllo random: da solo NON ricampiona le immagini.
1. Carica `reg_screen.py` (versione con `--data-seed`), `reg_compare.py` e la cartella `reg_screen_out` (`!unzip -q reg_screen_out.zip`).
2. Smoke test: `!python reg_screen.py --smoke-test`.
3. Run (Imagenette è già scaricato dalla run normale; altrimenti ~300 MB):
```
!python reg_screen.py --data-seed 1 --seed 1 --out-dir reg_screen_seed1 --transfer-from reg_screen_out --models openclip-B16,openclip-L14,siglip-B16,eva02clip-L14,dinov2-B14
!python reg_compare.py reg_screen_out reg_screen_seed1 --out compare_seed1.md
```
4. Scarica: `!zip -qr reg_screen_seed1.zip reg_screen_seed1 compare_seed1.md` e `files.download('reg_screen_seed1.zip')`.

## Cosa significano i risultati (da leggere in breve)
- `status = no_outliers`: il modello **non ha** token a norma alta (non è un errore, è un risultato).
- `status = ok`: sono stati trovati outlier; `k` è il numero di neuroni selezionati, `succ_*` è la frazione di immagini in cui spostare quei neuroni sposta l'outlier (1.00 = sempre).
- Il `.png` di ogni modello mostra: istogramma delle norme con la soglia, norma degli outlier layer per layer, score per layer.
- Tutte le soglie sono calcolate automaticamente; le regole sono euristiche e vanno controllate guardando il `.png` (es. la soglia deve cadere nel "vuoto" tra i due gruppi di norme).
