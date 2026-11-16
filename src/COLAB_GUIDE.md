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

## 9. DINOv2-L a risoluzione più alta (`--img-size`)
Il verdetto `no_outliers` di DINOv2-L (e di DeiT/MAE) è stato ottenuto a 224 px. Il paper usa DINOv2-L con outlier (soglia 150, top_layer 17), quindi si controlla se a risoluzione più alta compaiono. `--img-size` vale solo per i modelli timm (DINOv2, DeiT, MAE); i pesi di posizione vengono ricampionati da timm.
1. Carica `reg_screen.py` (versione con `--img-size`) e `reg_compare.py`. Smoke test: `!python reg_screen.py --smoke-test`.
2. Run (meno immagini e batch piccolo: più lento e più memoria; tempi non misurati):
```
!python reg_screen.py --models dinov2-L14 --img-size 448 --n-images 200 --n-causal 50 --bs 4 --out-dir reg_dinov2L_448
!python reg_screen.py --models dinov2-L14 --img-size 518 --n-images 200 --n-causal 50 --bs 4 --out-dir reg_dinov2L_518
```
Se compare `CUDA out of memory`: `--bs 2`. Se un run supera ~30 minuti, interrompi e scrivimelo.
3. Scarica: `!zip -qr reg_dinov2L.zip reg_dinov2L_448 reg_dinov2L_518` e `files.download('reg_dinov2L.zip')`.
Leggi il risultato guardando `status` (ok / no_outliers), il rapporto mediano, D di Ashman, e la figura.

### 9b. Protocollo del repo degli autori: norme misurate sul penultimo blocco (`--detect-layer -2`)
Nel repo degli autori `configs/dinov2_large.yaml` ha `detect_outliers_layer: -2`, `register_norm_threshold: 150`, `highest_layer: 17`, `top_k: 50`: le norme si misurano sull'output del penultimo blocco, non dell'ultimo. `--detect-layer` (default -1 = vecchio comportamento) permette lo stesso. Il JSON ora salva anche `norm_by_layer` (mediana, p99 e massimo delle norme per ogni blocco).
```
!python reg_screen.py --models dinov2-L14 --detect-layer -2 --out-dir reg_dinov2L_det2
!python reg_screen.py --models dinov2-L14 --detect-layer -2 --thr 150 --out-dir reg_dinov2L_det2_thr150
!zip -qr reg_dinov2L_det2.zip reg_dinov2L_det2 reg_dinov2L_det2_thr150
from google.colab import files; files.download('reg_dinov2L_det2.zip')
```
Il primo run usa la regola automatica; il secondo la soglia 150 del paper (se il primo non trova outlier). Richiede la versione di `reg_screen.py` con `--detect-layer`. Se compare `CUDA out of memory`, aggiungi `--bs 8`.

### 9c. Dopo la scoperta su DINOv2-L: ricontrollo dei modelli senza outlier + danno collaterale di DINOv2-L
Serve la versione di `reg_screen.py` con `--detect-layer` e `detect_scan` (esito della regola su ogni blocco, salvato nel JSON) e `reg_collateral.py` aggiornato (legge da solo il blocco di rilevamento dal JSON dello screening).
1. Modelli senza outlier sull'ultimo blocco, rilevamento sul penultimo (i tempi non sono misurati; sono modelli piccoli o medi):
```
!python reg_screen.py --models deit-B16,dinov2-S14,eva02clip-B16,mae-B16 --detect-layer -2 --out-dir reg_screen_det2
```
2. Danno collaterale di DINOv2-L (serve `reg_dinov2L_det2`, la cartella della run con `--detect-layer -2`):
```
!python reg_collateral.py --smoke-test
!python reg_collateral.py --models dinov2-L14 --screen-dir reg_dinov2L_det2 --out-dir reg_collateral_dinov2L
```
3. Facoltativo, robustezza di DINOv2-L su Pets:
```
!python reg_screen.py --models dinov2-L14 --detect-layer -2 --dataset pets --out-dir reg_dinov2L_det2_pets --transfer-from reg_dinov2L_det2
```
4. Scarica: `!zip -qr det2.zip reg_screen_det2 reg_collateral_dinov2L reg_dinov2L_det2_pets` e `files.download('det2.zip')` (ometti le cartelle non create).

### 9d. DeiT-B16: outlier tra i blocchi 5 e 8 (`--detect-layer 7`)
`detect_scan` ha trovato outlier su DeiT-B16 nei blocchi 5-8 (massimo al blocco 7: rapporto 4.66, D 6.34), invisibili sull'ultimo blocco. Run completa su quel blocco (`--detect-layer` accetta anche indici positivi) e danno collaterale:
```
!python reg_screen.py --models deit-B16 --detect-layer 7 --out-dir reg_deit_det7
!python reg_collateral.py --models deit-B16 --screen-dir reg_deit_det7 --out-dir reg_collateral_deit
!zip -qr deit_det7.zip reg_deit_det7 reg_collateral_deit
from google.colab import files; files.download('deit_det7.zip')
```
Il risultato `no_outliers` può comunque ripresentarsi se la run su quel blocco non trova un insieme di neuroni: in quel caso il JSON ha `status: no_outliers` o l'errore nel campo `traceback`.

### 9e. `detect_scan` sui 5 modelli con outlier (solo rilevamento, veloce)
`--scan-only` esegue solo il rilevamento (sull'ultimo blocco, come le run precedenti) e salva nel JSON l'esito della regola su OGNI blocco (`detect_scan`), senza selezione dei neuroni né test causali. Serve a sapere se per questi modelli altri blocchi darebbero verdetti o soglie diverse.
```
!python reg_screen.py --scan-only --models openclip-B16,openclip-L14,siglip-B16,eva02clip-L14,dinov2-B14 --out-dir reg_scan5
!zip -qr reg_scan5.zip reg_scan5
from google.colab import files; files.download('reg_scan5.zip')
```
Smoke test prima: `!python reg_screen.py --smoke-test`. Richiede la versione di `reg_screen.py` con `--scan-only`. Il JSON ha `status: scan_only`.

### 9f. SigLIP-B16 rilevato sul blocco con separazione migliore (`--detect-layer 6`) + scansione di DINOv2-L
Test dell'ipotesi che l'instabilità di soglia e di k di SigLIP dipenda dal blocco di misura (sull'ultimo blocco: rapporto 1.48, D 2.06; sul blocco 6: rapporto 18.7, D 12.1). Tre run (Imagenette seed 0, Imagenette con altre immagini, Pets) e confronto:
```
!python reg_screen.py --models siglip-B16 --detect-layer 6 --out-dir reg_sig6_seed0
!python reg_screen.py --models siglip-B16 --detect-layer 6 --data-seed 1 --seed 1 --out-dir reg_sig6_seed1 --transfer-from reg_sig6_seed0
!python reg_screen.py --models siglip-B16 --detect-layer 6 --dataset pets --out-dir reg_sig6_pets --transfer-from reg_sig6_seed0
!python reg_compare.py reg_sig6_seed0 reg_sig6_seed1 --out compare_sig6_seed1.md
!python reg_compare.py reg_sig6_seed0 reg_sig6_pets --out compare_sig6_pets.md
!python reg_screen.py --scan-only --models dinov2-L14 --out-dir reg_scan_dinov2L
!zip -qr sig6.zip reg_sig6_seed0 reg_sig6_seed1 reg_sig6_pets reg_scan_dinov2L compare_sig6_seed1.md compare_sig6_pets.md
from google.colab import files; files.download('sig6.zip')
```
Il passo Pets scarica le immagini la prima volta (circa 800 MB). Se la sessione è nuova: `pip install open_clip_torch timm`, ricarica `reg_screen.py` e `reg_compare.py`.

### 9g. Danno collaterale di SigLIP-B16 con il set del blocco 6 (k=20)
Serve la cartella `reg_sig6_seed0` (set causal-k k=20, blocchi 4 e 5, soglia 38.0 sul blocco 6; `reg_collateral.py` legge il blocco di rilevamento dal JSON). Stesso protocollo del collateral di SigLIP con k=15 (`reg_collateral_siglip120`), per il confronto.
```
!rm -f reg_screen*.py reg_collateral*.py
from google.colab import files; files.upload()   # reg_screen.py e reg_collateral.py aggiornati
!pip -q install open_clip_torch timm
!python reg_collateral.py --smoke-test
!python reg_collateral.py --models siglip-B16 --screen-dir reg_sig6_seed0 --out-dir reg_collateral_siglip_b6
!zip -qr collateral_siglip_b6.zip reg_collateral_siglip_b6
files.download('collateral_siglip_b6.zip')
```
Prima di rilanciare, ricarica la cartella `reg_sig6_seed0` in Colab (zip e `!unzip -q`) se la sessione è nuova.

### 9h. Regola unica di scelta del blocco: rilevamento sul blocco con rapporto massimo (`detect_scan`)
Blocco = massimo rapporto mediano tra i blocchi segnalati (`detect_scan_table.md`): OpenCLIP-B16 → 6, OpenCLIP-L14 → 10, DINOv2-B14 → 8, EVA02-L14 → 22 (caso marginale, solo seed 0). Per ogni modello: seed 0, altre immagini Imagenette (`--data-seed 1`) e Pets, con trasferimento del set dal seed 0. `--detect-layer` vale per tutta la run, quindi una riga per modello.
```
!rm -f reg_screen*.py reg_compare*.py
from google.colab import files; files.upload()   # reg_screen.py e reg_compare.py
!pip -q install open_clip_torch timm
!python reg_screen.py --smoke-test

!python reg_screen.py --models openclip-B16 --detect-layer 6 --out-dir reg_blk_ob16_seed0
!python reg_screen.py --models openclip-B16 --detect-layer 6 --data-seed 1 --seed 1 --out-dir reg_blk_ob16_seed1 --transfer-from reg_blk_ob16_seed0
!python reg_screen.py --models openclip-B16 --detect-layer 6 --dataset pets --out-dir reg_blk_ob16_pets --transfer-from reg_blk_ob16_seed0

!python reg_screen.py --models dinov2-B14 --detect-layer 8 --out-dir reg_blk_db14_seed0
!python reg_screen.py --models dinov2-B14 --detect-layer 8 --data-seed 1 --seed 1 --out-dir reg_blk_db14_seed1 --transfer-from reg_blk_db14_seed0
!python reg_screen.py --models dinov2-B14 --detect-layer 8 --dataset pets --out-dir reg_blk_db14_pets --transfer-from reg_blk_db14_seed0

!python reg_screen.py --models openclip-L14 --detect-layer 10 --out-dir reg_blk_ol14_seed0
!python reg_screen.py --models openclip-L14 --detect-layer 10 --data-seed 1 --seed 1 --out-dir reg_blk_ol14_seed1 --transfer-from reg_blk_ol14_seed0
!python reg_screen.py --models openclip-L14 --detect-layer 10 --dataset pets --out-dir reg_blk_ol14_pets --transfer-from reg_blk_ol14_seed0

!python reg_screen.py --models eva02clip-L14 --detect-layer 22 --out-dir reg_blk_eva_seed0

!python reg_compare.py reg_blk_ob16_seed0 reg_blk_ob16_seed1 --out compare_blk_ob16_seed1.md
!python reg_compare.py reg_blk_ob16_seed0 reg_blk_ob16_pets --out compare_blk_ob16_pets.md
!python reg_compare.py reg_blk_db14_seed0 reg_blk_db14_seed1 --out compare_blk_db14_seed1.md
!python reg_compare.py reg_blk_db14_seed0 reg_blk_db14_pets --out compare_blk_db14_pets.md
!python reg_compare.py reg_blk_ol14_seed0 reg_blk_ol14_seed1 --out compare_blk_ol14_seed1.md
!python reg_compare.py reg_blk_ol14_seed0 reg_blk_ol14_pets --out compare_blk_ol14_pets.md
!zip -qr blk.zip reg_blk_* compare_blk_*.md
files.download('blk.zip')
```
Ordine pensato per salvare prima i modelli piccoli: se la sessione cade a metà, scarica quello che c'è con lo `zip` (le cartelle già complete restano). Il passo Pets scarica le immagini la prima volta (circa 800 MB).

### 9i. Collateral sul blocco scelto (OpenCLIP-B/L, DINOv2-B) + DeiT-B16 (blocco 7) su altre immagini e su Pets
Collateral: serve `reg_blk_seed0_all.zip` (JSON e score dei tre seed 0 di 9h, in una sola cartella). DeiT: la run seed 0 al blocco 7 viene rifatta nella stessa sessione (stessi dati e seed: deve riprodurre k e set di `reg_deit_det7`), poi seed 1 e Pets con trasferimento.
```
!rm -f reg_screen*.py reg_collateral*.py reg_compare*.py
from google.colab import files; files.upload()   # reg_screen.py, reg_collateral.py, reg_compare.py, reg_blk_seed0_all.zip
!unzip -qo reg_blk_seed0_all.zip
!pip -q install open_clip_torch timm
!python reg_collateral.py --smoke-test
!python reg_collateral.py --models openclip-B16,dinov2-B14,openclip-L14 --screen-dir reg_blk_seed0_all --out-dir reg_collateral_blk
!zip -qr collateral_blk.zip reg_collateral_blk
files.download('collateral_blk.zip')

!python reg_screen.py --models deit-B16 --detect-layer 7 --out-dir reg_deit7_seed0
!python reg_screen.py --models deit-B16 --detect-layer 7 --data-seed 1 --seed 1 --out-dir reg_deit7_seed1 --transfer-from reg_deit7_seed0
!python reg_screen.py --models deit-B16 --detect-layer 7 --dataset pets --out-dir reg_deit7_pets --transfer-from reg_deit7_seed0
!python reg_compare.py reg_deit7_seed0 reg_deit7_seed1 --out compare_deit7_seed1.md
!python reg_compare.py reg_deit7_seed0 reg_deit7_pets --out compare_deit7_pets.md
!zip -qr deit7_robust.zip reg_deit7_seed0 reg_deit7_seed1 reg_deit7_pets compare_deit7_seed1.md compare_deit7_pets.md
files.download('deit7_robust.zip')
```
Il collateral esegue una valutazione per modello (zero-shot per OpenCLIP, k-NN per DINOv2); il download del primo zip avviene prima di DeiT, così non si perde se la sessione cade.

### 9j. Collateral di DeiT-B16 (blocco 7) su più sottoinsiemi di valutazione e con il set di Pets
`reg_collateral.py` ora ha `--eval-seed` (sottoinsieme di 1000 immagini di valutazione e di k-NN train; 0 = quello di tutte le run precedenti). Si usano le cartelle di screening `reg_deit7_seed0` (set seed 0 = seed 1) e `reg_deit7_pets` (set che differisce di 9 neuroni su 50), con 3 sottoinsiemi di valutazione. Serve caricare `reg_deit7_screen.zip` (JSON e score delle due cartelle).
```
!rm -f reg_screen*.py reg_collateral*.py
from google.colab import files; files.upload()   # reg_screen.py, reg_collateral.py (nuovo), reg_deit7_screen.zip
!unzip -qo reg_deit7_screen.zip
!pip -q install open_clip_torch timm
!python reg_collateral.py --smoke-test
!python reg_collateral.py --models deit-B16 --screen-dir reg_deit7_seed0 --eval-seed 0 --out-dir reg_coll_deit_s0_e0
!python reg_collateral.py --models deit-B16 --screen-dir reg_deit7_seed0 --eval-seed 1 --out-dir reg_coll_deit_s0_e1
!python reg_collateral.py --models deit-B16 --screen-dir reg_deit7_seed0 --eval-seed 2 --out-dir reg_coll_deit_s0_e2
!python reg_collateral.py --models deit-B16 --screen-dir reg_deit7_pets --eval-seed 0 --out-dir reg_coll_deit_pets_e0
!python reg_collateral.py --models deit-B16 --screen-dir reg_deit7_pets --eval-seed 1 --out-dir reg_coll_deit_pets_e1
!zip -qr collateral_deit_seeds.zip reg_coll_deit_*
files.download('collateral_deit_seeds.zip')
```
La prima riga (`s0_e0`) deve riprodurre `reg_collateral_deit` (stesso set, stesse immagini): controllo di coerenza.

### 9k. Compito su patch: segmentazione zero-shot dall'attenzione del CLS e probe lineare sulle patch (`reg_dense.py`)
Tre script nella stessa cartella: `reg_screen.py`, `reg_collateral.py` (aggiornato: registra anche le feature delle patch) e `reg_dense.py`. Dati: Oxford-IIIT Pet (test) con maschere (trimap), 400 immagini per il probe e 1000 per la valutazione; condizioni: baseline, zero_token, set dello screening, random_matched. Serve `reg_dense_screens.zip` (JSON e score di OpenCLIP-B/L, DINOv2-B al blocco scelto, DeiT al blocco 7, DINOv2-L con `--detect-layer -2`).
```
!rm -f reg_screen*.py reg_collateral*.py reg_dense*.py
from google.colab import files; files.upload()   # reg_screen.py, reg_collateral.py, reg_dense.py, reg_dense_screens.zip
!unzip -qo reg_dense_screens.zip
!pip -q install open_clip_torch timm scikit-learn
!python reg_dense.py --smoke-test
!python reg_dense.py --models openclip-B16,dinov2-B14,openclip-L14 --screen-dir reg_blk_seed0_all --out-dir reg_dense_out
!python reg_dense.py --models deit-B16 --screen-dir reg_deit7_seed0 --out-dir reg_dense_out
!zip -qr dense1.zip reg_dense_out
files.download('dense1.zip')
!python reg_dense.py --models dinov2-L14 --screen-dir reg_dinov2L_det2 --out-dir reg_dense_out
!zip -qr dense_all.zip reg_dense_out
files.download('dense_all.zip')
```
Prima del giro lungo guarda le righe `[modello] baseline ... probe mIoU ... zero-shot mIoU ...`: devono stampare numeri plausibili (mIoU tra 0.3 e 0.9). `dense1.zip` si scarica prima di DINOv2-L, il modello più lento. Se il download di Pets fallisce (server di Oxford), rilancia dopo qualche minuto.

### 9l. Compito su patch: secondo sottoinsieme di immagini (`--data-seed 1`) + norma residua + soglie di binarizzazione alternative
`reg_dense.py` ora salva anche: mIoU zero-shot con soglia di Otsu per immagine e con il 30% di pixel più alti (oltre alla media), e per ogni condizione la norma dei token dopo l'intervento (massimo, massimo/mediana) e la massa di attenzione del CLS sulle 3 patch a norma più alta (uniforme = 3/P). Stessa sessione di 9k: se le cartelle `reg_blk_seed0_all`, `reg_deit7_seed0`, `reg_dinov2L_det2` ci sono ancora (`!ls`), basta caricare `reg_dense.py` nuovo; altrimenti ricarica anche `reg_screen.py`, `reg_collateral.py` e `reg_dense_screens.zip` e rifai `unzip`.
```
!rm -f reg_dense*.py
from google.colab import files; files.upload()   # reg_dense.py (nuovo)
!pip -q install open_clip_torch timm scikit-learn
!python reg_dense.py --smoke-test
# cella A: secondo sottoinsieme (immagini diverse), 4 modelli
!python reg_dense.py --models openclip-B16,dinov2-B14,openclip-L14 --screen-dir reg_blk_seed0_all --data-seed 1 --out-dir reg_dense_s1
!python reg_dense.py --models deit-B16 --screen-dir reg_deit7_seed0 --data-seed 1 --out-dir reg_dense_s1
!zip -qr dense_s1_a.zip reg_dense_s1
```
Poi scarica `dense_s1_a.zip` dal pannello file (clic destro, Download). Cella B:
```
!python reg_dense.py --models dinov2-L14 --screen-dir reg_dinov2L_det2 --data-seed 1 --out-dir reg_dense_s1
!zip -qr dense_s1_all.zip reg_dense_s1
```
e scarica `dense_s1_all.zip`. Cella C (facoltativa, circa 35 minuti): stesse immagini di 9k (`--data-seed 0`) con le nuove metriche, per confrontare norma residua e soglie alternative sullo stesso sottoinsieme:
```
!python reg_dense.py --models openclip-B16,dinov2-B14,openclip-L14 --screen-dir reg_blk_seed0_all --out-dir reg_dense_s0
!python reg_dense.py --models deit-B16 --screen-dir reg_deit7_seed0 --out-dir reg_dense_s0
!python reg_dense.py --models dinov2-L14 --screen-dir reg_dinov2L_det2 --out-dir reg_dense_s0
!zip -qr dense_s0_new.zip reg_dense_s0
```
Il sottoinsieme seed 1 si sovrappone in parte a quello seed 0 (1400 immagini su 3669, estrazioni indipendenti): è una verifica di stabilità, non un test su dati disgiunti.

### 9m. Insiemi di neuroni degli autori con il nostro test causale e il compito denso
Dal loro codice (verificato): `highest_layer` e' inclusivo e 0-based; OpenCLIP-B/16 usa rilevamento all'ultimo blocco, soglia 30, `highest_layer` 5, `top_k` 10 (nel notebook con filtro di sparsita'); DINOv2-L usa il penultimo blocco, soglia 150, `highest_layer` 17, `top_k` 50, e il repo contiene l'insieme rilasciato (45 neuroni, blocchi 12-17). Insiemi valutati: OpenCLIP-B ricostruiti con cap 5 (e cap 6 come diagnostica), con e senza `--sparsity-filter`, e il nostro set del blocco 6; DINOv2-L il set rilasciato, la ricostruzione con cap 17 e il nostro causal-k. Servono `reg_screen.py` (aggiornato: opzione `--sparsity-filter`), `reg_dense.py`, `reg_collateral.py` (riconosce i set `authors_*` e `ours_*`), `make_authors_sets.py` e `authors_inputs.zip`.
```
!rm -f reg_screen*.py reg_collateral*.py reg_dense*.py make_authors_sets.py
from google.colab import files; files.upload()   # reg_screen.py, reg_collateral.py, reg_dense.py, make_authors_sets.py, authors_inputs.zip
!unzip -qo authors_inputs.zip
!pip -q install open_clip_torch timm scikit-learn
# 1) OpenCLIP-B con il protocollo degli autori (soglia 30, ultimo blocco), senza e con filtro di sparsita' (circa 2 minuti ciascuna)
!python reg_screen.py --models openclip-B16 --detect-layer -1 --thr 30 --out-dir reg_auth_ob16 --overwrite
!python reg_screen.py --models openclip-B16 --detect-layer -1 --thr 30 --sparsity-filter --out-dir reg_auth_ob16_sp --overwrite
# 2) costruzione degli insiemi (solo CPU)
!python make_authors_sets.py --src-dir reg_auth_ob16 --key openclip-B16 --H 5 --k 10 --out-dir reg_auth_sets --extra reg_blk_ob16_seed0/openclip-B16.json:causal_k:ours_blk6_causal_k
!python make_authors_sets.py --src-dir reg_auth_ob16_sp --key openclip-B16 --H 5 --k 10 --out-dir reg_auth_sets --tag _sp
!python make_authors_sets.py --src-dir reg_dinov2L_det2_thr150 --key dinov2-L14 --H 17 --k 50 --deltas 0 --out-dir reg_auth_sets --explicit-json authors_dinov2L_released.json --extra reg_dinov2L_det2/dinov2-L14.json:causal_k:ours_auto_causal_k
# 3) test causale su 100 immagini held-out, due sottoinsiemi di immagini (le righe "transfer of the sets" mostrano il successo di ogni insieme)
for s in [0, 1]:
    !python reg_screen.py --models openclip-B16 --detect-layer -1 --thr 30 --scan-only --transfer-from reg_auth_sets --data-seed {s} --out-dir reg_auth_eval_ob16_s{s} --overwrite
    !python reg_screen.py --models dinov2-L14 --detect-layer -2 --thr 150 --scan-only --transfer-from reg_auth_sets --data-seed {s} --out-dir reg_auth_eval_dl_s{s} --overwrite
!zip -qr auth_causal.zip reg_auth_sets reg_auth_ob16 reg_auth_ob16_sp reg_auth_eval_*
files.download('auth_causal.zip')
```
Se il `for` con `!` non funziona nella cella, scrivi le quattro righe una per una. Poi il compito denso (DINOv2-L e' la parte lenta, circa 20 minuti con 4 insiemi in piu'):
```
!python reg_dense.py --models openclip-B16 --screen-dir reg_auth_sets --out-dir reg_auth_dense
!python reg_dense.py --models dinov2-L14 --screen-dir reg_auth_sets --out-dir reg_auth_dense
!zip -qr auth_dense.zip reg_auth_dense
```
Scarica `auth_dense.zip` dal pannello file (clic destro, Download). Facoltativo: danno collaterale degli stessi insiemi, `!python reg_collateral.py --models openclip-B16,dinov2-L14 --screen-dir reg_auth_sets --out-dir reg_auth_coll`.

### 9n. Soglia "media + 3 deviazioni standard" di Jiang et al. (A.4) contro la nostra regola (solo rilevamento, veloce)
`reg_screen.py` (aggiornato) salva in ogni voce di `detect_scan` anche `a4`: media, deviazione standard e soglia media+3sd delle norme delle patch di quel blocco (su tutte le patch di calibrazione e per immagine), la frazione di patch sopra la soglia e, per i blocchi segnalati dalla nostra regola, precisione e richiamo della maschera A.4 rispetto alla nostra. Nessun effetto sul resto della run. Stesse immagini delle scansioni precedenti (500 immagini Imagenette, seed 0). Servono solo `reg_screen.py` (versione con `a4_stats`) e, dopo, `a4_comparison.py` (solo CPU).
```
!rm -f reg_screen*.py
from google.colab import files; files.upload()   # reg_screen.py (nuovo)
!pip -q install open_clip_torch timm
!python reg_screen.py --smoke-test
!python reg_screen.py --scan-only --models openclip-B16,openclip-L14,dinov2-B14,dinov2-L14,deit-B16,siglip-B16,eva02clip-L14,dinov2-S14 --out-dir reg_scan_a4 --overwrite
!zip -qr reg_scan_a4.zip reg_scan_a4
```
Scarica `reg_scan_a4.zip` dal pannello file (clic destro, Download). Facoltativo, secondo sottoinsieme di immagini: aggiungi `--data-seed 1 --out-dir reg_scan_a4_s1`. In locale: `python a4_comparison.py reg_scan_a4 --out a4_comparison.md`. Controllo di coerenza: i blocchi segnalati dalla nostra regola in `reg_scan_a4` devono coincidere con quelli di `reg_scan5` (vedi `first_vs_argmax_block.md`). Fatto il 10 nov: coincidono (differenza 0.0000); risultati in `results/notes/a4_comparison.md`, dati in `results/detect_scan_a4`.

### 9o. Test causale con la soglia A.4 (media + 3 deviazioni standard) al posto della nostra regola
`reg_screen.py` (aggiornato) ha l'opzione `--a4-thr`: la soglia e' media + 3 dev. std. delle norme delle patch del blocco di rilevamento (pool delle patch di calibrazione), come in Jiang et al. App. A.4; non si combina con `--thr`. Per ogni modello due passi: (1) selezione dei neuroni con la maschera A.4 e successo valutato alla soglia A.4, con `--transfer-from` che valuta anche i NOSTRI set alla soglia A.4; (2) i set A.4 valutati alla NOSTRA soglia (`--scan-only --transfer-from`, veloce). Cosi' si separa l'effetto della maschera da quello della soglia nel criterio di successo. Servono `reg_screen.py` (nuovo) e `a4_inputs.zip` (4 JSON delle nostre run: OpenCLIP-B blocco 6, DINOv2-B 8, DeiT 7, SigLIP 6).
```
!rm -f reg_screen*.py
from google.colab import files; files.upload()   # reg_screen.py (nuovo), a4_inputs.zip
!unzip -qo a4_inputs.zip
!pip -q install open_clip_torch timm
!python reg_screen.py --smoke-test
!python reg_screen.py --models openclip-B16 --detect-layer 6 --a4-thr --transfer-from reg_blk_ob16_seed0 --out-dir reg_a4_ob16 --overwrite
!python reg_screen.py --models openclip-B16 --detect-layer 6 --scan-only --transfer-from reg_a4_ob16 --out-dir reg_a4x_ob16 --overwrite
!python reg_screen.py --models dinov2-B14 --detect-layer 8 --a4-thr --transfer-from reg_blk_db14_seed0 --out-dir reg_a4_db14 --overwrite
!python reg_screen.py --models dinov2-B14 --detect-layer 8 --scan-only --transfer-from reg_a4_db14 --out-dir reg_a4x_db14 --overwrite
!python reg_screen.py --models deit-B16 --detect-layer 7 --a4-thr --transfer-from reg_deit7_seed0 --out-dir reg_a4_deit --overwrite
!python reg_screen.py --models deit-B16 --detect-layer 7 --scan-only --transfer-from reg_a4_deit --out-dir reg_a4x_deit --overwrite
!python reg_screen.py --models siglip-B16 --detect-layer 6 --a4-thr --transfer-from reg_sig6_seed0 --out-dir reg_a4_sig --overwrite
!python reg_screen.py --models siglip-B16 --detect-layer 6 --scan-only --transfer-from reg_a4_sig --out-dir reg_a4x_sig --overwrite
!zip -qr a4_sets.zip reg_a4_* reg_a4x_*
```
Scarica `a4_sets.zip` dal pannello file. Se il tempo e' poco, lancia solo OpenCLIP-B e DINOv2-B (i due con la soglia A.4 piu' lontana dalla nostra). Fatto il 10 nov: risultati in `results/notes/a4_sets_results.md`, dati in `results/a4_causal`. In locale: `python a4_sets_results.py <cartella con le reg_*> --out a4_sets_results.md` (cartelle `reg_blk_ob16_seed0`, `reg_blk_db14_seed0`, `reg_deit7_seed0`, `reg_sig6_seed0`, `reg_a4_*`, `reg_a4x_*`).

### 9p. Compito su patch (Pets) con il set A.4: effetto funzionale della norma residua
Domanda: i set trovati con la soglia A.4 (2 / 3 / 20 neuroni per OpenCLIP-B / DINOv2-B / DeiT, contro 5 / 5 / 50) danno lo stesso guadagno sul compito denso dei nostri `causal_k`? Condizioni (come 9k): baseline, zero_token, `causal_k` (nostro), `ours_a4_causal_k` (set A.4), random_matched; 400 immagini per il probe, 1000 per la valutazione, `--data-seed 0` come in `reg_dense_out`. La colonna "% images with outlier" usa la NOSTRA soglia (quella della run di screening): con il set A.4 mostra se restano outlier. `reg_dense.py` (aggiornato) salva anche la differenza appaiata contro `causal_k` (`vs_causal_k`). Servono `reg_screen.py`, `reg_collateral.py`, `reg_dense.py` (nuovo) e `a4_dense_screens.zip` (cartella `a4_dense_screen` con i JSON dei tre modelli: set nostro e set A.4).
```
!rm -f reg_screen*.py reg_collateral*.py reg_dense*.py
from google.colab import files; files.upload()   # reg_screen.py, reg_collateral.py, reg_dense.py, a4_dense_screens.zip
!unzip -qo a4_dense_screens.zip
!pip -q install open_clip_torch timm scikit-learn
!python reg_dense.py --smoke-test
!python reg_dense.py --models openclip-B16,dinov2-B14 --screen-dir a4_dense_screen --out-dir reg_a4_dense_out
!python reg_dense.py --models deit-B16 --screen-dir a4_dense_screen --out-dir reg_a4_dense_out
!zip -qr a4_dense.zip reg_a4_dense_out
```
Nota (10 nov): con `open_clip_torch` 4.x (la versione che `pip install` scarica ora, 4.2.1) il blocco di attenzione di OpenCLIP non e' piu' `nn.MultiheadAttention` e la vecchia `reg_collateral.py` non ricostruiva l'attenzione del CLS (zero-shot mIoU/AP vuoti per OpenCLIP-B; DINOv2 e DeiT usano timm e non erano toccati). La versione attuale di `reg_collateral.py` gestisce entrambe (controllato contro `nn.MultiheadAttention`, differenza 2e-9). Se hai gia' una `reg_a4_dense_out` con OpenCLIP-B senza zero-shot, rilancia solo quel modello: `!python reg_dense.py --models openclip-B16 --screen-dir a4_dense_screen --out-dir reg_a4_dense_ob16`, poi `!zip -qr a4_dense_ob16.zip reg_a4_dense_ob16` (cartella nuova, per non sovrascrivere le altre; la unisco io a `reg_a4_dense_out`).
Controllo di coerenza: nelle righe `baseline` e `causal_k` lo zero-shot mIoU deve ripetere quello di `reg_dense_out` (OpenCLIP-B 0.3977 / 0.4965, DINOv2-B 0.5350 / 0.6688, DeiT 0.2685 / 0.3270); se differisce di piu' di qualche millesimo, fermati. Scarica `a4_dense.zip` dal pannello file. Facoltativo, secondo sottoinsieme: stesse righe con `--data-seed 1 --out-dir reg_a4_dense_s1`. In locale: `python a4_dense_results.py reg_a4_dense_out --out a4_dense_results.md`.

### 9q. Sweep della soglia media + K sigma (K = 2, 3, 4): stabilita' dei set di neuroni
Domanda: i set di neuroni cambiano se la soglia degli outlier e' media + K deviazioni standard delle norme delle patch (K = 2, 3, 4; K = 3 e' la soglia A.4 di Jiang et al., gia' fatta in 9o)? `reg_ksweep.py` lancia `reg_screen.py` con soglia media + K·std (`--sigma-k`) senza modificarlo: sostituisce a runtime le due righe dell'A.4 e si ferma se non le trova esattamente una volta. `ksweep_run.sh` cicla K = 2 e 4 su OpenCLIP-B (blocco 6), DINOv2-B (8), DeiT-B (7), SigLIP-B (6); per ogni (K, modello) due run: selezione con soglia K sigma (+ nostro set alla soglia K sigma) e `--scan-only` alla nostra soglia (set K sigma alla nostra soglia). Servono `reg_screen.py`, `reg_ksweep.py`, `ksweep_run.sh`, `ksweep_results.py` e le cartelle delle run precedenti (`ksweep_inputs.zip` contiene tutto).
```
!rm -f reg_screen*.py reg_ksweep.py ksweep_*.py ksweep_run.sh
from google.colab import files; files.upload()   # ksweep_inputs.zip
!unzip -qo ksweep_inputs.zip
!pip -q install open_clip_torch timm
!bash ksweep_run.sh                 # K = 2 e 4, 16 run (per un solo K: !KS="2" bash ksweep_run.sh)
!zip -qr ksweep_out.zip reg_ks2_* reg_ks4_* reg_ksx2_* reg_ksx4_* ksweep_results.md
```
Scarica `ksweep_out.zip` dal pannello file. Controllo sul primo log: la riga `A.4 threshold (mean + 3 std) ... (our rule: Y)` stampa X = media + K·std (il testo dice 3 anche per K diverso) e Y deve coincidere con la nostra soglia: OpenCLIP-B 22.78, DINOv2-B 47.59, DeiT 97.67, SigLIP 38.01. `ksweep_results.py` controlla anche che le soglie siano lineari in K e che `thr_source` sia quello atteso. I comandi originali delle run A.4 non erano leggibili: i blocchi di rilevamento sono ricavati dai blocchi usati (6, 8, 7, 6) con `--detect-layer` = blocco - n_layers. Fatto l'11 nov: risultati in `results/notes/ksweep_results.md`, dati in `results/ksweep`. In locale: `python ksweep_results.py <cartella con le reg_*> --out ksweep_results.md`.

### 9r. Set rilasciato dagli autori per OpenCLIP-B/16 (HuggingFace) contro il nostro
Il set e' nei pesi del modello HF `amildravid4292/clip-vitb16-test-time-registers`, chiave `neuron_dict` dello state dict. Il codice remoto del repo HF richiede `transformers==4.45.1` (con le versioni recenti: `AttributeError: ... 'all_tied_weights_keys'`): `extract_released_neurons.py` legge direttamente il file dei pesi (`torch.load(..., weights_only=True)`) senza eseguire il codice remoto. Indici verificati nel loro codice: attivazione dopo la GELU (`mlp.gelu`, 3072 per blocco), layer 0-based, stesso spazio dei nostri indici (ingresso di `c_proj`). Set letto l'11 nov: blocco 3: 1074, 763; blocco 4: 1468, 2028, 2053, 2027; blocco 5: 599, 1869, 1419, 846 (`results/authors_sets/authors_openclipB_released.json`).
```
!pip -q install huggingface_hub safetensors open_clip_torch timm
from google.colab import files; files.upload()   # reg_screen.py, make_authors_sets.py, extract_released_neurons.py, ob16_released_inputs.zip (reg_auth_ob16 e reg_auth_sets della 9m)
!unzip -qo ob16_released_inputs.zip
!python extract_released_neurons.py
# inietta il set in reg_auth_sets come "authors_released" (solo CPU)
!python make_authors_sets.py --src-dir reg_auth_ob16 --key openclip-B16 --H 5 --k 10 --out-dir reg_auth_sets --explicit-json authors_openclipB_released.json
# test causale su 100 immagini held-out, due sottoinsiemi (s = 0, 1), tre condizioni di soglia/blocco
for s in [0, 1]:
    !python reg_screen.py --models openclip-B16 --scan-only --detect-layer -1 --thr 30 --transfer-from reg_auth_sets --data-seed {s} --out-dir reg_rel_thr30_s{s} --overwrite
    !python reg_screen.py --models openclip-B16 --scan-only --detect-layer -1 --transfer-from reg_auth_sets --data-seed {s} --out-dir reg_rel_last_s{s} --overwrite
    !python reg_screen.py --models openclip-B16 --scan-only --detect-layer 6 --transfer-from reg_auth_sets --data-seed {s} --out-dir reg_rel_blk6_s{s} --overwrite
!zip -qr rel_out.zip reg_rel_* reg_auth_sets authors_openclipB_released.json
```
Le tre condizioni: soglia 30 degli autori all'ultimo blocco, soglia automatica all'ultimo blocco (54.1), soglia automatica al blocco 6 (22.8). Il compito denso e il danno collaterale non sono stati rieseguiti: il set rilasciato e' identico a `authors_cap5_top10` (9m). Risultati in `results/notes/authors_released_ob16.md`, dati in `results/authors_sets/rel_*`. I comandi di `make_authors_sets.py` e `reg_screen.py` qui sopra sono ricostruiti dagli argomenti salvati nei JSON (`args`) e dalla nota `authors_released_ob16.md`, non copiati dalla cella originale; `extract_released_neurons.py` e' invece il codice della cella usata l'11 nov.

### 9s. DINOv2 con registri ADDESTRATI (timm reg4) contro il registro test-time, compito su patch (`reg_dense_trained.py`)
Stesse 1400 immagini Pets (`--data-seed 0`: 400 per il probe, 1000 di valutazione), stesso preprocessing a 224 px e stesse misure di 9k. Per B/14 e L/14: DINOv2 senza registri, DINOv2 + registro test-time (B: `causal_k` e `data_driven_top10` da `reg_blk_db14_seed0`; L: `causal_k` e il set rilasciato dagli autori, 45 neuroni, da `reg_auth_sets`) e DINOv2 con 4 registri addestrati (`vit_{base,large}_patch14_reg4_dinov2.lvd142m`, nessun intervento). Aggiunge max/mediana della norma delle patch, massa di attenzione del CLS sulle 3 patch a norma massima e IC95 appaiati contro DINOv2 e tra registri addestrati e test-time. Servono `reg_screen.py`, `reg_collateral.py`, `reg_dense.py`, `reg_dense_trained.py` e i due JSON dei set (`trained_inputs.zip`).
```
!pip -q install timm
from google.colab import files; files.upload()   # trained_inputs.zip
!unzip -o -q trained_inputs.zip
!python reg_dense_trained.py --smoke-test                       # pesi casuali, solo la meccanica
!python reg_dense_trained.py --sizes B,L --out-dir reg_trained_out 2>&1 | tee trained_log.txt
!zip -r -q reg_trained_out.zip reg_trained_out trained_log.txt
```
Fatto l'11 nov: risultati in `results/notes/trained_registers_results.md`, dati in `results/trained_registers`. Limiti: sono reti diverse (il confronto non isola l'effetto dei registri); 224 px mentre i modelli reg4 sono addestrati a 518; un dataset, un seed.

### 9t. Piu' modelli e punteggio outlier contro guadagno (`reg_ext.py`, `outlier_vs_gain.py`)
`reg_ext.py` fa per ogni modello nuovo: scan della regola outlier su ogni blocco; blocco di rilevamento = blocco segnalato con il rapporto mediano massimo; screening completo a quel blocco (Imagenette, seed 0, soglia automatica); compito su patch Pets con `--data-seed 1` (stesso sottoinsieme di `reg_dense_s1`) con la norma residua e la massa di attenzione di ogni condizione, nello stesso formato di `reg_dense_s1/dense_*.json`. Modelli: `deit-S16, deit3-B16, deit3-L16, dino-B16, augreg-B16, clip-B16-openai, clip-L14-openai`. Un modello senza blocchi segnalati finisce in `no_outliers`. I modelli gia' finiti vengono saltati se la cella viene rilanciata. Servono `reg_screen.py`, `reg_collateral.py`, `reg_dense.py`, `reg_dense_trained.py`, `reg_ext.py`, `outlier_vs_gain.py` e i 5 JSON di `reg_dense_s1` (`ext_inputs.zip`).
```
!pip -q install timm open_clip_torch
import glob, os
for f in glob.glob('ext_inputs*.zip'): os.remove(f)        # evita "ext_inputs (1).zip" dopo un riavvio
from google.colab import files
up = files.upload()                                        # ext_inputs.zip
name = list(up)[0]
!unzip -o -q "{name}"
!python reg_ext.py --smoke-test
!python reg_ext.py --out-dir reg_ext_out 2>&1 | tee ext_log.txt
!python outlier_vs_gain.py reg_dense_s1 reg_ext_out/dense --out outlier_vs_gain_ext.md
!zip -r -q reg_ext_out.zip reg_ext_out ext_log.txt outlier_vs_gain_ext.md
```
Note di tracciabilita': (1) i JSON di `reg_dense_s1` hanno i campi `residual` e le soglie alternative, ma il `reg_dense.py` di questo repo non li produce (la versione che li ha generati non e' stata salvata): `reg_ext.py` calcola `residual` con la stessa definizione (controllo su DINOv2-B: max/mediana 56.76 contro 56.75, massa 0.333 contro 0.335 su due sottoinsiemi); (2) nella prima versione di `reg_ext.py` una riga di log finale dava `TypeError: dict() got multiple values for keyword argument 'block'` dopo aver scritto i risultati; corretto, e per questo `ext_summary.md` della run riporta "done earlier" (blocco e soglia sono nei JSON e in `screen_*/summary.md`). Risultati: DeiT-III-L e DINO-B/16 senza outlier; DeiT-III-B rilevato ma non valido (20% di patch sopra soglia, causal-k a k=100 con successo 0.24). `outlier_vs_gain.py` usa p-value di permutazione esatti per n <= 8 e Monte Carlo (20000 permutazioni, seed 0) sopra. Fatto il 16 nov: `results/notes/outlier_vs_gain.md`, dati in `results/more_models`.

## Cosa significano i risultati (da leggere in breve)
- `status = no_outliers`: il modello **non ha** token a norma alta (non è un errore, è un risultato).
- `status = ok`: sono stati trovati outlier; `k` è il numero di neuroni selezionati, `succ_*` è la frazione di immagini in cui spostare quei neuroni sposta l'outlier (1.00 = sempre).
- Il `.png` di ogni modello mostra: istogramma delle norme con la soglia, norma degli outlier layer per layer, score per layer.
- Tutte le soglie sono calcolate automaticamente; le regole sono euristiche e vanno controllate guardando il `.png` (es. la soglia deve cadere nel "vuoto" tra i due gruppi di norme).
