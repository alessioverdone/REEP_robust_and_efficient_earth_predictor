# Esperimenti sul condizionamento meteo

Resoconto degli esperimenti su quanta informazione meteo usa il modello di
previsione, dicembre 2026. Come lanciarli: README, sezioni "Spatial Condition
Predictor", "Weather ablation of the conditioning (E0, E1, E2)" e
"Weather map (E3, E4)".

Tutti i run: dataset `n1000_s0` (1000 cubi estratti, 345 scartati dai filtri di
qualità: 511 di train, 91 di val), seed 42, un solo seed. Le cartelle dei run sono
in `registry/outputs/` (non versionata).

## Contesto

Il DiT è condizionato sul meteo tramite `meso_condition_image`, `(B, 30, 5)`:
5 variabili (precipitazione, pressione al livello del mare, temperatura media /
minima / massima), un valore per frame, letto dalle 2x2 celle centrali della mappa
mesodynamic 80x80 (le celle che coprono il tile satellitare), nell'ultimo giorno di
ogni frame di 5 giorni (`meso_agg=last`). Il `ClimateEmbedder` (MLP) lo trasforma in
un vettore da 512 per frame, sommato all'embedding del timestep e iniettato con
adaLN in ogni blocco del DiT.

Questo input butta via 6396 celle su 6400 (il meteo a grande scala intorno al tile)
e 4 giorni su 5. La domanda: il modello trae vantaggio da un'informazione meteo più
ricca?

### Il valore di riempimento -4.5

In EarthNet2021 `sea_pressure` usa -4.5 per indicare una cella mancante. Alcuni cubi
hanno le 2x2 celle centrali mancanti per tutti i giorni, quindi l'input storico legge
-4.5 come se fosse una pressione vera. Correzione (opzionale, `condition.missing_value`
per le serie del predittore, `data.params.meso_missing_value` per il DiT): quelle
celle sono mancanti, un valore ancora mancante dopo la media delle celle centrali
viene preso dalla media della mappa intera, e un cubo viene escluso solo se manca la
mappa intera (8 / 511 cubi di train, 91 / 4219 cubi iid per le serie del predittore).

## 1. Predittore meteo: serie 2x2 contro griglia spaziale

Prevedere il meteo futuro che serve al DiT (i 20 frame target) dai 10 frame di
contesto. Tutti i modelli prevedono lo stesso target: le 2x2 celle centrali, media
dei 5 giorni di ogni frame, normalizzata con le statistiche della condition.
Cambia l'input:

- Mamba (S-Mamba): la serie 2x2 per frame, `(10, 5)`; con o senza `use_norm`
  (normalizzazione di ogni variabile sulla propria finestra).
- Predittore spaziale (`src/model/spatial_forecaster.py`): la griglia grezza
  giornaliera, `(50 giorni, grid, grid, 5)`, griglia 1x1 (il blocco centrale) o 10x10
  (la mappa intera mediata a blocchi).

RMSE di validazione (91 cubi), dopo la correzione del -4.5:

| modello | input | RMSE | lead 1 | lead 5 | lead 10 | lead 20 | pressione |
|---|---|---|---|---|---|---|---|
| persistenza | ultimo frame di contesto | 0.322 | 0.155 | 0.232 | 0.303 | 0.450 | |
| Mamba, use_norm | 2x2, per frame | 0.328 | | | | | 0.036 |
| Mamba, senza norm | 2x2, per frame | 0.231 | 0.151 | 0.223 | 0.229 | 0.279 | 0.031 |
| spatial 1x1 | blocco centrale, giornaliero | 0.201 | 0.137 | 0.207 | 0.199 | 0.240 | 0.026 |
| spatial 10x10 | mappa intera, giornaliero | **0.186** | 0.141 | 0.195 | 0.172 | 0.199 | 0.027 |

Run: `registry/outputs/condition/2026-12-17_13-32-08` (use_norm),
`2026-12-17_13-32-31` (senza norm); `registry/outputs/spatial_condition/2026-12-17_13-33-30`
(10x10), `2026-12-17_13-34-13` (1x1).

Prima della correzione (non confrontabile in valore assoluto, il target della
pressione era diverso): Mamba use_norm 0.308, Mamba senza norm 0.208, spatial 1x1
0.208, spatial 10x10 0.194. La correzione elimina soprattutto l'errore sulla
pressione (RMSE 0.44 -> 0.03 per il Mamba).

Risultati:

- Togliere `use_norm` è il guadagno più grande (0.328 -> 0.231): con la
  normalizzazione il modello vede anomalie rispetto alla propria finestra e perde il
  livello assoluto (e quindi la stagione).
- L'input giornaliero aggiunge circa 0.03 (Mamba senza norm -> spatial 1x1).
- La mappa intera aggiunge circa 0.015 in più (1x1 -> 10x10), soprattutto ai lead
  lunghi (lead 20: 0.240 -> 0.199).

## 2. Ablation del condizionamento del DiT (E0-E4), meteo oracolo

Il DiT addestrato con il meteo osservato (oracolo), cambiando solo cosa legge.
L'oracolo è il limite superiore per qualunque meteo previsto: se un meteo vero più
ricco non aiuta, prevederlo non ha senso.

| esp | `meso_mode` | meteo per frame | embedder |
|---|---|---|---|
| E0 | `zero` | nessuno (zeri) | MLP |
| E1 | `frame` | celle 2x2, ultimo giorno: `(5,)` | MLP |
| E2 | `days` | celle 2x2, tutti i 5 giorni: `(25,)` | MLP |
| E3 | `map` | mappa intera mediata 10x10, ultimo giorno: `(10, 10, 5)` | `MapClimateEmbedder` |
| E4 | `map_days` | mappa intera mediata 10x10, tutti i 5 giorni: `(10, 10, 5, 5)` | `MapClimateEmbedder` |

E1-E4 con `meso_missing_value=-4.5`. Mappa 10x10: blocchi di 8x8 celle (circa
10 km); un blocco con tutte le celle mancanti prende la media della mappa intera.
`MapClimateEmbedder`: per ogni frame 3 conv 3x3 (10 -> 5 -> 3), flatten, lineare a
512, positional encoding temporale, MLP (circa 1.1 M parametri, contro gli 0.27 M
dell'MLP). Il flip orizzontale del training gira la mappa meteo insieme
all'immagine.

Budget: E0-E2 100 epoche (6300 step), E3-E4 120 epoche (7560 step, +20% per
l'embedder più grande). Batch 8, validazione ogni 10 epoche, checkpoint migliore =
`latter_rmse` di validazione più basso. Test sugli split EarthNet2021 iid (4219 cubi)
e ood (4214 cubi) con il checkpoint migliore, 1 campione; extreme e seasonal non
valutati.

ENS, MAD, OLS, EMD, SSIM, SSIM_RAW: più alto è meglio. P_MAE, N_MAE e `latter_rmse`
di validazione: più basso è meglio.

### Validazione (91 cubi)

| esp | latter_rmse migliore | epoca migliore | fromer_rmse migliore | latter_rmse finale |
|---|---|---|---|---|
| E0 | 0.6618 | 11 | 0.6428 | 0.6925 |
| E1 | 0.5579 | 100 | 0.5722 | 0.5579 |
| E2 | 0.5778 | 81 | 0.5906 | 0.5942 |
| E3 | **0.5303** | 61 | 0.5319 | 0.5452 |
| E4 | 0.5331 | 101 | 0.5447 | 0.5655 |

`latter_rmse` ogni 10 epoche:

| esp | 1 | 11 | 21 | 31 | 41 | 51 | 61 | 71 | 81 | 91 | 100/101 | 111 | 120 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | .810 | .662 | .771 | .678 | .722 | .807 | .746 | .813 | .706 | .802 | .692 | | |
| E1 | .756 | .604 | .595 | .565 | .566 | .597 | .573 | .568 | .565 | .582 | .558 | | |
| E2 | .675 | .594 | .604 | .584 | .609 | .587 | .603 | .603 | .578 | .633 | .594 | | |
| E3 | .655 | .537 | .586 | .589 | .605 | .615 | .530 | .595 | .571 | .555 | .641 | .633 | .545 |
| E4 | .650 | .670 | .609 | .535 | .564 | .569 | .554 | .584 | .563 | .535 | .533 | .561 | .565 |

### Test iid (4219 cubi)

| esp | ENS | MAD | OLS | EMD | SSIM | SSIM_RAW | P_MAE | N_MAE |
|---|---|---|---|---|---|---|---|---|
| E0 | 0.0671 | 0.1955 | 0.2949 | 0.1580 | 0.0224 | 0.6423 | 0.0914 | 0.2277 |
| E1 | 0.1305 | 0.2079 | 0.2876 | 0.1470 | 0.0643 | 0.7124 | 0.0871 | 0.2039 |
| E2 | 0.1296 | 0.2080 | 0.2870 | 0.1431 | 0.0642 | 0.7069 | 0.1037 | 0.2109 |
| E3 | **0.1454** | 0.2110 | 0.2863 | 0.1468 | 0.0802 | 0.7263 | 0.0891 | 0.2031 |
| E4 | 0.1404 | 0.2103 | 0.2939 | 0.1491 | 0.0734 | 0.7230 | 0.0791 | 0.1920 |

### Test ood (4214 cubi)

| esp | ENS | MAD | OLS | EMD | SSIM | SSIM_RAW | P_MAE | N_MAE |
|---|---|---|---|---|---|---|---|---|
| E0 | 0.0484 | 0.1848 | 0.2905 | 0.1514 | 0.0149 | 0.6037 | 0.0991 | 0.2438 |
| E1 | 0.1191 | 0.1985 | 0.2826 | 0.1510 | 0.0544 | 0.6906 | 0.0861 | 0.2055 |
| E2 | 0.1278 | 0.2022 | 0.2850 | 0.1519 | 0.0615 | 0.6980 | 0.0916 | 0.1960 |
| E3 | **0.1429** | 0.2051 | 0.2858 | 0.1568 | 0.0755 | 0.7129 | 0.0799 | 0.1879 |
| E4 | 0.1361 | 0.2048 | 0.2932 | 0.1624 | 0.0670 | 0.7113 | 0.0715 | 0.1722 |

Run (`registry/outputs/diffusion/`): E0 `2026-12-17_14-32-40`, E1 `2026-12-17_19-50-21`,
E2 `2026-12-17_20-58-45`, E3 `2026-12-18_20-53-11`, E4 `2026-12-18_22-08-06`.

### Risultati

1. **Il DiT usa il meteo** (E1 contro E0): l'ENS circa raddoppia (iid 0.067 -> 0.131,
   ood 0.048 -> 0.119), soprattutto grazie all'SSIM. Senza meteo il modello va in
   overfitting (epoca migliore 11, poi la validazione peggiora).
2. **Il dettaglio giornaliero sulle celle 2x2 non aiuta** (E2 contro E1): iid uguale,
   ood +0.009, validazione leggermente peggiore.
3. **La mappa spaziale aiuta** (E3 contro E1): ENS +11% su iid (0.131 -> 0.145), +20%
   su ood (0.119 -> 0.143), la validazione migliore di tutti i run. Il guadagno non
   viene dal +20% di epoche: il checkpoint migliore di E3 è all'epoca 61, e all'epoca
   11 E3 era già a 0.537, meglio dell'E1 finale (0.558).
4. **Il dettaglio giornaliero sulla mappa non aiuta l'ENS** (E4 contro E3, leggermente
   peggiore su entrambi gli split), ma E4 ha P_MAE e N_MAE più bassi di tutti i run su
   entrambi gli split.
5. L'informazione in più che serve è spaziale, non temporale.

### Limiti

- Un solo seed; la validazione (91 cubi) oscilla di circa +-0.05 tra una valutazione
  e l'altra.
- Le statistiche della pressione di E4 includono valori anomali residui dei dati
  grezzi (0.01-0.4 in 3 cubi): il minimo è 0.009 invece di 0.41, e questo comprime
  la scala della pressione, solo in E4.
- Split extreme e seasonal non valutati (spazio su disco della cache dei cubi di test
  uniti).
- Meteo oracolo: un DiT condizionato sulla mappa ha bisogno di un predittore di mappa,
  `(B, 20, 10, 10, 5)`, per lo scenario di previsione reale (il predittore Mamba dà
  `(B, 20, 5)`). Nel protocollo EarthNet2021 il meteo futuro è un input, quindi
  l'oracolo è il setting standard del benchmark.

## 3. Meteo previsto (`--weather-predicted`)

Per lo scenario di previsione reale, il meteo dei 20 frame target può essere previsto
da un predittore congelato a partire dai 10 frame di contesto, al volo su ogni batch
(come era stato progettato il Condition Predictor Mamba): niente predizioni salvate su
disco, il contesto resta osservato.

- Strada classica: DiT `meso_mode=frame` + Mamba 2x2 (`condition.meso_agg=last`).
- Strada spaziale: DiT `meso_mode=map` + predittore di mappa
  (`spatial_condition.target=map`): CNN sulla griglia 10x10 dei giorni di contesto,
  Mamba nel tempo, uscita `(20, 10, 10, 5)` come residuo sulla media del contesto.
- Entrambe con `meso_agg=last`; la pipeline è la stessa, quindi le differenze di
  tempo di training dipendono solo dai modelli.
- Combinazioni possibili: addestrato con oracolo e testato con meteo previsto
  (`evaluate_ens --weather predicted`), oppure addestrato e testato con meteo previsto.

Predittore di mappa sulla validazione (n1000, RMSE normalizzato): 0.130 contro 0.228
della persistenza e 0.236 della media del contesto (la media del contesto è
leggermente migliore sulla precipitazione). Mamba 2x2 con `last`, senza `use_norm`:
RMSE 0.221 contro 0.311 della persistenza.

Avvertenza: niente k-fold (troppo costoso). Il predittore è addestrato sui cubi di
train, quindi durante il training del DiT il meteo previsto è in-sample, più preciso
di quello che il DiT vedrà sui cubi di validazione e test (out-of-sample). Il DiT può
quindi fidarsi del meteo previsto più del dovuto; l'effetto va tenuto presente nel
confronto con l'oracolo.

Gli split extreme e seasonal hanno finestre diverse da quelle del predittore e
vengono rifiutati con il meteo previsto.

## Prossimi passi

1. Confermare E1 contro E3 con 2 seed in più, oppure sul train completo
   (validazione di circa 1500 cubi, molto meno rumorosa).
2. Train completo: configurazione storica ed E3 con lo stesso budget (comandi nel
   README).
3. Meteo previsto (sezione 3), sul train completo (PC grande, piano e comandi nel
   README, "Plan for the full training set"): i risultati con oracolo 2x2 esistono già;
   restano mappa con oracolo, 2x2 con meteo previsto da Mamba, mappa con meteo previsto
   dal predittore di mappa, e la mappa addestrata con l'oracolo testata con meteo
   previsto. Prima vanno addestrati i due predittori su `n0_s0`.
4. Predittore spaziale con 3 seed.
