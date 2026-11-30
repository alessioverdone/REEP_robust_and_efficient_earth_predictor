# REEP — Robust and Efficient Earth Predictor

Repository principale del modello *"REEP: Robust and Efficient Earth Predictor"*.

Il modello predice l'evoluzione futura di minicubi Sentinel-2 (EarthNet2021):
20 frame predetti a partire da 10 di contesto, con un diffusion model che lavora
nello spazio latente di un autoencoder addestrato separatamente e poi congelato.
Un Condition Predictor (Mamba), addestrato anche lui a parte, prevede il meteo
dei frame futuri, così il diffusion model può essere condizionato su una
previsione invece che sul meteo futuro osservato (passo 3b).

---

## Ordine di esecuzione

Quattro passi, in quest'ordine. Ognuno dipende dall'output del precedente.

### 0. Ambiente (una volta sola)

```bash
./setup_env.sh
source venv/bin/activate
export PYTHONPATH=.:src/model:other
```

Installa PyTorch 2.8 (wheel CUDA 12.8) e le dipendenze di `requirements.txt`, poi
verifica che un kernel giri davvero sulla GPU e che la pipeline si importi.

### 1. Dati grezzi — `src/dataset/download.py`

```bash
python src/dataset/download.py
```

Scarica i minicubi EarthNet2021 in `data/raw/` (~455 GB per lo split di train).
Da lanciare una volta sola: **`data/raw/` è di sola lettura**, niente di quello
che produciamo dopo va scritto lì dentro.

### 2. Preprocessing — `src/dataset/preprocessing.py`

```bash
python src/dataset/preprocessing.py                  # the dataset described by the yaml
python src/dataset/preprocessing.py --stats-only     # without the .npy files (enough for phase 2)
```

This is the **only** place where cubes are selected and split. Its parameters
are the `preprocessing` section of the config (no command-line defaults):

| key | meaning |
|---|---|
| `limit` | number of cubes, `0` = all of them; evenly spaced over the sorted file list |
| `limit_after_drop` | `false`: `limit` cubes are sampled, then the bad ones are dropped (the dataset ends up smaller); `true`: `limit` counts the cubes left **after** the drop |
| `val_frac`, `seed` | split **by location** into train / val |
| `times` | temporal versions of the `.npy` files for the autoencoder (must contain `autoencoder.T`) |
| `name` | folder under `data/preprocessed/`, default `n${limit}_s${seed}` (plus `_nant` with `nan_options: temporal`, `_valid` with `stats_pixels: valid`, `_nvs` / `_nvt` with `not_valid_options: spatial` / `temporal`, in this order, e.g. `n0_s0_nant_valid_nvt`) |
| `nan_options` | how the missing values (NaN) are filled, here and in the training / test dataloader: `spatial` (default) or `temporal` |
| `stats_pixels` | pixels the normalization statistics (q05 / q95 of each band → `lo` / `hi` in `stats.json`) are computed on: `all` (default) every finite pixel, clouds included; `valid` only the cloud-free ones, with the rule of the ENS (`ens.cloud_prob_threshold` / `ens.cloud_prob_scale`). Clouds are bright, so without them `hi` can drop back to 1. Only the statistics change (same cubes, same instants, same pixels in the `.npy` files); the folder gets the suffix `_valid` (e.g. `n0_s0_valid`) |
| `not_valid_options` | what is done with the **not valid pixels** of `highresdynamic` (cloud probability above `ens.cloud_prob_threshold`, same rule as the ENS), here and in the training / test dataloader: `null` (default) they stay in the images; `spatial` / `temporal` they are treated as missing and filled like `nan_options` (3x3 mean / mean of the same pixel at t±1, else t±2, else 3x3, never across context / target). Independent of `nan_options`: the cloudy pixels are filled first, from valid neighbours only, then the NaN. A cloudy pixel nobody can fill (e.g. an entirely cloudy image with `spatial`) keeps its value, no cube is dropped. Statistics and kept instants do not change (use `stats_pixels: valid` to keep the clouds out of the quantiles too); the folder gets the suffix `_nvs` / `_nvt`; a dataset preprocessed with one option (or cloud rule) is refused by a config with another |

Reads `data/raw/train/`, writes into `data/preprocessed/<name>/`:

| file | serve a |
|---|---|
| `dataset.json` | **both phases**: explicit list of the cubes of each split, parameters, dataset id. Written last |
| `stats.json` | phase 2: per-band scales, `keep_map`, dropped cubes, diagnostics |
| `cond_stats.json` | phase 2: min/max of mesodynamic and highresstatic on train |
| `{train,val}_T10.npy`, `manifest.json` | phase 1: flattened images normalized to `[-1, 1]` |

With `nan_options: spatial` (default) the missing pixels take the mean of their
3x3 neighbours, and a cube is dropped when it has an entirely missing image in
the frames the diffusion model reads (`preprocessing.check_frames` =
`data.params.T`): on the real train cubes about a third of them. With
`nan_options: temporal` nothing is dropped for that: a missing value takes the
mean of the same pixel at the adjacent instants (t±1, else t±2, else the 3x3
mean, else 0 after the normalization), never across the context / target
boundary; the weather (mesodynamic) is filled the same way, cell by cell on the
daily values, right after the 2x2 crop (and, as last resort, with the mean of the
whole grid). The same rule is applied by the dataloader of the training and of
the test splits (`src/dataset/nan_fill.py`); a dataset preprocessed with one
option is refused by a config with the other. A
folder that already holds a dataset is not overwritten unless `--overwrite` is
passed: change `preprocessing.name` to build another one next to it (e.g. a
light version for experiments and the full one).

### 3. Fase 1 — autoencoder: `src/scripts/run_autoencoder_train.py`

```bash
python src/scripts/run_autoencoder_train.py --project_name vae_v1
```

Trains the autoencoder that compresses the images into the latent the
diffusion model works on (128×128 → 32×32 by default). `autoencoder.type` picks
which: `vae` (default, the convolutional AutoencoderKL) or `mae` (Masked
Autoencoder, a ViT: see below). The shape of the latent is the same two fields
for both: `autoencoder.latent_channels` and `autoencoder.down_ratio`, the spatial
compression, so the latent is `latent_channels × (resize / down_ratio)²`. For the
VAE `down_ratio` must be `2 ** (len(block_out_channels) - 1)`, for the MAE it is
the patch size. The training resolution is `data.params.resize`: for faster
experiments, `--set data.params.resize=64` (the `.npy` files stay at 128,
batches are downsampled on the GPU).

`autoencoder.loss_pixels` (vae and mae) chooses the pixels of the reconstruction loss, and of
the validation `loss` that picks `best.pt`: `all` (default) every pixel, clouds included;
`valid` only the cloud-free ones, with the rule of the ENS (`ens.cloud_prob_threshold` /
`ens.cloud_prob_scale`), the squared error averaged over the valid pixels of the batch. The cloud
probability is not in the `.npy` files: the first run with `valid` reads it from the original
cubes and writes `<split>_T<T>_valid_thr<threshold>_scale<scale>.npy` next to them
(`src/dataset/valid_mask.py`, reused by the next runs; with `data.params.resize` below 128 a
pixel is valid only if all the pixels it averages are). `val_mse`, `val_psnr` and `val_ssim` stay
on every pixel, so runs with a different `loss_pixels` compare on the same numbers. The clouds
stay in the input: only the loss ignores them.

Train and validation are the two `.npy` files of the preprocessed
dataset (`paths.preprocessed_dir`): nothing is split here. At the end of the
training it measures `diffusion.scale_factor` (1 / std of the latents) and
`diffusion.shift_factor` (their mean) with the best weights, plus the per-channel
mean/std, and saves them in `best.pt`, together with the dataset id.

Every run writes only into its own folder, named after the start time:

```
registry/outputs/autoencoder/<YYYY-MM-DD_HH-MM-SS>/
  artifacts/
    config.json          resolved config
    config.yaml          same config, reloadable with --cfgdir
    training_info.json   run, dataset, model, compute cost, train/val metrics, checkpoints
    history.csv          one row per epoch
    train.log
  checkpoints/           best.pt and last.pt (none with autoencoder.save_checkpoints=false)
  results/
    curves/              loss, mse, psnr, ssim (train/val), lr
    reconstructions/     epochs_XXX/<band>.png every examples_every epochs, final/ with the
                         best weights: n_recon_examples val images (always the same ones),
                         columns = images, rows = ground truth / reconstruction / cloud
                         probability / |error| / 2 (cloud and error share a 0-1 scale)
```

Training stops early after `autoencoder.early_stopping_patience` epochs without
improving `val_<save_best_by>` by more than `early_stopping_min_delta` (0 = off).

Which autoencoder phase 2 loads (`diffusion.first_stage_config`; its `type` and
params are derived from `autoencoder`, nothing to write there), in order of
precedence:

| `first_stage_config.` | meaning |
| --- | --- |
| `pretrained_path` = a `best.pt`, or the folder of a run | that run. It decides the type and the params (the latent the DiT works on), whatever `autoencoder` says |
| `project_name` = `<name>` | the most recent completed run launched with `--project_name <name>`; it decides type and params too |
| `pretrained_path: latest` (default) | the most recent completed run with the **same autoencoder as the `autoencoder` section** (type, architecture, latent), on the same dataset at the same resolution. A run that does not fit is skipped, and the error lists why |

`registry/` is git-ignored except `registry/configurations/`.

#### The Masked Autoencoder (`autoencoder.type: mae`)

A ViT that cuts the image in `down_ratio × down_ratio` patches; a linear
bottleneck brings each token to `latent_channels`, so the latent has the shape the
DiT already expects. Its options are in `autoencoder.mae` (architecture, mask, lr).
It is trained in **two runs**, because the two have different objectives:

```bash
# 1. pretrain: 75% of the patches hidden from the encoder, loss only on the hidden ones
python src/scripts/run_autoencoder_train.py --project_name mae_pre --set     autoencoder.type=mae autoencoder.mae.stage=pretrain

# 2. finetune: the mask goes from 0.75 to 0, the loss covers every patch
python src/scripts/run_autoencoder_train.py --project_name mae_fine --set     autoencoder.type=mae autoencoder.mae.stage=finetune     autoencoder.mae.init_from=registry/outputs/autoencoder/<the pretrain run>     autoencoder.mae.lr=1e-4 autoencoder.mae.warmup_epochs=1
```

- The pretrain is the MAE objective proper. It is **not a usable first stage**: its
  decoder only learned to fill holes, and with no mask it reconstructs badly.
  `latest`, `project_name` and phase 2 skip or refuse it. Its `best.pt` is chosen by
  `val_masked_loss`.
- The finetune is what phase 2 loads, because the diffusion model uses the autoencoder
  with no mask at all. It measures `scale_factor` / `shift_factor` like the VAE.
- `init_from` loads the **weights only** (a checkpoint, or a run folder for its `best.pt`):
  optimizer, schedule and epoch start from scratch, since the finetune changes loss, mask
  and lr. That is what tells it apart from `resume_from`, which continues the same run.
  The two MAEs must be the same (the run fails otherwise). Without `init_from` the
  finetune starts from random weights: a ViT autoencoder with no pretraining, the control
  to tell whether the pretraining pays off.
- `val_psnr` / `val_ssim` are always measured with no mask, so they compare with the VAE.
  The finetune is only worth it if they get close to it: a worse decoder caps the
  quality of the diffusion whatever the DiT learns. If not: longer finetune, deeper
  decoder (`decoder_depth`), more `latent_channels`.
- Cost: 1024 tokens per image at `down_ratio` 4, and phase 2 encodes `B × T` frames per
  step. If it is too slow, `down_ratio: 8` (4× fewer tokens, a 16×16 latent).
- The latent has no KL term pulling it towards a unit Gaussian: look at the per-channel
  statistics in `training_info.json` and consider
  `diffusion.latent_normalization=shift_scale_per_channel`.
- Code derived from [facebookresearch/mae](https://github.com/facebookresearch/mae)
  (CC BY-NC 4.0: academic use, cite it).

### 3b. Condition Predictor (Mamba) — `src/scripts/run_condition_train.py`

Mamba prevede il meteo dei 20 frame futuri a partire da quello dei 10 frame di
contesto. Nella fase 2 il DiT può essere condizionato su questa previsione
invece che sul meteo futuro osservato: è lo schema di DF-Diff, con il blocco
*Condition Predictor* e il "Pretrained Mamba". Si addestra da solo, dopo il
preprocessing (non dipende dalla fase 1), e poi si congela.

```bash
python src/dataset/meso_series.py                                         # una volta: estrae il meteo dai cubi
python src/scripts/run_condition_train.py --project_name mamba_v1
python src/scripts/evaluate_condition.py --model latest --split iid ood   # alla fine, una volta sola
```

**Dal cubo alla serie.** In un cubo il meteo (`mesodynamic`) è una griglia di
80×80 celle da 1,28 km, con 5 variabili (pioggia, pressione, temperatura media,
minima e massima) e un valore al giorno. `src/dataset/meso_series.py` lo riduce a
un valore per frame e per variabile con lo stesso codice del dataloader del DiT
(`load_meso_dynamic`). Le due medie si fanno variabile per variabile:

1. **media spaziale** delle 4 celle centrali (2×2, cioè 2,56 km, l'area
   dell'immagine satellitare), come per il DiT;
2. **media temporale** dei 5 giorni di ogni frame (`condition.meso_agg: mean`),
   cioè il meteo accumulato nel periodo. Il DiT oggi prende invece il solo
   giorno della foto (`data.params.meso_agg: last`). Con la pioggia
   `0, 0, 12, 0, 0` mm il giorno della foto dà 0, la media 2,4 mm/giorno.

Mamba legge quindi una tabella **10 × 5** e ne prevede una **20 × 5**: prima la
media, poi la previsione. Prevedere le medie dà lo stesso risultato atteso che
prevedere i giorni singoli e poi mediarli, ma è un bersaglio molto meno
rumoroso.

**Dati e cartelle.**
- Cubi e split sono quelli di `dataset.json`.
- Vengono estratti anche gli split di test di `condition.test_splits`, quando
  `data/raw/<split>_test_split/` esiste.
- Tutto finisce in `data/preprocessed/<name>/condition_<meso_agg>/`:
  - `<split>.npz`: le serie;
  - `stats.json`: min e max sul train, cioè la normalizzazione in [-1, 1] di
    `cond_stats.json`, con valori identici quando l'aggregazione coincide;
  - `series.json`: parametri, id del dataset e cubi scartati.
- Se le serie mancano, l'estrazione parte da sola al primo training. Se sono
  state estratte con altri parametri, il lancio si ferma: si rifanno con
  `--overwrite`.

**Il modello.** S-Mamba (`src/model/mamba/`), cioè l'implementazione ufficiale
ripulita dai moduli inutilizzati: le correzioni sono descritte in
`src/model/mamba/errori_corretti.txt`. In alternativa si può usare PatchMixer,
scelto con `condition.model.name`.
- La loss è la MSE sul meteo normalizzato, così le 5 variabili pesano allo
  stesso modo.
- Le dimensioni della rete in `configuration_0.yaml` sono solo un punto di
  partenza: si scelgono con lo sweep `sweep_condition_0.yaml` sulla validazione.

Ogni run scrive solo nella sua cartella, con la stessa struttura delle altre fasi:

```
registry/outputs/condition/<YYYY-MM-DD_HH-MM-SS>/
  artifacts/      config, training_info.json, history.csv (train_loss, val_loss,
                  val_rmse, val_rmse_<variabile>, ...), train.log
  checkpoints/    best.pt e last.pt: pesi + architettura + normalizzazione + id del dataset
  results/
    curves/       loss, lr, rmse_by_lead (modello e baseline per frame di anticipo)
    forecasts/    epoch_XXX/val.png ogni condition.examples_every epoche, final.png
    statistics/   metrics_val.json (fine training), metrics_<split>.json (evaluate_condition.py)
```

**Valutazione.**
- Ogni valutazione confronta il modello con due baseline: la **persistenza**
  (l'ultimo frame ripetuto) e la **media del contesto**.
- Gli errori sono riportati sia normalizzati sia, variabile per variabile, nelle
  unità dei cubi.
- Gli split di test si valutano una volta sola, sul modello già scelto. Extreme
  (20 + 40) e seasonal (70 + 140) hanno orizzonti più lunghi di 10 → 20 e
  richiedono un rollout, non ancora implementato.

**Collegamento con la fase 2.** `load_condition_predictor(cfg)`, in
`src/model/condition_utils.py`, carica `condition.pretrained_path`. Con `latest`
prende l'ultimo run completato sullo stesso dataset e con le stesse serie, come
per il VAE. Poi lo congela e, dato il meteo `(B, 30, 5)` come lo legge il DiT,
restituisce lo stesso tensore con i 20 frame futuri sostituiti dalla
previsione.
- Prima di tutto controlla che il DiT legga il meteo nel modo in cui Mamba è
  stato addestrato: stesso dataset, stessi frame, stesso `meso_agg`, stessa
  normalizzazione. Se no, si ferma.
- Per usarlo va quindi impostato `data.params.meso_agg: mean`, e il DiT va
  riaddestrato con quel meteo.
- Dentro la fase 2 si usa con `diffusion.weather` (vedi sotto): l'esperimento
  chiave di DF-Diff è condizionare il DiT una volta con il meteo osservato e una
  volta con quello previsto.

### 4. Fase 2 — diffusion: `src/scripts/run_diffusion_train.py`

```bash
accelerate launch src/scripts/run_diffusion_train.py --project_name diffusion_v1
```

Addestra il DiT sui latenti, con l'autoencoder della fase 1 **congelato**.
Prima di caricarne i pesi controlla che l'architettura descritta dal config sia
quella con cui il checkpoint è stato prodotto, e si ferma subito se non combacia.
It also refuses a VAE trained on a different dataset (dataset id) or at a
different resolution. Its train and validation cubes are the train and val
splits of `dataset.json`, the same the autoencoder used.

The DiT works on normalized latents, chosen by `diffusion.latent_normalization`:

| value | encode | decode |
|---|---|---|
| `shift_scale` (default) | `z = (z_vae - shift_factor) * scale_factor` | `z_vae = z / scale_factor + shift_factor` |
| `shift_scale_per_channel` | `z[c] = (z_vae[c] - channel_shift_factors[c]) * channel_scale_factors[c]` | `z_vae[c] = z[c] / channel_scale_factors[c] + channel_shift_factors[c]` |
| `scale` (formula used up to 2026-10-08) | `z = z_vae * scale_factor` | `z_vae = z / scale_factor` |

With the values at `null` (default) the ones measured by phase 1 are read from
the VAE checkpoint (for a checkpoint written before the shift existed,
`shift_factor` comes from `latent_mean` in its run's `training_info.json`); a
value in the config wins. `shift_scale_per_channel` needs the per-channel
statistics, measured by phase 1 from 2026-10-08; for an older VAE run add them
with `python src/scripts/measure_latent_stats.py --run_dir registry/outputs/autoencoder/<run>`
(it keeps the run's global values as they are). At start-up the console
shows the mode, the formula, both values with their source, and the mean/std the
DiT ends up seeing; the same goes into `training_info.json`
(`first_stage.latent_normalization`) and the resolved `config.yaml`.

Like phase 1, every run writes only into its own folder, named after the start
time (the config is saved after the VAE path, `scale_factor`/`shift_factor` and the resumed
checkpoint are resolved, so it records what actually ran):

```
registry/outputs/diffusion/<YYYY-MM-DD_HH-MM-SS>/
  artifacts/
    config.json / config.yaml  resolved config
    training_info.json   run, dataset, first stage (VAE path, its run, latent
                         normalization: mode, formula, scale/shift_factor and where
                         they came from), model, training, metrics, compute,
                         checkpoints
    history.csv          one row per epoch: train loss and latent RMSE, the
                         validation RMSEs on the epochs with a validation
    lead_time.csv        pixel RMSE per predicted frame, model and context-mean
                         baseline, one block per validation
    train.log
  checkpoints/
    checkpoint-<step>/   accelerate states every accelerate.checkpointing_steps,
                         plus one at the end of the training (for resuming)
    best/                the epoch chosen by diffusion.save_best_by (default: lowest
                         val latter_rmse), with best_metric.json
  results/
    curves/              loss, latent_rmse, pixel_rmse, rmse_by_lead_time, lr
    forecasts/           epoch_XXX/<cube>/<band>.png at every validation: the same
                         diffusion.n_forecast_examples val cubes, columns = predicted
                         frames, rows = ground truth / prediction / cloud probability /
                         |error| / 2 (grey = cloudy pixels, left out of the metrics);
                         val/ = the same cubes with the best checkpoint (one more inference), iid/, ood/, ... =
                         test splits (test_eval.export_cubes cubes each)
```

`loss.png` has only the training curve, plus the validation one with
`diffusion.save_best_by=loss` (the validation otherwise samples full forecasts and
measures their RMSE: latent in `latent_rmse.png`, pixels in `pixel_rmse.png` and
`rmse_by_lead_time.png`).
In the terminal, one progress bar per epoch (its steps, running loss and
latent RMSE) and one per validation (its batches, running `latter_rmse`), each
followed by a summary in the log.

`--project_name` is a label recorded in `training_info.json`. To continue a
training: `--resume_from_checkpoint <run>/checkpoints/checkpoint-<step>`, or
`latest` for the newest checkpoint of the newest run with the same
`--project_name`. The resumed run gets a new folder, inherits the history rows
and the best of the earlier one (if it was chosen by the same `diffusion.save_best_by`),
and continues from that step.

Per una sola validazione da un checkpoint, senza addestrare (it gets its own
folder too, with `mode: validate_only`):

```bash
accelerate launch src/scripts/run_diffusion_train.py --project_name diffusion_v1 \
    --validate_only --resume_from_checkpoint registry/outputs/diffusion/<run>/checkpoints/best
```

#### Weather of the predicted frames: observed or forecast by Mamba

The DiT is conditioned on the weather of all its 30 frames (`meso_condition_image`). The weather of
the 10 context frames is always the observed one; for the 20 frames to predict `diffusion.weather`
chooses:

```yaml
diffusion:
  weather:
    source: ground_truth      # ground_truth | condition | no_meteo | no_external_conditioning | no_conditioning
    condition_path: null      # best.pt of a condition run, or latest; null = condition.pretrained_path
```

- `ground_truth` (default): the weather observed in the cube, as the model has always done.
- `condition`: the forecast of the frozen Condition Predictor (Mamba, step 3b), made from the observed
  weather of the 10 context frames. The observed weather of the future is never read.

Three ablations of the conditioning change the **network**, not only the data (no Condition Predictor is
loaded; the three flags `diffusion.network_config.params.use_weather / use_static / use_frame_embedding`
are derived from the source):

| `source` | weather | DEM | frame embedding in the adaLN |
|---|---|---|---|
| `ground_truth`, `condition` | yes | yes | yes |
| `no_meteo` | no | yes | yes |
| `no_external_conditioning` | no | no | yes |
| `no_conditioning` | no | no | no (`c` = sigma embedding) |

The frame embedding is the sinusoidal positional encoding of `ClimateEmbedder` (fed with zeros when the
weather is off, so it is the same as in the weather runs). The positional encodings of the backbone
(`input_pos_encoder`, temporal attention) are part of the architecture and stay in every mode. Without
weather and DEM the guidance of `VanillaCFG` would be the identity, so the guider becomes `IdentityGuider`
(one pass instead of two). Train, validation and test read the same source from the config of the run,
and a checkpoint of another mode is refused when loaded. All the ablations from one config, no new yaml:

```bash
for s in no_meteo no_external_conditioning no_conditioning; do
  python src/scripts/run_diffusion_train.py --cfgdir configuration_small.yaml \
      --project_name small_$s --set diffusion.weather.source=$s
done
```

It holds everywhere the DiT reads a batch: training, validation, ENS on the training cubes, the
`test_eval` at the end, and `evaluate_ens.py` / `inference_visualization.py`, which read the choice
from the config saved in the run. So a run trained with `condition` is evaluated with it, and the
`config.yaml` and `training_info.json` (`weather`) say which Mamba it used. The inference scripts can
override it on a finished run, e.g. a DiT trained on the observed weather evaluated on the forecast:

```bash
python src/scripts/evaluate_ens.py --model latest --split iid ood --weather-source condition
python src/scripts/evaluate_ens.py --model latest --split iid --weather-source condition --weather-checkpoint registry/outputs/condition/<run>/checkpoints/best.pt
python src/scripts/inference_visualization.py --type dit --model latest --split val iid --weather-source condition
```

`--weather-source` is `config` (default, what the run says), `ground_truth` or `condition`;
`--weather-checkpoint` is a `best.pt` or `latest`. Only `ground_truth` and `condition` can be exchanged
(same network): a run trained with `no_*` is evaluated as trained, and asking for another source stops.

The predictor must fit what the DiT reads, and `load_condition_predictor` stops otherwise: same
dataset (id), same frames (10 -> 20), `data.params.meso_agg` equal to the one it was trained with
(`mean` by default, so set `data.params.meso_agg: mean`, and the DiT trained with `last` is not
comparable), same cells and normalization, same `preprocessing.nan_options`. The predictor forecasts
20 frames from 10: iid, ood and the validation set work as they are; extreme and seasonal only
autoregressively (`test_eval.long_window: false`, `--autoregressive`), where every 10 + 20 block reads
the observed weather of its context and gets a forecast for its 20 frames. With `long_window: true`
those splits are skipped with an error that says why.

`S_Mamba` runs only where `mamba_ssm` is installed (Linux with an NVIDIA GPU, e.g. WSL); `PatchMixer`
runs anywhere. The predictor is 1 MB and runs in float32 next to the DiT, one forward per batch.

#### Loss pixels, best-epoch criterion, ENS and test evaluation

| config key | what it does |
|---|---|
| `diffusion.loss_pixels` | `all` (default) or `valid`: with `valid` the diffusion loss (training and validation) leaves out the cloudy pixels of the target frames, with the same rule as the ENS (`ens.cloud_prob_threshold` / `ens.cloud_prob_scale`, read from the original `.npz`; `ens.enabled` is not needed). The pixel mask is area-averaged to the latent resolution: each latent cell weighs the fraction of its pixels that are valid |
| `diffusion.save_best_by` | the validation epoch kept as `checkpoints/best`: `rmse` (default, lowest `latter_rmse`), `loss` (lowest validation loss, computed with the same sigmas and noises at every validation and without condition dropout, so that epochs are compared on the same draws) or `ens` (highest validation ENS, needs `ens.enabled` and `ens.validation`). `best_metric.json` records the criterion, and a resumed run inherits the best only if it used the same one |
| `ens` | EarthNet metrics during the training: ENS (harmonic mean of MAD, OLS, EMD, SSIM) plus SSIM_RAW, P-MAE, N-MAE, on the validation set at every validation and, with `ens.train`, on a sample of training cubes. Every cube is predicted `run.val_num_samples` times and the best prediction is kept. `val_*` / `train_*` columns in `history.csv`, plots in `results/curves/ens*.png`. Needs `earthnet` and `scikit-image` |
| `test_eval` | at the end of the training, `src/scripts/evaluate_ens.py` runs on `test_eval.splits` (iid, ood, extreme, seasonal) with the `best` checkpoint; results in `<run>/results/statistics/` (`long_window`: false evaluates extreme/seasonal autoregressively, `batch_size`: cubes per batch), a failure does not fail the run. **It is on by default and scores every cube of the splits (about 16k): for a debug run use `--set test_eval.enabled=false` or `test_eval.subset=N`** |

The test splits are read from `data/raw/<split>_test_split/{context,target}` and keep
the windows of the EarthNet2021 files: iid and ood 10 + 20 frames, extreme 20 + 40,
seasonal 70 + 140. For extreme and seasonal there are two ways to work (`test_eval.long_window`,
`--autoregressive` by hand): `long_window: true` (default) rebuilds the DiT at the length of the
split, so it works on sequences longer than the 30 frames it was trained on (see `with_windows`
in `inference_visualization.py`); `long_window: false` keeps the trained DiT (10 context + 20
predicted frames) and covers the target window in blocks of 20 frames, each one starting from the
last 10 frames available (the observed ones for the first block, the predicted ones of the previous
block for the others; the weather is the real one of each block). The files of the autoregressive
mode are named `metrics_results_<split>_autoreg_K_<K>.{json,csv}` and `forecasts/<split>_autoreg/`.
The cubes of the test splits are not copied anywhere: context and target files are read and joined
in memory by the dataset (`src/dataset/test_cubes.py`).

The same evaluations can be run by hand on any finished run (`--model` is the run folder,
a piece of its name, or `latest`):

```bash
python src/scripts/evaluate_ens.py    --model latest --split val iid ood extreme seasonal --num-samples 5
python src/scripts/evaluate_ens.py    --model latest --split extreme seasonal --autoregressive   # *_autoreg files
python src/scripts/evaluate_ae_ens.py --model latest --split train val iid          # autoencoder only
python src/scripts/evaluate_ae_ens_emd.py --model latest --split iid                # autoencoder, clouds out of the input
python src/scripts/inference_visualization.py --type dit --model latest --split val iid --num-samples 3
```

`evaluate_*` write `metrics_results_<split>_K_<K>.{json,csv}` into `<run>/results/statistics/`
(a partial evaluation, `--subset N` or `--max-cubes N`, gets a `_subsetN` / `_firstN` suffix
so that it does not overwrite the one of the whole split); `inference_visualization.py`
writes the figures into `<run>/results/predictions/`.

`evaluate_ae_ens_emd.py` is a diagnostic with the oracle, not a number to report: before the
autoencoder sees the target frames, every cloudy pixel (mask of the ENS) is replaced, band by band,
by the median of the same pixel over the cloud-free instants of the cube, and the reconstruction is
scored against the original target next to the plain one (same cubes, same noise of OLS). It tells
how much the ENS of the autoencoder would gain if the clouds did not enter it, in particular the EMD,
whose CDF of the prediction counts every instant and the one of the target only the valid ones. It
takes the arguments of `evaluate_ae_ens.py` plus `--no-baseline`, and writes
`metrics_results_medianfill_<split>_K_<K>.{json,csv}`.

`evaluate_ens.py` scores on separate processes (`--scoring-workers`) while the GPU predicts the next
batch, and logs the peak VRAM at the end of each split: above ~90% of the memory the inference
slows down, use a smaller `--batch-size` (`test_eval.batch_size` in the config).

---

## Configurazione

Tutto passa da un unico oggetto `cfg`, tipizzato, definito in **`src/config.py`**
e valorizzato dai yaml in `registry/configurations/`.

```python
cfg     = config_from_cli(config_file="configuration_0.yaml", project_name="run_1")
outputs = create_shared_run_outputs(cfg.diffusion.outputs_dir, "forecasts")  # registry/outputs/diffusion/<timestamp>/
rt      = setup_runtime(cfg, outputs)  # accelerator, dtype, seed, logging
```

Le precedenze, dalla più debole alla più forte:

```
schema (src/config.py)  <  yaml (--cfgdir)  <  flag  <  --set chiave=valore
```

**Da terminale**, tutto passa dalle flag:

```bash
python src/scripts/run_diffusion_train.py \
    --project_name diffusion_v1 \
    --cfgdir configuration_0.yaml \
    --set accelerate.num_train_epochs=30 diffusion.scale_factor=0.091269
```

**Dall'IDE** (Run/Debug, che non passa argomenti) valgono i default in testa ai
due script, `DEFAULT_CONFIG_FILE` e `DEFAULT_PROJECT_NAME`. Quando un ripiego
entra in gioco viene scritto a video, così non passa inosservato.

`--cfgdir` accetta un percorso o il solo nome di un file in
`registry/configurations/`. Ogni altro percorso del config è relativo alla root
del progetto: la working directory ci viene spostata all'avvio, quindi si può
lanciare da qualunque cartella.

Tre regole che tengono il config onesto:

- **un parametro, una sorgente.** Quello che si può derivare è un'interpolazione
  (`${...}`) e nel yaml non si scrive. L'architettura del VAE, per esempio, si
  dichiara solo nella sezione `autoencoder`: la fase 2 la legge da lì.
- **le cartelle stanno in `paths`**, e tutto il resto le interpola.
- **one split, one place.** Cubes are selected and split only by the
  preprocessing (`dataset.json`); the two phases only read it.
- **niente valori liberi nel codice.** Ogni numero che influenza un run viene da
  `cfg`; `validate_config()` controlla valori ammessi e coerenze a ogni caricamento
  e riporta tutti gli errori insieme, prima che il run parta.

---

## Struttura del progetto

```
data/
  raw/                     minicubi .npz di EarthNet -- SOLA LETTURA
  preprocessed/<name>/     one folder per preprocessed dataset (dataset.json, stats,
                           cond_stats, .npy, manifest, config.yaml, log)
    condition_<meso_agg>/  serie del meteo del Condition Predictor (passo 3b)

registry/
  configurations/          i yaml di configurazione (configuration_0.yaml)
  checkpoints/             checkpoints promoted by hand (the ones in regular use)
  outputs/autoencoder/     one folder per phase-1 run (see step 3)
  outputs/condition/       one folder per Condition Predictor run (see step 3b)
  outputs/diffusion/       one folder per phase-2 run (see step 4)
  outputs/sweeps/<name>/   one folder per hyperparameter search (see below)

src/
  config.py                schema tipizzato + riga di comando. Punto di partenza
                           di tutto: qui si leggono e si cambiano i parametri
  dataset/                 download, preprocessing, dataset dell'autoencoder
    dataset_info.py        dataset.json: split lists and dataset id, read by both phases
    valid_mask.py          cloud-free mask of the images of a split (autoencoder.loss_pixels=valid)
    meso_series.py         passo 3b: serie del meteo per cubo, normalizzazione, dataset
  model/                   architetture e funzioni delle due fasi
    sgm/                   DiT, sampler, denoiser, loss (da Stable Diffusion)
    mamba/                 S-Mamba e PatchMixer (Condition Predictor), errori_corretti.txt
    diffusion_utils.py     fase 2: modelli, dataloader, training loop
    autoencoder_utils.py   fase 1: costruzione del VAE, checkpoint, metriche
    mae/                   Masked Autoencoder: modello, wrapper con l'API dell'AutoencoderKL
    condition_utils.py     passo 3b: modello, checkpoint, load_condition_predictor per la fase 2
  training/
    runtime.py             Runtime: accelerator, dtype, logging, device, W&B tracker
    state.py               TrainState / TrainMetrics: progresso e misure del run
    run_outputs.py         the run folder under registry/outputs/ and its files
    tracking.py            live report on Weights & Biases (wandb section)
    sweep.py               hyperparameter search with Optuna over the run scripts
    train_autoencoder.py   fase 1: dati, modello (VAE o MAE), loop
    mae_training.py        fase 1, solo MAE: modello dal config, init_from, ottimizzatore, maschera
    train_condition.py     passo 3b: dati, modello, loop, valutazione con le baseline
  scripts/
    run_autoencoder_train.py   punto d'ingresso fase 1
    run_condition_train.py     punto d'ingresso passo 3b
    evaluate_condition.py      passo 3b: valutazione sugli split di test
    run_diffusion_train.py     punto d'ingresso fase 2
    measure_latent_stats.py    adds the per-channel latent stats to an older VAE run
    evaluate_ae_ens_emd.py     ENS of the autoencoder with the cloudy pixels of the input replaced by the median
    run_sweep.py               entry point of a hyperparameter search
  utils/
    metrics.py             MAE, MSE, RMSE, RSE, CORR (passo 3b)
    autoencoder_runs.py    i run dell'autoencoder su disco: quale carica la fase 2

tests/                     test (python -m pytest), con cubi EarthNet sintetici

other/                     legacy code and references, not maintained (old trainer,
                           old configs, old requirements)
```

Every run writes only under `registry/outputs/`: there is no `workdir/` any more.

Gli script di lancio hanno tutti la stessa forma — configurazione, dati, modello,
training — e non contengono parametri: solo il cablaggio fra i pezzi.

I tre oggetti che attraversano il codice:

| | cos'è | dove nasce |
|---|---|---|
| `cfg` | cosa si addestra | `src/config.py`, dai yaml |
| `rt` | su cosa gira: accelerator, dtype, device, log | `src/training/runtime.py` |
| `state` | a che punto è: step, epoca, resume, metriche | `src/training/state.py` |

---

## Weights & Biases

`wandb.enabled: true` (or `--set wandb.enabled=true`) reports both phases live
on W&B: the per-epoch metrics of `history.csv` (`epoch/...`), the per-step
training loss of phase 2 (`step/...`), the best values in the run summary,
the files of `artifacts/` and `results/` (followed while they change), and the
example PNGs as images. Checkpoints are never uploaded. The W&B run is named
`<phase>/<project_name>/<timestamp>`, grouped by `project_name`, with the
resolved config; its local files go into `<run folder>/wandb/`.

```bash
wandb login                     # once per machine, for wandb.mode=online
python src/scripts/run_autoencoder_train.py --project_name vae_32 --set wandb.enabled=true
# offline (no network): wandb.mode=offline, then: wandb sync <run folder>/wandb/offline-run-*
```

Keys: `project`, `entity`, `mode` (online | offline), `tags`, `upload_files`,
`log_images`.

## Hyperparameter search (Optuna)

```bash
python src/scripts/run_sweep.py --sweep sweep_diffusion_0.yaml
```

A sweep is a yaml in `registry/configurations/` (schema `SweepCfg` in
`src/training/sweep.py`). Each trial is one ordinary run of the phase script,
launched as a subprocess with `--set` overrides, so the training code is not
aware of the sweep. Trials run one at a time.

| file | what it searches |
|---|---|
| `sweep_diffusion_0.yaml` | phase 2, trains every trial: lr, warmup, DiT depth / hidden_size / heads, MinSNR gamma, past_weight |
| `sweep_autoencoder_0.yaml` | phase 1: lr, weight decay, batch size, block_out_channels, layers_per_block |
| `sweep_condition_0.yaml` | step 3b: S-Mamba d_model, d_ff, e_layers, d_state, dropout, use_norm, lr (series extracted once, before the trials) |
| `sweep_sampling_0.yaml` | phase 2, `mode: validate_only`: sampler steps and CFG scale on a trained `checkpoint`, no training |

The keys of a sweep:

| key | meaning |
|---|---|
| `name` | the study and its folder `registry/outputs/sweeps/<name>/` |
| `phase`, `mode` | `autoencoder` / `diffusion`; `train`, or `validate_only` (diffusion, with `checkpoint`) |
| `base_config` | the run config(s), as `--cfgdir` |
| `fixed` | dotlist overrides applied to every trial (e.g. fewer epochs) |
| `params` | the search space: `{type: float\|int, low, high, step?, log?}` or `{type: categorical, choices: [...]}`; `choices: {name: value}` for list values such as `block_out_channels` |
| `metric`, `direction` | a `val_` column of `history.csv`, minimize / maximize |
| `n_trials` | total of the study, earlier launches included |
| `sampler` | `tpe` (default, `n_startup_trials` random trials first, `multivariate`) or `random`; `seed` |
| `pruning` | `MedianPruner`: `n_startup_trials`, `n_warmup_steps` (epochs), `interval_steps` |
| `launcher` | null = `python` (phase 1) / `python -m accelerate.commands.launch` (phase 2) |
| `poll_seconds`, `stop_timeout_seconds` | how often `history.csv` is read; how long to wait after SIGINT |

How it works:
- **Metric.** The value of a trial is the best `metric` over the rows of its
  `history.csv` (the epoch of `checkpoints/best`). In `validate_only` it is the
  value of the single validation.
- **Pruning.** While a trial runs, its new `history.csv` rows are reported to
  Optuna, at step = epoch. When the pruner stops a trial, the sweep sends
  SIGINT to the trial: its run folder says `interrupted`, Optuna says `PRUNED`.
  In phase 2 rows exist only at validations, so `validate_epoch_interval` sets
  how often trials are compared.
- **Resume.** Rerunning the same yaml resumes the study (`study.db`) and runs
  only the missing trials. Only `n_trials`, `launcher`, `poll_seconds` and
  `stop_timeout_seconds` may change; any other change is refused, so give a new
  search space a new `name`. Trials stopped by Ctrl-C, or left behind by a
  sweep that was killed, do not count toward `n_trials` and are run again.
- **Failures.** A trial whose config is invalid, or whose run crashes, is
  recorded as `FAIL` with its reason, and the sweep goes on.
- **VAE.** A diffusion sweep resolves `pretrained_path: latest` once, when the
  study is created, and every trial uses that VAE. Trial folders live under
  `outputs/sweeps/`, so `latest` never picks a trial run. To use an
  autoencoder trial in phase 2, pass its `checkpoints/best.pt` as
  `pretrained_path`.
- **Not searchable.** `preprocessing.*` (the dataset must already exist), and
  `autoencoder.*` in a diffusion sweep. The keys the sweep sets itself:
  `run.project_name` (= `name`), the `outputs_dir` of the phase, `wandb.tags`
  (`sweep`, `<name>`, `trial_XXXX`), and, in `validate_only`,
  `run.validate_only` / `run.resume_from_checkpoint`.
- **W&B.** With `wandb.enabled` (in `fixed` or in the base config), all the
  trials of a study are in the same W&B group (`project_name` = `name`).

```
registry/outputs/sweeps/<name>/
    sweep.yaml       the study definition
    study.db         Optuna study (SQLite); optuna-dashboard sqlite:///<path> browses it (pip install optuna-dashboard)
    sweep.log        log of the sweep
    trials.csv       one row per trial: state, value, last epoch, sampled values, run folder, fail reason
    best.json        the best completed trial
    trial_XXXX/
        console.log  stdout + stderr of the trial
        <timestamp>/ the run folder, same layout as registry/outputs/<phase>/
```

Selection uses validation metrics only. Re-train the best configuration
at full scale (more epochs, full dataset) before reporting it. Every
phase-2 trial keeps `checkpoints/best` and one final `checkpoint-<step>`:
delete the trial folders you no longer need.

## Test

```bash
python -m pytest
```

I test costruiscono un piccolo dataset EarthNet sintetico, ci fanno girare il
preprocessing vero e verificano la catena del Condition Predictor:
- configurazione;
- estrazione del meteo, confrontata valore per valore con la definizione;
- addestramento dei due modelli, checkpoint e valutazione;
- sweep e caricamento nella fase 2;
- i modelli Mamba e le metriche.

`mamba-ssm` gira solo su GPU NVIDIA. Senza, i test usano un sostituto CPU
(`tests/stubs/`) e saltano solo il test con i kernel veri, segnato `cuda`.

## Note

- `PYTHONPATH` deve contenere la root del progetto e `src/model` (per `sgm`).
- A phase-2 run starts a new training unless `--resume_from_checkpoint` is
  given (a checkpoint folder, or `latest` for the same `--project_name`).
- `other/requirements-legacy.txt` è il vecchio elenco di dipendenze, tenuto solo come
  riferimento: non installarlo (chiede torch 2.1/cu118, che non gira sulle GPU
  Blackwell).
