"""
Adattatore che fa passare il MAE per un AutoencoderKL di diffusers.

Il codice che usa il first stage (la fase 2, le metriche dei latenti della
fase 1, la visualizzazione) parla con lui in un solo modo:

    z   = first_stage_model.encode(x).latent_dist.mean
    out = first_stage_model.decode(z)          # poi out[0] / out.sample

Invece di toccare tutti quei punti, qui il MAE viene avvolto in un nn.Module che
espone la stessa identica interfaccia, riusando le classi di output di diffusers
(AutoencoderKLOutput, DecoderOutput, DiagonalGaussianDistribution): cosi' il
duck typing e' garantito, indicizzazione out[0] compresa.

Il MAE e' deterministico: la "posterior" e' una gaussiana degenere costruita con
deterministic=True, quindi sample() e mean restituiscono lo stesso tensore. E'
la stessa cosa che la fase 2 gia' fa col VAE, dove usa .mean e non un campione.
"""

import logging
import os

import torch
import torch.nn as nn
from diffusers.models.autoencoders.vae import (
    DecoderOutput,
    DiagonalGaussianDistribution,
)
from diffusers.models.modeling_outputs import AutoencoderKLOutput

from .models_mae import build_mae

logger = logging.getLogger(__name__)


class MAEFirstStage(nn.Module):
    """
    Wrapper con l'API di AutoencoderKL attorno a un MaskedAutoencoderViT.

    Il mascheramento qui non c'entra: serviva a imparare la rappresentazione,
    in inferenza si codifica l'immagine intera. Il percorso mascherato resta
    raggiungibile da `self.mae(imgs, mask_ratio)`, ed e' quello che usa il training.
    """

    def __init__(self, mae):
        super().__init__()
        self.mae = mae

        self.in_channels = mae.in_chans
        self.latent_channels = mae.latent_channels
        self.down_ratio = mae.patch_size

    def encode(self, x, return_dict=True):
        z = self.mae.encode_to_grid(x)

        # DiagonalGaussianDistribution vuole [mean, logvar] concatenati sui
        # canali; con deterministic=True std e var vengono azzerate e sample()
        # restituisce la media, quindi il logvar passato e' ininfluente.
        parameters = torch.cat([z, torch.zeros_like(z)], dim=1)
        posterior = DiagonalGaussianDistribution(parameters, deterministic=True)

        if not return_dict:
            return (posterior,)
        return AutoencoderKLOutput(latent_dist=posterior)

    def decode(self, z, return_dict=True):
        sample = self.mae.decode_from_grid(z)

        if not return_dict:
            return (sample,)
        return DecoderOutput(sample=sample)

    def forward(self, x):
        return self.decode(self.encode(x).latent_dist.mean).sample


def new_mae_first_stage(params):
    """
    Un MAEFirstStage con pesi casuali dagli iperparametri `params` (dict, quelli
    di build_mae: sia 'in_channels' che 'in_chans'). E' quello che il training
    dell'autoencoder addestra.
    """
    return MAEFirstStage(build_mae(params))


# Chiavi del checkpoint che interessano a chi lo carica come first stage. Il
# resto (ottimizzatore, metriche per epoca...) non serve qui.
_META_KEYS = ("mae_params", "arch", "stage", "dataset", "scale_factor", "shift_factor",
              "latent_stats", "epoch", "best_metric", "save_best_by")


def load_mae_state_dict(path):
    """
    Estrae i pesi dal checkpoint scritto dal training dell'autoencoder
    (save_checkpoint(): dict con 'model_state_dict' e stato di ottimizzatore e
    scheduler), oppure da un torch.save(model.state_dict()).

    Restituisce (state_dict, meta): `meta` e' il contenuto non-pesi del checkpoint
    che serve a ricostruire e controllare il modello (iperparametri, fase di
    training, dataset, scale/shift misurati). I pesi sono sempre quelli del MAE
    nudo, senza il prefisso 'mae.' del wrapper.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    meta = {}

    if isinstance(ckpt, dict):
        meta = {k: ckpt[k] for k in _META_KEYS if k in ckpt}
        for key in ("model_state_dict", "state_dict", "mae", "module"):
            inner = ckpt.get(key)
            if isinstance(inner, dict):
                ckpt = inner
                break

    if not isinstance(ckpt, dict):
        raise TypeError(f"{path}: atteso uno state_dict, trovato {type(ckpt)}")

    if any(k.startswith("module.") for k in ckpt):
        ckpt = {k.replace("module.", "", 1): v for k, v in ckpt.items()}

    # I pesi salvati da un MAEFirstStage hanno il prefisso 'mae.'; si normalizza
    # al MAE nudo.
    if any(k.startswith("mae.") for k in ckpt):
        ckpt = {k[len("mae."):] if k.startswith("mae.") else k: v for k, v in ckpt.items()}

    return ckpt, meta


def build_mae_first_stage(first_stage_config):
    """
    Costruisce il first stage MAE dal config della diffusione e ci carica i pesi.

    Stessa firma e stesso valore di ritorno di build_first_stage_model() per il
    VAE: (modello, info), con info che riporta in_channels / latent_channels /
    down_ratio usati da check_data_model_alignment() e quello che la fase 1 ha
    scritto nel checkpoint (dataset, scale_factor, shift_factor, latent_stats).
    """
    # OmegaConf o dict semplice, indifferente.
    params = first_stage_config.get("params", None)
    if params is not None and not isinstance(params, dict):
        from omegaconf import OmegaConf

        params = OmegaConf.to_container(params, resolve=True)
    params = dict(params or {})

    pretrained_path = first_stage_config.get("pretrained_path", None)
    if pretrained_path is None:
        raise ValueError("first_stage_config.pretrained_path non impostato nel config")
    if not os.path.isfile(pretrained_path):
        raise FileNotFoundError(f"pesi del MAE non trovati: {pretrained_path}")

    state_dict, meta = load_mae_state_dict(pretrained_path)

    declared_type = (meta.get("arch") or {}).get("type")
    if declared_type not in (None, "mae"):
        raise ValueError(
            f"{pretrained_path} e' un autoencoder di tipo {declared_type!r}, ma il config "
            f"chiede un MAE (autoencoder.type=mae / first_stage_config.type=mae)."
        )

    if meta.get("stage") == "pretrain":
        raise ValueError(
            f"{pretrained_path} e' il risultato del solo pretrain: il decoder ha "
            "imparato a riempire buchi e a mask 0 ricostruisce male. Come first stage "
            "serve un run di finetune (autoencoder.mae.stage=finetune, con "
            "autoencoder.mae.init_from sul checkpoint del pretrain)."
        )

    # Il checkpoint porta con se' gli iperparametri con cui il MAE e' stato
    # costruito: se il config dice altro e' un errore, non un warning, perche'
    # altrimenti il mismatch si scoprirebbe come pesi mancanti o, peggio, come
    # latenti della forma sbagliata.
    ckpt_params = meta.get("mae_params")
    if isinstance(ckpt_params, dict):
        normalized = dict(ckpt_params)
        if "in_channels" in params:
            params["in_chans"] = params.pop("in_channels")
        conflicts = {
            k: (params[k], normalized[k])
            for k in params
            if k in normalized and params[k] != normalized[k]
        }
        if conflicts:
            raise ValueError(
                f"{pretrained_path} e' stato allenato con iperparametri diversi da "
                f"quelli del config: "
                + ", ".join(f"{k}: config={c} ckpt={w}" for k, (c, w) in conflicts.items())
            )
        merged = dict(normalized)
        merged.update(params)
        params = merged

    # In inferenza il gradient checkpointing e' solo overhead.
    params["use_checkpoint"] = False

    mae = build_mae(params)

    info_load = mae.load_state_dict(state_dict, strict=False)
    if info_load.missing_keys:
        raise RuntimeError(
            f"{pretrained_path} non combacia con il MAE costruito dal config: "
            f"{len(info_load.missing_keys)} pesi mancanti, es. "
            f"{info_load.missing_keys[:5]}"
        )
    if info_load.unexpected_keys:
        logger.warning(
            f"{pretrained_path}: {len(info_load.unexpected_keys)} chiavi ignorate, "
            f"es. {info_load.unexpected_keys[:5]}"
        )

    if mae.norm_pix_loss:
        raise ValueError(
            f"{pretrained_path} e' stato allenato con norm_pix_loss=True: il "
            "decoder predice pixel normalizzati per patch, quindi decode() non "
            "torna in [-1, 1]. Serve un MAE con norm_pix_loss=False."
        )

    model = MAEFirstStage(mae)
    model.eval()

    info = {
        "in_channels": model.in_channels,
        "latent_channels": model.latent_channels,
        "down_ratio": model.down_ratio,
        "pretrained_path": pretrained_path,
        "dataset": meta.get("dataset"),
        "scale_factor": meta.get("scale_factor"),
        "shift_factor": meta.get("shift_factor"),
        "latent_stats": meta.get("latent_stats"),
    }
    logger.info(
        f"First stage MAE caricato da {pretrained_path} | "
        f"in_channels={info['in_channels']} | "
        f"latent_channels={info['latent_channels']} | "
        f"down_ratio={info['down_ratio']} (patch_size) | "
        f"griglia {mae.grid_size}x{mae.grid_size}"
    )
    return model, info
