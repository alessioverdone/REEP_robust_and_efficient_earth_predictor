"""
MAE (Masked Autoencoder) - first stage al posto dell'AutoencoderKL

- models_mae.py   : il modello, derivato da facebookresearch/mae
- pos_embed.py    : positional embedding 2D sin-cos
- first_stage.py  : wrapper con l'API di diffusers, usato dal training dell'autoencoder
                    (src/training/train_autoencoder.py) e dalla diffusione

Gli import del modello sono lazy: importare il pacchetto non deve tirarsi
dietro torch/timm se serve solo leggere questa docstring.
"""

__all__ = ["build_mae", "MaskedAutoencoderViT", "MAEFirstStage", "build_mae_first_stage",
           "new_mae_first_stage", "load_mae_state_dict"]


def __getattr__(name):
    if name in ("build_mae", "MaskedAutoencoderViT"):
        from . import models_mae

        return getattr(models_mae, name)
    if name in ("MAEFirstStage", "build_mae_first_stage", "new_mae_first_stage",
                "load_mae_state_dict"):
        from . import first_stage

        return getattr(first_stage, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
