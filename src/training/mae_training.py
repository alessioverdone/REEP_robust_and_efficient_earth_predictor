"""
The pieces of the autoencoder training (src/training/train_autoencoder.py) that only
the Masked Autoencoder needs: building the model from cfg.autoencoder, loading the
weights of a pretrain run, the optimizer and its schedule, the mask ratio of each epoch.

Recipe of the original MAE (facebookresearch/mae): AdamW with betas (0.9, 0.95), no
weight decay on biases, norms and the mask token, linear warmup + cosine learning rate
updated at every iteration, lr = blr * batch_size / 256 unless given.
"""

import contextlib
import logging
import math

import torch

from src.model.mae.first_stage import load_mae_state_dict, new_mae_first_stage
from src.utils.autoencoder_runs import checkpoint_path

logger = logging.getLogger(__name__)

# Hyperparameters of the MAE that must be the same between the weights of the pretrain run
# and the model of the finetune run: the ones that set the shape of the weights, and the
# ones that do not show up in a state_dict (num_heads, mlp_ratio) but would change the results.
_MODEL_KEYS = ("img_size", "patch_size", "in_chans", "embed_dim", "depth", "num_heads",
               "decoder_embed_dim", "decoder_depth", "decoder_num_heads", "mlp_ratio",
               "norm_pix_loss", "latent_channels")


def mae_model_params(cfg, n_channels: int) -> dict:
    """The hyperparameters of build_mae() described by cfg.autoencoder."""
    auto = cfg.autoencoder
    mae = auto.mae
    return {
        "img_size": auto.image_size,
        "patch_size": auto.down_ratio,
        "in_chans": n_channels,
        "embed_dim": mae.embed_dim,
        "depth": mae.depth,
        "num_heads": mae.num_heads,
        "decoder_embed_dim": mae.decoder_embed_dim,
        "decoder_depth": mae.decoder_depth,
        "decoder_num_heads": mae.decoder_num_heads,
        "mlp_ratio": mae.mlp_ratio,
        "latent_channels": auto.latent_channels,
        # the decoder must predict real pixels: with a per-patch normalized target decode()
        # would not return images in [-1, 1]
        "norm_pix_loss": False,
        "use_checkpoint": mae.use_checkpoint,
    }


def load_init_weights(model, init_from: str) -> str:
    """
    Loads into `model` (a MAEFirstStage) the WEIGHTS of a checkpoint file or of the
    best.pt of an autoencoder run folder: no optimizer, no epoch, a new run. Refuses a
    checkpoint of a different MAE. Returns the path read.
    """
    path = checkpoint_path(init_from)
    state, meta = load_mae_state_dict(path)

    ckpt_params = meta.get("mae_params")
    if isinstance(ckpt_params, dict):
        differences = {key: (model.mae.config[key], ckpt_params[key])
                       for key in _MODEL_KEYS
                       if key in ckpt_params and key in model.mae.config
                       and model.mae.config[key] != ckpt_params[key]}
        if differences:
            raise ValueError(
                f"autoencoder.mae.init_from={path} is a different MAE from the one of the "
                f"config: " + ", ".join(f"{k}: config={c} checkpoint={w}"
                                        for k, (c, w) in differences.items()))

    result = model.mae.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise RuntimeError(f"autoencoder.mae.init_from={path} does not match the MAE of the "
                           f"config: {len(result.missing_keys)} missing weights, e.g. "
                           f"{result.missing_keys[:5]}")
    if result.unexpected_keys:
        logger.warning(f"[autoencoder] {path}: {len(result.unexpected_keys)} keys ignored, "
                       f"e.g. {result.unexpected_keys[:5]}")
    logger.info(f"[autoencoder] initial weights from {path} (stage "
                f"{meta.get('stage') or 'unknown'}, epoch {meta.get('epoch')})")
    return path


def build_mae_autoencoder(cfg, n_channels: int, device):
    """The MAEFirstStage described by cfg.autoencoder (random weights, or those of init_from)."""
    model = new_mae_first_stage(mae_model_params(cfg, n_channels))
    if cfg.autoencoder.mae.init_from is not None:
        load_init_weights(model, cfg.autoencoder.mae.init_from)
    elif cfg.autoencoder.mae.stage == "finetune":
        logger.warning("[autoencoder] stage=finetune without autoencoder.mae.init_from: "
                       "starting from random weights (a ViT autoencoder with no pretraining)")
    return model.to(device)


# ---------------------------------------------------------------- optimization

def base_lr(cfg) -> float:
    """autoencoder.mae.lr, or the rule of the original MAE: blr * batch_size / 256."""
    mae = cfg.autoencoder.mae
    return mae.lr if mae.lr is not None else mae.blr * cfg.autoencoder.batch_size / 256


def param_groups_weight_decay(model, weight_decay: float) -> list:
    """No weight decay on biases, norms and the mask token: penalizing 1-D parameters only hurts."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith("mask_token"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [{"params": no_decay, "weight_decay": 0.0},
            {"params": decay, "weight_decay": weight_decay}]


def make_optimizer(cfg, model):
    return torch.optim.AdamW(param_groups_weight_decay(model, cfg.autoencoder.mae.weight_decay),
                             lr=base_lr(cfg),
                             betas=(0.9, 0.95))


def lr_at(cfg, epoch_f: float) -> float:
    """
    Learning rate at the fractional epoch `epoch_f`: linear warmup, then half a cosine down
    to min_lr over the rest of autoencoder.num_epochs. A pure function of the epoch, so a
    resumed run needs no scheduler state.
    """
    mae = cfg.autoencoder.mae
    lr = base_lr(cfg)
    if epoch_f < mae.warmup_epochs:
        return lr * epoch_f / max(mae.warmup_epochs, 1e-8)
    progress = (epoch_f - mae.warmup_epochs) / max(cfg.autoencoder.num_epochs - mae.warmup_epochs, 1e-8)
    progress = min(max(progress, 0.0), 1.0)
    return mae.min_lr + (lr - mae.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def epoch_objective(cfg, epoch: int) -> tuple:
    """
    (mask_ratio, loss_on_all_patches) of an epoch.

    pretrain: the MAE objective, a constant mask_ratio and the loss only on the hidden
    patches. finetune: the mask goes linearly from mask_ratio to 0 over mask_ramp_epochs
    and the loss covers every patch, because the diffusion model uses the autoencoder with
    no mask at all.
    """
    mae = cfg.autoencoder.mae
    if mae.stage == "pretrain":
        return mae.mask_ratio, False
    if mae.mask_ramp_epochs <= 0:
        return 0.0, True
    t = min(epoch / mae.mask_ramp_epochs, 1.0)
    return mae.mask_ratio * (1.0 - t), True


# ------------------------------------------------------------------- precision

def autocast_context(device, amp: str):
    """Mixed precision of the forward pass. CUDA only: on CPU it is a no-op."""
    if amp == "no" or device.type != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def make_grad_scaler(device, amp: str):
    """Loss scaling is only needed with fp16."""
    return torch.amp.GradScaler("cuda", enabled=(amp == "fp16" and device.type == "cuda"))


def check_amp(device, amp: str) -> None:
    if amp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("autoencoder.mae.amp=bf16 is not supported by this GPU: use fp16 or no")
