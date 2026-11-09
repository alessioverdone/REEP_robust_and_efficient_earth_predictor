"""
The autoencoder runs on disk (registry/outputs/autoencoder/<timestamp>/) as the
diffusion model sees them: which one to load as first stage.

A run folder holds artifacts/config.json (the config the run was launched with, every
value resolved), artifacts/training_info.json (status, dataset, resolution) and
checkpoints/best.pt. Everything here only reads those files, with no torch, so
src/config.py can use it while it resolves the config.

Two questions are answered:

  - which run does `pretrained_path` / `project_name` / `latest` stand for
    (locate_run, find_by_project, find_latest);
  - what is the autoencoder of a run (autoencoder_signature): its type and the
    hyperparameters that set the shape of the weights. `latest` only takes a run whose
    signature is the one of the current config, so the diffusion model never picks up
    an autoencoder it cannot rebuild.
"""

import json
import os
from pathlib import Path
from typing import Mapping, Optional

# hyperparameters that, besides the type, define each autoencoder
VAE_KEYS = ("block_out_channels", "layers_per_block", "norm_num_groups")
MAE_KEYS = ("embed_dim", "depth", "num_heads", "decoder_embed_dim", "decoder_depth",
            "decoder_num_heads", "mlp_ratio")


def autoencoder_signature(auto: Mapping, n_channels: int) -> dict:
    """
    The type of the autoencoder described by an `autoencoder` section (a plain dict:
    cfg.autoencoder through OmegaConf.to_container, or the one saved by a run) and every
    hyperparameter that sets the shape of its weights and of its latent. A run saved before
    `type` and `down_ratio` existed is a VAE, whose down_ratio follows from its blocks.
    """
    kind = auto.get("type") or "vae"
    signature = {"type": kind,
                 "in_channels": int(n_channels),
                 "latent_channels": int(auto["latent_channels"])}
    if kind == "mae":
        mae = auto["mae"]
        signature["down_ratio"] = int(auto["down_ratio"])
        signature.update({key: mae[key] for key in MAE_KEYS})
    else:
        blocks = [int(b) for b in auto["block_out_channels"]]
        signature["down_ratio"] = 2 ** (len(blocks) - 1)
        signature["block_out_channels"] = blocks
        signature["layers_per_block"] = int(auto["layers_per_block"])
        signature["norm_num_groups"] = int(auto["norm_num_groups"])
    return signature


# ------------------------------------------------------------------ one run

def _read_json(path: Path) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def read_run(run_dir) -> Optional[dict]:
    """
    {"dir", "config", "info"} of an autoencoder run folder, or None when it is not one
    (no artifacts/config.json or no artifacts/training_info.json).
    """
    run_dir = Path(run_dir)
    config = _read_json(run_dir / "artifacts" / "config.json")
    info = _read_json(run_dir / "artifacts" / "training_info.json")
    if not isinstance(config, dict) or not isinstance(info, dict) or "autoencoder" not in config:
        return None
    return {"dir": run_dir, "config": config, "info": info}


def run_autoencoder(run: dict) -> dict:
    """The `autoencoder` section a run was launched with."""
    return run["config"]["autoencoder"]


def run_signature(run: dict) -> dict:
    return autoencoder_signature(run_autoencoder(run),
                                 run["config"]["data"]["params"]["n_channels"])


def run_stage(run: dict) -> Optional[str]:
    """pretrain / finetune for a MAE, None for a VAE (which has no stages)."""
    auto = run_autoencoder(run)
    if (auto.get("type") or "vae") != "mae":
        return None
    return auto["mae"]["stage"]


def run_project_name(run: dict) -> str:
    return (run["info"].get("run") or {}).get("project_name") or \
        (run["config"].get("run") or {}).get("project_name") or ""


def run_checkpoint(run: dict) -> Path:
    return Path(run["dir"]) / "checkpoints" / "best.pt"


def unusable_reason(run: dict) -> Optional[str]:
    """Why a run cannot be a first stage, None when it can."""
    status = (run["info"].get("run") or {}).get("status")
    if status != "completed":
        return f"status {status!r}, not completed"
    if run_stage(run) == "pretrain":
        return ("MAE pretrain only: the result of the finetune stage (init_from the pretrain) "
                "is the first stage")
    if not run_checkpoint(run).is_file():
        return "no checkpoints/best.pt"
    return None


# ------------------------------------------------------------------- lookup

def locate_run(path) -> Optional[Path]:
    """
    The run folder `path` stands for: the folder itself, or a file under its
    checkpoints/. None when `path` is neither (e.g. a checkpoint promoted by hand to
    registry/checkpoints/, which has no config next to it).
    """
    path = Path(path)
    if path.is_dir():
        candidates = [path]
    elif path.is_file():
        candidates = [path.parent.parent]
    else:
        return None
    for candidate in candidates:
        if read_run(candidate) is not None:
            return candidate
    return None


def checkpoint_path(path) -> str:
    """
    The checkpoint file behind a path: the file itself, or the best.pt of a run folder.
    """
    path = Path(path)
    if path.is_dir():
        return str(path / "checkpoints" / "best.pt")
    return str(path)


def list_runs(outputs_dir) -> list:
    """The runs of an outputs directory, the newest first (the folder name is its start time)."""
    outputs_dir = Path(outputs_dir)
    if not outputs_dir.is_dir():
        return []
    runs = []
    for name in sorted(os.listdir(outputs_dir), reverse=True):
        run = read_run(outputs_dir / name)
        if run is not None:
            runs.append(run)
    return runs


def find_by_project(outputs_dir, project_name: str):
    """
    The most recent usable run launched with run.project_name == `project_name`.
    Returns (run or None, [(run folder, why it was skipped)]).
    """
    skipped = []
    for run in list_runs(outputs_dir):
        if run_project_name(run) != project_name:
            continue
        reason = unusable_reason(run)
        if reason is None:
            return run, skipped
        skipped.append((run["dir"].name, reason))
    return None, skipped


def find_latest(outputs_dir, signature: dict, dataset_id: str, resolution: int):
    """
    The most recent usable run whose autoencoder is `signature`, trained on the dataset
    `dataset_id` at `resolution` x `resolution`. Returns (run or None, [(run folder,
    why it was skipped)]).
    """
    skipped = []
    for run in list_runs(outputs_dir):
        reason = unusable_reason(run)
        if reason is None:
            dataset = run["info"].get("dataset") or {}
            trained_on = (dataset.get("identity") or {}).get("id")
            trained_at = list(dataset.get("training_resolution") or [])
            theirs = run_signature(run)
            if trained_on != dataset_id:
                reason = f"trained on dataset id {trained_on}, not {dataset_id}"
            elif trained_at != [resolution, resolution]:
                reason = f"trained at {trained_at}, not {resolution}x{resolution}"
            elif theirs["type"] != signature["type"]:
                reason = f"autoencoder type {theirs['type']}, not {signature['type']}"
            elif theirs != signature:
                different = sorted(k for k in set(theirs) | set(signature)
                                   if theirs.get(k) != signature.get(k))
                reason = "different autoencoder: " + ", ".join(
                    f"{k}={theirs.get(k)} (config: {signature.get(k)})" for k in different)
        if reason is None:
            return run, skipped
        skipped.append((run["dir"].name, reason))
    return None, skipped


def describe_skipped(skipped) -> str:
    """The skipped runs of a failed lookup, one per line, for the error message."""
    if not skipped:
        return "  (no autoencoder run found)"
    return "\n".join(f"  - {name}: {reason}" for name, reason in skipped)
