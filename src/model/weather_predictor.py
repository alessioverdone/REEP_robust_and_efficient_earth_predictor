"""
Predicted weather for the DiT (data.params.meso_source=predicted).

The same scheme as the Condition Predictor of condition_utils.py: a frozen
predictor works on the batch, on the fly, and replaces the weather of the
n_predict target frames of meso_condition_image with its forecast made from the
context; the n_context context frames stay the observed ones. Nothing is saved.

    meso_mode=frame  the Mamba Condition Predictor (condition.outputs_dir): the
                     context frames of meso_condition_image (n_context, C) ->
                     the (n_predict, C) series of the central cells
    meso_mode=map    the map predictor (spatial_condition.target=map): the
                     weather maps of the context days (batch[MESO_CONTEXT_DAYS_KEY],
                     given by the dataloader) -> the (n_predict, grid, grid, C) maps

The predictor and the DiT normalize the weather with their own min / max: the
forecast is brought back to the units of the cubes and normalized as the DiT
reads it (clipped to [-1, 1] like the observations).

The predictor runs inside the conditioner (GeneralConditioner.batch_transform),
which every training, validation and evaluation step goes through. It is not a
submodule of the conditioner, so it never ends up in the DiT checkpoints.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from src.config import TrainCfg, project_path
from src.dataset.dataset_info import dataset_identity, load_dataset_info
from src.model.condition_utils import completed_runs, default_device, load_condition_checkpoint
from src.model.spatial_forecaster import build_spatial_forecaster

logger = logging.getLogger(__name__)

WEATHER_SOURCES = ("oracle", "predicted")
MESO_KEY = "meso_condition_image"
MESO_CONTEXT_DAYS_KEY = "meso_context_days"
PREDICTED_FLAG = "meso_predicted"     # set in the batch once the forecast is in
PREDICTED_MODES = ("frame", "map")


def needs_context_days(meso_source: str,
                       meso_mode: str) -> bool:
    """True when the dataloader has to give the weather maps of the context days (map predictor)."""
    return meso_source == "predicted" and meso_mode == "map"


def _tensor(values) -> torch.Tensor:
    return torch.as_tensor(np.asarray(values,
                                      dtype=np.float32).reshape(-1))


def _normalize(x: torch.Tensor,
               lo: torch.Tensor,
               hi: torch.Tensor) -> torch.Tensor:
    """Units of the cubes -> [-1, 1] per variable (last axis), as minmax_pm1."""
    span = torch.clamp(hi - lo,
                       min=1e-8)
    return (2.0 * (x - lo) / span - 1.0).clamp(-1.0,
                                                1.0)


def _denormalize(x: torch.Tensor,
                 lo: torch.Tensor,
                 hi: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> units of the cubes per variable (last axis), as denormalize."""
    span = torch.clamp(hi - lo,
                       min=1e-8)
    return (x + 1.0) / 2.0 * span + lo


class _FrozenWeatherPredictor(nn.Module):
    """Common part: frozen model, min / max of the DiT, batch transform applied once."""

    def __init__(self,
                 model: nn.Module,
                 n_context: int,
                 n_predict: int,
                 dit_lo,
                 dit_hi,
                 source: str):
        super().__init__()
        self.model = model
        self.n_context = n_context
        self.n_predict = n_predict
        self.source = source
        self.register_buffer("dit_lo",
                             _tensor(dit_lo),
                             persistent=False)
        self.register_buffer("dit_hi",
                             _tensor(dit_hi),
                             persistent=False)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    def train(self,
              mode: bool = True):
        # always frozen: dropout stays off
        return super().train(False)

    def forecast(self,
                 batch: dict) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def forward(self,
                batch: dict) -> dict:
        """
        The batch with the weather of the target frames forecast, in place (the
        same dict is used for the conditioning and the unconditioning, and by more
        sampling passes: the forecast is made once).
        """
        if batch.get(PREDICTED_FLAG):
            return batch
        meso = batch[MESO_KEY]
        if meso.shape[1] != self.n_context + self.n_predict:
            raise ValueError(f"{MESO_KEY} has {meso.shape[1]} frames, the weather predictor "
                             f"forecasts {self.n_context} -> {self.n_predict}")
        forecast = self.forecast(batch).to(meso.dtype)
        batch[MESO_KEY] = torch.cat([meso[:, :self.n_context], forecast],
                                    dim=1)
        batch[PREDICTED_FLAG] = True
        return batch


class SeriesWeatherPredictor(_FrozenWeatherPredictor):
    """meso_mode=frame: the Mamba Condition Predictor on the context frames of the batch."""

    def __init__(self,
                 model: nn.Module,
                 n_context: int,
                 n_predict: int,
                 dit_lo,
                 dit_hi,
                 series_lo,
                 series_hi,
                 source: str):
        super().__init__(model,
                         n_context,
                         n_predict,
                         dit_lo,
                         dit_hi,
                         source)
        self.register_buffer("series_lo",
                             _tensor(series_lo),
                             persistent=False)
        self.register_buffer("series_hi",
                             _tensor(series_hi),
                             persistent=False)

    def forecast(self,
                 batch: dict) -> torch.Tensor:
        context = batch[MESO_KEY][:, :self.n_context].float()           # (B, n_context, C), DiT scale
        units = _denormalize(context,
                             self.dit_lo,
                             self.dit_hi)
        forecast = self.model(_normalize(units,
                                         self.series_lo,
                                         self.series_hi)).float()       # (B, n_predict, C), series scale
        return _normalize(_denormalize(forecast,
                                       self.series_lo,
                                       self.series_hi),
                          self.dit_lo,
                          self.dit_hi)


class MapWeatherPredictor(_FrozenWeatherPredictor):
    """meso_mode=map: the map predictor on the weather maps of the context days."""

    def __init__(self,
                 model: nn.Module,
                 n_context: int,
                 n_predict: int,
                 n_days: int,
                 grid_size: int,
                 dit_lo,
                 dit_hi,
                 raw_lo,
                 raw_hi,
                 source: str):
        super().__init__(model,
                         n_context,
                         n_predict,
                         dit_lo,
                         dit_hi,
                         source)
        self.n_days = n_days
        self.grid_size = grid_size
        self.register_buffer("raw_lo",
                             _tensor(raw_lo),
                             persistent=False)
        self.register_buffer("raw_hi",
                             _tensor(raw_hi),
                             persistent=False)

    def forecast(self,
                 batch: dict) -> torch.Tensor:
        if MESO_CONTEXT_DAYS_KEY not in batch:
            raise KeyError(f"the map predictor needs batch[{MESO_CONTEXT_DAYS_KEY!r}]: the dataset "
                           f"gives it with meso_context_days=True")
        days = batch[MESO_CONTEXT_DAYS_KEY].float()                      # (B, n_days, G, G, C), units
        if tuple(days.shape[1:4]) != (self.n_days, self.grid_size, self.grid_size):
            raise ValueError(f"{MESO_CONTEXT_DAYS_KEY} of shape {tuple(days.shape)}, the map predictor "
                             f"reads {self.n_days} days of {self.grid_size}x{self.grid_size} cells")
        grid = torch.nan_to_num(_normalize(days,
                                           self.raw_lo,
                                           self.raw_hi),
                                nan=0.0)
        forecast = self.model(grid).float()                              # (B, n_predict, G, G, C), raw scale
        maps = _normalize(_denormalize(forecast,
                                       self.raw_lo,
                                       self.raw_hi),
                          self.dit_lo,
                          self.dit_hi)
        return maps.reshape(maps.shape[0],
                            self.n_predict,
                            -1)                                         # (B, n_predict, G * G * C)


# ================================ LOADING ================================

def _checkpoint_path(value: str) -> Path:
    """A run folder (its checkpoints/best.pt) or a .pt file."""
    path = Path(project_path(value))
    if path.is_dir():
        path = path / "checkpoints" / "best.pt"
    if not path.is_file():
        raise SystemExit(f"weather predictor {value!r}: {path} not found")
    return path


def _series_mismatches(series: dict,
                       arch: dict,
                       data) -> list:
    """What makes a Mamba checkpoint unfit for the weather the DiT reads (data.params)."""
    problems = []
    if arch.get("n_context") != data.T - data.noise_image_num or arch.get("n_predict") != data.noise_image_num:
        problems.append(f"forecasts {arch.get('n_context')} -> {arch.get('n_predict')} frames, the DiT uses "
                        f"{data.T - data.noise_image_num} -> {data.noise_image_num}")
    for key, dit_key in (("meso_agg", "meso_agg"),
                         ("steps_per_frame", "meso_steps_per_frame"),
                         ("center_crop", "meso_center_crop"),
                         ("missing_value", "meso_missing_value")):
        if series.get(key) != data[dit_key]:
            problems.append(f"weather with {key}={series.get(key)!r}, the DiT reads data.params.{dit_key}="
                            f"{data[dit_key]!r}")
    return problems


def _map_mismatches(ckpt: dict,
                    data) -> list:
    """What makes a map predictor checkpoint unfit for the weather the DiT reads (data.params)."""
    arch = ckpt.get("arch",
                    {})
    contract = ckpt.get("data",
                        {})
    target = contract.get("target",
                          {})
    raw = contract.get("input",
                       {}).get("parameters",
                               {})
    problems = []
    if arch.get("target") != "map":
        problems.append(f"target={arch.get('target', 'series')!r}, not a map predictor "
                        f"(spatial_condition.target=map)")
        return problems
    if target.get("n_context") != data.T - data.noise_image_num or target.get("n_predict") != data.noise_image_num:
        problems.append(f"forecasts {target.get('n_context')} -> {target.get('n_predict')} frames, the DiT uses "
                        f"{data.T - data.noise_image_num} -> {data.noise_image_num}")
    checks = (("meso_agg", target.get("meso_agg"), data.meso_agg),
              ("grid_size", arch.get("grid_size"), data.meso_grid_size),
              ("grid_mode", raw.get("grid_mode"), "pool"),
              ("steps_per_frame", raw.get("steps_per_frame"), data.meso_steps_per_frame),
              ("missing_value", raw.get("missing_value"), data.meso_missing_value))
    for key, found, wanted in checks:
        if found != wanted:
            problems.append(f"weather with {key}={found!r}, the DiT needs {wanted!r}")
    return problems


def _same_dataset(ckpt_dataset: Optional[dict],
                  current: dict) -> Optional[str]:
    found = (ckpt_dataset or {}).get("id")
    if found != current["id"]:
        return (f"trained on dataset {(ckpt_dataset or {}).get('name')} (id {found}), "
                f"the DiT uses {current['name']} (id {current['id']})")
    return None


def resolve_weather_predictor(cfg: TrainCfg) -> Path:
    """
    The checkpoint of data.params.meso_predictor: a run folder or a .pt file, or
    'latest' = the best.pt of the newest completed run that fits the DiT
    (same dataset and weather): a Mamba run (condition.outputs_dir) for
    meso_mode=frame, a map predictor run (spatial_condition.outputs_dir) for
    meso_mode=map.
    """
    data = cfg.data.params
    if data.meso_predictor != "latest":
        return _checkpoint_path(data.meso_predictor)
    current = dataset_identity(load_dataset_info(data.dataset_json))
    outputs_dir = cfg.condition.outputs_dir if data.meso_mode == "frame" else cfg.spatial_condition.outputs_dir
    newest_mismatch = None
    for run_dir, info in completed_runs(outputs_dir):
        best = run_dir / "checkpoints" / "best.pt"
        if not best.is_file():
            continue
        ckpt = torch.load(best,
                          map_location="cpu",
                          weights_only=False)
        problems = []
        dataset_problem = _same_dataset(ckpt.get("dataset"),
                                        current)
        if dataset_problem:
            problems.append(dataset_problem)
        if data.meso_mode == "frame":
            problems += _series_mismatches(ckpt.get("series",
                                                    {}),
                                           ckpt.get("arch",
                                                    {}),
                                           data)
        else:
            problems += _map_mismatches(ckpt,
                                        data)
        if not problems:
            logger.info(f"weather predictor latest -> {best}")
            return best
        newest_mismatch = newest_mismatch or (run_dir.name, problems)
    hint = (f" The newest run, {newest_mismatch[0]}: {'; '.join(newest_mismatch[1])}."
            if newest_mismatch else "")
    raise SystemExit(f"meso_source=predicted: no completed run in {outputs_dir} fits the DiT "
                     f"(meso_mode={data.meso_mode}).{hint}")


def build_weather_predictor(cfg: TrainCfg,
                            dit_lo,
                            dit_hi,
                            device=None) -> _FrozenWeatherPredictor:
    """
    The frozen predictor of data.params.meso_predictor on `device`, after
    checking that it fits the weather the DiT reads (same dataset, frames,
    meso_agg, cells / grid, missing value). dit_lo / dit_hi: the min / max with
    which the DiT dataset normalizes meso_condition_image (its meso_lo / meso_hi).
    """
    data = cfg.data.params
    if data.meso_mode not in PREDICTED_MODES:
        raise SystemExit(f"meso_source=predicted needs meso_mode in {PREDICTED_MODES}, not {data.meso_mode!r}")
    device = default_device() if device is None else device
    path = resolve_weather_predictor(cfg)
    current = dataset_identity(load_dataset_info(data.dataset_json))
    n_context = data.T - data.noise_image_num
    if data.meso_mode == "frame":
        model, ckpt = load_condition_checkpoint(str(path),
                                                device)
        problems = [p for p in [_same_dataset(ckpt.get("dataset"),
                                              current)] if p]
        problems += _series_mismatches(ckpt["series"],
                                       ckpt["arch"],
                                       data)
        if problems:
            raise SystemExit(f"weather predictor {path} does not fit the DiT:\n  - " + "\n  - ".join(problems))
        predictor = SeriesWeatherPredictor(model,
                                           n_context,
                                           data.noise_image_num,
                                           dit_lo,
                                           dit_hi,
                                           ckpt["series"]["lo"],
                                           ckpt["series"]["hi"],
                                           source=str(path))
    else:
        ckpt = torch.load(path,
                          map_location="cpu",
                          weights_only=False)
        if "arch" not in ckpt or "model_state_dict" not in ckpt:
            raise SystemExit(f"{path} is not a spatial predictor checkpoint")
        problems = [p for p in [_same_dataset(ckpt.get("dataset"),
                                              current)] if p]
        problems += _map_mismatches(ckpt,
                                    data)
        if problems:
            raise SystemExit(f"weather predictor {path} does not fit the DiT:\n  - " + "\n  - ".join(problems))
        model = build_spatial_forecaster(ckpt["arch"])
        model.load_state_dict(ckpt["model_state_dict"])
        predictor = MapWeatherPredictor(model,
                                        n_context,
                                        data.noise_image_num,
                                        int(ckpt["data"]["input"]["n_days"]),
                                        int(ckpt["arch"]["grid_size"]),
                                        dit_lo,
                                        dit_hi,
                                        ckpt["data"]["input"]["lo"],
                                        ckpt["data"]["input"]["hi"],
                                        source=str(path))
    logger.info(f"Weather of the DiT: PREDICTED for the {data.noise_image_num} target frames by {path}")
    return predictor.to(device)


def attach_weather_predictor(conditioner: nn.Module,
                             predictor: Optional[nn.Module]) -> None:
    """
    Puts the predictor (None = observed weather) in front of the conditioner:
    GeneralConditioner applies batch_transform to every batch. Set without
    registering it as a submodule, so it stays out of state_dict and checkpoints.
    """
    target = getattr(conditioner,
                     "module",
                     conditioner)                       # unwrapped from DDP
    object.__setattr__(target,
                       "batch_transform",
                       predictor)
