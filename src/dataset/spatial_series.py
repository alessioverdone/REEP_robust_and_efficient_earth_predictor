"""
Data of the Spatial Condition Predictor (pre-test, src/scripts/run_spatial_condition_train.py).

    input   the raw weather grid (python src/dataset/meso_series.py --no-mean),
            first n_context * steps_per_frame days: (days, grid, grid, C), every
            variable normalized to [-1, 1] with the min / max of the raw train series
    target  the frame series of the n_predict target frames (condition_<meso_agg>/,
            the target of the Mamba Condition Predictor): (n_predict, C),
            normalized with the min / max of the frame train series

So the forecast and its metrics are directly comparable with those of the
Mamba Condition Predictor. A cube is used when both extractions kept it. The
frame series are extracted on the spot when missing (ensure_series); the raw
ones are not, they can be large: extract them first.

With spatial_condition.target=map the target is instead the weather MAP of the
target frames, the weather the DiT reads with data.params.meso_mode=map:
    target  (n_predict, grid, grid, C), every frame reduced from its days of the
            raw series with condition.meso_agg (last = the DiT default), normalized
            with the min / max of the raw train series (the same as the input)
Only the raw series are needed. The metrics treat every cell of every cube as
one series (frames[split] in the "cell" layout, see to_cells), so the per-lead
and per-variable errors and the baselines (persistence, context mean of every
cell) are those of the whole map.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import TrainCfg
from src.dataset.dataset_info import dataset_identity, load_dataset_info
from src.dataset.meso_series import (ensure_series, load_split, load_stats, normalize, raw_series_dir,
                                     raw_series_parameters)

logger = logging.getLogger(__name__)


@dataclass
class SpatialData:
    loaders: dict           # split -> DataLoader of (grid, target), normalized; train shuffled
    eval_loaders: dict      # split -> the same, in order (evaluation)
    frames: dict            # split -> frame series (n_cubes, T, C), units of the cubes, same order
    cubes: dict             # split -> cube names, same order
    frame_lo: np.ndarray    # normalization of the target (frame train series)
    frame_hi: np.ndarray
    raw_lo: np.ndarray      # normalization of the input (raw train series)
    raw_hi: np.ndarray
    n_days: int             # context days read by the model
    grid_size: int
    frame_info: dict        # series.json of the frame series (None with target=map)
    raw_info: dict          # series.json of the raw series
    target: str = "series"  # spatial_condition.target: series (2x2 frame series) | map


def ensure_raw_series(cfg: TrainCfg) -> dict:
    """series.json of the raw series, checked against the config and the dataset."""
    out_dir = raw_series_dir(cfg)
    path = out_dir / "series.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found: extract the raw series first, e.g.\n"
                         f"  python src/dataset/meso_series.py --no-mean "
                         f"--set condition.raw_grid_size={cfg.condition.raw_grid_size} "
                         f"condition.raw_grid_mode={cfg.condition.raw_grid_mode}")
    info = json.loads(path.read_text())
    current = dataset_identity(load_dataset_info(cfg.data.params.dataset_json))
    problems = []
    if info["parameters"] != raw_series_parameters(cfg):
        problems.append(f"parameters {info['parameters']} instead of {raw_series_parameters(cfg)}")
    if info["dataset"]["id"] != current["id"]:
        problems.append(f"dataset id {info['dataset']['id']} instead of {current['id']}")
    if problems:
        raise SystemExit(f"{path}: extracted with other {'; '.join(problems)}.\n"
                         f"Extract them again: python src/dataset/meso_series.py --no-mean --overwrite")
    return info


def load_raw_stats(cfg: TrainCfg) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) of every variable over the raw train series, from stats.json."""
    stats = json.loads((raw_series_dir(cfg) / "stats.json").read_text())
    return (np.asarray(stats["lo"], dtype=np.float32),
            np.asarray(stats["hi"], dtype=np.float32))


def align_cubes(frame_names: list,
                raw_names: list) -> tuple[np.ndarray, np.ndarray]:
    """(rows of the frame series, rows of the raw series) of the cubes both hold, in the frame order."""
    raw_row = {name: row for row, name in enumerate(raw_names)}
    frame_rows = [i for i, name in enumerate(frame_names) if name in raw_row]
    raw_rows = [raw_row[frame_names[i]] for i in frame_rows]
    return (np.asarray(frame_rows, dtype=np.int64),
            np.asarray(raw_rows, dtype=np.int64))


class SpatialSeriesDataset(Dataset):
    """
    (grid, target) of every cube:
        grid    (n_days, G, G, C) float32, the first n_days of the raw series, normalized
        target  (n_predict, C) float32, already normalized
    The raw .npy is memory-mapped, opened lazily in every DataLoader worker.
    """

    def __init__(self,
                 raw_path: Path,
                 raw_rows: np.ndarray,
                 n_days: int,
                 raw_lo: np.ndarray,
                 raw_hi: np.ndarray,
                 target: np.ndarray):
        if len(raw_rows) != len(target):
            raise ValueError(f"{len(raw_rows)} raw rows for {len(target)} targets")
        self.raw_path = str(raw_path)
        self.raw_rows = raw_rows
        self.n_days = n_days
        self.raw_lo = raw_lo
        self.raw_hi = raw_hi
        self.target = torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32))
        self.raw = None

    def __len__(self):
        return len(self.raw_rows)

    def __getitem__(self,
                    idx: int):
        if self.raw is None:
            self.raw = np.load(self.raw_path,
                               mmap_mode="r")
        grid = normalize(self.raw[self.raw_rows[idx], :self.n_days],
                         self.raw_lo,
                         self.raw_hi)
        return torch.from_numpy(grid), self.target[idx]


def aggregate_days(days: np.ndarray,
                   n_frames: int,
                   steps_per_frame: int,
                   agg: str) -> np.ndarray:
    """
    (n, n_frames * steps_per_frame, ...) one value per day -> (n, n_frames, ...),
    the days of every frame reduced with agg as aggregate_meso does (last = day
    steps_per_frame * i + steps_per_frame - 1, the day of the Sentinel-2 image).
    """
    x = np.asarray(days, dtype=np.float32)
    x = x[:, :n_frames * steps_per_frame].reshape(x.shape[0],
                                                  n_frames,
                                                  steps_per_frame,
                                                  *x.shape[2:])
    if agg == "last":
        return np.ascontiguousarray(x[:, :, -1])
    if agg == "first":
        return np.ascontiguousarray(x[:, :, 0])
    if agg == "mean":
        return x.mean(axis=2)
    if agg == "sum":
        return x.sum(axis=2)
    raise ValueError(f"meso_agg={agg!r} unknown, values: last, first, mean, sum")


def to_cells(maps: np.ndarray) -> np.ndarray:
    """(n, T, G, G, C) maps -> (n * G * G, T, C): every cell of every cube as one series, cube-major."""
    n, frames, height, width, channels = maps.shape
    return np.ascontiguousarray(maps.transpose(0, 2, 3, 1, 4)).reshape(n * height * width,
                                                                        frames,
                                                                        channels)


def load_spatial_data(cfg: TrainCfg) -> SpatialData:
    """The aligned train / val data of the Spatial Condition Predictor, with their DataLoaders."""
    if cfg.spatial_condition.target == "map":
        return load_spatial_map_data(cfg)
    cond, spatial = cfg.condition, cfg.spatial_condition
    frame_info = ensure_series(cfg)
    raw_info = ensure_raw_series(cfg)
    frame_lo, frame_hi = load_stats(cfg)
    raw_lo, raw_hi = load_raw_stats(cfg)
    n_days = cond.n_context * cond.steps_per_frame
    out_dir = raw_series_dir(cfg)
    pin = torch.cuda.is_available()

    loaders, eval_loaders, frames, cubes = {}, {}, {}, {}
    for split in ("train", "val"):
        series, frame_names = load_split(cfg,
                                         split)
        raw_names = (out_dir / f"{split}_cubes.txt").read_text().splitlines()
        frame_rows, raw_rows = align_cubes(frame_names,
                                           raw_names)
        if len(frame_rows) == 0:
            raise SystemExit(f"[spatial] no cube of the {split} split is in both the frame and the raw series")
        dropped = len(frame_names) - len(frame_rows), len(raw_names) - len(raw_rows)
        if any(dropped):
            logger.info(f"[spatial] {split}: {dropped[0]} frame-series cubes and {dropped[1]} raw-series "
                        f"cubes left out (missing from the other extraction)")
        frames[split] = series[frame_rows]
        cubes[split] = [frame_names[i] for i in frame_rows]
        target = normalize(frames[split][:, cond.n_context:cond.n_context + cond.n_predict],
                           frame_lo,
                           frame_hi)
        dataset = SpatialSeriesDataset(out_dir / f"{split}.npy",
                                       raw_rows,
                                       n_days,
                                       raw_lo,
                                       raw_hi,
                                       target)
        train = split == "train"
        options = dict(batch_size=spatial.batch_size,
                       num_workers=spatial.num_workers,
                       pin_memory=pin,
                       persistent_workers=spatial.num_workers > 0)
        loaders[split] = DataLoader(dataset,
                                    shuffle=train,
                                    drop_last=train and len(dataset) > spatial.batch_size,
                                    **options)
        eval_loaders[split] = DataLoader(dataset,
                                         shuffle=False,
                                         **options)

    grid_size = int(raw_info["parameters"]["grid_size"])
    logger.info(f"[spatial] input {n_days} days x {grid_size}x{grid_size} cells x {cond.n_channels} "
                f"variables ({raw_series_dir(cfg).name}), target {cond.n_predict} frames "
                f"(meso_agg={cond.meso_agg}) | train {len(cubes['train'])} cubes, val {len(cubes['val'])} cubes")
    return SpatialData(loaders=loaders,
                       eval_loaders=eval_loaders,
                       frames=frames,
                       cubes=cubes,
                       frame_lo=frame_lo,
                       frame_hi=frame_hi,
                       raw_lo=raw_lo,
                       raw_hi=raw_hi,
                       n_days=n_days,
                       grid_size=grid_size,
                       frame_info=frame_info,
                       raw_info=raw_info)


def load_spatial_map_data(cfg: TrainCfg) -> SpatialData:
    """
    The train / val data of the map target (spatial_condition.target=map): input
    and target both from the raw series, so every cube of the raw extraction is
    used. frames[split] holds the map of all the T frames in the cell layout
    (to_cells), in the units of the cubes; frame_lo / frame_hi are the raw ones.
    """
    cond, spatial = cfg.condition, cfg.spatial_condition
    raw_info = ensure_raw_series(cfg)
    raw_lo, raw_hi = load_raw_stats(cfg)
    n_days = cond.n_context * cond.steps_per_frame
    out_dir = raw_series_dir(cfg)
    pin = torch.cuda.is_available()
    grid_size = int(raw_info["parameters"]["grid_size"])

    loaders, eval_loaders, frames, cubes = {}, {}, {}, {}
    for split in ("train", "val"):
        raw = np.load(out_dir / f"{split}.npy",
                      mmap_mode="r")
        names = (out_dir / f"{split}_cubes.txt").read_text().splitlines()
        if len(names) == 0:
            raise SystemExit(f"[spatial] no cube in the {split} raw series")
        maps = aggregate_days(raw,
                              cond.T,
                              cond.steps_per_frame,
                              cond.meso_agg)                     # (n, T, G, G, C)
        frames[split] = to_cells(maps)
        cubes[split] = names
        target = normalize(maps[:, cond.n_context:cond.n_context + cond.n_predict],
                           raw_lo,
                           raw_hi)
        dataset = SpatialSeriesDataset(out_dir / f"{split}.npy",
                                       np.arange(len(names), dtype=np.int64),
                                       n_days,
                                       raw_lo,
                                       raw_hi,
                                       target)
        train = split == "train"
        options = dict(batch_size=spatial.batch_size,
                       num_workers=spatial.num_workers,
                       pin_memory=pin,
                       persistent_workers=spatial.num_workers > 0)
        loaders[split] = DataLoader(dataset,
                                    shuffle=train,
                                    drop_last=train and len(dataset) > spatial.batch_size,
                                    **options)
        eval_loaders[split] = DataLoader(dataset,
                                         shuffle=False,
                                         **options)

    logger.info(f"[spatial] input {n_days} days x {grid_size}x{grid_size} cells x {cond.n_channels} "
                f"variables ({out_dir.name}), target the MAP of {cond.n_predict} frames "
                f"(meso_agg={cond.meso_agg}) | train {len(cubes['train'])} cubes, val {len(cubes['val'])} cubes")
    return SpatialData(loaders=loaders,
                       eval_loaders=eval_loaders,
                       frames=frames,
                       cubes=cubes,
                       frame_lo=raw_lo,
                       frame_hi=raw_hi,
                       raw_lo=raw_lo,
                       raw_hi=raw_hi,
                       n_days=n_days,
                       grid_size=grid_size,
                       frame_info=None,
                       raw_info=raw_info,
                       target="map")
