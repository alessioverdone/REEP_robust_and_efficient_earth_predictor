"""
Cloud-free mask of the images of a preprocessed split, for the autoencoder loss
(autoencoder.loss_pixels=valid).

The autoencoder trains on the flat arrays written by preprocessing.py, (N, 4, 128, 128),
which keep only the four reflectance bands: the cloud probability stays in the original
.npz cubes. This module reads it from there, once, and stores it next to the images as a
uint8 array of shape (N, 1, 128, 128), 1 = cloud-free pixel, row by row aligned with the
images (the manifest says which cube and which time index each row comes from).

The rule is the one of the ENS (src/utils/ens_metrics.py, valid_mask): a pixel is valid if
its cloud probability is below ens.cloud_prob_threshold, ens.cloud_prob_scale being the
full scale of the channel (EarthNet gives it in percent). A non finite probability is not
valid. Nothing else counts: a pixel whose bands were NaN and were filled by the
preprocessing is valid if the cloud channel says so, exactly as in the ENS.

The mask depends on the threshold and the scale, which are in its name:
<split>_T<T>_valid_thr<threshold>_scale<scale>.npy. It is built the first time it is
needed and reused after that (ensure_valid_mask); the file is written under a temporary
name and renamed at the end, so an interrupted run never leaves a half-written mask that a
later run would take for a good one.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.format import open_memmap

from src.utils.ens_metrics import valid_mask

logger = logging.getLogger(__name__)

# cubes per task of the worker pool
CHUNK = 64

# a resized pixel averages several native ones and counts as valid only if all of them
# are (the rule of ens_metrics.cloud_mask_tensor); the area average of 0/1 values is 1.0
# exactly only then, the margin absorbs the floating point error
ALL_VALID = 0.999


def valid_mask_path(npy_path, threshold: float, prob_scale: float) -> Path:
    """Where the mask of the images in npy_path lives."""
    path = Path(npy_path)
    return path.with_name(f"{path.stem}_valid_thr{threshold:g}_scale{prob_scale:g}.npy")


def manifest_cubes(manifest_path, npy_path) -> List[Dict]:
    """
    The cubes of npy_path, in the order of its rows: [{"path": .npz, "frames": [time index,
    ...]}, ...]. The rows of a cube are consecutive and `frames` are their time indices in
    highresdynamic (see S2FlatDataset.locate_rows).
    """
    manifest = json.loads(Path(manifest_path).read_text())
    target = Path(npy_path).name
    entry = next((v for v in manifest.values() if Path(v["path"]).name == target), None)
    if entry is None:
        raise KeyError(f"{target} is not in {manifest_path}, available: {sorted(manifest)}")
    return entry["cubes"]


def resize_valid(valid: torch.Tensor, size: int) -> torch.Tensor:
    """
    (B, 1, H, W) mask in {0, 1} -> (B, 1, size, size), at the resolution the images are
    trained at (autoencoder.resize_images): a pixel is valid only if every pixel it
    averages is. No-op at the native size.
    """
    if tuple(valid.shape[-2:]) == (size, size):
        return valid
    return (F.interpolate(valid, size=(size, size), mode="area") >= ALL_VALID).to(valid.dtype)


# ------------------------------------------------------------------ building

_WORKER: Dict = {}


def _init_worker(out_path: str, threshold: float, prob_scale: float) -> None:
    """Pool initializer: opens the output memmap once per worker."""
    _WORKER["out"] = np.load(out_path, mmap_mode="r+")
    _WORKER["threshold"] = threshold
    _WORKER["prob_scale"] = prob_scale


def _write_chunk(task: Tuple[int, Sequence[Tuple[str, Sequence[int]]]]) -> int:
    """Writes the masks of the cubes of the chunk from row `row0` on. Returns the rows written."""
    row0, items = task
    out = _WORKER["out"]
    row = row0
    for path, frames in items:
        with np.load(path) as z:
            hd = z["highresdynamic"][:, :, :, list(frames)]               # (H, W, C, k)
        valid = valid_mask(hd, _WORKER["threshold"], _WORKER["prob_scale"])   # (k, H, W) bool
        out[row:row + len(frames), 0] = valid
        row += len(frames)
    out.flush()
    return row - row0


def build_valid_mask(npy_path, manifest_path, out_path, threshold: float, prob_scale: float,
                     workers: int = 1) -> None:
    """
    Writes the mask of the images of npy_path to out_path (uint8, (N, 1, H, W)), reading the
    cloud channel of the cubes the manifest lists. Raises if the manifest and the array
    disagree on the number of rows: the mask would be shifted against the images.
    """
    shape = np.load(npy_path, mmap_mode="r").shape                        # (N, C, H, W)
    cubes = manifest_cubes(manifest_path, npy_path)
    n_rows = sum(len(c["frames"]) for c in cubes)
    if n_rows != shape[0]:
        raise ValueError(f"{manifest_path} lists {n_rows} rows for {Path(npy_path).name}, the "
                         f"array has {shape[0]}: the manifest does not belong to it")

    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".tmp")
    arr = open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(shape[0], 1, shape[2], shape[3]))
    del arr

    items = [(str(c["path"]), list(c["frames"])) for c in cubes if c["frames"]]
    tasks, row = [], 0
    for start in range(0, len(items), CHUNK):
        chunk = items[start:start + CHUNK]
        tasks.append((row, chunk))
        row += sum(len(frames) for _, frames in chunk)

    logger.info(f"[valid mask] {Path(npy_path).name}: {n_rows} images from {len(items)} cubes, "
                f"cloud probability < {threshold:g} (scale {prob_scale:g}) -> {out_path}")
    t0, done = time.time(), 0
    if workers > 1:
        with mp.Pool(processes=workers, initializer=_init_worker,
                     initargs=(str(tmp), threshold, prob_scale)) as pool:
            results = pool.imap_unordered(_write_chunk, tasks)
            done = _consume(results, len(tasks), t0)
    else:
        _init_worker(str(tmp), threshold, prob_scale)
        done = _consume(map(_write_chunk, tasks), len(tasks), t0)
        _WORKER.clear()
    if done != n_rows:
        raise RuntimeError(f"mask rows written ({done}) != rows of the images ({n_rows})")
    os.replace(tmp, out_path)


def _consume(results, n_tasks: int, t0: float) -> int:
    """Sums the rows the tasks wrote, logging the progress every 5%."""
    every = max(1, n_tasks // 20)
    total = 0
    for i, rows in enumerate(results, start=1):
        total += rows
        if i % every == 0 or i == n_tasks:
            elapsed = time.time() - t0
            logger.info(f"  [valid mask] {i}/{n_tasks} chunks | {elapsed / 60:.1f} min | "
                        f"ETA {elapsed / i * (n_tasks - i) / 60:.1f} min")
    return total


def ensure_valid_mask(npy_path, manifest_path, threshold: float, prob_scale: float,
                      workers: int = 1) -> Path:
    """
    The mask of the images of npy_path (path of the file), built if it is not there yet or
    does not match the images. Safe to call at every start: a good mask is only opened.
    """
    shape = np.load(npy_path, mmap_mode="r").shape
    expected = (shape[0], 1, shape[2], shape[3])
    path = valid_mask_path(npy_path, threshold, prob_scale)
    if path.is_file():
        try:
            found = np.load(path, mmap_mode="r").shape
        except (OSError, ValueError):
            found = None
        if found == expected:
            return path
        logger.warning(f"[valid mask] {path} has shape {found}, expected {expected}: rebuilding it")
    build_valid_mask(npy_path, manifest_path, path, threshold, prob_scale, workers)
    return path
