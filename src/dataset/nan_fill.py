"""
Missing values (NaN) of the EarthNet cubes: the two ways to fill them, shared by
the preprocessing, the DiT dataloader (train and test splits) and the weather
series of the Condition Predictor, so that all of them see the same data.

preprocessing.nan_options (src/config.py) chooses the way:

    "spatial"   (default) the missing pixels of an image take the mean of the valid
                pixels in their 3x3 neighbourhood (fill_spatial). An image with no
                valid pixel at all cannot be repaired: the cube is dropped by the
                preprocessing.
    "temporal"  a missing value takes the mean of the same value at the adjacent
                instants (fill_temporal). Nothing is dropped for an empty image.

The temporal rule, for a value missing at instant t (a pixel of an image, or a
weather cell of a day):

    1. mean of the valid values at t-1 and t+1 (just one if it is at the edge of its
       segment, or the other one is missing too);
    2. none of them: the same with t-2 and t+2;
    3. none of them: spatial mean (images: the 3x3 neighbourhood, weather: see
       aggregate_meso in src/dataset/dataloader_s2_dif.py);
    4. still missing: 0 AFTER the normalization, i.e. mid-scale (the caller).

The neighbours are always the original values, never values filled by the same
pass, so the result does not depend on the order. The sequence is cut in two
segments, the context [0, boundary) and the target [boundary, T): an instant never
uses an instant of the other segment, so that the target never leaks into the
context (instant 9 of 10 context frames sees 8 but not 10, instant 10 sees 11 but
not 9).

preprocessing.not_valid_options does the same for the NOT VALID pixels, those with a
cloud probability above ens.cloud_prob_threshold (the ENS rule, src/utils/ens_metrics.py):

    None        (default) the cloudy pixels stay as they are in the images
    "spatial"   they are treated as missing and filled like nan_options="spatial"
    "temporal"  they are treated as missing and filled like nan_options="temporal"

It is independent of nan_options (fill_not_valid). The not valid pixels are filled first,
from valid neighbours only, then nan_options fills what was really missing. A not valid
pixel nobody can fill (a whole image of clouds, with no valid instant around it) keeps
its original value: no cube is dropped and nothing goes to 0 because of the clouds.
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np

SPATIAL = "spatial"
TEMPORAL = "temporal"
NAN_OPTIONS = (SPATIAL, TEMPORAL)

# farthest instant used by fill_temporal (steps 1 and 2 above)
MAX_DISTANCE = 2


def check_nan_options(nan_options: str) -> str:
    if nan_options not in NAN_OPTIONS:
        raise ValueError(f"nan_options={nan_options!r} not allowed, values: {NAN_OPTIONS}")
    return nan_options


def nan_suffix(nan_options: str) -> str:
    """Suffix of the preprocessed folder: nothing for the default (spatial), "_nant" for temporal."""
    return "" if nan_options == SPATIAL else "_nant"


# None = the not valid (cloudy) pixels are left as they are
NOT_VALID_OPTIONS = (None, SPATIAL, TEMPORAL)


def check_not_valid_options(not_valid_options: Optional[str]) -> Optional[str]:
    """
    preprocessing.not_valid_options as None or one of SPATIAL / TEMPORAL. The yaml `null`
    is None; the strings "None" / "null" / "" (a hand-written `None`, a --set override)
    are read as None too.
    """
    if isinstance(not_valid_options, str) and not_valid_options.strip().lower() in ("", "none", "null"):
        return None
    if not_valid_options not in NOT_VALID_OPTIONS:
        raise ValueError(f"not_valid_options={not_valid_options!r} not allowed, "
                         f"values: {NOT_VALID_OPTIONS}")
    return not_valid_options


def not_valid_suffix(not_valid_options: Optional[str]) -> str:
    """Suffix of the preprocessed folder: nothing for None, "_nvs" (spatial) or "_nvt" (temporal)."""
    option = check_not_valid_options(not_valid_options)
    return "" if option is None else {SPATIAL: "_nvs", TEMPORAL: "_nvt"}[option]


# ---------------------------------------------------------------------------
# Spatial
# ---------------------------------------------------------------------------
def _box_sum3(a: np.ndarray) -> np.ndarray:
    """Somma sull'intorno 3x3 (centro incluso) di uno stack (K, H, W)."""
    _, h, w = a.shape
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros_like(a)
    for dy in range(3):
        for dx in range(3):
            out += p[:, dy : dy + h, dx : dx + w]
    return out


def fill_spatial(x: np.ndarray, max_iter: int = 256) -> int:
    """
    Riempie in place i valori non finiti di x (T, B, H, W): ogni pixel mancante
    prende la media dei pixel validi nel suo intorno 3x3, iterando finche' le
    chiazze non si chiudono. Ritorna il numero di valori rimasti non riempibili
    (slice interamente mancanti), che il chiamante azzera.
    """
    k = x.reshape(-1, x.shape[2], x.shape[3])  # vista (T*B, H, W)
    bad = ~np.isfinite(k)
    idx = np.where(bad.reshape(k.shape[0], -1).any(axis=1))[0]
    if idx.size == 0:
        return 0

    sub = np.array(k[idx], dtype=np.float32)
    m = ~np.isfinite(sub)

    vals = np.where(m, 0.0, sub).astype(np.float32)
    valid = (~m).astype(np.float32)

    for _ in range(max_iter):
        if not m.any():
            break
        s = _box_sum3(vals)
        n = _box_sum3(valid)
        fillable = m & (n > 0)
        if not fillable.any():
            break  # nessun vicino valido: slice interamente mancante
        vals[fillable] = s[fillable] / n[fillable]
        valid[fillable] = 1.0
        m &= ~fillable

    unfixable = int(m.sum())
    vals[m] = np.nan  # buchi non chiusi: li azzera il chiamante
    k[idx] = vals
    return unfixable


# ---------------------------------------------------------------------------
# Temporal
# ---------------------------------------------------------------------------
def _neighbour_sum(orig: np.ndarray, distance: int, segment: np.ndarray):
    """
    (sum, count) of the valid values of orig at t-distance and t+distance, for every
    t, only when they are inside the sequence and in the same segment as t.
    orig has the time on axis 0.
    """
    n = orig.shape[0]
    total = np.zeros(orig.shape, dtype=np.float32)
    count = np.zeros(orig.shape, dtype=np.int8)
    t = np.arange(n)
    trailing = (1,) * (orig.ndim - 1)
    for sign in (-1, 1):
        src = t + sign * distance
        inside = (src >= 0) & (src < n)
        src = np.clip(src, 0, n - 1)
        inside &= segment[src] == segment
        values = orig[src]
        ok = inside.reshape((n,) + trailing) & np.isfinite(values)
        total += np.where(ok, values, 0.0)
        count += ok
    return total, count


def fill_temporal(x: np.ndarray, boundary: Optional[int], axis: int = 0,
                  max_distance: int = MAX_DISTANCE) -> Dict[str, int]:
    """
    Fills in place the non-finite values of x (float32) with the mean of the
    valid values at the adjacent instants (steps 1 and 2 of the module docstring).
    `axis` is the time axis; `boundary` the first instant of the target
    segment (None or outside (0, T): a single segment).

    Returns {"missing": values missing at the start, "distance_1": filled with
    the instants at distance 1, "distance_2": ..., "left": still missing}.
    """
    xm = np.moveaxis(x, axis, 0)        # a view: writing to it writes to x
    n = xm.shape[0]
    missing = ~np.isfinite(xm)
    stats = {"missing": int(missing.sum())}
    stats.update({f"distance_{d}": 0 for d in range(1, max_distance + 1)})
    stats["left"] = stats["missing"]
    if not stats["missing"]:
        return stats

    segment = np.zeros(n, dtype=np.int8)
    if boundary is not None and 0 < boundary < n:
        segment[int(boundary):] = 1

    orig = xm.copy()                    # the neighbours are always the original values
    remaining = missing
    for distance in range(1, max_distance + 1):
        total, count = _neighbour_sum(orig, distance, segment)
        fillable = remaining & (count > 0)
        xm[fillable] = total[fillable] / count[fillable]
        stats[f"distance_{distance}"] = int(fillable.sum())
        remaining = remaining & ~fillable
        if not remaining.any():
            break
    stats["left"] = int(remaining.sum())
    return stats


def fill_highres(x: np.ndarray, n_context: int, nan_options: str = SPATIAL) -> Dict[str, int]:
    """
    Fills in place the missing values of the images x (T, B, H, W) float32:
    "spatial" = fill_spatial; "temporal" = fill_temporal (context [0, n_context),
    target [n_context, T)) and then fill_spatial on what is left.

    Returns the counters of fill_temporal (empty for "spatial") plus
    "unfixable": the values nobody could fill (images with no valid pixel, and no
    valid value in the instants around), that the caller sets to 0 after the
    normalization.
    """
    check_nan_options(nan_options)
    stats: Dict[str, int] = {}
    if nan_options == TEMPORAL:
        stats.update(fill_temporal(x, n_context, axis=0))
    stats["unfixable"] = fill_spatial(x)
    return stats


def fill_not_valid(x: np.ndarray, valid: np.ndarray, n_context: Optional[int],
                   not_valid_options: Optional[str]) -> Dict[str, int]:
    """
    Fills in place the not valid pixels of the images x (T, B, H, W) float32 as if they
    were missing, with `not_valid_options` (module docstring); valid is (T, H, W) bool,
    False = not valid, the same pixels in every band. The values that are not finite in
    x are NOT touched: they stay missing, for fill_highres / fill_spatial to fill after
    this (the valid neighbours are then the ones this pass has repaired).

    A not valid pixel that nothing can fill (see the module docstring) gets its original
    value back. Returns {"not_valid": values treated as missing, "not_valid_left": those
    that kept their value}; {} when the option is None.
    """
    option = check_not_valid_options(not_valid_options)
    if option is None:
        return {}
    if valid.shape != (x.shape[0],) + tuple(x.shape[2:]):
        raise ValueError(f"valid mask {valid.shape} does not match the images {x.shape}: "
                         f"(T, H, W) expected")
    bad = ~valid[:, None, :, :] & np.isfinite(x)              # (T, B, H, W)
    stats = {"not_valid": int(bad.sum()), "not_valid_left": 0}
    if not stats["not_valid"]:
        return stats

    missing = ~np.isfinite(x)
    original = x.copy()
    x[bad] = np.nan
    fill_highres(x, n_context, option)
    x[missing] = np.nan                                        # the real NaN: not ours to fill
    left = bad & ~np.isfinite(x)
    x[left] = original[left]
    stats["not_valid_left"] = int(left.sum())
    return stats


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
def fill_meso_cells(cells: np.ndarray, n_context_days: int) -> Dict[str, int]:
    """
    Temporal fill of the weather cells (crop, crop, C, days) float32, in place,
    along the days (last axis): the context is [0, n_context_days), the target the
    days after. It is done on the single cells, right after the crop and before
    the mean of the central cells, at daily resolution: the neighbours are the
    adjacent DAYS, not the values of the adjacent frames (5 days apart).
    """
    return fill_temporal(cells, n_context_days, axis=-1)


def regional_mean_fill(daily: np.ndarray, grid: np.ndarray) -> int:
    """
    Last spatial fallback of the weather: the values of daily (C, days) that are
    still missing (the central cells were missing at that day and around it) take
    the mean of the whole grid (H, W, C, days) at the same day and variable.
    Returns the number of values it filled.
    """
    missing = ~np.isfinite(daily)
    if not missing.any():
        return 0
    cols = np.unique(np.nonzero(missing)[1])
    sub = np.asarray(grid[:, :, :, cols], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        # float64: the sum of 6400 cells in float32 loses ~1e-5 relative
        regional = np.nanmean(sub.reshape(-1, sub.shape[2], sub.shape[3]), axis=0,
                              dtype=np.float64)                                       # (C, len(cols))
    full = np.full(daily.shape, np.nan, dtype=np.float32)
    full[:, cols] = regional
    fillable = missing & np.isfinite(full)
    daily[fillable] = full[fillable]
    return int(fillable.sum())
