"""
Tests of preprocessing.nan_options (src/dataset/nan_fill.py): the temporal fill of the
missing values of highresdynamic and mesodynamic, and the spatial default, unchanged.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import CONFIGS_DIR, load_config
from src.dataset import preprocessing
from src.dataset.dataloader_s2_dif import (S2TemporalDataModule, aggregate_meso,
                                           highres_dynamic_from_array)
from src.dataset.nan_fill import (fill_highres, fill_meso_cells, fill_spatial, fill_temporal,
                                  nan_suffix, regional_mean_fill)
from tests.conftest import run_script
from tests.earthnet_fixtures import highres, make_earthnet, weather

NAN = np.nan


def series(*values):
    """(T, 1) float32 time series, to read the rules of fill_temporal at a glance."""
    return np.array(values, dtype=np.float32).reshape(-1, 1)


def ramp(n=30):
    """(n, 1) float32: the value at t is 10 t."""
    return np.arange(n, dtype=np.float32).reshape(-1, 1) * 10.0


# ------------------------------------------------------------------ fill_temporal

def test_interior_value_is_the_mean_of_the_two_neighbours():
    x = series(1, 2, NAN, 6, 5)
    stats = fill_temporal(x, boundary=None)
    assert x[2, 0] == 4.0
    assert stats == {"missing": 1, "distance_1": 1, "distance_2": 0, "left": 0}


def test_edge_value_takes_the_only_neighbour():
    x = series(NAN, 3, 4, 5, NAN)
    fill_temporal(x, boundary=None)
    assert x[0, 0] == 3.0 and x[4, 0] == 5.0


def test_one_neighbour_missing_takes_the_other():
    x = series(1, NAN, NAN, 7, 8)
    fill_temporal(x, boundary=None)
    # t=1 sees t=0 (1) and t=2 (NaN): 1. t=2 sees t=1 (NaN) and t=3 (7): 7. Never filled values.
    assert x[1, 0] == 1.0 and x[2, 0] == 7.0


def test_both_neighbours_missing_goes_to_distance_two():
    x = series(10, NAN, NAN, NAN, 20, 30)
    stats = fill_temporal(x, boundary=None)
    assert x[2, 0] == 15.0                          # t=1 and t=3 missing -> mean of t=0 and t=4
    assert x[1, 0] == 10.0 and x[3, 0] == 20.0      # one valid neighbour each
    assert stats["distance_1"] == 2 and stats["distance_2"] == 1 and stats["left"] == 0


def test_nothing_within_two_instants_is_left_missing():
    x = series(NAN, NAN, NAN, NAN, NAN, 9)
    stats = fill_temporal(x, boundary=None)
    assert x[4, 0] == 9.0                           # t=5 at distance 1
    assert x[3, 0] == 9.0                           # t=5 at distance 2
    assert np.isnan(x[:3, 0]).all()
    assert stats["left"] == 3


def test_context_and_target_never_see_each_other():
    """Context = frames 0-9, target 10-29: frame 9 sees only 8, frame 10 only 11."""
    both = ramp()
    both[9] = both[10] = NAN
    fill_temporal(both, boundary=10)
    assert both[9, 0] == 80.0 and both[10, 0] == 110.0

    only_context = ramp()
    only_context[9] = NAN                           # frame 10 is valid (100): it must not be used
    fill_temporal(only_context, boundary=10)
    assert only_context[9, 0] == 80.0

    only_target = ramp()
    only_target[10] = NAN                           # frame 9 is valid (90): it must not be used
    fill_temporal(only_target, boundary=10)
    assert only_target[10, 0] == 110.0


def test_distance_two_does_not_cross_the_boundary_either():
    x = ramp()
    x[8:10] = NAN                                   # the last two frames of the context
    stats = fill_temporal(x, boundary=10)
    assert x[8, 0] == 70.0                          # t=7 valid, t=9 missing
    assert x[9, 0] == 70.0                          # t=8 missing, t=10 other segment -> distance 2: t=7
    assert stats["left"] == 0


def test_result_does_not_depend_on_the_order():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(30, 4)).astype(np.float32)
    base[rng.random(base.shape) < 0.4] = NAN
    forward = base.copy()
    fill_temporal(forward, boundary=10)
    backward = base[::-1].copy()                    # reversed time: the context is now [20, 30)
    fill_temporal(backward, boundary=20)
    np.testing.assert_allclose(forward, backward[::-1], equal_nan=True)


def test_no_missing_values_is_a_noop():
    x = np.random.default_rng(1).normal(size=(30, 3, 4, 4)).astype(np.float32)
    before = x.copy()
    stats = fill_temporal(x, boundary=10)
    np.testing.assert_array_equal(x, before)
    assert stats["missing"] == 0 and stats["left"] == 0


# ------------------------------------------------------------------ highres

def test_a_whole_empty_image_is_rebuilt_from_the_neighbouring_instants():
    x = np.stack([np.full((2, 6, 6), v, dtype=np.float32) for v in range(30)])     # (T, B, H, W)
    x[4] = NAN
    x[10] = NAN
    stats = fill_highres(x, n_context=10, nan_options="temporal")
    assert stats["unfixable"] == 0
    np.testing.assert_allclose(x[4], 4.0)           # (3 + 5) / 2
    np.testing.assert_allclose(x[10], 11.0)         # first target frame: only t=11


def test_pixels_without_temporal_neighbours_fall_back_to_the_spatial_mean():
    x = np.ones((30, 1, 7, 7), dtype=np.float32)
    x[0:5, 0, 3, 3] = NAN                           # t=2: nothing valid within +-2 at this pixel
    x[:, 0, 2, 3] = 5.0                             # a neighbour in the same image
    stats = fill_highres(x, n_context=10, nan_options="temporal")
    assert np.isfinite(x).all() and stats["unfixable"] == 0
    assert x[2, 0, 3, 3] > 1.0                      # the 3x3 mean (it includes the 5), not the temporal 1


def test_unfixable_values_are_reported_for_the_caller_to_zero():
    x = np.full((30, 1, 6, 6), NAN, dtype=np.float32)
    stats = fill_highres(x, n_context=10, nan_options="temporal")
    assert stats["unfixable"] == x.size


def test_spatial_option_is_the_old_fill():
    rng = np.random.default_rng(3)
    base = rng.random((12, 4, 16, 16)).astype(np.float32)
    base[rng.random(base.shape) < 0.05] = NAN
    base[5, 2] = NAN                                # an empty image
    a, b, c = base.copy(), base.copy(), base.copy()
    assert fill_highres(a, 10, "spatial")["unfixable"] == fill_spatial(b) == 16 * 16
    np.testing.assert_array_equal(a, b)
    # the preprocessing keeps its own copy of the spatial fill: same result
    assert preprocessing.fill_spatial(c)["unfixable"] == 16 * 16
    np.testing.assert_array_equal(a, c)


def test_highres_from_array_fills_in_the_training_window():
    hd = highres(30, 0)[:, :, :4].copy()
    hd[:, :, :, 7] = NAN
    hd[5, 5, 0, 10:30] = NAN                        # one pixel missing in the whole target
    x, unfixable = highres_dynamic_from_array(hd, "cube", n_bands=4, n_time=30,
                                              n_context=10, nan_options="temporal")
    assert unfixable == 0 and np.isfinite(x).all()
    # the images are linear in t: the mean of the neighbours is the exact value
    exact = highres(30, 0)[:, :, :4, 7].transpose(2, 0, 1)
    np.testing.assert_allclose(x[7], exact, rtol=1e-5)


# ------------------------------------------------------------------ weather

def weather_cube(seed=0):
    return weather(150, seed)


def test_weather_cells_are_filled_with_the_adjacent_days_before_the_mean():
    md = weather_cube()
    md[39, 39, 2, 77] = NAN                         # one of the 4 central cells, one day of frame 15
    filled = weather_cube()
    filled[39, 39, 2, 77] = (filled[39, 39, 2, 76] + filled[39, 39, 2, 78]) / 2
    got = aggregate_meso(md, agg="mean", n_context=10, nan_options="temporal")
    expected = aggregate_meso(filled, agg="mean")
    np.testing.assert_allclose(got, expected, rtol=1e-6)
    # without the option the cell is just ignored by the mean of the cells
    assert not np.allclose(aggregate_meso(md, agg="mean")[15, 2], expected[15, 2], rtol=1e-9, atol=0)


def test_weather_neighbours_are_days_not_frames():
    """agg='last': frame 15 is day 79 and is rebuilt from days 78 and 80, not from frames 14 / 16."""
    md = weather_cube()
    md[:, :, 0, 79] = NAN                           # the whole grid, one variable
    got = aggregate_meso(md, agg="last", n_context=10, nan_options="temporal")
    full = weather_cube()
    wanted = ((full[39:41, 39:41, 0, 78] + full[39:41, 39:41, 0, 80]) / 2).mean()
    assert got[15, 0] == pytest.approx(float(wanted), rel=1e-6)
    adjacent_frames = (full[39:41, 39:41, 0, 74].mean() + full[39:41, 39:41, 0, 84].mean()) / 2
    assert abs(got[15, 0] - adjacent_frames) > 1e-3


def test_weather_boundary_is_in_days():
    cells = np.repeat(np.repeat(np.arange(150, dtype=np.float32).reshape(1, 1, 1, 150) * 2.0, 2, 0), 2, 1)
    cells[:, :, :, 49:51] = NAN
    fill_meso_cells(cells, n_context_days=50)
    assert cells[0, 0, 0, 49] == 48 * 2.0           # day 48 only, not day 50 / 51
    assert cells[0, 0, 0, 50] == 51 * 2.0           # day 51 only, not day 49 / 48


def test_weather_regional_fallback_when_the_center_is_missing_around_a_day():
    md = weather_cube()
    md[38:42, 38:42, 1, 60:70] = NAN                # the center is missing for ten days
    got = aggregate_meso(md, agg="last", n_context=10, nan_options="temporal")
    # frame 12 is day 64: days 62-67 have no valid day within +-2, so they use the grid
    expected = np.nanmean(md[:, :, 1, 64])
    assert got[12, 1] == pytest.approx(float(expected), rel=1e-6)
    assert np.isfinite(got).all()
    assert np.isnan(aggregate_meso(md, agg="last")[12, 1])      # the spatial option leaves the hole


def test_regional_mean_fill_only_touches_missing_values():
    grid = weather(10, 0)
    daily = grid[39:41, 39:41].mean(axis=(0, 1)).copy()         # (C, days)
    daily[1, 3] = NAN
    before = daily.copy()
    assert regional_mean_fill(daily, grid) == 1
    untouched = np.ones(daily.shape, dtype=bool)
    untouched[1, 3] = False
    np.testing.assert_array_equal(daily[untouched], before[untouched])
    assert daily[1, 3] == pytest.approx(float(grid[:, :, 1, 3].mean()), rel=1e-6)


def test_weather_spatial_is_unchanged():
    md = weather_cube()
    md[39, 39, 2, 77] = NAN
    np.testing.assert_array_equal(aggregate_meso(md, agg="mean"),
                                  aggregate_meso(md, agg="mean", n_context=10, nan_options="spatial"))


def test_temporal_needs_a_context():
    with pytest.raises(ValueError):
        aggregate_meso(weather_cube(), nan_options="temporal")
    with pytest.raises(ValueError):
        highres_dynamic_from_array(highres(30, 0), "cube", nan_options="temporal")


# ------------------------------------------------------------------ config

def test_suffix_and_derived_values():
    assert nan_suffix("spatial") == "" and nan_suffix("temporal") == "_temporal"
    spatial = load_config(CONFIGS_DIR / "configuration_0.yaml")
    temporal = load_config(CONFIGS_DIR / "configuration_0.yaml", overrides=["preprocessing.nan_options=temporal"])
    assert temporal.preprocessing.name == spatial.preprocessing.name + "_temporal"
    assert temporal.paths.preprocessed_dir.endswith("_temporal")
    assert temporal.data.params.nan_options == temporal.condition.nan_options == "temporal"
    assert spatial.data.params.nan_options == "spatial"
    assert temporal.preprocessing.n_context == 10


def test_unknown_option_is_refused():
    with pytest.raises(BaseException, match="nan_options"):
        load_config(CONFIGS_DIR / "configuration_0.yaml", overrides=["preprocessing.nan_options=bad"])


# ------------------------------------------------------------------ preprocessing, end to end

@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    """
    The synthetic dataset of the tests with some missing images, preprocessed with both
    options. Cube tile0/cube00: two empty images (frames 3 and 20) and one pixel missing at
    frame 5 between 0.9 (frame 4) and 0.1 (frame 6). Cube tile1/cube10: the weather of the
    day 79 (frame 15 with meso_agg=last) missing on the whole grid, one variable.
    """
    root = tmp_path_factory.mktemp("dirty")
    raw = make_earthnet(root)
    cubes = sorted(raw.rglob("*.npz"))
    assert cubes[0].parent.name == "tile0" and cubes[2].parent.name == "tile1"

    def edit(path, change):
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        change(arrays)
        np.savez_compressed(path, **arrays)

    def dirty_highres(a):
        a["highresdynamic"][:, :, :, 3] = NAN
        a["highresdynamic"][:, :, :, 20] = NAN
        a["highresdynamic"][10, 10, 0, 4] = 0.9
        a["highresdynamic"][10, 10, 0, 5] = NAN
        a["highresdynamic"][10, 10, 0, 6] = 0.1

    def dirty_meso(a):
        a["mesodynamic"][:, :, 2, 79] = NAN

    edit(cubes[0], dirty_highres)
    edit(cubes[2], dirty_meso)

    out = {}
    for option in ("spatial", "temporal"):
        folder = root / f"pre_{option}"
        run_script("src/dataset/preprocessing.py", "--force", "--set",
                   f"paths.raw_dir={raw}", f"paths.preprocessed_dir={folder}",
                   "preprocessing.limit=0", "preprocessing.val_frac=0.34", "preprocessing.workers=1",
                   f"preprocessing.nan_options={option}")
        out[option] = folder
    return {"raw": raw, "cubes": cubes, **out}


def n_cubes(folder):
    composition = json.loads((folder / "dataset.json").read_text())["composition"]
    return composition["train"]["n_cubes"] + composition["val"]["n_cubes"]


def test_empty_images_drop_the_cube_only_with_the_spatial_option(processed):
    assert n_cubes(processed["spatial"]) == 4       # the two dirty cubes are dropped
    assert n_cubes(processed["temporal"]) == 6      # nothing is dropped
    temporal = processed["temporal"]
    info = json.loads((temporal / "dataset.json").read_text())
    assert info["preprocessing"]["nan_options"] == "temporal"
    stats = json.loads((temporal / "stats.json").read_text())
    assert stats["nan_options"] == "temporal" and "nan_options=temporal" in stats["missing_policy"]
    assert json.loads((temporal / "cond_stats.json").read_text())["nan_options"] == "temporal"
    assert json.loads((processed["spatial"] / "cond_stats.json").read_text())["nan_options"] == "spatial"


def test_the_images_for_the_autoencoder_are_filled_with_the_adjacent_frames(processed):
    folder = processed["temporal"]
    manifest = json.loads((folder / "manifest.json").read_text())
    stats = json.loads((folder / "stats.json").read_text())["stats"]["10"]
    lo, hi = stats["lo"][0], stats["hi"][0]
    dirty = processed["cubes"][0]
    seen = False
    for tag, entry in manifest.items():
        assert entry["nan_options"] == "temporal" and "temporal_fill" in entry
        arr = np.load(folder / f"{tag}.npy", mmap_mode="r")
        assert np.isfinite(np.asarray(arr)).all()
        row = 0
        for cube in entry["cubes"]:
            if Path(cube["path"]) == dirty:
                seen = True
                assert 3 not in cube["frames"]                      # the empty frame is not written
                pixel = float(arr[row + cube["frames"].index(5), 0, 10, 10])
                expected = 2.0 * (0.5 - lo) / (hi - lo) - 1.0       # mean of 0.9 and 0.1
                assert pixel == pytest.approx(expected, abs=2e-3)
            row += len(cube["frames"])
    assert seen


def make_module(processed, option, folder=None):
    folder = folder or processed[option]
    return S2TemporalDataModule(
        data_root=str(processed["raw"]), dataset_json=str(folder / "dataset.json"),
        stats_json=str(folder / "stats.json"), cond_stats_json=str(folder / "cond_stats.json"),
        nan_options=option, T=30, noise_image_num=20, batch_size=1, num_workers=0,
        persistent_workers=False, pin_memory=False, drop_last=False, dtype=torch.float32,
        do_hflip=False)


def test_dataset_items_are_filled_and_the_target_does_not_leak_into_the_context(processed):
    dm = make_module(processed, "temporal")
    dm.setup("fit")
    items = {Path(f).name: ds[i] for ds in (dm.train_dataset, dm.val_dataset)
             for i, f in enumerate(ds.files)}
    assert len(items) == 6
    for item in items.values():
        assert all(torch.isfinite(item[k]).all() for k in ("imgs", "meso_condition_image"))

    dirty = items[processed["cubes"][0].name]["imgs"]
    # the images are linear in t, so the mean of the neighbours is the exact image
    torch.testing.assert_close(dirty[3], (dirty[2] + dirty[4]) / 2, atol=1e-5, rtol=0)
    # frame 20 is in the target: frames 19 and 21; frame 10 is the first of the target
    torch.testing.assert_close(dirty[20], (dirty[19] + dirty[21]) / 2, atol=1e-5, rtol=0)
    assert abs(float(dirty[3].mean())) > 1e-3       # not the grey (0) of an unfilled image

    cond = json.loads((processed["temporal"] / "cond_stats.json").read_text())["meso"]
    lo, hi = cond["lo"][2], cond["hi"][2]
    full = weather(150, 2)
    raw_value = ((full[39:41, 39:41, 2, 78] + full[39:41, 39:41, 2, 80]) / 2).mean()
    expected = float(np.clip(2 * (raw_value - lo) / (hi - lo) - 1, -1, 1))
    meso = items[processed["cubes"][2].name]["meso_condition_image"]
    assert float(meso[15, 2]) == pytest.approx(expected, abs=1e-5)


def test_the_dataloader_refuses_a_dataset_filled_in_another_way(processed):
    with pytest.raises(RuntimeError, match="nan_options"):
        make_module(processed, "spatial", processed["temporal"])._build_splits()
    with pytest.raises(RuntimeError, match="nan_options"):
        make_module(processed, "temporal", processed["spatial"])._build_splits()
