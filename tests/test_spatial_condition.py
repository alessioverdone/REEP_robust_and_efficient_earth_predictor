"""
Tests of the Spatial Condition Predictor (pre-test): the model
(src/model/spatial_forecaster.py), its data (src/dataset/spatial_series.py)
and the evaluation helpers, on the synthetic EarthNet dataset of
tests/earthnet_fixtures.py.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import CONFIGS_DIR, load_config
from src.dataset import dataloader_s2_dif, meso_series, spatial_series
from src.dataset.dataset_info import load_dataset_info, split_files
from src.model.spatial_forecaster import build_spatial_forecaster, spatial_arch
from src.training.train_spatial_condition import evaluate_spatial

N_DAYS, GRID, N_PREDICT, N_CHANNELS, BATCH = 50, 8, 20, 5, 3


def make_cfg(earthnet,
             *extra):
    return load_config(CONFIGS_DIR / "configuration_0.yaml",
                       overrides=[*earthnet["overrides"],
                                  "condition.raw_grid_size=8",
                                  "condition.raw_grid_mode=pool",
                                  "spatial_condition.num_workers=0",
                                  "spatial_condition.batch_size=2",
                                  *extra])


@pytest.fixture(scope="module")
def spatial_data(earthnet):
    cfg = make_cfg(earthnet)
    meso_series.build_series(cfg,
                             overwrite=True)
    meso_series.build_raw_series(cfg,
                                 overwrite=True)
    return cfg, spatial_series.load_spatial_data(cfg)


@pytest.mark.parametrize("temporal", ["mamba", "transformer"])
def test_model_maps_the_grid_to_the_frame_forecast(earthnet,
                                                   device,
                                                   temporal):
    cfg = make_cfg(earthnet,
                   f"spatial_condition.temporal={temporal}",
                   "spatial_condition.d_model=32",
                   "spatial_condition.n_heads=4")
    model = build_spatial_forecaster(spatial_arch(cfg,
                                                  N_DAYS)).to(device)
    grid = torch.randn(BATCH,
                       N_DAYS,
                       GRID,
                       GRID,
                       N_CHANNELS,
                       device=device,
                       requires_grad=True)
    forecast = model(grid)
    assert forecast.shape == (BATCH, N_PREDICT, N_CHANNELS)
    forecast.square().mean().backward()
    assert grid.grad is not None and torch.isfinite(grid.grad).all()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_model_accepts_any_grid_side(earthnet,
                                     device):
    """The adaptive pooling makes the model independent of the grid side (crop 80, pool 10, ...)."""
    cfg = make_cfg(earthnet,
                   "spatial_condition.temporal=transformer",
                   "spatial_condition.d_model=32")
    model = build_spatial_forecaster(spatial_arch(cfg,
                                                  N_DAYS)).to(device)
    for side in (1, 10, 80):
        grid = torch.zeros(1,
                           N_DAYS,
                           side,
                           side,
                           N_CHANNELS,
                           device=device)
        assert model(grid).shape == (1, N_PREDICT, N_CHANNELS)


def test_align_cubes_keeps_the_frame_order():
    frame_rows, raw_rows = spatial_series.align_cubes(["a", "b", "c", "d"],
                                                      ["d", "x", "a", "c"])
    assert frame_rows.tolist() == [0, 2, 3]
    assert raw_rows.tolist() == [2, 3, 0]


def test_data_pairs_the_raw_grid_with_the_frame_target(spatial_data):
    cfg, data = spatial_data
    cond = cfg.condition
    assert data.n_days == 50 and data.grid_size == 8
    assert {split: len(names) for split, names in data.cubes.items()} == {"train": 4, "val": 2}
    raw, raw_names = meso_series.load_raw_split(cfg,
                                                "train")
    dataset = data.loaders["train"].dataset
    for i, name in enumerate(data.cubes["train"]):
        grid, target = dataset[i]
        assert grid.shape == (50, 8, 8, 5) and target.shape == (20, 5)
        expected_grid = meso_series.normalize(raw[raw_names.index(name), :50],
                                              data.raw_lo,
                                              data.raw_hi)
        np.testing.assert_allclose(grid.numpy(),
                                   expected_grid)
        expected_target = meso_series.normalize(data.frames["train"][i, cond.n_context:],
                                                data.frame_lo,
                                                data.frame_hi)
        np.testing.assert_allclose(target.numpy(),
                                   expected_target)
    assert grid.min() >= -1.0 and grid.max() <= 1.0


def test_evaluation_reports_the_model_and_the_baselines(spatial_data,
                                                        device):
    cfg, data = spatial_data
    model = build_spatial_forecaster(spatial_arch(cfg,
                                                  data.n_days)).to(device)
    result = evaluate_spatial(cfg,
                              model,
                              data,
                              "val",
                              device)
    assert result["n_cubes"] == 2
    assert set(result["baselines"]) == {"persistence", "context_mean"}
    assert len(result["model"]["rmse_by_lead"]) == 20
    assert np.isfinite(result["model"]["rmse"])


def test_missing_raw_series_stop_with_the_command(earthnet):
    cfg = make_cfg(earthnet,
                   "condition.raw_grid_size=4")
    with pytest.raises(SystemExit, match="--no-mean"):
        spatial_series.ensure_raw_series(cfg)


def test_config_refuses_an_unknown_temporal_model(earthnet):
    with pytest.raises(Exception, match="spatial_condition.temporal"):
        make_cfg(earthnet,
                 "spatial_condition.temporal=lstm")


# ------------------------------ target=map ------------------------------

@pytest.fixture(scope="module")
def spatial_map_data(earthnet,
                     spatial_data):
    cfg = make_cfg(earthnet,
                   "spatial_condition.target=map",
                   "condition.meso_agg=last")
    return cfg, spatial_series.load_spatial_data(cfg)


def test_aggregate_days_takes_the_day_of_the_frame():
    days = np.arange(2 * 30 * 5,
                     dtype=np.float32).reshape(2, 150)
    last = spatial_series.aggregate_days(days,
                                         30,
                                         5,
                                         "last")
    assert last.shape == (2, 30)
    np.testing.assert_array_equal(last[0],
                                  days[0, 4::5])
    np.testing.assert_allclose(spatial_series.aggregate_days(days,
                                                             30,
                                                             5,
                                                             "mean")[1],
                               days[1].reshape(30, 5).mean(axis=1))


def test_to_cells_keeps_every_cell_series():
    maps = np.random.default_rng(0).normal(size=(2, 30, 3, 3, 5)).astype(np.float32)
    cells = spatial_series.to_cells(maps)
    assert cells.shape == (18, 30, 5)
    np.testing.assert_array_equal(cells[9 + 3 * 1 + 2],
                                  maps[1, :, 1, 2])


def test_map_target_is_the_weather_the_dit_reads(earthnet,
                                                 spatial_map_data):
    """The map target equals the DiT input of meso_mode=map (same cube, same agg, same missing cells)."""
    cfg, data = spatial_map_data
    cond = cfg.condition
    raw_dir = Path(cfg.paths.raw_dir)
    files = {f.relative_to(raw_dir).as_posix(): f for f in split_files(load_dataset_info(cfg.data.params.dataset_json),
                                                                     "train",
                                                                     raw_dir)}
    dataset = data.loaders["train"].dataset
    for i, name in enumerate(data.cubes["train"][:2]):
        with np.load(files[name]) as z:
            md = z[dataloader_s2_dif.MESO_DYNAMIC_KEY]
        dit = dataloader_s2_dif.reduce_meso_condition(md,
                                                      "map",
                                                      cond.n_channels,
                                                      cond.T,
                                                      cond.steps_per_frame,
                                                      cfg.data.params.meso_center_crop,
                                                      "last",
                                                      cond.missing_value,
                                                      grid_size=8)        # (T, G, G, C)
        _, target = dataset[i]
        target_units = meso_series.denormalize(target.numpy(),
                                               data.raw_lo,
                                               data.raw_hi)
        # the raw series are stored in float16
        np.testing.assert_allclose(target_units,
                                   dit[cond.n_context:],
                                   rtol=2e-3,
                                   atol=2e-3)


def test_map_model_forecasts_the_map(earthnet,
                                     device):
    cfg = make_cfg(earthnet,
                   "spatial_condition.target=map",
                   "spatial_condition.d_model=32")
    model = build_spatial_forecaster(spatial_arch(cfg,
                                                  N_DAYS,
                                                  GRID)).to(device)
    grid = torch.randn(BATCH,
                       N_DAYS,
                       GRID,
                       GRID,
                       N_CHANNELS,
                       device=device)
    forecast = model(grid)
    assert forecast.shape == (BATCH, N_PREDICT, GRID, GRID, N_CHANNELS)
    forecast.square().mean().backward()
    with pytest.raises(ValueError, match="map head"):
        model(torch.zeros(1, N_DAYS, GRID + 2, GRID + 2, N_CHANNELS, device=device))


def test_old_checkpoint_architecture_builds_the_series_model(earthnet):
    arch = spatial_arch(make_cfg(earthnet),
                        N_DAYS)
    for key in ("target", "grid_size"):
        arch.pop(key)
    assert build_spatial_forecaster(arch).target == "series"


def test_map_evaluation_reports_the_cells_and_the_baselines(spatial_map_data,
                                                            device):
    cfg, data = spatial_map_data
    assert data.target == "map"
    assert data.frames["val"].shape == (2 * GRID * GRID, 30, N_CHANNELS)
    model = build_spatial_forecaster(spatial_arch(cfg,
                                                  data.n_days,
                                                  data.grid_size)).to(device)
    result = evaluate_spatial(cfg,
                              model,
                              data,
                              "val",
                              device)
    assert result["n_cubes"] == 2 and result["n_cells"] == 2 * GRID * GRID
    assert set(result["baselines"]) == {"persistence", "context_mean"}
    assert len(result["model"]["rmse_by_lead"]) == N_PREDICT
    assert np.isfinite(result["model"]["rmse"])


def test_config_refuses_an_unknown_target(earthnet):
    with pytest.raises(Exception, match="spatial_condition.target"):
        make_cfg(earthnet,
                 "spatial_condition.target=grid")
