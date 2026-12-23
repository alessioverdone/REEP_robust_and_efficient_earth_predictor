"""
Tests of the predicted weather of the DiT (data.params.meso_source=predicted,
src/model/weather_predictor.py): a predictor that forecasts the truth gives the
observed weather back, the context stays observed, the flags reach the config,
the predictor stays out of the conditioner state, and the real predictors (Mamba
for meso_mode=frame, the map predictor for meso_mode=map) are found and fit the
DiT on the synthetic dataset of tests/earthnet_fixtures.py.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from src.config import CONFIGS_DIR, PROJECT_DIR, build_parser, load_config, weather_overrides
from src.dataset import dataloader_s2_dif as dl
from src.dataset import meso_series
from src.model import weather_predictor as wp
from src.scripts import evaluate_ens
from tests.conftest import run_script
from tests.earthnet_fixtures import weather

sys.path.insert(0, str(PROJECT_DIR / "src" / "model"))
from sgm import instantiate_from_config  # noqa: E402

T, N_CONTEXT, N_PREDICT, STEPS, C, GRID = 30, 10, 20, 5, 5, 10


class Truth(nn.Module):
    """A 'predictor' that returns a fixed forecast, whatever its input."""

    def __init__(self,
                 forecast: torch.Tensor):
        super().__init__()
        self.forecast = forecast
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self,
                x: torch.Tensor) -> torch.Tensor:
        return self.forecast.to(x.device)


def minmax(x,
           lo,
           hi):
    return np.clip(2 * (x - lo) / (hi - lo) - 1, -1, 1).astype(np.float32)


def make_cfg(earthnet,
             *extra):
    return load_config(CONFIGS_DIR / "configuration_0.yaml",
                       overrides=[*earthnet["overrides"],
                                  "data.params.num_workers=0",
                                  *extra])


# ============================== CONVERSION ==============================

def test_a_perfect_map_predictor_gives_the_observed_weather_back():
    md = weather(150,
                 seed=4)
    meso, days = dl.reduce_meso_map_with_days(md,
                                              C,
                                              T,
                                              STEPS,
                                              "last",
                                              None,
                                              N_CONTEXT * STEPS,
                                              grid_size=GRID)
    assert meso.shape == (T, GRID, GRID, C) and days.shape == (N_CONTEXT * STEPS, GRID, GRID, C)
    flat = meso.reshape(T, -1, C)
    dit_lo, dit_hi = flat.min(axis=(0, 1)), flat.max(axis=(0, 1))
    raw_lo, raw_hi = dit_lo - 1.0, dit_hi + 2.0                 # the predictor has its own scale
    oracle = minmax(meso, dit_lo, dit_hi).reshape(1, T, -1)
    truth = torch.from_numpy(minmax(meso[N_CONTEXT:], raw_lo, raw_hi)[None])
    predictor = wp.MapWeatherPredictor(Truth(truth),
                                       N_CONTEXT,
                                       N_PREDICT,
                                       N_CONTEXT * STEPS,
                                       GRID,
                                       dit_lo,
                                       dit_hi,
                                       raw_lo,
                                       raw_hi,
                                       source="truth")
    batch = {wp.MESO_KEY: torch.from_numpy(oracle.copy()),
             wp.MESO_CONTEXT_DAYS_KEY: torch.from_numpy(days[None])}
    out = predictor(batch)
    np.testing.assert_allclose(out[wp.MESO_KEY].numpy(),
                               oracle,
                               atol=1e-5)
    assert out[wp.PREDICTED_FLAG]


def test_a_perfect_series_predictor_gives_the_observed_weather_back():
    rng = np.random.default_rng(0)
    series = rng.uniform(0.2, 0.8, size=(2, T, C)).astype(np.float32)
    dit_lo, dit_hi = np.full(C, 0.1), np.full(C, 0.9)
    series_lo, series_hi = np.full(C, 0.0), np.full(C, 1.5)
    oracle = minmax(series, dit_lo, dit_hi)
    truth = torch.from_numpy(minmax(series[:, N_CONTEXT:], series_lo, series_hi))
    predictor = wp.SeriesWeatherPredictor(Truth(truth),
                                          N_CONTEXT,
                                          N_PREDICT,
                                          dit_lo,
                                          dit_hi,
                                          series_lo,
                                          series_hi,
                                          source="truth")
    out = predictor({wp.MESO_KEY: torch.from_numpy(oracle.copy())})
    np.testing.assert_allclose(out[wp.MESO_KEY].numpy(),
                               oracle,
                               atol=1e-5)


def test_the_context_stays_observed_and_the_forecast_is_made_once():
    calls = []

    class Counting(Truth):
        def forward(self,
                    x):
            calls.append(x.shape)
            return super().forward(x)

    meso = torch.rand(2, T, C) * 2 - 1
    predictor = wp.SeriesWeatherPredictor(Counting(torch.zeros(2, N_PREDICT, C)),
                                          N_CONTEXT,
                                          N_PREDICT,
                                          np.zeros(C),
                                          np.ones(C),
                                          np.zeros(C),
                                          np.ones(C),
                                          source="zeros")
    batch = {wp.MESO_KEY: meso.clone()}
    predictor(batch)
    predictor(batch)                                    # conditioning + unconditioning
    assert len(calls) == 1
    assert torch.equal(batch[wp.MESO_KEY][:, :N_CONTEXT], meso[:, :N_CONTEXT])
    assert torch.equal(batch[wp.MESO_KEY][:, N_CONTEXT:], torch.zeros(2, N_PREDICT, C))


# ================================ CONFIG ================================

def test_weather_flags_become_config_overrides():
    parser = build_parser()
    args = parser.parse_args(["--weather-predicted"])
    assert weather_overrides(args.weather_oracle, args.weather_predicted) == [
        "data.params.meso_source=predicted", "data.params.meso_predictor=latest"]
    args = parser.parse_args(["--weather-predicted", "registry/outputs/spatial_condition/x"])
    assert weather_overrides(args.weather_oracle, args.weather_predicted)[1].endswith("spatial_condition/x")
    args = parser.parse_args(["--weather-oracle"])
    assert weather_overrides(args.weather_oracle, args.weather_predicted) == ["data.params.meso_source=oracle"]
    assert weather_overrides(None, None) == []
    with pytest.raises(SystemExit):
        parser.parse_args(["--weather-oracle", "--weather-predicted"])


def test_config_accepts_predicted_weather_only_for_frame_and_map(earthnet):
    for mode in ("frame", "map"):
        cfg = make_cfg(earthnet,
                       f"data.params.meso_mode={mode}",
                       "data.params.meso_source=predicted")
        assert cfg.data.params.meso_source == "predicted"
    for mode in ("days", "map_days", "zero"):
        with pytest.raises(Exception, match="meso_source=predicted"):
            make_cfg(earthnet,
                     f"data.params.meso_mode={mode}",
                     "data.params.meso_source=predicted")
    with pytest.raises(Exception, match="meso_time_span"):
        make_cfg(earthnet,
                 "data.params.meso_source=predicted",
                 "data.params.meso_time_span=future")


# =============================== DATALOADER ===============================

def test_the_map_dataset_gives_the_context_days_and_flips_them_with_the_image(earthnet):
    cfg = make_cfg(earthnet,
                   "data.params.meso_mode=map",
                   "data.params.meso_missing_value=-4.5",
                   "data.params.meso_source=predicted")
    dm = dl.S2TemporalDataModule(**OmegaConf.to_container(cfg.data.params,
                                                          resolve=True))
    dm.setup("fit")
    dataset = dm.val_dataset
    item = dataset[0]
    days = item[wp.MESO_CONTEXT_DAYS_KEY]
    assert tuple(days.shape) == (N_CONTEXT * STEPS, GRID, GRID, C)
    with np.load(dataset.files[0]) as z:
        md = z[dl.MESO_DYNAMIC_KEY]
    expected = dl.reduce_meso_condition(md,
                                        "map",
                                        C,
                                        T,
                                        STEPS,
                                        2,
                                        "last",
                                        -4.5,
                                        grid_size=GRID)
    np.testing.assert_allclose(days.numpy()[STEPS - 1::STEPS],
                               expected[:N_CONTEXT],
                               rtol=1e-6)
    # the observed weather is the same as without the context days
    oracle = make_cfg(earthnet,
                      "data.params.meso_mode=map",
                      "data.params.meso_missing_value=-4.5")
    dm_oracle = dl.S2TemporalDataModule(**OmegaConf.to_container(oracle.data.params,
                                                                 resolve=True))
    dm_oracle.setup("fit")
    assert wp.MESO_CONTEXT_DAYS_KEY not in dm_oracle.val_dataset[0]
    assert torch.equal(dm_oracle.val_dataset[0]["meso_condition_image"],
                       item["meso_condition_image"])

    train = dm.train_dataset
    train.do_hflip = True
    torch.manual_seed(0)
    seen = set()
    for _ in range(20):
        out = train[0]
        seen.add(out["hflip"])
        meso = out["meso_condition_image"].float().reshape(T, GRID, GRID, C)
        days = out[wp.MESO_CONTEXT_DAYS_KEY]
        # day STEPS-1 of the context is the "last" day of frame 0: same orientation
        frame0 = minmax(days[STEPS - 1].numpy(),
                        train.meso_lo.reshape(-1),
                        train.meso_hi.reshape(-1))
        np.testing.assert_allclose(meso[0].numpy(),
                                   frame0,
                                   atol=2e-3)
    assert seen == {True, False}


# =============================== CONDITIONER ===============================

def test_the_predictor_runs_in_the_conditioner_and_stays_out_of_its_state(earthnet):
    cfg = make_cfg(earthnet)
    conditioner = instantiate_from_config(cfg.diffusion.conditioner_config)
    for embedder in conditioner.embedders:
        embedder.ucg_rate = 0.0                         # no random condition dropout here
    keys_before = set(conditioner.state_dict())
    batch = {"meso_condition_image": torch.rand(2, T, C) * 2 - 1,
             "highres_condition_image": torch.rand(2, 1, 8, 8)}
    observed = conditioner(dict(batch))["vector"].clone()
    predictor = wp.SeriesWeatherPredictor(Truth(torch.ones(2, N_PREDICT, C)),
                                          N_CONTEXT,
                                          N_PREDICT,
                                          np.zeros(C),
                                          np.ones(C),
                                          np.zeros(C),
                                          np.ones(C),
                                          source="ones")
    wp.attach_weather_predictor(conditioner,
                                predictor)
    assert set(conditioner.state_dict()) == keys_before
    c, uc = conditioner.get_unconditional_conditioning(dict(batch))
    assert torch.equal(c["vector"][:, :N_CONTEXT], observed[:, :N_CONTEXT])
    assert torch.equal(c["vector"][:, N_CONTEXT:], torch.ones(2, N_PREDICT, C))
    wp.attach_weather_predictor(conditioner,
                                None)
    assert torch.equal(conditioner(dict(batch))["vector"], observed)


# ======================== REAL PREDICTORS, END TO END ========================

@pytest.fixture(scope="module")
def predictor_runs(earthnet):
    """A tiny Mamba-family run (meso_agg=last) and a tiny map predictor run on the synthetic dataset."""
    common = [*earthnet["overrides"], "condition.meso_agg=last"]
    outputs = earthnet["root"] / "outputs" / "condition"
    before = set(outputs.glob("*")) if outputs.is_dir() else set()
    run_script("src/scripts/run_condition_train.py", "--project_name", "test_weather_series",
               "--set", *common, "condition.model.name=PatchMixer", "condition.num_epochs=1",
               "condition.batch_size=2")
    (series_run,) = set(outputs.glob("*")) - before
    cfg = load_config(CONFIGS_DIR / "configuration_0.yaml",
                      overrides=[*common, "condition.raw_grid_size=10", "condition.raw_grid_mode=pool"])
    meso_series.build_raw_series(cfg,
                                 overwrite=True)
    run_script("src/scripts/run_spatial_condition_train.py", "--project_name", "test_weather_map",
               "--set", *common, "condition.raw_grid_size=10", "condition.raw_grid_mode=pool",
               "spatial_condition.target=map", "spatial_condition.num_epochs=1",
               "spatial_condition.batch_size=2", "spatial_condition.num_workers=0",
               "spatial_condition.d_model=16", "spatial_condition.temporal=transformer",
               "spatial_condition.n_heads=2")
    return {**earthnet, "series_run": series_run}


@pytest.mark.parametrize("mode", ["frame", "map"])
def test_latest_predictor_is_found_and_forecasts_the_target_frames(predictor_runs,
                                                                   mode,
                                                                   device):
    cfg = make_cfg(predictor_runs,
                   f"data.params.meso_mode={mode}",
                   "data.params.meso_missing_value=-4.5",
                   "data.params.meso_source=predicted")
    dm = dl.S2TemporalDataModule(**OmegaConf.to_container(cfg.data.params,
                                                          resolve=True))
    dm.setup("fit")
    predictor = wp.build_weather_predictor(cfg,
                                           dm.val_dataset.meso_lo,
                                           dm.val_dataset.meso_hi,
                                           device)
    expected = wp.MapWeatherPredictor if mode == "map" else wp.SeriesWeatherPredictor
    assert isinstance(predictor, expected)
    batch = next(iter(dm.val_dataloader()))
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    observed = batch["meso_condition_image"].clone()
    out = predictor(batch)["meso_condition_image"]
    assert out.shape == observed.shape and torch.isfinite(out.float()).all()
    assert out.abs().max() <= 1
    assert torch.equal(out[:, :N_CONTEXT], observed[:, :N_CONTEXT])


def test_a_predictor_of_another_weather_is_refused(predictor_runs):
    """The Mamba run was trained with meso_agg=last: a DiT reading 'mean' cannot use it."""
    cfg = make_cfg(predictor_runs,
                   "data.params.meso_agg=mean",
                   "data.params.meso_missing_value=-4.5",
                   "data.params.meso_source=predicted",
                   f"data.params.meso_predictor={predictor_runs['series_run']}")
    with pytest.raises(SystemExit, match="meso_agg"):
        wp.build_weather_predictor(cfg,
                                   np.zeros(C),
                                   np.ones(C),
                                   torch.device("cpu"))


def test_results_with_another_weather_do_not_overwrite_the_run_ones():
    def args(**kw):
        base = dict(subset=0, subset_seed=0, max_cubes=0, weather="run", weather_predictor=None)
        return SimpleNamespace(**{**base, **kw})

    assert evaluate_ens.selection_suffix(args()) == ""
    assert evaluate_ens.selection_suffix(args(weather="predicted")) == "_weather_predicted"
    assert evaluate_ens.selection_suffix(args(weather="oracle", max_cubes=4)) == "_first4_weather_oracle"
    assert evaluate_ens.selection_suffix(args(weather_predictor="x")) == "_weather_predicted"
