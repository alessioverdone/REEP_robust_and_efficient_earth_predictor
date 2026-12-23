"""
Tests of the weather given to the DiT in the conditioning ablation
(data.params.meso_mode / meso_missing_value, reduce_meso_condition in
src/dataset/dataloader_s2_dif.py): the historical input stays the same, the
other modes have the expected shapes and values.
"""

import json
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.config import CONFIGS_DIR, PROJECT_DIR, load_config
from src.dataset import dataloader_s2_dif as dl
from tests.earthnet_fixtures import weather

sys.path.insert(0, str(PROJECT_DIR / "src" / "model"))
from sgm.modules.diffusionmodules.models.DiT import ClimateEmbedder, MapClimateEmbedder  # noqa: E402

T, STEPS, C, CROP = 30, 5, 5, 2


def reduce(md,
           mode,
           agg="last",
           missing_value=None):
    return dl.reduce_meso_condition(md,
                                    mode,
                                    C,
                                    T,
                                    STEPS,
                                    CROP,
                                    agg,
                                    missing_value)


def test_frame_mode_is_the_historical_input():
    md = weather(150,
                 seed=0)
    for agg in ("last", "mean"):
        np.testing.assert_array_equal(reduce(md,
                                             "frame",
                                             agg),
                                      dl.aggregate_meso(md,
                                                        n_channels=C,
                                                        n_time=T,
                                                        steps_per_frame=STEPS,
                                                        center_crop=CROP,
                                                        agg=agg))


def test_days_mode_keeps_every_day_of_the_frame():
    md = weather(150,
                 seed=1)
    days = reduce(md,
                  "days")
    assert days.shape == (T, STEPS, C)
    np.testing.assert_allclose(days.mean(axis=1),
                               reduce(md,
                                      "frame",
                                      "mean"),
                               rtol=1e-6)
    np.testing.assert_array_equal(days[:, -1],
                                  reduce(md,
                                         "frame",
                                         "last"))


def test_zero_mode_has_no_weather():
    out = reduce(weather(150,
                         seed=0),
                 "zero")
    assert out.shape == (T, C) and not out.any()


def test_missing_value_falls_back_to_the_whole_map():
    md = weather(150,
                 seed=0)
    md[39:41, 39:41, 1, :] = -4.5                   # sea pressure: the 2x2 central cells
    assert (reduce(md,
                   "frame")[:, 1] == -4.5).all()    # historical reading: the fill value
    valid = np.ones((80, 80), dtype=bool)
    valid[39:41, 39:41] = False
    whole_map = md[valid][:, 1, :].mean(axis=0)     # (150,) one value per day
    np.testing.assert_allclose(reduce(md,
                                      "frame",
                                      missing_value=-4.5)[:, 1],
                               whole_map[4::5],
                               rtol=1e-5)
    np.testing.assert_allclose(reduce(md,
                                      "days",
                                      missing_value=-4.5)[:, :, 1],
                               whole_map.reshape(T, STEPS),
                               rtol=1e-5)


def test_the_historical_input_keeps_cond_stats():
    assert not dl.uses_meso_stats("frame", None)
    assert not dl.uses_meso_stats("zero", None)
    assert dl.uses_meso_stats("frame", -4.5) and dl.uses_meso_stats("days", None)
    path = dl.meso_stats_path("data/preprocessed/x/cond_stats.json",
                              "days",
                              "last",
                              -4.5)
    assert path.as_posix() == "data/preprocessed/x/meso_stats_days_mv-4.5.json"


def test_config_derives_the_climate_channel(earthnet):
    for mode, features, embedder in (("frame", 5, "mlp"),
                                     ("days", 25, "mlp"),
                                     ("zero", 5, "mlp"),
                                     ("map", 500, "map"),
                                     ("map_days", 2500, "map")):
        cfg = load_config(CONFIGS_DIR / "configuration_0.yaml",
                          overrides=[*earthnet["overrides"],
                                     f"data.params.meso_mode={mode}"])
        assert cfg.data.params.meso_features == features
        assert cfg.diffusion.network_config.params.climate_channel == features
        assert cfg.diffusion.network_config.params.climate_embedder == embedder
    with pytest.raises(Exception, match="meso_mode"):
        load_config(CONFIGS_DIR / "configuration_0.yaml",
                    overrides=[*earthnet["overrides"],
                               "data.params.meso_mode=maps"])


@pytest.mark.parametrize("mode, missing_value, features", [("frame", None, 5),
                                                           ("frame", -4.5, 5),
                                                           ("days", -4.5, 25),
                                                           ("zero", None, 5),
                                                           ("map", -4.5, 500),
                                                           ("map_days", -4.5, 2500)])
def test_datamodule_gives_the_weather_of_the_mode(earthnet,
                                                  mode,
                                                  missing_value,
                                                  features):
    mv = "null" if missing_value is None else missing_value
    cfg = load_config(CONFIGS_DIR / "configuration_0.yaml",
                      overrides=[*earthnet["overrides"],
                                 f"data.params.meso_mode={mode}",
                                 f"data.params.meso_missing_value={mv}",
                                 "data.params.num_workers=0"])
    dm = dl.S2TemporalDataModule(**OmegaConf.to_container(cfg.data.params,
                                                          resolve=True))
    dm.setup("fit")
    meso = dm.train_dataset[0]["meso_condition_image"]
    assert tuple(meso.shape) == (T, features)
    assert torch.isfinite(meso.float()).all() and meso.abs().max() <= 1
    if mode == "zero":
        assert not meso.any()
    if dl.uses_meso_stats(mode,
                          missing_value):
        stats = json.loads(dl.meso_stats_path(cfg.data.params.cond_stats_json,
                                              mode,
                                              cfg.data.params.meso_agg,
                                              missing_value,
                                              cfg.data.params.meso_grid_size).read_text())
        assert stats["parameters"]["meso_mode"] == mode and len(stats["meso"]["lo"]) == C


def test_climate_embedder_takes_the_days_of_the_frame():
    embedder = ClimateEmbedder(25,
                               64,
                               T)
    out = embedder(torch.randn(2,
                               T,
                               25))
    assert out.shape == (2 * T, 64)


GRID = 10


def test_map_mode_pools_the_whole_map():
    md = weather(150,
                 seed=2)
    out = reduce(md,
                 "map")
    assert out.shape == (T, GRID, GRID, C)
    block = md[:8, 8:16, :, 4::5].mean(axis=(0, 1))            # row 0, column 1: (C, T)
    np.testing.assert_allclose(out[:, 0, 1],
                               block.T,
                               rtol=1e-5)
    days = reduce(md,
                  "map_days")
    assert days.shape == (T, GRID, GRID, STEPS, C)
    np.testing.assert_array_equal(days[:, :, :, -1],
                                  out)


def test_map_mode_fills_a_missing_block_with_the_whole_map():
    md = weather(150,
                 seed=3)
    md[:8, :8, 1, :] = -4.5                                     # block (0, 0) of sea pressure
    out = reduce(md,
                 "map",
                 missing_value=-4.5)
    valid = np.ones((80, 80), dtype=bool)
    valid[:8, :8] = False
    whole_map = md[valid][:, 1, 4::5].mean(axis=0)
    np.testing.assert_allclose(out[:, 0, 0, 1],
                               whole_map,
                               rtol=1e-5)


def test_flip_of_the_map_reverses_its_columns():
    meso = torch.arange(T * GRID * GRID * C,
                        dtype=torch.float32).reshape(T, -1)
    flipped = dl.flip_meso_map(meso,
                               GRID).reshape(T, GRID, GRID, C)
    assert torch.equal(flipped,
                       meso.reshape(T, GRID, GRID, C).flip(2))


@pytest.mark.parametrize("k", [C, STEPS * C])
def test_map_embedder_gives_one_vector_per_frame(k):
    embedder = MapClimateEmbedder(GRID * GRID * k,
                                  64,
                                  T,
                                  GRID)
    out = embedder(torch.randn(2,
                               T,
                               GRID * GRID * k))
    assert out.shape == (2 * T, 64)
