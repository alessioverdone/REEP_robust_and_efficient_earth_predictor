"""
Tests of preprocessing.not_valid_options (src/dataset/nan_fill.py, fill_not_valid): the cloudy
pixels (cloud probability above ens.cloud_prob_threshold) filled like the NaN, with the spatial or
the temporal rule, in the preprocessing, the DiT dataloader and the test cubes; None (the default)
leaves the images as they always were.

The synthetic images of tests/earthnet_fixtures.py are linear in the frame index, so the temporal
fill of a cloudy frame (the mean of its two neighbours) is the exact clean image.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import CONFIGS_DIR, load_config
from src.dataset.dataloader_s2_dif import S2TemporalDataModule, highres_dynamic_from_array
from src.dataset.nan_fill import (check_not_valid_options, fill_not_valid, not_valid_suffix)
from src.dataset.test_cubes import EarthNetTestDataset, list_test_pairs
from tests.conftest import run_script
from tests.earthnet_fixtures import HW, highres, make_earthnet, write_cube

NAN = np.nan
DEFAULT_YAML = CONFIGS_DIR / "configuration_0.yaml"
CLOUD_ROWS = 32                       # the top quarter of the image is cloudy
CLOUD = (0.20, 100.0)                 # ens.cloud_prob_threshold / ens.cloud_prob_scale


def cloudy_highres(n_frames: int, seed: int, frames=range(0, 30, 2)) -> np.ndarray:
    """highres() with a cloud (bands at 1.6, probability 90 %) in the top quarter of `frames`."""
    x = highres(n_frames, seed)
    for t in frames:
        if t < n_frames:
            x[:CLOUD_ROWS, :, :4, t] = 1.6
            x[:CLOUD_ROWS, :, 4, t] = 90.0
    return x


def stack(frames) -> np.ndarray:
    """(T, 1, 4, 4) float32 from a list of per-frame scalars: one band, a flat image per frame."""
    return np.stack([np.full((1, 4, 4), v, dtype=np.float32) for v in frames])


def all_valid(x) -> np.ndarray:
    return np.ones((x.shape[0],) + x.shape[2:], dtype=bool)


# ------------------------------------------------------------------ fill_not_valid

def test_the_option_none_changes_nothing():
    x = stack([1, 2, 3])
    valid = all_valid(x)
    valid[1] = False
    before = x.copy()
    assert fill_not_valid(x, valid, 2, None) == {}
    assert fill_not_valid(x, valid, 2, "none") == {}
    np.testing.assert_array_equal(x, before)


def test_temporal_a_cloudy_pixel_takes_the_mean_of_the_adjacent_instants():
    x = stack([10, 20, 99, 40, 50, 60])
    valid = all_valid(x)
    valid[2] = False
    stats = fill_not_valid(x, valid, 6, "temporal")
    assert (x[2] == 30.0).all()                                  # mean of t=1 and t=3
    assert stats == {"not_valid": 16, "not_valid_left": 0}


def test_temporal_a_cloudy_neighbour_is_not_a_source():
    x = stack([10, 99, 99, 40, 50, 60])
    valid = all_valid(x)
    valid[1:3] = False
    fill_not_valid(x, valid, 6, "temporal")
    # t=1 sees t=0 (10) and t=2 (cloud): 10. t=2 sees t=1 (cloud) and t=3 (40): 40
    assert (x[1] == 10.0).all() and (x[2] == 40.0).all()


def test_temporal_context_and_target_never_see_each_other():
    x = stack(np.arange(0, 60, 2))                               # 30 frames, value 2 t
    valid = all_valid(x)
    valid[9] = valid[10] = False                                 # the last of the context, the first of the target
    fill_not_valid(x, valid, 10, "temporal")
    assert (x[9] == 16.0).all() and (x[10] == 22.0).all()        # t=8 only, t=11 only


def test_spatial_fills_from_the_valid_neighbours_in_the_same_image():
    x = np.zeros((2, 1, 8, 8), dtype=np.float32)
    x[:] = np.arange(8, dtype=np.float32)[None, None, None, :]   # value = column
    x[0, :, :4, :] = 99.0                                        # a cloud on the top half of frame 0
    valid = all_valid(x)
    valid[0, :4] = False
    stats = fill_not_valid(x, valid, None, "spatial")
    assert np.isfinite(x).all() and x[0].max() < 8.0             # no 99 left
    np.testing.assert_allclose(x[0, :, 4:], np.arange(8)[None, None, :] * np.ones((1, 4, 1)))
    np.testing.assert_allclose(x[1, 0, 0, 1:7], np.arange(1, 7))  # the clear frame is untouched
    assert stats == {"not_valid": 32, "not_valid_left": 0}


def test_a_cloud_nobody_can_fill_keeps_its_value():
    x = stack([5, 7, 9])
    valid = np.zeros((3, 4, 4), dtype=bool)                      # every pixel of every frame is cloud
    stats = fill_not_valid(x, valid, 3, "spatial")
    np.testing.assert_array_equal(x, stack([5, 7, 9]))
    assert stats == {"not_valid": 48, "not_valid_left": 48}


def test_the_real_nan_are_left_for_the_nan_options():
    x = stack([10, 20, 30, 40])
    x[1, 0, 0, 0] = NAN                                          # missing, and cloud-free
    x[2, 0, 1, 1] = NAN                                          # missing AND cloudy
    valid = all_valid(x)
    valid[2] = False
    fill_not_valid(x, valid, 4, "temporal")
    assert np.isnan(x[1, 0, 0, 0]) and np.isnan(x[2, 0, 1, 1])   # still NaN: not this pass's business
    assert x[2, 0, 0, 0] == 40.0       # cloud, t=1 is NaN at this pixel (no source): only t=3
    assert x[2, 0, 0, 1] == 30.0       # the cloud around is filled from t=1 and t=3


def test_a_mask_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="does not match"):
        fill_not_valid(stack([1, 2, 3]), np.ones((2, 4, 4), dtype=bool), 3, "temporal")


# ------------------------------------------------------------------ config

def test_option_values_and_suffix():
    assert check_not_valid_options(None) is None
    assert all(check_not_valid_options(v) is None for v in ("None", "none", "null", ""))
    assert check_not_valid_options("spatial") == "spatial"
    with pytest.raises(ValueError, match="not_valid_options"):
        check_not_valid_options("bad")
    assert not_valid_suffix(None) == "" and not_valid_suffix("None") == ""
    assert not_valid_suffix("temporal") == "_nvt" and not_valid_suffix("spatial") == "_nvs"


def test_config_default_is_none_and_the_folder_name_is_unchanged():
    cfg = load_config(DEFAULT_YAML)
    assert cfg.preprocessing.not_valid_options is None and cfg.data.params.not_valid_options is None
    assert cfg.data.params.cloud_prob_threshold == cfg.ens.cloud_prob_threshold == 0.20
    assert cfg.data.params.cloud_prob_scale == cfg.ens.cloud_prob_scale
    assert not cfg.preprocessing.name.endswith(("_nvs", "_nvt"))


def test_config_the_option_goes_to_the_dataloader_and_to_the_folder_name():
    default = load_config(DEFAULT_YAML)
    for option in ("spatial", "temporal"):
        cfg = load_config(DEFAULT_YAML, overrides=[f"preprocessing.not_valid_options={option}"])
        assert cfg.preprocessing.not_valid_options == option == cfg.data.params.not_valid_options
        assert cfg.preprocessing.name == default.preprocessing.name + {"spatial": "_nvs", "temporal": "_nvt"}[option]
        assert cfg.paths.preprocessed_dir.endswith({"spatial": "_nvs", "temporal": "_nvt"}[option])
    # the options of the NaN and of the clouds are independent, and both are in the name
    both = load_config(DEFAULT_YAML, overrides=["preprocessing.nan_options=temporal",
                                                "preprocessing.not_valid_options=spatial"])
    assert both.preprocessing.name.endswith("_nant_nvs")


def test_config_a_written_none_is_none_and_an_unknown_option_is_refused():
    cfg = load_config(DEFAULT_YAML, overrides=["preprocessing.not_valid_options=None"])
    assert cfg.preprocessing.not_valid_options is None and cfg.data.params.not_valid_options is None
    with pytest.raises(BaseException, match="not_valid_options"):
        load_config(DEFAULT_YAML, overrides=["preprocessing.not_valid_options=bad"])


# ------------------------------------------------------------------ highres_dynamic_from_array

def test_the_array_is_filled_from_its_own_cloud_channel():
    hd = cloudy_highres(30, seed=0)
    kwargs = dict(n_bands=4, n_time=30, n_context=10)
    left, _ = highres_dynamic_from_array(hd, "cube", **kwargs)                        # option off
    assert left[4, 0, 5, 5] == pytest.approx(1.6)                                      # the cloud stays
    got, _ = highres_dynamic_from_array(hd, "cube", not_valid_options="temporal", cloud=CLOUD, **kwargs)
    clean = highres(30, 0)[:, :, :4, :].transpose(3, 2, 0, 1)                          # (T, B, H, W)
    np.testing.assert_allclose(got[2:9], clean[2:9], atol=1e-6)                        # even frames: exact
    np.testing.assert_allclose(got[1], clean[1], atol=1e-6)                            # clear frames untouched
    assert got.max() < 1.0
    spatial, _ = highres_dynamic_from_array(hd, "cube", not_valid_options="spatial", cloud=CLOUD, **kwargs)
    assert spatial.max() < 1.0 and np.isfinite(spatial).all()


def test_the_cloud_rule_is_the_one_given():
    hd = cloudy_highres(30, seed=0)
    strict, _ = highres_dynamic_from_array(hd, "cube", n_context=10, not_valid_options="temporal",
                                           cloud=(0.95, 100.0))                       # 90 % < 95 %: no cloud at all
    assert strict[4, 0, 5, 5] == pytest.approx(1.6)


def test_an_array_with_no_cloud_channel_is_refused():
    hd = highres(30, 0)[:, :, :4, :]
    with pytest.raises(ValueError, match="no cloud channel"):
        highres_dynamic_from_array(hd, "cube", n_context=10, not_valid_options="spatial", cloud=CLOUD)
    with pytest.raises(ValueError, match="needs cloud"):
        highres_dynamic_from_array(highres(30, 0), "cube", n_context=10, not_valid_options="spatial")
    with pytest.raises(ValueError, match="n_context"):
        highres_dynamic_from_array(highres(30, 0), "cube", not_valid_options="temporal", cloud=CLOUD)


# ------------------------------------------------------------------ preprocessing and dataloader, end to end

@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    """Cubes with clouds in the even frames, preprocessed with the option off, spatial and temporal."""
    root = tmp_path_factory.mktemp("not_valid")
    train = root / "raw" / "train"
    seed = 0
    for tile in range(3):
        for cube in range(2):
            write_cube(train / f"tile{tile}" / f"cube{tile}{cube}.npz", n_frames=30, seed=seed,
                       highresdynamic=cloudy_highres(30, seed))
            seed += 1
    out = {"raw": train, "cubes": sorted(train.rglob("*.npz"))}
    for option in ("none", "spatial", "temporal"):
        folder = root / f"pre_{option}"
        run_script("src/dataset/preprocessing.py", "--force", "--set",
                   f"paths.raw_dir={train}", f"paths.preprocessed_dir={folder}", "preprocessing.limit=0",
                   "preprocessing.val_frac=0.34", "preprocessing.workers=1",
                   f"preprocessing.not_valid_options={option}")
        out[option] = folder
    return out


def first_cube_rows(folder: Path, cube: Path):
    """The array of the images of the autoencoder and the row of the first frame of `cube`."""
    manifest = json.loads((folder / "manifest.json").read_text())
    for tag, entry in manifest.items():
        row = 0
        for c in entry["cubes"]:
            if Path(c["path"]) == cube:
                return np.load(folder / f"{tag}.npy", mmap_mode="r"), row, c["frames"], entry
            row += len(c["frames"])
    raise AssertionError(f"{cube} is in no split of {folder}")


def test_the_dataset_records_the_option(processed):
    off = json.loads((processed["none"] / "dataset.json").read_text())
    assert off["preprocessing"]["not_valid_options"] is None and "not_valid" not in off
    stats = json.loads((processed["none"] / "stats.json").read_text())
    assert "not_valid_options" not in stats                         # the default dataset keeps its files
    for option in ("spatial", "temporal"):
        folder = processed[option]
        info = json.loads((folder / "dataset.json").read_text())
        assert info["preprocessing"]["not_valid_options"] == option
        assert info["not_valid"] == {"options": option, "cloud_prob_threshold": 0.2, "cloud_prob_scale": 100.0}
        stats = json.loads((folder / "stats.json").read_text())
        assert stats["not_valid_options"] == option and stats["not_valid_cloud_prob_threshold"] == 0.2
        manifest = json.loads((folder / "manifest.json").read_text())
        assert all(e["not_valid_options"] == option for e in manifest.values())
        # 12.5 % of the pixel-instants are cloud (top quarter, every even frame)
        fill = next(iter(manifest.values()))["spatial_fill"]
        assert fill["not_valid"] > 0 and fill["not_valid_left"] == 0
    # only the images change: the statistics and the cubes kept are those of the default
    base = json.loads((processed["none"] / "stats.json").read_text())["stats"]["10"]
    for option in ("spatial", "temporal"):
        got = json.loads((processed[option] / "stats.json").read_text())["stats"]["10"]
        assert got["lo"] == base["lo"] and got["hi"] == base["hi"]


def test_the_images_of_the_autoencoder_have_the_clouds_filled(processed):
    cube = processed["cubes"][0]
    stats = json.loads((processed["none"] / "stats.json").read_text())["stats"]["10"]
    lo, hi = stats["lo"][0], stats["hi"][0]
    raw = np.load(cube)["highresdynamic"]
    to_norm = lambda v: float(np.clip(2.0 * (v - lo) / (hi - lo) - 1.0, -1, 1))   # noqa: E731

    arr, row, frames, _ = first_cube_rows(processed["none"], cube)
    assert float(arr[row + frames.index(4), 0, 5, 5]) == pytest.approx(to_norm(1.6), abs=2e-3)   # cloud kept

    arr, row, frames, entry = first_cube_rows(processed["temporal"], cube)
    assert entry["not_valid_options"] == "temporal"
    for t in (2, 4, 6, 8):                                      # cloudy frames, neighbours clear
        expected = to_norm((raw[5, 5, 0, t - 1] + raw[5, 5, 0, t + 1]) / 2)
        assert float(arr[row + frames.index(t), 0, 5, 5]) == pytest.approx(expected, abs=3e-3)
    assert float(arr[row + frames.index(3), 0, 5, 5]) == pytest.approx(to_norm(raw[5, 5, 0, 3]), abs=2e-3)
    assert np.isfinite(np.asarray(arr)).all()

    arr, row, frames, _ = first_cube_rows(processed["spatial"], cube)
    cloudy = np.asarray(arr[row + frames.index(4), 0, :CLOUD_ROWS])
    assert cloudy.max() < to_norm(1.6) - 0.05                   # no longer the saturated cloud
    # spatial: every pixel of the cloud takes the value of the clear row below it
    below = np.asarray(arr[row + frames.index(4), 0, CLOUD_ROWS + 1])
    np.testing.assert_allclose(cloudy[0, 10:100], below[10:100], atol=5e-3)


def make_module(processed, folder_key, option, **extra):
    folder = processed[folder_key]
    return S2TemporalDataModule(
        data_root=str(processed["raw"]), dataset_json=str(folder / "dataset.json"),
        stats_json=str(folder / "stats.json"), cond_stats_json=str(folder / "cond_stats.json"),
        not_valid_options=option, T=30, noise_image_num=20, batch_size=1, num_workers=0,
        persistent_workers=False, pin_memory=False, drop_last=False, dtype=torch.float32,
        do_hflip=False, **extra)


def test_the_dataloader_fills_the_clouds_like_the_preprocessing(processed):
    cube = processed["cubes"][0]
    arrays = {}
    for key, option in (("none", None), ("temporal", "temporal")):
        dm = make_module(processed, key, option)
        dm.setup("fit")
        ds = next(d for d in (dm.train_dataset, dm.val_dataset) if cube in d.files)
        arrays[key] = ds[ds.files.index(cube)]["imgs"]
        assert ds.not_valid_options == option
    on, off = arrays["temporal"], arrays["none"]
    assert float(off[4, 0, 5, 5]) > float(on[4, 0, 5, 5])       # the cloud is gone only with the option
    torch.testing.assert_close(on[4], (on[3] + on[5]) / 2, atol=1e-5, rtol=0)   # linear in t: exact
    torch.testing.assert_close(on[3], off[3])                   # the clear frames are not touched
    # the same pixel as the image of the autoencoder
    arr, row, frames, _ = first_cube_rows(processed["temporal"], cube)
    assert float(on[4, 0, 5, 5]) == pytest.approx(float(arr[row + frames.index(4), 0, 5, 5]), abs=3e-3)


def test_the_dataloader_refuses_a_dataset_filled_in_another_way(processed):
    with pytest.raises(RuntimeError, match="not_valid_options"):
        make_module(processed, "temporal", None)._build_splits()
    with pytest.raises(RuntimeError, match="not_valid_options"):
        make_module(processed, "none", "temporal")._build_splits()
    with pytest.raises(RuntimeError, match="not_valid_options"):
        make_module(processed, "temporal", "spatial")._build_splits()
    with pytest.raises(RuntimeError, match="cloud probability"):
        make_module(processed, "temporal", "temporal", cloud_prob_threshold=0.5)._build_splits()
    make_module(processed, "temporal", "temporal")._build_splits()     # the matching one is accepted


# ------------------------------------------------------------------ test cubes (two files)

def test_the_test_cubes_are_filled_from_the_cloud_channel_of_each_file(tmp_path):
    make_earthnet(tmp_path)
    test_dir = tmp_path / "raw" / "iid_test_split"
    (virtual, ctx, tgt), *_ = list_test_pairs(test_dir)

    def add_cloud(path, frame):
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["highresdynamic"][:CLOUD_ROWS, :, :4, frame] = 1.6
        arrays["highresdynamic"][:CLOUD_ROWS, :, 4, frame] = 90.0
        np.savez_compressed(path, **arrays)

    add_cloud(ctx, 4)           # frame 4 of the context
    add_cloud(tgt, 0)           # the first frame of the target: frame 10 of the sequence
    add_cloud(tgt, 5)           # frame 15

    common = dict(highres_lo=np.zeros((1, 4, 1, 1), np.float32), highres_hi=np.full((1, 4, 1, 1), 2.0, np.float32),
                  meso_lo=np.zeros(5), meso_hi=np.full(5, 2000.0), static_lo=np.zeros(1),
                  static_hi=np.full(1, 400.0), T=30, n_predict=20, return_paths=True,
                  dtype=torch.float32, resize=32)
    pairs = {str(virtual): (ctx, tgt)}
    off = EarthNetTestDataset([virtual], pairs, **common)[0]["imgs"]
    on = EarthNetTestDataset([virtual], pairs, not_valid_options="temporal", **common)[0]["imgs"]

    assert float(off[4, 0, 2, 2]) == pytest.approx(2 * 1.6 / 2.0 - 1)               # the cloud stays
    torch.testing.assert_close(on[4], (on[3] + on[5]) / 2, atol=1e-5, rtol=0)        # context cloud
    torch.testing.assert_close(on[15], (on[14] + on[16]) / 2, atol=1e-5, rtol=0)     # target cloud
    # the first frame of the target: only the next frame (never the last of the context) fills the cloud
    torch.testing.assert_close(on[10, :, :8], on[11, :, :8], atol=1e-5, rtol=0)      # 32 of 128 rows = 8 of 32
    torch.testing.assert_close(on[3], off[3])
    # the cloud mask of the ENS is a separate thing and does not depend on the option
    masked = EarthNetTestDataset([virtual], pairs, cloud=CLOUD, not_valid_options="temporal", **common)[0]
    assert masked["cloud_mask"].shape == (20, 1, 32, 32)
    assert masked["cloud_mask"][0, 0, :8].eq(0).all() and masked["cloud_mask"][1].eq(1).all()
