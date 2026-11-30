"""
The cloud-free pixels in the autoencoder pipeline.

- preprocessing.stats_pixels: the normalization statistics on every pixel or only on the
  cloud-free ones (and the folder name that follows);
- the cloud-free mask of the images (src/dataset/valid_mask.py): built from the original
  cubes, aligned with the rows of the .npy files, reused when it is already there;
- autoencoder.loss_pixels: the loss of the VAE and of the MAE on every pixel or only on the
  cloud-free ones, unit tests of the two losses and end to end runs of both;
- evaluate_ae_ens_emd.py: the replacement of the cloudy pixels by the median and a run of
  the script on a trained autoencoder.

The synthetic cubes (tests/earthnet_fixtures.py) get a cloud: in every even frame the top
quarter of the image has cloud probability 90 % and a reflectance of 1.6, beyond the natural
range, so that it shows in the quantiles of the normalization.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import CONFIGS_DIR, load_config
from src.dataset.S2FlatDataset import S2FlatDataset, make_dataloaders
from src.dataset.valid_mask import ensure_valid_mask, manifest_cubes, resize_valid, valid_mask_path
from src.model.autoencoder_utils import reconstruction_loss_fn
from src.model.mae.models_mae import build_mae
from tests.conftest import PROJECT_DIR, run_script
from tests.earthnet_fixtures import HW, highres, write_cube

DEFAULT_YAML = CONFIGS_DIR / "configuration_0.yaml"
CLOUD_ROWS = 32                       # the top quarter of the 128 rows is cloudy
THRESHOLD, SCALE = 0.20, 100.0        # ens.cloud_prob_threshold / cloud_prob_scale defaults

TINY_MAE = ["autoencoder.type=mae", "autoencoder.down_ratio=8", "autoencoder.mae.embed_dim=32",
            "autoencoder.mae.depth=2", "autoencoder.mae.num_heads=4",
            "autoencoder.mae.decoder_embed_dim=32", "autoencoder.mae.decoder_depth=1",
            "autoencoder.mae.decoder_num_heads=4"]
# a VAE of two blocks (compression 2) on 32x32 images: fast on a CPU
TINY_VAE = ["autoencoder.block_out_channels=[8,16]", "autoencoder.down_ratio=2",
            "autoencoder.layers_per_block=1", "autoencoder.norm_num_groups=4",
            "data.params.resize=32"]
FAST = ["autoencoder.batch_size=8", "autoencoder.num_workers=0", "autoencoder.n_recon_examples=2",
        "autoencoder.scale_factor_batches=2"]


def cloudy_highres(n_frames: int, seed: int) -> np.ndarray:
    """highres() with a cloud in the top quarter of every even frame."""
    x = highres(n_frames, seed)
    for t in range(0, n_frames, 2):
        x[:CLOUD_ROWS, :, :4, t] = 1.6
        x[:CLOUD_ROWS, :, 4, t] = 90.0
    return x


def is_valid_frame(t: int) -> np.ndarray:
    """The expected mask of frame t, (128, 128) bool."""
    valid = np.ones((HW, HW), dtype=bool)
    if t % 2 == 0:
        valid[:CLOUD_ROWS] = False
    return valid


# ================================== THE DATASET ==================================

@pytest.fixture(scope="module")
def raw(tmp_path_factory) -> dict:
    """Cubes with clouds, preprocessed twice: statistics on every pixel and on the cloud-free ones."""
    root = tmp_path_factory.mktemp("valid_pixels")
    train = root / "raw" / "train"
    seed = 0
    for tile in range(3):
        for cube in range(2):
            write_cube(train / f"tile{tile}" / f"cube{tile}{cube}.npz", n_frames=30, seed=seed,
                       highresdynamic=cloudy_highres(30, seed))
            seed += 1

    def preprocess(name, *extra):
        overrides = [f"paths.raw_dir={train}", f"paths.preprocessed_dir={root / name}",
                     f"paths.outputs_dir={root / 'outputs'}", "preprocessing.limit=0",
                     "preprocessing.val_frac=0.34", "preprocessing.workers=1", *extra]
        run_script("src/dataset/preprocessing.py", "--force", "--set", *overrides)
        return overrides

    return {"root": root,
            "all": preprocess("pre_all"),
            "valid": preprocess("pre_valid", "preprocessing.stats_pixels=valid")}


def stats_of(root: Path, name: str) -> dict:
    return json.loads((root / name / "stats.json").read_text())


# =========================== preprocessing.stats_pixels ===========================

def test_the_folder_name_says_which_statistics_it_holds():
    default = load_config(DEFAULT_YAML).preprocessing
    valid = load_config(DEFAULT_YAML, overrides=["preprocessing.stats_pixels=valid"]).preprocessing
    assert default.stats_pixels == "all" and not default.name.endswith("_valid")
    assert valid.name == default.name + "_valid"


def test_statistics_on_the_valid_pixels_leave_the_clouds_out_of_the_quantiles(raw):
    every = stats_of(raw["root"], "pre_all")
    clear = stats_of(raw["root"], "pre_valid")
    assert every["stats_pixels"] == "all" and clear["stats_pixels"] == "valid"
    all_t, valid_t = every["stats"]["10"], clear["stats"]["10"]

    # 12.5 % of the pixel-instants are cloud at 1.6: the quantile q95 is the cloud
    assert all(hi > 1.5 for hi in all_t["hi"])
    # without them the scale goes back to the natural reflectance range
    assert valid_t["hi"] == [1.0] * 4 and valid_t["lo"] == [0.0] * 4
    assert all(q < 1.0 for q in valid_t["q95"])

    # the clouds left out are counted, in the new mode only (the old statistics keep their keys)
    assert "n_cloud_excluded_px" not in all_t
    assert all(n > 0 for n in valid_t["n_cloud_excluded_px"])
    excluded = valid_t["n_cloud_excluded_px"][0]
    seen = excluded + valid_t["n_valid_px"][0] + valid_t["n_nonfinite_px"][0]
    assert excluded / seen == pytest.approx(0.125, abs=0.01)
    assert valid_t["cloud_prob_threshold"] == THRESHOLD and valid_t["cloud_prob_scale"] == SCALE


def test_the_statistics_are_the_only_thing_that_changes(raw):
    """Same cubes, same instants, same rows: the clouds stay in the images."""
    a, b = (json.loads((raw["root"] / name / "dataset.json").read_text())
            for name in ("pre_all", "pre_valid"))
    assert a["splits"] == b["splits"]
    assert a["id"] != b["id"]                                  # another normalization
    assert stats_of(raw["root"], "pre_all")["keep_map"] == stats_of(raw["root"], "pre_valid")["keep_map"]
    shapes = [np.load(raw["root"] / name / "train_T10.npy", mmap_mode="r").shape
              for name in ("pre_all", "pre_valid")]
    assert shapes[0] == shapes[1]


# ================================= THE VALID MASK =================================

def test_the_mask_marks_the_cloud_free_pixels_row_by_row(raw):
    pre = raw["root"] / "pre_all"
    for split, workers in (("train", 1), ("val", 2)):          # in process and in a pool
        npy = pre / f"{split}_T10.npy"
        path = ensure_valid_mask(npy, pre / "manifest.json", THRESHOLD, SCALE, workers=workers)
        assert path == valid_mask_path(npy, THRESHOLD, SCALE) and path.name.endswith("thr0.2_scale100.npy")
        mask = np.load(path, mmap_mode="r")
        assert mask.dtype == np.uint8 and mask.shape == (np.load(npy, mmap_mode="r").shape[0], 1, HW, HW)

        row = 0
        for cube in manifest_cubes(pre / "manifest.json", npy):
            for frame in cube["frames"]:
                assert np.array_equal(mask[row, 0] == 1, is_valid_frame(frame)), (cube["path"], frame)
                row += 1
        assert row == mask.shape[0]


def test_a_good_mask_is_reused_and_a_wrong_one_rebuilt(raw):
    pre = raw["root"] / "pre_all"
    npy = pre / "val_T10.npy"
    path = ensure_valid_mask(npy, pre / "manifest.json", THRESHOLD, SCALE)
    stamp = path.stat().st_mtime_ns
    assert ensure_valid_mask(npy, pre / "manifest.json", THRESHOLD, SCALE) == path
    assert path.stat().st_mtime_ns == stamp                    # only opened

    np.save(path, np.zeros((3, 1, HW, HW), dtype=np.uint8))    # not the shape of the images
    ensure_valid_mask(npy, pre / "manifest.json", THRESHOLD, SCALE)
    assert np.load(path, mmap_mode="r").shape[0] == np.load(npy, mmap_mode="r").shape[0]


def test_another_threshold_is_another_mask(raw):
    pre = raw["root"] / "pre_all"
    npy = pre / "val_T10.npy"
    strict = ensure_valid_mask(npy, pre / "manifest.json", 0.95, SCALE)     # 90 % < 95 %: no cloud at all
    assert strict != valid_mask_path(npy, THRESHOLD, SCALE)
    assert np.load(strict, mmap_mode="r").min() == 1


def test_the_dataset_hands_out_the_mask_with_the_image(raw):
    pre = raw["root"] / "pre_all"
    npy, manifest = pre / "train_T10.npy", pre / "manifest.json"
    mask = ensure_valid_mask(npy, manifest, THRESHOLD, SCALE)
    assert set(S2FlatDataset(npy)[0]) == {"tif"}               # no mask asked for
    item = S2FlatDataset(npy, mask_path=mask)[0]
    assert item["valid"].shape == (1, HW, HW) and item["valid"].dtype == torch.float32

    loaders, composition = make_dataloaders(npy, pre / "val_T10.npy", manifest, batch_size=4,
                                            num_workers=0, train_mask_npy=mask,
                                            val_mask_npy=ensure_valid_mask(
                                                pre / "val_T10.npy", manifest, THRESHOLD, SCALE))
    batch = next(iter(loaders["train"]))
    assert batch["tif"].shape == (4, 4, HW, HW) and batch["valid"].shape == (4, 1, HW, HW)

    with pytest.raises(ValueError, match="shape"):             # the mask of another split
        S2FlatDataset(npy, mask_path=ensure_valid_mask(pre / "val_T10.npy", manifest, THRESHOLD, SCALE))


def test_a_resized_pixel_is_valid_only_if_all_its_pixels_are():
    mask = torch.ones(1, 1, 4, 4)
    mask[0, 0, 0, 0] = 0                                       # one cloudy pixel
    small = resize_valid(mask, 2)
    assert small.shape == (1, 1, 2, 2)
    assert small.flatten().tolist() == [0.0, 1.0, 1.0, 1.0]
    assert resize_valid(mask, 4) is mask                       # native size: untouched


# ================================== THE LOSSES ==================================

def test_the_reconstruction_loss_counts_the_valid_pixels_only():
    torch.manual_seed(0)
    recon, target = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    valid = (torch.rand(2, 1, 8, 8) > 0.4).float()

    assert reconstruction_loss_fn(recon, target) == torch.nn.functional.mse_loss(recon, target)
    assert reconstruction_loss_fn(recon, target, torch.ones(2, 1, 8, 8)) == pytest.approx(
        float(torch.nn.functional.mse_loss(recon, target)))

    keep = valid.expand_as(recon).bool()
    expected = ((recon - target) ** 2)[keep].mean()
    assert float(reconstruction_loss_fn(recon, target, valid)) == pytest.approx(float(expected), rel=1e-5)

    # what is in a cloudy pixel is irrelevant, and gets no gradient
    recon.requires_grad_(True)
    spoiled = target.clone()
    spoiled[~keep] += 100.0
    loss = reconstruction_loss_fn(recon, spoiled, valid)
    assert float(loss) == pytest.approx(float(expected), rel=1e-5)
    loss.backward()
    assert torch.all(recon.grad[~keep] == 0)


def test_a_batch_without_a_valid_pixel_has_no_loss_and_no_gradient():
    recon = torch.randn(2, 4, 8, 8, requires_grad=True)
    loss = reconstruction_loss_fn(recon, torch.randn(2, 4, 8, 8), torch.zeros(2, 1, 8, 8))
    loss.backward()
    assert float(loss) == 0.0 and torch.all(recon.grad == 0)


def tiny_mae():
    return build_mae(dict(img_size=16, patch_size=4, in_chans=4, embed_dim=32, depth=1,
                          num_heads=4, decoder_embed_dim=32, decoder_depth=1,
                          decoder_num_heads=4, latent_channels=4))


@pytest.mark.parametrize("on_all_patches", [False, True])
def test_the_mae_loss_counts_the_valid_pixels_of_the_chosen_patches(on_all_patches):
    torch.manual_seed(0)
    mae = tiny_mae()
    imgs = torch.randn(3, 4, 16, 16)
    pred = mae.patchify(torch.randn(3, 4, 16, 16))             # stands for the output of the decoder
    mask = (torch.rand(3, 16) > 0.5).float()                   # the hidden patches
    mask[0, 0] = 1.0                                           # at least one

    # every pixel valid: the same number as without a mask
    ones = torch.ones(3, 1, 16, 16)
    assert float(mae.forward_loss(imgs, pred, mask, on_all_patches, ones)) == pytest.approx(
        float(mae.forward_loss(imgs, pred, mask, on_all_patches)), rel=1e-5)

    # a cloud: its pixels are out, whatever the error there
    valid = torch.ones(3, 1, 16, 16)
    valid[:, :, :6] = 0
    target = mae.patchify(imgs)
    squared = (pred - target) ** 2                             # (N, L, p*p*C)
    weights = mae.patchify(valid.expand(-1, 4, -1, -1))
    chosen = torch.ones(3, 16) if on_all_patches else mask
    expected = (squared * weights).sum(-1).mul(chosen).sum() / weights.sum(-1).mul(chosen).sum()
    assert float(mae.forward_loss(imgs, pred, mask, on_all_patches, valid)) == pytest.approx(
        float(expected), rel=1e-5)

    spoiled_img = mae.unpatchify(pred).clone()                 # a huge error under the cloud
    spoiled_img[:, :, :6] += 1000.0
    assert float(mae.forward_loss(imgs, mae.patchify(spoiled_img), mask, on_all_patches, valid)) == \
        pytest.approx(float(mae.forward_loss(imgs, pred, mask, on_all_patches, valid)), rel=1e-4)


def test_the_mae_forward_takes_the_mask():
    mae = tiny_mae()
    imgs, valid = torch.randn(2, 4, 16, 16), torch.ones(2, 1, 16, 16)
    loss, pred, mask = mae(imgs, mask_ratio=0.5, valid=valid)
    assert loss.ndim == 0 and pred.shape == (2, 16, 4 * 4 * 4) and mask.shape == (2, 16)


# ================================= THE CONFIG =================================

def test_loss_pixels_is_all_by_default_and_checked():
    assert load_config(DEFAULT_YAML).autoencoder.loss_pixels == "all"
    assert load_config(DEFAULT_YAML, overrides=["autoencoder.loss_pixels=valid"]
                       ).autoencoder.loss_pixels == "valid"
    with pytest.raises(ValueError, match="autoencoder.loss_pixels"):
        load_config(DEFAULT_YAML, overrides=["autoencoder.loss_pixels=clear"])
    with pytest.raises(ValueError, match="preprocessing.stats_pixels"):
        load_config(DEFAULT_YAML, overrides=["preprocessing.stats_pixels=clear"])


# ================================ END TO END ================================

def train(raw, name, *extra) -> Path:
    outputs = raw["root"] / "outputs" / "autoencoder"
    before = set(outputs.glob("*")) if outputs.is_dir() else set()
    run_script("src/scripts/run_autoencoder_train.py", "--project_name", name, "--set",
               *raw["all"], *FAST, *extra, timeout=1200)
    (run,) = set(outputs.glob("*")) - before
    return run


def history(run: Path) -> list:
    with open(run / "artifacts" / "history.csv", newline="") as f:
        return list(csv.DictReader(f))


def masks_of(raw) -> list:
    return sorted((raw["root"] / "pre_all").glob("*_valid_thr*.npy"))


@pytest.fixture(scope="module")
def vae_runs(raw) -> dict:
    # the run on every pixel first: it must not build any mask (the tests above built some)
    before = masks_of(raw)
    every = train(raw, "vae_all", *TINY_VAE, "autoencoder.num_epochs=2")
    assert masks_of(raw) == before
    clear = train(raw, "vae_valid", *TINY_VAE, "autoencoder.num_epochs=2",
                  "autoencoder.loss_pixels=valid")
    return {"all": every, "valid": clear}


def test_the_vae_loss_on_every_pixel_is_the_mse_as_before(vae_runs):
    for row in history(vae_runs["all"]):
        assert float(row["train_loss"]) == pytest.approx(float(row["train_mse"]), rel=1e-6)
        assert float(row["val_loss"]) == pytest.approx(float(row["val_mse"]), rel=1e-6)
    info = json.loads((vae_runs["all"] / "artifacts" / "training_info.json").read_text())
    assert info["training"]["loss_pixels"] == "all" and info["training"]["loss"] == "MSE"


def test_the_vae_loss_on_the_valid_pixels_differs_from_the_mse_of_the_image(vae_runs, raw):
    names = {p.name for p in masks_of(raw)}
    assert {"train_T10_valid_thr0.2_scale100.npy", "val_T10_valid_thr0.2_scale100.npy"} <= names
    rows = history(vae_runs["valid"])
    assert len(rows) == 2
    for row in rows:
        assert float(row["train_loss"]) != pytest.approx(float(row["train_mse"]), rel=1e-3)
        assert float(row["val_loss"]) != pytest.approx(float(row["val_mse"]), rel=1e-3)
        assert all(np.isfinite(float(row[k])) for k in ("train_loss", "val_loss", "val_psnr"))

    info = json.loads((vae_runs["valid"] / "artifacts" / "training_info.json").read_text())
    assert info["run"]["status"] == "completed"
    assert info["training"]["loss_pixels"] == "valid" and "cloud-free" in info["training"]["loss"]
    assert info["dataset"]["splits"]["train"]["valid_mask"].endswith("thr0.2_scale100.npy")
    assert info["metrics"]["selection_criterion"] == "val_loss"


@pytest.fixture(scope="module")
def mae_runs(raw) -> dict:
    pretrain = train(raw, "mae_valid_pretrain", *TINY_MAE, "autoencoder.mae.stage=pretrain",
                     "autoencoder.num_epochs=1", "autoencoder.loss_pixels=valid",
                     "autoencoder.mae.warmup_epochs=0.5")
    finetune = train(raw, "mae_valid_finetune", *TINY_MAE, "autoencoder.mae.stage=finetune",
                     f"autoencoder.mae.init_from={pretrain}", "autoencoder.num_epochs=2",
                     "autoencoder.loss_pixels=valid", "autoencoder.mae.mask_ramp_epochs=1",
                     "autoencoder.mae.lr=1e-3", "autoencoder.mae.warmup_epochs=0.5")
    return {"pretrain": pretrain, "finetune": finetune}


def test_the_mae_trains_on_the_valid_pixels_in_both_stages(mae_runs):
    for stage, run in mae_runs.items():
        rows = history(run)
        assert rows and all(np.isfinite(float(r["train_loss"])) for r in rows)
        assert all(np.isfinite(float(r["val_masked_loss"])) for r in rows)
        info = json.loads((run / "artifacts" / "training_info.json").read_text())
        assert info["run"]["status"] == "completed"
        assert info["training"]["loss_pixels"] == "valid" and "cloud-free" in info["training"]["loss"]
        assert info["training"]["stage"] == stage
    # in the finetune the image is reconstructed whole: the loss on the valid pixels is not the MSE
    last = history(mae_runs["finetune"])[-1]
    assert float(last["val_loss"]) != pytest.approx(float(last["val_mse"]), rel=1e-3)


# ====================== evaluate_ae_ens_emd.py: the replacement ======================

sys.path.insert(0, str(PROJECT_DIR / "src" / "scripts"))


def test_the_median_replaces_the_cloudy_instants_of_a_pixel():
    import evaluate_ae_ens_emd as emd

    # T = 5 instants, one band, 1x4 pixels. The columns of `series` are the pixels
    series = torch.tensor([[1., 1., 1., 7.],
                           [2., 2., 2., 8.],
                           [3., 3., 3., 9.],
                           [4., 4., 4., 10.],
                           [5., 5., 5., 11.]]).reshape(5, 1, 1, 4)
    valid = torch.tensor([[1, 1, 0, 0],
                          [1, 1, 0, 0],
                          [0, 0, 0, 0],
                          [1, 1, 0, 0],
                          [0, 1, 0, 0]], dtype=torch.bool).reshape(5, 1, 1, 4)
    filled, replaced, left = emd.median_fill(series, valid)

    # pixel 0: valid 1, 2, 4 -> median 2, to the cloudy instants 2 and 4
    assert filled[:, 0, 0, 0].tolist() == [1., 2., 2., 4., 2.]
    # pixel 1: valid 1, 2, 4, 5 -> the mean of the two in the middle, 3
    assert filled[:, 0, 0, 1].tolist() == [1., 2., 3., 4., 5.]
    # pixel 2 is cloudy at every instant and pixel 3 too: both are left as they were
    assert torch.equal(filled[:, 0, 0, 2:], series[:, 0, 0, 2:])
    assert replaced == 2 + 1 and left == 5 + 5
    assert filled.shape == series.shape and torch.isfinite(filled).all()


def test_the_median_is_taken_band_by_band_and_valid_pixels_are_untouched():
    import evaluate_ae_ens_emd as emd

    torch.manual_seed(0)
    target = torch.randn(6, 4, 5, 5)
    valid = torch.rand(6, 1, 5, 5) > 0.4
    valid[:3] = True                                           # every pixel has valid instants
    filled, replaced, left = emd.median_fill(target, valid)

    assert left == 0 and replaced == int((~valid).sum())
    assert torch.equal(filled[valid.expand_as(target)], target[valid.expand_as(target)])
    for c in range(4):
        for y, x in ((0, 0), (2, 3), (4, 4)):
            ok = valid[:, 0, y, x]
            if (~ok).any():
                np.testing.assert_allclose(filled[~ok, c, y, x].numpy(),
                                           np.median(target[ok, c, y, x].numpy()), atol=1e-6)


# ============ evaluate_ae_ens_emd.py on a trained autoencoder ============

def test_the_script_reports_the_effect_on_the_ens_of_the_autoencoder(vae_runs, raw):
    run = vae_runs["all"]
    run_script("src/scripts/evaluate_ae_ens_emd.py", "--model", str(run), "--split", "val",
               "--max-cubes", "2", "--batch-size", "2", "--num-workers", "0", "--device", "cpu",
               timeout=1200)
    stats = run / "results" / "statistics"
    (json_path,) = stats.glob("metrics_results_medianfill_val_K_1_first2.json")
    payload = json.loads(json_path.read_text())

    assert payload["run"]["n_cubes"] == 2 and payload["scoring"]["oracle"]
    # the synthetic cloud covers 12.5 % of the pixel-instants of the target frames
    assert payload["fill"]["cloudy_fraction"] == pytest.approx(0.125, abs=0.03)
    assert payload["fill"]["replaced"] > 0 and payload["fill"]["left_as_they_were"] == 0

    aggregate = payload["aggregate"]
    assert set(aggregate) == {"baseline", "median_fill", "delta"}
    for variant in ("baseline", "median_fill"):
        assert aggregate[variant]["ENS"] is not None and 0 <= aggregate[variant]["ENS"] <= 1
    assert aggregate["delta"]["EMD"] == pytest.approx(
        aggregate["median_fill"]["EMD"] - aggregate["baseline"]["EMD"])

    with open(json_path.with_suffix(".csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    assert sorted({r["variant"] for r in rows}) == ["baseline", "median_fill"]
    assert len(rows) == 4                                       # 2 cubes x 2 versions

    # without the baseline: half the work and no differences
    run_script("src/scripts/evaluate_ae_ens_emd.py", "--model", str(run), "--split", "val",
               "--max-cubes", "1", "--batch-size", "1", "--num-workers", "0", "--device", "cpu",
               "--no-baseline", timeout=1200)
    payload = json.loads(next(stats.glob("metrics_results_medianfill_val_K_1_first1.json")).read_text())
    assert set(payload["aggregate"]) == {"median_fill"}
