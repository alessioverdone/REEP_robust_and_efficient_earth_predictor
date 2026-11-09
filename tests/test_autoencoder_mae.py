"""
The Masked Autoencoder as the first stage (autoencoder.type=mae).

- the model: shapes, the API of the AutoencoderKL it stands in for, the checks of the
  checkpoint it is loaded from;
- the config: the type and the shape of the latent (autoencoder.type, down_ratio,
  latent_channels) and what the diffusion model derives from them;
- the choice of the autoencoder run phase 2 loads (latest / project_name / path), on
  run folders written by hand;
- end to end on the synthetic EarthNet dataset: pretrain run, finetune run from it, and
  phase 2 loading the result. The scripts run as separate processes, as they do for real.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from src.config import CONFIGS_DIR, load_config
from src.model.mae.first_stage import (build_mae_first_stage, load_mae_state_dict,
                                       new_mae_first_stage)
from src.model.mae.models_mae import build_mae
from src.utils.autoencoder_runs import (autoencoder_signature, find_by_project, find_latest,
                                        locate_run, unusable_reason)
from tests.conftest import PROJECT_DIR, run_script, script_env

DEFAULT_YAML = CONFIGS_DIR / "configuration_0.yaml"

# a MAE small enough for a test: 4 bands, 32x32, patch 8 -> latent 4 x 4 x 4
TINY = dict(img_size=32, patch_size=8, in_chans=4, embed_dim=32, depth=2, num_heads=4,
            decoder_embed_dim=32, decoder_depth=1, decoder_num_heads=4, latent_channels=4)
TINY_OVERRIDES = ["autoencoder.type=mae", "autoencoder.down_ratio=8",
                  "autoencoder.mae.embed_dim=32", "autoencoder.mae.depth=2",
                  "autoencoder.mae.num_heads=4", "autoencoder.mae.decoder_embed_dim=32",
                  "autoencoder.mae.decoder_depth=1", "autoencoder.mae.decoder_num_heads=4"]


# ================================== THE MODEL ==================================

def test_the_latent_has_the_shape_of_the_config():
    model = new_mae_first_stage(TINY)
    x = torch.randn(3, 4, 32, 32)
    z = model.encode(x).latent_dist.mean
    assert z.shape == (3, 4, 4, 4)                       # latent_channels x (32 / 8)^2
    assert model.decode(z).sample.shape == x.shape
    assert model.decode(z)[0].shape == x.shape            # the out[0] the loss of phase 2 uses
    assert model.down_ratio == 8 and model.latent_channels == 4


def test_encode_is_deterministic_and_mean_is_the_sample():
    model = new_mae_first_stage(TINY).eval()
    x = torch.randn(2, 4, 32, 32)
    first = model.encode(x).latent_dist
    second = model.encode(x).latent_dist
    assert torch.equal(first.mean, second.mean)
    assert torch.equal(first.mean, first.sample())


def test_unpatchify_inverts_patchify():
    mae = build_mae(TINY)
    x = torch.randn(2, 4, 32, 32)
    assert torch.equal(mae.unpatchify(mae.patchify(x)), x)


def test_the_loss_is_on_the_hidden_patches_or_on_all_of_them():
    mae = build_mae(TINY).eval()
    x = torch.randn(4, 4, 32, 32)
    torch.manual_seed(0)
    hidden, pred, mask = mae(x, mask_ratio=0.75, loss_on_all_patches=False)
    torch.manual_seed(0)
    everything, _, _ = mae(x, mask_ratio=0.75, loss_on_all_patches=True)
    per_patch = ((pred - mae.patchify(x)) ** 2).mean(dim=-1)
    assert mask.sum(dim=1).tolist() == [12] * 4           # 16 patches, 75% hidden
    assert torch.allclose(hidden, (per_patch * mask).sum() / mask.sum())
    assert torch.allclose(everything, per_patch.mean())


def _checkpoint(tmp_path, model, **extra):
    path = tmp_path / "ckpt.pt"
    torch.save({"model_state_dict": model.state_dict(), "epoch": 3,
                "mae_params": dict(model.mae.config), **extra}, path)
    return path


def _first_stage_config(path, **params):
    return OmegaConf.create({"type": "mae", "pretrained_path": str(path),
                             "params": {**{k: v for k, v in TINY.items() if k != "in_chans"},
                                        "in_channels": 4, "mlp_ratio": 4.0, **params}})


def test_first_stage_loads_what_the_training_saved(tmp_path):
    model = new_mae_first_stage(TINY)
    dataset = {"id": "abc", "name": "n"}
    path = _checkpoint(tmp_path, model, stage="finetune", dataset=dataset,
                       scale_factor=0.5, shift_factor=0.1, arch={"type": "mae"})
    loaded, info = build_mae_first_stage(_first_stage_config(path))
    x = torch.randn(2, 4, 32, 32)
    assert torch.allclose(loaded.encode(x).latent_dist.mean, model.eval().encode(x).latent_dist.mean)
    assert info["down_ratio"] == 8 and info["latent_channels"] == 4
    assert info["dataset"] == dataset and info["scale_factor"] == 0.5 and info["shift_factor"] == 0.1
    # the weights come out the same with and without the 'mae.' prefix of the wrapper
    state, _ = load_mae_state_dict(path)
    assert not any(k.startswith("mae.") for k in state)


def test_first_stage_refuses_a_pretrain_only_checkpoint(tmp_path):
    path = _checkpoint(tmp_path, new_mae_first_stage(TINY), stage="pretrain")
    with pytest.raises(ValueError, match="solo pretrain"):
        build_mae_first_stage(_first_stage_config(path))


def test_first_stage_refuses_other_hyperparameters_than_the_checkpoint(tmp_path):
    path = _checkpoint(tmp_path, new_mae_first_stage(TINY), stage="finetune")
    with pytest.raises(ValueError, match="num_heads"):
        build_mae_first_stage(_first_stage_config(path, num_heads=2))


def test_first_stage_refuses_a_vae_checkpoint(tmp_path):
    path = _checkpoint(tmp_path, new_mae_first_stage(TINY), stage="finetune", arch={"type": "vae"})
    with pytest.raises(ValueError, match="tipo 'vae'"):
        build_mae_first_stage(_first_stage_config(path))


# ================================== THE CONFIG ==================================

def test_the_vae_is_the_default():
    cfg = load_config(DEFAULT_YAML)
    fs = cfg.diffusion.first_stage_config
    assert cfg.autoencoder.type == fs.type == "vae"
    assert cfg.diffusion.network_config.params.vae_down_ratio == cfg.autoencoder.down_ratio == 4


def test_the_mae_sets_the_latent_the_dit_works_on():
    cfg = load_config(DEFAULT_YAML, overrides=["autoencoder.type=mae", "autoencoder.down_ratio=8",
                                               "autoencoder.latent_channels=6"])
    dit = cfg.diffusion.network_config.params
    fs = cfg.diffusion.first_stage_config
    assert fs.type == "mae" and fs.params.patch_size == 8 and fs.params.latent_channels == 6
    assert dit.in_channels == 6 and dit.vae_down_ratio == 8
    assert dit.input_size == cfg.data.params.resize // 8


def test_the_type_can_follow_a_later_source():
    """A yaml with the VAE followed by an override asking for the MAE ends up with the MAE."""
    cfg = load_config(DEFAULT_YAML, overrides=["autoencoder.type=mae"])
    assert cfg.diffusion.first_stage_config.type == "mae"
    assert load_config(DEFAULT_YAML, overrides=["autoencoder.type=mae", "autoencoder.type=vae"]
                       ).diffusion.first_stage_config.type == "vae"


@pytest.mark.parametrize("overrides, message", [
    (["autoencoder.down_ratio=8"], "block_out_channels"),
    (["autoencoder.type=mae", "autoencoder.mae.embed_dim=510"], "multiple of 4"),
    (["autoencoder.type=mae", "autoencoder.mae.num_heads=7"], "not divisible"),
    (["autoencoder.type=mae", "autoencoder.mae.mask_ratio=1.0"], "mask_ratio"),
    (["autoencoder.type=mae", "autoencoder.mae.stage=pretrain", "autoencoder.mae.mask_ratio=0"],
     "nothing to"),
    (["autoencoder.type=mae", "diffusion.first_stage_config.type=vae"], "derivato"),
])
def test_incoherent_autoencoder_options_are_refused(overrides, message):
    with pytest.raises(ValueError, match=message):
        load_config(DEFAULT_YAML, overrides=overrides)


# ================================ THE RUN FOLDERS ================================

def write_run(outputs: Path, name: str, overrides: list, *, status="completed", project="p",
              dataset_id="d1", resolution=128, checkpoint=True) -> Path:
    """An autoencoder run folder as run_autoencoder_train.py leaves it (without the weights' content)."""
    cfg = OmegaConf.to_container(load_config(DEFAULT_YAML, overrides=overrides), resolve=True)
    run = outputs / name
    (run / "artifacts").mkdir(parents=True)
    (run / "checkpoints").mkdir()
    (run / "artifacts" / "config.json").write_text(json.dumps(cfg))
    (run / "artifacts" / "training_info.json").write_text(json.dumps({
        "run": {"status": status, "project_name": project},
        "dataset": {"identity": {"id": dataset_id, "name": "x"},
                    "training_resolution": [resolution, resolution]}}))
    if checkpoint:
        (run / "checkpoints" / "best.pt").write_bytes(b"x")
    return run


@pytest.fixture
def outputs(tmp_path):
    return tmp_path / "autoencoder"


def signature_of(overrides):
    cfg = load_config(DEFAULT_YAML, overrides=overrides)
    return autoencoder_signature(OmegaConf.to_container(cfg.autoencoder, resolve=True),
                                 cfg.data.params.n_channels)


def test_latest_is_the_newest_completed_run_of_the_same_autoencoder(outputs):
    mae = TINY_OVERRIDES + ["autoencoder.mae.stage=finetune"]
    write_run(outputs, "2026-01-01", mae)
    write_run(outputs, "2026-01-02", mae)
    write_run(outputs, "2026-01-03", mae, status="running")        # not finished
    write_run(outputs, "2026-01-04", [])                           # a VAE
    write_run(outputs, "2026-01-05", TINY_OVERRIDES)               # a MAE pretrain
    write_run(outputs, "2026-01-06", mae, dataset_id="other")
    write_run(outputs, "2026-01-07", mae + ["autoencoder.mae.depth=4"])
    run, skipped = find_latest(outputs, signature_of(mae), "d1", 128)
    assert run["dir"].name == "2026-01-02"
    reasons = dict(skipped)
    assert "not completed" in reasons["2026-01-03"]
    assert "autoencoder type vae" in reasons["2026-01-04"]
    assert "pretrain" in reasons["2026-01-05"]
    assert "dataset id other" in reasons["2026-01-06"]
    assert "depth=4" in reasons["2026-01-07"]


def test_latest_of_the_vae_never_takes_a_mae(outputs):
    write_run(outputs, "2026-01-01", TINY_OVERRIDES + ["autoencoder.mae.stage=finetune"])
    run, skipped = find_latest(outputs, signature_of([]), "d1", 128)
    assert run is None and "autoencoder type mae" in skipped[0][1]


def test_a_vae_run_saved_before_the_type_existed_is_a_vae(outputs):
    run = write_run(outputs, "2026-01-01", [])
    config = json.loads((run / "artifacts" / "config.json").read_text())
    for key in ("type", "down_ratio", "mae"):
        config["autoencoder"].pop(key)
    (run / "artifacts" / "config.json").write_text(json.dumps(config))
    found, _ = find_latest(outputs, signature_of([]), "d1", 128)
    assert found["dir"].name == "2026-01-01"


def test_a_missing_checkpoint_makes_a_run_unusable(outputs):
    write_run(outputs, "2026-01-01", [], checkpoint=False)
    run, skipped = find_latest(outputs, signature_of([]), "d1", 128)
    assert run is None and "best.pt" in skipped[0][1]


def test_project_name_takes_the_newest_usable_run_of_that_name(outputs):
    write_run(outputs, "2026-01-01", [], project="mine")
    write_run(outputs, "2026-01-02", [], project="mine")
    write_run(outputs, "2026-01-03", [], project="mine", status="failed")
    write_run(outputs, "2026-01-04", [], project="other")
    run, skipped = find_by_project(outputs, "mine")
    assert run["dir"].name == "2026-01-02" and len(skipped) == 1
    assert find_by_project(outputs, "nobody")[0] is None


def test_a_path_to_a_run_makes_the_run_decide_the_first_stage(outputs):
    """The config says VAE, the run is a MAE: the DiT works on the latent of the MAE."""
    run = write_run(outputs, "2026-01-01", TINY_OVERRIDES + ["autoencoder.mae.stage=finetune",
                                                              "autoencoder.latent_channels=6"])
    assert locate_run(run / "checkpoints" / "best.pt") == run
    for path in (run, run / "checkpoints" / "best.pt"):
        cfg = load_config(DEFAULT_YAML, overrides=[
            f"paths.outputs_dir={outputs.parent}",
            f"diffusion.first_stage_config.pretrained_path={path}"])
        fs = cfg.diffusion.first_stage_config
        assert cfg.autoencoder.type == "vae" and fs.type == "mae" and fs.run_dir
        assert fs.params.patch_size == 8 and fs.params.latent_channels == 6
        assert cfg.diffusion.network_config.params.in_channels == 6
        assert cfg.diffusion.network_config.params.vae_down_ratio == 8


def test_a_project_name_makes_the_run_decide_too(outputs):
    write_run(outputs, "2026-01-01", TINY_OVERRIDES + ["autoencoder.mae.stage=finetune"], project="m")
    cfg = load_config(DEFAULT_YAML, overrides=[
        f"paths.outputs_dir={outputs.parent}", "diffusion.first_stage_config.project_name=m"])
    assert cfg.diffusion.first_stage_config.type == "mae"
    assert cfg.diffusion.network_config.params.vae_down_ratio == 8


def test_the_path_wins_over_the_project_name(outputs):
    mae = write_run(outputs, "2026-01-01", TINY_OVERRIDES + ["autoencoder.mae.stage=finetune"], project="m")
    write_run(outputs, "2026-01-02", [], project="m")
    cfg = load_config(DEFAULT_YAML, overrides=[
        f"paths.outputs_dir={outputs.parent}", "diffusion.first_stage_config.project_name=m",
        f"diffusion.first_stage_config.pretrained_path={mae}"])
    assert cfg.diffusion.first_stage_config.type == "mae"


def test_a_checkpoint_outside_a_run_follows_the_autoencoder_section(tmp_path):
    promoted = tmp_path / "vae_best.pth"
    promoted.write_bytes(b"x")
    cfg = load_config(DEFAULT_YAML, overrides=[f"diffusion.first_stage_config.pretrained_path={promoted}"])
    assert cfg.diffusion.first_stage_config.run_dir is None
    assert cfg.diffusion.first_stage_config.type == "vae"


def test_the_pretrain_run_is_not_a_first_stage(outputs):
    run = write_run(outputs, "2026-01-01", TINY_OVERRIDES)
    from src.utils.autoencoder_runs import read_run
    assert "pretrain" in unusable_reason(read_run(run))


# ================================ END TO END ================================

@pytest.fixture(scope="module")
def dataset(tmp_path_factory) -> dict:
    """The synthetic EarthNet dataset with the .npy files of the autoencoder (the shared fixture stops at the statistics)."""
    from tests.earthnet_fixtures import make_earthnet

    root = tmp_path_factory.mktemp("mae_earthnet")
    raw_train = make_earthnet(root)
    overrides = [f"paths.raw_dir={raw_train}", f"paths.preprocessed_dir={root / 'preprocessed'}",
                 f"paths.outputs_dir={root / 'outputs'}", "preprocessing.limit=0",
                 "preprocessing.val_frac=0.34", "preprocessing.workers=1"]
    run_script("src/dataset/preprocessing.py", "--force", "--set", *overrides)
    return {"root": root, "overrides": overrides}


def train(dataset, name, *extra) -> Path:
    outputs = dataset["root"] / "outputs" / "autoencoder"
    before = set(outputs.glob("*")) if outputs.is_dir() else set()
    run_script("src/scripts/run_autoencoder_train.py", "--project_name", name, "--set",
               *dataset["overrides"], *TINY_OVERRIDES, "autoencoder.batch_size=8",
               "autoencoder.num_workers=0", "autoencoder.n_recon_examples=2",
               "autoencoder.scale_factor_batches=2", "autoencoder.mae.warmup_epochs=0.5", *extra)
    (run,) = set(outputs.glob("*")) - before
    return run


@pytest.fixture(scope="module")
def runs(dataset) -> dict:
    pretrain = train(dataset, "mae_pretrain", "autoencoder.mae.stage=pretrain",
                     "autoencoder.num_epochs=2")
    finetune = train(dataset, "mae_finetune", "autoencoder.mae.stage=finetune",
                     f"autoencoder.mae.init_from={pretrain}", "autoencoder.num_epochs=3",
                     "autoencoder.mae.mask_ramp_epochs=2", "autoencoder.mae.lr=1e-3")
    return {"pretrain": pretrain, "finetune": finetune}


def history(run: Path) -> list:
    import csv
    with open(run / "artifacts" / "history.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_pretrain_keeps_the_mask_and_picks_the_best_by_the_masked_loss(runs):
    rows = history(runs["pretrain"])
    assert [float(r["mask_ratio"]) for r in rows] == [0.75, 0.75]
    info = json.loads((runs["pretrain"] / "artifacts" / "training_info.json").read_text())
    assert info["run"]["status"] == "completed"
    assert info["training"]["stage"] == "pretrain"
    assert info["metrics"]["selection_criterion"] == "val_masked_loss"
    ckpt = torch.load(runs["pretrain"] / "checkpoints" / "best.pt", map_location="cpu",
                      weights_only=False)
    assert ckpt["stage"] == "pretrain" and ckpt["arch"]["type"] == "mae"
    assert "scale_factor" not in ckpt                      # not a first stage: nothing measured


def test_finetune_takes_the_mask_to_zero_and_measures_the_latents(runs):
    rows = history(runs["finetune"])
    assert [round(float(r["mask_ratio"]), 3) for r in rows] == [0.75, 0.375, 0.0]
    info = json.loads((runs["finetune"] / "artifacts" / "training_info.json").read_text())
    assert info["training"]["init_from"].endswith(runs["pretrain"].name)
    assert info["metrics"]["selection_criterion"] == "val_loss"
    ckpt = torch.load(runs["finetune"] / "checkpoints" / "best.pt", map_location="cpu",
                      weights_only=False)
    assert ckpt["stage"] == "finetune"
    assert ckpt["scale_factor"] > 0 and len(ckpt["latent_stats"]["per_channel"]["mean"]) == 4
    assert ckpt["mae_params"]["patch_size"] == 8 and ckpt["arch"]["down_ratio"] == 8


def test_finetune_starts_from_the_weights_of_the_pretrain(runs):
    """Epoch 1 of the finetune already starts well below the loss of an untrained model."""
    first = float(history(runs["finetune"])[0]["train_loss"])
    pretrain = float(history(runs["pretrain"])[-1]["train_loss"])
    assert first < 2 * pretrain                            # same order, not the loss of random weights


def test_finetune_refuses_weights_of_another_mae(dataset, runs):
    result = subprocess.run(
        [sys.executable, "src/scripts/run_autoencoder_train.py", "--set", *dataset["overrides"],
         *TINY_OVERRIDES, "autoencoder.mae.depth=4", "autoencoder.mae.stage=finetune",
         f"autoencoder.mae.init_from={runs['pretrain']}", "autoencoder.num_epochs=1",
         "autoencoder.num_workers=0"],
        cwd=PROJECT_DIR, env=script_env(), capture_output=True, text=True, timeout=600)
    assert result.returncode != 0
    assert "different MAE" in result.stdout + result.stderr


def test_phase_2_latest_loads_the_finetune_and_skips_the_pretrain(dataset, runs):
    from accelerate import PartialState

    from src.model import diffusion_utils as du

    PartialState()
    cfg = load_config(DEFAULT_YAML, overrides=dataset["overrides"] + TINY_OVERRIDES)
    path = du.resolve_first_stage_path(cfg)
    assert Path(path).parent.parent.name == runs["finetune"].name
    model, info = du.build_first_stage_model(cfg.diffusion.first_stage_config)
    assert type(model).__name__ == "MAEFirstStage"
    assert info["down_ratio"] == 8 and info["latent_channels"] == 4
    assert info["scale_factor"] > 0 and info["dataset"]["id"]
    du.check_first_stage_dataset(cfg, info)
    du.resolve_latent_normalization(cfg, info)             # scale / shift taken from the run
    assert cfg.diffusion.scale_factor == pytest.approx(info["scale_factor"])


def test_phase_2_does_not_take_a_vae_for_the_mae_and_says_why(dataset, runs):
    from accelerate import PartialState

    from src.model import diffusion_utils as du

    PartialState()
    cfg = load_config(DEFAULT_YAML, overrides=dataset["overrides"])      # autoencoder.type=vae
    with pytest.raises(FileNotFoundError, match="autoencoder type mae, not vae"):
        du.resolve_first_stage_path(cfg)


def test_phase_2_loads_the_run_it_is_pointed_at(dataset, runs):
    from accelerate import PartialState

    from src.model import diffusion_utils as du

    PartialState()
    cfg = load_config(DEFAULT_YAML, overrides=dataset["overrides"] + [
        f"diffusion.first_stage_config.pretrained_path={runs['finetune']}"])
    assert cfg.autoencoder.type == "vae" and cfg.diffusion.first_stage_config.type == "mae"
    du.resolve_first_stage_path(cfg)
    model, _ = du.build_first_stage_model(cfg.diffusion.first_stage_config)
    assert type(model).__name__ == "MAEFirstStage"
    # the pretrain is refused even when it is named
    cfg = load_config(DEFAULT_YAML, overrides=dataset["overrides"] + [
        f"diffusion.first_stage_config.pretrained_path={runs['pretrain']}"])
    du.resolve_first_stage_path(cfg)
    with pytest.raises(ValueError, match="solo pretrain"):
        du.build_first_stage_model(cfg.diffusion.first_stage_config)


def test_the_visualization_loads_the_mae_of_a_run(dataset, runs):
    sys.path.insert(0, str(PROJECT_DIR / "src" / "scripts"))
    sys.path.insert(0, str(PROJECT_DIR / "src" / "model"))
    import inference_visualization as viz

    from src.config import load_saved_config

    cfg = load_saved_config(runs["finetune"] / "artifacts" / "config.yaml")
    model, info = viz.load_ae(cfg, runs["finetune"] / "checkpoints" / "best.pt", torch.device("cpu"))
    assert type(model).__name__ == "MAEFirstStage" and info["epoch"] is not None
    x = torch.randn(1, 4, 32, 32)
    assert model.decode(model.encode(x).latent_dist.mean).sample.shape == x.shape
