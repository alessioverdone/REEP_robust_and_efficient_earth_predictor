"""
Ablations of the conditioning of the DiT: diffusion.weather.source = no_meteo,
no_external_conditioning, no_conditioning (WeatherCfg in src/config.py).

What is checked: the flags derived from the source, the network that results from them,
the guider, and that inference cannot be run with another network than the trained one.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from src.config import CONFIGS_DIR, PROJECT_DIR, WeatherCfg, load_config

# the DiT imports `sgm...` as the scripts do (src/model on the path)
sys.path.insert(0, str(PROJECT_DIR / "src" / "model"))

DEFAULT_YAML = CONFIGS_DIR / "configuration_0.yaml"
ABLATIONS = ("no_meteo", "no_external_conditioning", "no_conditioning")

B, T, N_PRED, C, H, CLIMATE = 2, 4, 2, 4, 8, 5


def cfg_with(source: str):
    return load_config(DEFAULT_YAML, overrides=[f"diffusion.weather.source={source}"])


def tiny_dit(source: str = "ground_truth", seed: int = 0):
    """A small DiT with the flags of `source`, weights random everywhere (the real init zeroes the output)."""
    from sgm.modules.diffusionmodules.models.DiT import DiT

    flags = dict(zip(WeatherCfg.FLAG_NAMES, WeatherCfg.FLAGS[source]))
    temporal = {"num_attention_heads": 4, "attention_block_types": ["Temporal_Self"],
                "temporal_position_encoding": True, "temporal_position_encoding_max_len": 40,
                "temporal_attention_dim_div": 1, "zero_initialize": True, "gradient_checkpoint": False}
    model = DiT(input_size=H, patch_size=2, in_channels=C, hidden_size=32, depth=2, num_heads=2,
                learn_sigma=False, use_checkpoint=False, noise_image_num=N_PRED, image_time_length=T,
                static_channel=1, climate_channel=CLIMATE, vae_down_ratio=4,
                temporal_module_kwargs=temporal, time_embed_repeat="interleave", **flags)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.1)
    return model.eval()


def inputs(seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    return dict(x=torch.randn(B, T, C, H, H, generator=g), t=torch.rand(B, generator=g),
                static_var=torch.randn(B, 1, H * 4, H * 4, generator=g),
                climate_var=torch.rand(B, T, CLIMATE, generator=g) * 2 - 1)


def run(model, **overrides):
    batch = {**inputs(), **overrides}
    with torch.no_grad():
        return model(batch["x"], batch["t"], batch["static_var"], batch["climate_var"])


# ================================== CONFIG ==================================

@pytest.mark.parametrize("source, flags, guider", [
    ("ground_truth", (True, True, True), "VanillaCFG"),
    ("condition", (True, True, True), "VanillaCFG"),
    ("no_meteo", (False, True, True), "VanillaCFG"),
    ("no_external_conditioning", (False, False, True), "IdentityGuider"),
    ("no_conditioning", (False, False, False), "IdentityGuider"),
])
def test_flags_and_guider_follow_the_source(source, flags, guider):
    cfg = cfg_with(source)
    params = cfg.diffusion.network_config.params
    assert (params.use_weather, params.use_static, params.use_frame_embedding) == flags
    assert cfg.diffusion.sampler_config.params.guider_config.target.endswith(f".{guider}")


def test_default_config_is_unchanged():
    cfg = load_config(DEFAULT_YAML)
    assert cfg.diffusion.weather.source == "ground_truth"
    params = cfg.diffusion.network_config.params
    assert (params.use_weather, params.use_static, params.use_frame_embedding) == (True, True, True)


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="diffusion.weather.source"):
        cfg_with("no_weather")


def test_flags_set_by_hand_must_agree_with_the_source():
    with pytest.raises(ValueError, match="use_static"):
        load_config(DEFAULT_YAML, overrides=["diffusion.weather.source=no_meteo",
                                             "diffusion.network_config.params.use_static=false",
                                             "diffusion.network_config.params.use_weather=false"])


# =================================== DiT ===================================

@pytest.mark.parametrize("source", WeatherCfg.SOURCES)
def test_forward_shape_in_every_mode(source):
    out = run(tiny_dit(source))
    assert out.shape == (B, N_PRED, C, H, H)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("source, climate, static", [
    ("ground_truth", True, True),
    ("no_meteo", True, True),
    ("no_external_conditioning", True, False),
    ("no_conditioning", False, False),
])
def test_modules_are_built_only_when_used(source, climate, static):
    model = tiny_dit(source)
    assert (model.climate_embedder is not None) == climate
    assert (model.static_embedder is not None) == static
    names = [name for name, _ in model.named_parameters()]
    assert any(n.startswith("climate_embedder") for n in names) == climate
    assert any(n.startswith("static_embedder") for n in names) == static


def test_parameters_drop_with_the_ablations():
    counts = [sum(p.numel() for p in tiny_dit(s).parameters())
              for s in ("ground_truth", "no_meteo", "no_external_conditioning", "no_conditioning")]
    assert counts[0] == counts[1] > counts[2] > counts[3]


def test_weather_changes_the_output_only_when_used():
    other = torch.rand(B, T, CLIMATE) * 2 - 1
    gt = tiny_dit("ground_truth")
    assert not torch.allclose(run(gt), run(gt, climate_var=other), atol=1e-6)   # control
    for source in ABLATIONS:
        model = tiny_dit(source)
        assert torch.equal(run(model), run(model, climate_var=other)), source
        assert torch.equal(run(model), run(model, climate_var=None)), source


def test_dem_changes_the_output_only_when_used():
    other = torch.randn(B, 1, H * 4, H * 4)
    assert not torch.allclose(run(tiny_dit("no_meteo")), run(tiny_dit("no_meteo"), static_var=other), atol=1e-6)
    for source in ("no_external_conditioning", "no_conditioning"):
        model = tiny_dit(source)
        assert torch.equal(run(model), run(model, static_var=other)), source
        assert torch.equal(run(model), run(model, static_var=None)), source


def test_no_meteo_is_the_weather_network_fed_with_zeros():
    """Same weights, same frame embedding: only the information of the weather is gone."""
    gt, no_meteo = tiny_dit("ground_truth"), tiny_dit("no_meteo", seed=99)
    assert gt.state_dict().keys() == no_meteo.state_dict().keys()
    no_meteo.load_state_dict(gt.state_dict())
    zeros = torch.zeros(B, T, CLIMATE)
    assert torch.allclose(run(no_meteo), run(gt, climate_var=zeros), atol=1e-6)


def test_frame_embedding_is_what_separates_the_last_two_modes():
    """no_external_conditioning keeps the frame embedding of the adaLN (ClimateEmbedder with
    zeros), no_conditioning has c = sigma embedding only."""
    with_pe, without_pe = tiny_dit("no_external_conditioning"), tiny_dit("no_conditioning")
    assert with_pe.climate_embedder is not None and without_pe.climate_embedder is None


def test_weather_needs_the_frame_embedding():
    from sgm.modules.diffusionmodules.models.DiT import DiT
    with pytest.raises(ValueError, match="use_frame_embedding"):
        DiT(input_size=H, hidden_size=32, depth=1, num_heads=2, noise_image_num=N_PRED,
            image_time_length=T, use_weather=True, use_frame_embedding=False)


# ================================== GUIDER ==================================

def test_identity_guider_takes_the_samplers_arguments_and_does_not_double_the_batch():
    from sgm.modules.diffusionmodules.guiders import IdentityGuider, VanillaCFG

    x = torch.randn(B, N_PRED * C, H, H)
    sigma = torch.ones(B)
    cond = {"vector": torch.randn(B, T, 8), "crossattn": torch.randn(B, 16, 8), "other": 1}
    past = torch.randn(B, T - N_PRED, C, H, H)

    guider = IdentityGuider(scale=2.0)           # the scale of the config is accepted and ignored
    x_in, s_in, c_in, past_in = guider.prepare_inputs(x, sigma, cond, cond, past, N_PRED)
    assert x_in.shape == (B, N_PRED, C, H, H) and s_in.shape == (B,) and past_in.shape == past.shape
    assert set(c_in) == {"vector", "crossattn"} and c_in["vector"].shape[0] == B
    assert torch.equal(guider(x_in, s_in), x_in)

    doubled = VanillaCFG(scale=2.0).prepare_inputs(x, sigma, cond, cond, past, N_PRED)
    assert doubled[0].shape[0] == 2 * B          # what the identity guider saves


# ============================ INFERENCE COHERENCE ============================

def weather_cfg(source: str):
    return SimpleNamespace(diffusion=SimpleNamespace(weather=SimpleNamespace(
        source=source, condition_path=None)))


def test_data_sources_can_be_exchanged_at_inference():
    from src.scripts.inference_visualization import WEATHER_FROM_CONFIG, override_weather
    cfg = weather_cfg("ground_truth")
    override_weather(cfg, "condition", None)
    assert cfg.diffusion.weather.source == "condition"
    override_weather(cfg, WEATHER_FROM_CONFIG, None)
    assert cfg.diffusion.weather.source == "condition"


@pytest.mark.parametrize("trained, asked", [
    ("no_meteo", "ground_truth"), ("no_conditioning", "condition"),
    ("ground_truth", "no_meteo"), ("condition", "no_external_conditioning"),
    ("no_meteo", "no_conditioning"),
])
def test_the_ablations_cannot_be_changed_at_inference(trained, asked):
    from src.scripts.inference_visualization import override_weather
    cfg = weather_cfg(trained)
    with pytest.raises(SystemExit, match="different network"):
        override_weather(cfg, asked, None)
    assert cfg.diffusion.weather.source == trained


@pytest.mark.parametrize("source", ABLATIONS)
def test_the_ablations_do_not_load_the_condition_predictor(source):
    from src.model.condition_utils import load_weather_source
    assert load_weather_source(cfg_with(source)) is None


def test_checkpoint_of_another_mode_is_refused():
    from src.model.condition_utils import check_conditioning_keys
    full = tiny_dit("ground_truth")
    for source in ABLATIONS:
        ablated = tiny_dit(source)
        result = ablated.load_state_dict(full.state_dict(), strict=False)
        has_extra = any(k.startswith(("climate_embedder", "static_embedder")) for k in result.unexpected_keys)
        if source == "no_meteo":
            assert not has_extra                  # same network as ground_truth
            check_conditioning_keys(result.unexpected_keys, source, "test")
        else:
            assert has_extra
            with pytest.raises(RuntimeError, match="another weather source"):
                check_conditioning_keys(result.unexpected_keys, source, "test")
    # under the wrapper the names are prefixed
    with pytest.raises(RuntimeError, match="static_embedder"):
        check_conditioning_keys(["diffusion_model.static_embedder.proj.weight"], "no_conditioning", "test")
