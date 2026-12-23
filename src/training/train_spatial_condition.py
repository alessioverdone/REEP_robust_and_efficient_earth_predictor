"""
Pre-test: training of the Spatial Condition Predictor, which forecasts the
weather of the target frames, (n_predict, C) frame series, from the RAW weather
grid of the context days instead of the context frame series.

Same target, normalization, metrics and baselines as the Mamba Condition
Predictor (src/training/train_condition.py, whose metric helpers are reused),
so the two are directly comparable; with spatial_condition.compare_with_condition
the newest completed Mamba run is evaluated on the same validation cubes.
Nothing of the existing condition phase changes.

spatial_condition.target=map: the forecast is the weather map of the target
frames (the DiT input of data.params.meso_mode=map); the metrics are computed
on every cell of every cube (see src/dataset/spatial_series.py) and there is
no comparison with the Mamba run, which forecasts the central cells only.

Run folder: <spatial_condition.outputs_dir>/<start timestamp>/ with
checkpoints/ (best.pt, last.pt), artifacts/ (config, history.csv, train.log,
training_info.json) and results/ (curves, forecast examples, statistics).
"""

import datetime
import logging
import os
import time
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset.dataset_info import dataset_identity, load_dataset_info
from src.dataset.meso_series import denormalize, normalize, raw_series_dir, series_dir, variable_names
from src.dataset.spatial_series import SpatialData, to_cells
from src.model.autoencoder_utils import append_history_row, save_checkpoint
from src.model.condition_utils import completed_runs, load_condition_checkpoint
from src.model.spatial_forecaster import build_spatial_forecaster, spatial_arch
from src.training.run_outputs import (count_parameters, environment_info, file_size_mb, relative_to_project,
                                      write_json)
from src.training.state import ConditionState
from src.training.train_condition import (baseline_forecasts, example_indices, forecast_metrics,
                                          lead_rmse_curves, save_examples, scalar_metrics,
                                          write_split_statistics)
from src.utils.plots import plot_condition_lead_rmse, plot_history

logger = logging.getLogger(__name__)


# ================================== MODEL ==================================

def instantiate_spatial_model(cfg,
                              device: torch.device,
                              data: SpatialData) -> tuple[torch.nn.Module, dict]:
    """(network of cfg.spatial_condition on `device`, its architecture dict)."""
    arch = spatial_arch(cfg,
                        data.n_days,
                        data.grid_size)
    model = build_spatial_forecaster(arch).to(device)
    logger.info(f"[spatial] {arch['temporal']} over {arch['n_days']} days, CNN {arch['encoder_channels']}, "
                f"target {arch['target']}: "
                f"{count_parameters(model)['total'] / 1e6:.2f}M parameters")
    return model, arch


def prepare_spatial_training(cfg,
                             model: torch.nn.Module) -> tuple:
    """AdamW, and a scheduler that reduces the lr when val_loss stops improving."""
    spatial = cfg.spatial_condition
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=spatial.lr,
                                  weight_decay=spatial.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                           mode="min",
                                                           factor=spatial.lr_scheduler_factor,
                                                           patience=spatial.lr_scheduler_patience)
    return optimizer, scheduler


# =============================== EVALUATION ===============================

@torch.no_grad()
def predict_spatial(model: torch.nn.Module,
                    loader,
                    device: torch.device) -> np.ndarray:
    """Normalized forecasts (n_cubes, n_predict, C) of a loader, in order. The model is left in its mode."""
    was_training = model.training
    model.eval()
    forecasts = [model(grid.to(device, non_blocking=True)).float().cpu().numpy() for grid, _ in loader]
    model.train(was_training)
    return np.concatenate(forecasts)


def evaluate_forecast(cfg,
                      frames: np.ndarray,
                      forecast: np.ndarray,
                      lo: np.ndarray,
                      hi: np.ndarray,
                      with_baselines: bool) -> dict:
    """
    Metrics of a normalized forecast against the frame series `frames` (units of
    the cubes), the same dict as evaluate_series in train_condition.py.
    """
    cond = cfg.condition
    variables = variable_names(cfg)
    context_units = frames[:, :cond.n_context]
    target_units = frames[:, cond.n_context:cond.n_context + cond.n_predict]
    target = normalize(target_units,
                       lo,
                       hi)
    forecast_units = denormalize(forecast,
                                 lo,
                                 hi)
    result = {"n_cubes": len(frames),
              "model": forecast_metrics(target,
                                        forecast,
                                        target_units,
                                        forecast_units,
                                        variables),
              "baselines": {},
              "arrays": (context_units, target_units, forecast_units)}
    if with_baselines:
        for name, baseline_units in baseline_forecasts(context_units,
                                                       cond.n_predict).items():
            result["baselines"][name] = forecast_metrics(target,
                                                         normalize(baseline_units,
                                                                   lo,
                                                                   hi),
                                                         target_units,
                                                         baseline_units,
                                                         variables)
    return result


def evaluate_spatial(cfg,
                     model: torch.nn.Module,
                     data: SpatialData,
                     split: str,
                     device: torch.device,
                     with_baselines: bool = True) -> dict:
    forecast = predict_spatial(model,
                               data.eval_loaders[split],
                               device)
    if data.target == "map":
        # (n, n_predict, G, G, C) -> the cell layout of data.frames
        forecast = to_cells(forecast)
    result = evaluate_forecast(cfg,
                               data.frames[split],
                               forecast,
                               data.frame_lo,
                               data.frame_hi,
                               with_baselines)
    if data.target == "map":
        result["n_cells"] = result["n_cubes"]
        result["n_cubes"] = len(data.cubes[split])
    return result


def example_rows(data: SpatialData,
                 n: int) -> np.ndarray:
    """
    Rows of the evaluation arrays shown in the forecast figures: n cubes spread
    over the validation split; with target=map their central cell.
    """
    cubes = example_indices(len(data.cubes["val"]),
                            n)
    if data.target != "map":
        return cubes
    side = data.grid_size
    return cubes * side * side + (side // 2) * side + side // 2


def newest_condition_checkpoint(cfg) -> Optional[Path]:
    """
    best.pt of the newest completed Mamba run (condition.outputs_dir) trained on
    this dataset with the same target: condition.meso_agg and frames.
    """
    cond = cfg.condition
    current = dataset_identity(load_dataset_info(cfg.data.params.dataset_json))
    for run_dir, info in completed_runs(cond.outputs_dir):
        best = run_dir / "checkpoints" / "best.pt"
        dataset = info.get("dataset", {})
        series = dataset.get("series", {})
        arch = info.get("model", {}).get("arch", {})
        if (best.is_file()
                and (dataset.get("identity") or {}).get("id") == current["id"]
                and series.get("meso_agg") == cond.meso_agg
                and arch.get("n_context") == cond.n_context
                and arch.get("n_predict") == cond.n_predict):
            return best
    return None


def evaluate_condition_baseline(cfg,
                                data: SpatialData,
                                split: str,
                                device: torch.device) -> Optional[dict]:
    """
    The newest matching Mamba Condition Predictor on the same cubes of `split`,
    or None when there is none (or it cannot run here).
    """
    path = newest_condition_checkpoint(cfg)
    if path is None:
        logger.info(f"[spatial] no completed Mamba run on this dataset with meso_agg="
                    f"{cfg.condition.meso_agg}: no comparison")
        return None
    try:
        model, ckpt = load_condition_checkpoint(str(path),
                                                device)
    except Exception as error:
        logger.warning(f"[spatial] Mamba checkpoint {path} not loaded: {error}")
        return None
    if not (np.allclose(ckpt["series"]["lo"], data.frame_lo) and np.allclose(ckpt["series"]["hi"], data.frame_hi)):
        logger.warning(f"[spatial] {path} was trained with another normalization: no comparison")
        return None
    cond = cfg.condition
    context = normalize(data.frames[split][:, :cond.n_context],
                        data.frame_lo,
                        data.frame_hi)
    with torch.no_grad():
        forecast = np.concatenate([model(torch.from_numpy(context[i:i + 256]).to(device)).float().cpu().numpy()
                                   for i in range(0, len(context), 256)])
    result = evaluate_forecast(cfg,
                               data.frames[split],
                               forecast,
                               data.frame_lo,
                               data.frame_hi,
                               with_baselines=False)
    result["checkpoint"] = relative_to_project(str(path))
    return result


# ============================ RUN DESCRIPTION ============================

def data_contract(cfg,
                  data: SpatialData) -> dict:
    """How the data reaches the model: stored in the checkpoints and in training_info.json."""
    cond = cfg.condition
    if data.target == "map":
        target = {"kind": "map",
                  "raw_series_dir": relative_to_project(str(raw_series_dir(cfg))),
                  "grid_size": data.grid_size,
                  "meso_agg": cond.meso_agg,
                  "n_context": cond.n_context,
                  "n_predict": cond.n_predict,
                  "lo": [float(v) for v in data.frame_lo],
                  "hi": [float(v) for v in data.frame_hi]}
    else:
        target = {"series_dir": relative_to_project(str(series_dir(cfg))),
                  "meso_agg": cond.meso_agg,
                  "n_context": cond.n_context,
                  "n_predict": cond.n_predict,
                  "lo": [float(v) for v in data.frame_lo],
                  "hi": [float(v) for v in data.frame_hi]}
    return {"input": {"raw_series_dir": relative_to_project(str(raw_series_dir(cfg))),
                      "parameters": data.raw_info["parameters"],
                      "n_days": data.n_days,
                      "lo": [float(v) for v in data.raw_lo],
                      "hi": [float(v) for v in data.raw_hi]},
            "target": target,
            "variables": variable_names(cfg)}


def training_info(cfg,
                  outputs,
                  state: ConditionState,
                  arch: dict,
                  model: torch.nn.Module,
                  data: SpatialData,
                  optimizer) -> dict:
    spatial = cfg.spatial_condition
    best = state.checkpoints.get("best.pt")
    return {"run": {"phase": "spatial_condition",
                    "project_name": cfg.run.project_name,
                    "run_id": outputs.timestamp,
                    "status": state.status,
                    "error": state.error,
                    "started_at": state.started_at,
                    "ended_at": state.ended_at,
                    "seed": cfg.run.seed,
                    **state.static.get("environment", {})},
            "dataset": {"identity": state.static.get("dataset_identity"),
                        "data": data_contract(cfg,
                                              data),
                        "cubes": {split: len(names) for split, names in data.cubes.items()}},
            "model": {"arch": arch,
                      "parameters": count_parameters(model)},
            "training": {"epochs_planned": spatial.num_epochs,
                         "epochs_completed": state.epochs_completed,
                         "batch_size": spatial.batch_size,
                         "lr": spatial.lr,
                         "lr_final": optimizer.param_groups[0]["lr"],
                         "lr_reductions": state.lr_reductions,
                         "early_stopping_triggered": state.stopped_early,
                         "loss": ("MSE on the target weather maps normalized to [-1, 1]" if data.target == "map"
                                  else "MSE on the target frame series normalized to [-1, 1]")},
            "metrics": {"selection_criterion": "val_loss",
                        "train_last": state.train_metrics,
                        "val_last": state.val_metrics,
                        "val_best": {"epoch": state.best_epoch,
                                     **state.best_val_metrics},
                        "val_baselines": {name: scalar_metrics(m) for name, m in state.baselines.items()}},
            "compute": {"train_time_s": float(sum(state.epoch_seconds)),
                        "mean_train_cubes_per_s": (float(np.mean(state.cubes_per_second))
                                                   if state.cubes_per_second else None)},
            "checkpoints": {"dir": relative_to_project(outputs.checkpoints),
                            "best_epoch": None if best is None else best["epoch"],
                            "saved": [state.checkpoints[name] for name in sorted(state.checkpoints)]},
            "outputs": {"root": relative_to_project(outputs.root),
                        "log": relative_to_project(outputs.log_file),
                        "statistics": relative_to_project(os.path.join(outputs.results, "statistics"))}}


def describe_spatial_run(cfg,
                         state: ConditionState,
                         data: SpatialData,
                         device: torch.device) -> None:
    """The fixed parts of the run (environment, dataset) and the baselines on val, into `state`."""
    state.static = {"environment": environment_info(),
                    "dataset_identity": dataset_identity(load_dataset_info(cfg.data.params.dataset_json))}
    cond = cfg.condition
    # the model slot of evaluate_forecast is not used here: only its baselines
    no_forecast = normalize(data.frames["val"][:, cond.n_context:cond.n_context + cond.n_predict],
                            data.frame_lo,
                            data.frame_hi)
    state.baselines = evaluate_forecast(cfg,
                                        data.frames["val"],
                                        no_forecast,
                                        data.frame_lo,
                                        data.frame_hi,
                                        with_baselines=True)["baselines"]
    for name, metrics in state.baselines.items():
        logger.info(f"[spatial] baseline {name} on val: loss={metrics['loss']:.6f} rmse={metrics['rmse']:.6f}")


def write_spatial_info(cfg,
                       outputs,
                       state: ConditionState,
                       arch: dict,
                       model: torch.nn.Module,
                       data: SpatialData,
                       optimizer) -> None:
    write_json(outputs.info_json,
               training_info(cfg,
                             outputs,
                             state,
                             arch,
                             model,
                             data,
                             optimizer))


def mark_spatial_run_ended(cfg,
                           outputs,
                           state: ConditionState,
                           arch: dict,
                           model: torch.nn.Module,
                           data: SpatialData,
                           optimizer,
                           error=None) -> None:
    """Closes training_info.json: completed, or failed / interrupted with the error."""
    if error is None:
        state.status = "completed"
    elif isinstance(error, KeyboardInterrupt):
        state.status = "interrupted"
    else:
        state.status = "failed"
        state.error = "".join(traceback.format_exception_only(type(error), error)).strip()
    state.ended_at = datetime.datetime.now().isoformat(timespec="seconds")
    write_spatial_info(cfg,
                       outputs,
                       state,
                       arch,
                       model,
                       data,
                       optimizer)
    logger.info(f"[spatial] run {state.status}: {outputs.info_json}")


# ================================ TRAINING ================================

def _save_spatial_checkpoint(outputs,
                             state: ConditionState,
                             name: str,
                             model: torch.nn.Module,
                             optimizer,
                             scheduler,
                             epoch: int,
                             extra: dict) -> None:
    path = os.path.join(outputs.checkpoints,
                        name)
    save_checkpoint(path,
                    model,
                    optimizer,
                    epoch,
                    scheduler=scheduler,
                    extra=extra)
    state.checkpoints[name] = {"file": name,
                               "epoch": epoch + 1,
                               "size_mb": file_size_mb(path),
                               "val_loss": extra["val_metrics"]["loss"]}


def train_spatial_condition(cfg,
                            device: torch.device,
                            outputs,
                            state: ConditionState,
                            model: torch.nn.Module,
                            arch: dict,
                            optimizer,
                            scheduler,
                            data: SpatialData) -> ConditionState:
    """
    The training loop. After every epoch: validation, history.csv, checkpoints,
    curves, training_info.json, and every examples_every epochs the forecasts
    of the same validation cubes.
    """
    spatial = cfg.spatial_condition
    examples = example_rows(data,
                            spatial.n_examples)
    write_spatial_info(cfg,
                       outputs,
                       state,
                       arch,
                       model,
                       data,
                       optimizer)

    for epoch in range(spatial.num_epochs):
        model.train()
        running, n_cubes = 0.0, 0
        epoch_start = time.time()
        for grid, target in data.loaders["train"]:
            grid = grid.to(device,
                           non_blocking=True)
            target = target.to(device,
                               non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(grid),
                              target)
            loss.backward()
            if spatial.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               spatial.grad_clip_norm)
            optimizer.step()
            running += loss.item() * grid.size(0)
            n_cubes += grid.size(0)
            state.global_step += 1
        epoch_seconds = time.time() - epoch_start
        state.epoch_seconds.append(epoch_seconds)
        state.cubes_per_second.append(n_cubes / epoch_seconds)
        train_metrics = {"loss": running / n_cubes}

        val_start = time.time()
        result = evaluate_spatial(cfg,
                                  model,
                                  data,
                                  "val",
                                  device,
                                  with_baselines=False)
        val_seconds = time.time() - val_start
        val_metrics = scalar_metrics(result["model"])
        state.train_metrics, state.val_metrics = train_metrics, val_metrics
        state.epochs_completed = epoch + 1

        lr_before = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics["loss"])
        if optimizer.param_groups[0]["lr"] < lr_before:
            state.lr_reductions.append({"epoch": epoch + 1,
                                        "lr": optimizer.param_groups[0]["lr"]})
        logger.info(f"[spatial] epoch {epoch + 1}/{spatial.num_epochs} | TRAIN loss={train_metrics['loss']:.6f} | "
                    f"VAL loss={val_metrics['loss']:.6f} rmse={val_metrics['rmse']:.6f} | "
                    f"{epoch_seconds:.1f}s train, {val_seconds:.1f}s val")
        append_history_row(state.history_csv,
                           {"epoch": epoch + 1,
                            "global_step": state.global_step,
                            "lr": lr_before,
                            "train_loss": train_metrics["loss"],
                            **{f"val_{k}": v for k, v in val_metrics.items()},
                            "epoch_train_time_s": epoch_seconds,
                            "epoch_val_time_s": val_seconds})

        is_best = val_metrics["loss"] < state.best_metric
        if is_best:
            state.best_metric = val_metrics["loss"]
            state.best_epoch = epoch + 1
            state.best_val_metrics = dict(val_metrics)
            state.best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            logger.info(f"[spatial] new BEST: val_loss={val_metrics['loss']:.6f} (epoch {epoch + 1})")

        if val_metrics["loss"] < state.early_stop_reference - spatial.early_stopping_min_delta:
            state.early_stop_reference = val_metrics["loss"]
            state.epochs_without_improvement = 0
        else:
            state.epochs_without_improvement += 1
        state.stopped_early = (spatial.early_stopping_patience > 0
                               and state.epochs_without_improvement >= spatial.early_stopping_patience)

        if spatial.save_checkpoints:
            extra = {"arch": arch,
                     "data": data_contract(cfg,
                                           data),
                     "dataset": state.static["dataset_identity"],
                     "best_epoch": state.best_epoch,
                     "train_metrics": train_metrics,
                     "val_metrics": val_metrics}
            for name in ("last.pt", "best.pt") if is_best else ("last.pt",):
                _save_spatial_checkpoint(outputs,
                                         state,
                                         name,
                                         model,
                                         optimizer,
                                         scheduler,
                                         epoch,
                                         extra)

        if spatial.examples_every and (epoch + 1) % spatial.examples_every == 0:
            epoch_dir = os.path.join(outputs.examples,
                                     f"epoch_{epoch + 1:03d}")
            os.makedirs(epoch_dir,
                        exist_ok=True)
            save_examples(cfg,
                          result,
                          examples,
                          os.path.join(epoch_dir, "val.png"),
                          title=f"spatial predictor, validation, epoch {epoch + 1}")

        plot_history(state.history_csv,
                     outputs.curves,
                     metrics=("loss",),
                     best_epoch=state.best_epoch)
        write_spatial_info(cfg,
                           outputs,
                           state,
                           arch,
                           model,
                           data,
                           optimizer)

        if state.stopped_early:
            logger.info(f"[spatial] early stopping at epoch {epoch + 1}")
            break
    return state


def final_spatial_validation(cfg,
                             device: torch.device,
                             outputs,
                             state: ConditionState,
                             model: torch.nn.Module,
                             data: SpatialData) -> dict:
    """
    The best weights on val, next to the baselines and (when available) the
    Mamba Condition Predictor on the same cubes: results/statistics/metrics_val.json,
    results/curves/rmse_by_lead.png and results/forecasts/final.png.
    """
    if state.best_state_dict is not None:
        model.load_state_dict(state.best_state_dict)
    result = evaluate_spatial(cfg,
                              model,
                              data,
                              "val",
                              device)
    curves = lead_rmse_curves(result)
    if cfg.spatial_condition.compare_with_condition and data.target != "map":
        mamba = evaluate_condition_baseline(cfg,
                                            data,
                                            "val",
                                            device)
        if mamba is not None:
            result["baselines"]["mamba_condition"] = mamba["model"]
            curves["mamba_condition"] = mamba["model"]["rmse_by_lead"]
            logger.info(f"[spatial] Mamba compared: {mamba['checkpoint']}")
    statistics = os.path.join(outputs.results,
                              "statistics")
    os.makedirs(statistics,
                exist_ok=True)
    write_split_statistics(os.path.join(statistics, "metrics_val.json"),
                           "val",
                           "best",
                           result)
    plot_condition_lead_rmse(curves,
                             os.path.join(outputs.curves, "rmse_by_lead.png"),
                             title=f"spatial predictor, error by lead time, validation (epoch {state.best_epoch})")
    save_examples(cfg,
                  result,
                  example_rows(data,
                               cfg.spatial_condition.n_examples),
                  os.path.join(outputs.examples, "final.png"),
                  title=f"spatial predictor, validation, best epoch {state.best_epoch}")
    model_rmse = result["model"]["rmse"]
    for name, metrics in result["baselines"].items():
        verdict = "beats" if model_rmse < metrics["rmse"] else "does NOT beat"
        logger.info(f"[spatial] val rmse: model {model_rmse:.6f} {verdict} {name} {metrics['rmse']:.6f}")
    state.baselines = result["baselines"]
    return result
