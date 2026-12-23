"""
Pre-test: Spatial Condition Predictor, the weather forecast of the target frames
from the RAW weather grid of the context days (CNN per day + Mamba / Transformer
over the days), instead of the frame series read by the Mamba Condition Predictor.

    python src/dataset/meso_series.py --no-mean --set condition.raw_grid_size=10 condition.raw_grid_mode=pool
    python src/scripts/run_spatial_condition_train.py --set condition.raw_grid_size=10 condition.raw_grid_mode=pool

The raw series must have been extracted with the same condition.raw_* values.
Every run writes into registry/outputs/spatial_condition/<start timestamp>/.
The existing condition phase is not touched.
"""

import datetime
import sys
from pathlib import Path

if __package__ in (None, ""):
    # launched as a file (or Run from the IDE): the project root goes on the path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import config_from_cli
from src.dataset.spatial_series import load_spatial_data
from src.training.run_outputs import create_run_outputs, save_run_config
from src.training.runtime import setup_condition_runtime
from src.training.state import ConditionState
from src.training.train_spatial_condition import (describe_spatial_run, final_spatial_validation,
                                                  instantiate_spatial_model, mark_spatial_run_ended,
                                                  prepare_spatial_training, train_spatial_condition)


def main(config_file: str = "configuration_0.yaml",
         project_name: str = "spatial_condition_debug"):
    # Configuration
    cfg = config_from_cli(config_file=config_file,
                          project_name=project_name)
    outputs = create_run_outputs(cfg.spatial_condition.outputs_dir,
                                 "forecasts")
    rt = setup_condition_runtime(cfg,
                                 outputs)
    save_run_config(cfg,
                    outputs)

    # Data, model, training
    data = load_spatial_data(cfg)
    model, arch = instantiate_spatial_model(cfg,
                                            rt.device,
                                            data)
    optimizer, scheduler = prepare_spatial_training(cfg,
                                                    model)
    state = ConditionState(history_csv=outputs.history_csv,
                           started_at=datetime.datetime.now().isoformat(timespec="seconds"))
    describe_spatial_run(cfg,
                         state,
                         data,
                         rt.device)

    # Training loop + final validation of the best weights
    try:
        train_spatial_condition(cfg,
                                rt.device,
                                outputs,
                                state,
                                model,
                                arch,
                                optimizer,
                                scheduler,
                                data)
        final_spatial_validation(cfg,
                                 rt.device,
                                 outputs,
                                 state,
                                 model,
                                 data)
    except BaseException as error:
        mark_spatial_run_ended(cfg,
                               outputs,
                               state,
                               arch,
                               model,
                               data,
                               optimizer,
                               error=error)
        raise
    mark_spatial_run_ended(cfg,
                           outputs,
                           state,
                           arch,
                           model,
                           data,
                           optimizer)


if __name__ == "__main__":
    main()
