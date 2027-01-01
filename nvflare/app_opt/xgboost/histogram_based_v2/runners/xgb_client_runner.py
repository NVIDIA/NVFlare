# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from copy import copy
from typing import Tuple

import xgboost as xgb
from xgboost import callback

from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import FLContextKey, SystemConfigs
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.tracking.log_writer import LogWriter
from nvflare.app_common.utils.file_utils import resolve_path_under_root
from nvflare.app_opt.xgboost.data_loader import XGBDataLoader
from nvflare.app_opt.xgboost.histogram_based_v2.defs import Constant
from nvflare.app_opt.xgboost.histogram_based_v2.runners.xgb_runner import AppRunner
from nvflare.app_opt.xgboost.metrics_cb import MetricsCallback
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.log_utils import get_obj_logger, log_progress, log_progress_round
from nvflare.utils.cli_utils import get_package_root

PLUGIN_PARAM_KEY = "federated_plugin"
PLUGIN_KEY_NAME = "name"
PLUGIN_KEY_PATH = "path"
MODEL_FILE_NAME = "model.json"


class _ProgressCallback(callback.TrainingCallback):
    def __init__(self, logger, rank: int, num_rounds: int):
        self.logger = logger
        self.rank = rank
        self.num_rounds = num_rounds

    @staticmethod
    def _latest_metrics(metrics: dict) -> dict:
        result = {}
        for name, values in metrics.items():
            if len(result) >= 2 or not isinstance(values, list) or not values:
                continue
            value = values[-1]
            if isinstance(value, tuple) and value:
                value = value[0]
            result[name] = value
        return result

    def after_iteration(self, model, epoch: int, evals_log: dict) -> bool:
        rows = []
        details = []
        for data_name, metrics in evals_log.items():
            if isinstance(data_name, str) and isinstance(metrics, dict):
                values = self._latest_metrics(metrics)
                if values:
                    rows.append((data_name, values))
                for metric_name, history in metrics.items():
                    if not isinstance(metric_name, str) or not isinstance(history, list) or not history:
                        continue
                    value = history[-1]
                    if isinstance(value, tuple) and value:
                        value = value[0]
                    details.append(f"{data_name}-{metric_name}:{value:.5f}")
        if details:
            # Normal INFO records remain available in full/verbose output and log
            # files while the progress filter keeps them out of the focused view.
            self.logger.info(f"[{epoch}]\t" + "\t".join(details))
        if self.rank != 0:
            return False
        log_progress_round(
            self.logger,
            epoch + 1,
            self.num_rounds,
            "XGBoost training",
            rows=rows,
            label="Dataset",
        )
        return False


def _check_ctx(ctx: dict):
    required_ctx_keys = [
        Constant.RUNNER_CTX_CLIENT_NAME,
        Constant.RUNNER_CTX_RANK,
        Constant.RUNNER_CTX_WORLD_SIZE,
        Constant.RUNNER_CTX_NUM_ROUNDS,
        Constant.RUNNER_CTX_XGB_PARAMS,
        Constant.RUNNER_CTX_SERVER_ADDR,
        Constant.RUNNER_CTX_MODEL_DIR,
    ]
    for k in required_ctx_keys:
        if k not in ctx:
            raise RuntimeError(f"Missing {k} in context.")


def _get_federated_plugin_params() -> dict:
    name = ConfigService.get_str_var(name="xgb_plugin_name", conf=SystemConfigs.RESOURCES_CONF, default=None)
    path = ConfigService.get_str_var(name="xgb_plugin_path", conf=SystemConfigs.RESOURCES_CONF, default=None)
    params = dict(ConfigService.get_dict_var(name=PLUGIN_PARAM_KEY, conf=SystemConfigs.RESOURCES_CONF, default={}))
    params[PLUGIN_KEY_NAME] = name or params.get(PLUGIN_KEY_NAME) or "cuda_paillier"
    params[PLUGIN_KEY_PATH] = (
        path or params.get(PLUGIN_KEY_PATH) or str(get_package_root() / "libs" / f"lib{params[PLUGIN_KEY_NAME]}.so")
    )
    return params


class XGBClientRunner(AppRunner, FLComponent):
    def __init__(
        self,
        data_loader_id: str,
        model_file_name: str,
        metrics_writer_id: str = None,
    ):
        FLComponent.__init__(self)
        self.model_file_name = model_file_name
        self.data_loader_id = data_loader_id
        self.logger = get_obj_logger(self)
        self._pretrained_model_path = None
        self._federated_plugin_params = None

        self._client_name = None
        self._rank = None
        self._world_size = None
        self._num_rounds = None
        self._data_split_mode = None
        self._secure_training = None
        self._xgb_params = None
        self._xgb_options = None
        self._server_addr = None
        self._data_loader = None
        self._model_dir = None
        self._stopped = False
        self._metrics_writer_id = metrics_writer_id
        self._metrics_writer = None

    def initialize(self, fl_ctx: FLContext):
        engine = fl_ctx.get_engine()
        workspace = fl_ctx.get_prop(FLContextKey.WORKSPACE_OBJECT) or engine.get_workspace()
        job_id = fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID) or fl_ctx.get_job_id()
        self._pretrained_model_path = os.path.join(workspace.get_app_custom_dir(job_id), MODEL_FILE_NAME)
        self._data_loader = engine.get_component(self.data_loader_id)
        if not isinstance(self._data_loader, XGBDataLoader):
            self.system_panic(f"data_loader should be type XGBDataLoader but got {type(self._data_loader)}", fl_ctx)

        if self._metrics_writer_id:
            self._metrics_writer = engine.get_component(self._metrics_writer_id)
            if not isinstance(self._metrics_writer, LogWriter):
                self.system_panic("writer should be type LogWriter", fl_ctx)

    @property
    def metrics_writer(self):
        return self._metrics_writer

    def for_subprocess(self, metrics_writer, secure_training: bool):
        """Capture child configuration without carrying the client job's metrics writer."""
        runner = copy(self)
        runner._metrics_writer = metrics_writer
        if secure_training:
            # Spawn and forkserver children do not inherit the job's ConfigService settings.
            runner._federated_plugin_params = _get_federated_plugin_params()
        return runner

    def _get_model_path(self) -> str:
        return resolve_path_under_root(self._model_dir, self.model_file_name, "model_file_name")

    def _xgb_train(self, num_rounds, xgb_params: dict, xgb_options: dict, train_data, val_data) -> xgb.core.Booster:
        """XGBoost training logic.

        Args:
            num_rounds: Number of rounds
            xgb_params: The Boost parameters for XGBoost train method
            xgb_options: Other arguments needed by XGBoost
            train_data: Training data
            val_data: Validation data

        Returns:
            A xgboost booster.
        """
        # Specify validations set to watch performance
        watchlist = [(val_data, "eval"), (train_data, "train")]

        callbacks = [_ProgressCallback(self.logger, self._rank, num_rounds)]
        if self._metrics_writer:
            callbacks.append(MetricsCallback(self._metrics_writer))

        early_stopping_rounds = xgb_options.get("early_stopping_rounds", 0)
        verbose_eval = xgb_options.get("verbose_eval", False)

        model_file = self._pretrained_model_path
        if model_file and os.path.isfile(model_file):
            self.logger.info(f"Pre-trained model is used: {model_file}")
            xgb_model = model_file
        else:
            xgb_model = None

        # Run training, all the features in training API is available.
        bst = xgb.train(
            xgb_params,
            train_data,
            num_rounds,
            evals=watchlist,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=verbose_eval,
            callbacks=callbacks,
            xgb_model=xgb_model,
        )
        if self._rank == 0:
            log_progress(self.logger, "\n  ✓ XGBoost training completed")
        return bst

    def run(self, ctx: dict):
        _check_ctx(ctx)
        self._client_name = ctx[Constant.RUNNER_CTX_CLIENT_NAME]
        self._rank = ctx[Constant.RUNNER_CTX_RANK]
        self._world_size = ctx[Constant.RUNNER_CTX_WORLD_SIZE]
        self._num_rounds = ctx[Constant.RUNNER_CTX_NUM_ROUNDS]
        self._data_split_mode = ctx.get(Constant.RUNNER_CTX_DATA_SPLIT_MODE, 0)
        self._secure_training = ctx.get(Constant.RUNNER_CTX_SECURE_TRAINING, False)
        self._xgb_params = ctx[Constant.RUNNER_CTX_XGB_PARAMS]
        self._xgb_options = ctx.get(Constant.RUNNER_CTX_XGB_OPTIONS, {})
        self._server_addr = ctx[Constant.RUNNER_CTX_SERVER_ADDR]
        self._model_dir = ctx[Constant.RUNNER_CTX_MODEL_DIR]

        use_gpus = self._xgb_options.get("use_gpus", False)
        if use_gpus:
            # mapping each rank to the first GPU if not set
            device = self._xgb_params.get("device", "cuda")
            self.logger.info(f"Training with GPU {device}")
            self._xgb_params["device"] = device

        self.logger.info(
            f"XGB data_split_mode: {self._data_split_mode} secure_training: {self._secure_training} "
            f"params: {self._xgb_params} XGB options: {self._xgb_options}"
        )

        self.logger.info(f"server address is {self._server_addr}")

        communicator_env = {
            "dmlc_communicator": "federated",
            "federated_server_address": f"{self._server_addr}",
            "federated_world_size": self._world_size,
            "federated_rank": self._rank,
        }

        if not self._secure_training:
            self.logger.info("XGBoost non-secure training")
        else:
            xgb_plugin_params = self._federated_plugin_params or _get_federated_plugin_params()

            communicator_env[PLUGIN_PARAM_KEY] = xgb_plugin_params

            self.logger.info(
                f"XGBoost secure training with plugin name: {xgb_plugin_params.get(PLUGIN_KEY_NAME)} "
                f"path: {xgb_plugin_params.get(PLUGIN_KEY_PATH)}"
            )

        self._data_loader.initialize(
            client_id=self._client_name, rank=self._rank, data_split_mode=self._data_split_mode
        )
        with xgb.collective.CommunicatorContext(**communicator_env):
            # Load the data. Dmatrix must be created with column split mode in CommunicatorContext for vertical FL
            train_data, val_data = self._data_loader.load_data()

            bst = self._xgb_train(self._num_rounds, self._xgb_params, self._xgb_options, train_data, val_data)

            # Save the model.
            bst.save_model(self._get_model_path())
            xgb.collective.communicator_print("Finished training\n")

            enable_explainability = self._xgb_options.get("enable_explainability", True)
            if self._data_split_mode == 0 and enable_explainability:
                # Save explainability outputs based on val_data
                try:
                    import matplotlib.pyplot as plt
                    import shap

                    xgb.collective.communicator_print("Generating explainability plots\n")
                    explainer = shap.TreeExplainer(bst)
                    explanation = explainer(val_data)

                    # save the beeswarm plot to png file
                    shap.plots.beeswarm(explanation, show=False)
                    img = plt.gcf()
                    img.subplots_adjust(left=0.3, right=0.9, bottom=0.3, top=0.9)
                    img.savefig(os.path.join(self._model_dir, "shap_beeswarm.png"), bbox_inches="tight")
                    xgb.collective.communicator_print("Finished explainability plots\n")
                except ImportError:
                    xgb.collective.communicator_print(
                        "Warning: shap and/or matplotlib not installed. Skipping explainability plots.\n"
                    )
            elif self._data_split_mode == 0:
                xgb.collective.communicator_print("Skipping explainability plots\n")

        self._stopped = True

    def stop(self):
        # currently no way to stop the runner
        pass

    def is_stopped(self) -> Tuple[bool, int]:
        return self._stopped, 0
