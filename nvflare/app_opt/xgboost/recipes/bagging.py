# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from typing import Optional

from pydantic import BaseModel, field_validator

from nvflare.app_common.widgets.metrics_artifact_writer import MetricsArtifactWriter
from nvflare.app_common.workflows.cyclic_ctl import CyclicController
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from nvflare.app_opt.xgboost.tree_based.bagging_aggregator import XGBBaggingAggregator
from nvflare.app_opt.xgboost.tree_based.model_persistor import XGBModelPersistor
from nvflare.app_opt.xgboost.tree_based.shareable_generator import XGBModelShareableGenerator
from nvflare.job_config.api import FedJob
from nvflare.recipe.spec import Recipe
from nvflare.recipe.utils import _apply_legacy_constructor_config, _validate_per_site_targets


# Internal — not part of the public API
class _XGBBaggingValidator(BaseModel):
    # Allow custom types in validation. Required by Pydantic v2.
    model_config = {"arbitrary_types_allowed": True}

    name: str
    min_clients: int
    training_mode: str
    num_rounds: int
    num_client_bagging: int
    num_local_parallel_tree: int
    local_subsample: float
    learning_rate: float
    objective: str
    max_depth: int
    eval_metric: str
    tree_method: str
    use_gpus: bool
    nthread: int
    lr_mode: str
    save_name: str
    data_loader_id: str

    @field_validator("training_mode")
    @classmethod
    def check_training_mode(cls, v):
        if v not in ["bagging", "cyclic"]:
            raise ValueError("training_mode must be 'bagging' or 'cyclic'")
        return v

    @field_validator("local_subsample")
    @classmethod
    def check_subsample(cls, v):
        if not 0 < v <= 1.0:
            raise ValueError("local_subsample must be between 0 and 1")
        return v

    @field_validator("lr_mode")
    @classmethod
    def check_lr_mode(cls, v):
        if v not in ["uniform", "scaled"]:
            raise ValueError("lr_mode must be 'uniform' or 'scaled'")
        return v


class XGBBaggingRecipe(Recipe):
    """XGBoost Tree-Based Recipe for federated learning (supports Bagging and Cyclic modes).

    Recipe parameters, including ``xgb_params`` and nested ``per_site_config`` values,
    must never contain actual secrets. Read secrets from site environment variables or mounted
    files; references are supported only where documented in :mod:`nvflare.recipe.secrets`.

    This recipe implements tree-based federated XGBoost with two training modes:
    - **Bagging**: Each client trains a local sub-forest, aggregated on server (federated Random Forest)
    - **Cyclic**: Clients train sequentially in rounds, each contributing to the global model

    Args:
        keep_model_history: Keep round-numbered native checkpoints. Defaults to False.
        model_history_interval: Save history at this many rounds when enabled. Defaults to 1.
        name (str): Name of the federated job.
        min_clients (int): The minimum number of clients for the job.
        training_mode (str, optional): Training mode ("bagging" or "cyclic"). Default is "bagging".
        num_rounds (int, optional): Number of training rounds. Default is 1 for bagging, 100 for cyclic.
        num_client_bagging (int, optional): Number of clients for bagging. Default is min_clients.
        num_local_parallel_tree (int, optional): Number of parallel trees per client. Default is 1.
        local_subsample (float, optional): Subsample ratio for local training. Default is 0.8.
        learning_rate (float, optional): Learning rate for XGBoost. Default is 0.1.
        objective (str, optional): Learning objective. Default is "binary:logistic".
        max_depth (int, optional): Maximum tree depth. Default is 8.
        eval_metric (str, optional): Evaluation metric. Default is "auc".
        tree_method (str, optional): Tree construction method. Default is "hist".
        use_gpus (bool, optional): Whether to use GPUs. Default is False.
        nthread (int, optional): Number of threads. Default is 16.
        lr_mode (str, optional): Learning rate mode ("uniform" or "scaled"). Default is "uniform".
        save_name (str, optional): Model save name. Default is "xgboost_model.json".
        data_loader_id (str, optional): ID of the data loader component. Default is "dataloader".
        per_site_config (dict, optional): Deprecated constructor form of per-site configuration.
            New code should call ``set_per_site_config(recipe, config)`` immediately after construction.

    Example:
        .. code-block:: python

            from nvflare.app_opt.xgboost.recipes import XGBBaggingRecipe
            from nvflare.app_opt.xgboost.histogram_based_v2.csv_data_loader import CSVDataLoader
            from nvflare.recipe import SimEnv, set_per_site_config

            # Bagging mode (federated Random Forest) with uniform learning rate
            recipe = XGBBaggingRecipe(
                name="random_forest",
                min_clients=3,
                training_mode="bagging",
                num_rounds=1,
                num_local_parallel_tree=5,
                local_subsample=0.5,
            )
            set_per_site_config(
                recipe,
                {
                    "site-1": {"data_loader": CSVDataLoader(folder="/tmp/data")},
                    "site-2": {"data_loader": CSVDataLoader(folder="/tmp/data")},
                    "site-3": {"data_loader": CSVDataLoader(folder="/tmp/data")},
                },
            )

            # Or with scaled learning rate (data-size dependent)
            recipe = XGBBaggingRecipe(
                name="random_forest_scaled",
                min_clients=3,
                training_mode="bagging",
                lr_mode="scaled",
            )
            set_per_site_config(
                recipe,
                {
                    "site-1": {"data_loader": CSVDataLoader(folder="/tmp/data"), "lr_scale": 0.5},
                    "site-2": {"data_loader": CSVDataLoader(folder="/tmp/data"), "lr_scale": 0.3},
                    "site-3": {"data_loader": CSVDataLoader(folder="/tmp/data"), "lr_scale": 0.2},
                },
            )

            env = SimEnv(num_clients=3)
            run = recipe.execute(env)
    """

    _UNSUPPORTED_SECRET_REF_ATTRS = Recipe._UNSUPPORTED_SECRET_REF_ATTRS | {"per_site_config"}

    def __init__(
        self,
        name: str,
        min_clients: int,
        training_mode: str = "bagging",
        num_rounds: Optional[int] = None,
        num_client_bagging: Optional[int] = None,
        num_local_parallel_tree: int = 1,
        local_subsample: float = 0.8,
        learning_rate: float = 0.1,
        objective: str = "binary:logistic",
        max_depth: int = 8,
        eval_metric: str = "auc",
        tree_method: str = "hist",
        use_gpus: bool = False,
        nthread: int = 16,
        lr_mode: str = "uniform",
        save_name: str = "xgboost_model.json",
        data_loader_id: str = "dataloader",
        per_site_config: Optional[dict[str, dict]] = None,
        keep_model_history: bool = False,
        model_history_interval: int = 1,
    ):
        # Set default num_rounds based on training_mode if not specified
        if num_rounds is None:
            num_rounds = 1 if training_mode == "bagging" else 100

        # Validate inputs internally
        v = _XGBBaggingValidator(
            name=name,
            min_clients=min_clients,
            training_mode=training_mode,
            num_rounds=num_rounds,
            num_client_bagging=num_client_bagging if num_client_bagging is not None else min_clients,
            num_local_parallel_tree=num_local_parallel_tree,
            local_subsample=local_subsample,
            learning_rate=learning_rate,
            objective=objective,
            max_depth=max_depth,
            eval_metric=eval_metric,
            tree_method=tree_method,
            use_gpus=use_gpus,
            nthread=nthread,
            lr_mode=lr_mode,
            save_name=save_name,
            data_loader_id=data_loader_id,
        )

        self.name = v.name
        self.min_clients = v.min_clients
        self.training_mode = v.training_mode
        self.num_rounds = v.num_rounds
        self.num_client_bagging = v.num_client_bagging
        self.num_local_parallel_tree = v.num_local_parallel_tree
        self.local_subsample = v.local_subsample
        self.learning_rate = v.learning_rate
        self.objective = v.objective
        self.max_depth = v.max_depth
        self.eval_metric = v.eval_metric
        self.tree_method = v.tree_method
        self.use_gpus = v.use_gpus
        self.nthread = v.nthread
        self.lr_mode = v.lr_mode
        self.save_name = v.save_name
        self.data_loader_id = v.data_loader_id
        legacy_per_site_config = per_site_config
        self.per_site_config = None

        if self.training_mode == "cyclic" and self.min_clients < 2:
            raise ValueError("Cyclic training requires at least 2 clients (min_clients >= 2).")

        # Configure site-independent job components first. Site apps are added
        # once per-site configuration is known.
        job = self.configure()
        Recipe.__init__(self, job, keep_model_history=keep_model_history, model_history_interval=model_history_interval)

        if legacy_per_site_config is not None:
            _apply_legacy_constructor_config(self, legacy_per_site_config)

    def configure(self):
        """Configure the federated job for XGBoost tree-based training."""
        # Create FedJob
        job = FedJob(name=self.name, min_clients=self.min_clients)
        job.to_server(MetricsArtifactWriter(), id="metrics_artifact_writer")

        # Configure server components
        if self.training_mode == "cyclic":
            controller = CyclicController(
                num_rounds=self.num_rounds,
                persistor_id="persistor",
                shareable_generator_id="shareable_generator",
                task_name="train",
                task_check_period=0.01,
                persist_every_n_rounds=0,
                snapshot_every_n_rounds=0,
            )
        else:
            controller = ScatterAndGather(
                min_clients=self.min_clients,
                num_rounds=self.num_rounds,
                start_round=0,
                aggregator_id="aggregator",
                persistor_id="persistor",
                shareable_generator_id="shareable_generator",
                wait_time_after_min_received=0,
                train_timeout=0,
                allow_empty_global_weights=True,
                task_check_period=0.01,
                persist_every_n_rounds=0,
                snapshot_every_n_rounds=0,
            )
        job.to_server(controller, id="xgb_controller")

        persistor = XGBModelPersistor(save_name=self.save_name)
        job.to_server(persistor, id="persistor")

        shareable_generator = XGBModelShareableGenerator()
        job.to_server(shareable_generator, id="shareable_generator")

        if self.training_mode == "bagging":
            aggregator = XGBBaggingAggregator()
            job.to_server(aggregator, id="aggregator")

        return job

    def _add_client_components(self, job: FedJob, site_name: str, site_config: dict) -> None:
        from nvflare.app_opt.xgboost.tree_based.executor import FedXGBTreeExecutor

        executor = FedXGBTreeExecutor(
            data_loader_id=self.data_loader_id,
            training_mode=self.training_mode,
            num_client_bagging=self.num_client_bagging,
            num_local_parallel_tree=self.num_local_parallel_tree,
            local_subsample=self.local_subsample,
            local_model_path="model.json",
            global_model_path="model_global.json",
            learning_rate=self.learning_rate,
            objective=self.objective,
            max_depth=self.max_depth,
            eval_metric=self.eval_metric,
            tree_method=self.tree_method,
            use_gpus=self.use_gpus,
            nthread=self.nthread,
            lr_scale=site_config.get("lr_scale", 1.0),
            lr_mode=self.lr_mode,
        )
        job.to(executor, site_name, id="xgb_tree_executor")
        job.to(site_config["data_loader"], site_name, id=self.data_loader_id)

    def _apply_per_site_config(self, config: dict[str, dict]) -> None:
        _validate_per_site_targets(config, self.min_clients)
        for site_name, site_config in config.items():
            if site_config.get("data_loader") is None:
                raise ValueError(f"per_site_config for {site_name!r} must include 'data_loader' key")

        self.per_site_config = config

    def _prepare_client_apps(self) -> None:
        self._validate_before_use()
        for site_name, site_config in self.per_site_config.items():
            self._add_client_components(self._job, site_name, site_config)

    def _validate_before_use(self) -> None:
        if not self.configured_sites():
            raise RuntimeError("XGBBaggingRecipe requires set_per_site_config() before export or execution")
