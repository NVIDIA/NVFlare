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

from typing import Literal, Optional, Union

from pydantic import BaseModel, conint, field_validator

from nvflare.app_common.aggregators.collect_and_assemble_model_aggregator import CollectAndAssembleModelAggregator
from nvflare.app_opt.sklearn.joblib_model_param_persistor import JoblibModelParamPersistor, validate_model_path
from nvflare.app_opt.sklearn.kmeans_assembler import KMeansAssembler
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.job_config.script_runner import FrameworkType
from nvflare.recipe.fedavg import FedAvgRecipe


# Internal — not part of the public API
class _KMeansValidator(BaseModel):
    # Allow custom types (e.g., Aggregator) in validation. Required by Pydantic v2.
    model_config = {"arbitrary_types_allowed": True}

    n_clusters: conint(gt=0)
    model_path: Optional[str] = None

    @field_validator("model_path")
    @classmethod
    def validate_model_path_absolute(cls, v):
        if v is not None:
            validate_model_path(v)
        return v


class KMeansFedAvgRecipe(FedAvgRecipe):
    """Federated K-Means with seed sharing and count-weighted center aggregation.

    Recipe parameters, including ``train_args`` and nested ``per_site_config`` values,
    must never contain actual secrets. Read secrets from site environment variables or mounted
    files; references are supported only where documented in :mod:`nvflare.recipe.secrets`.

    A FedAvg controller coordinates rounds, while a custom KMeansAssembler
    combines cluster centers using per-center update counts and historical
    global counts. This is a mini-batch-style running average of corresponding
    centers and does not guarantee equivalence to centralized KMeans.

    Data sharing with the example client:
        Round-zero k-means++ seeds are exact local training feature rows sent
        to the server without labels. Later rounds send centroids and update
        counts, plus a validation metric and training-size metadata. Centers
        can still disclose individual rows, for example with singleton clusters.
        The server sends global centers to clients and persists them. Use this
        workflow only where sharing these rows and statistics is permitted;
        it provides no differential privacy, secure aggregation, or minimum
        cluster-size protection.

    The recipe configures:
    - A federated job with initial n_clusters parameter
    - FedAvg controller for coordinating training rounds
    - Custom KMeansAssembler for mini-batch center aggregation
    - CollectAndAssembleModelAggregator for combining client updates
    - Script runners for client-side training execution

    Training process with the example client:
    - Round 0: Each client selects n_clusters feature rows using k-means++.
      The server fits KMeans to the pooled seeds to initialize global centers.
    - Subsequent rounds: Each client fits a local MiniBatchKMeans model starting
      from global centers, with reassignment disabled to preserve center indices.
      The server updates global centers using local centers and per-center counts.
      These counts describe sampled assignments and can include repeated rows.

    Args:
        evaluate_final_model: Evaluate the final aggregate and include it in best-model selection. Defaults to False.
            Clients must handle evaluation-only tasks and return metrics only.
        final_evaluation_timeout: Positive timeout in seconds for final evaluation. Defaults to 6000.
        keep_model_history: Keep round-numbered native checkpoints. Defaults to False.
        model_history_interval: Save history at this many rounds when enabled. Defaults to 1.
        name: Name of the federated learning job. Defaults to "kmeans_fedavg".
        min_clients: Minimum number of clients required to start a training round.
        num_rounds: Total federated rounds, including round-zero initialization.
            Defaults to 5 (one initialization round and four training rounds).
        n_clusters: Number of clusters for K-Means. Defaults to 3.
        model_path: Absolute path to a saved model file (.joblib).
            If provided, the file must exist at runtime. Used to load previously
            saved cluster centers.
        train_script: Path to the training script that will be executed on each client.
        train_args: Command line arguments to pass to the training script as a string or pre-tokenized argv.
        launch_external_process: Whether to launch the script in external process. Defaults to False.
        command: If launch_external_process=True, command to run script as a string or pre-tokenized argv.
            Defaults to "python3 -u".
        per_site_config: Deprecated constructor form of per-site configuration. New code should call
            ``set_per_site_config(recipe, config)`` immediately after construction. Nested values become
            part of the generated job definition and must not contain secrets.
        key_metric: Metric used to determine if the model is globally best. If validation metrics are
            a dict, key_metric selects the metric used for global model selection. Higher values must
            indicate a better model. Defaults to "metrics"
            (which corresponds to the homogeneity score sent by the K-Means client).
        key_metric_mode: One of "min" or "max". Use "min" when lower key_metric values are better
            and "max" when higher values are better. Defaults to "max".

        execution_lifetime: Keep client compute for the job (default) or recreate it for each task.
            Task lifetime requires a configured Kubernetes or Slurm site and in-process script execution.
            Scripts retaining local state must restore it from a native checkpoint.

    Example:
        Basic usage with same config for all clients:

        ```python
        recipe = KMeansFedAvgRecipe(
            name="kmeans_iris",
            min_clients=3,
            num_rounds=5,
            n_clusters=3,
            train_script="src/kmeans_fl.py",
            train_args="--data_path /tmp/data/iris.csv",
        )

        from nvflare.recipe import SimEnv
        env = SimEnv(num_clients=3)
        run = recipe.execute(env)
        print("Result:", run.get_result())
        ```

        Per-site configuration:

        ```python
        from nvflare.app_opt.sklearn import KMeansFedAvgRecipe
        from nvflare.recipe import set_per_site_config

        recipe = KMeansFedAvgRecipe(
            name="kmeans_iris",
            min_clients=3,
            num_rounds=5,
            n_clusters=3,
            train_script="src/kmeans_fl.py",
        )
        set_per_site_config(
            recipe,
            {
                "site-1": {"train_args": "--data_path /tmp/data/site1.csv --train_start 0 --train_end 50"},
                "site-2": {"train_args": "--data_path /tmp/data/site2.csv --train_start 50 --train_end 100"},
                "site-3": {"train_args": "--data_path /tmp/data/site3.csv --train_start 100 --train_end 150"},
            },
        )
        ```

    Note:
        This recipe uses a custom KMeansAssembler that implements the mini-batch
        K-Means aggregation logic. The assembler maintains historical center and
        count information across rounds for count-weighted center updates.
    """

    def __init__(
        self,
        *,
        name: str = "kmeans_fedavg",
        min_clients: int,
        num_rounds: int = 5,
        n_clusters: int = 3,
        model_path: Optional[str] = None,
        train_script: str,
        train_args: Union[str, list[str]] = "",
        launch_external_process: bool = False,
        command: Union[str, list[str]] = "python3 -u",
        per_site_config: Optional[dict[str, dict]] = None,
        key_metric: str = "metrics",  # Matches client's metric key
        key_metric_mode: Literal["min", "max"] = "max",
        execution_lifetime: str = "job",
        evaluate_final_model: bool = False,
        final_evaluation_timeout: int = 6000,
        keep_model_history: bool = False,
        model_history_interval: int = 1,
    ):
        v = _KMeansValidator(n_clusters=n_clusters, model_path=model_path)
        self.n_clusters = v.n_clusters
        self.model_path = v.model_path

        # Create KMeans-specific persistor
        persistor = JoblibModelParamPersistor(
            initial_params={"n_clusters": n_clusters},
            model_path=model_path,
        )

        # K-Means uses custom assembler for mini-batch aggregation
        assembler = KMeansAssembler()
        assembler_id = "kmeans_assembler"

        # Use ModelAggregator adapter for clean integration with FedAvg
        aggregator = CollectAndAssembleModelAggregator(assembler_id=assembler_id)

        # Call the unified FedAvgRecipe with KMeans-specific settings
        super().__init__(
            name=name,
            min_clients=min_clients,
            num_rounds=num_rounds,
            train_script=train_script,
            train_args=train_args,
            aggregator=aggregator,
            launch_external_process=launch_external_process,
            command=command,
            framework=FrameworkType.RAW,
            server_expected_format=ExchangeFormat.RAW,
            params_transfer_type=TransferType.FULL,
            model_persistor=persistor,
            per_site_config=per_site_config,
            key_metric=key_metric,
            key_metric_mode=key_metric_mode,
            execution_lifetime=execution_lifetime,
            evaluate_final_model=evaluate_final_model,
            final_evaluation_timeout=final_evaluation_timeout,
            keep_model_history=keep_model_history,
            model_history_interval=model_history_interval,
        )
        self._job.to_server(assembler, id=assembler_id)
