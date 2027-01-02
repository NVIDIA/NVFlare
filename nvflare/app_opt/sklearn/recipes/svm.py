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

from pydantic import BaseModel, field_validator

from nvflare.app_common.aggregators.collect_and_assemble_model_aggregator import CollectAndAssembleModelAggregator
from nvflare.app_opt.sklearn.joblib_model_param_persistor import JoblibModelParamPersistor, validate_model_path
from nvflare.app_opt.sklearn.svm_assembler import SVMAssembler
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.job_config.script_runner import FrameworkType
from nvflare.recipe.fedavg import FedAvgRecipe


# Internal — not part of the public API
class _SVMValidator(BaseModel):
    # Allow custom types (e.g., Aggregator) in validation. Required by Pydantic v2.
    model_config = {"arbitrary_types_allowed": True}

    kernel: Literal["linear", "poly", "rbf", "sigmoid"]
    model_path: Optional[str] = None

    @field_validator("model_path")
    @classmethod
    def validate_model_path_absolute(cls, v):
        if v is not None:
            validate_model_path(v)
        return v


class SVMFedAvgRecipe(FedAvgRecipe):
    """A recipe for Federated SVM with Scikit-learn.

    Recipe parameters, including ``train_args`` and nested ``per_site_config`` values,
    must never contain actual secrets. Read secrets from site environment variables or mounted
    files; references are supported only where documented in :mod:`nvflare.recipe.secrets`.

    This recipe implements two stages of SVM training by pooling support records.
    Each local SVC selects exact training feature rows and their labels, which
    are sent to the server. The server fits an SVC on the pooled records and
    sends its selected support rows and labels to clients sampled for round 1.
    The round-1 cohort can differ from the round-0 contributors. Use this recipe
    only when these records may be shared with the server and round-1 clients.
    It does not provide differential privacy or secure aggregation. Despite
    the recipe name, it does not average SVM model parameters.

    - Round 0: Sampled clients fit local SVCs; the server refits on their support records.
    - Round 1: Sampled clients refit on server-selected support records and validate locally.

    The recipe configures:
    - A federated job with kernel parameter
    - FedAvg controller (2 rounds)
    - CollectAndAssembleModelAggregator with SVMAssembler for support vector aggregation
    - Script runners for client-side training execution

    Training Process:
    - Round 0 (Training): Each sampled client fits a local SVC and sends its selected
      training feature rows and labels. The server fits an SVC on the pooled
      records and extracts its support rows and labels.
    - Round 1 (Validation): Each sampled client fits an SVC on the global support
      records and validates against its local validation data.

    Args:
        evaluate_final_model: Evaluate the final aggregate and include it in best-model selection. Defaults to False.
            Clients must handle evaluation-only tasks and return metrics only.
        final_evaluation_timeout: Positive timeout in seconds for final evaluation. Defaults to 6000.
        keep_model_history: Keep round-numbered native checkpoints. Defaults to False.
        model_history_interval: Save history at this many rounds when enabled. Defaults to 1.
        name: Name of the federated learning job. Defaults to "svm_fedavg".
        min_clients: Minimum number of clients required to start and number sampled per round.
        kernel: Kernel type for SVM. Options: 'linear', 'poly', 'rbf', 'sigmoid'.
            Defaults to 'rbf'.
        model_path: Absolute path to a saved model file (.joblib).
            If provided, the file must exist at runtime. Used to load previously
            saved support vectors.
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
            indicate a better model. Defaults to "AUC"
            (which corresponds to the ROC AUC score sent by the SVM client in round 1).
        key_metric_mode: One of "min" or "max". Use "min" when lower key_metric values are better
            and "max" when higher values are better. Defaults to "max".

        execution_lifetime: Keep client compute for the job (default) or recreate it for each task.
            Task lifetime requires a configured Kubernetes or Slurm site and in-process script execution.
            Scripts retaining local state must restore it from a native checkpoint.

    Example:
        Basic usage with same config for all clients:

        ```python
        recipe = SVMFedAvgRecipe(
            name="svm_cancer",
            min_clients=3,
            kernel="rbf",
            train_script="client.py",
            train_args="--data_path /tmp/data/cancer.csv",
        )

        from nvflare.recipe import SimEnv
        env = SimEnv(num_clients=3)
        run = recipe.execute(env)
        print("Result:", run.get_result())
        ```

        Per-site configuration:

        ```python
        from nvflare.app_opt.sklearn import SVMFedAvgRecipe
        from nvflare.recipe import set_per_site_config

        recipe = SVMFedAvgRecipe(
            name="svm_cancer",
            min_clients=3,
            kernel="rbf",
            train_script="client.py",
        )
        set_per_site_config(
            recipe,
            {
                "site-1": {"train_args": "--data_path /tmp/data/site1.csv --train_start 0 --train_end 100"},
                "site-2": {"train_args": "--data_path /tmp/data/site2.csv --train_start 100 --train_end 200"},
                "site-3": {"train_args": "--data_path /tmp/data/site3.csv --train_start 200 --train_end 300"},
            },
        )
        ```

    Note:
        This recipe uses CollectAndAssembleModelAggregator with SVMAssembler to
        pool support records. Both SVM training stages occur in round 0; round 1
        is used for validation.
    """

    def __init__(
        self,
        *,
        name: str = "svm_fedavg",
        min_clients: int,
        kernel: Literal["linear", "poly", "rbf", "sigmoid"] = "rbf",
        model_path: Optional[str] = None,
        train_script: str,
        train_args: Union[str, list[str]] = "",
        launch_external_process: bool = False,
        command: Union[str, list[str]] = "python3 -u",
        per_site_config: Optional[dict[str, dict]] = None,
        key_metric: str = "AUC",  # Matches client's metric key
        key_metric_mode: Literal["min", "max"] = "max",
        execution_lifetime: str = "job",
        evaluate_final_model: bool = False,
        final_evaluation_timeout: int = 6000,
        keep_model_history: bool = False,
        model_history_interval: int = 1,
    ):
        v = _SVMValidator(kernel=kernel, model_path=model_path)
        self.kernel = v.kernel
        self.model_path = v.model_path

        # Create SVM-specific persistor
        persistor = JoblibModelParamPersistor(
            initial_params={"kernel": self.kernel},
            model_path=model_path,
        )

        # Create SVMAssembler (will be added to job after super().__init__)
        self._svm_assembler = SVMAssembler(kernel=self.kernel)

        # Create CollectAndAssembleModelAggregator that will use the SVMAssembler
        # The assembler is fetched lazily at runtime via the assembler_id
        aggregator = CollectAndAssembleModelAggregator(assembler_id="svm_assembler")

        # Call the unified FedAvgRecipe with SVM-specific settings
        # Note: SVM only needs 2 rounds (round 0 for training, round 1 for validation)
        super().__init__(
            name=name,
            min_clients=min_clients,
            num_rounds=2,  # Fixed for SVM: training + validation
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

        # Add the SVMAssembler as a component to the job
        # CollectAndAssembleModelAggregator will fetch it by ID at runtime
        self._job.to_server(self._svm_assembler, id="svm_assembler")
