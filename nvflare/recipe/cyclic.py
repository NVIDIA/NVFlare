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

from typing import Any, Dict, Optional, Union

from pydantic import BaseModel, conint

from nvflare import FedJob
from nvflare.app_common.shareablegenerators import FullModelShareableGenerator
from nvflare.app_common.widgets.intime_model_selector import IntimeModelSelector
from nvflare.app_common.widgets.metrics_artifact_writer import MetricsArtifactWriter
from nvflare.app_common.workflows.cyclic_ctl import CyclicController
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.fuel.utils.constants import FrameworkType
from nvflare.fuel.utils.secret_utils import warn_on_unsupported_secret_refs_outside_keys
from nvflare.job_config.script_runner import ScriptRunner
from nvflare.recipe.spec import Recipe


# Internal — not part of the public API
class _CyclicValidator(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    name: str
    model: Any
    initial_ckpt: Optional[str] = None
    num_rounds: int
    min_clients: conint(ge=2)
    train_script: str
    train_args: str
    launch_external_process: bool = False
    command: str = "python3 -u"
    server_expected_format: ExchangeFormat = ExchangeFormat.NUMPY
    params_transfer_type: TransferType = TransferType.FULL
    framework: FrameworkType = FrameworkType.NUMPY
    server_memory_gc_rounds: int = 1
    client_memory_gc_rounds: int = 0
    cuda_empty_cache: bool = False
    task_assignment_timeout: int = 10
    shutdown_timeout: float = 0.0


class CyclicRecipe(Recipe):
    """Cyclic federated learning recipe for sequential model training across clients.

    This recipe implements a cyclic (sequential) federated learning approach where clients
    train one after another in a round-robin fashion, rather than training in parallel.
    Each client receives the model from the previous client, trains on their local data,
    and passes the updated model to the next client.

    The recipe uses the following key components:
    - CyclicController: Manages the sequential workflow and client coordination on the server
    - FullModelShareableGenerator: Handles serialization/deserialization of models for transfer
    - ScriptRunner: Executes client training scripts with specified parameters
    - FedJob: Orchestrates the overall federated learning job configuration

    Args:
        keep_model_history: Keep round-numbered native checkpoints. Defaults to False.
        model_history_interval: Save history at this many rounds when enabled. Defaults to 1.
        name: Name identifier for the federated learning job. Defaults to "cyclic".
        model: Starting model object to begin training. Can be:
            - Model instance (nn.Module, tf.keras.Model, np.ndarray, etc.)
            - Dict config: {"class_path": "module.ClassName", "args": {"param": value}}
            - None: no initial model
        initial_ckpt: Path to a pre-trained checkpoint file. Can be:
            - Relative path: file will be bundled into the job's custom/ directory.
            - Absolute path: treated as a server-side path, used as-is at runtime.
        num_rounds: Number of complete training rounds to execute. Defaults to 2.
        min_clients: Minimum number of clients required to participate. Must be >= 2.
        evaluate_final_model: Ask clients to score the final model for best-model selection. Defaults to False.
            The script must handle ``flare.is_evaluate()`` and return metrics only, including ``accuracy``.
        final_evaluation_timeout: Positive timeout in seconds for final evaluation. Defaults to 6000.
        train_script: Path to the client training script to execute.
        train_args: Additional command-line arguments to pass to the training script.
            Written in clear text into the generated job config, so it must never contain
            actual secret values; see :mod:`nvflare.recipe.secrets` for how to pass secrets.
        launch_external_process: Whether to run training in a separate process. Defaults to False.
        command: Shell command to execute the training script. Defaults to "python3 -u".
        framework: ML framework type for compatibility. Defaults to FrameworkType.NUMPY.
        server_expected_format: Data exchange format between server and clients.
            Defaults to ExchangeFormat.NUMPY.
        params_transfer_type: Method for transferring model parameters.
            Defaults to TransferType.FULL.
        server_memory_gc_rounds: Run memory cleanup (gc.collect + malloc_trim) every N rounds on server.
            Set to 0 to disable. Defaults to 1 (every round).
        task_assignment_timeout: Seconds to wait for the assigned client to request its
            task before moving to the next client. Defaults to 10.
        shutdown_timeout: Seconds to wait for an external client process to exit during
            shutdown. Defaults to 0.0 and only applies when ``launch_external_process=True``.
        server_config_overrides: Advanced shallow overrides for ``CyclicController``.
            Values here take precedence over named constructor parameters.
            ``task_check_period`` must be positive when supplied.
            This dictionary is stored in the job definition and must not contain secrets.
        client_config_overrides: Advanced shallow overrides for ``ScriptRunner``.
            Values here take precedence over named constructor parameters.
            This dictionary is stored in the job definition and must not contain secrets.

    Raises:
        ValidationError: If min_clients < 2 or other parameter validation fails.

    Example:
        >>> recipe = CyclicRecipe(
        ...     name="my_cyclic_job",
        ...     model=my_model,
        ...     num_rounds=5,
        ...     min_clients=3,
        ...     train_script="client_train.py",
        ...     train_args="--epochs 10 --lr 0.01"
        ... )
        >>> # The recipe can then be submitted to the federated learning system
    """

    def __init__(
        self,
        *,
        name: str = "cyclic",
        model: Union[Any, Dict[str, Any], None] = None,
        initial_ckpt: Optional[str] = None,
        num_rounds: int = 2,
        min_clients: int = 2,
        train_script: str,
        train_args: str = "",
        launch_external_process: bool = False,
        command: str = "python3 -u",
        framework: FrameworkType = FrameworkType.NUMPY,
        server_expected_format: ExchangeFormat = ExchangeFormat.NUMPY,
        params_transfer_type: TransferType = TransferType.FULL,
        server_memory_gc_rounds: int = 1,
        client_memory_gc_rounds: int = 0,
        cuda_empty_cache: bool = False,
        task_assignment_timeout: int = 10,
        shutdown_timeout: float = 0.0,
        server_config_overrides: Optional[Dict[str, Any]] = None,
        client_config_overrides: Optional[Dict[str, Any]] = None,
        evaluate_final_model: bool = False,
        final_evaluation_timeout: int = 6000,
        keep_model_history: bool = False,
        model_history_interval: int = 1,
    ):
        # Validate inputs internally
        v = _CyclicValidator(
            name=name,
            model=model,
            initial_ckpt=initial_ckpt,
            num_rounds=num_rounds,
            min_clients=min_clients,
            train_script=train_script,
            train_args=train_args,
            launch_external_process=launch_external_process,
            command=command,
            framework=framework,
            server_expected_format=server_expected_format,
            params_transfer_type=params_transfer_type,
            server_memory_gc_rounds=server_memory_gc_rounds,
            client_memory_gc_rounds=client_memory_gc_rounds,
            cuda_empty_cache=cuda_empty_cache,
            task_assignment_timeout=task_assignment_timeout,
            shutdown_timeout=shutdown_timeout,
        )

        self.name = v.name
        self.model = v.model
        self.initial_ckpt = v.initial_ckpt

        # Validate inputs using shared utilities
        from nvflare.recipe.utils import recipe_model_to_job_model, validate_ckpt

        validate_ckpt(self.initial_ckpt)
        if isinstance(self.model, dict):
            self.model = recipe_model_to_job_model(self.model)

        self.min_clients = v.min_clients
        self.num_rounds = v.num_rounds
        self.train_script = v.train_script
        self.train_args = v.train_args
        self.launch_external_process = v.launch_external_process
        self.command = v.command
        self.framework = v.framework
        self.server_expected_format: ExchangeFormat = v.server_expected_format
        self.params_transfer_type: TransferType = v.params_transfer_type
        self.server_memory_gc_rounds = v.server_memory_gc_rounds
        self.client_memory_gc_rounds = v.client_memory_gc_rounds
        self.cuda_empty_cache = v.cuda_empty_cache
        self.task_assignment_timeout = v.task_assignment_timeout
        self.shutdown_timeout = v.shutdown_timeout
        self.server_config_overrides = server_config_overrides
        self.client_config_overrides = client_config_overrides
        warn_on_unsupported_secret_refs_outside_keys(
            self.client_config_overrides,
            supported_value_keys={"command", "script_args"},
            context="recipe parameter 'client_config_overrides'",
        )

        # Validate that we have at least one model source
        if self.model is None and self.initial_ckpt is None:
            raise ValueError(
                "Must provide either model or initial_ckpt. " "Cannot create a job without a model source."
            )

        job = FedJob(name=name, min_clients=v.min_clients)

        # Setup model persistor first - subclasses override for framework-specific handling
        persistor_id = self._setup_model_and_persistor(job)

        if not persistor_id:
            raise ValueError(
                "Unable to configure a model persistor for CyclicRecipe. "
                "Provide a supported model/framework combination (PyTorch or TensorFlow), "
                "or pass a framework-specific model wrapper with add_to_fed_job()."
            )

        # Define the controller workflow and send to server
        from nvflare.fuel.utils.validation_utils import check_non_negative_int, check_non_negative_number
        from nvflare.recipe.utils import merge_config_overrides

        server_config = merge_config_overrides(
            {
                "num_rounds": self.num_rounds,
                "task_assignment_timeout": self.task_assignment_timeout,
                "persistor_id": persistor_id,
                "shareable_generator_id": "shareable_generator",
                "task_name": "train",
                "memory_gc_rounds": self.server_memory_gc_rounds,
                "evaluate_final_model": evaluate_final_model,
                "final_evaluation_timeout": final_evaluation_timeout,
            },
            self.server_config_overrides,
            "server_config_overrides",
        )
        check_non_negative_int("task_assignment_timeout", server_config.get("task_assignment_timeout"))
        controller = CyclicController(**server_config)
        job.to(controller, "server")
        if controller.evaluate_final_model:
            job.to_server(IntimeModelSelector(key_metric="accuracy"), id="model_selector")
        job.to_server(MetricsArtifactWriter(), id="metrics_artifact_writer")

        shareable_generator = FullModelShareableGenerator()
        job.to_server(shareable_generator, id="shareable_generator")

        client_config = merge_config_overrides(
            {
                "script": self.train_script,
                "script_args": self.train_args,
                "launch_external_process": self.launch_external_process,
                "command": self.command,
                "framework": self.framework,
                "server_expected_format": self.server_expected_format,
                "params_transfer_type": self.params_transfer_type,
                "shutdown_timeout": self.shutdown_timeout,
                "memory_gc_rounds": self.client_memory_gc_rounds,
                "cuda_empty_cache": self.cuda_empty_cache,
            },
            self.client_config_overrides,
            "client_config_overrides",
        )
        check_non_negative_number("shutdown_timeout", client_config.get("shutdown_timeout"))
        executor = ScriptRunner(**client_config)
        job.to_clients(executor)

        super().__init__(job, keep_model_history=keep_model_history, model_history_interval=model_history_interval)

    def _setup_model_and_persistor(self, job) -> str:
        """Setup model wrapper persistor.

        Handles the following model inputs:
        - framework-specific wrappers (objects with ``add_to_fed_job``)

        Returns:
            str: The persistor_id to be used by the controller.
        """
        from nvflare.recipe.utils import extract_persistor_id, prepare_initial_ckpt

        ckpt_path = prepare_initial_ckpt(self.initial_ckpt, job)

        # Model wrapper path (PTModel/TFModel or custom wrapper)
        if hasattr(self.model, "add_to_fed_job"):
            if ckpt_path:
                if not hasattr(self.model, "initial_ckpt"):
                    raise ValueError(
                        f"initial_ckpt is provided, but model wrapper {type(self.model).__name__} "
                        "does not support 'initial_ckpt'."
                    )
                existing_ckpt = getattr(self.model, "initial_ckpt", None)
                if existing_ckpt and existing_ckpt != ckpt_path:
                    raise ValueError(
                        f"Conflicting checkpoint values: model wrapper has initial_ckpt={existing_ckpt}, "
                        f"but recipe initial_ckpt={ckpt_path}."
                    )
                setattr(self.model, "initial_ckpt", ckpt_path)

            result = job.to_server(self.model, id="persistor")
            return extract_persistor_id(result)

        raise ValueError(
            f"Unsupported framework '{self.framework}' for base CyclicRecipe model persistence. "
            "Use a framework-specific CyclicRecipe subclass, or pass a framework-specific "
            "model wrapper with add_to_fed_job()."
        )
