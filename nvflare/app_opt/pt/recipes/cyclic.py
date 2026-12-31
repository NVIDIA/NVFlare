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

from nvflare.app_opt.pt.job_config.model import PTModel
from nvflare.client.config import ExchangeFormat, TransferType
from nvflare.fuel.utils.constants import FrameworkType
from nvflare.recipe.cyclic import CyclicRecipe as BaseCyclicRecipe
from nvflare.recipe.utils import extract_persistor_id, merge_config_overrides


class CyclicRecipe(BaseCyclicRecipe):
    """PyTorch-specific Cyclic federated learning recipe.

    Recipe parameters, including ``train_args`` and config override dictionaries,
    must never contain actual secret values. Read secrets from site environment variables or
    mounted files; references are supported only where documented in :mod:`nvflare.recipe.secrets`.

    Args:
        keep_model_history: Keep round-numbered native checkpoints. Defaults to False.
        model_history_interval: Save history at this many rounds when enabled. Defaults to 1.
        name: Name identifier for the federated learning job. Defaults to "cyclic".
        model: Starting model object to begin training. Can be:
            - nn.Module instance
            - Dict config: {"path": "module.ClassName", "args": {"param": value}}
            - PTModel instance (already wrapped)
            - None: no initial model
        initial_ckpt: Path to a pre-trained checkpoint file. Can be:
            - Relative path: file will be bundled into the job's custom/ directory.
            - Absolute path: treated as a server-side path, used as-is at runtime.
            Note: PyTorch requires model when using initial_ckpt (for architecture).
        num_rounds: Number of complete training rounds to execute. Defaults to 2.
        min_clients: Minimum number of clients required to participate. Must be >= 2.
        evaluate_final_model: Ask clients to score the final model for best-model selection. Defaults to False.
            Clients must return metrics only, including ``accuracy``.
        final_evaluation_timeout: Positive timeout in seconds for final evaluation. Defaults to 6000.
        auto_validate: Enable automatic evaluation in Lightning step sync. With compute_metrics(batch),
            score each incoming model and answer validation requests. With validation_step() alone,
            answer standalone requests only. Defaults to False. Set evaluate_final_model separately.
        train_script: Path to the client training script to execute.
        train_args: Additional command-line arguments to pass to the training script.
        launch_external_process: Whether to run training in a separate process. Defaults to False.
        command: Shell command to execute the training script. Defaults to "python3 -u".
        framework: ML framework type for compatibility. Defaults to FrameworkType.PYTORCH.
        server_expected_format: Data exchange format between server and clients. Defaults to PyTorch.
        params_transfer_type: Method for transferring model parameters.
        server_memory_gc_rounds: Run memory cleanup every N rounds on server. Defaults to 1.
        task_assignment_timeout: Seconds to wait for the assigned client to request its task.
        shutdown_timeout: Seconds to wait for an external client process during shutdown.
        server_config_overrides: Advanced shallow overrides for the server controller.
        client_config_overrides: Advanced shallow overrides for the client script runner.
    """

    def __init__(
        self,
        *,
        name: str = "cyclic",
        model: Union[Any, dict[str, Any], None] = None,
        initial_ckpt: Optional[str] = None,
        num_rounds: int = 2,
        min_clients: int = 2,
        train_script: str,
        train_args: str = "",
        launch_external_process: bool = False,
        command: str = "python3 -u",
        framework: FrameworkType = FrameworkType.PYTORCH,
        server_expected_format: ExchangeFormat = ExchangeFormat.PYTORCH,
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
        auto_validate: bool = False,
    ):
        # Validate initial_ckpt early (base class won't see it since we pass None)
        from nvflare.recipe.utils import validate_ckpt

        if not isinstance(auto_validate, bool):
            raise TypeError("auto_validate must be a bool")
        validate_ckpt(initial_ckpt)

        # Store initial_ckpt for _setup_model_and_persistor; wrap model with PTModel there
        self._pt_initial_ckpt = initial_ckpt
        if model is None and initial_ckpt is None:
            model_to_pass = None
        elif isinstance(model, PTModel):
            model_to_pass = model
            self._pt_initial_ckpt = None  # Already handled by PTModel wrapper
        else:
            # Don't wrap yet — prepare_initial_ckpt needs the job which doesn't exist yet
            model_to_pass = model

        super().__init__(
            name=name,
            model=model_to_pass,
            initial_ckpt=None,  # Handled in _setup_model_and_persistor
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
            server_config_overrides=server_config_overrides,
            client_config_overrides=merge_config_overrides(
                {"auto_validate": auto_validate}, client_config_overrides, "client_config_overrides"
            ),
            evaluate_final_model=evaluate_final_model,
            final_evaluation_timeout=final_evaluation_timeout,
            keep_model_history=keep_model_history,
            model_history_interval=model_history_interval,
        )

    def _setup_model_and_persistor(self, job) -> str:
        """Override to handle PyTorch-specific model setup with relative ckpt support."""
        if self.model is None and self._pt_initial_ckpt is None:
            return ""

        pt_model = self.model
        if not hasattr(pt_model, "add_to_fed_job"):
            from nvflare.recipe.utils import resolve_initial_ckpt

            ckpt_path = resolve_initial_ckpt(self._pt_initial_ckpt, getattr(self, "_prepared_initial_ckpt", None), job)
            if self.model is None:
                if not ckpt_path:
                    return ""
                raise ValueError("FrameworkType.PYTORCH requires 'model' when using initial_ckpt.")
            pt_model = PTModel(
                model=self.model,
                initial_ckpt=ckpt_path,
                allow_numpy_conversion=self.server_expected_format != ExchangeFormat.PYTORCH,
            )

        # Cyclic uses a plain FedJob. Keep the wrapper's locator for post-training evaluation.
        result = job.to_server(pt_model, id="persistor")
        persistor_id = extract_persistor_id(result)
        job.comp_ids.update(result if isinstance(result, dict) else {"persistor_id": persistor_id})
        return persistor_id
