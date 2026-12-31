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

import os
from typing import Any, Literal, Optional, Union

from nvflare.apis.dxo import DataKind
from nvflare.app_common.abstract.aggregator import Aggregator
from nvflare.app_common.abstract.model_locator import ModelLocator
from nvflare.app_common.abstract.model_persistor import ModelPersistor
from nvflare.client.config import ExchangeFormat, TransferType, normalize_exchange_format
from nvflare.fuel.utils.constants import FrameworkType
from nvflare.recipe.fedavg import FedAvgRecipe as UnifiedFedAvgRecipe


class FedAvgRecipe(UnifiedFedAvgRecipe):
    """A recipe for implementing Federated Averaging (FedAvg) for PyTorch.

    Recipe parameters, including ``train_args`` and nested ``per_site_config`` values,
    must never contain actual secrets. Read secrets from site environment variables or mounted
    files; references are supported only where documented in :mod:`nvflare.recipe.secrets`.

    FedAvg is a fundamental federated learning algorithm that aggregates model updates
    from multiple clients by computing a weighted average based on the amount of local
    training data. This recipe sets up a complete federated learning workflow with
    memory-efficient InTime aggregation.

    The recipe configures:
    - A federated job with initial model (optional)
    - FedAvg controller with InTime aggregation for memory efficiency
    - Optional early stopping and model selection
    - Script runners for client-side training execution

    Args:
        evaluate_final_model: Evaluate the final aggregate and include it in best-model selection. Defaults to False.
            Clients must handle evaluation-only tasks and return metrics only.
        final_evaluation_timeout: Positive timeout in seconds for final evaluation. Defaults to 6000.
        keep_model_history: Keep round-numbered native checkpoints. Defaults to False.
        model_history_interval: Save history at this many rounds when enabled. Defaults to 1.
        auto_validate: Enable automatic evaluation in Lightning step sync. With compute_metrics(batch),
            score each incoming model and answer validation requests. With validation_step() alone,
            answer standalone requests only. Defaults to False. Set evaluate_final_model separately.
        name: Name of the federated learning job. Defaults to "fedavg".
        model: Initial model to start federated training with. Can be:
            - nn.Module instance
            - Dict config: {"class_path": "module.ClassName", "args": {"param": value}}
            - None: no initial model
        initial_ckpt: Absolute path to a pre-trained checkpoint file. The file may not
            exist locally as it could be on the server. Used to load initial weights.
            With enable_disk_aggregation=True, may also be a Hugging Face safetensors index
            or checkpoint directory. Memory mode requires model for architecture.
        min_clients: Minimum number of clients required to start a training round.
        num_rounds: Number of federated training rounds to execute. Defaults to 2.
        train_script: Path to the training script that will be executed on each client.
        train_args: Command line arguments to pass to the training script as a string or pre-tokenized argv.
        aggregator: Custom aggregator (ModelAggregator) for combining client model updates.
            Must implement accept_model(), aggregate_model(), reset_stats() methods.
            If None, uses built-in memory-efficient weighted averaging.
        aggregator_data_kind: Data kind to use for the aggregator. When a custom aggregator
            declares expected_data_kind, the declaration must match. Defaults to DataKind.WEIGHTS.
        launch_external_process (bool): Whether to launch the script in external process. Defaults to False.
        command (str): If launch_external_process=True, command to run script (prepended to script). Defaults to "python3 -u".
        server_expected_format (str): Parameter exchange format. Defaults to PyTorch for built-in
            PyTorch persistence. A supplied PTFileModelPersistor with allow_numpy_conversion=True
            selects NumPy when the format is omitted. Other custom persistors retain the NumPy
            fallback. An explicit format takes precedence. All sites must use the same format.
            For NumPy exchange with NumPy or TensorFlow trainers, configure NumPy on the
            recipe and enable conversion on a supplied PTFileModelPersistor.
            For ``framework="raw"``, set the format on the recipe. Explicit settings at every
            site also work if they match the recipe and persistor. RAW scripts receive the
            initial weights unchanged and must return updates in the same format.
            Disk aggregation requires PyTorch.
        params_transfer_type (str): How to transfer the parameters. DIFF enables automatic difference
            calculation for full-model client results. A client's FLModel.params_type remains authoritative.
            Defaults to TransferType.FULL.
        model_persistor: Custom model persistor. If None, PTFileModelPersistor will be used.
            A supplied PTFileModelPersistor preserves tensors by default; set allow_numpy_conversion=True
            to request NumPy conversion. The recipe does not change the supplied persistor's policy.
        model_locator: Custom model locator. If None, PTFileModelLocator will be used.
        per_site_config: Deprecated constructor form. New code should call
            ``set_per_site_config(recipe, config)`` immediately after construction.
        launch_once: Whether external process is launched once or per task. Defaults to True.
        launch_timeout: Seconds to wait for an external process to launch and establish its
            Client API session. ``None`` disables this timeout. Defaults to 300.0.
        shutdown_timeout: Seconds to wait before shutdown. Defaults to 0.0.
        key_metric: Metric used to determine if the model is globally best. Defaults to "accuracy".
        key_metric_mode: One of "min" or "max". Use "min" when lower key_metric values are better
            and "max" when higher values are better. If omitted and stop_cond uses the same metric,
            the mode is inferred from its comparison operator; otherwise it defaults to "max".
        stop_cond: Early stopping condition based on metric. String literal in the format of
            '<key> <op> <value>' (e.g. "accuracy >= 80"). If None, early stopping is disabled.
        patience: Number of rounds with no improvement after which FL will be stopped.
        best_model_filename: Filename for saving the best model. If unset, the default
            PyTorch persistor uses DefaultCheckpointFileName.BEST_GLOBAL_MODEL.
        save_filename: Deprecated alias for best_model_filename. If both are specified, they must match.
        exclude_vars: Regex pattern for variables to exclude from aggregation.
        aggregation_weights: Per-client aggregation weights dict. Defaults to equal weights.
        enable_tensor_disk_offload: Enable disk-backed tensor offload for incoming streamed payloads.
            None selects True with disk aggregation and False otherwise. Explicit False is
            incompatible with enable_disk_aggregation=True.
        enable_disk_aggregation: Enable tensor-at-a-time server aggregation and safetensors model persistence.
            Requires initial_ckpt and PyTorch exchange, which the recipe selects automatically.
            Supports FULL/DIFF, exclusions and early stopping. Custom model components,
            checkpoint filenames, model locators and historical snapshots are unsupported.
    Example:
        Basic usage with early stopping:

        ```python
        recipe = FedAvgRecipe(
            name="my_fedavg_job",
            model=pretrained_model,
            min_clients=2,
            num_rounds=10,
            train_script="client.py",
            train_args="--epochs 5 --batch_size 32",
            stop_cond="accuracy >= 95",
            patience=3
        )
        ```

    Note:
        Memory mode accumulates results as they arrive. Disk mode retains client tensor
        references and aggregates one key at a time after the round's transfers complete.
    """

    def __init__(
        self,
        *,
        name: str = "fedavg",
        model: Union[Any, dict[str, Any], None] = None,
        initial_ckpt: Optional[str] = None,
        min_clients: int,
        num_rounds: int = 2,
        train_script: str,
        train_args: Union[str, list[str]] = "",
        aggregator: Optional[Aggregator] = None,
        aggregator_data_kind: Optional[DataKind] = DataKind.WEIGHTS,
        launch_external_process: bool = False,
        command: Union[str, list[str]] = "python3 -u",
        server_expected_format: Optional[ExchangeFormat] = None,
        params_transfer_type: TransferType = TransferType.FULL,
        model_persistor: Optional[ModelPersistor] = None,
        model_locator: Optional[ModelLocator] = None,
        per_site_config: Optional[dict[str, dict]] = None,
        launch_once: bool = True,
        launch_timeout: Optional[float] = 300.0,
        shutdown_timeout: float = 0.0,
        key_metric: str = "accuracy",
        key_metric_mode: Optional[Literal["min", "max"]] = None,
        # New FedAvg features
        stop_cond: Optional[str] = None,
        patience: Optional[int] = None,
        best_model_filename: Optional[str] = None,
        save_filename: Optional[str] = None,
        exclude_vars: Optional[str] = None,
        aggregation_weights: Optional[dict[str, float]] = None,
        server_memory_gc_rounds: int = 0,
        sampling_seed: Optional[int] = None,
        enable_tensor_disk_offload: Optional[bool] = None,
        client_memory_gc_rounds: int = 0,
        cuda_empty_cache: bool = False,
        enable_disk_aggregation: bool = False,
        execution_lifetime: str = "job",
        evaluate_final_model: bool = False,
        final_evaluation_timeout: int = 6000,
        keep_model_history: bool = False,
        model_history_interval: int = 1,
        auto_validate: bool = False,
    ):
        self._server_format_explicit = server_expected_format is not None
        if not isinstance(auto_validate, bool):
            raise TypeError("auto_validate must be a bool")
        self.auto_validate = auto_validate
        self.enable_disk_aggregation = enable_disk_aggregation
        if enable_tensor_disk_offload is None:
            enable_tensor_disk_offload = enable_disk_aggregation
        if enable_disk_aggregation:
            if not enable_tensor_disk_offload:
                raise ValueError("enable_disk_aggregation=True requires enable_tensor_disk_offload=True")
            if model is not None or aggregator is not None or model_persistor is not None or model_locator is not None:
                raise ValueError("disk aggregation configures its own model, aggregator and persistor; no locator")
            if best_model_filename is not None or save_filename is not None:
                raise ValueError("disk aggregation uses fixed current/saved checkpoint filenames")
            if not isinstance(initial_ckpt, str) or not initial_ckpt:
                raise ValueError("disk aggregation requires a safetensors initial_ckpt")
            if initial_ckpt.endswith(".json") and not os.path.isabs(initial_ckpt):
                raise ValueError("disk aggregation requires an absolute server path for a safetensors index")
            if server_expected_format not in (None, ExchangeFormat.PYTORCH):
                raise ValueError("disk aggregation requires PyTorch exchange")
            from nvflare.app_opt.pt.disk_fedavg_components import DiskFedAvgAggregator

            aggregator = DiskFedAvgAggregator(aggregation_weights=aggregation_weights, exclude_vars=exclude_vars)
            server_expected_format = ExchangeFormat.PYTORCH
        elif server_expected_format is None:
            from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

            if model_persistor is None or (
                isinstance(model_persistor, PTFileModelPersistor) and not model_persistor.allow_numpy_conversion
            ):
                server_expected_format = ExchangeFormat.PYTORCH
            else:
                server_expected_format = ExchangeFormat.NUMPY

        # Store PyTorch-specific model_locator before calling parent
        self._pt_model_locator = model_locator

        # Call the unified FedAvgRecipe with PyTorch-specific settings
        super().__init__(
            name=name,
            model=model,
            initial_ckpt=initial_ckpt,
            min_clients=min_clients,
            num_rounds=num_rounds,
            train_script=train_script,
            train_args=train_args,
            aggregator=aggregator,
            aggregator_data_kind=aggregator_data_kind,
            launch_external_process=launch_external_process,
            command=command,
            framework=FrameworkType.PYTORCH,
            server_expected_format=server_expected_format,
            params_transfer_type=params_transfer_type,
            model_persistor=model_persistor,
            per_site_config=per_site_config,
            launch_once=launch_once,
            launch_timeout=launch_timeout,
            shutdown_timeout=shutdown_timeout,
            key_metric=key_metric,
            key_metric_mode=key_metric_mode,
            stop_cond=stop_cond,
            patience=patience,
            best_model_filename=best_model_filename,
            save_filename=save_filename,
            exclude_vars=exclude_vars,
            aggregation_weights=aggregation_weights,
            server_memory_gc_rounds=server_memory_gc_rounds,
            sampling_seed=sampling_seed,
            enable_tensor_disk_offload=enable_tensor_disk_offload,
            client_memory_gc_rounds=client_memory_gc_rounds,
            cuda_empty_cache=cuda_empty_cache,
            execution_lifetime=execution_lifetime,
            evaluate_final_model=evaluate_final_model,
            final_evaluation_timeout=final_evaluation_timeout,
            keep_model_history=keep_model_history,
            model_history_interval=model_history_interval,
        )

    def _setup_model_and_persistor(self, job) -> str:
        """Override to handle PyTorch-specific model setup."""
        from nvflare.recipe.utils import extract_persistor_id, resolve_initial_ckpt, setup_custom_persistor

        if self.enable_disk_aggregation:
            from nvflare.app_opt.pt.disk_fedavg_components import DiskFedAvgPersistor

            ckpt_path = resolve_initial_ckpt(self.initial_ckpt, getattr(self, "_prepared_initial_ckpt", None), job)
            self.model_persistor = DiskFedAvgPersistor(ckpt_path)

        persistor_id = setup_custom_persistor(job=job, model_persistor=self.model_persistor)
        if persistor_id:
            if hasattr(job, "comp_ids"):
                job.comp_ids["persistor_id"] = persistor_id
                if self._pt_model_locator is not None:
                    locator_id = job.to_server(self._pt_model_locator, id="locator")
                    if isinstance(locator_id, str) and locator_id:
                        job.comp_ids["locator_id"] = locator_id
            return persistor_id

        from nvflare.app_opt.pt.job_config.model import PTModel

        ckpt_path = resolve_initial_ckpt(self.initial_ckpt, getattr(self, "_prepared_initial_ckpt", None), job)
        if self.model is None and ckpt_path:
            raise ValueError("FrameworkType.PYTORCH requires 'model' when using initial_ckpt.")
        if self.model is None:
            return ""

        # Disable numpy conversion when using tensor format to keep PyTorch tensors.
        allow_numpy_conversion = self.server_expected_format != ExchangeFormat.PYTORCH
        pt_model = PTModel(
            model=self.model,
            initial_ckpt=ckpt_path,
            locator=self._pt_model_locator,
            allow_numpy_conversion=allow_numpy_conversion,
            best_model_filename=self.best_model_filename,
        )
        result = job.to_server(pt_model, id="persistor")
        if isinstance(result, dict) and hasattr(job, "comp_ids"):
            job.comp_ids.update(result)
        persistor_id = extract_persistor_id(result)
        if persistor_id and hasattr(job, "comp_ids"):
            job.comp_ids.setdefault("persistor_id", persistor_id)
        return persistor_id

    def _apply_per_site_config(self, config):
        formats = {
            normalize_exchange_format(
                self._site_value(site_config, "server_expected_format", self.server_expected_format),
                "server_expected_format",
            )
            for site_config in config.values()
        }
        if len(formats) > 1:
            names = ", ".join(sorted(fmt.value for fmt in formats))
            raise ValueError(
                "All sites must use the same server_expected_format so the server can average their updates. "
                f"Got {names}. Set a common format on the recipe and remove conflicting site overrides."
            )
        self._validate_initial_format(config, next(iter(formats)))
        super()._apply_per_site_config(config)

    def _validate_initial_format(self, config, site_format):
        from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

        # The server persistor is built before site overrides. RAW bypasses conversion in both directions.
        frameworks = {site.get("framework") for site in config.values()}
        raw = FrameworkType.RAW in frameworks
        if raw and (
            site_format != self.server_expected_format
            or (
                not self._server_format_explicit
                and any(site.get("server_expected_format") is None for site in config.values())
            )
        ):
            raise ValueError(
                'With framework="raw", set an explicit server_expected_format on the recipe and remove conflicting '
                "site overrides. RAW scripts receive the initial weights unchanged and must return the same format."
            )
        if site_format == ExchangeFormat.RAW:
            return

        initial_format = self.server_expected_format
        if isinstance(self.model_persistor, PTFileModelPersistor):
            initial_format = (
                ExchangeFormat.NUMPY if self.model_persistor.allow_numpy_conversion else ExchangeFormat.PYTORCH
            )
        if site_format == initial_format:
            return
        if raw:
            raise ValueError(
                'With framework="raw", the supplied PTFileModelPersistor must match server_expected_format. '
                f"Check allow_numpy_conversion. The persistor loads {initial_format.value} weights."
            )
        # Neither NumPy pass-through nor the Keras layer adapter converts incoming tensors to arrays.
        if site_format == ExchangeFormat.NUMPY and frameworks.intersection(
            {FrameworkType.NUMPY, FrameworkType.TENSORFLOW}
        ):
            raise ValueError(
                "NumPy exchange with a NumPy or TensorFlow trainer requires array weights. "
                "Set server_expected_format=ExchangeFormat.NUMPY on the recipe and "
                "allow_numpy_conversion=True on a supplied PTFileModelPersistor."
            )

    def _create_client_runner(self, site_config):
        if self.enable_disk_aggregation:
            if (
                self._site_value(site_config, "server_expected_format", self.server_expected_format)
                != ExchangeFormat.PYTORCH
            ):
                raise ValueError("disk aggregation requires PyTorch exchange for every site")
        return super()._create_client_runner(site_config, auto_validate=self.auto_validate)
