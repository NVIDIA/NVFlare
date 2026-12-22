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
import time
from threading import Lock
from typing import Any, Dict, Optional, Set, Tuple, Union

from nvflare.apis.controller_spec import TaskCompletionStatus
from nvflare.apis.fl_constant import FLContextKey, FLMetaKey
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.aggregators.model_aggregator import ModelAggregator
from nvflare.app_common.aggregators.weighted_aggregation_helper import (
    AggregationShapeError,
    AggregationStatsKey,
    WeightedAggregationHelper,
    filter_aggregatable_metrics,
    is_non_finite_number,
    record_non_finite_metrics,
    set_non_finite_metric_keys,
)
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.utils.fedprox_utils import normalize_fedprox_mu, set_fedprox_metadata
from nvflare.app_common.utils.file_utils import resolve_path_under_root
from nvflare.app_common.utils.math_utils import parse_compare_criteria
from nvflare.app_common.utils.tensor_disk_offload_context import cleanup_tensor_disk_offload, setup_tensor_disk_offload
from nvflare.fuel.sec import model_audit
from nvflare.fuel.utils import fobs
from nvflare.fuel.utils.log_utils import center_message

from .base_fedavg import (
    BaseFedAvg,
    _get_client_name,
    _get_num_steps_weight,
    _is_zero_step_result,
    _keeps_model,
    _make_unchanged_model_result,
    _release_params,
    make_fedavg_metrics_aggregation_info,
    make_key_metric_info_from_stop_condition,
)


class FedAvg(BaseFedAvg):
    """Controller for FedAvg Workflow with optional Early Stopping and Model Selection.

    *Note*: This class is based on the `ModelController`.
    Implements [FederatedAveraging](https://arxiv.org/abs/1602.05629).

    Uses InTime (streaming) aggregation for memory efficiency - each client result is
    aggregated immediately upon receipt rather than collecting all results first.
    Streaming accumulation applies contributions in result-arrival order; floating-point
    addition is non-associative, so identical inputs can produce ulp-level differences
    between runs and bitwise reproducibility is not guaranteed for >=2 clients.

    Built-in aggregation rejects a whole contribution when exposed parameter or aggregated
    metric shapes are incompatible, and continues with accepted clients. A round with no
    accepted contributions fails without updating or saving. Errors during accumulation
    still fail the round because they may have partially changed its state.
    ``NUM_STEPS_CURRENT_ROUND`` is the number of optimizer steps a client completed this round:
    a positive value is its weight, a missing or ``None`` value (count unknown) gets weight 1, and
    ``0`` skips the result, including its metrics. If every received reply reports ``0``, the global
    model is kept unchanged and not saved, and the round counts as one without improvement for ``patience``.

    Supports custom aggregators via the ModelAggregator interface.

    Provides the implementations for the `run` routine, controlling the main workflow:
        - def run(self)

    The parent classes provide the default implementations for other routines.

    For simple model persistence without complex ModelPersistor setup, you can:
    1. Pass `model` (dict of params) and `save_filename`
    2. Override `save_model()` and `load_model()` for framework-specific serialization

    Args:
        num_clients (int, optional): The number of clients. Defaults to 3.
        num_rounds (int, optional): The total number of training rounds. Defaults to 5.
        start_round (int, optional): The starting round number.
        persistor_id (str, optional): ID of the persistor component. Defaults to "persistor".
            If empty and model is provided, uses simple save_model/load_model methods.
        model (dict or FLModel, optional): Initial model parameters. If provided,
            this is used instead of loading from persistor. Defaults to None.
        save_filename (str, optional): Filename for saving the best model. Defaults to
            "FL_global_model.pt". Only used when persistor_id is empty.
        aggregator (ModelAggregator, optional): Custom aggregator for combining client
            model updates. Must implement accept_model(), aggregate_model(), reset_stats().
            If None, uses built-in weighted averaging (memory-efficient). Defaults to None.
        stop_cond (str, optional): Early stopping condition based on metric. String
            literal in the format of '<key> <op> <value>' (e.g. "accuracy >= 80").
            If None, early stopping is disabled. Defaults to None.
        patience (int, optional): The number of rounds with no improvement after which
            FL will be stopped. Only applies if stop_cond is set. Defaults to None.
        task_name (str, optional): Task name for training. Defaults to "train".
        exclude_vars (str, optional): Regex pattern for variables to exclude from
            aggregation. Defaults to None. Only used when no custom aggregator is provided.
        aggregation_weights (dict, optional): Per-client aggregation weights.
            Defaults to None (equal weights). Only used when no custom aggregator is provided.
            A client whose effective weight (this weight times its step count) is not positive cannot
            add metric keys to non_finite_metric_keys, and a metric key whose total weight is not
            positive is left out of the aggregated metrics.
        enable_tensor_disk_offload (bool, optional): Download tensors to disk during FOBS streaming
            instead of deserializing into memory. Reduces peak server memory from ~N× to ~1×
            model size during aggregation. When used with a custom aggregator, lazy refs are
            passed through directly and must be handled by that aggregator. Defaults to False.
        fedprox_mu (float or None, optional): Positive FedProx proximal coefficient sent to
            compatible clients. ``None`` or ``0.0`` disables FedProx. Defaults to None.
    """

    def __init__(
        self,
        *args,
        model: Optional[Union[Dict, FLModel]] = None,
        save_filename: Optional[str] = "FL_global_model.pt",
        aggregator: Optional[ModelAggregator] = None,
        stop_cond: Optional[str] = None,
        patience: Optional[int] = None,
        task_name: Optional[str] = "train",
        exclude_vars: Optional[str] = None,
        aggregation_weights: Optional[Dict[str, float]] = None,
        enable_tensor_disk_offload: bool = False,
        fedprox_mu: Optional[float] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        # Simple model persistence (alternative to persistor)
        self.model = model
        self.save_filename = save_filename

        # Custom aggregator (optional)
        self.aggregator = aggregator

        # Early stopping configuration
        self.stop_cond = stop_cond
        self.patience = patience
        self.task_name = task_name

        # Aggregation configuration (used only when no custom aggregator)
        self.exclude_vars = exclude_vars
        self.aggregation_weights = aggregation_weights or {}
        self.enable_tensor_disk_offload = enable_tensor_disk_offload
        self.fedprox_mu = normalize_fedprox_mu(fedprox_mu)

        # Parse stop condition
        if self.stop_cond:
            self.stop_condition = parse_compare_criteria(stop_cond)
        else:
            self.stop_condition = None

        # Early stopping state
        self.num_fl_rounds_without_improvement: int = 0
        self.best_target_metric_value: Any = None

        # InTime aggregation helpers (reset each round, used only when no custom aggregator)
        self._aggr_helper: Optional[WeightedAggregationHelper] = None
        self._aggr_metrics_helper: Optional[WeightedAggregationHelper] = None
        self._all_metrics: bool = True
        self._warned_metric_keys: Set[str] = set()  # warn at most once per key (across clients/rounds)
        self._non_finite_metric_keys: Set[str] = set()  # keys with a skipped non-finite value this round
        self._warned_non_finite: Set[Tuple[str, str]] = set()  # (client, key) pairs already warned about
        self._received_count: int = 0
        self._expected_count: int = 0
        self._zero_step_count: int = 0
        self._params_type = None  # Only store params_type, not full result
        self._site_metric_weights: Dict[str, Dict[str, Any]] = {}
        self._train_task = None

    def _prepare_task(self, data, task_name, timeout, callback):
        task = super()._prepare_task(data=data, task_name=task_name, timeout=timeout, callback=callback)
        self._train_task = task
        return task

    def run(self) -> None:
        disk_offload_context = None
        try:
            disk_offload_context = setup_tensor_disk_offload(
                engine=getattr(self, "engine", None),
                enabled=self.enable_tensor_disk_offload,
                job_id=self.fl_ctx.get_job_id("job"),
            )
            if self.enable_tensor_disk_offload and not disk_offload_context.applied:
                self.warning(
                    "enable_tensor_disk_offload=True but no active cell is available; "
                    "falling back to in-memory tensor download"
                )

            self.info(center_message("Start FedAvg."))

            # Set NUM_ROUNDS in FL context for persistor and other components.
            self.fl_ctx.set_prop(AppConstants.NUM_ROUNDS, self.num_rounds, private=True, sticky=False)

            # Load initial model - prefer model if provided, else use persistor
            if self.model is not None:
                with model_audit.operation("load", self.fl_ctx, owner=self) as audit:
                    with audit.stage("initialize", reason="configured_model"):
                        if isinstance(self.model, FLModel):
                            model = self.model
                        else:
                            # Assume dict of params
                            model = FLModel(params=self.model)
                    self.info("Using provided model")
                    audit.returned(model)
            else:
                model = self.load_model()

            model.start_round = self.start_round
            model.total_rounds = self.num_rounds

            for self.current_round in range(self.start_round, self.start_round + self.num_rounds):
                self.info(center_message(message=f"Round {self.current_round} started.", boarder_str="-"))

                model.current_round = self.current_round
                self.fl_ctx.set_prop(AppConstants.CURRENT_ROUND, self.current_round, private=True, sticky=False)
                if self.aggregator and self.aggregator.fl_ctx:
                    self.aggregator.fl_ctx.set_prop(
                        AppConstants.CURRENT_ROUND, self.current_round, private=True, sticky=False
                    )
                self.event(AppEventType.ROUND_STARTED)

                clients = self.sample_clients(self.num_clients)

                # Reset aggregation state for this round
                if self.aggregator:
                    # Use custom aggregator
                    self.aggregator.reset_stats()
                else:
                    # Use built-in InTime aggregation
                    self._aggr_helper = WeightedAggregationHelper(exclude_vars=self.exclude_vars)
                    self._aggr_metrics_helper = WeightedAggregationHelper(metrics=True)
                    self._all_metrics = True  # Only used by built-in aggregation
                    self._non_finite_metric_keys = set()
                # Shared state for both aggregator types
                self._received_count = 0
                self._expected_count = len(clients)
                self._zero_step_count = 0
                self._reply_count = 0
                self._params_type = None
                self._site_metric_weights = {}

                # Keep a completed/failed round from publishing partial callback mutations.
                round_state = {"lock": Lock(), "failed": False, "closed": False}

                def aggregate_one_result(result, state=round_state):
                    with state["lock"]:
                        if state["closed"] or state["failed"]:
                            return False
                        try:
                            return self._aggregate_one_result(result)
                        except Exception:
                            state["failed"] = True
                            raise

                # Non-blocking send with callback for streaming aggregation
                set_fedprox_metadata(model, self.fedprox_mu)
                self._train_task = None
                try:
                    self.send_model(
                        task_name=self.task_name,
                        targets=clients,
                        data=model,
                        callback=aggregate_one_result,
                    )
                    train_task = self._train_task
                finally:
                    self._train_task = None

                # Wait for all results to be processed
                while self.get_num_standing_tasks():
                    if round_state["failed"]:
                        self.cancel_all_tasks(TaskCompletionStatus.ERROR)
                        break
                    if self.abort_signal.triggered:
                        with round_state["lock"]:
                            round_state["closed"] = True
                        self.info("Abort signal triggered. Finishing FedAvg.")
                        return
                    time.sleep(self._task_check_period)

                # Propagate callback failures before publishing or saving the aggregate.
                with round_state["lock"]:
                    round_state["closed"] = True
                    if round_state["failed"]:
                        raise RuntimeError("FedAvg aggregation failed; refusing to update or save the model")

                if self.fl_ctx.get_prop(FLContextKey.SIMULATE_MODE, False):
                    if self.abort_signal.triggered:
                        return
                    if (
                        train_task is not None
                        and not train_task.timeout
                        and train_task.completion_status == TaskCompletionStatus.CLIENT_DEAD
                    ):
                        raise RuntimeError(f"Aborting job: response minimum unreachable for {train_task.name}")

                self.event(AppEventType.BEFORE_AGGREGATION)

                # Get final aggregated result
                aggregate_results = self._get_aggregated_result()
                self.fire_event_with_data(
                    AppEventType.AFTER_AGGREGATION, self.fl_ctx, AppConstants.AGGREGATION_RESULT, aggregate_results
                )

                if _keeps_model(aggregate_results):
                    if self.stop_condition:
                        self.num_fl_rounds_without_improvement += 1
                        if self.patience and self.patience <= self.num_fl_rounds_without_improvement:
                            self.info(f"Exceeded the number of FL rounds ({self.patience}) without improvements")
                            break
                    self._maybe_cleanup_memory()
                    continue

                model = self.update_model(model, aggregate_results)

                # Early stopping: check if current model is better
                if self.stop_condition:
                    self.info(f"Round {self.current_round} global metrics: {model.metrics}")

                    if self.is_curr_model_better(model):
                        self.info("New best model found.")
                        self.save_model(model)
                    else:
                        if self.patience:
                            self.info(
                                f"No metric improvement, num of FL rounds without improvement: "
                                f"{self.num_fl_rounds_without_improvement}"
                            )
                    # Check if we should stop early
                    if self.should_stop(model.metrics):
                        self.info(f"Stopping at round={self.current_round} out of total_rounds={self.num_rounds}.")
                        break
                else:
                    # No early stopping: save model every round
                    self.save_model(model)

                # Memory cleanup at end of round (if configured)
                self._maybe_cleanup_memory()

            if self.stop_condition and self.best_target_metric_value is None:
                self.warning(
                    f"Best-model selection produced no checkpoint: no finite value of '{self.stop_condition[0]}' "
                    "was received."
                )
            self.info(center_message("Finished FedAvg."))
        finally:
            cleanup_tensor_disk_offload(engine=getattr(self, "engine", None), context=disk_offload_context)

    def _aggregate_one_result(self, result: FLModel) -> bool:
        """Callback: aggregate ONE client result immediately (InTime aggregation)."""
        client_name = _get_client_name(result)
        if _is_zero_step_result(result):
            self.warning(f"Skipping result from client {client_name} at round {self.current_round}: 0 steps.")
            self._zero_step_count += 1
            _release_params(result)
            return False

        if not result.params:
            self.warning(f"Empty result from client {client_name}, skipping.")
            return False

        if self.aggregator:
            # Use custom aggregator
            self.aggregator.accept_model(result)
        else:
            # Built-in InTime aggregation: add() materializes lazy refs on-demand.
            # Cleanup relies on lazy ref object lifetime / GC.
            # Get weight: use aggregation_weights if specified, else use NUM_STEPS
            if self.aggregation_weights and client_name in self.aggregation_weights:
                aggregation_weight = self.aggregation_weights[client_name]
            else:
                aggregation_weight = 1.0

            weight = aggregation_weight * _get_num_steps_weight(result)

            # The round callback lock serializes these checks with accumulation. Validate both
            # helpers before changing either, and defer skipped-metric warnings until acceptance.
            aggregatable = {}
            skipped_metrics = []
            non_finite_keys = set()
            try:
                self._aggr_helper.validate_shapes(result.params, client_name, self.current_round)
                if self._all_metrics and result.metrics:
                    aggregatable = filter_aggregatable_metrics(
                        result.metrics,
                        warn_skipped=lambda k, tn: skipped_metrics.append((k, tn)),
                        non_finite_keys=non_finite_keys,
                    )
                    self._aggr_metrics_helper.validate_shapes(aggregatable, client_name, self.current_round)
            except AggregationShapeError as e:
                self.warning(f"Discarding result from client {client_name}: {e}")
                return False

            # Do not recover errors here: parameters may already have changed when metrics
            # accumulation or lazy tensor materialization fails. The round failure guard applies.
            self._aggr_helper.add(
                data=result.params,
                weight=weight,
                contributor_name=client_name,
                contribution_round=self.current_round,
            )

            if aggregatable:
                self._aggr_metrics_helper.add(
                    data=aggregatable,
                    weight=weight,
                    contributor_name=client_name,
                    contribution_round=self.current_round,
                )

            # Only accepted clients affect metric coverage, weights, and warning suppression.
            # An accepted client omitting metrics disables round-level metrics aggregation.
            if result.metrics is None:
                self._all_metrics = False
            self._site_metric_weights[client_name] = {
                "name": client_name,
                "weight": weight,
                "weight_key": "effective_fedavg_metric_weight",
            }
            for key, type_name in skipped_metrics:
                if key not in self._warned_metric_keys:
                    self.warning(f"Metric '{key}' ({type_name}) skipped for aggregation.")
                    self._warned_metric_keys.add(key)
            record_non_finite_metrics(
                self, client_name, non_finite_keys, weight, self._non_finite_metric_keys, self._warned_non_finite
            )

        # Store only params_type from the first accepted result (not the full model).
        if self._params_type is None:
            self._params_type = result.params_type
        self._received_count += 1
        self.info(f"Aggregated {self._received_count}/{self._expected_count} results")
        return True

    def _all_results_zero_step(self) -> bool:
        return self._zero_step_count > 0 and self._zero_step_count == self._reply_count

    def _get_aggregated_result(self) -> FLModel:
        """Get the final aggregated result after all clients have responded."""
        if self._all_results_zero_step():
            self.warning(f"All results reported 0 steps at round {self.current_round}, keeping the global model.")
            self._publish_zero_contribution_stats()
            return _make_unchanged_model_result(self.current_round)
        if self.aggregator:
            # Use custom aggregator
            result: FLModel = self.aggregator.aggregate_model()
            result.meta = result.meta or {}
            result.meta["nr_aggregated"] = self._received_count
            result.meta["current_round"] = self.current_round
            if result.current_round is None:
                result.current_round = self.current_round
            self._set_metrics_aggregation_info(result)
            return result
        else:
            # Use built-in InTime aggregation
            if self._received_count == 0:
                raise RuntimeError("FedAvg has no accepted contributions; refusing to update or save the model")
            aggr_stats = self._aggr_helper.get_aggregation_stats()
            aggr_stats[AggregationStatsKey.ROUND] = self.current_round
            if self.fl_ctx:
                self.fl_ctx.set_prop(AppConstants.AGGREGATION_STATS, aggr_stats, private=True, sticky=False)

            aggr_params = self._aggr_helper.get_result()
            aggr_metrics = self._aggr_metrics_helper.get_result() if self._all_metrics else None
            aggr_metrics = aggr_metrics or None
            meta = {
                "nr_aggregated": self._received_count,
                "current_round": self.current_round,
                AppConstants.METRICS_AGGREGATION_INFO: self._make_metrics_aggregation_info(),
            }
            if self._all_metrics:
                set_non_finite_metric_keys(meta, self._non_finite_metric_keys, aggr_metrics)

            return FLModel(
                params=aggr_params,
                params_type=self._params_type,
                metrics=aggr_metrics,
                current_round=self.current_round,
                meta=meta,
            )

    def _make_metrics_aggregation_info(self) -> Dict[str, Any]:
        key_metric_info = self._make_key_metric_info()
        site_weights = list(self._site_metric_weights.values()) if self._site_metric_weights else None
        weight_formula = None
        if site_weights:
            weight_formula = "aggregation_weight * NUM_STEPS_CURRENT_ROUND"
        info = make_fedavg_metrics_aggregation_info(
            weight_key="effective_fedavg_metric_weight" if site_weights else FLMetaKey.NUM_STEPS_CURRENT_ROUND,
            weight_formula=weight_formula,
            site_weights=site_weights,
        )
        if key_metric_info:
            info["key_metric"] = key_metric_info
        return info

    def _make_key_metric_info(self) -> Optional[Dict[str, Any]]:
        return make_key_metric_info_from_stop_condition(self.stop_cond, self.stop_condition)

    def _set_metrics_aggregation_info(self, result: FLModel):
        key_metric_info = self._make_key_metric_info()
        existing_info = result.meta.get(AppConstants.METRICS_AGGREGATION_INFO)
        if isinstance(existing_info, dict):
            merged_info = dict(existing_info)
            if "key_metric" not in merged_info and key_metric_info:
                merged_info["key_metric"] = key_metric_info
            if "sites" not in merged_info and "use_contribution_sites" not in merged_info:
                merged_info["use_contribution_sites"] = False
            result.meta[AppConstants.METRICS_AGGREGATION_INFO] = merged_info
        else:
            metrics_info = {"metric_source": "custom_aggregator_flmodel_metrics", "use_contribution_sites": False}
            if key_metric_info:
                metrics_info["key_metric"] = key_metric_info
            result.meta[AppConstants.METRICS_AGGREGATION_INFO] = metrics_info

    def should_stop(self, metrics: Optional[Dict] = None) -> bool:
        """Checks whether the current FL experiment should stop.

        A non-finite metric value (NaN, +inf, -inf) never satisfies the stop condition. Patience is checked
        even when metrics is None.

        Args:
            metrics (Dict, optional): experiment metrics.

        Returns:
            True if the experiment should stop, False otherwise.
        """
        if self.stop_condition is None:
            return False

        # Check patience
        if self.patience and (self.patience <= self.num_fl_rounds_without_improvement):
            self.info(f"Exceeded the number of FL rounds ({self.patience}) without improvements")
            return True

        if metrics is None:
            return False

        # Check stop condition
        key, target, op_fn = self.stop_condition
        value = metrics.get(key, None)

        if value is None:
            self.warning(f"Stop criteria key '{key}' doesn't exist in metrics: {list(metrics.keys())}")
            return False

        if not is_non_finite_number(value) and op_fn(value, target):
            self.info(f"Early stop condition satisfied: {self.stop_cond}")
            return True

        return False

    def is_curr_model_better(self, curr_model: FLModel) -> bool:
        """Checks if the new model is better than the current best model.

        A non-finite target metric value (NaN, +inf, -inf) is never stored as the best value; it counts as a
        round without improvement. So does a missing target listed in the model's
        AppConstants.NON_FINITE_METRIC_KEYS meta (reported, but only with non-finite values). A target missing
        otherwise is not counted.

        Args:
            curr_model (FLModel): the new model to evaluate.

        Returns:
            True if the new model is better than the current best model, False otherwise
        """
        if self.stop_condition is None:
            return True

        target_metric, _, op_fn = self.stop_condition
        curr_target_metric = (curr_model.metrics or {}).get(target_metric, None)
        if curr_target_metric is None:
            if target_metric in ((curr_model.meta or {}).get(AppConstants.NON_FINITE_METRIC_KEYS) or ()):
                self.num_fl_rounds_without_improvement += 1
            return False

        if not is_non_finite_number(curr_target_metric) and (
            self.best_target_metric_value is None or op_fn(curr_target_metric, self.best_target_metric_value)
        ):
            if self.patience and self.best_target_metric_value == curr_target_metric:
                self.num_fl_rounds_without_improvement += 1
                return False
            else:
                self.best_target_metric_value = curr_target_metric
                self.num_fl_rounds_without_improvement = 0
                return True

        self.num_fl_rounds_without_improvement += 1
        return False

    def load_model(self) -> FLModel:
        """Load model. Uses persistor if available, otherwise uses load_model_file.

        Override `load_model_file` for framework-specific deserialization (e.g., torch.load).

        Returns:
            FLModel: loaded model, or None if loading fails
        """
        if self.persistor:
            # Use persistor (parent class behavior)
            return super().load_model()
        with model_audit.operation("load", self.fl_ctx, owner=self) as audit:
            with audit.stage("prepare"):
                if self.save_filename:
                    filepath = resolve_path_under_root(
                        self.get_run_dir(), self.save_filename, "save_filename", preserve_leaf=True
                    )
                    if os.path.exists(filepath):
                        self.info(f"Loading model from {filepath}")
                        reason = ""
                    else:
                        self.info(f"No saved model found at {filepath}, starting fresh")
                        reason = "file_missing"
                else:
                    self.warning("No persistor or save_filename configured")
                    reason = "no_destination"

            if reason:
                with audit.stage("initialize", reason=reason):
                    model = FLModel(params={})
            else:
                model = audit.call("implementation", self.load_model_file, filepath)
            return audit.returned(model)

    def save_model(self, model: FLModel) -> None:
        """Save model. Uses persistor if available, otherwise uses save_model_file.

        Override `save_model_file` for framework-specific serialization (e.g., torch.save).

        Args:
            model (FLModel): model to save
        """
        if self.persistor:
            # Use persistor (parent class behavior)
            super().save_model(model)
            return
        with model_audit.operation("save", self.fl_ctx, owner=self) as audit:
            if self.save_filename:
                with audit.stage("prepare"):
                    filepath = resolve_path_under_root(
                        self.get_run_dir(), self.save_filename, "save_filename", preserve_leaf=True
                    )
                audit.call("implementation", self.save_model_file, model, filepath)
                self.info(f"Model saved to {filepath}")
                audit.returned()
            else:
                self.warning("No persistor or save_filename configured, model not saved")
                audit.skipped(reason="no_destination")

    def save_model_file(self, model: FLModel, filepath: str) -> None:
        """Save model to file. Override this for framework-specific serialization.

        Default implementation uses FOBS (pickle-compatible).
        For PyTorch, override with: torch.save(model.params, filepath)

        Args:
            model (FLModel): model to save
            filepath (str): path to save the model
        """
        # Default: use FOBS to save entire FLModel
        model_audit.save_step(self, "write", fobs.dumpf, model, filepath)

    def load_model_file(self, filepath: str) -> FLModel:
        """Load model from file. Override this for framework-specific deserialization.

        Default implementation uses FOBS (pickle-compatible).
        For PyTorch, override with: FLModel(params=torch.load(filepath))

        Args:
            filepath (str): path to load the model from

        Returns:
            FLModel: loaded model
        """
        # Default: use FOBS to load entire FLModel
        return model_audit.load_step(self, "previous_read", fobs.loadf, filepath)
