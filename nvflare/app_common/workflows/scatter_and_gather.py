# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

from threading import RLock

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, OperatorMethod, Task, TaskCompletionStatus, TaskOperatorKey
from nvflare.apis.dxo import MetaKey
from nvflare.apis.fl_constant import FLContextKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.controller import DEFAULT_TASK_CHECK_PERIOD, Controller
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.aggregator import Aggregator
from nvflare.app_common.abstract.learnable_persistor import LearnablePersistor
from nvflare.app_common.abstract.model import ModelLearnable, ModelLearnableKey, make_model_learnable
from nvflare.app_common.abstract.shareable_generator import ShareableGenerator
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.utils.error_handling_utils import get_error_handling_message, should_ignore_result_error
from nvflare.app_common.utils.tensor_disk_offload_context import cleanup_tensor_disk_offload, setup_tensor_disk_offload
from nvflare.app_common.workflows.final_model_evaluation import broadcast_final_model, validate_final_evaluation_options
from nvflare.fuel.utils.memory_utils import cleanup_memory
from nvflare.fuel.utils.validation_utils import check_non_negative_int
from nvflare.security.logging import secure_format_exception
from nvflare.widgets.info_collector import GroupInfoCollector, InfoCollector


class ScatterAndGather(Controller):
    """Collect and aggregate training results with explicit round closure.

    Subclasses overriding control_flow must call _open_round() before dispatching each round,
    _aggregate_train_results(fl_ctx, abort_signal) to wait for active acceptance and close the round,
    and _close_round() on exit. Closing for abort, stop, or cleanup does not wait for acceptance.
    """

    def __init__(
        self,
        min_clients: int = 1000,
        num_rounds: int = 5,
        start_round: int = 0,
        wait_time_after_min_received: int = 10,
        aggregator_id=AppConstants.DEFAULT_AGGREGATOR_ID,
        persistor_id="",
        shareable_generator_id=AppConstants.DEFAULT_SHAREABLE_GENERATOR_ID,
        train_task_name=AppConstants.TASK_TRAIN,
        train_timeout: int = 0,
        ignore_result_error: bool = None,
        allow_empty_global_weights: bool = False,
        task_check_period: float = DEFAULT_TASK_CHECK_PERIOD,
        persist_every_n_rounds: int = 1,
        snapshot_every_n_rounds: int = 1,
        memory_gc_rounds: int = 1,
        enable_tensor_disk_offload: bool = False,
        evaluate_final_model: bool = False,
        final_evaluation_timeout: int = 6000,
    ):
        """The controller for ScatterAndGather Workflow.

        The ScatterAndGather workflow defines FederatedAveraging on all clients.
        The model persistor (persistor_id) is used to load the initial global model which is sent to all clients.
        Each client sends it's updated weights after local training which is aggregated (aggregator_id). The
        shareable generator is used to convert the aggregated weights to shareable and shareable back to weight.
        The model_persistor also saves the model after training.

        Args:
            min_clients (int, optional): The minimum number of clients responses before
                SAG starts to wait for `wait_time_after_min_received`. Note that SAG will move forward when all
                available clients have responded regardless of this value. Defaults to 1000.
            num_rounds (int, optional): The total number of training rounds. Defaults to 5.
            start_round (int, optional): Start round for training. Defaults to 0.
            wait_time_after_min_received (int, optional): Time to wait before beginning aggregation after
                minimum number of clients responses has been received. Defaults to 10.
            aggregator_id (str, optional): ID of the aggregator component. Defaults to "aggregator".
            persistor_id (str, optional): ID of the persistor component. Defaults to "".
            shareable_generator_id (str, optional): ID of the shareable generator. Defaults to "shareable_generator".
            train_task_name (str, optional): Name of the train task. Defaults to "train".
            train_timeout (int, optional): Time to wait for clients to do local training.
            ignore_result_error (bool or None, optional): How to handle client result errors.
                - None: Dynamic mode (default) - ignore errors if min_clients still reachable, panic otherwise.
                - False: Strict mode - panic on any client error.
                - True: Resilient mode - always ignore client errors.
            allow_empty_global_weights (bool, optional): whether to allow empty global weights. Some pipelines can have
                empty global weights at first round, such that clients start training from scratch without any global info.
                Defaults to False.
            task_check_period (float, optional): interval for checking status of tasks. Defaults to 0.2.
            persist_every_n_rounds (int, optional): persist the global model every n rounds. Defaults to 1.
                If n is 0 then no persist.
            snapshot_every_n_rounds (int, optional): persist the server state every n rounds. Defaults to 1.
                If n is 0 then no persist.
            memory_gc_rounds (int, optional): Run memory cleanup (gc.collect + malloc_trim) every N rounds.
                Set to 0 to disable. Defaults to 1 (every round).
            enable_tensor_disk_offload (bool, optional): Download tensors to disk during FOBS streaming
                instead of deserializing into memory. Reduces peak server memory during aggregation when
                client updates remain as PyTorch tensors. Defaults to False.
            evaluate_final_model: Ask the last training targets to score the final global weights. Defaults to False.
                Clients must handle validation tasks and return metrics only.
            final_evaluation_timeout: Positive timeout in seconds for final validation. Defaults to 6000.

        Raises:
            TypeError: when any of input arguments does not have correct type
            ValueError: when any of input arguments is out of range
        """
        super().__init__(task_check_period=task_check_period)

        # Check arguments
        if not isinstance(min_clients, int):
            raise TypeError("min_clients must be int but got {}".format(type(min_clients)))
        elif min_clients <= 0:
            raise ValueError("min_clients must be greater than 0.")

        check_non_negative_int("num_rounds", num_rounds)
        check_non_negative_int("start_round", start_round)
        check_non_negative_int("wait_time_after_min_received", wait_time_after_min_received)
        check_non_negative_int("train_timeout", train_timeout)
        check_non_negative_int("persist_every_n_rounds", persist_every_n_rounds)
        check_non_negative_int("snapshot_every_n_rounds", snapshot_every_n_rounds)
        check_non_negative_int("memory_gc_rounds", memory_gc_rounds)

        if not isinstance(aggregator_id, str):
            raise TypeError("aggregator_id must be a string but got {}".format(type(aggregator_id)))
        if not isinstance(persistor_id, str):
            raise TypeError("persistor_id must be a string but got {}".format(type(persistor_id)))
        if not isinstance(shareable_generator_id, str):
            raise TypeError("shareable_generator_id must be a string but got {}".format(type(shareable_generator_id)))
        if not isinstance(train_task_name, str):
            raise TypeError("train_task_name must be a string but got {}".format(type(train_task_name)))

        if not isinstance(task_check_period, (int, float)):
            raise TypeError(f"task_check_period must be an int or float but got {type(task_check_period)}")
        elif task_check_period <= 0:
            raise ValueError("task_check_period must be greater than 0.")

        self.aggregator_id = aggregator_id
        self.persistor_id = persistor_id
        self.shareable_generator_id = shareable_generator_id
        self.train_task_name = train_task_name
        self.aggregator = None
        self.persistor = None
        self.shareable_gen = None

        # config data
        self._min_clients = min_clients
        self._num_rounds = num_rounds
        self._wait_time_after_min_received = wait_time_after_min_received
        self._start_round = start_round
        self._train_timeout = train_timeout
        self._persist_every_n_rounds = persist_every_n_rounds
        self._snapshot_every_n_rounds = snapshot_every_n_rounds
        self._memory_gc_rounds = memory_gc_rounds
        self.enable_tensor_disk_offload = enable_tensor_disk_offload
        validate_final_evaluation_options(evaluate_final_model, final_evaluation_timeout)
        self.evaluate_final_model = evaluate_final_model
        self.final_evaluation_timeout = final_evaluation_timeout
        self.ignore_result_error = ignore_result_error
        self.allow_empty_global_weights = allow_empty_global_weights

        # workflow phases: init, train, validate
        self._phase = AppConstants.PHASE_INIT
        self._global_weights = make_model_learnable({}, {})
        self._current_round = None
        self._train_result_lock = RLock()
        self._round_open = True

        # Track failed clients for dynamic ignore_result_error mode
        self._current_failed_clients = set()
        self._current_num_targets = 0
        self._current_num_rejected = 0

    def _maybe_cleanup_memory(self):
        """Perform memory cleanup if configured (every N rounds based on memory_gc_rounds)."""
        if self._current_round is None:
            return
        if self._memory_gc_rounds > 0 and (self._current_round + 1) % self._memory_gc_rounds == 0:
            cleanup_memory()

    def start_controller(self, fl_ctx: FLContext) -> None:
        with self._train_result_lock:
            self._round_open = True
        self.log_info(fl_ctx, "Initializing ScatterAndGather workflow for Federated Averaging.")
        self._phase = AppConstants.PHASE_INIT

        self.aggregator = self._engine.get_component(self.aggregator_id)
        if not isinstance(self.aggregator, Aggregator):
            self.system_panic(
                f"aggregator {self.aggregator_id} must be an Aggregator type object but got {type(self.aggregator)}",
                fl_ctx,
            )
            return

        self.shareable_gen = self._engine.get_component(self.shareable_generator_id)
        if not isinstance(self.shareable_gen, ShareableGenerator):
            self.system_panic(
                f"Shareable generator {self.shareable_generator_id} must be a ShareableGenerator type object, "
                f"but got {type(self.shareable_gen)}",
                fl_ctx,
            )
            return

        if self.persistor_id:
            self.persistor = self._engine.get_component(self.persistor_id)
            if not isinstance(self.persistor, LearnablePersistor):
                self.system_panic(
                    f"Model Persistor {self.persistor_id} must be a LearnablePersistor type object, "
                    f"but got {type(self.persistor)}",
                    fl_ctx,
                )
                return

        # initialize global model
        fl_ctx.set_prop(AppConstants.START_ROUND, self._start_round, private=True, sticky=True)
        fl_ctx.set_prop(AppConstants.NUM_ROUNDS, self._num_rounds, private=True, sticky=False)
        if self.persistor:
            self._global_weights = self.persistor.load(fl_ctx)

            if not isinstance(self._global_weights, ModelLearnable):
                self.system_panic(
                    reason=f"Expected global weights to be of type `ModelLearnable` but received {type(self._global_weights)}",
                    fl_ctx=fl_ctx,
                )
                return

            if self._global_weights.is_empty():
                if not self.allow_empty_global_weights:
                    # if empty not allowed, further check whether it is available from fl_ctx
                    self._global_weights = fl_ctx.get_prop(AppConstants.GLOBAL_MODEL)
                    if not isinstance(self._global_weights, ModelLearnable):
                        self.system_panic(
                            reason=f"Expected global weights to be of type `ModelLearnable` but received {type(self._global_weights)}",
                            fl_ctx=fl_ctx,
                        )
                        return

            fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, self._global_weights, private=True, sticky=True)
            self.fire_event(AppEventType.INITIAL_MODEL_LOADED, fl_ctx)

    def control_flow(self, abort_signal: Signal, fl_ctx: FLContext) -> None:
        disk_offload_context = None
        try:
            disk_offload_context = setup_tensor_disk_offload(
                engine=getattr(self, "_engine", None),
                enabled=self.enable_tensor_disk_offload,
                job_id=fl_ctx.get_job_id("job"),
            )
            if self.enable_tensor_disk_offload and not disk_offload_context.applied:
                self.log_warning(
                    fl_ctx,
                    "enable_tensor_disk_offload=True but no active cell is available; "
                    "falling back to in-memory tensor download",
                )

            self.log_info(fl_ctx, "Beginning ScatterAndGather training phase.")
            self._close_round()
            self._phase = AppConstants.PHASE_TRAIN

            fl_ctx.set_prop(AppConstants.PHASE, self._phase, private=True, sticky=False)
            fl_ctx.set_prop(AppConstants.NUM_ROUNDS, self._num_rounds, private=True, sticky=False)
            self.fire_event(AppEventType.TRAINING_STARTED, fl_ctx)

            has_update = False
            if self._current_round is None:
                self._current_round = self._start_round
            while self._current_round < self._start_round + self._num_rounds:

                if self._check_abort_signal(fl_ctx, abort_signal):
                    return

                self.log_info(fl_ctx, f"Round {self._current_round} started.")
                fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, self._global_weights, private=True, sticky=True)
                fl_ctx.set_prop(AppConstants.CURRENT_ROUND, self._current_round, private=True, sticky=True)
                self._open_round()
                self.fire_event(AppEventType.ROUND_STARTED, fl_ctx)

                # Create train_task
                data_shareable: Shareable = self.shareable_gen.learnable_to_shareable(self._global_weights, fl_ctx)
                data_shareable.set_header(AppConstants.CURRENT_ROUND, self._current_round)
                data_shareable.set_header(AppConstants.NUM_ROUNDS, self._num_rounds)
                data_shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, self._current_round)

                operator = {
                    TaskOperatorKey.OP_ID: self.train_task_name,
                    TaskOperatorKey.METHOD: OperatorMethod.BROADCAST,
                    TaskOperatorKey.TIMEOUT: self._train_timeout,
                    TaskOperatorKey.AGGREGATOR: self.aggregator_id,
                }

                train_task = Task(
                    name=self.train_task_name,
                    data=data_shareable,
                    operator=operator,
                    props={},
                    timeout=self._train_timeout,
                    before_task_sent_cb=self._prepare_train_task_data,
                    result_received_cb=self._process_train_result,
                )

                # Reset tracking for dynamic ignore_result_error mode
                self._current_failed_clients = set()
                self._current_num_targets = len(self._engine.get_clients())
                self._current_num_rejected = 0

                self.broadcast_and_wait(
                    task=train_task,
                    min_responses=self._min_clients,
                    wait_time_after_min_received=self._wait_time_after_min_received,
                    fl_ctx=fl_ctx,
                    abort_signal=abort_signal,
                )

                if self._check_abort_signal(fl_ctx, abort_signal):
                    return

                if self._abort_if_training_quorum_unreachable(train_task, fl_ctx):
                    return

                self.log_info(fl_ctx, "Start aggregation.")
                aggr_result = self._aggregate_train_results(fl_ctx, abort_signal)
                if self._check_abort_signal(fl_ctx, abort_signal):
                    return
                self.fire_event_with_data(
                    AppEventType.AFTER_AGGREGATION, fl_ctx, AppConstants.AGGREGATION_RESULT, aggr_result
                )
                self.log_info(fl_ctx, "End aggregation.")

                if self._check_abort_signal(fl_ctx, abort_signal):
                    return

                if not aggr_result.get_header(AppConstants.ALL_ZERO_STEPS, False):
                    self.fire_event(AppEventType.BEFORE_SHAREABLE_TO_LEARNABLE, fl_ctx)
                    self._global_weights = self.shareable_gen.shareable_to_learnable(aggr_result, fl_ctx)
                    fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, self._global_weights, private=True, sticky=True)
                    has_update = True
                    fl_ctx.sync_sticky()
                    self.fire_event(AppEventType.AFTER_SHAREABLE_TO_LEARNABLE, fl_ctx)
                else:
                    self.log_warning(
                        fl_ctx,
                        f"Round {self._current_round} skipped the model update because all accepted replies "
                        "had zero weight. Keeping the current global model.",
                    )

                if self._check_abort_signal(fl_ctx, abort_signal):
                    return

                if self.persistor:
                    if (
                        self._persist_every_n_rounds != 0
                        and (self._current_round + 1) % self._persist_every_n_rounds == 0
                    ) or self._current_round == self._start_round + self._num_rounds - 1:
                        self.log_info(fl_ctx, "Start persist model on server.")
                        self.fire_event(AppEventType.BEFORE_LEARNABLE_PERSIST, fl_ctx)
                        self.persistor.save(self._global_weights, fl_ctx)
                        self.fire_event(AppEventType.AFTER_LEARNABLE_PERSIST, fl_ctx)
                        self.log_info(fl_ctx, "End persist model on server.")

                self.fire_event(AppEventType.ROUND_DONE, fl_ctx)
                self.log_info(fl_ctx, f"Round {self._current_round} finished.")
                self._current_round += 1

                # need to persist snapshot after round increased because the global weights should be set to
                # the last finished round's result
                if self._snapshot_every_n_rounds != 0 and self._current_round % self._snapshot_every_n_rounds == 0:
                    self._engine.persist_components(fl_ctx, completed=False)

                # Reset aggregator state for next round
                self.aggregator.reset(fl_ctx)

                # Memory cleanup at end of round (if configured)
                self._maybe_cleanup_memory()

            if self.evaluate_final_model and has_update and not self._check_abort_signal(fl_ctx, abort_signal):
                # WFCommServer records the actual targets at scheduling time, before any client loss.
                self._evaluate_final_model(train_task.targets, fl_ctx, abort_signal)

            self._phase = AppConstants.PHASE_FINISHED
            self.log_info(fl_ctx, "Finished ScatterAndGather Training.")
        except Exception as e:
            error_msg = f"Exception in ScatterAndGather control_flow: {secure_format_exception(e)}"
            self.log_exception(fl_ctx, error_msg)
            self.system_panic(error_msg, fl_ctx)
        finally:
            self._close_round()
            cleanup_tensor_disk_offload(engine=getattr(self, "_engine", None), context=disk_offload_context)

    def _evaluate_final_model(self, targets, fl_ctx: FLContext, abort_signal: Signal):
        if not targets:
            self.log_warning(fl_ctx, "Final model evaluation skipped because the last training task has no targets.")
            return

        model = self._global_weights
        if isinstance(model, ModelLearnable):
            # Keep metadata required by the configured filters, excluding training scores.
            meta = dict(model[ModelLearnableKey.META] or {})
            meta.pop(MetaKey.INITIAL_METRICS, None)
            meta.pop(AppConstants.PROGRESS_METRICS, None)
            # HE serializes weight entries in place. Isolate those replacements while
            # keeping the same representation for the validation and best-save events.
            weights = model[ModelLearnableKey.WEIGHTS]
            model = make_model_learnable(weights.copy() if isinstance(weights, dict) else weights, meta)

        self._phase = AppConstants.PHASE_MODEL_VALIDATION
        fl_ctx.set_prop(AppConstants.PHASE, self._phase, private=True, sticky=False)
        fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, model, private=True, sticky=True)
        try:
            data = self.shareable_gen.learnable_to_shareable(model, fl_ctx)
            data.set_header(AppConstants.NUM_ROUNDS, self._num_rounds)
            # The loop already incremented _current_round after the final training update.
            broadcast_final_model(self, data, targets, self._current_round, fl_ctx, abort_signal)
        finally:
            fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, self._global_weights, private=True, sticky=True)
            self._phase = AppConstants.PHASE_FINISHED
            fl_ctx.set_prop(AppConstants.PHASE, self._phase, private=True, sticky=False)

    def _open_round(self):
        with self._train_result_lock:
            self._round_open = True

    def _close_round(self):
        self._round_open = False

    def _is_round_closed(self):
        first_round_not_started = self._current_round is None
        return self._phase == AppConstants.PHASE_FINISHED or not self._round_open or first_round_not_started

    def _aggregate_train_results(self, fl_ctx: FLContext, abort_signal: Signal = None) -> Shareable:
        """Close result acceptance before aggregation events or accumulator reset.

        Workflows overriding control_flow should call _open_round before dispatching each round
        and use this method to aggregate training results.
        Extension callbacks and aggregation run without holding the acceptance lock.
        On abort or stop, return an empty Shareable; callers must check _check_abort_signal
        immediately afterward and exit before processing the result.
        """
        abort_signal = abort_signal or fl_ctx.get_run_abort_signal()
        while True:
            if self._check_abort_signal(fl_ctx, abort_signal):
                return Shareable()
            if self._train_result_lock.acquire(timeout=0.1):
                break
        try:
            if self._check_abort_signal(fl_ctx, abort_signal):
                return Shareable()
            self._close_round()
        finally:
            self._train_result_lock.release()
        fl_ctx.set_prop(AppConstants.NUM_REJECTED_RESULTS, self._current_num_rejected, private=True, sticky=False)
        self.fire_event(AppEventType.BEFORE_AGGREGATION, fl_ctx)
        if self._check_abort_signal(fl_ctx, abort_signal):
            return Shareable()
        return self.aggregator.aggregate(fl_ctx)

    def stop_controller(self, fl_ctx: FLContext):
        self._phase = AppConstants.PHASE_FINISHED
        self._close_round()

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        super().handle_event(event_type, fl_ctx)
        if event_type == InfoCollector.EVENT_TYPE_GET_STATS:
            collector = fl_ctx.get_prop(InfoCollector.CTX_KEY_STATS_COLLECTOR, None)
            if collector:
                if not isinstance(collector, GroupInfoCollector):
                    raise TypeError("collector must be GroupInfoCollector but got {}".format(type(collector)))

                collector.add_info(
                    group_name=self._name,
                    info={"phase": self._phase, "current_round": self._current_round, "num_rounds": self._num_rounds},
                )

    def _prepare_train_task_data(self, client_task: ClientTask, fl_ctx: FLContext) -> None:
        self.fire_event_with_data(
            AppEventType.BEFORE_TRAIN_TASK, fl_ctx, AppConstants.TRAIN_SHAREABLE, client_task.task.data
        )

    def _process_train_result(self, client_task: ClientTask, fl_ctx: FLContext) -> None:
        result = client_task.result
        client_name = client_task.client.name

        self._accept_train_result(client_name=client_name, result=result, fl_ctx=fl_ctx)

        # Cleanup task result
        client_task.result = None

    def process_result_of_unknown_task(
        self, client: Client, task_name, client_task_id, result: Shareable, fl_ctx: FLContext
    ) -> None:
        if self._phase == AppConstants.PHASE_TRAIN and task_name == self.train_task_name:
            accepted = self._accept_train_result(
                client_name=client.name, result=result, fl_ctx=fl_ctx, is_unknown_task=True
            )
            if accepted:
                self.log_info(fl_ctx, f"Result of unknown task {task_name} sent to aggregator.")
        else:
            self.log_error(fl_ctx, "Ignoring result from unknown task.")

    def _accept_train_result(
        self, client_name: str, result: Shareable, fl_ctx: FLContext, is_unknown_task: bool = False
    ) -> bool:
        """Accept or reject a training result based on error handling policy.

        Args:
            client_name: Name of the client that sent the result.
            result: The Shareable result from the client.
            fl_ctx: The FLContext.
            is_unknown_task: Whether this result is from an unknown/late task.

        Returns:
            True if the result was accepted, False if it was rejected (error ignored or panic triggered).
        """
        if self._is_round_closed():
            fl_ctx.set_prop(AppConstants.AGGREGATION_ACCEPTED, False, private=True, sticky=False)
            return False
        with self._train_result_lock:
            if self._is_round_closed():
                self.log_info(
                    fl_ctx, f"Ignoring contribution from {client_name} for closed round {self._current_round}."
                )
                fl_ctx.set_prop(AppConstants.AGGREGATION_ACCEPTED, False, private=True, sticky=False)
                return False
            return self._do_accept_train_result(client_name, result, fl_ctx, is_unknown_task)

    def _do_accept_train_result(
        self, client_name: str, result: Shareable, fl_ctx: FLContext, is_unknown_task: bool
    ) -> bool:
        rc = result.get_return_code()

        # For unknown/late tasks, always ignore errors (no valid tolerance context)
        # For normal tasks, use the configured ignore_result_error setting
        ignore_result_error_mode = True if is_unknown_task else self.ignore_result_error

        # Use empty set for unknown tasks since we don't have valid tracking context
        failed_clients = set() if is_unknown_task else self._current_failed_clients
        num_targets = 0 if is_unknown_task else self._current_num_targets
        min_responses = 0 if is_unknown_task else self._min_clients

        # Raise errors if bad peer context or execution exception.
        if rc and rc != ReturnCode.OK:
            should_ignore = should_ignore_result_error(
                ignore_result_error=ignore_result_error_mode,
                client_name=client_name,
                failed_clients=failed_clients,
                num_targets=num_targets,
                min_responses=min_responses,
            )
            msg = get_error_handling_message(
                ignore_result_error=ignore_result_error_mode,
                client_name=client_name,
                error_code=rc,
                current_round=self._current_round,
                controller_name=self.__class__.__name__,
                failed_clients=failed_clients,
                num_targets=num_targets,
                min_responses=min_responses,
            )
            if not is_unknown_task:
                self._current_num_rejected += 1
            if should_ignore:
                self.log_warning(fl_ctx, msg)
            else:
                self.system_panic(msg, fl_ctx=fl_ctx)
            return False

        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, self._current_round, private=True, sticky=True)
        fl_ctx.set_prop(AppConstants.TRAINING_RESULT, result, private=True, sticky=False)
        self.fire_event(AppEventType.BEFORE_CONTRIBUTION_ACCEPT, fl_ctx)

        accepted = False if self._is_round_closed() else self.aggregator.accept(result, fl_ctx)
        accepted_msg = "ACCEPTED" if accepted else "REJECTED"
        self.log_info(
            fl_ctx, f"Contribution from {client_name} {accepted_msg} by the aggregator at round {self._current_round}."
        )

        fl_ctx.set_prop(AppConstants.AGGREGATION_ACCEPTED, accepted, private=True, sticky=False)
        self.fire_event(AppEventType.AFTER_CONTRIBUTION_ACCEPT, fl_ctx)

        return accepted

    def _abort_if_training_quorum_unreachable(self, task: Task, fl_ctx: FLContext) -> bool:
        if (
            task.completion_status == TaskCompletionStatus.CLIENT_DEAD
            and not task.timeout
            and fl_ctx.get_prop(FLContextKey.SIMULATE_MODE, False)
        ):
            self.system_panic(f"Aborting job: response minimum unreachable for {task.name}", fl_ctx)
            return True
        return False

    def _check_abort_signal(self, fl_ctx, abort_signal: Signal):
        if self._phase == AppConstants.PHASE_FINISHED or (abort_signal and abort_signal.triggered):
            self._phase = AppConstants.PHASE_FINISHED
            self._close_round()
            self.log_info(fl_ctx, f"Training stopped. Exiting at round {self._current_round}.")
            return True
        return False

    def get_persist_state(self, fl_ctx: FLContext) -> dict:
        return {
            "current_round": self._current_round,
            "start_round": self._start_round,
            "num_rounds": self._num_rounds,
            "global_weights": self._global_weights,
        }

    def restore(self, state_data: dict, fl_ctx: FLContext):
        try:
            self._current_round = state_data.get("current_round")
            self._start_round = state_data.get("start_round")
            self._num_rounds = state_data.get("num_rounds")
            self._global_weights = state_data.get("global_weights")
        finally:
            pass
