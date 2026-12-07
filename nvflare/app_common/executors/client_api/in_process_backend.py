# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""in_process backend for ClientAPIExecutor.

Implements the in-process Client API DataBus machinery behind the frozen
ClientAPIBackendSpec surface, with the behavior-parity bar "nothing user-visible":
the trainer script still runs on a thread inside the CJ process, finds its
InProcessClientAPI via the DataBus CLIENT_API_KEY entry, receives tasks over
TOPIC_GLOBAL_RESULT, and returns results over TOPIC_LOCAL_RESULT.

Differences from the legacy executor (see docs/design/client_api_execution_modes.md):

- LOG data is converted to analytics events through the executor-owned
  fire_log_analytics() (single analytics-event ownership point), not a direct
  send_analytic_dxo call.
- initialize() self-unwinds on failure and finalize() is idempotent and
  releases the API entry and callbacks it installed on the process-global DataBus.
"""

import threading
import time
from typing import Optional

from nvflare.apis.fl_constant import FLContextKey, FLMetaKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import UnsafeJobError
from nvflare.apis.shareable import Shareable, make_reply
from nvflare.apis.signal import Signal
from nvflare.apis.utils.analytix_utils import create_analytic_dxo
from nvflare.apis.workspace import Workspace
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.executors.client_api.backend_spec import ClientAPIBackendContext, ClientAPIBackendSpec
from nvflare.app_common.executors.task_script_runner import TaskScriptRunner
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.client.api_spec import CLIENT_API_KEY
from nvflare.client.decomposers import register_framework_decomposers
from nvflare.client.in_process.api import (
    _API_SHUTDOWN_STOP_REASON,
    TOPIC_ABORT,
    TOPIC_GLOBAL_RESULT,
    TOPIC_LOCAL_RESULT,
    TOPIC_LOG_DATA,
    TOPIC_STOP,
    InProcessClientAPI,
)
from nvflare.fuel.data_event.data_bus import DataBus
from nvflare.fuel.data_event.event_manager import EventManager
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.security.logging import secure_format_traceback

# Poll cadence for the result-wait loop and the trainer-side receive() checks.
# The legacy executor exposed this as result_pull_interval (default 0.5); the frozen
# surface deliberately drops the knob, so the default becomes the behavior.
_RESULT_POLL_INTERVAL = 0.5

# Bound for finalize()'s trainer-thread join. TOPIC_STOP is only observed at the trainer's
# next flare call; a trainer stuck in user code (a long GPU op, a loop that never checks
# flare.is_running()) may never observe it. With result_wait_timeout, execute() can return
# while the trainer is still alive, so an unbounded join here could hang CJ/simulator
# teardown forever.
_TRAINER_STOP_JOIN_TIMEOUT = 30.0
_NO_RESULT = object()


class InProcessBackend(ClientAPIBackendSpec):
    """Runs the trainer script on a thread in the CJ process, bridged over DataBus."""

    def __init__(self):
        super().__init__()
        # the spec is a plain ABC: fl_ctx-aware logging goes through the executor back-reference
        # (context.executor.log_*); this logger covers callback paths that have no fl_ctx
        self.logger = get_obj_logger(self)
        self._context: Optional[ClientAPIBackendContext] = None
        self._engine = None
        self._data_bus: Optional[DataBus] = None
        self._event_manager: Optional[EventManager] = None
        self._client_api: Optional[InProcessClientAPI] = None
        self._task_fn_wrapper: Optional[TaskScriptRunner] = None
        self._task_fn_thread: Optional[threading.Thread] = None
        self._local_result = _NO_RESULT
        self._abort = False
        self._abort_reason: Optional[str] = None
        self._train_result_accepted = False
        self._trainer_finished_cleanly = False
        self._finalized = False
        self._subscribed = False

    def initialize(self, context: ClientAPIBackendContext, fl_ctx: FLContext) -> None:
        self._context = context

        task_script_path = context.task_script_path
        if not task_script_path or not task_script_path.endswith(".py"):
            raise ValueError(f"invalid task_script_path '{task_script_path}': in_process mode requires a .py script")

        try:
            register_framework_decomposers(
                context.params_exchange_format,
                context.server_expected_format,
                self.logger,
            )
            self._engine = fl_ctx.get_engine()

            self._data_bus = DataBus()
            self._event_manager = EventManager(self._data_bus)
            self._data_bus.subscribe([TOPIC_LOCAL_RESULT], self._local_result_callback)
            self._data_bus.subscribe([TOPIC_LOG_DATA], self._log_result_callback)
            self._data_bus.subscribe([TOPIC_ABORT], self._to_abort_callback)
            self._data_bus.subscribe([TOPIC_STOP], self._to_stop_callback)
            self._subscribed = True

            workspace: Workspace = fl_ctx.get_prop(FLContextKey.WORKSPACE_OBJECT)
            job_id = fl_ctx.get_prop(FLContextKey.CURRENT_JOB_ID)
            custom_dir = workspace.get_app_custom_dir(job_id)
            self._task_fn_wrapper = TaskScriptRunner(
                custom_dir=custom_dir, script_path=task_script_path, script_args=context.task_script_args
            )

            meta = self._prepare_task_meta(fl_ctx, None)
            self._client_api = InProcessClientAPI(task_metadata=meta, result_check_interval=_RESULT_POLL_INTERVAL)
            self._client_api.init()
            if context.memory_gc_rounds > 0:
                self._client_api.configure_memory_management(
                    gc_rounds=context.memory_gc_rounds, cuda_empty_cache=context.cuda_empty_cache
                )
            # this is how the trainer script's flare.init() finds the API instance
            self._data_bus.put_data(CLIENT_API_KEY, self._client_api)

            # daemon: a deliberate divergence from the legacy executor (non-daemon). With
            # result_wait_timeout, execute() can return while the trainer is still running;
            # a trainer wedged in user code never observes TOPIC_STOP, and a non-daemon
            # thread would then block process exit even after finalize() gives up its
            # bounded join. finalize() still joins cooperatively first.
            self._task_fn_thread = threading.Thread(
                target=self._task_fn_wrapper.run, name="client_api_in_process_trainer", daemon=True
            )
            self._task_fn_thread.start()
        except BaseException:
            # contract (backend_spec): initialize() self-unwinds its partial setup on failure;
            # the executor does not call finalize() on a half-initialized backend. BaseException
            # ensures partial DataBus subscriptions/API state are also cleaned up for
            # KeyboardInterrupt/SystemExit.
            self._unwind()
            raise

    def execute(self, task_name: str, shareable: Shareable, fl_ctx: FLContext, abort_signal: Signal) -> Shareable:
        self._context.executor.log_info(fl_ctx, f"execute for task ({task_name})")

        if abort_signal.triggered:
            self._event_manager.fire_event(TOPIC_ABORT, f"'{task_name}' is aborted, abort_signal_triggered")
            return make_reply(ReturnCode.TASK_ABORTED)

        if not self._trainer_thread_is_alive():
            clean_reply = self._handle_exited_trainer(task_name, shareable, fl_ctx)
            if clean_reply is not None:
                return clean_reply

        if self._abort:
            # An in-process trainer that aborted (script failure, prior timeout, STOP) is gone
            # for good -- the thread is never relaunched. Fail fast with an accurate return code:
            # TASK_ABORTED here would be misleading (this task was never delivered and the
            # abort_signal never triggered). The legacy executor could not reach this state in a
            # healthy job (it had no result-wait bound), so this is new, documented behavior.
            self._context.executor.log_error(
                fl_ctx,
                f"in-process trainer is no longer available (reason: {self._abort_reason}); "
                f"failing task '{task_name}'",
            )
            return make_reply(ReturnCode.EXECUTION_EXCEPTION)

        # Drop any stale result from a previously timed-out task: a result published
        # concurrently with that task's timeout decision must not satisfy this task's wait.
        # No further correlation is needed: execute() runs one task at a time, and any
        # trainer abort latches _abort above, so at most one such straggler can exist.
        self._local_result = _NO_RESULT

        try:
            # kept from the legacy executor: some task scripts read this ad-hoc prop
            fl_ctx.set_prop("abort_signal", abort_signal)

            meta = self._prepare_task_meta(fl_ctx, task_name)
            self._client_api.set_meta(meta)

            shareable.set_header(FLMetaKey.JOB_ID, fl_ctx.get_job_id())
            shareable.set_header(FLMetaKey.SITE_NAME, fl_ctx.get_identity_name())

            self._context.executor.log_info(fl_ctx, "sending task data to in-process trainer")
            self._event_manager.fire_event(TOPIC_GLOBAL_RESULT, shareable)

            result_wait_timeout = self._context.result_wait_timeout
            # monotonic: a wall-clock step (NTP, VM resume) must not fire a spurious timeout,
            # which would kill the trainer for the rest of the job
            wait_start = time.monotonic()
            wait_deadline = None if result_wait_timeout is None else wait_start + result_wait_timeout
            self._context.executor.log_info(fl_ctx, "waiting for result from in-process trainer")
            while True:
                if abort_signal.triggered or self._abort:
                    # notify the trainer that the task is aborted
                    self._event_manager.fire_event(TOPIC_ABORT, f"'{task_name}' is aborted, abort_signal_triggered")
                    return make_reply(ReturnCode.TASK_ABORTED)

                if self._local_result is not _NO_RESULT:
                    result = self._local_result
                    self._local_result = _NO_RESULT

                    if not isinstance(result, Shareable):
                        self._context.executor.log_error(
                            fl_ctx, f"bad task result from trainer: expect Shareable but got {type(result)}"
                        )
                        return make_reply(ReturnCode.EXECUTION_EXCEPTION)

                    current_round = shareable.get_header(AppConstants.CURRENT_ROUND)
                    if current_round is not None:
                        result.set_header(AppConstants.CURRENT_ROUND, current_round)
                    if self._is_train_task(task_name) and result.get_return_code() == ReturnCode.OK:
                        self._train_result_accepted = True
                    return result

                if not self._trainer_thread_is_alive():
                    clean_reply = self._handle_exited_trainer(
                        task_name, shareable, fl_ctx, default_reason="trainer thread exited before producing a result"
                    )
                    if clean_reply is not None:
                        return clean_reply
                    self._context.executor.log_error(fl_ctx, f"{self._abort_reason} for task '{task_name}'")
                    return make_reply(ReturnCode.EXECUTION_EXCEPTION)

                now = time.monotonic()
                if wait_deadline is not None and now >= wait_deadline:
                    # the contract forbids waiting unbounded past the configured bound: tell the
                    # trainer to stop this task and fail the round
                    self._event_manager.fire_event(
                        TOPIC_ABORT, f"'{task_name}' timed out after {result_wait_timeout}s waiting for result"
                    )
                    self._context.executor.log_error(
                        fl_ctx, f"timed out after {result_wait_timeout}s waiting for '{task_name}' result"
                    )
                    return make_reply(ReturnCode.EXECUTION_EXCEPTION)

                sleep_time = _RESULT_POLL_INTERVAL
                if wait_deadline is not None:
                    sleep_time = min(sleep_time, wait_deadline - now)
                time.sleep(sleep_time)
        except UnsafeJobError:
            raise
        except Exception:
            self._context.executor.log_error(fl_ctx, secure_format_traceback())
            self._event_manager.fire_event(TOPIC_ABORT, f"'{task_name}' failed: {secure_format_traceback()}")
            return make_reply(ReturnCode.EXECUTION_EXCEPTION)

    def finalize(self, fl_ctx: FLContext) -> None:
        # contract: idempotent and must not raise
        if self._finalized:
            return
        self._finalized = True
        # separate try blocks: a failure publishing the stop event must not skip the join
        try:
            if self._event_manager is not None:
                self._event_manager.fire_event(TOPIC_STOP, "END_RUN received")
        except Exception:
            self.logger.error(secure_format_traceback())
        try:
            thread = self._task_fn_thread
            if thread is not None and thread.is_alive():
                # bounded: TOPIC_STOP is only seen at the trainer's next flare call, and a
                # trainer stuck in user code may never make one -- do not hang teardown on it
                thread.join(timeout=_TRAINER_STOP_JOIN_TIMEOUT)
                if thread.is_alive():
                    self.logger.error(
                        f"in-process trainer thread did not stop within {_TRAINER_STOP_JOIN_TIMEOUT}s "
                        f"after TOPIC_STOP; abandoning it (daemon thread, will not block process exit; "
                        f"its API is closed, so any later send/log from it is dropped)"
                    )
                    if self._task_fn_wrapper is not None:
                        self._task_fn_wrapper.release_runtime()
        except Exception:
            self.logger.error(secure_format_traceback())
        finally:
            self._unwind()

    def _unwind(self) -> None:
        """Release the API and DataBus state owned by this backend.

        Each step is individually best-effort: a failure in one must not skip the others.
        """
        # Close the API first so it detaches its subscriptions and blocks late publications
        # from an abandoned trainer while the remaining cleanup runs.
        if self._client_api is not None:
            try:
                self._client_api.close()
            except Exception:
                self.logger.error(secure_format_traceback())
            try:
                if self._data_bus is not None and self._data_bus.get_data(CLIENT_API_KEY) is self._client_api:
                    # Clear only the entry still owned by this backend.
                    self._data_bus.put_data(CLIENT_API_KEY, None)
            except Exception:
                self.logger.error(secure_format_traceback())
        if self._data_bus is not None and self._subscribed:
            for topic, callback in (
                (TOPIC_LOCAL_RESULT, self._local_result_callback),
                (TOPIC_LOG_DATA, self._log_result_callback),
                (TOPIC_ABORT, self._to_abort_callback),
                (TOPIC_STOP, self._to_stop_callback),
            ):
                try:
                    self._data_bus.unsubscribe(topic, callback)
                except Exception:
                    self.logger.error(secure_format_traceback())
            self._subscribed = False
        self._client_api = None

    def _prepare_task_meta(self, fl_ctx: FLContext, task_name: Optional[str]) -> dict:
        return self._context.build_task_metadata(fl_ctx.get_identity_name(), fl_ctx.get_job_id(), task_name)

    def _trainer_thread_is_alive(self) -> bool:
        thread = self._task_fn_thread
        return thread is not None and thread.is_alive()

    def _latch_abort(self, reason: str) -> None:
        self._abort = True
        if self._abort_reason is None:
            self._abort_reason = reason

    def _local_result_callback(self, topic, data, databus):
        if not isinstance(data, Shareable):
            # do not raise into the trainer's send path; record the bad result and let the
            # execute() loop reply EXECUTION_EXCEPTION (a raise here would surface in the
            # trainer thread, not the CJ)
            self.logger.error(f"bad task result from trainer: expect Shareable but got {type(data)}")
        self._local_result = data

    def _log_result_callback(self, topic, data, databus):
        result = data
        if not isinstance(result, dict):
            self.logger.error(f"invalid result format, expecting Dict, but got {type(result)}")
            return

        try:
            if "key" in result:
                result["tag"] = result.pop("key")
            dxo = create_analytic_dxo(**result)

            # single analytics-event ownership point: the executor decides local vs fed fire path
            with self._engine.new_context() as fl_ctx:
                self._context.executor.fire_log_analytics(fl_ctx, dxo)
        except Exception:
            # DataBus callback failures otherwise disappear in the thread-pool Future, dropping the
            # metric without any useful diagnostic.
            self.logger.error(f"failed to process trainer LOG data: {secure_format_traceback()}")

    def _to_abort_callback(self, topic, data, databus):
        # keep the FIRST cause: later echoes (e.g. our own fail-fast fires) must not mask it
        self._latch_abort(f"{topic}: {data}")

    def _to_stop_callback(self, topic, data, databus):
        # InProcessClientAPI.shutdown() fires TOPIC_STOP right before a clean exit; defer
        # abort latching until the thread actually exits so clean early-stoppers are
        # distinguished from failures.
        if data == _API_SHUTDOWN_STOP_REASON:
            return
        self._latch_abort(f"{topic}: {data}")

    def _is_train_task(self, task_name: str) -> bool:
        train_task_name = getattr(self._context, "train_task_name", None) or AppConstants.TASK_TRAIN
        return task_name == train_task_name

    def _handle_exited_trainer(
        self,
        task_name: str,
        shareable: Shareable,
        fl_ctx: FLContext,
        default_reason: str = "trainer thread exited without signaling ABORT",
    ) -> Optional[Shareable]:
        if not self._trainer_finished_cleanly:
            exited_cleanly = getattr(self._task_fn_wrapper, "exited_cleanly", False)
            if self._train_result_accepted and not self._abort and exited_cleanly:
                self._trainer_finished_cleanly = True
            else:
                exit_reason = getattr(self._task_fn_wrapper, "exit_reason", None)
                self._latch_abort(exit_reason or default_reason)
                return None

        if self._is_train_task(task_name):
            self._context.executor.log_warning(
                fl_ctx,
                f"in-process trainer exited cleanly after training; returning 0-step result for '{task_name}'",
            )
            reply = FLModelUtils.to_shareable(
                FLModel(params={}, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 0})
            )
            current_round = shareable.get_header(AppConstants.CURRENT_ROUND)
            if current_round is not None:
                reply.set_header(AppConstants.CURRENT_ROUND, current_round)
            return reply

        self._context.executor.log_warning(
            fl_ctx,
            f"in-process trainer already exited cleanly; failing non-train task '{task_name}'",
        )
        return make_reply(ReturnCode.EXECUTION_EXCEPTION)
