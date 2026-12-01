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
import fnmatch
import threading
import time
import uuid
from contextvars import ContextVar
from dataclasses import replace

from nvflare.apis.event_type import EventType
from nvflare.apis.executor import Executor
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import (
    ConfigVarName,
    FilterKey,
    FLContextKey,
    ReservedKey,
    ReservedTopic,
    ReturnCode,
    ServerCommandKey,
    ServerCommandNames,
    TaskResultReceipt,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import NotReadyToEndRun, UnsafeJobError
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_reply
from nvflare.apis.signal import Signal
from nvflare.apis.task_launcher_spec import TaskExecutionInterrupted
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.apis.utils.fl_context_utils import add_job_audit_event
from nvflare.apis.utils.reliable_message import ReliableMessage
from nvflare.apis.utils.task_utils import apply_filters, get_filters, materialize_lazy_download_refs
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.streaming.download_service import DownloadService
from nvflare.fuel.sec.task_audit import (
    TaskAuditContext,
    build_context,
    current_context,
    prepare,
    record,
    reply_status,
    set_context,
    use_context,
)
from nvflare.fuel.utils.fobs.decomposers.via_downloader import contains_lazy_download_ref
from nvflare.fuel.utils.msg_root_utils import delete_msg_root
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, SpecialTaskName, TaskConstant, new_cell_message
from nvflare.private.fed.client.client_engine_executor_spec import ClientEngineExecutorSpec, TaskAssignment
from nvflare.private.fed.tbi import TBI
from nvflare.private.json_configer import ConfigError
from nvflare.private.privacy_manager import Scope
from nvflare.security.logging import secure_format_exception
from nvflare.widgets.info_collector import GroupInfoCollector, InfoCollector

from .utils import determine_parent_name

_TASK_CHECK_RESULT_OK = 0
_TASK_CHECK_RESULT_TRY_AGAIN = 1
_TASK_CHECK_RESULT_TASK_GONE = 2
_TASK_CHECK_RESULT_ABORTED = 3
_TASK_AUDIT_CONTEXT = "_task_audit_context"
_TASK_AUDIT_RESULT_REFERENCE = "_task_audit_result_reference"
_END_RUN_PANIC = "_end_run_panic"
_USE_STORED_AUDIT_CONTEXT = object()
_publication_audit_snapshot = ContextVar("publication_audit_snapshot", default=_USE_STORED_AUDIT_CONTEXT)
_auxiliary_task = ContextVar("auxiliary_task", default=False)


class TaskRouter:
    def __init__(self):
        self.task_table = {}
        self.patterns = []

    @staticmethod
    def _is_pattern(p: str):
        return "*" in p

    def add_executor(self, tasks: list, executor: Executor):
        for t in tasks:
            assert isinstance(t, str)
            if t in self.task_table:
                raise ConfigError(f'multiple executors defined for task "{t}"')
            self.task_table[t] = executor
            if self._is_pattern(t):
                self.patterns.append((t, executor))

    def route(self, task_name: str):
        e = self.task_table.get(task_name)
        if e:
            return e

        # check patterns
        for p, e in self.patterns:
            if fnmatch.fnmatch(task_name, p):
                return e
        return None


class ClientRunnerConfig(object):
    def __init__(
        self,
        task_router: TaskRouter,
        task_data_filters: dict,  # task_name => list of filters
        task_result_filters: dict,  # task_name => list of filters
        handlers=None,  # list of event handlers
        components=None,  # dict of extra python objects: id => object
        default_task_fetch_interval: float = 0.5,
    ):
        """To init ClientRunnerConfig.

        Args:
            task_router: TaskRouter object to find executor for a task
            task_data_filters: task_name => list of data filters
            task_result_filters: task_name => list of result filters
            handlers: list of event handlers
            components: dict of extra python objects: id => object
            default_task_fetch_interval: default task fetch interval before getting the correct value from server.
                default is set to 0.5.
        """
        self.task_router = task_router
        self.task_data_filters = task_data_filters
        self.task_result_filters = task_result_filters
        self.handlers = handlers
        self.components = components
        self.default_task_fetch_interval = default_task_fetch_interval

        if not components:
            self.components = {}

        if not handlers:
            self.handlers = []

    def add_component(self, comp_id: str, component: object):
        if not isinstance(comp_id, str):
            raise TypeError(f"component id must be str but got {type(comp_id)}")

        if comp_id in self.components:
            raise ValueError(f"duplicate component id {comp_id}")

        self.components[comp_id] = component
        if isinstance(component, FLComponent):
            self.handlers.append(component)


class ClientRunner(TBI):
    def __init__(
        self,
        client_config: dict,
        config: ClientRunnerConfig,
        job_id: str,
        engine: ClientEngineExecutorSpec,
    ):
        """Initializes the ClientRunner.

        Args:
            client_config: provisioned client config.
            config: ClientRunnerConfig
            job_id: job id
            engine: ClientEngine object
        """

        TBI.__init__(self)
        self.client_config = client_config
        self.task_router = config.task_router
        self.task_data_filters = config.task_data_filters
        self.task_result_filters = config.task_result_filters
        self.default_task_fetch_interval = config.default_task_fetch_interval

        # parent target is where we will pull task and send task results to
        self.parent_target = self._determine_parent_target()
        self.job_id = job_id
        self.engine = engine
        self.run_abort_signal = Signal()
        # Unlike run_abort_signal (also triggered by normal END_RUN), this bit
        # identifies teardown initiated by an abort/fatal path.
        self._run_abort_requested = False
        self._end_run_state = threading.local()
        self.task_lock = threading.Lock()
        self.running_tasks = {}  # task_id => TaskAssignment

        self.task_check_timeout = self.get_positive_float_var(ConfigVarName.TASK_CHECK_TIMEOUT, 5.0)
        self.task_check_interval = self.get_positive_float_var(ConfigVarName.TASK_CHECK_INTERVAL, 5.0)
        self.job_heartbeat_interval = self.get_positive_float_var(ConfigVarName.JOB_HEARTBEAT_INTERVAL, 10.0)
        self.get_task_timeout = self.get_positive_float_var(ConfigVarName.GET_TASK_TIMEOUT, None)
        self.submit_task_result_timeout = self.get_positive_float_var(ConfigVarName.SUBMIT_TASK_RESULT_TIMEOUT, None)
        self._register_aux_message_handlers(engine)
        self.register_event_handler(EventType.TASK_ASSIGNMENT_SENT, self._handle_task_sent_event)
        self.register_event_handler(EventType.TASK_RESULT_RECEIVED, self._handle_task_result_received_event)

    def _handle_task_sent_event(self, event_type: str, fl_ctx: FLContext):
        self.log_debug(fl_ctx, f"received TASK_ASSIGNMENT_SENT {event_type}")
        task_data = fl_ctx.get_prop(FLContextKey.TASK_DATA)
        assert isinstance(task_data, Shareable)
        peer_ctx = fl_ctx.get_peer_context()
        with self.task_lock:
            task = self.running_tasks.get(fl_ctx.get_prop(FLContextKey.TASK_ID))
            if task and isinstance(peer_ctx, FLContext) and peer_ctx.get_job_id() == self.job_id:
                task.restore_assignment_identity(task_data)
                task.child_result_receipts.setdefault(peer_ctx.get_identity_name(), False)
        task_name = task_data.get_header(ReservedHeaderKey.TASK_NAME)
        executor = None
        if not task_name:
            self.log_error(fl_ctx, f"missing {ReservedHeaderKey.TASK_NAME} from the task data")
        else:
            # find executor
            executor = self.find_executor(task_name)

        event = EventType.POST_TASK_ASSIGNMENT_SENT
        if executor:
            # fire the event to the executor
            self.log_info(fl_ctx, f"firing {event} to executor {type(executor)}")
            fire_event_to_components(event, [executor], fl_ctx)
        else:
            self.fire_event(event, fl_ctx)

    def _handle_task_result_received_event(self, event_type: str, fl_ctx: FLContext):
        self.log_info(fl_ctx, f"received TASK_RESULT_RECEIVED {event_type}")
        result = fl_ctx.get_prop(FLContextKey.TASK_RESULT)
        assert isinstance(result, Shareable)
        task_name = result.get_header(ReservedHeaderKey.TASK_NAME)
        executor = None
        if not task_name:
            self.log_error(fl_ctx, f"missing {ReservedHeaderKey.TASK_NAME} from the task result")
        else:
            # find executor
            executor = self.find_executor(task_name)

        event = EventType.POST_TASK_RESULT_RECEIVED
        if executor:
            # fire the event to the executor
            self.log_info(fl_ctx, f"firing {event} to executor {type(executor)}")
            fire_event_to_components(event, [executor], fl_ctx)
        else:
            self.fire_event(event, fl_ctx)

    def set_cell(self, cell):
        pass

    def find_executor(self, task_name):
        return self.task_router.route(task_name)

    def _register_aux_message_handlers(self, engine):
        engine.register_aux_message_handler(topic=ReservedTopic.END_RUN, message_handle_func=self._handle_end_run)
        engine.register_aux_message_handler(topic=ReservedTopic.DO_TASK, message_handle_func=self._handle_do_task)

    @staticmethod
    def _reply_and_audit(reply: Shareable, ref, msg, fl_ctx: FLContext) -> Shareable:
        audit_event_id = add_job_audit_event(fl_ctx=fl_ctx, ref=ref, msg=msg)
        reply.set_header(ReservedKey.AUDIT_EVENT_ID, audit_event_id)
        # Keep the identifier from our writer separately from the mutable reply.
        prepare(
            lambda: fl_ctx.set_prop(
                _TASK_AUDIT_RESULT_REFERENCE,
                audit_event_id if isinstance(audit_event_id, str) else "",
                private=True,
                sticky=False,
            )
        )
        return reply

    def _process_task(self, task: TaskAssignment, fl_ctx: FLContext) -> Shareable:
        local_context = build_context(fl_ctx)
        with use_context(local_context):
            prepare(lambda: fl_ctx.set_prop(_TASK_AUDIT_CONTEXT, local_context, private=True, sticky=False))
            prepare(lambda: fl_ctx.set_prop(_TASK_AUDIT_RESULT_REFERENCE, "", private=True, sticky=False))
            reply = self._process_task_impl(task, fl_ctx)
            record(
                "task.result.prepared",
                context=self._publication_audit_context(fl_ctx),
                status=reply_status(reply),
            )
            return reply

    @staticmethod
    def _publication_audit_context(fl_ctx):
        context = prepare(lambda: fl_ctx.get_prop(_TASK_AUDIT_CONTEXT))
        if not isinstance(context, TaskAuditContext):
            context = build_context(fl_ctx)
        reference = prepare(lambda: fl_ctx.get_prop(_TASK_AUDIT_RESULT_REFERENCE, ""), default="")
        return prepare(
            lambda: replace(context, reference=reference if isinstance(reference, str) else ""),
            default=build_context(fl_ctx),
        )

    def _process_task_impl(self, task: TaskAssignment, fl_ctx: FLContext) -> Shareable:
        cookie_jar = task.data.get_cookie_jar() if isinstance(task.data, Shareable) else None
        cookie_jar = dict(cookie_jar) if cookie_jar else None
        reply = self._do_process_task(task, fl_ctx)
        # Bind the actual outgoing reply on every path, including an early
        # filter failure that replaced a previously successful executor result.
        fl_ctx.set_prop(FLContextKey.TASK_RESULT, value=reply, private=True, sticky=False)

        if cookie_jar:
            reply.set_cookie_jar(cookie_jar)

        reply.set_header(ReservedHeaderKey.TASK_NAME, task.name)
        reply.set_header(ReservedHeaderKey.TASK_ID, task.task_id)
        if task.attempt_id is not None:
            reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, task.attempt_id)
            reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
        return reply

    def _do_process_task(self, task: TaskAssignment, fl_ctx: FLContext) -> Shareable:
        if fl_ctx.is_job_unsafe():
            record("task.assignment.rejected", context=build_context(fl_ctx), reason="job_unsafe")
            return make_reply(ReturnCode.UNSAFE_JOB)

        with self.task_lock:
            self.running_tasks[task.task_id] = task

        abort_signal = Signal(parent=self.run_abort_signal)
        try:
            reply = self._do_task(task, fl_ctx, abort_signal)
        except TaskExecutionInterrupted:
            raise
        except Exception as ex:
            context = prepare(lambda: fl_ctx.get_prop(_TASK_AUDIT_CONTEXT), default=build_context(fl_ctx))
            record("task.processing.error", context=context, reason="processing_error")
            self.log_exception(fl_ctx, secure_format_exception(ex))
            reply = make_reply(ReturnCode.EXECUTION_EXCEPTION)

        with self.task_lock:
            self.running_tasks.pop(task.task_id, None)

        if not isinstance(reply, Shareable):
            self.log_error(fl_ctx, f"task reply must be Shareable, but got {type(reply)}")
            reply = make_reply(ReturnCode.EXECUTION_EXCEPTION)

        return reply

    def _do_task(self, task: TaskAssignment, fl_ctx: FLContext, abort_signal: Signal) -> Shareable:
        with use_context(build_context(fl_ctx)):
            return self._do_task_impl(task, fl_ctx, abort_signal)

    def _do_task_impl(self, task: TaskAssignment, fl_ctx: FLContext, abort_signal: Signal) -> Shareable:
        if not isinstance(task.data, Shareable):
            record("task.assignment.rejected", reason="bad_task_data")
            self.log_error(fl_ctx, f"got invalid task data in assignment: expect Shareable, but got {type(task.data)}")
            return make_reply(ReturnCode.BAD_TASK_DATA)

        fl_ctx.set_prop(FLContextKey.TASK_DATA, value=task.data, private=True, sticky=False)
        fl_ctx.set_prop(FLContextKey.TASK_NAME, value=task.name, private=True, sticky=False)
        fl_ctx.set_prop(FLContextKey.TASK_ID, value=task.task_id, private=True, sticky=False)
        fl_ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, value=task.attempt_id, private=True, sticky=False)
        fl_ctx.set_prop(FLContextKey.WORKFLOW, value=task.workflow_id, private=True, sticky=False)

        server_audit_event_id = task.data.get_header(ReservedKey.AUDIT_EVENT_ID, "")
        receipt_audit_event_id = add_job_audit_event(
            fl_ctx=fl_ctx, ref=server_audit_event_id, msg="received task from server"
        )

        peer_ctx = fl_ctx.get_peer_context()
        if not peer_ctx:
            record("task.assignment.rejected", reason="missing_peer_context")
            self.log_error(fl_ctx, "missing peer context in Server task assignment")
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.MISSING_PEER_CONTEXT),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.MISSING_PEER_CONTEXT}",
            )

        if not isinstance(peer_ctx, FLContext):
            record("task.assignment.rejected", reason="bad_peer_context")
            self.log_error(
                fl_ctx,
                "bad peer context in Server task assignment: expects FLContext but got {}".format(type(peer_ctx)),
            )
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.BAD_PEER_CONTEXT),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.BAD_PEER_CONTEXT}",
            )

        task.data.set_peer_props(peer_ctx.get_all_public_props())
        peer_job_id = peer_ctx.get_job_id()
        if peer_job_id != self.job_id:
            record("task.assignment.rejected", reason="job_mismatch")
            self.log_error(fl_ctx, "bad task assignment: not for the same job_id")
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.RUN_MISMATCH),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.RUN_MISMATCH}",
            )

        context = prepare(
            lambda: build_context(
                fl_ctx,
                task_name=task.name,
                # Direct-task identifiers come from the requester, not a local assignment.
                task_id="" if _auxiliary_task.get() else task.task_id,
                workflow_id="" if _auxiliary_task.get() else task.workflow_id or "",
                attempt_id="" if _auxiliary_task.get() else task.attempt_id or "",
                reference=(
                    receipt_audit_event_id
                    if not _auxiliary_task.get() and isinstance(receipt_audit_event_id, str)
                    else ""
                ),
                site=fl_ctx.get_identity_name() or "",
            ),
            default=build_context(fl_ctx),
        )
        set_context(context)
        prepare(lambda: fl_ctx.set_prop(_TASK_AUDIT_CONTEXT, current_context(), private=True, sticky=False))
        record("task.assignment.received")
        executor = self.find_executor(task.name)
        if not executor:
            record("task.assignment.rejected", reason="unknown_executor")
            self.log_error(fl_ctx, f"bad task assignment: no executor available for task {task.name}")
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.TASK_UNKNOWN),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.TASK_UNKNOWN}",
            )

        release_task_data = None
        try:
            resolve = getattr(executor, "resolve_task_data", None)
            if callable(resolve) and contains_lazy_download_ref(task.data):
                try:
                    if get_filters(
                        Scope.TASK_DATA_FILTERS_NAME, fl_ctx, self.task_data_filters, task.name, FilterKey.IN
                    ):
                        task.data = materialize_lazy_download_refs(
                            task.data, fl_ctx.get_engine().get_cell(), abort_signal
                        )
                    else:
                        task.data, release_task_data = resolve(task.data, fl_ctx, abort_signal=abort_signal)
                    fl_ctx.set_prop(FLContextKey.TASK_DATA, value=task.data, private=True, sticky=False)
                except Exception as e:
                    record(
                        "task.filter.aborted" if abort_signal.triggered else "task.filter.error",
                        reason="abort_signal" if abort_signal.triggered else "data_resolution_error",
                        stage="data_resolution",
                    )
                    self.log_exception(fl_ctx, f"task data resolution failed: {secure_format_exception(e)}")
                    return self._reply_and_audit(
                        reply=make_reply(
                            ReturnCode.TASK_ABORTED if abort_signal.triggered else ReturnCode.BAD_TASK_DATA
                        ),
                        ref=server_audit_event_id,
                        fl_ctx=fl_ctx,
                        msg="task data resolution failed",
                    )
            return self._execute_task(task, fl_ctx, abort_signal, executor, server_audit_event_id)
        finally:
            if release_task_data is not None:
                release_task_data()

    def _execute_task(self, task, fl_ctx, abort_signal, executor, server_audit_event_id):
        executor_name = executor.__class__.__name__

        self.log_debug(fl_ctx, "firing event EventType.BEFORE_TASK_DATA_FILTER")
        self.fire_event(EventType.BEFORE_TASK_DATA_FILTER, fl_ctx)

        task_data = task.data
        try:
            filter_name = Scope.TASK_DATA_FILTERS_NAME
            task_data = apply_filters(
                filter_name,
                task_data,
                fl_ctx,
                self.task_data_filters,
                task.name,
                FilterKey.IN,
                abort_signal=abort_signal,
            )
        except UnsafeJobError:
            record("task.filter.error", reason="unsafe_job", stage="data_filter", status=ReturnCode.UNSAFE_JOB)
            self.log_exception(fl_ctx, "UnsafeJobError from Task Data Filters")
            executor.unsafe = True
            fl_ctx.set_job_is_unsafe()
            self._run_abort_requested = True
            self.run_abort_signal.trigger(True)
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.UNSAFE_JOB),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.UNSAFE_JOB}",
            )
        except Exception as e:
            if abort_signal.triggered:
                record("task.filter.aborted", reason="abort_signal", stage="data_filter")
                return self._reply_and_audit(
                    reply=make_reply(ReturnCode.TASK_ABORTED),
                    ref=server_audit_event_id,
                    fl_ctx=fl_ctx,
                    msg=f"submit result: {ReturnCode.TASK_ABORTED}",
                )
            record("task.filter.error", reason="filter_error", stage="data_filter")
            self.log_exception(fl_ctx, f"Processing error from Task Data Filters : {secure_format_exception(e)}")
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.TASK_DATA_FILTER_ERROR),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.TASK_DATA_FILTER_ERROR}",
            )

        if not isinstance(task_data, Shareable):
            record("task.filter.error", reason="invalid_filter_result", stage="data_filter")
            self.log_error(
                fl_ctx, "task data was converted to wrong type: expect Shareable but got {}".format(type(task_data))
            )
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.TASK_DATA_FILTER_ERROR),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.TASK_DATA_FILTER_ERROR}",
            )

        task.restore_assignment_identity(task_data)
        task.data = task_data

        self.log_debug(fl_ctx, "firing event EventType.AFTER_TASK_DATA_FILTER")
        fl_ctx.set_prop(FLContextKey.TASK_DATA, value=task.data, private=True, sticky=False)
        self.fire_event(EventType.AFTER_TASK_DATA_FILTER, fl_ctx)

        self.log_debug(fl_ctx, "firing event EventType.BEFORE_TASK_EXECUTION")
        fl_ctx.set_prop(FLContextKey.TASK_DATA, value=task.data, private=True, sticky=False)
        self.fire_event(EventType.BEFORE_TASK_EXECUTION, fl_ctx)
        # Task_data is needed in the executor, don't clean it here

        try:
            self.log_info(fl_ctx, f"invoking task executor {executor_name}")
            add_job_audit_event(fl_ctx=fl_ctx, msg=f"invoked executor {executor_name}")

            record("task.execution.started")
            try:
                reply = executor.execute(task.name, task.data, fl_ctx, abort_signal)
            except BaseException:
                if abort_signal.triggered:
                    record("task.execution.aborted", reason="abort_signal")
                    return self._reply_and_audit(
                        reply=make_reply(ReturnCode.TASK_ABORTED),
                        ref=server_audit_event_id,
                        fl_ctx=fl_ctx,
                        msg=f"submit result: {ReturnCode.TASK_ABORTED}",
                    )
                raise

            if abort_signal.triggered:
                record("task.execution.aborted", reason="abort_signal")
                return self._reply_and_audit(
                    reply=make_reply(ReturnCode.TASK_ABORTED),
                    ref=server_audit_event_id,
                    fl_ctx=fl_ctx,
                    msg=f"submit result: {ReturnCode.TASK_ABORTED}",
                )

            if not isinstance(reply, Shareable):
                record("task.execution.error", reason="invalid_executor_result")
                self.log_error(
                    fl_ctx, f"bad result generated by executor {executor_name}: must be Shareable but got {type(reply)}"
                )
                return self._reply_and_audit(
                    reply=make_reply(ReturnCode.EXECUTION_RESULT_ERROR),
                    ref=server_audit_event_id,
                    fl_ctx=fl_ctx,
                    msg=f"submit result: {ReturnCode.EXECUTION_RESULT_ERROR}",
                )

        except TaskExecutionInterrupted:
            record("task.execution.interrupted", reason="execution_interrupted")
            # Do not close the outstanding server assignment with an error result.
            raise
        except RuntimeError as e:
            record("task.execution.error", reason="executor_runtime_error")
            self.log_exception(
                fl_ctx, f"RuntimeError from executor {executor_name}: {secure_format_exception(e)}: Aborting the job!"
            )
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.EXECUTION_RESULT_ERROR),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.EXECUTION_RESULT_ERROR}",
            )
        except UnsafeJobError:
            record("task.execution.error", reason="unsafe_job", status=ReturnCode.UNSAFE_JOB)
            self.log_exception(fl_ctx, f"UnsafeJobError from executor {executor_name}")
            executor.unsafe = True
            fl_ctx.set_job_is_unsafe()
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.UNSAFE_JOB),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.UNSAFE_JOB}",
            )
        except Exception as e:
            record("task.execution.error", reason="executor_exception")
            self.log_exception(fl_ctx, f"Processing error from executor {executor_name}: {secure_format_exception(e)}")
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.EXECUTION_EXCEPTION),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.EXECUTION_EXCEPTION}",
            )
        finally:
            fl_ctx.set_prop(FLContextKey.TASK_DATA, value=None, private=True, sticky=False)

        record("task.execution.returned", status=reply_status(reply))
        fl_ctx.set_prop(FLContextKey.TASK_RESULT, value=reply, private=True, sticky=False)

        self.log_debug(fl_ctx, "firing event EventType.AFTER_TASK_EXECUTION")
        self.fire_event(EventType.AFTER_TASK_EXECUTION, fl_ctx)

        self.log_debug(fl_ctx, "firing event EventType.BEFORE_TASK_RESULT_FILTER")
        self.fire_event(EventType.BEFORE_TASK_RESULT_FILTER, fl_ctx)

        try:
            filter_name = Scope.TASK_RESULT_FILTERS_NAME
            reply = apply_filters(
                filter_name,
                reply,
                fl_ctx,
                self.task_result_filters,
                task.name,
                FilterKey.OUT,
                abort_signal=abort_signal,
            )
        except UnsafeJobError:
            record("task.filter.error", reason="unsafe_job", stage="result_filter", status=ReturnCode.UNSAFE_JOB)
            self.log_exception(fl_ctx, "UnsafeJobError from Task Result Filters")
            executor.unsafe = True
            fl_ctx.set_job_is_unsafe()
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.UNSAFE_JOB),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.UNSAFE_JOB}",
            )
        except Exception as e:
            if abort_signal.triggered:
                record("task.filter.aborted", reason="abort_signal", stage="result_filter")
                return self._reply_and_audit(
                    reply=make_reply(ReturnCode.TASK_ABORTED),
                    ref=server_audit_event_id,
                    fl_ctx=fl_ctx,
                    msg=f"submit result: {ReturnCode.TASK_ABORTED}",
                )
            record("task.filter.error", reason="filter_error", stage="result_filter")
            self.log_exception(fl_ctx, f"Processing error in Task Result Filter : {secure_format_exception(e)}")
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.TASK_RESULT_FILTER_ERROR),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.TASK_RESULT_FILTER_ERROR}",
            )

        if not isinstance(reply, Shareable):
            record("task.filter.error", reason="invalid_filter_result", stage="result_filter")
            self.log_error(
                fl_ctx, "task result was converted to wrong type: expect Shareable but got {}".format(type(reply))
            )
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.TASK_RESULT_FILTER_ERROR),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.TASK_RESULT_FILTER_ERROR}",
            )

        self.log_debug(fl_ctx, "firing event EventType.AFTER_TASK_RESULT_FILTER")
        self.fire_event_with_data(EventType.AFTER_TASK_RESULT_FILTER, fl_ctx, FLContextKey.TASK_RESULT, reply)
        self.log_info(fl_ctx, "finished processing task")

        if not isinstance(reply, Shareable):
            record("task.processing.error", reason="invalid_processing_result")
            self.log_error(
                fl_ctx, "task processing error: expects result to be Shareable, but got {}".format(type(reply))
            )
            return self._reply_and_audit(
                reply=make_reply(ReturnCode.EXECUTION_RESULT_ERROR),
                ref=server_audit_event_id,
                fl_ctx=fl_ctx,
                msg=f"submit result: {ReturnCode.EXECUTION_RESULT_ERROR}",
            )

        return self._reply_and_audit(reply=reply, ref=server_audit_event_id, fl_ctx=fl_ctx, msg="submit result OK")

    def _try_run(self):
        heartbeat_thread = threading.Thread(target=self._send_job_heartbeat, args=[], daemon=True)
        heartbeat_thread.start()

        while not self.run_abort_signal.triggered:
            with self.engine.new_context() as fl_ctx:
                task_fetch_interval, _ = self.fetch_and_run_one_task(fl_ctx)
            time.sleep(task_fetch_interval)

    def _send_job_heartbeat(self):
        request = Shareable()
        last_heartbeat_sent_time = 0.0
        while not self.run_abort_signal.triggered:
            if time.time() - last_heartbeat_sent_time > self.job_heartbeat_interval:
                with self.engine.new_context() as fl_ctx:
                    self.engine.send_aux_request(
                        targets=[self.parent_target],
                        topic=ReservedTopic.JOB_HEART_BEAT,
                        request=request,
                        timeout=0,
                        fl_ctx=fl_ctx,
                        optional=True,
                    )
                last_heartbeat_sent_time = time.time()

            # sleep very short time so that we can check stop condition (e.g. abort signal)
            time.sleep(0.2)

    def fetch_and_run_one_task(self, fl_ctx) -> (float, bool):
        """Fetches and runs a task.

        Returns:
            A tuple of (task_fetch_interval, task_processed).
        """
        default_task_fetch_interval = self.default_task_fetch_interval
        self.log_debug(fl_ctx, "fetching task from server ...")
        task = self.engine.get_task_assignment(fl_ctx, self.get_task_timeout)

        if not task:
            self.log_debug(fl_ctx, "no task received - will try in {} secs".format(default_task_fetch_interval))
            return default_task_fetch_interval, False
        elif task.name == SpecialTaskName.END_RUN:
            self.log_info(fl_ctx, "server asked to end the run")
            self.run_abort_signal.trigger(True)
            return default_task_fetch_interval, False
        elif task.name == SpecialTaskName.TRY_AGAIN:
            task_data = task.data
            task_fetch_interval = default_task_fetch_interval
            if task_data and isinstance(task_data, Shareable):
                task_fetch_interval = task_data.get_header(TaskConstant.WAIT_TIME, task_fetch_interval)
            self.log_debug(fl_ctx, "server asked to try again - will try in {} secs".format(task_fetch_interval))
            return task_fetch_interval, False

        self.log_info(fl_ctx, f"got task assignment: name={task.name}, id={task.task_id}")
        task_data = task.data
        if not isinstance(task_data, Shareable):
            raise TypeError("task_data must be Shareable, but got {}".format(type(task_data)))
        task_fetch_interval = task_data.get_header(TaskConstant.WAIT_TIME, default_task_fetch_interval)

        task_reply = self._process_task(task, fl_ctx)
        # Callbacks may alter the result headers and context properties. Keep
        # the audit evidence captured before invoking them.
        audit_context = self._publication_audit_context(fl_ctx)

        self.log_debug(fl_ctx, "firing event EventType.BEFORE_SEND_TASK_RESULT")
        self.fire_event(EventType.BEFORE_SEND_TASK_RESULT, fl_ctx)

        token = _publication_audit_snapshot.set(audit_context)
        try:
            send_success = self._send_task_result(task_reply, task.task_id, fl_ctx)
        finally:
            _publication_audit_snapshot.reset(token)
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_SEND_SUCCESS, send_success, private=True, sticky=False)
        self.log_debug(fl_ctx, "firing event EventType.AFTER_SEND_TASK_RESULT")
        self.fire_event(EventType.AFTER_SEND_TASK_RESULT, fl_ctx)

        return task_fetch_interval, True

    def _send_task_result(self, result: Shareable, task_id: str, fl_ctx: FLContext):
        audit_context = _publication_audit_snapshot.get()
        if audit_context is _USE_STORED_AUDIT_CONTEXT:
            audit_context = self._publication_audit_context(fl_ctx)
        with use_context(audit_context):
            try:
                return self._send_task_result_impl(result, task_id, fl_ctx)
            except Exception:
                attempted = prepare(lambda: fl_ctx.get_prop(FLContextKey.TASK_RESULT_SUBMISSION_ATTEMPTED))
                stage = (
                    "after_submission"
                    if attempted is True
                    else "before_submission" if attempted is False else "submission_unknown"
                )
                record("task.publication.error", reason="publication_error", stage=stage)
                raise

    @staticmethod
    def _record_publication_aborted(fl_ctx):
        attempted = prepare(lambda: fl_ctx.get_prop(FLContextKey.TASK_RESULT_SUBMISSION_ATTEMPTED))
        reason = (
            "after_submission"
            if attempted is True
            else "before_submission" if attempted is False else "submission_unknown"
        )
        record("task.publication.aborted", reason=reason)

    def _send_task_result_impl(self, result: Shareable, task_id: str, fl_ctx: FLContext):
        # This fact spans retries: False proves the result never reached the
        # submission transport; send success alone cannot distinguish that from
        # an upload whose acknowledgement was lost before abort/task removal.
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_SUBMISSION_ATTEMPTED, False, private=True, sticky=False)
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, None, private=True, sticky=False)
        try_count = 1
        while True:
            self.log_debug(fl_ctx, f"try #{try_count}: sending task result to server")

            if self.run_abort_signal.triggered:
                self.log_info(fl_ctx, "job aborted: stopped trying to send result")
                self._record_publication_aborted(fl_ctx)
                return False

            try_count += 1
            rc = self._try_send_result_once(result, task_id, fl_ctx)

            if rc == _TASK_CHECK_RESULT_OK:
                receipt = prepare(lambda: fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT))
                if receipt == TaskResultReceipt.RECEIVED:
                    record("task.publication.received", reason="receipt_confirmed")
                else:
                    record("task.publication.acknowledged", reason="legacy_transport_acknowledgement")
                return True
            elif rc == _TASK_CHECK_RESULT_TASK_GONE:
                receipt = prepare(lambda: fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT))
                record(
                    "task.publication.closed",
                    reason="task_closed" if receipt == TaskResultReceipt.TASK_CLOSED else "task_unavailable",
                )
                return False
            elif rc == _TASK_CHECK_RESULT_ABORTED:
                self._record_publication_aborted(fl_ctx)
                return False
            else:
                # retry
                time.sleep(self.task_check_interval)

    def _try_send_result_once(self, result: Shareable, task_id: str, fl_ctx: FLContext):
        # wait until server is ready to receive
        msg_root_id = str(uuid.uuid4())
        result.set_header(ReservedHeaderKey.MSG_ROOT_ID, msg_root_id)

        while True:
            if self.run_abort_signal.triggered:
                return _TASK_CHECK_RESULT_ABORTED

            rc = self._check_task_once(task_id, fl_ctx)
            if rc == _TASK_CHECK_RESULT_OK:
                if fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED:
                    delete_msg_root(msg_root_id)
                    return _TASK_CHECK_RESULT_OK
                break
            elif rc == _TASK_CHECK_RESULT_TASK_GONE:
                return rc
            else:
                # try again
                time.sleep(self.task_check_interval)

        # Readiness checking may race an abort. Do not hand an already
        # cancelled publication to transport or mark it as an attempted send.
        if self.run_abort_signal.triggered:
            return _TASK_CHECK_RESULT_ABORTED

        # try to send the result
        self.log_info(fl_ctx, f"start to send task result to {self.parent_target}")
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_SUBMISSION_ATTEMPTED, True, private=True, sticky=False)
        reply_sent = self.engine.send_task_result(result, fl_ctx, timeout=self.submit_task_result_timeout)
        receipt = fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT)
        if receipt == TaskResultReceipt.TASK_CLOSED:
            delete_msg_root(msg_root_id)
            return _TASK_CHECK_RESULT_TASK_GONE
        if reply_sent and (receipt == TaskResultReceipt.RECEIVED or result.get_task_attempt_id() is None):
            self.log_info(fl_ctx, f"task result sent to {self.parent_target}")
            delete_msg_root(msg_root_id)
            return _TASK_CHECK_RESULT_OK
        else:
            self.log_error(fl_ctx, f"failed to send task result to {self.parent_target} - will try again")
            return _TASK_CHECK_RESULT_TRY_AGAIN

    def _check_task_once(self, task_id: str, fl_ctx: FLContext) -> int:
        """This method checks whether the server is still waiting for the specified task.
        The real reason for this method is to fight against unstable network connections.
        We try to make sure that when we send task result to the server, the connection is available.
        If the task check succeeds, then the network connection is likely to be available.
        Otherwise, we keep retrying until task check succeeds or the server tells us that the task is gone (timed out).
        Args:
            task_id:
            fl_ctx:
        Returns:
        """
        self.log_debug(fl_ctx, f"checking task with {self.parent_target} ...")
        task_check_req = Shareable()
        task_check_req.set_header(ReservedKey.TASK_ID, task_id)
        attempt_id = fl_ctx.get_prop(FLContextKey.TASK_ATTEMPT_ID)
        if attempt_id is not None:
            task_check_req.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, attempt_id)
            task_check_req.set_header(ReservedHeaderKey.TASK_NAME, fl_ctx.get_prop(FLContextKey.TASK_NAME))
            task_check_req.set_header(ReservedHeaderKey.WORKFLOW, fl_ctx.get_prop(FLContextKey.WORKFLOW))
        resp = self.engine.send_aux_request(
            targets=[self.parent_target],
            topic=ReservedTopic.TASK_CHECK,
            request=task_check_req,
            timeout=self.task_check_timeout,
            fl_ctx=fl_ctx,
            optional=True,
        )
        if resp and isinstance(resp, dict):
            reply = resp.get(self.parent_target)
            if not isinstance(reply, Shareable):
                self.log_error(
                    fl_ctx, f"bad task_check reply from {self.parent_target}: expect Shareable but got {type(reply)}"
                )
                return _TASK_CHECK_RESULT_TRY_AGAIN

            try:
                rc = reply.get_return_code()
            except ValueError:
                self.log_error(fl_ctx, "malformed task_check reply - will retry")
                return _TASK_CHECK_RESULT_TRY_AGAIN
            if attempt_id is not None and rc in (ReturnCode.OK, ReturnCode.TASK_UNKNOWN):
                receipt = reply.get_task_result_receipt(task_id, attempt_id, fl_ctx.get_prop(FLContextKey.WORKFLOW))
                if receipt is None:
                    return _TASK_CHECK_RESULT_TRY_AGAIN
                fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, receipt, private=True, sticky=False)
                if receipt == TaskResultReceipt.TASK_CLOSED:
                    return _TASK_CHECK_RESULT_TASK_GONE
                if rc != ReturnCode.OK:
                    return _TASK_CHECK_RESULT_TRY_AGAIN
            if rc == ReturnCode.OK:
                return _TASK_CHECK_RESULT_OK
            elif rc == ReturnCode.COMMUNICATION_ERROR:
                self.log_error(fl_ctx, f"failed task_check with {self.parent_target}: {rc}")
                return _TASK_CHECK_RESULT_TRY_AGAIN
            elif rc == ReturnCode.SERVER_NOT_READY:
                self.log_error(fl_ctx, f"{self.parent_target} rejected task_check: {rc}")
                return _TASK_CHECK_RESULT_TRY_AGAIN
            elif rc == ReturnCode.TASK_UNKNOWN:
                self.log_debug(fl_ctx, f"task no longer exists on {self.parent_target}: {rc}")
                return _TASK_CHECK_RESULT_TASK_GONE
            else:
                # this should never happen
                self.log_error(fl_ctx, f"programming error: received {rc} from {self.parent_target}")
                return _TASK_CHECK_RESULT_OK  # try to push the result regardless
        else:
            self.log_error(fl_ctx, f"bad task_check reply from {self.parent_target}: invalid resp {type(resp)}")
            return _TASK_CHECK_RESULT_TRY_AGAIN

    def run(self, app_root, args, on_ready=None):
        if self.init_run(app_root, args) is False:
            # The server job already ended; no application run or messaging was started.
            self.engine.shutdown_streamer()
            DownloadService.shutdown()
            return

        try:
            if on_ready and not self.run_abort_signal.triggered:
                try:
                    on_ready()
                except Exception as e:
                    with self.engine.new_context() as fl_ctx:
                        self.log_exception(
                            fl_ctx, f"could not notify CP of runner readiness: {secure_format_exception(e)}"
                        )
            self._try_run()
        except TaskExecutionInterrupted:
            # Unwind through normal cleanup, but skip the successful STOPPED
            # notification. The process monitor reports a recoverable nonzero exit.
            raise
        except Exception as e:
            with self.engine.new_context() as fl_ctx:
                self.log_exception(fl_ctx, f"processing error in RUN execution: {secure_format_exception(e)}")
        finally:
            self.end_run_events_sequence()
            ReliableMessage.shutdown()
            self.engine.shutdown_streamer()
            DownloadService.shutdown()

            with self.task_lock:
                self.running_tasks = {}

    def _determine_parent_target(self):
        target = determine_parent_name(self.client_config)
        if not target:
            target = FQCN.ROOT_SERVER
        return target

    def init_run(self, app_root, args):
        # Source-failure notices can arrive before this CJ performs its first lazy
        # download (notably when a Swarm aggregator uses an in-process or Attach
        # learner). Register the receiver route at the job lifecycle boundary so
        # DownloadService can retain an early tombstone for the later materializer.
        get_cell = getattr(self.engine, "get_cell", None)
        cell = get_cell() if callable(get_cell) else None
        if cell is not None:
            DownloadService.initialize(cell)

        # set up syncing for children
        self.engine.register_aux_message_handler(
            topic=ReservedTopic.SYNC_RUNNER, message_handle_func=self._handle_sync_runner
        )

        self.engine.register_aux_message_handler(
            topic=ReservedTopic.JOB_HEART_BEAT, message_handle_func=self._handle_job_heartbeat
        )

        self.engine.register_aux_message_handler(
            topic=ReservedTopic.TASK_CHECK, message_handle_func=self._handle_task_check
        )

        sync_timeout = self.get_positive_float_var(
            var_name=ConfigVarName.RUNNER_SYNC_TIMEOUT,
            default=2.0,
        )
        max_sync_timeout = self.get_positive_float_var(
            var_name=ConfigVarName.MAX_RUNNER_SYNC_TIMEOUT,
            default=60.0,
        )
        synced = False
        sync_start = time.time()
        with self.engine.new_context() as fl_ctx:
            target = self.parent_target
            while True:
                # sync with server runner before starting
                time.sleep(0.5)

                self.log_debug(fl_ctx, f"syncing to parent {target} ...")
                resp = self.engine.send_aux_request(
                    targets=[target],
                    topic=ReservedTopic.SYNC_RUNNER,
                    request=Shareable(),
                    timeout=sync_timeout,
                    fl_ctx=fl_ctx,
                    optional=True,
                    secure=False,
                )
                if time.time() - sync_start > max_sync_timeout:
                    break

                if not resp:
                    continue

                reply = resp.get(target)
                if not reply:
                    continue

                assert isinstance(reply, Shareable)
                rc = reply.get_return_code()
                if rc == ReturnCode.OK:
                    synced = True
                    break

            if not synced:
                # A replacement can arrive after the final result was accepted and
                # SJ exited. Confirm that with SP; an unreachable SJ alone is not proof.
                reply = None
                if cell is not None:
                    reply = cell.send_request(
                        target=FQCN.ROOT_SERVER,
                        channel=CellChannel.SERVER_PARENT_LISTENER,
                        topic=ServerCommandNames.GET_CLIENTS,
                        request=new_cell_message({CellMessageHeaderKeys.JOB_ID: self.job_id}, {}),
                        timeout=sync_timeout,
                        optional=True,
                    )
                if (
                    reply is not None
                    and reply.get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.OK
                    and isinstance(reply.payload, dict)
                    and reply.payload.get(ServerCommandKey.JOB_ID) == self.job_id
                    and reply.payload.get(ServerCommandKey.CLIENTS, {}) is None
                ):
                    self.log_info(fl_ctx, "server job has ended; finishing this client runner")
                    self.run_abort_signal.trigger(True)
                    return False
                raise RuntimeError(f"cannot sync with {target} Runner after {max_sync_timeout} seconds")

            self.log_info(fl_ctx, f"synced to parent {target} in {time.time() - sync_start} seconds")
            ReliableMessage.enable(fl_ctx)
            self.fire_event(EventType.ABOUT_TO_START_RUN, fl_ctx)
            fl_ctx.set_prop(FLContextKey.APP_ROOT, app_root, sticky=True)
            fl_ctx.set_prop(FLContextKey.ARGS, args, sticky=True)
            fl_ctx.set_prop(ReservedKey.RUN_ABORT_SIGNAL, self.run_abort_signal, private=True, sticky=True)
            self.log_debug(fl_ctx, "firing event EventType.START_RUN")
            self.fire_event(EventType.START_RUN, fl_ctx)
            self.log_info(fl_ctx, "client runner started")

    def _handle_sync_runner(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        # simply ack
        return make_reply(ReturnCode.OK)

    def _handle_task_check(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        task_id = request.get_header(ReservedHeaderKey.TASK_ID)
        if not task_id:
            self.log_error(fl_ctx, f"missing {ReservedHeaderKey.TASK_ID} in task_check request")
            return make_reply(ReturnCode.BAD_REQUEST_DATA)

        self.log_debug(fl_ctx, f"received task_check on task {task_id}")
        try:
            attempt_id = request.get_task_attempt_id()
        except ValueError:
            return make_reply(ReturnCode.BAD_REQUEST_DATA)
        with self.task_lock:
            if attempt_id is not None:
                receipt = self._child_result_receipt(request, fl_ctx)
                reply = make_reply(
                    ReturnCode.TASK_UNKNOWN if receipt == TaskResultReceipt.TASK_CLOSED else ReturnCode.OK
                )
                reply.set_header(ReservedHeaderKey.TASK_ID, task_id)
                reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, attempt_id)
                reply.set_header(ReservedHeaderKey.WORKFLOW, request.get_header(ReservedHeaderKey.WORKFLOW))
                reply.set_header(ReservedHeaderKey.TASK_RESULT_RECEIPT, receipt)
                return reply
            if task_id not in self.running_tasks:
                self.log_debug(fl_ctx, f"task {task_id} is not found")
                return make_reply(ReturnCode.TASK_UNKNOWN)
            else:
                return make_reply(ReturnCode.OK)

    def _child_result_receipt(self, request: Shareable, fl_ctx: FLContext) -> str:
        """Resolve child assignment authority while holding task_lock."""
        task_id = request.get_header(ReservedHeaderKey.TASK_ID)
        task = self.running_tasks.get(task_id)
        peer_ctx = fl_ctx.get_peer_context()
        if (
            task is None
            or self.run_abort_signal.triggered
            or not isinstance(peer_ctx, FLContext)
            or peer_ctx.get_job_id() != self.job_id
            or peer_ctx.get_identity_name() not in task.child_result_receipts
        ):
            return TaskResultReceipt.TASK_CLOSED
        try:
            if request.get_task_attempt_id() != task.attempt_id:
                return TaskResultReceipt.TASK_CLOSED
            for key, expected in (
                (ReservedHeaderKey.TASK_ID, task.task_id),
                (ReservedHeaderKey.TASK_NAME, task.name),
                (ReservedHeaderKey.WORKFLOW, task.workflow_id),
            ):
                header = request.get_header(key)
                cookie = request.get_cookie(key)
                if (cookie if cookie is not None else header) != expected:
                    return TaskResultReceipt.TASK_CLOSED
                if header is not None and header != expected:
                    return TaskResultReceipt.TASK_CLOSED
        except ValueError:
            return TaskResultReceipt.TASK_CLOSED
        return (
            TaskResultReceipt.RECEIVED
            if task.child_result_receipts[peer_ctx.get_identity_name()]
            else TaskResultReceipt.RETRY
        )

    def claim_child_result(self, result: Shareable, fl_ctx: FLContext):
        """Claim full child receipt before events; return (process, receipt)."""
        with self.task_lock:
            try:
                attempt_id = result.get_task_attempt_id()
                task = self.running_tasks.get(result.get_header(ReservedHeaderKey.TASK_ID))
            except ValueError:
                return False, TaskResultReceipt.TASK_CLOSED
            if attempt_id is None and (task is None or task.attempt_id is None):
                # Unfenced custom/older authorities retain their event path.
                return True, None
            receipt = self._child_result_receipt(result, fl_ctx)
            if receipt != TaskResultReceipt.RETRY:
                return False, receipt
            if contains_lazy_download_ref(result):
                return False, TaskResultReceipt.RETRY
            task.child_result_receipts[fl_ctx.get_peer_context().get_identity_name()] = True
            return True, TaskResultReceipt.RECEIVED

    def _handle_job_heartbeat(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        self.log_debug(fl_ctx, "received client job_heartbeat")
        return make_reply(ReturnCode.OK)

    def end_run_events_sequence(self) -> bool:
        """Run shutdown events and report whether their handlers succeeded.

        Handlers must wait for delegated finalization and report errors through
        their supplied FLContext or by raising before returning.
        """
        # Attribute panics by dispatch thread or the context supplied to shutdown handlers.
        self._end_run_state.panicked = False
        with self.engine.new_context() as fl_ctx:
            fl_ctx.set_prop(_END_RUN_PANIC, False, private=True, sticky=False)
            self.log_info(fl_ctx, "started end-run events sequence")

            with self.task_lock:
                num_running_tasks = len(self.running_tasks)
            if num_running_tasks > 0 or self._run_abort_requested:
                fl_ctx.set_prop(
                    FLContextKey.RUN_ABORT_REQUESTED,
                    self._run_abort_requested,
                    private=True,
                    sticky=False,
                )
                self.fire_event(EventType.ABORT_TASK, fl_ctx)
                self.log_info(fl_ctx, "fired ABORT_TASK event to abort all running tasks")

            self.fire_event(EventType.ABOUT_TO_END_RUN, fl_ctx)
            self.log_info(fl_ctx, "ABOUT_TO_END_RUN fired")

            # Readiness retries clear per-event exceptions; retain earlier shutdown failures.
            handler_errors = bool(fl_ctx.get_prop(FLContextKey.EXCEPTIONS))
            self.check_end_run_readiness(fl_ctx)
            # A readiness timeout is advisory. Its control signal is not an END_RUN handler failure.
            readiness_errors = fl_ctx.get_prop(FLContextKey.EXCEPTIONS)
            if isinstance(readiness_errors, dict):
                fl_ctx.set_prop(
                    FLContextKey.EXCEPTIONS,
                    {
                        name: error
                        for name, error in readiness_errors.items()
                        if not isinstance(error, NotReadyToEndRun)
                    },
                    private=True,
                    sticky=False,
                )

            # now ready to end run
            self.fire_event(EventType.END_RUN, fl_ctx)
            self.log_info(fl_ctx, "END_RUN fired")
            return (
                not handler_errors
                and not fl_ctx.get_prop(FLContextKey.EXCEPTIONS)
                and not self._end_run_state.panicked
                and not fl_ctx.get_prop(_END_RUN_PANIC)
            )

    def abort(self, msg: str = ""):
        """To Abort the current run.

        Returns: N/A

        """
        # This is called when:
        # 1. abort_job command is issued by the user
        # 2. when the job is ended by the server when error conditions occur
        # 3. when the job is ended normally at the end of the workflow
        if not msg:
            msg = "Client is stopping ..."
        self._run_abort_requested = True
        with self.engine.new_context() as fl_ctx:
            self.log_info(fl_ctx, msg)
        self.run_abort_signal.trigger(True)

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == InfoCollector.EVENT_TYPE_GET_STATS:
            collector = fl_ctx.get_prop(InfoCollector.CTX_KEY_STATS_COLLECTOR)
            if collector:
                if not isinstance(collector, GroupInfoCollector):
                    raise TypeError("collector must be GroupInfoCollector, but got {}".format(type(collector)))
                with self.task_lock:
                    current_tasks = []
                    for _, task in self.running_tasks.items():
                        current_tasks.append(task.name)

                collector.set_info(
                    group_name="ClientRunner",
                    info={"job_id": self.job_id, "current_tasks": current_tasks},
                )
        elif event_type == EventType.FATAL_SYSTEM_ERROR:
            # Tasks, background monitors, and shutdown handlers can call system_panic().
            reason = fl_ctx.get_prop(key=FLContextKey.EVENT_DATA, default="")
            self.log_error(fl_ctx, "Stopped ClientRunner due to FATAL_SYSTEM_ERROR: {}".format(reason))
            fl_ctx.set_prop(key=FLContextKey.FATAL_SYSTEM_ERROR, value=True, private=True, sticky=True)
            self._run_abort_requested = True
            self.run_abort_signal.trigger(True)
            self._end_run_state.panicked = True
            fl_ctx.set_prop(_END_RUN_PANIC, True, private=True, sticky=False)

    def _handle_end_run(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        # This happens when the controller on server asks the client to end the job.
        # Usually at the end of the workflow.
        self.log_info(fl_ctx, "received request from Server to end current RUN")
        self.run_abort_signal.trigger(True)
        return make_reply(ReturnCode.OK)

    def _handle_do_task(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        self.log_info(fl_ctx, f"received aux request to do task '{topic}'")
        task_name = request.get_header(ReservedHeaderKey.TASK_NAME)
        task_id = request.get_header(ReservedHeaderKey.TASK_ID)
        task = TaskAssignment(name=task_name, task_id=task_id, data=request)
        token = _auxiliary_task.set(True)
        try:
            return self._process_task(task, fl_ctx)
        finally:
            _auxiliary_task.reset(token)
