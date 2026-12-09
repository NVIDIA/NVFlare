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

import threading
import time
from dataclasses import replace

from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import FilterKey, FLContextKey, ReservedKey, ReservedTopic, ReturnCode, TaskResultReceipt
from nvflare.apis.fl_context import FLContext
from nvflare.apis.server_engine_spec import ServerEngineSpec
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_reply
from nvflare.apis.signal import Signal
from nvflare.apis.utils.fl_context_utils import add_job_audit_event
from nvflare.apis.utils.reliable_message import ReliableMessage
from nvflare.apis.utils.task_utils import apply_filters
from nvflare.fuel.f3.streaming.download_service import DownloadService
from nvflare.fuel.sec import evaluation_audit, task_audit
from nvflare.fuel.utils.fobs.decomposers.via_downloader import contains_lazy_download_ref
from nvflare.fuel.utils.job_utils import build_client_hierarchy
from nvflare.private.defs import SpecialTaskName, TaskConstant
from nvflare.private.fed.tbi import TBI
from nvflare.private.privacy_manager import Scope
from nvflare.security.logging import secure_format_exception
from nvflare.widgets.info_collector import GroupInfoCollector, InfoCollector


class ServerRunnerConfig(object):
    def __init__(
        self,
        heartbeat_timeout: int,
        task_request_interval: float,
        workflows: [],
        task_data_filters: dict,
        task_result_filters: dict,
        handlers=None,
        components=None,
    ):
        """Configuration for ServerRunner.

        Args:
            heartbeat_timeout (int): Client heartbeat timeout in seconds
            task_request_interval (float): Task request interval in seconds
            workflows (list): A list of workflow
            task_data_filters (dict):  A dict of  {task_name: list of filters apply to data (pre-process)}
            task_result_filters (dict): A dict of {task_name: list of filters apply to result (post-process)}
            handlers (list, optional):  A list of event handlers
            components (dict, optional):  A dict of extra python objects {id: object}
        """
        self.heartbeat_timeout = heartbeat_timeout
        self.task_request_interval = task_request_interval
        self.workflows = workflows
        self.task_data_filters = task_data_filters
        self.task_result_filters = task_result_filters
        self.handlers = handlers
        self.components = components

    def add_component(self, comp_id: str, component: object):
        if not isinstance(comp_id, str):
            raise TypeError(f"component id must be str but got {type(comp_id)}")

        if comp_id in self.components:
            raise ValueError(f"duplicate component id {comp_id}")

        self.components[comp_id] = component
        if isinstance(component, FLComponent):
            self.handlers.append(component)


class ServerRunner(TBI):

    ABORT_RETURN_CODES = [
        ReturnCode.RUN_MISMATCH,
        ReturnCode.TASK_UNKNOWN,
        ReturnCode.UNSAFE_JOB,
    ]

    def __init__(self, config: ServerRunnerConfig, job_id: str, engine: ServerEngineSpec):
        """Server runner class.

        Args:
            config (ServerRunnerConfig): configuration of server runner
            job_id (str): The number to distinguish each experiment
            engine (ServerEngineSpec): server engine
        """
        TBI.__init__(self)
        self.job_id = job_id
        self.config = config
        self.engine = engine
        self.abort_signal = Signal()
        # Result receipt and workflow teardown share this gate. It is
        # reentrant because process_submission delegates to existing workflow
        # processing that already takes the same lock.
        self.wf_lock = threading.RLock()
        self.current_wf = None
        self.current_wf_index = 0
        self.status = "init"
        self.turn_to_cold = False
        # track tasks currently being processed (during filtering) to prevent duplicate assignments
        self._processing_tasks = {}  # client_name => task_id
        self._processing_tasks_lock = threading.Lock()  # protect _processing_tasks from race conditions
        self._register_aux_message_handler(engine)

    def _register_aux_message_handler(self, engine):
        engine.register_aux_message_handler(
            topic=ReservedTopic.SYNC_RUNNER, message_handle_func=self._handle_sync_runner
        )

        engine.register_aux_message_handler(
            topic=ReservedTopic.JOB_HEART_BEAT, message_handle_func=self._handle_job_heartbeat
        )

        engine.register_aux_message_handler(topic=ReservedTopic.TASK_CHECK, message_handle_func=self._handle_task_check)

    def _handle_sync_runner(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        # simply ack
        self._report_client_active("syncRunner", fl_ctx)
        return make_reply(ReturnCode.OK)

    def _audit_context(self, fl_ctx=None, **overrides):
        return task_audit.prepare(
            lambda: task_audit.build_context(fl_ctx, job_id=self.job_id, **overrides),
            default=task_audit.TaskAuditContext(),
        )

    def _execute_run(self):
        while self.current_wf_index < len(self.config.workflows):
            wf = self.config.workflows[self.current_wf_index]
            audit_context = task_audit.prepare(lambda: self._audit_context(workflow_id=wf.id))
            stage = "initialize"
            try:
                with self.engine.new_context() as fl_ctx:
                    audit_context = self._audit_context(fl_ctx, workflow_id=wf.id)
                    self.log_info(fl_ctx, "starting workflow {} ({}) ...".format(wf.id, type(wf.controller)))

                    fl_ctx.set_prop(FLContextKey.WORKFLOW, wf.id, sticky=True)

                    wf.controller.communicator.initialize_run(fl_ctx)
                    wf.controller.initialize(fl_ctx)

                    self.log_info(fl_ctx, "Workflow {} ({}) started".format(wf.id, type(wf.controller)))
                    self.log_debug(fl_ctx, "firing event EventType.START_WORKFLOW")
                    self.fire_event(EventType.START_WORKFLOW, fl_ctx)

                    # use the wf_lock to ensure state integrity between workflow change and message processing
                    with self.wf_lock:
                        # we only set self.current_wf to open for business after successful initialize_run!
                        self.current_wf = wf
                    initialized_id = task_audit.record("workflow.execution.initialized", context=audit_context)
                    if audit_context is not None and initialized_id:
                        audit_context = task_audit.prepare(
                            lambda: replace(audit_context, reference=initialized_id), default=audit_context
                        )

                stage = "control"
                with self.engine.new_context() as fl_ctx:
                    with task_audit.use_context(audit_context), evaluation_audit.use_context("output", audit_context):
                        wf.controller.control_flow(self.abort_signal, fl_ctx)
                    task_audit.record("workflow.control.returned", context=audit_context)
                    if self.abort_signal.triggered:
                        task_audit.record(
                            "workflow.control.abort_observed", context=audit_context, reason="abort_signal"
                        )
                    stage = "after_control"
            except Exception as e:
                task_audit.record(
                    "workflow.execution.error", context=audit_context, reason="processing_error", stage=stage
                )
                with self.engine.new_context() as fl_ctx:
                    self.log_exception(fl_ctx, "Exception in workflow {}: {}".format(wf.id, secure_format_exception(e)))
                self.system_panic("Exception in workflow {}: {}".format(wf.id, secure_format_exception(e)), fl_ctx)
            finally:
                with self.engine.new_context() as fl_ctx:
                    # do not execute finalize_run() until the wf_lock is acquired
                    with self.wf_lock:
                        # unset current_wf to prevent message processing
                        # then we can release the lock - no need to delay message processing
                        # during finalization!
                        # Note: WF finalization may take time since it needs to wait for
                        # the job monitor to join.
                        self.current_wf = None

                    self.log_info(fl_ctx, f"Workflow: {wf.id} finalizing ...")
                    finalize_stage = "stop_controller"
                    try:
                        wf.controller.stop_controller(fl_ctx)
                        finalize_stage = "finalize_run"
                        wf.controller.communicator.finalize_run(fl_ctx)
                        task_audit.record("workflow.finalization.returned", context=audit_context)
                    except Exception as e:
                        task_audit.record(
                            "workflow.finalization.error",
                            context=audit_context,
                            reason="processing_error",
                            stage=finalize_stage,
                        )
                        self.log_exception(
                            fl_ctx, "Error finalizing workflow {}: {}".format(wf.id, secure_format_exception(e))
                        )

                    self.log_debug(fl_ctx, "firing event EventType.END_WORKFLOW")
                    self.fire_event(EventType.END_WORKFLOW, fl_ctx)

                # Stopped the server runner from the current responder, not continue the following responders.
            if self.abort_signal.triggered:
                break
            self.current_wf_index += 1

    def run(self):
        with self.engine.new_context() as fl_ctx:
            ReliableMessage.enable(fl_ctx)
            self.log_info(fl_ctx, "Server runner starting ...")
            self.log_debug(fl_ctx, "firing event EventType.START_RUN")
            fl_ctx.set_prop(ReservedKey.RUN_ABORT_SIGNAL, self.abort_signal, private=True, sticky=True)
            self.fire_event(EventType.START_RUN, fl_ctx)
            failed_handlers = fl_ctx.get_prop(FLContextKey.EXCEPTIONS)
            if failed_handlers:
                self.system_panic(f"START_RUN failed in: {', '.join(sorted(failed_handlers))}", fl_ctx)
            self.engine.persist_components(fl_ctx, completed=False)

            # get children clients
            client_dict = self.engine.get_participating_clients()
            assert isinstance(client_dict, dict)
            forest = build_client_hierarchy(list(client_dict.values()))
            fl_ctx.set_prop(FLContextKey.CLIENT_HIERARCHY, forest, private=True, sticky=True)

        self.status = "started"
        try:
            if not self.abort_signal.triggered:
                self._execute_run()
        except Exception as e:
            with self.engine.new_context() as fl_ctx:
                self.log_exception(fl_ctx, f"Error executing RUN: {secure_format_exception(e)}")
                fl_ctx.set_prop(key=FLContextKey.FATAL_SYSTEM_ERROR, value=True, private=True, sticky=True)
        finally:
            # Close result submissions atomically with workflow teardown.
            with self.wf_lock:
                self.status = "done"
                with self.engine.new_context() as fl_ctx:
                    self.fire_event(EventType.ABOUT_TO_END_RUN, fl_ctx)
                    self.log_info(fl_ctx, "ABOUT_TO_END_RUN fired")

                    if not self.turn_to_cold:
                        # ask all clients to end run!
                        self.engine.send_aux_request(
                            targets=None,
                            topic=ReservedTopic.END_RUN,
                            request=Shareable(),
                            timeout=0.0,
                            fl_ctx=fl_ctx,
                            optional=True,
                            secure=False,
                        )

                        self.engine.persist_components(fl_ctx, completed=True)

                    self.check_end_run_readiness(fl_ctx)

                    # Now ready to end the run!
                    self.fire_event(EventType.END_RUN, fl_ctx)
                    self.log_info(fl_ctx, "END_RUN fired")

            ReliableMessage.shutdown()
            self.engine.shutdown_streamer()
            DownloadService.shutdown()
            self.log_info(fl_ctx, "Server runner finished.")

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == InfoCollector.EVENT_TYPE_GET_STATS:
            collector = fl_ctx.get_prop(InfoCollector.CTX_KEY_STATS_COLLECTOR)
            if collector:
                if not isinstance(collector, GroupInfoCollector):
                    raise TypeError("collector must be GroupInfoCollect but got {}".format(type(collector)))

                with self.wf_lock:
                    if self.current_wf:
                        collector.set_info(
                            group_name="ServerRunner",
                            info={"job_id": self.job_id, "status": self.status, "workflow": self.current_wf.id},
                        )
        elif event_type == EventType.FATAL_SYSTEM_ERROR:
            fl_ctx.set_prop(key=FLContextKey.FATAL_SYSTEM_ERROR, value=True, private=True, sticky=True)
            reason = fl_ctx.get_prop(key=FLContextKey.EVENT_DATA, default="")
            self.log_error(fl_ctx, "Aborting current RUN due to FATAL_SYSTEM_ERROR received: {}".format(reason))
            self.abort(fl_ctx)

    def _task_try_again(self) -> (str, str, Shareable):
        task_data = Shareable()
        task_data.set_header(TaskConstant.WAIT_TIME, self.config.task_request_interval)
        return SpecialTaskName.TRY_AGAIN, "", task_data

    @task_audit.collect_events
    def process_task_request(self, client: Client, fl_ctx: FLContext) -> (str, str, Shareable):
        """Process a task request and flush observations after its locks exit."""
        with task_audit.use_context(self._audit_context(fl_ctx)):
            return self._process_task_request(client, fl_ctx)

    def _process_task_request(self, client: Client, fl_ctx: FLContext) -> (str, str, Shareable):
        """Process task request from a client.

        NOTE: the Engine will create a new fl_ctx and call this method:

            with engine.new_context() as fl_ctx:
                name, id, data = runner.process_task_request(client, fl_ctx)
                ...

        Args:
            client (Client): client object
            fl_ctx (FLContext): FL context

        Returns:
            A tuple of (task name, task id, and task data)
        """
        engine = fl_ctx.get_engine()
        if not isinstance(engine, ServerEngineSpec):
            raise TypeError("engine must be ServerEngineSpec but got {}".format(type(engine)))

        self.log_debug(fl_ctx, "process task request from client")

        if self.status == "init":
            self.log_debug(fl_ctx, "server runner still initializing - asked client to try again later")
            return self._task_try_again()

        if self.status == "done":
            self.log_info(fl_ctx, "server runner is finalizing - asked client to end the run")
            return SpecialTaskName.END_RUN, "", None

        peer_ctx = fl_ctx.get_peer_context()
        if not isinstance(peer_ctx, FLContext):
            task_audit.record("task.assignment.rejected", reason="missing_peer_context")
            self.log_debug(fl_ctx, "invalid task request: no peer context - asked client to try again later")
            return self._task_try_again()

        self._report_client_active("getTask", fl_ctx)

        peer_job_id = peer_ctx.get_job_id()
        if not peer_job_id or peer_job_id != self.job_id:
            # the client is in a different RUN
            task_audit.record("task.assignment.rejected", reason="job_mismatch")
            self.log_info(fl_ctx, "invalid task request: not the same job_id - asked client to end the run")
            return SpecialTaskName.END_RUN, "", None

        # Check if this client already has a task being processed (during filtering)
        # Use lock to prevent race conditions between check and assignment
        with self._processing_tasks_lock:
            if client.name in self._processing_tasks:
                self.log_debug(
                    fl_ctx,
                    f"client {client.name} already has task {self._processing_tasks[client.name]} being processed - asked to try again later",
                )
                return self._task_try_again()

        try:
            task_name, task_id, task_data = self._try_to_get_task(
                # client, fl_ctx, self.config.task_request_timeout, self.config.task_retry_interval
                client,
                fl_ctx,
            )
            if not task_name or task_name == SpecialTaskName.TRY_AGAIN:
                return self._task_try_again()

            # Preserve the issuing workflow if filters replace the payload or cookie jar.
            workflow_id = task_data.get_cookie(ReservedHeaderKey.WORKFLOW)
            # Snapshot locally issued assignment identity before a filter can
            # replace its payload or context properties.
            assignment_context = task_audit.prepare(
                lambda: self._audit_context(
                    fl_ctx,
                    task_name=task_name,
                    task_id=task_id,
                    workflow_id=workflow_id or "",
                    attempt_id=task_data.get_task_attempt_id() or "",
                    site=client.name,
                ),
                default=task_audit.current_context(),
            )
            task_audit.set_context(assignment_context)

            # Mark this task as being processed to prevent duplicate assignments
            with self._processing_tasks_lock:
                self._processing_tasks[client.name] = task_id

            # filter task data
            self.log_debug(fl_ctx, "firing event EventType.BEFORE_TASK_DATA_FILTER")
            self.fire_event(EventType.BEFORE_TASK_DATA_FILTER, fl_ctx)

            try:
                filter_name = Scope.TASK_DATA_FILTERS_NAME
                task_data = apply_filters(
                    filter_name,
                    task_data,
                    fl_ctx,
                    self.config.task_data_filters,
                    task_name,
                    FilterKey.OUT,
                    abort_signal=self.abort_signal,
                )
            except Exception as e:
                task_audit.record("task.assignment.error", reason="data_filter_error")
                self.log_exception(
                    fl_ctx,
                    "processing error in task data filter {}; "
                    "asked client to try again later".format(secure_format_exception(e)),
                )
                with self.wf_lock:
                    if self.current_wf:
                        self.current_wf.controller.communicator.handle_exception(task_id, fl_ctx)
                # Remove task from processing tracker since filtering failed
                with self._processing_tasks_lock:
                    self._processing_tasks.pop(client.name, None)
                return self._task_try_again()

            self.log_debug(fl_ctx, "firing event EventType.AFTER_TASK_DATA_FILTER")
            fl_ctx.set_prop(FLContextKey.TASK_DATA, value=task_data, private=True, sticky=False)
            self.fire_event(EventType.AFTER_TASK_DATA_FILTER, fl_ctx)
            self.log_info(fl_ctx, f"sent task assignment to client. client_name:{client.name} task_id:{task_id}")

            audit_event_id = add_job_audit_event(fl_ctx=fl_ctx, msg=f'sent task to client "{client.name}"')
            task_data.set_header(ReservedHeaderKey.AUDIT_EVENT_ID, audit_event_id)
            task_data.set_header(TaskConstant.WAIT_TIME, self.config.task_request_interval)

            # Remove task from processing tracker since it's successfully sent
            with self._processing_tasks_lock:
                self._processing_tasks.pop(client.name, None)

            task_data.add_cookie(ReservedHeaderKey.WORKFLOW, workflow_id)
            prepared_context = task_audit.prepare(
                lambda: task_audit.build_context(
                    job_id=assignment_context.job_id,
                    scope_name=assignment_context.scope_name,
                    task_name=assignment_context.task_name,
                    task_id=assignment_context.task_id,
                    workflow_id=assignment_context.workflow_id,
                    attempt_id=assignment_context.attempt_id,
                    site=assignment_context.site,
                    reference=audit_event_id,
                ),
                default=assignment_context,
            )
            task_audit.record("task.assignment.prepared", context=prepared_context)
            return task_name, task_id, task_data
        except Exception as e:
            task_audit.record("task.assignment.error", reason="preparation_error")
            self.log_exception(
                fl_ctx,
                f"Error processing client task request: {secure_format_exception(e)}; asked client to try again later",
            )
            # Remove task from processing tracker since an exception occurred
            with self._processing_tasks_lock:
                self._processing_tasks.pop(client.name, None)
            return self._task_try_again()

    def _try_to_get_task(self, client, fl_ctx, timeout=None, retry_interval=0.005):
        start = time.time()
        while True:
            with self.wf_lock:
                if self.current_wf is None:
                    self.log_debug(fl_ctx, "no current workflow - asked client to try again later")
                    return "", "", None

                self.log_debug(fl_ctx, "firing event EventType.BEFORE_PROCESS_TASK_REQUEST")
                self.fire_event(EventType.BEFORE_PROCESS_TASK_REQUEST, fl_ctx)
                task_name, task_id, task_data = self.current_wf.controller.communicator.process_task_request(
                    client, fl_ctx
                )
                self.log_debug(fl_ctx, "firing event EventType.AFTER_PROCESS_TASK_REQUEST")
                self.fire_event(EventType.AFTER_PROCESS_TASK_REQUEST, fl_ctx)

                if task_name and task_name != SpecialTaskName.TRY_AGAIN:
                    if task_data:
                        if not isinstance(task_data, Shareable):
                            self.log_error(
                                fl_ctx,
                                "bad task data generated by workflow {}: must be Shareable but got {}".format(
                                    self.current_wf.id, type(task_data)
                                ),
                            )
                            return "", "", None
                    else:
                        task_data = Shareable()

                    task_data.set_header(ReservedHeaderKey.TASK_ID, task_id)
                    task_data.set_header(ReservedHeaderKey.TASK_NAME, task_name)
                    task_data.add_cookie(ReservedHeaderKey.WORKFLOW, self.current_wf.id)

                    fl_ctx.set_prop(FLContextKey.TASK_NAME, value=task_name, private=True, sticky=False)
                    fl_ctx.set_prop(FLContextKey.TASK_ID, value=task_id, private=True, sticky=False)
                    # Workflow startup normally supplies this as a sticky property.
                    if fl_ctx.get_prop(FLContextKey.WORKFLOW) is None:
                        fl_ctx.set_prop(FLContextKey.WORKFLOW, value=self.current_wf.id, private=True, sticky=False)
                    fl_ctx.set_prop(
                        FLContextKey.TASK_ATTEMPT_ID, value=task_data.get_task_attempt_id(), private=True, sticky=False
                    )
                    fl_ctx.set_prop(FLContextKey.TASK_DATA, value=task_data, private=True, sticky=False)

                    self.log_info(fl_ctx, f"assigned task to client {client.name}: name={task_name}, id={task_id}")

                    return task_name, task_id, task_data

            if timeout is None or time.time() - start > timeout:
                break

            time.sleep(retry_interval)

        # ask client to retry
        return "", "", None

    def handle_dead_job(self, client_name: str, fl_ctx: FLContext, confirmed: bool = False):
        with self.wf_lock:
            try:
                if self.current_wf is None:
                    return

                if self.current_wf.controller:
                    self.current_wf.controller.communicator.process_dead_client_report(client_name, fl_ctx, confirmed)

            except Exception as e:
                self.log_exception(
                    fl_ctx, f"Error processing dead job by workflow {self.current_wf.id}: {secure_format_exception(e)}"
                )

    @task_audit.collect_events
    def process_submission(self, client: Client, task_name: str, task_id: str, result: Shareable, fl_ctx: FLContext):
        """Confirm complete result receipt independently of application processing."""
        # The collector encloses the gate: no new record or diagnostic holds it.
        with task_audit.use_context(self._audit_context(fl_ctx)):
            return self._process_submission_request(client, task_name, task_id, result, fl_ctx)

    def _process_submission_request(self, client, task_name, task_id, result, fl_ctx):
        with self.wf_lock:
            fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.TASK_CLOSED, private=True, sticky=False)
            if self.status != "started" or self.current_wf is None:
                task_audit.record("task.result.rejected", reason="workflow_closed")
                self.log_info(fl_ctx, f"result submission dropped: runner={self.status}, workflow={self.current_wf}")
                return
            try:
                return self._process_submission(client, task_name, task_id, result, fl_ctx)
            except Exception:
                # Preserve existing propagation, including activity bookkeeping,
                # legacy audit calls and submission cleanup outside the inner catch.
                task_audit.record("task.result.handling_error", reason="processing_error", stage="admission_or_cleanup")
                raise

    def _process_submission(self, client: Client, task_name: str, task_id: str, result: Shareable, fl_ctx: FLContext):
        self.log_info(fl_ctx, f"got result from client {client.name} for task: name={task_name}, id={task_id}")
        self._report_client_active("submitTaskResult", fl_ctx)

        if not isinstance(result, Shareable):
            task_audit.record("task.result.rejected", reason="invalid_result_type")
            self.log_error(fl_ctx, "invalid result submission: must be Shareable but got {}".format(type(result)))
            return

        fl_ctx.set_prop(FLContextKey.TASK_NAME, value=task_name, private=True, sticky=False)
        fl_ctx.set_prop(FLContextKey.TASK_RESULT, value=result, private=True, sticky=False)
        fl_ctx.set_prop(FLContextKey.TASK_ID, value=task_id, private=True, sticky=False)

        client_audit_event_id = result.get_header(ReservedHeaderKey.AUDIT_EVENT_ID, "")
        local_receipt_id = add_job_audit_event(
            fl_ctx=fl_ctx, ref=client_audit_event_id, msg=f"received result from client '{client.name}'"
        )

        peer_ctx = fl_ctx.get_peer_context()
        if not isinstance(peer_ctx, FLContext):
            task_audit.record("task.result.rejected", reason="missing_peer_context")
            self.log_info(fl_ctx, "invalid result submission: no peer context - dropped")
            return

        peer_job_id = peer_ctx.get_job_id()
        if not peer_job_id or peer_job_id != self.job_id:
            # the client is on a different RUN
            task_audit.record("task.result.rejected", reason="job_mismatch")
            self.log_info(fl_ctx, "invalid result submission: not the same job id - dropped")
            return
        if peer_ctx.get_identity_name() != client.name:
            task_audit.record("task.result.rejected", reason="peer_identity_mismatch")
            self.log_warning(fl_ctx, "invalid result submission: client and peer identity differ - dropped")
            return

        try:
            attempt_id = result.get_task_attempt_id()
        except ValueError as e:
            task_audit.record("task.result.rejected", reason="invalid_attempt")
            self.log_warning(fl_ctx, f"invalid result submission: {e} - dropped")
            return
        fl_ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, value=attempt_id, private=True, sticky=False)
        wf_id = result.get_cookie(ReservedHeaderKey.WORKFLOW, None)
        if (attempt_id is not None or wf_id is not None) and wf_id != self.current_wf.id:
            task_audit.record("task.result.rejected", reason="workflow_mismatch")
            self.log_info(fl_ctx, f"result workflow {wf_id} does not match {self.current_wf.id} - dropped")
            return
        workflow = self.current_wf
        communicator = workflow.controller.communicator
        if not communicator.check_submission(client, task_name, task_id, result, fl_ctx):
            return

        # A matched assignment can link to the receipt written here. The peer
        # header is kept in the legacy record, but is not trusted by new records.
        def link_local_receipt():
            approved = task_audit.current_context()
            if (
                approved
                and approved.task_id
                and approved.task_name
                and approved.task_id == task_id
                and approved.task_name == task_name
                and approved.site == client.name
                and isinstance(local_receipt_id, str)
                and local_receipt_id
            ):
                task_audit.set_context(replace(approved, reference=local_receipt_id))

        task_audit.prepare(link_local_receipt)
        # FOBS normally resolves streamed references before dispatch. Never
        # acknowledge a forwarding envelope while the client still owns its bytes.
        if contains_lazy_download_ref(result):
            task_audit.record("task.result.retry_required", reason="lazy_payload")
            fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RETRY, private=True, sticky=False)
            self.log_warning(fl_ctx, "result payload is not fully downloaded - retry required")
            return
        if not communicator.claim_submission(client, task_name, task_id, result, fl_ctx):
            return
        approved_result_context = task_audit.current_context()

        rc = result.get_return_code(default=ReturnCode.OK)
        if rc in self.ABORT_RETURN_CODES:
            task_audit.record(
                "task.result.abort_requested", status=task_audit.code_status(rc), reason="fatal_return_code"
            )
            try:
                self.log_error(fl_ctx, f"aborting ServerRunner due to fatal return code {rc} from client {client.name}")
                self.system_panic(
                    reason=f"Aborted job {self.job_id} due to fatal return code {rc} from client {client.name}",
                    fl_ctx=fl_ctx,
                )
            finally:
                communicator.finish_submission(task_id, fl_ctx)
            return

        result.set_header(ReservedHeaderKey.TASK_NAME, task_name)
        result.set_header(ReservedHeaderKey.TASK_ID, task_id)
        result.set_peer_props(peer_ctx.get_all_public_props())

        with self.wf_lock:
            handling_stage = "before_filter"
            try:
                if self.current_wf is None:
                    task_audit.record("task.result.rejected", reason="workflow_closed")
                    self.log_info(fl_ctx, "no current workflow - dropped submission.")
                    return

                wf_id = result.get_cookie(ReservedHeaderKey.WORKFLOW, None)
                if wf_id is not None and wf_id != self.current_wf.id:
                    task_audit.record("task.result.rejected", reason="workflow_mismatch")
                    self.log_info(
                        fl_ctx,
                        "Got result for workflow {}, but we are running {} - dropped submission.".format(
                            wf_id, self.current_wf.id
                        ),
                    )
                    return

                # filter task result
                self.log_debug(fl_ctx, "firing event EventType.BEFORE_TASK_RESULT_FILTER")
                self.fire_event(EventType.BEFORE_TASK_RESULT_FILTER, fl_ctx)

                try:
                    handling_stage = "filter"
                    filter_name = Scope.TASK_RESULT_FILTERS_NAME
                    result = apply_filters(
                        filter_name,
                        result,
                        fl_ctx,
                        self.config.task_result_filters,
                        task_name,
                        FilterKey.IN,
                        abort_signal=self.abort_signal,
                    )
                except Exception as e:
                    task_audit.record("task.result.filter_error", reason="result_filter_error")
                    self.log_exception(
                        fl_ctx,
                        "processing error in task result filter {}; ".format(secure_format_exception(e)),
                    )
                    result = make_reply(ReturnCode.TASK_RESULT_FILTER_ERROR)

                handling_stage = "after_filter"
                self.log_debug(fl_ctx, "firing event EventType.AFTER_TASK_RESULT_FILTER")
                result.set_header(ReservedHeaderKey.TASK_NAME, task_name)
                if attempt_id is not None:
                    # A trusted filter may replace the Shareable with a prior
                    # result. Rebind the full validated assignment in headers
                    # and cookies before the communicator validates it again.
                    for key, value in (
                        (ReservedHeaderKey.TASK_ID, task_id),
                        (ReservedHeaderKey.TASK_ATTEMPT_ID, attempt_id),
                        (ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True),
                        (ReservedHeaderKey.WORKFLOW, workflow.id),
                    ):
                        result.set_header(key, value)
                        result.add_cookie(key, value)
                else:
                    result.set_header(ReservedHeaderKey.TASK_ID, task_id)
                fl_ctx.set_prop(FLContextKey.TASK_RESULT, value=result, private=True, sticky=False)
                self.fire_event(EventType.AFTER_TASK_RESULT_FILTER, fl_ctx)

                self.log_debug(fl_ctx, "firing event EventType.BEFORE_PROCESS_SUBMISSION")
                self.fire_event(EventType.BEFORE_PROCESS_SUBMISSION, fl_ctx)

                handling_stage = "communicator"
                with evaluation_audit.use_context("result", approved_result_context):
                    communicator.process_submission(
                        client=client, task_name=task_name, task_id=task_id, result=result, fl_ctx=fl_ctx
                    )
                task_audit.record("task.result.handling_returned")
                handling_stage = "after_communicator"
                self.log_info(
                    fl_ctx,
                    f"finished processing received result by {workflow.id}; "
                    f"client={client.name}, task={task_name}, task_id={task_id}, attempt_id={attempt_id}",
                )

                self.log_debug(fl_ctx, "firing event EventType.AFTER_PROCESS_SUBMISSION")
                self.fire_event(EventType.AFTER_PROCESS_SUBMISSION, fl_ctx)
            except Exception as e:
                task_audit.record("task.result.handling_error", reason="processing_error", stage=handling_stage)
                self.log_exception(
                    fl_ctx,
                    "Error processing received client result by {}: {}".format(workflow.id, secure_format_exception(e)),
                )
            finally:
                communicator.finish_submission(task_id, fl_ctx)

    def _report_client_active(self, reason: str, fl_ctx: FLContext):
        with self.wf_lock:
            if self.current_wf and self.current_wf.controller:
                peer_ctx = fl_ctx.get_peer_context()
                assert isinstance(peer_ctx, FLContext)
                client_name = peer_ctx.get_identity_name()
                self.current_wf.controller.communicator.client_is_active(client_name, reason, fl_ctx)

    def _handle_job_heartbeat(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        self.log_debug(fl_ctx, "received client job_heartbeat")
        self._report_client_active("jobHeartbeat", fl_ctx)
        return make_reply(ReturnCode.OK)

    def _handle_task_check(self, topic: str, request: Shareable, fl_ctx: FLContext) -> Shareable:
        self._report_client_active("taskCheck", fl_ctx)
        task_id = request.get_header(ReservedHeaderKey.TASK_ID)
        if not task_id:
            self.log_error(fl_ctx, f"missing {ReservedHeaderKey.TASK_ID} in task_check request")
            return make_reply(ReturnCode.BAD_REQUEST_DATA)
        try:
            attempt_id = request.get_task_attempt_id()
        except ValueError:
            return make_reply(ReturnCode.BAD_REQUEST_DATA)
        fl_ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, attempt_id, private=True, sticky=False)
        fl_ctx.set_prop(
            FLContextKey.TASK_NAME, request.get_header(ReservedHeaderKey.TASK_NAME), private=True, sticky=False
        )

        self.log_debug(fl_ctx, f"received task_check on task {task_id}")

        with self.wf_lock:
            reply = make_reply(ReturnCode.TASK_UNKNOWN)
            workflow_id = request.get_header(ReservedHeaderKey.WORKFLOW)
            if attempt_id is not None:
                reply.set_header(ReservedHeaderKey.TASK_ID, task_id)
                reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, attempt_id)
                reply.set_header(ReservedHeaderKey.WORKFLOW, workflow_id)
                reply.set_header(ReservedHeaderKey.TASK_RESULT_RECEIPT, TaskResultReceipt.TASK_CLOSED)
            peer_ctx = fl_ctx.get_peer_context()
            if (
                not isinstance(peer_ctx, FLContext)
                or peer_ctx.get_job_id() != self.job_id
                or self.status != "started"
                or self.current_wf is None
                or self.current_wf.controller is None
                or (attempt_id is not None and workflow_id != self.current_wf.id)
            ):
                return reply
            fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.TASK_CLOSED, private=True, sticky=False)
            task = self.current_wf.controller.communicator.process_task_check(task_id=task_id, fl_ctx=fl_ctx)
            if attempt_id is not None:
                receipt = fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT)
                if receipt not in (TaskResultReceipt.RECEIVED, TaskResultReceipt.RETRY):
                    return reply
                reply.set_header(ReservedHeaderKey.TASK_RESULT_RECEIPT, receipt)
            elif task is None:
                self.log_info(fl_ctx, f"task {task_id} is not found")
                return reply
            reply.set_return_code(ReturnCode.OK)
            return reply

    def abort(self, fl_ctx: FLContext, turn_to_cold: bool = False):
        self.status = "done"
        self.abort_signal.trigger(value=True)
        self.turn_to_cold = turn_to_cold
        self.log_info(fl_ctx, "asked to abort - triggered abort_signal to stop the RUN")

    def get_persist_state(self, fl_ctx: FLContext) -> dict:
        return {"job_id": str(self.job_id), "current_wf_index": self.current_wf_index}

    def restore(self, state_data: dict, fl_ctx: FLContext):
        self.job_id = state_data.get("job_id")
        self.current_wf_index = int(state_data.get("current_wf_index", 0))
