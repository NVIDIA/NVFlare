# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
import copy
import sys
import threading
import time
from collections import OrderedDict
from threading import Lock
from typing import List, Optional, Tuple, Union

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, SendOrder, Task, TaskCompletionStatus, TaskPropKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import ConfigVarName, FLContextKey, ReservedKey, SystemConfigs, TaskResultReceipt
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.controller import DEFAULT_TASK_CHECK_PERIOD
from nvflare.apis.job_def import job_from_meta
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_copy
from nvflare.apis.signal import Signal
from nvflare.apis.wf_comm_spec import WFCommSpec
from nvflare.fuel.sec.task_audit import (
    TaskAuditContext,
    build_context,
    collect_events,
    current_context,
    prepare,
    record,
    set_context,
)
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.msg_root_utils import delete_msg_root
from nvflare.fuel.utils.validation_utils import check_positive_finite_number
from nvflare.security.logging import secure_format_exception
from nvflare.widgets.info_collector import GroupInfoCollector, InfoCollector

from .any_relay_manager import AnyRelayTaskManager
from .bcast_manager import BcastForeverTaskManager, BcastTaskManager
from .send_manager import SendTaskManager
from .seq_relay_manager import SequentialRelayTaskManager
from .task_manager import TaskCheckStatus, TaskManager

_TASK_KEY_ENGINE = "___engine"
_TASK_KEY_MANAGER = "___mgr"
_TASK_KEY_DONE = "___done"
_TASK_KEY_EXPIRED = "___expired"
_CLIENT_TASK_RESULT_RECEIVED = "___result_received"
_CLIENT_TASK_RESULT_IN_TIME = "___result_in_time"
_SUBMISSION_CLAIM = "__submission_claim"
_CLIENT_TASK_JOB_ID = "___job_id"
_COMPLETED_CLIENT_TASK_CACHE_SIZE = 10000


def _deepcopy_broadcast_data(data):
    torch = sys.modules.get("torch")
    tensor_type = getattr(torch, "Tensor", None)
    if not isinstance(tensor_type, type):
        return copy.deepcopy(data)

    memo = {}
    seen = set()

    def _collect_tensors(obj):
        if isinstance(obj, tensor_type):
            memo[id(obj)] = obj
            return
        if not isinstance(obj, (dict, list, tuple, set, frozenset)):
            return
        obj_id = id(obj)
        if obj_id in seen:
            return
        seen.add(obj_id)
        for v in dict.values(obj) if isinstance(obj, dict) else obj:
            _collect_tensors(v)

    _collect_tensors(data)
    return copy.deepcopy(data, memo)


def _check_positive_int(name, value):
    if not isinstance(value, int):
        raise TypeError("{} must be an instance of int, but got {}.".format(name, type(name)))
    if value < 0:
        raise ValueError("{} must >= 0.".format(name))


def _check_inputs(task: Task, fl_ctx: FLContext, targets: Union[List[Client], List[str], None]):
    if not isinstance(task, Task):
        raise TypeError("task must be an instance of Task, but got {}".format(type(task)))

    if not isinstance(fl_ctx, FLContext):
        raise TypeError("fl_ctx must be an instance of FLContext, but got {}".format(type(fl_ctx)))

    if targets is not None:
        if not isinstance(targets, list):
            raise TypeError("targets must be a list of Client or string, but got {}".format(type(targets)))

        for t in targets:
            if not isinstance(t, (Client, str)):
                raise TypeError(
                    "targets must be a list of Client or string, but got element of type {}".format(type(t))
                )


def _get_client_task(target, task: Task):
    for ct in task.client_tasks:
        if target == ct.client.name:
            return ct
    return None


class _DeadClientStatus:
    def __init__(self):
        self.report_time = time.time()
        self.disconnect_time = None


class _CompletedClientTaskInfo:
    """Retired assignment identity and whether its complete result was received."""

    def __init__(self, client_name: str, task_name: str, attempt_id: str, received: bool, job_id: Optional[str] = None):
        self.client_name = client_name
        self.task_name = task_name
        self.attempt_id = attempt_id
        self.received = received
        self.job_id = job_id


class WFCommServer(FLComponent, WFCommSpec):
    def __init__(self, task_check_period=DEFAULT_TASK_CHECK_PERIOD):
        """Manage life cycles of tasks and their destinations.

        Args:
            task_check_period (float, optional): interval for checking status of tasks. Defaults to 0.2.
        """
        check_positive_finite_number("task_check_period", task_check_period)
        super().__init__()
        self.controller = None
        self._engine = None
        self._task_audit_base = TaskAuditContext()
        self._tasks = []  # list of standing tasks
        self._client_task_map = {}  # client_task_id => client_task
        self._completed_client_task_map = OrderedDict()  # client_task_id => _CompletedClientTaskInfo
        self._completed_client_task_cache_size = _COMPLETED_CLIENT_TASK_CACHE_SIZE
        self._all_done = False
        self._task_lock = Lock()
        self._task_monitor = threading.Thread(target=self._monitor_tasks, args=(), name="wf_task", daemon=True)
        self._task_check_period = task_check_period
        self._dead_client_grace = 60.0
        self._dead_clients = {}  # clients reported dead: name => _DeadClientStatus
        self._dead_clients_lock = Lock()  # need lock since dead_clients can be modified from different threads
        self._simulate_mode = False
        self._failed_simulator_clients = frozenset()
        self._aborted_on_simulator_failure = False
        # make sure check_tasks, process_task_request, process_submission does not interfere with each other
        self._controller_lock = Lock()

    @property
    def task_check_period(self):
        return self._task_check_period

    @task_check_period.setter
    def task_check_period(self, value):
        check_positive_finite_number("task_check_period", value)
        self._task_check_period = value

    def initialize_run(self, fl_ctx: FLContext):
        """Called by runners to initialize controller with information in fl_ctx.

        .. attention::

            Controller subclasses must not overwrite this method.

        Args:
            fl_ctx (FLContext): FLContext information
        """
        engine = fl_ctx.get_engine()
        if not engine:
            self.system_panic(f"Engine not found. {self.name} exiting.", fl_ctx)
            return

        self._engine = engine
        self._simulate_mode = fl_ctx.get_prop(FLContextKey.SIMULATE_MODE, False)
        self._task_audit_base = prepare(
            lambda: build_context(fl_ctx, workflow_id=fl_ctx.get_prop(FLContextKey.WORKFLOW, ""))
        )
        self._dead_client_grace = ConfigService.get_float_var(
            name=ConfigVarName.DEAD_CLIENT_GRACE_PERIOD, conf=SystemConfigs.APPLICATION_CONF, default=60.0
        )
        self._completed_client_task_cache_size = ConfigService.get_int_var(
            name=ConfigVarName.TASK_RESULT_HISTORY_SIZE,
            conf=SystemConfigs.APPLICATION_CONF,
            default=_COMPLETED_CLIENT_TASK_CACHE_SIZE,
        )
        if self._completed_client_task_cache_size <= 0:
            raise ValueError("task_result_history_size must be positive")
        self._task_monitor.start()

    def _cleanup_inflight_tensor_downloads(self, fl_ctx: FLContext):
        try:
            from nvflare.app_opt.pt.tensor_downloader import cleanup_active_disk_tensor_downloads

            cleanup_active_disk_tensor_downloads(reason="workflow finalized before tensor download completed")
        except ImportError:
            return
        except Exception as e:
            self.log_warning(
                fl_ctx,
                "failed to cleanup active tensor downloads: {}".format(secure_format_exception(e)),
            )

    def _try_again(self) -> Tuple[str, str, Optional[Shareable]]:
        # TODO: how to tell client no shareable available now?
        return "", "", None

    def _set_stats(self, fl_ctx: FLContext):
        """Called to set stats into InfoCollector.

        Args:
            fl_ctx (FLContext): info collector is retrieved from fl_ctx with InfoCollector.CTX_KEY_STATS_COLLECTOR key
        """
        collector = fl_ctx.get_prop(InfoCollector.CTX_KEY_STATS_COLLECTOR, None)
        if collector:
            if not isinstance(collector, GroupInfoCollector):
                raise TypeError(
                    "collector must be an instance of GroupInfoCollector, but got {}".format(type(collector))
                )
            collector.add_info(
                group_name=self.controller.name,
                info={
                    "tasks": {t.name: [ct.client.name for ct in t.client_tasks] for t in self._tasks},
                },
            )

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        """Called when events are fired.

        Args:
            event_type (str): all event types, including AppEventType and EventType
            fl_ctx (FLContext): FLContext information with current event type
        """
        if event_type == InfoCollector.EVENT_TYPE_GET_STATS:
            self._set_stats(fl_ctx)

    def process_dead_client_report(self, client_name: str, fl_ctx: FLContext):
        with self._dead_clients_lock:
            self.log_warning(fl_ctx, f"received dead job report for client {client_name}")
            if not self._dead_clients.get(client_name):
                self.log_warning(fl_ctx, f"client {client_name} is placed on dead client watch list")
                self._dead_clients[client_name] = _DeadClientStatus()
            else:
                self.log_warning(fl_ctx, f"discarded dead client report {client_name=}: already on watch list")

    def process_task_request(self, client: Client, fl_ctx: FLContext) -> Tuple[str, str, Shareable]:
        """Called by runner when a client asks for a task.

        .. note::

            This is called in a separate thread.

        Args:
            client (Client): The record of one client requesting tasks
            fl_ctx (FLContext): The FLContext associated with this request

        Raises:
            TypeError: when client is not an instance of Client
            TypeError: when fl_ctx is not an instance of FLContext
            TypeError: when any standing task containing an invalid client_task

        Returns:
            Tuple[str, str, Shareable]: task_name, an id for the client_task, and the data for this request
        """
        with self._controller_lock:
            return self._do_process_task_request(client, fl_ctx)

    def _do_process_task_request(self, client: Client, fl_ctx: FLContext) -> Tuple[str, str, Shareable]:
        if not isinstance(client, Client):
            raise TypeError("client must be an instance of Client, but got {}".format(type(client)))

        if not isinstance(fl_ctx, FLContext):
            raise TypeError("fl_ctx must be an instance of FLContext, but got {}".format(type(fl_ctx)))

        client_task_to_send = None
        with self._task_lock:
            self.logger.debug("self._tasks: {}".format(self._tasks))
            for task in self._tasks:
                if self._is_closed(task):
                    # this task is finished (and waiting for the monitor to exit it)
                    continue

                # do we need to send this task to this client?
                # note: the task could be sent to a client multiple times (e.g. in relay)
                # we only check the last ClientTask sent to the client
                client_task_to_check = task.last_client_task_map.get(client.name, None)
                self.logger.debug("client_task_to_check: {}".format(client_task_to_check))
                resend_task = False

                if client_task_to_check is not None:
                    # this client has been sent the task already
                    if client_task_to_check.result_received_time is None:
                        # controller has not received result from client
                        # something wrong happens when client working on this task, so resend the task
                        resend_task = True
                        client_task_to_send = client_task_to_check
                        fl_ctx.set_prop(FLContextKey.IS_CLIENT_TASK_RESEND, True, sticky=False)

                if not resend_task:
                    # check with the task manager whether to send
                    manager = task.props[_TASK_KEY_MANAGER]
                    if client_task_to_check is None:
                        client_task_to_check = ClientTask(task=task, client=client)
                    check_status = manager.check_task_send(client_task_to_check, fl_ctx)
                    self.logger.debug(
                        "Checking client task: {}, task.client.name: {}".format(
                            client_task_to_check, client_task_to_check.client.name
                        )
                    )
                    self.logger.debug("Check task send get check_status: {}".format(check_status))
                    if check_status == TaskCheckStatus.BLOCK:
                        # do not send this task, and do not check other tasks
                        return self._try_again()
                    elif check_status == TaskCheckStatus.NO_BLOCK:
                        # do not send this task, but continue to check next task
                        continue
                    else:
                        # creates the client_task to be checked for sending
                        client_task_to_send = ClientTask(client, task)
                        break

        # NOTE: move task sending process outside the task lock
        # This is to minimize the locking time and to avoid potential deadlock:
        # the CB could schedule another task, which requires lock
        self.logger.debug("Determining based on client_task_to_send: {}".format(client_task_to_send))
        if client_task_to_send is None:
            # no task available for this client
            return self._try_again()

        # try to send the task
        can_send_task = True
        task = client_task_to_send.task
        with task.cb_lock:
            # Note: must guarantee the after_task_sent_cb is always called
            # regardless whether the task is sent successfully.
            # This is so that the app could clear up things in after_task_sent_cb.
            if task.before_task_sent_cb is not None:
                try:
                    task.before_task_sent_cb(client_task=client_task_to_send, fl_ctx=fl_ctx)
                except Exception as e:
                    self.log_exception(
                        fl_ctx,
                        "processing error in before_task_sent_cb on task {} ({}): {}".format(
                            client_task_to_send.task.name, client_task_to_send.id, secure_format_exception(e)
                        ),
                    )
                    # this task cannot proceed anymore
                    task.completion_status = TaskCompletionStatus.ERROR
                    task.exception = e

            self.logger.debug("before_task_sent_cb done on client_task_to_send: {}".format(client_task_to_send))
            self.logger.debug(f"task completion status is {task.completion_status}")

            if task.completion_status is not None:
                can_send_task = False

            # remember the task name and data to be sent to the client
            # since task.data could be reset by the after_task_sent_cb
            task_name = task.name

            # For broadcast tasks, create a protected copy of task.data after before_task_sent_cb runs.
            # This protects against data corruption from concurrent in-place modifications.
            # The copy is created once for the first client, then reused for all subsequent clients.
            if not hasattr(task, "_broadcast_data"):
                manager = task.props.get(_TASK_KEY_MANAGER)
                if isinstance(manager, (BcastTaskManager, BcastForeverTaskManager)):
                    try:
                        if task.get_prop(TaskPropKey.SHARE_BROADCAST_TENSORS) is True:
                            task._broadcast_data = _deepcopy_broadcast_data(task.data)
                        else:
                            task._broadcast_data = copy.deepcopy(task.data)
                    except Exception as e:
                        self.log_error(
                            fl_ctx,
                            f"Failed to deep copy task.data for broadcast: {type(e).__name__}: {e}. "
                            f"Cannot proceed - data corruption risk.",
                        )
                        task.completion_status = TaskCompletionStatus.ERROR
                        task.exception = e
                        can_send_task = False
            task_data = getattr(task, "_broadcast_data", task.data)
            operator = task.operator

            if task.after_task_sent_cb is not None:
                try:
                    task.after_task_sent_cb(client_task=client_task_to_send, fl_ctx=fl_ctx)
                except Exception as e:
                    self.log_exception(
                        fl_ctx,
                        "processing error in after_task_sent_cb on task {} ({}): {}".format(
                            client_task_to_send.task.name, client_task_to_send.id, secure_format_exception(e)
                        ),
                    )
                    task.completion_status = TaskCompletionStatus.ERROR
                    task.exception = e

            if task.completion_status is not None:
                # NOTE: the CB could cancel the task
                can_send_task = False

            if not can_send_task:
                return self._try_again()

            self.logger.debug("after_task_sent_cb done on client_task_to_send: {}".format(client_task_to_send))

        with self._task_lock:
            # sent the ClientTask and remember it
            now = time.time()
            client_task_to_send.task_sent_time = now
            client_task_to_send.task_send_count += 1

            if not resend_task:
                client_task_to_send.props[_CLIENT_TASK_JOB_ID] = fl_ctx.get_job_id()
                task.last_client_task_map[client.name] = client_task_to_send
                task.client_tasks.append(client_task_to_send)
                self._client_task_map[client_task_to_send.id] = client_task_to_send

            # Create per-client copy first, then set per-client headers on the copy.
            # This avoids mutating the shared _broadcast_data (for broadcast tasks).
            client_data = make_copy(task_data)

            if operator:
                client_data.set_header(key=ReservedHeaderKey.TASK_OPERATOR, value=operator)

            client_data.set_header(ReservedHeaderKey.TASK_ID, client_task_to_send.id)
            client_data.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task_to_send.attempt_id)
            client_data.set_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
            # Controllers may forward a received result as a new task's data.
            # Rebind reserved cookies on this protected per-client copy so the
            # prior assignment cannot conflict with the new authority headers.
            client_data.add_cookie(ReservedHeaderKey.TASK_ID, client_task_to_send.id)
            client_data.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task_to_send.attempt_id)
            client_data.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
            client_data.set_header(ReservedHeaderKey.MSG_ROOT_ID, task.msg_root_id)
            client_data.set_header(ReservedHeaderKey.MSG_ROOT_TTL, task.timeout)
            return task_name, client_task_to_send.id, client_data

    def handle_exception(self, task_id: str, fl_ctx: FLContext) -> None:
        """Called to cancel one task as its client_task is causing exception at upper level.

        Args:
            task_id (str): an id to the failing client_task
            fl_ctx (FLContext): FLContext associated with this client_task
        """
        with self._task_lock:
            # task_id is the uuid associated with the client_task
            client_task = self._client_task_map.get(task_id, None)
            self.logger.debug("Handle exception on client_task {} with id {}".format(client_task, task_id))

        if client_task is None:
            # cannot find a standing task on the exception
            return

        task = client_task.task
        self.cancel_task(task=task, fl_ctx=fl_ctx)
        self.log_error(fl_ctx, "task {} is cancelled due to exception".format(task.name))

    def process_task_check(self, task_id: str, fl_ctx: FLContext):
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.TASK_CLOSED, private=True, sticky=False)
        with self._task_lock:
            client_task = self._client_task_map.get(task_id)
            attempt_id = fl_ctx.get_prop(FLContextKey.TASK_ATTEMPT_ID)
            if attempt_id is None:
                return client_task
            task_name = fl_ctx.get_prop(FLContextKey.TASK_NAME)
            peer = fl_ctx.get_peer_context()
            client_name = peer.get_identity_name() if isinstance(peer, FLContext) else None
            if client_task is not None:
                job_id = client_task.props.get(_CLIENT_TASK_JOB_ID)
                if (
                    client_task.attempt_id != attempt_id
                    or client_task.client.name != client_name
                    or client_task.task.name != task_name
                    or not isinstance(peer, FLContext)
                    or not job_id
                    or fl_ctx.get_job_id() != job_id
                    or peer.get_job_id() != job_id
                ):
                    return None
                if not self._is_closed(client_task.task):
                    fl_ctx.set_prop(
                        FLContextKey.TASK_RESULT_RECEIPT,
                        (
                            TaskResultReceipt.RECEIVED
                            if client_task.props.get(_CLIENT_TASK_RESULT_RECEIVED, False)
                            else TaskResultReceipt.RETRY
                        ),
                        private=True,
                        sticky=False,
                    )
                    return client_task
                completed = self._remember_completed_client_task(client_task)
            else:
                completed = self._get_completed_client_task_info(task_id)
            if completed and self._matches_retired_assignment(completed, client_name, task_name, attempt_id, fl_ctx):
                fl_ctx.set_prop(
                    FLContextKey.TASK_RESULT_RECEIPT,
                    TaskResultReceipt.RECEIVED if completed.received else TaskResultReceipt.RETRY,
                    private=True,
                    sticky=False,
                )
                return completed
            return None

    def _remember_completed_client_task(self, client_task: ClientTask):
        completed = self._completed_client_task_map.get(client_task.id)
        received = client_task.props.get(_CLIENT_TASK_RESULT_RECEIVED, False)
        if completed is None:
            completed = _CompletedClientTaskInfo(
                client_name=client_task.client.name,
                task_name=client_task.task.name,
                attempt_id=client_task.attempt_id,
                received=received,
                job_id=client_task.props.get(_CLIENT_TASK_JOB_ID),
            )
            self._completed_client_task_map[client_task.id] = completed
        else:
            completed.received = completed.received or received
        self._completed_client_task_map.move_to_end(client_task.id)
        while len(self._completed_client_task_map) > self._completed_client_task_cache_size:
            self._completed_client_task_map.popitem(last=False)
        return completed

    @staticmethod
    def _matches_retired_assignment(completed, client_name, task_name, attempt_id, fl_ctx):
        peer_ctx = fl_ctx.get_peer_context()
        return (
            completed.client_name == client_name
            and completed.task_name == task_name
            and completed.attempt_id == attempt_id
            and isinstance(completed.job_id, str)
            and bool(completed.job_id)
            and fl_ctx.get_job_id() == completed.job_id
            and isinstance(peer_ctx, FLContext)
            and peer_ctx.get_identity_name() == client_name
            and peer_ctx.get_job_id() == completed.job_id
        )

    def _get_completed_client_task_info(self, task_id: str):
        completed = self._completed_client_task_map.get(task_id)
        if completed:
            self._completed_client_task_map.move_to_end(task_id)
        return completed

    def _audit_assignment_context(self, fl_ctx, client_task=None, completed=None, task_id="", refine=False):
        """Snapshot only matched local assignment values; never consume result headers."""

        def snapshot():
            caller = current_context()
            base = self._task_audit_base
            expected_job = (
                client_task.props.get(_CLIENT_TASK_JOB_ID)
                if client_task is not None
                else (completed.job_id if completed is not None else "")
            ) or (base.job_id if base else "")
            scoped = isinstance(caller, TaskAuditContext) and bool(caller.job_id) and caller.job_id == expected_job
            source = caller if scoped else (base if base and base.job_id else None)
            if source is not None:
                local = build_context(
                    job_id=source.job_id,
                    scope_name=source.scope_name,
                    workflow_id=source.workflow_id
                    or (base.workflow_id if base and base.job_id == source.job_id else ""),
                )
            else:
                # This is initial approval only. Later observations reuse a
                # matching immutable caller or communicator snapshot above.
                local = build_context(fl_ctx, **({"job_id": expected_job} if expected_job else {}))
            if local is None:
                return None
            if client_task is not None:
                site = client_task.client.name
                task_name = client_task.task.name
                task_id_value = client_task.id
                attempt_id = client_task.attempt_id
            elif completed is not None:
                site = completed.client_name
                task_name = completed.task_name
                task_id_value = task_id
                attempt_id = completed.attempt_id
            else:
                return local
            matched_caller = (
                scoped
                and caller.task_id == task_id_value
                and caller.task_name == task_name
                and caller.attempt_id == (attempt_id or "")
                and caller.site == site
            )
            if not matched_caller:
                peer = fl_ctx.get_peer_context()
                if (
                    not isinstance(peer, FLContext)
                    or peer.get_identity_name() != site
                    or peer.get_job_id() != local.job_id
                ):
                    return local
            approved = build_context(
                job_id=local.job_id,
                scope_name=local.scope_name,
                task_name=task_name,
                task_id=task_id_value,
                attempt_id=attempt_id,
                site=site,
                workflow_id=local.workflow_id,
                reference=caller.reference if matched_caller else "",
            )
            if refine and scoped and approved is not None:
                set_context(approved)
            return approved

        return prepare(snapshot)

    def _audit_retirement(self, task, reason):
        """Capture retirement before cleanup or a done callback changes its status."""

        def capture():
            base = self._task_audit_base
            context = build_context(
                job_id=base.job_id if base else "",
                scope_name=base.scope_name if base else "",
                workflow_id=base.workflow_id if base else "",
                task_name=task.name,
            )
            status = task.completion_status
            record(
                "task.retired",
                context=context,
                reason=reason,
                status=status.value if isinstance(status, TaskCompletionStatus) else "unknown",
            )
            return context

        return prepare(capture)

    @collect_events
    def check_submission(
        self, client: Client, task_name: str, task_id: str, result: Shareable, fl_ctx: FLContext
    ) -> bool:
        """Fence assignments; a duplicate only replays receipt, never application work."""
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.TASK_CLOSED, private=True, sticky=False)
        try:
            attempt_id = result.get_task_attempt_id()
        except ValueError as e:
            record("task.result.rejected", context=build_context(fl_ctx), reason="invalid_attempt")
            self.log_warning(fl_ctx, f"invalid task attempt identity: {e}")
            return False
        with self._task_lock:
            client_task = self._client_task_map.get(task_id)
            completed = self._get_completed_client_task_info(task_id) if client_task is None else None
            if client_task is not None:
                if (
                    client_task.client.name != client.name
                    or client_task.task.name != task_name
                    or client_task.attempt_id != attempt_id
                ):
                    record("task.result.rejected", context=build_context(fl_ctx), reason="assignment_mismatch")
                    self.log_info(
                        fl_ctx,
                        f"result submission dropped: assignment identity mismatch; "
                        f"client={client.name}, task={task_name}, task_id={task_id}, attempt_id={attempt_id}",
                    )
                    return False
                approved = self._audit_assignment_context(fl_ctx, client_task=client_task, refine=True)
                self._expire_if_past_deadline(client_task.task)
                if self._is_closed(client_task.task):
                    completed = self._remember_completed_client_task(client_task)
                else:
                    received = client_task.props.get(_CLIENT_TASK_RESULT_RECEIVED, False)
                    if received:
                        fl_ctx.set_prop(
                            FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED, private=True, sticky=False
                        )
                        record("task.result.duplicate", context=approved, reason="already_received")
                        self.log_info(fl_ctx, f"result already received; client={client.name}, task_id={task_id}")
                        return False
                    return True
            if completed is not None:
                if not self._matches_retired_assignment(completed, client.name, task_name, attempt_id, fl_ctx):
                    record("task.result.rejected", context=build_context(fl_ctx), reason="retired_assignment_mismatch")
                    self.log_info(
                        fl_ctx,
                        f"result submission dropped: retired assignment identity, peer or job mismatch; "
                        f"client={client.name}, task={task_name}, task_id={task_id}, attempt_id={attempt_id}",
                    )
                    return False
                approved = self._audit_assignment_context(fl_ctx, completed=completed, task_id=task_id, refine=True)
                if completed.received:
                    fl_ctx.set_prop(
                        FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED, private=True, sticky=False
                    )
                    record("task.result.duplicate", context=approved, reason="already_received")
                    self.log_info(fl_ctx, f"result already received; client={client.name}, task_id={task_id}")
                    return False
                return True  # Preserve the first-late-result policy within this workflow.
            if attempt_id is not None:
                record("task.result.rejected", context=build_context(fl_ctx), reason="unknown_assignment")
                self.log_info(
                    fl_ctx,
                    f"result submission dropped: unknown task assignment; "
                    f"client={client.name}, task={task_name}, task_id={task_id}, attempt_id={attempt_id}",
                )
                return False
            return True  # Established unfenced unknown-task hooks.

    @staticmethod
    def _expire_if_past_deadline(task: Task):
        # Apply the task deadline when a result arrives, not only at the next monitor scan, so a result
        # that arrives after the deadline is treated as late however long task_check_period is. The task
        # is only marked: the monitor still decides its completion status and runs task_done_cb, so the
        # workflow cannot finish the task before its callback has run.
        if task.completion_status is None and task.timeout and task.schedule_time is not None:
            if time.time() - task.schedule_time >= task.timeout:
                task.props[_TASK_KEY_EXPIRED] = True

    @staticmethod
    def _is_closed(task: Task) -> bool:
        """Whether the task takes no more results: completed, or expired and waiting for the monitor."""
        return task.completion_status is not None or task.props.get(_TASK_KEY_EXPIRED, False)

    @staticmethod
    def _expired_before_claim(client_task: ClientTask) -> bool:
        """Whether the task expired before the client's result was claimed."""
        return client_task.task.props.get(_TASK_KEY_EXPIRED, False) and not client_task.props.get(
            _CLIENT_TASK_RESULT_IN_TIME, False
        )

    @collect_events
    def claim_submission(
        self, client: Client, task_name: str, task_id: str, result: Shareable, fl_ctx: FLContext
    ) -> bool:
        with self._controller_lock:
            return self._claim_submission(client, task_name, task_id, result, fl_ctx)

    def _claim_submission(self, client, task_name, task_id, result, fl_ctx):
        if not self.check_submission(client, task_name, task_id, result, fl_ctx):
            return False
        with self._task_lock:
            client_task = self._client_task_map.get(task_id)
            if client_task is not None:
                client_task.props[_CLIENT_TASK_RESULT_RECEIVED] = True
                if not self._is_closed(client_task.task):
                    client_task.props[_CLIENT_TASK_RESULT_IN_TIME] = True
                completed = self._completed_client_task_map.get(task_id)
            else:
                completed = self._get_completed_client_task_info(task_id)
            if completed is not None:
                completed.received = True
        fl_ctx.set_prop(
            _SUBMISSION_CLAIM,
            (self, client.name, task_name, task_id, result.get_task_attempt_id()),
            private=True,
            sticky=False,
        )
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED, private=True, sticky=False)
        approved = self._audit_assignment_context(fl_ctx, client_task=client_task, completed=completed, task_id=task_id)
        record(
            "task.result.received",
            context=approved,
            reason="complete_result" if client_task is not None or completed is not None else "legacy_unknown",
        )
        return True

    def finish_submission(self, task_id: str, fl_ctx: FLContext):
        with self._controller_lock:
            self._finish_submission(task_id, fl_ctx)

    def _finish_submission(self, task_id, fl_ctx):
        claim = fl_ctx.get_prop(_SUBMISSION_CLAIM)
        if claim is None or claim[0] is not self or claim[3] != task_id:
            return
        fl_ctx.remove_prop(_SUBMISSION_CLAIM, force_removal=True)
        fl_ctx.set_prop(FLContextKey.TASK_RESULT_RECEIPT, TaskResultReceipt.RECEIVED, private=True, sticky=False)
        with self._task_lock:
            client_task = self._client_task_map.get(task_id)
            if client_task is not None:
                if not self._expired_before_claim(client_task):
                    # A late result must not count toward the task's exit condition.
                    client_task.result_received_time = time.time()
                if self._is_closed(client_task.task):
                    self._remember_completed_client_task(client_task)

    @collect_events
    def process_submission(self, client: Client, task_name: str, task_id: str, result: Shareable, fl_ctx: FLContext):
        with self._controller_lock:
            try:
                self._do_process_submission(client, task_name, task_id, result, fl_ctx)
            finally:
                if isinstance(fl_ctx, FLContext):
                    self._finish_submission(task_id, fl_ctx)

    def _do_process_submission(self, client, task_name, task_id, result, fl_ctx):
        if not isinstance(client, Client):
            raise TypeError("client must be an instance of Client, but got {}".format(type(client)))
        if not isinstance(fl_ctx, FLContext):
            raise TypeError("fl_ctx must be an instance of FLContext, but got {}".format(type(fl_ctx)))
        if not isinstance(result, Shareable):
            raise TypeError("result must be an instance of Shareable, but got {}".format(type(result)))
        try:
            attempt_id = result.get_task_attempt_id()
        except ValueError:
            self.check_submission(client, task_name, task_id, result, fl_ctx)
            return
        claim = (self, client.name, task_name, task_id, attempt_id)
        if fl_ctx.get_prop(_SUBMISSION_CLAIM) != claim:
            if not self._claim_submission(client, task_name, task_id, result, fl_ctx):
                return
        with self._task_lock:
            client_task = self._client_task_map.get(task_id)
            completed = None
            if client_task is not None and (
                client_task.task.completion_status is not None or self._expired_before_claim(client_task)
            ):
                completed = self._remember_completed_client_task(client_task)
                client_task = None
            elif client_task is None:
                completed = self._get_completed_client_task_info(task_id)
            is_late = completed is not None and self._matches_retired_assignment(
                completed, client.name, task_name, attempt_id, fl_ctx
            )
        approved = self._audit_assignment_context(fl_ctx, client_task=client_task, completed=completed, task_id=task_id)
        if client_task is None:
            fl_ctx.set_prop(FLContextKey.TASK_RESULT_IS_LATE, is_late, private=True, sticky=False)
            action = "task.late_result" if is_late else "task.unknown_result"
            stage = "before_hook"
            try:
                self.fire_event(EventType.BEFORE_PROCESS_RESULT_OF_UNKNOWN_TASK, fl_ctx)
                stage = "hook"
                self.controller.process_result_of_unknown_task(client, task_name, task_id, result, fl_ctx)
                record(action + ".returned", context=approved)
                stage = "after_hook"
                self.fire_event(EventType.AFTER_PROCESS_RESULT_OF_UNKNOWN_TASK, fl_ctx)
            except Exception:
                record(action + ".error", context=approved, stage=stage, reason="processing_error")
                raise
            finally:
                fl_ctx.remove_prop(FLContextKey.TASK_RESULT_IS_LATE, force_removal=True)
            return
        task = client_task.task
        with task.cb_lock:
            client_task.result = result
            manager = task.props[_TASK_KEY_MANAGER]
            try:
                manager.check_task_result(result, client_task, fl_ctx)
            except Exception:
                record("task.result_manager.error", context=approved, reason="processing_error")
                raise
            record("task.result_manager.returned", context=approved)
            if task.result_received_cb is not None:
                try:
                    task.result_received_cb(client_task=client_task, fl_ctx=fl_ctx)
                    record("task.result_callback.returned", context=approved)
                except Exception as e:
                    record("task.result_callback.error", context=approved, reason="processing_error")
                    error_log_ctx = fl_ctx
                    if task.get_prop(TaskPropKey.RESULT_CB_LOG_CLIENT_NAMES) is False:
                        error_log_ctx = fl_ctx.clone()
                        error_log_ctx.remove_prop(ReservedKey.PEER_CTX, force_removal=True)
                    self.log_exception(
                        error_log_ctx,
                        "processing error in result_received_cb on task {}({}): {}".format(
                            task_name, task_id, secure_format_exception(e)
                        ),
                    )
                    task.completion_status = TaskCompletionStatus.ERROR
                    task.exception = e

    def _schedule_task(
        self,
        task: Task,
        fl_ctx: FLContext,
        manager: TaskManager,
        targets: Union[List[Client], List[str], None],
        allow_dup_targets: bool = False,
    ):
        if task.schedule_time is not None:
            # this task was scheduled before
            # we do not allow a task object to be reused
            self.logger.debug("task.schedule_time: {}".format(task.schedule_time))
            raise ValueError("Task was already used. Please create a new task object.")

        # task.targets = targets
        target_names = list()
        if targets is None:
            # all currently registered clients
            # note: this is a fixed list of clients!
            for client in self._engine.get_clients():
                target_names.append(client.name)
        elif isinstance(targets, str):
            if targets == "*":
                # Any clients that send us task request, including currently registered and
                # registered later.
                # Do not add anything to target_names to keep it empty since this means "any"
                pass
            else:
                # one client only
                target_names.append(targets)
        else:
            if not isinstance(targets, list):
                raise ValueError("task targets must be a list, but got {}".format(type(targets)))
            for t in targets:
                if isinstance(t, str):
                    name = t
                elif isinstance(t, Client):
                    name = t.name
                else:
                    raise ValueError("element in targets must be string or Client type, but got {}".format(type(t)))

                if allow_dup_targets or (name not in target_names):
                    target_names.append(name)
        task.targets = target_names

        task.props[_TASK_KEY_MANAGER] = manager
        task.props[_TASK_KEY_ENGINE] = self._engine
        task.schedule_time = time.time()

        with self._task_lock:
            if self._aborted_on_simulator_failure:
                task.completion_status = TaskCompletionStatus.ABORTED
                return
            task.is_standing = True
            self._tasks.append(task)
            self.log_info(fl_ctx, "scheduled task {}".format(task.name))

    def broadcast(
        self,
        task: Task,
        fl_ctx: FLContext,
        targets: Union[List[Client], List[str], None] = None,
        min_responses: int = 1,
        wait_time_after_min_received: int = 0,
    ):
        """Schedule a broadcast task.  This is a non-blocking call.

        The task is scheduled into a task list.
        Clients can request tasks and controller will dispatch the task to eligible clients.

        Note:
            task.data is deep copied once, after before_task_sent_cb runs for the first client, to protect
            against data corruption from concurrent in-place modifications. This copy is then reused
            for all subsequent clients. As a result:
            - Modifications to task.data in before_task_sent_cb ARE captured in the copy, but only for the
              first client whose callback runs before the snapshot is taken.
            - Modifications to task.data AFTER broadcast returns (e.g., in-place aggregation) do NOT
              affect clients - they receive the protected copy.
            - Callers that guarantee ``torch.Tensor`` values remain immutable until the broadcast finishes may set
              ``task.set_prop(TaskPropKey.SHARE_BROADCAST_TENSORS, True)`` to share tensor storage instead of cloning
              it during the snapshot copy; in-place tensor mutations in ``task_data_filters`` or after ``broadcast()``
              then affect both all clients and the caller's live tensors.
            - Per-client data customization in before_task_sent_cb is NOT supported: although the callback
              runs for every client, only modifications from the first client's callback are reflected in the
              shared snapshot, and all clients receive that same snapshot.

        Args:
            task (Task): the task to be scheduled
            fl_ctx (FLContext): FLContext associated with this task
            targets (Union[List[Client], List[str], None], optional): the list of eligible clients or client names
                or None (all clients). Defaults to None.
            min_responses (int, optional): the condition to mark this task as completed because enough clients
                respond with submission. Defaults to 1.
            wait_time_after_min_received (int, optional): a grace period for late clients to contribute their
                submission.  0 means no grace period.
              Submission of late clients in the grace period are still collected as valid submission. Defaults to 0.

        Raises:
            ValueError: min_responses is greater than the length of targets since this condition will make the task,
                if allowed to be scheduled, never exit.
        """
        _check_inputs(task=task, fl_ctx=fl_ctx, targets=targets)
        _check_positive_int("min_responses", min_responses)
        _check_positive_int("wait_time_after_min_received", wait_time_after_min_received)
        if targets and min_responses > len(targets):
            raise ValueError(
                "min_responses ({}) must be less than length of targets ({}).".format(min_responses, len(targets))
            )

        manager = BcastTaskManager(
            task=task, min_responses=min_responses, wait_time_after_min_received=wait_time_after_min_received
        )
        self._schedule_task(task=task, fl_ctx=fl_ctx, manager=manager, targets=targets)

    def broadcast_and_wait(
        self,
        task: Task,
        fl_ctx: FLContext,
        targets: Union[List[Client], List[str], None] = None,
        min_responses: int = 1,
        wait_time_after_min_received: int = 0,
        abort_signal: Optional[Signal] = None,
    ):
        """Schedule a broadcast task.  This is a blocking call.

        The task is scheduled into a task list.  Clients can request tasks and controller will dispatch the task
        to eligible clients.

        Args:
            task (Task): the task to be scheduled
            fl_ctx (FLContext): FLContext associated with this task
            targets (Union[List[Client], List[str], None], optional): the list of eligible clients or client names
                or None (all clients). Defaults to None.
            min_responses (int, optional): the condition to mark this task as completed because enough clients
                respond with submission. Defaults to 1.
            wait_time_after_min_received (int, optional): a grace period for late clients to contribute their
                submission.  0 means no grace period.
            Submission of late clients in the grace period are still collected as valid submission. Defaults to 0.
            abort_signal (Optional[Signal], optional): as this is a blocking call, this abort_signal informs
                this method to return. Defaults to None.
        """
        self.broadcast(
            task=task,
            fl_ctx=fl_ctx,
            targets=targets,
            min_responses=min_responses,
            wait_time_after_min_received=wait_time_after_min_received,
        )
        self.wait_for_task(task, abort_signal)

    def broadcast_forever(self, task: Task, fl_ctx: FLContext, targets: Union[List[Client], List[str], None] = None):
        """Schedule a broadcast task.  This is a non-blocking call.

        The task is scheduled into a task list.  Clients can request tasks and controller will dispatch
        the task to eligible clients.

        This broadcast will not end.

        Note:
            task.data is deep copied after before_task_sent_cb runs for the first client to protect
            against data corruption from concurrent in-place modifications. This copy is then reused
            for all subsequent clients. As a result:
            - Modifications to task.data in before_task_sent_cb ARE captured in the copy (for first client only)
            - Modifications to task.data after the first client receives the task do NOT affect clients
            - Callers that guarantee ``torch.Tensor`` values remain immutable until the broadcast finishes may set
              ``task.set_prop(TaskPropKey.SHARE_BROADCAST_TENSORS, True)`` to share tensor storage instead of cloning
              it; in-place tensor mutations in ``task_data_filters`` or after ``broadcast_forever()`` then affect
              both all clients and the caller's live tensors.
            - Per-client data customization in before_task_sent_cb is NOT supported (all clients get same copy)

        Args:
            task (Task): the task to be scheduled
            fl_ctx (FLContext): FLContext associated with this task
            targets (Union[List[Client], List[str], None], optional): the list of eligible clients or client names
                or None (all clients). Defaults to None.
        """
        _check_inputs(task=task, fl_ctx=fl_ctx, targets=targets)

        manager = BcastForeverTaskManager()
        self._schedule_task(task=task, fl_ctx=fl_ctx, manager=manager, targets=targets)

    def send(
        self,
        task: Task,
        fl_ctx: FLContext,
        targets: Union[List[Client], List[str], None] = None,
        send_order: SendOrder = SendOrder.SEQUENTIAL,
        task_assignment_timeout: int = 0,
    ):
        """Schedule a single task to targets.  This is a non-blocking call.

        The task is scheduled into a task list.  Clients can request tasks and controller will dispatch the task
        to eligible clients based on the send_order.

        Args:
            task (Task): the task to be scheduled
            fl_ctx (FLContext): FLContext associated with this task
            targets (Union[List[Client], List[str], None], optional): the list of eligible clients or client names
                or None (all clients). Defaults to None.
            send_order (SendOrder, optional): the order for clients to become eligible.
                SEQUENTIAL means the order in targets is enforced.
                ANY means clients in targets and haven't received task are eligible for task.
                Defaults to SendOrder.SEQUENTIAL.
            task_assignment_timeout (int, optional): how long to wait for one client to pick the task. Defaults to 0.

        Raises:
            ValueError: when task_assignment_timeout is greater than task's timeout.
            TypeError: send_order is not defined in SendOrder
            ValueError: targets is None or an empty list
        """
        _check_inputs(
            task=task,
            fl_ctx=fl_ctx,
            targets=targets,
        )
        _check_positive_int("task_assignment_timeout", task_assignment_timeout)
        if task.timeout and task_assignment_timeout and task_assignment_timeout > task.timeout:
            raise ValueError(
                "task_assignment_timeout ({}) needs to be less than or equal to task.timeout ({}).".format(
                    task_assignment_timeout, task.timeout
                )
            )
        if not isinstance(send_order, SendOrder):
            raise TypeError("send_order must be in Enum SendOrder, but got {}".format(type(send_order)))

        # targets must be provided
        if targets is None or len(targets) == 0:
            raise ValueError("Targets must be provided for send.")

        manager = SendTaskManager(task, send_order, task_assignment_timeout)
        self._schedule_task(
            task=task,
            fl_ctx=fl_ctx,
            manager=manager,
            targets=targets,
        )

    def send_and_wait(
        self,
        task: Task,
        fl_ctx: FLContext,
        targets: Union[List[Client], List[str], None] = None,
        send_order: SendOrder = SendOrder.SEQUENTIAL,
        task_assignment_timeout: int = 0,
        abort_signal: Signal = None,
    ):
        """Schedule a single task to targets.  This is a blocking call.

        The task is scheduled into a task list.  Clients can request tasks and controller will dispatch the task
        to eligible clients based on the send_order.

        Args:
            task (Task): the task to be scheduled
            fl_ctx (FLContext): FLContext associated with this task
            targets (Union[List[Client], List[str], None], optional): the list of eligible clients or client names
                or None (all clients). Defaults to None.
            send_order (SendOrder, optional): the order for clients to become eligible.
                SEQUENTIAL means the order in targets is enforced.
                ANY means clients in targets and haven't received task are eligible for task.
                Defaults to SendOrder.SEQUENTIAL.
            task_assignment_timeout (int, optional): how long to wait for one client to pick the task. Defaults to 0.
            abort_signal (Optional[Signal], optional): as this is a blocking call, this abort_signal informs this
                method to return. Defaults to None.

        """
        self.send(
            task=task,
            fl_ctx=fl_ctx,
            targets=targets,
            send_order=send_order,
            task_assignment_timeout=task_assignment_timeout,
        )
        self.wait_for_task(task, abort_signal)

    def get_num_standing_tasks(self) -> int:
        """Get the number of tasks that are currently standing.

        Returns:
            int: length of the list of standing tasks
        """
        return len(self._tasks)

    def cancel_task(
        self, task: Task, completion_status=TaskCompletionStatus.CANCELLED, fl_ctx: Optional[FLContext] = None
    ):
        """Cancel the specified task.

        Change the task completion_status, which will inform task monitor to clean up this task

        note::

            We only mark the task as completed and leave it to the task monitor to clean up.
            This is to avoid potential deadlock of task_lock.

        Args:
            task (Task): the task to be cancelled
            completion_status (str, optional): the completion status for this cancellation.
                Defaults to TaskCompletionStatus.CANCELLED.
            fl_ctx (Optional[FLContext], optional): FLContext associated with this cancellation. Defaults to None.
        """
        task.completion_status = completion_status

    def cancel_all_tasks(self, completion_status=TaskCompletionStatus.CANCELLED, fl_ctx: Optional[FLContext] = None):
        """Cancel all standing tasks in this controller.

        This only marks tasks completed. In the normal running path, the task
        monitor later removes completed tasks and drops their owned resources.

        Args:
            completion_status (str, optional): the completion status for this cancellation.
                Defaults to TaskCompletionStatus.CANCELLED.
            fl_ctx (Optional[FLContext], optional): FLContext associated with this cancellation. Defaults to None.
        """
        with self._task_lock:
            for t in self._tasks:
                t.completion_status = completion_status

    def _release_task_resources(self, task: Task, fl_ctx: Optional[FLContext] = None):
        """Drop references owned by a task after it leaves the communicator."""
        try:
            msg_root_id = getattr(task, "msg_root_id", None)
            if msg_root_id:
                delete_msg_root(msg_root_id)
        except Exception as e:
            self.log_warning(
                fl_ctx,
                "error cleaning up download transactions for task {}: {}".format(task.name, secure_format_exception(e)),
            )

        if hasattr(task, "_broadcast_data"):
            delattr(task, "_broadcast_data")

        for client_task in task.client_tasks:
            client_task.result = None
            client_task.props.clear()
            client_task.task = None

        task.client_tasks.clear()
        task.last_client_task_map.clear()
        task.props.clear()
        task.data = None
        task.before_task_sent_cb = None
        task.after_task_sent_cb = None
        task.result_received_cb = None
        # finalize_run is called after controller.run has exited and the
        # communicator is being torn down. Normal task-exit callbacks are run
        # by the task monitor drain path; finalization only releases any task
        # references still owned by this communicator.
        task.task_done_cb = None

    @collect_events
    def _clear_standing_tasks(
        self, completion_status=TaskCompletionStatus.CANCELLED, fl_ctx: Optional[FLContext] = None
    ):
        """Cancel and remove standing tasks, releasing references synchronously.

        finalize_run stops the task monitor, so it cannot rely on
        cancel_all_tasks() plus a later monitor pass to drain task state.
        """
        with self._task_lock:
            exit_tasks = list(self._tasks)
            self._tasks.clear()
            self._client_task_map.clear()
            self._completed_client_task_map.clear()

        for index, task in enumerate(exit_tasks):
            if task.completion_status is None:
                task.completion_status = completion_status
            task.is_standing = False
            retired_context = self._audit_retirement(task, "finalization")
            try:
                self._release_task_resources(task, fl_ctx)
            except Exception:
                prepare(
                    lambda: record(
                        "task.cleanup.error",
                        context=retired_context,
                        reason="resource_release_error",
                    )
                )
                # All tasks already left the collections. Preserve that fact
                # for later tasks without changing their interrupted cleanup.
                for remaining in exit_tasks[index + 1 :]:
                    self._audit_retirement(remaining, "finalization_interrupted")
                raise

    @collect_events
    def finalize_run(self, fl_ctx: FLContext):
        """Do cleanup of the coordinator implementation.

        .. attention::

            Subclass controllers should not overwrite finalize_run.

        Args:
            fl_ctx (FLContext): FLContext associated with this action
        """
        with self._controller_lock:
            self._cleanup_inflight_tensor_downloads(fl_ctx)
            self._clear_standing_tasks(fl_ctx=fl_ctx)
            self._all_done = True

    def relay(
        self,
        task: Task,
        fl_ctx: FLContext,
        targets: Union[List[Client], List[str], None] = None,
        send_order: SendOrder = SendOrder.SEQUENTIAL,
        task_assignment_timeout: int = 0,
        task_result_timeout: int = 0,
        dynamic_targets: bool = True,
    ):
        """Schedule a single task to targets in one-after-another style.  This is a non-blocking call.

        The task is scheduled into a task list.  Clients can request tasks and controller will dispatch the task
        to eligible clients based on the send_order.

        Args:
            task (Task): the task to be scheduled
            fl_ctx (FLContext): FLContext associated with this task
            targets (Union[List[Client], List[str], None], optional): the list of eligible clients or client names
                or None (all clients). Defaults to None.
            send_order (SendOrder, optional): the order for clients to become eligible.
              SEQUENTIAL means the order in targets is enforced.
              ANY means any clients that are inside the targets and haven't received the task are eligible.
              Defaults to SendOrder.SEQUENTIAL.
            task_assignment_timeout (int, optional): how long to wait for one client to pick the task. Defaults to 0.
            task_result_timeout (int, optional): how long to wait for current working client to reply its result.
                Defaults to 0.
            dynamic_targets (bool, optional): allow clients not in targets to join at the end of targets list.
                Defaults to True.

        Raises:
            ValueError: when task_assignment_timeout is greater than task's timeout
            ValueError: when task_result_timeout is greater than task's timeout
            TypeError: send_order is not defined in SendOrder
            TypeError: when dynamic_targets is not a boolean variable
            ValueError: targets is None or an empty list but dynamic_targets is False
        """
        _check_inputs(
            task=task,
            fl_ctx=fl_ctx,
            targets=targets,
        )
        _check_positive_int("task_assignment_timeout", task_assignment_timeout)
        _check_positive_int("task_result_timeout", task_result_timeout)
        if task.timeout and task_assignment_timeout and task_assignment_timeout > task.timeout:
            raise ValueError(
                "task_assignment_timeout ({}) needs to be less than or equal to task.timeout ({}).".format(
                    task_assignment_timeout, task.timeout
                )
            )
        if task.timeout and task_result_timeout and task_result_timeout > task.timeout:
            raise ValueError(
                "task_result_timeout ({}) needs to be less than or equal to task.timeout ({}).".format(
                    task_result_timeout, task.timeout
                )
            )
        if not isinstance(send_order, SendOrder):
            raise TypeError("send_order must be in Enum SendOrder, but got {}".format(type(send_order)))
        if not isinstance(dynamic_targets, bool):
            raise TypeError("dynamic_targets must be an instance of bool, but got {}".format(type(dynamic_targets)))
        # An empty list is as unusable as None here: with dynamic_targets off
        # nothing can be added to it, so the relay would wait out its timeout,
        # or forever when the task has none. The docstring above has always said
        # so; the check only covered None.
        if not targets and dynamic_targets is False:
            raise ValueError("Need to provide targets when dynamic_targets is set to False.")

        if send_order == SendOrder.SEQUENTIAL:
            manager = SequentialRelayTaskManager(
                task=task,
                task_assignment_timeout=task_assignment_timeout,
                task_result_timeout=task_result_timeout,
                dynamic_targets=dynamic_targets,
            )
        else:
            manager = AnyRelayTaskManager(
                task=task, task_result_timeout=task_result_timeout, dynamic_targets=dynamic_targets
            )

        self._schedule_task(
            task=task,
            fl_ctx=fl_ctx,
            manager=manager,
            targets=targets,
            allow_dup_targets=True,
        )

    def relay_and_wait(
        self,
        task: Task,
        fl_ctx: FLContext,
        targets: Union[List[Client], List[str], None] = None,
        send_order=SendOrder.SEQUENTIAL,
        task_assignment_timeout: int = 0,
        task_result_timeout: int = 0,
        dynamic_targets: bool = True,
        abort_signal: Optional[Signal] = None,
    ):
        """Schedule a single task to targets in one-after-another style.  This is a blocking call.

        The task is scheduled into a task list.  Clients can request tasks and controller will dispatch the task
        to eligible clients based on the send_order.

        Args:
            task (Task): the task to be scheduled
            fl_ctx (FLContext): FLContext associated with this task
            targets (Union[List[Client], List[str], None], optional): the list of eligible clients or client names
                or None (all clients). Defaults to None.
            send_order (SendOrder, optional): the order for clients to become eligible.
                SEQUENTIAL means the order in targets is enforced.
                ANY means clients in targets and haven't received task are eligible for task.
                Defaults to SendOrder.SEQUENTIAL.
            task_assignment_timeout (int, optional): how long to wait for one client to pick the task. Defaults to 0.
            task_result_timeout (int, optional): how long to wait for current working client to reply its result.
                Defaults to 0.
            dynamic_targets (bool, optional): allow clients not in targets to join at the end of targets list.
                Defaults to True.
            abort_signal (Optional[Signal], optional): as this is a blocking call, this abort_signal informs
                this method to return. Defaults to None.
        """
        self.relay(
            task=task,
            fl_ctx=fl_ctx,
            targets=targets,
            send_order=send_order,
            task_assignment_timeout=task_assignment_timeout,
            task_result_timeout=task_result_timeout,
            dynamic_targets=dynamic_targets,
        )
        self.wait_for_task(task, abort_signal)

    def _check_dead_clients(self):
        failed_simulator_clients = frozenset()
        if self._simulate_mode:
            with self._engine.new_context() as fl_ctx:
                failed_simulator_clients = fl_ctx.get_prop(FLContextKey.FAILED_SIMULATOR_CLIENTS, frozenset())
        if not self._dead_clients and not failed_simulator_clients:
            return

        now = time.time()
        with self._dead_clients_lock:
            for client_name in failed_simulator_clients - self._failed_simulator_clients:
                if client_name not in self._dead_clients:
                    self._dead_clients[client_name] = _DeadClientStatus()
            self._failed_simulator_clients = failed_simulator_clients
            for client_name, status in self._dead_clients.items():
                if status.disconnect_time:
                    # already disconnected
                    continue

                if client_name not in failed_simulator_clients and now - status.report_time < self._dead_client_grace:
                    # this report is still fresh - consider the client to be still alive
                    continue

                # consider client disconnected
                status.disconnect_time = now
                self.logger.error(f"Client {client_name} is deemed disconnected!")
                with self._engine.new_context() as fl_ctx:
                    fl_ctx.set_prop(FLContextKey.DISCONNECTED_CLIENT_NAME, client_name)
                    self.fire_event(EventType.CLIENT_DISCONNECTED, fl_ctx)

    def _simulator_broadcast_is_unreachable(self, task, manager):
        failed = self._failed_simulator_clients
        if not failed or task.timeout or not isinstance(manager, BcastTaskManager):
            return False
        # A complete reply is claimed before result filtering. Count it as
        # still reachable while its result callback and receipt finish.
        unavailable = failed.difference(
            ct.client.name for ct in task.client_tasks if ct.props.get(_CLIENT_TASK_RESULT_RECEIVED)
        )
        return not manager.can_reach_minimum(task, unavailable)

    def _monitor_tasks(self):
        while not self._all_done:
            # determine clients are still active or not
            self._check_dead_clients()

            if self._job_policy_violated():
                with self._engine.new_context() as fl_ctx:
                    self.system_panic("Aborting job due to deployment policy violation", fl_ctx)
                if self._failed_simulator_clients:
                    # Some controllers wait without passing the run abort signal.
                    with self._task_lock:
                        self._aborted_on_simulator_failure = True
                    self.cancel_all_tasks(completion_status=TaskCompletionStatus.ABORTED)
                return
            self.check_tasks()
            time.sleep(self._task_check_period)

    @collect_events
    def check_tasks(self):
        with self._controller_lock:
            self._do_check_tasks()

    def _do_check_tasks(self):
        exit_tasks = []
        retirement_contexts = {}
        with self._task_lock:
            for task in self._tasks:
                if task.completion_status is not None:
                    exit_tasks.append(task)
                    continue

                # check the task-specific exit condition
                manager = task.props[_TASK_KEY_MANAGER]
                if manager is not None:
                    if not isinstance(manager, TaskManager):
                        raise TypeError(
                            "manager in task must be an instance of TaskManager, but got {}".format(manager)
                        )
                    should_exit, exit_status = manager.check_task_exit(task)
                    self.logger.debug("should_exit: {}, exit_status: {}".format(should_exit, exit_status))
                    if should_exit:
                        task.completion_status = exit_status
                        exit_tasks.append(task)
                        continue

                # check if task timeout
                if task.timeout and time.time() - task.schedule_time >= task.timeout:
                    task.completion_status = TaskCompletionStatus.TIMEOUT
                    exit_tasks.append(task)
                    continue

                if self._simulator_broadcast_is_unreachable(task, manager):
                    task.completion_status = TaskCompletionStatus.CLIENT_DEAD
                    exit_tasks.append(task)
                    continue

                # check whether clients that the task is waiting are all dead
                dead_clients = self._get_task_dead_clients(task)
                if dead_clients:
                    self.logger.info(f"client {dead_clients} is dead - set task {task.name} to TIMEOUT")
                    task.completion_status = TaskCompletionStatus.CLIENT_DEAD
                    exit_tasks.append(task)
                    continue

            for exit_task in exit_tasks:
                exit_task.is_standing = False
                self.logger.debug(
                    "Removing task={}, completion_status={}".format(exit_task, exit_task.completion_status)
                )
                self._tasks.remove(exit_task)
                for client_task in exit_task.client_tasks:
                    self.logger.debug("Removing client_task with id={}".format(client_task.id))
                    self._remember_completed_client_task(client_task)
                    self._client_task_map.pop(client_task.id)
                prepare(
                    lambda: retirement_contexts.setdefault(id(exit_task), self._audit_retirement(exit_task, "monitor"))
                )

        # do the task exit processing outside the lock to minimize the locking time
        # and to avoid potential deadlock since the CB could schedule another task
        if len(exit_tasks) <= 0:
            return

        with self._engine.new_context() as fl_ctx:
            for exit_task in exit_tasks:
                done_context = prepare(lambda: retirement_contexts.get(id(exit_task)))
                with exit_task.cb_lock:
                    self.log_info(
                        fl_ctx, "task {} exit with status {}".format(exit_task.name, exit_task.completion_status)
                    )

                    # Clean up download transactions for this task
                    try:
                        msg_root_id = exit_task.msg_root_id
                        if msg_root_id:
                            delete_msg_root(msg_root_id)
                            self.log_debug(
                                fl_ctx,
                                f"Cleaned up download transactions for task {exit_task.name} (msg_root_id={msg_root_id})",
                            )
                    except Exception as e:
                        self.log_exception(
                            fl_ctx,
                            "error cleaning up download transactions for task {}: {}".format(
                                exit_task.name, secure_format_exception(e)
                            ),
                        )

                    if exit_task.task_done_cb is not None:
                        try:
                            exit_task.task_done_cb(task=exit_task, fl_ctx=fl_ctx)
                            prepare(lambda: record("task.done_callback.returned", context=done_context))
                        except Exception as e:
                            prepare(
                                lambda: record(
                                    "task.done_callback.error",
                                    context=done_context,
                                    reason="processing_error",
                                )
                            )
                            self.log_exception(
                                fl_ctx,
                                "processing error in task_done_cb error on task {}: {}".format(
                                    exit_task.name, secure_format_exception(e)
                                ),
                            )
                            exit_task.completion_status = TaskCompletionStatus.ERROR
                            exit_task.exception = e

                    # Clean up broadcast data copy to free memory (important for large models)
                    if hasattr(exit_task, "_broadcast_data"):
                        delattr(exit_task, "_broadcast_data")

    def _get_task_dead_clients(self, task: Task):
        """
        See whether the task is only waiting for response from a dead client
        """
        now = time.time()
        lead_time = ConfigService.get_float_var(
            name=ConfigVarName.DEAD_CLIENT_CHECK_LEAD_TIME, conf=SystemConfigs.APPLICATION_CONF, default=30.0
        )
        lead_time_elapsed = now - task.schedule_time >= lead_time
        failed = self._failed_simulator_clients
        if not lead_time_elapsed and not failed:
            return None
        simulator_broadcast = bool(failed) and isinstance(task.props[_TASK_KEY_MANAGER], BcastTaskManager)

        dead_clients = []
        for target in task.targets:
            ct = _get_client_task(target, task)
            if ct is not None:
                if ct.result_received_time is not None:
                    continue
                if failed and ct.props.get(_CLIENT_TASK_RESULT_RECEIVED):
                    return None  # The server is still processing this result.

            # either we have not sent the task to this client or we have not received response
            # is the client already dead?
            if (lead_time_elapsed or target in failed) and self.get_client_disconnect_time(target):
                # this client is dead - remember it
                dead_clients.append(target)
            else:
                # this client is still alive
                # we let the task continue its course since we still have live clients
                return None

        if dead_clients and simulator_broadcast and failed.issuperset(dead_clients):
            # A reachable broadcast keeps its response grace period or timeout.
            return None
        return dead_clients

    @staticmethod
    def _process_finished_task(task, func):
        def wrap(*args, **kwargs):
            if func:
                func(*args, **kwargs)
            task.props[_TASK_KEY_DONE] = True

        return wrap

    def wait_for_task(self, task: Task, abort_signal: Signal):
        task.props[_TASK_KEY_DONE] = False
        task.task_done_cb = self._process_finished_task(task=task, func=task.task_done_cb)
        while True:
            if task.completion_status is not None:
                break

            if abort_signal and abort_signal.triggered:
                self.cancel_task(task, fl_ctx=None, completion_status=TaskCompletionStatus.ABORTED)
                break

            task_done = task.props.get(_TASK_KEY_DONE, False)
            if task_done:
                break
            time.sleep(self._task_check_period)

    def _job_policy_violated(self):
        if not self._engine:
            return False

        with self._engine.new_context() as fl_ctx:
            clients = self._engine.get_clients()
            alive_clients = []
            dead_clients = []

            for client in clients:
                if self.get_client_disconnect_time(client.name):
                    dead_clients.append(client.name)
                else:
                    alive_clients.append(client.name)

            if not dead_clients:
                return False

            if not alive_clients:
                self.log_error(fl_ctx, f"All clients are dead: {dead_clients}")
                return True

            job_meta = fl_ctx.get_prop(FLContextKey.JOB_META)
            job = job_from_meta(job_meta)
            if len(alive_clients) < job.min_sites:
                self.log_error(fl_ctx, f"Alive clients {len(alive_clients)} < required min {job.min_sites}")
                return True

            # check required clients:
            if dead_clients and job.required_sites:
                dead_required_clients = [c for c in dead_clients if c in job.required_sites]
                if dead_required_clients:
                    self.log_error(fl_ctx, f"Required client(s) dead: {dead_required_clients}")
                    return True
            return False

    def client_is_active(self, client_name: str, reason: str, fl_ctx: FLContext):
        with self._dead_clients_lock:
            self.log_debug(fl_ctx, f"client {client_name} is active: {reason}")
            if client_name in self._dead_clients and client_name not in self._failed_simulator_clients:
                self.log_info(fl_ctx, f"Client {client_name} is removed from watch list: {reason}")
                status = self._dead_clients.pop(client_name)
                if status.disconnect_time:
                    self.log_info(fl_ctx, f"Client {client_name} is reconnected")
                    fl_ctx.set_prop(FLContextKey.RECONNECTED_CLIENT_NAME, client_name)
                    self.fire_event(EventType.CLIENT_RECONNECTED, fl_ctx)

    def get_client_disconnect_time(self, client_name: str):
        """Get the time that the client was deemed disconnected

        Args:
            client_name: name of the client

        Returns: time at which the client was deemed disconnected; or None if the client is not disconnected

        """
        status = self._dead_clients.get(client_name)
        if status:
            return status.disconnect_time
        return None
