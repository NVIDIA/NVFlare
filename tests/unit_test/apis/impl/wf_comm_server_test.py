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

import importlib
import importlib.util
import inspect
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, Task, TaskCompletionStatus, TaskPropKey
from nvflare.apis.dxo import DXO, DataKind, from_file
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReservedKey, ReturnCode, TaskResultReceipt
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.impl import bcast_manager, wf_comm_server
from nvflare.apis.impl.controller import DEFAULT_TASK_CHECK_PERIOD
from nvflare.apis.impl.task_manager import TaskCheckStatus, TaskManager
from nvflare.apis.impl.wf_comm_server import WFCommServer, _DeadClientStatus
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.server_engine_spec import ServerEngineSpec
from nvflare.apis.shareable import ReservedHeaderKey, Shareable, make_reply
from nvflare.app_common.aggregators.intime_accumulate_model_aggregator import InTimeAccumulateWeightedAggregator
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.workflows.cross_site_model_eval import CrossSiteModelEval
from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from tests.timing_utils import ManualClock, isolate_time


def _make_wf_comm(clients, dead_names, min_sites=1, required_sites=None):
    """Build a WFCommServer with mocked engine, enrolled clients, and pre-declared dead clients."""
    mock_engine = Mock(spec=ServerEngineSpec)
    ctx_mgr = FLContextManager(
        engine=mock_engine,
        identity_name="__mock_server",
        job_id="job_1",
        public_stickers={},
        private_stickers={},
    )
    fl_ctx = ctx_mgr.new_context()
    fl_ctx.set_prop(
        FLContextKey.JOB_META,
        {
            JobMetaKey.MIN_CLIENTS: min_sites,
            JobMetaKey.MANDATORY_CLIENTS: required_sites or [],
        },
    )
    mock_engine.new_context.return_value = fl_ctx
    mock_engine.get_clients.return_value = clients

    wf = WFCommServer()
    wf._engine = mock_engine
    for name in dead_names:
        status = _DeadClientStatus()
        status.disconnect_time = 1.0  # non-None → deemed disconnected
        wf._dead_clients[name] = status
    return wf


@pytest.mark.parametrize("failure", [None, "callback", "filter"])
def test_receipt_survives_processing_failure_for_active_and_retired_retries(failure):
    callback = Mock(side_effect=RuntimeError("callback failed") if failure == "callback" else None)
    client = Client("site-1", "token")
    task = Task("train", Shareable(), result_received_cb=callback)
    task.props["___mgr"] = Mock()
    client_task = ClientTask(client, task)
    wf = WFCommServer()
    wf._client_task_map[client_task.id] = client_task
    client_task.props["___job_id"] = "job-1"
    fl_ctx = FLContextManager(identity_name="server", job_id="job-1").new_context()
    fl_ctx.set_peer_context(FLContextManager(identity_name="site-1", job_id="job-1").new_context())
    result = make_reply(ReturnCode.TASK_RESULT_FILTER_ERROR) if failure == "filter" else Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client, "train", client_task.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    # Preserve callback failure's completion status: an active-map retry must
    # keep that failed outcome even before the completed task is swept.
    wf.process_submission(client, "train", client_task.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf._remember_completed_client_task(client_task)
    wf._client_task_map.pop(client_task.id)
    wf.process_submission(client, "train", client_task.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    callback.assert_called_once()


def _assignment():
    client = Client("site-1", "token")
    task = Task("train", Shareable(), result_received_cb=Mock())
    task.props["___mgr"] = Mock()
    client_task = ClientTask(client, task)
    wf = WFCommServer()
    wf.controller = Mock()
    wf._client_task_map[client_task.id] = client_task
    client_task.props["___job_id"] = "job-1"
    ctx = FLContextManager(identity_name="server", job_id="job-1").new_context()
    ctx.set_peer_context(FLContextManager(identity_name="site-1", job_id="job-1").new_context())
    ctx.set_prop(FLContextKey.TASK_NAME, "train", private=True, sticky=False)
    return wf, client_task, ctx


@pytest.mark.parametrize("attempt_id", [None, "old-attempt", ""])
def test_missing_or_stale_attempt_never_invokes_result_callback(attempt_id):
    wf, client_task, fl_ctx = _assignment()
    result = Shareable()
    if attempt_id is not None:
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED
    client_task.task.result_received_cb.assert_not_called()
    assert client_task.result is None


@pytest.mark.parametrize("completed", [False, True])
def test_conflicting_duplicate_payload_does_not_replace_first_result(completed):
    wf, client_task, fl_ctx = _assignment()
    first = Shareable({"value": "first"})
    first.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, first, fl_ctx)
    if completed:
        wf._remember_completed_client_task(client_task)
        wf._client_task_map.pop(client_task.id)
    second = Shareable({"value": "different"})
    second.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    assert not wf.check_submission(client_task.client, "train", client_task.id, second, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.process_submission(client_task.client, "train", client_task.id, second, fl_ctx)
    client_task.task.result_received_cb.assert_called_once()
    assert client_task.result is first


@pytest.mark.parametrize("return_code", [ReturnCode.EXECUTION_EXCEPTION, ReturnCode.TASK_ABORTED, "custom.failure"])
@pytest.mark.parametrize("completed", [False, True])
def test_failed_result_still_receives_receipt_on_every_retry(return_code, completed):
    wf, client_task, fl_ctx = _assignment()
    first = make_reply(return_code)
    first.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, first, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    if completed:
        wf._remember_completed_client_task(client_task)
        wf._client_task_map.pop(client_task.id)
    duplicate = make_reply(ReturnCode.OK)
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, duplicate, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    client_task.task.result_received_cb.assert_called_once()
    assert client_task.result is first


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize(
    "hook",
    [
        "manager_rc",
        "callback_rc",
        "callback_replacement_rc",
        "callback_task_error",
        "callback_clear",
        "callback_processed_value",
    ],
)
def test_application_outcome_does_not_change_receipt(hook, completed):
    wf, client_task, fl_ctx = _assignment()
    first = Shareable()
    first.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    manager = client_task.task.props["___mgr"]
    if hook == "manager_rc":
        manager.check_task_result.side_effect = lambda result, *_args: result.set_return_code(ReturnCode.TASK_ABORTED)

    def callback(**kwargs):
        current = kwargs["client_task"]
        if hook == "callback_rc":
            current.result.set_return_code(ReturnCode.TASK_ABORTED)
        elif hook == "callback_replacement_rc":
            current.result = make_reply(ReturnCode.EXECUTION_EXCEPTION)
        elif hook == "callback_task_error":
            current.task.completion_status = TaskCompletionStatus.ERROR
        elif hook == "callback_clear":
            current.result = None
        elif hook == "callback_processed_value":
            current.result = {"consumed": True}

    client_task.task.result_received_cb.side_effect = callback
    wf.process_submission(client_task.client, "train", client_task.id, first, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    if completed:
        wf._remember_completed_client_task(client_task)
        wf._client_task_map.pop(client_task.id)
    duplicate = Shareable()
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, duplicate, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    manager.check_task_result.assert_called_once()
    client_task.task.result_received_cb.assert_called_once()


@pytest.mark.parametrize("callback_result", [False, None, True])
@pytest.mark.parametrize("failure", [None, "return_code", "task_error"])
@pytest.mark.parametrize("completed", [False, True])
def test_callback_decision_does_not_change_consumed_result_receipt(callback_result, failure, completed):
    wf, assigned, fl_ctx = _assignment()
    first = Shareable()
    first.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)

    def callback(**kwargs):
        current = kwargs["client_task"]
        if failure == "return_code":
            current.result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
        elif failure == "task_error":
            current.task.completion_status = TaskCompletionStatus.ERROR
        current.result = None
        return callback_result

    assigned.task.result_received_cb.side_effect = callback
    wf.process_submission(assigned.client, "train", assigned.id, first, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    if completed:
        wf._remember_completed_client_task(assigned)
        wf._client_task_map.pop(assigned.id)
    duplicate = Shareable()
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, duplicate, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    assigned.task.result_received_cb.assert_called_once()


def test_manager_exception_is_rethrown_but_attempt_retries_do_not_repeat_side_effects():
    wf, client_task, fl_ctx = _assignment()
    error = RuntimeError("manager failed after a side effect")
    manager = client_task.task.props["___mgr"]
    manager.check_task_result.side_effect = error
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    with pytest.raises(RuntimeError, match="manager failed") as raised:
        wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    assert raised.value is error
    assert client_task.result_received_time is not None
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    manager.check_task_result.assert_called_once()
    client_task.task.result_received_cb.assert_not_called()
    assert client_task.task.completion_status is None


def test_unknown_attempt_fenced_result_cannot_use_legacy_unknown_handler():
    wf, client_task, fl_ctx = _assignment()
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", "unknown", result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()
    wf.process_submission(client_task.client, "train", "unknown", Shareable(), fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_called_once()


def _retired_assignment(task_name="train", status=TaskCompletionStatus.TIMEOUT, swept=True):
    wf, original, _ = _assignment()
    fl_ctx = FLContextManager(identity_name="server", job_id="job-1").new_context()
    fl_ctx.set_peer_context(FLContextManager(identity_name=original.client.name, job_id="job-1").new_context())
    wf._engine = Mock()
    wf._engine.new_context.return_value = fl_ctx
    wf._client_task_map.clear()
    original.task.name = task_name
    original.task.props["___mgr"].check_task_send.return_value = TaskCheckStatus.SEND
    wf._tasks = [original.task]
    _, task_id, data = wf.process_task_request(original.client, fl_ctx)
    assigned = wf._client_task_map[task_id]
    assigned.task.completion_status = status
    if swept:
        wf.check_tasks()
        assert wf.get_num_standing_tasks() == 0
    result = Shareable({"late": True})
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, data.get_task_attempt_id())
    return wf, assigned, fl_ctx, result


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("swept", [False, True])
def test_fatal_retry_cannot_replace_a_received_publication(accepted, swept):
    wf, assigned, fl_ctx = _assignment()
    assigned.task.result_received_cb.return_value = accepted
    result = Shareable({"first": True})
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    if swept:
        wf._remember_completed_client_task(assigned)
        wf._client_task_map.pop(assigned.id)
    fatal = make_reply(ReturnCode.UNSAFE_JOB)
    fatal.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    assert not wf.claim_submission(assigned.client, "train", assigned.id, fatal, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    assert assigned.result is result
    assigned.task.result_received_cb.assert_called_once()


@pytest.mark.parametrize("stage", ["active", "retired", "swept"])
@pytest.mark.parametrize("mismatch", ["client", "task", "attempt", "missing_attempt"])
def test_invalid_submission_cannot_claim_an_assignment(stage, mismatch):
    wf, assigned, fl_ctx, result = _retired_assignment(swept=stage == "swept")
    if stage == "active":
        assigned.task.completion_status = None
    client = Client("other-site", "token") if mismatch == "client" else assigned.client
    task_name = "other-task" if mismatch == "task" else "train"
    if mismatch in ("attempt", "missing_attempt"):
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, "other-attempt" if mismatch == "attempt" else None)
    assert not wf.claim_submission(client, task_name, assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED
    assert assigned.result_received_time is None
    completed = wf._completed_client_task_map.get(assigned.id)
    assert completed is None or not completed.received
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    assert wf.claim_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.finish_submission(assigned.id, fl_ctx)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    assert assigned.result is None
    assigned.task.result_received_cb.assert_not_called()
    assigned.task.props["___mgr"].check_task_result.assert_not_called()
    wf.controller.process_result_of_unknown_task.assert_not_called()


def test_unfenced_legacy_claim_does_not_fabricate_an_assignment():
    wf, assigned, fl_ctx = _assignment()
    result = Shareable()
    assert wf.claim_submission(assigned.client, "train", "unknown", result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    assert not wf._completed_client_task_map
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    assert not wf.claim_submission(assigned.client, "train", "unknown", result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("status", [TaskCompletionStatus.TIMEOUT, TaskCompletionStatus.CANCELLED])
def test_exact_first_late_assigned_result_reaches_unknown_hook_once(status, swept):
    wf, assigned, fl_ctx, result = _retired_assignment(status=status, swept=swept)
    assert wf.check_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_called_once_with(
        assigned.client, "train", assigned.id, result, fl_ctx
    )
    assigned.task.result_received_cb.assert_not_called()
    # A void legacy hook does not invent successful result admission.
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    duplicate = Shareable({"replacement": True})
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, duplicate, fl_ctx)
    if not swept:
        wf.check_tasks()
        wf.process_submission(assigned.client, "train", assigned.id, duplicate, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_called_once()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("cookie_only", [False, True])
def test_scatter_and_gather_aggregates_first_authenticated_late_result_once(swept, cookie_only):
    wf, assigned, fl_ctx, result = _retired_assignment(swept=swept)
    if cookie_only:
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, None)
        result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    controller = ScatterAndGather()
    controller._phase = AppConstants.PHASE_TRAIN
    controller._current_round = 0
    controller.fire_event = Mock()
    controller.aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHTS)
    controller.aggregator.handle_event(EventType.START_RUN, fl_ctx)
    wf.controller = controller
    DXO(DataKind.WEIGHTS, {"weight": 3.0}).update_shareable(result)
    result.set_peer_props({ReservedKey.IDENTITY_NAME: assigned.client.name})
    result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is True
    # The void late hook preserves its established behavior; it does not opt in
    # to a new admission ACK merely because aggregation accepted a contribution.
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    helper = controller.aggregator.dxo_aggregators[""].aggregation_helper
    assert helper.get_len() == 1
    DXO(DataKind.WEIGHTS, {"weight": 100.0}).update_shareable(result)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert helper.get_len() == 1
    assert helper.get_result() == {"weight": 3.0}
    assert controller.fire_event.call_count == 2


@pytest.mark.parametrize("swept", [False, True])
def test_fedavg_first_late_result_keeps_existing_unknown_hook_behavior(swept):
    wf, assigned, fl_ctx, result = _retired_assignment(swept=swept)
    controller = FedAvg(num_clients=1)
    wf.controller = controller
    # Current FedAvg's late hook publishes TRAINING_RESULT for consumers; its
    # ordinary in-time callback is reserved for a standing assignment.
    hook = Mock(wraps=controller.process_result_of_unknown_task)
    controller.process_result_of_unknown_task = hook
    DXO(DataKind.WEIGHTS, {"weight": 3.0}).update_shareable(result)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(AppConstants.TRAINING_RESULT) is result
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    retry = make_reply(ReturnCode.OK)
    retry.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, retry, fl_ctx)
    assert fl_ctx.get_prop(AppConstants.TRAINING_RESULT) is result
    hook.assert_called_once()


@pytest.mark.parametrize("task_name", [AppConstants.TASK_SUBMIT_MODEL, AppConstants.TASK_VALIDATION])
@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("cookie_only", [False, True])
def test_cross_site_model_eval_stores_exact_late_assigned_contribution_once(tmp_path, task_name, swept, cookie_only):
    wf, assigned, fl_ctx, result = _retired_assignment(task_name=task_name, swept=swept)
    if cookie_only:
        # Existing job clients echo cookies without adding an attempt header.
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, None)
        result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
        result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
    controller = CrossSiteModelEval()
    controller.fire_event = Mock()
    controller._send_validation_task = Mock()
    controller._cross_val_models_dir = str(tmp_path)
    controller._cross_val_results_dir = str(tmp_path)
    wf.controller = controller
    data = {"weight": 1.0} if task_name == AppConstants.TASK_SUBMIT_MODEL else {"accuracy": 0.8}
    kind = DataKind.WEIGHTS if task_name == AppConstants.TASK_SUBMIT_MODEL else DataKind.METRICS
    DXO(kind, data).update_shareable(result)
    result.add_cookie(AppConstants.MODEL_OWNER, "model-1")
    wf.process_submission(assigned.client, task_name, assigned.id, result, fl_ctx)
    if task_name == AppConstants.TASK_SUBMIT_MODEL:
        path = controller._client_models[assigned.client.name]
        controller._send_validation_task.assert_called_once_with(assigned.client.name, fl_ctx)
    else:
        path = controller._val_results[assigned.client.name]["model-1"]
    assert from_file(path).data == data
    saved = Path(path).read_bytes()
    DXO(kind, {"replacement": 2.0}).update_shareable(result)
    wf.process_submission(assigned.client, task_name, assigned.id, result, fl_ctx)
    assert Path(path).read_bytes() == saved
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED


@pytest.mark.parametrize(
    "mismatch", ["peer_missing", "peer_name", "peer_job", "context_job", "client", "task_name", "task_id", "attempt"]
)
def test_late_assigned_results_require_exact_authority_and_authenticated_job(mismatch):
    wf, assigned, fl_ctx, result = _retired_assignment()
    client, task_name, task_id = assigned.client, "train", assigned.id
    if mismatch == "peer_missing":
        fl_ctx.set_peer_context(None)
    elif mismatch == "peer_name":
        fl_ctx.set_peer_context(FLContextManager(identity_name="other-site", job_id="job-1").new_context())
    elif mismatch == "peer_job":
        fl_ctx.set_peer_context(FLContextManager(identity_name=client.name, job_id="other-job").new_context())
    elif mismatch == "context_job":
        fl_ctx = FLContextManager(identity_name="server", job_id="other-job").new_context()
        fl_ctx.set_peer_context(FLContextManager(identity_name=client.name, job_id="job-1").new_context())
    elif mismatch == "client":
        client = Client("other-site", "token")
    elif mismatch == "task_name":
        task_name = "other-task"
    elif mismatch == "task_id":
        task_id = "unrecognized-assignment"
    else:
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, "stale-attempt")
    wf.process_submission(client, task_name, task_id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED


@pytest.mark.parametrize("admitted", [False, True])
@pytest.mark.parametrize("failure", [None, "return_code", "exception"])
def test_late_hook_outcome_does_not_change_receipt_or_repeat_effects(admitted, failure):
    wf, assigned, fl_ctx, result = _retired_assignment()

    def hook(*_args):
        if failure == "return_code":
            result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
        elif failure == "exception":
            raise RuntimeError("late hook failed after a side effect")

    wf.controller.process_result_of_unknown_task.side_effect = hook
    if failure == "exception":
        with pytest.raises(RuntimeError, match="late hook failed"):
            wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    else:
        wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    duplicate = Shareable()
    duplicate.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    wf.process_submission(assigned.client, "train", assigned.id, duplicate, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.controller.process_result_of_unknown_task.assert_called_once()


@pytest.mark.parametrize("peer_job, context_job", [("job-1", "job-1"), ("other", "job-1"), ("job-1", "other")])
@pytest.mark.parametrize("swept", [False, True])
def test_retired_pending_assignment_task_check_requires_issued_job_and_peer(peer_job, context_job, swept):
    wf, assigned, _, result = _retired_assignment(swept=swept)
    fl_ctx = FLContextManager(identity_name="server", job_id=context_job).new_context()
    fl_ctx.set_peer_context(FLContextManager(identity_name=assigned.client.name, job_id=peer_job).new_context())
    fl_ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, result.get_task_attempt_id(), private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.TASK_NAME, "train", private=True, sticky=False)
    retired = wf.process_task_check(assigned.id, fl_ctx)
    if peer_job == context_job == "job-1":
        assert retired is not None
        assert not retired.received
    else:
        assert retired is None


def test_late_result_without_captured_issuing_job_cannot_use_unknown_hook():
    wf, assigned, fl_ctx, result = _retired_assignment()
    wf._completed_client_task_map[assigned.id].job_id = None
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED


@pytest.mark.parametrize("attempt", [None, "", "conflicting"])
def test_missing_or_conflicting_late_attempt_cannot_downgrade_issued_assignment(attempt):
    wf, assigned, fl_ctx, result = _retired_assignment()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
    if attempt == "conflicting":
        result.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, "other-attempt")
    else:
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, attempt)
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize(
    "event", [EventType.BEFORE_PROCESS_RESULT_OF_UNKNOWN_TASK, EventType.AFTER_PROCESS_RESULT_OF_UNKNOWN_TASK]
)
def test_late_event_failure_keeps_receipt_before_retries(event, swept):
    wf, assigned, fl_ctx, result = _retired_assignment(swept=swept)

    def fire(event_type, _fl_ctx):
        if event_type == event:
            raise RuntimeError("late event failed")

    wf.fire_event = Mock(side_effect=fire)
    with pytest.raises(RuntimeError, match="late event failed"):
        wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    assert wf.controller.process_result_of_unknown_task.call_count == (
        0 if event == EventType.BEFORE_PROCESS_RESULT_OF_UNKNOWN_TASK else 1
    )
    assert wf.fire_event.call_count == (1 if event == EventType.BEFORE_PROCESS_RESULT_OF_UNKNOWN_TASK else 2)


def test_retired_assignment_cache_is_bounded_and_evicted_fenced_results_stay_unrecognized(monkeypatch):
    monkeypatch.setattr("nvflare.apis.impl.wf_comm_server._COMPLETED_CLIENT_TASK_CACHE_SIZE", 2)
    wf, assigned, fl_ctx, result = _retired_assignment()
    for _ in range(2):
        other = ClientTask(assigned.client, Task("train", Shareable()))
        other.props["___job_id"] = "job-1"
        wf._remember_completed_client_task(other)
    assert len(wf._completed_client_task_map) == 2
    assert assigned.id not in wf._completed_client_task_map
    wf.process_submission(assigned.client, "train", assigned.id, result, fl_ctx)
    wf.controller.process_result_of_unknown_task.assert_not_called()


@pytest.mark.parametrize("capacity", [1, 2, 10000, 0, -1])
def test_retired_assignment_history_capacity_comes_from_application_config(monkeypatch, capacity):
    wf, _, ctx = _assignment()
    ctx.set_prop(ReservedKey.ENGINE, Mock(spec=ServerEngineSpec), private=True, sticky=False)

    def configured(name, conf, default):
        assert name == "task_result_history_size"
        assert default == 10000
        return capacity

    monkeypatch.setattr("nvflare.apis.impl.wf_comm_server.ConfigService.get_int_var", configured)
    wf._task_monitor = Mock()
    if capacity <= 0:
        with pytest.raises(ValueError, match="must be positive"):
            wf.initialize_run(ctx)
        wf._task_monitor.start.assert_not_called()
    else:
        wf.initialize_run(ctx)
        assert wf._completed_client_task_cache_size == capacity
        wf._task_monitor.start.assert_called_once()


def test_receipt_claim_does_not_finish_workflow_until_processing_finishes():
    wf, assigned, ctx = _assignment()
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
    assert wf.claim_submission(assigned.client, "train", assigned.id, result, ctx)
    assert assigned.result_received_time is None
    assert ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.process_submission(assigned.client, "train", assigned.id, result, ctx)
    assert assigned.result_received_time is not None
    assigned.task.result_received_cb.assert_called_once()


def test_server_resend_preserves_authority_issued_attempt_identity():
    wf, client_task, fl_ctx = _assignment()
    wf._client_task_map.clear()
    wf._tasks = [client_task.task]
    client_task.task.props["___mgr"].check_task_send.return_value = TaskCheckStatus.SEND
    _, first_id, first_data = wf.process_task_request(client_task.client, fl_ctx)
    _, resend_id, resend_data = wf.process_task_request(client_task.client, fl_ctx)
    assert first_id == resend_id
    assert first_data.get_task_attempt_id() == resend_data.get_task_attempt_id()
    assert first_data.get_header(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED) is True
    assert first_id != first_data.get_task_attempt_id()
    assert len(client_task.task.client_tasks) == 1


@pytest.mark.parametrize("forwarded_header", [False, True])
def test_forwarded_result_data_rebinds_assignment_cookies_without_mutating_source(forwarded_header):
    wf, client_task, fl_ctx = _assignment()
    forwarded = Shareable({"model": "forwarded"})
    forwarded.add_cookie(ReservedHeaderKey.TASK_ID, "prior-task")
    forwarded.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, "prior-attempt")
    forwarded.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED, True)
    forwarded.add_cookie("application-cookie", "preserved")
    if forwarded_header:
        forwarded.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, "prior-attempt")
    client_task.task.data = forwarded
    client_task.task.props["___mgr"].check_task_send.return_value = TaskCheckStatus.SEND
    wf._client_task_map.clear()
    wf._tasks = [client_task.task]

    _, first_id, first_data = wf.process_task_request(client_task.client, fl_ctx)
    _, second_id, second_data = wf.process_task_request(Client("site-2", "token-2"), fl_ctx)
    _, resend_id, resend_data = wf.process_task_request(client_task.client, fl_ctx)

    for task_id, data in ((first_id, first_data), (second_id, second_data), (resend_id, resend_data)):
        assigned = wf._client_task_map[task_id]
        # ServerRunner reads this before GetTaskCommand can stamp wire cookies.
        assert data.get_task_attempt_id() == assigned.attempt_id
        assert data.get_cookie(ReservedHeaderKey.TASK_ID) == task_id
        assert data.get_cookie(ReservedHeaderKey.TASK_ATTEMPT_REQUIRED) is True
        assert data.get_cookie("application-cookie") == "preserved"
        assert data["model"] == "forwarded"
    assert first_id != second_id
    assert first_data.get_task_attempt_id() != second_data.get_task_attempt_id()
    assert resend_id == first_id
    assert resend_data.get_task_attempt_id() == first_data.get_task_attempt_id()
    assert forwarded.get_task_attempt_id() == "prior-attempt"
    assert forwarded.get_cookie(ReservedHeaderKey.TASK_ID) == "prior-task"
    assert forwarded.get_cookie("application-cookie") == "preserved"

    # Rebinding outbound task data must not normalize a forged incoming result.
    forged = Shareable()
    forged.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, first_data.get_task_attempt_id())
    forged.add_cookie(ReservedHeaderKey.TASK_ATTEMPT_ID, "prior-attempt")
    first_assignment = wf._client_task_map[first_id]
    wf.process_submission(first_assignment.client, "train", first_id, forged, fl_ctx)
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.TASK_CLOSED
    first_assignment.task.result_received_cb.assert_not_called()


@pytest.mark.parametrize("stage", ["active", "retired", "swept"])
@pytest.mark.parametrize("received", [False, True])
@pytest.mark.parametrize("task_name", ["train", "other"])
def test_task_check_exposes_receipt_without_leaking_private_marker(stage, received, task_name, monkeypatch):
    # A private marker rename must not change the public readiness contract.
    monkeypatch.setattr("nvflare.apis.impl.wf_comm_server._CLIENT_TASK_RESULT_RECEIVED", "renamed-private-receipt")
    wf, assigned, ctx = _assignment()
    if received:
        result = Shareable()
        result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, assigned.attempt_id)
        assert wf.claim_submission(assigned.client, "train", assigned.id, result, ctx)
        wf.finish_submission(assigned.id, ctx)
    if stage != "active":
        assigned.task.completion_status = TaskCompletionStatus.TIMEOUT
    if stage == "swept":
        wf._remember_completed_client_task(assigned)
        wf._client_task_map.pop(assigned.id)
    ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, assigned.attempt_id, private=True, sticky=False)
    ctx.set_prop(FLContextKey.TASK_NAME, task_name, private=True, sticky=False)
    record = wf.process_task_check(assigned.id, ctx)
    if task_name == "train":
        assert record is not None
        expected = TaskResultReceipt.RECEIVED if received else TaskResultReceipt.RETRY
    else:
        assert record is None
        expected = TaskResultReceipt.TASK_CLOSED
    assert ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == expected


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("peer_name, correct_attempt", [("site-1", True), ("site-2", True), ("site-1", False)])
def test_attempt_task_check_requires_matching_peer_and_supports_lost_ack(completed, peer_name, correct_attempt):
    wf, client_task, fl_ctx = _assignment()
    if completed:
        client_task.result_received_time = 1.0
        client_task.props["___result_received"] = True
        wf._remember_completed_client_task(client_task)
        wf._client_task_map.pop(client_task.id)
    peer = FLContextManager(identity_name=peer_name, job_id="job-1").new_context()
    fl_ctx.set_peer_context(peer)
    fl_ctx.set_prop(
        FLContextKey.TASK_ATTEMPT_ID, client_task.attempt_id if correct_attempt else "stale", private=True, sticky=False
    )
    assert bool(wf.process_task_check(client_task.id, fl_ctx)) is (peer_name == "site-1" and correct_attempt)
    fl_ctx.set_prop(FLContextKey.TASK_ATTEMPT_ID, None, private=True, sticky=False)
    assert bool(wf.process_task_check(client_task.id, fl_ctx)) is (not completed)


class TestJobPolicyViolated:
    def test_alive_below_min_sites_aborts(self):
        """min_sites=2, 2 enrolled, 1 dead → alive=1 < min_sites=2 → abort."""
        clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
        wf = _make_wf_comm(clients, dead_names=["site-1"], min_sites=2)
        assert wf._job_policy_violated() is True

    def test_non_required_dead_client_no_abort(self):
        """min_sites=1, 2 enrolled, 1 non-required dead → alive=1 >= min_sites=1, not required → no abort."""
        clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
        wf = _make_wf_comm(clients, dead_names=["site-1"], min_sites=1, required_sites=[])
        assert wf._job_policy_violated() is False

    def test_required_dead_client_aborts(self):
        """min_sites=1, 2 enrolled, 1 required dead → required client is dead → abort."""
        clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
        wf = _make_wf_comm(clients, dead_names=["site-1"], min_sites=1, required_sites=["site-1"])
        assert wf._job_policy_violated() is True


@pytest.mark.parametrize("controller_args, expected_period", [({"task_check_period": 0.05}, 0.05), ({}, 0.2)])
def test_wait_for_task_polls_at_controller_task_check_period(monkeypatch, controller_args, expected_period):
    controller = ScatterAndGather(**controller_args)
    communicator = WFCommServer()
    controller.set_communicator(communicator)
    task = Task(name="train", data=Shareable())
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        task.completion_status = TaskCompletionStatus.OK

    monkeypatch.setattr("nvflare.apis.impl.wf_comm_server.time", SimpleNamespace(sleep=fake_sleep))
    communicator.wait_for_task(task, abort_signal=None)

    assert sleeps == [expected_period]


@pytest.mark.parametrize("period", [0, -1, float("nan"), float("inf"), True, "0.2", None])
def test_invalid_task_check_period_is_rejected(period):
    with pytest.raises((TypeError, ValueError), match="task_check_period"):
        WFCommServer(task_check_period=period)
    communicator = WFCommServer(task_check_period=0.05)
    with pytest.raises((TypeError, ValueError), match="task_check_period"):
        communicator.task_check_period = period
    assert communicator.task_check_period == 0.05


@pytest.mark.parametrize(
    "elapsed, task_exit, late, expected_status",
    [
        (0.5, (False, TaskCompletionStatus.IGNORED), False, None),
        (1.25, (False, TaskCompletionStatus.IGNORED), True, TaskCompletionStatus.TIMEOUT),
        (1.25, (True, TaskCompletionStatus.OK), True, TaskCompletionStatus.OK),
    ],
)
def test_result_after_task_deadline_is_late_before_monitor_scan(elapsed, task_exit, late, expected_status):
    wf, client_task, fl_ctx = _assignment()
    task = client_task.task
    task.timeout = 1
    task.schedule_time = time.time() - elapsed
    task.props["___mgr"] = Mock(spec=TaskManager)
    task.props["___mgr"].check_task_exit.return_value = task_exit
    wf._tasks = [task]
    wf._engine = Mock()
    wf._engine.new_context.return_value = fl_ctx
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    # Only the monitor completes the task.
    assert task.completion_status is None
    if late:
        task.result_received_cb.assert_not_called()
        wf.controller.process_result_of_unknown_task.assert_called_once()
        assert client_task.result_received_time is None
    else:
        task.result_received_cb.assert_called_once()
        wf.controller.process_result_of_unknown_task.assert_not_called()
    wf.check_tasks()
    assert task.completion_status == expected_status


def test_duplicate_after_deadline_keeps_completed_task_ok():
    wf, client_task, fl_ctx = _assignment()
    task = client_task.task
    task.timeout = 1
    task.schedule_time = time.time() - 0.5
    task.props["___mgr"] = Mock(spec=TaskManager)
    task.props["___mgr"].check_task_exit.return_value = (False, TaskCompletionStatus.IGNORED)
    wf._tasks = [task]
    wf._engine = Mock()
    wf._engine.new_context.return_value = fl_ctx
    result = Shareable()
    result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, client_task.attempt_id)
    wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    # The deadline passes with every result in, before the monitor scans; then a duplicate arrives.
    task.schedule_time = time.time() - 1.25
    task.props["___mgr"].check_task_exit.return_value = (True, TaskCompletionStatus.OK)
    wf.process_submission(client_task.client, "train", client_task.id, result, fl_ctx)
    assert task.completion_status is None
    task.result_received_cb.assert_called_once()
    assert fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
    wf.check_tasks()
    assert task.completion_status == TaskCompletionStatus.OK


@pytest.mark.parametrize("first_reply_late", [False, True])
def test_task_done_cb_runs_before_finalize_after_a_post_deadline_submission(first_reply_late):
    client = Client("site-1", "tok-1")
    wf = _make_wf_comm([client], dead_names=[])
    wf.controller = Mock()
    fl_ctx = wf._engine.new_context()
    task_done_cb = Mock()
    task = Task("train", Shareable(), timeout=1, task_done_cb=task_done_cb)
    wf.broadcast(task, fl_ctx, targets=["site-1"], min_responses=1)
    name, task_id, data = wf.process_task_request(client, fl_ctx)
    fl_ctx.set_peer_context(FLContextManager(identity_name="site-1", job_id="job_1").new_context())
    reply = Shareable()
    reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, data.get_task_attempt_id())
    if not first_reply_late:
        wf.process_submission(client, name, task_id, reply, fl_ctx)
    task.schedule_time = time.time() - 1.25
    # A reply (the first, or a duplicate) arrives after the deadline, before the monitor scans.
    wf.process_submission(client, name, task_id, reply, fl_ctx)

    waiter = threading.Thread(target=wf.wait_for_task, args=(task, None), daemon=True)
    waiter.start()
    waiter.join(timeout=3 * wf.task_check_period)
    assert waiter.is_alive(), "wait_for_task returned before the monitor completed the task"

    wf.check_tasks()
    waiter.join(timeout=5)
    assert not waiter.is_alive()
    wf.finalize_run(fl_ctx)
    task_done_cb.assert_called_once()
    expected = TaskCompletionStatus.TIMEOUT if first_reply_late else TaskCompletionStatus.OK
    assert task.completion_status == expected


def test_first_result_after_deadline_is_late_when_minimum_is_met():
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[])
    wf.controller = Mock()
    fl_ctx = wf._engine.new_context()
    task = Task("train", Shareable(), timeout=1, result_received_cb=Mock(), task_done_cb=Mock())
    wf.broadcast(task, fl_ctx, min_responses=1)
    replies = []
    for client in clients:
        name, task_id, data = wf.process_task_request(client, fl_ctx)
        reply = Shareable()
        reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, data.get_task_attempt_id())
        replies.append((client, name, task_id, reply))
    fl_ctx.set_peer_context(FLContextManager(identity_name="site-1", job_id="job_1").new_context())
    wf.process_submission(*replies[0], fl_ctx)
    # The minimum is met; site-2's first result arrives after the deadline, before the monitor scans.
    task.schedule_time = time.time() - 1.25
    fl_ctx.set_peer_context(FLContextManager(identity_name="site-2", job_id="job_1").new_context())
    wf.process_submission(*replies[1], fl_ctx)
    task.result_received_cb.assert_called_once()
    wf.controller.process_result_of_unknown_task.assert_called_once()
    wf.check_tasks()
    assert task.completion_status == TaskCompletionStatus.OK
    task.task_done_cb.assert_called_once()


def test_result_claimed_before_deadline_stays_on_time_when_task_expires_during_filtering():
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[])
    wf.controller = Mock()
    fl_ctx = wf._engine.new_context()
    task = Task("train", Shareable(), timeout=1, result_received_cb=Mock(), task_done_cb=Mock())
    wf.broadcast(task, fl_ctx, min_responses=1)
    submissions = []
    for client in clients:
        name, task_id, data = wf.process_task_request(client, fl_ctx)
        reply = Shareable()
        reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, data.get_task_attempt_id())
        ctx = fl_ctx.clone()
        ctx.set_peer_context(FLContextManager(identity_name=client.name, job_id="job_1").new_context())
        submissions.append(((client, name, task_id, reply), ctx))
    # site-1's result is claimed before the deadline; while its filters run, site-2's result arrives late.
    assert wf.claim_submission(*submissions[0][0], submissions[0][1])
    task.schedule_time = time.time() - 1.25
    wf.process_submission(*submissions[1][0], submissions[1][1])
    wf.controller.process_result_of_unknown_task.assert_called_once()
    wf.process_submission(*submissions[0][0], submissions[0][1])
    task.result_received_cb.assert_called_once()
    assert wf.controller.process_result_of_unknown_task.call_count == 1
    wf.check_tasks()
    assert task.completion_status == TaskCompletionStatus.OK
    task.task_done_cb.assert_called_once()


@pytest.mark.parametrize(
    "module, class_name",
    [
        ("nvflare.app_common.workflows.scatter_and_gather", "ScatterAndGather"),
        ("nvflare.app_common.workflows.scatter_and_gather_scaffold", "ScatterAndGatherScaffold"),
        ("nvflare.app_common.workflows.cyclic_ctl", "CyclicController"),
        ("nvflare.app_common.workflows.base_model_controller", "BaseModelController"),
        ("nvflare.app_common.workflows.cross_site_model_eval", "CrossSiteModelEval"),
        ("nvflare.app_common.workflows.global_model_eval", "GlobalModelEval"),
        ("nvflare.app_opt.he.cross_site_model_eval", "HECrossSiteModelEval"),
        ("nvflare.edge.controllers.sage", "ScatterAndGatherForEdge"),
        ("nvflare.app_common.ccwf.swarm_server_ctl", "SwarmServerController"),
        ("nvflare.app_common.ccwf.cyclic_server_ctl", "CyclicServerController"),
        ("nvflare.app_common.ccwf.cse_server_ctl", "CrossSiteEvalServerController"),
    ],
)
def test_builtin_controllers_default_to_shared_task_check_period(module, class_name):
    if module.startswith("nvflare.app_opt.he.") and importlib.util.find_spec("tenseal") is None:
        with patch.dict(sys.modules, {"tenseal": Mock()}):
            controller_class = getattr(importlib.import_module(module), class_name)
    else:
        controller_class = getattr(importlib.import_module(module), class_name)
    default = inspect.signature(controller_class.__init__).parameters["task_check_period"].default
    assert default == DEFAULT_TASK_CHECK_PERIOD


@pytest.mark.parametrize(
    "minimum, failed_has_result, timeout, unreachable",
    [
        (2, False, 0, True),
        (0, False, 0, True),
        (1, False, 0, False),
        (2, True, 0, False),
        (3, True, 0, False),
        (2, False, 60, False),
    ],
)
def test_simulator_broadcast_quorum_counts_received_results(minimum, failed_has_result, timeout, unreachable):
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[])
    fl_ctx = wf._engine.new_context()
    fl_ctx.set_prop(FLContextKey.FAILED_SIMULATOR_CLIENTS, frozenset({"site-1"}))
    wf._simulate_mode = True
    task = Task("train", Shareable(), timeout=timeout)
    wf.broadcast(task, fl_ctx, min_responses=minimum)
    if failed_has_result:
        completed = ClientTask(clients[0], task)
        completed.result_received_time = 1.0
        task.client_tasks.append(completed)
        wf._client_task_map[completed.id] = completed

    wf._check_dead_clients()
    wf.check_tasks()

    assert wf.get_client_disconnect_time("site-1") is not None
    assert task.completion_status == (TaskCompletionStatus.CLIENT_DEAD if unreachable else None)


def test_simulator_monitor_retires_only_the_unreachable_broadcast(monkeypatch):
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[], min_sites=1)
    fl_ctx = wf._engine.new_context()
    optional = Task("optional", Shareable(), task_done_cb=Mock())
    required = Task("required", Shareable())
    wf.broadcast(optional, fl_ctx, targets=["site-1"])
    wf.broadcast(required, fl_ctx, targets=["site-2"])
    wf._simulate_mode = True
    fl_ctx.set_prop(FLContextKey.FAILED_SIMULATOR_CLIENTS, frozenset({"site-1"}))
    clock = isolate_time(monkeypatch, wf_comm_server)
    clock.sleep = lambda _: setattr(wf, "_all_done", True)
    panic = Mock()
    monkeypatch.setattr(wf, "system_panic", panic)

    wf._monitor_tasks()

    panic.assert_not_called()
    assert optional.completion_status == TaskCompletionStatus.CLIENT_DEAD
    optional.task_done_cb.assert_called_once_with(task=optional, fl_ctx=fl_ctx)
    assert wf.get_num_standing_tasks() == 1
    assert required.completion_status is None
    name, task_id, data = wf.process_task_request(clients[1], fl_ctx)
    assert name == required.name
    reply = Shareable()
    reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, data.get_task_attempt_id())
    wf.process_submission(clients[1], name, task_id, reply, fl_ctx)
    wf.check_tasks()
    assert required.completion_status == TaskCompletionStatus.OK
    assert wf.get_num_standing_tasks() == 0


@pytest.mark.parametrize("dispatch", ["broadcast", "send", "relay"])
def test_simulator_monitor_keeps_claimed_result_until_filtering_finishes(monkeypatch, dispatch):
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[], min_sites=1)
    fl_ctx = wf._engine.new_context()
    wf._simulate_mode = True
    task = Task("train", Shareable(), result_received_cb=Mock())
    if dispatch == "broadcast":
        wf.broadcast(task, fl_ctx, min_responses=2)
        replying_clients = list(reversed(clients))
    else:
        getattr(wf, dispatch)(task, fl_ctx, targets=["site-1"])
        replying_clients = clients[:1]

    submissions = []
    for client in replying_clients:
        name, task_id, data = wf.process_task_request(client, fl_ctx)
        assert name == task.name
        reply = Shareable()
        reply.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, data.get_task_attempt_id())
        submissions.append((client, name, task_id, reply, fl_ctx))
    filtering = submissions[-1]
    for received in submissions[:-1]:
        wf.process_submission(*received)
    assert wf.claim_submission(*filtering)
    assert task.last_client_task_map["site-1"].result_received_time is None

    fl_ctx.set_prop(FLContextKey.FAILED_SIMULATOR_CLIENTS, frozenset({"site-1"}))
    clock = isolate_time(monkeypatch, wf_comm_server)
    clock.sleep = lambda _: setattr(wf, "_all_done", True)
    panic = Mock()
    monkeypatch.setattr(wf, "system_panic", panic)
    wf._monitor_tasks()

    panic.assert_not_called()
    assert task.completion_status is None
    assert task.result_received_cb.call_count == len(submissions) - 1
    wf.process_submission(*filtering)
    wf.check_tasks()
    assert task.completion_status == TaskCompletionStatus.OK
    assert task.result_received_cb.call_count == len(submissions)


def test_simulator_abort_also_unblocks_late_task_without_an_abort_signal(monkeypatch):
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[], min_sites=2)
    fl_ctx = wf._engine.new_context()
    fl_ctx.set_prop(FLContextKey.FAILED_SIMULATOR_CLIENTS, frozenset({"site-1"}))
    wf._simulate_mode = True
    clock = isolate_time(monkeypatch, wf_comm_server)
    clock.sleep = Mock(side_effect=AssertionError("task waited after the simulator monitor stopped"))
    monkeypatch.setattr(wf, "system_panic", Mock())
    wf._monitor_tasks()

    task = Task("train", Shareable())
    wf.broadcast_and_wait(task, fl_ctx)

    assert task.completion_status == TaskCompletionStatus.ABORTED
    assert not task.is_standing
    assert not wf._tasks


@pytest.mark.parametrize("timeout", [0, 60])
def test_simulator_broadcast_keeps_grace_period_after_reaching_quorum(monkeypatch, timeout):
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[])
    fl_ctx = wf._engine.new_context()
    fl_ctx.set_prop(FLContextKey.FAILED_SIMULATOR_CLIENTS, frozenset({"site-1"}))
    wf._simulate_mode = True
    clock = ManualClock()
    monkeypatch.setattr(wf_comm_server, "time", clock)
    monkeypatch.setattr(bcast_manager, "time", clock)
    task = Task("train", Shareable(), timeout=timeout)
    wf.broadcast(task, fl_ctx, min_responses=1, wait_time_after_min_received=10)
    completed = ClientTask(clients[1], task)
    completed.result_received_time = clock.time()
    task.client_tasks.append(completed)
    wf._client_task_map[completed.id] = completed

    wf._check_dead_clients()
    wf.check_tasks()
    assert task.completion_status is None

    clock.advance(10)
    wf.check_tasks()
    assert task.completion_status == TaskCompletionStatus.OK


def test_simulator_client_failure_survives_workflow_transition_and_delayed_activity():
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    first = _make_wf_comm(clients, dead_names=[])
    fl_ctx = first._engine.new_context()
    fl_ctx.set_prop(FLContextKey.SIMULATE_MODE, True)
    fl_ctx.set_prop(FLContextKey.FAILED_SIMULATOR_CLIENTS, frozenset({"site-1"}))
    second = WFCommServer()

    for wf in (first, second):
        with patch.object(wf._task_monitor, "start"):
            wf.initialize_run(fl_ctx)
        wf._check_dead_clients()
        disconnected = wf.get_client_disconnect_time("site-1")
        assert disconnected is not None
        wf.client_is_active("site-1", "queued task check", fl_ctx)
        wf._check_dead_clients()
        assert wf.get_client_disconnect_time("site-1") == disconnected


@pytest.mark.parametrize("share_tensors", [None, False, 1])
def test_broadcast_isolates_torch_tensor_mutation_by_default(share_tensors):
    torch = pytest.importorskip("torch")
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[])
    fl_ctx = wf._engine.new_context()

    weight = torch.tensor([1.0], dtype=torch.float32)
    shared = DXO(data_kind=DataKind.WEIGHTS, data={"w": weight}).to_shareable()
    props = None if share_tensors is None else {TaskPropKey.SHARE_BROADCAST_TENSORS: share_tensors}
    task = Task("train", shared, props=props)
    wf.broadcast(task, fl_ctx, targets=clients, min_responses=2)

    _, _, data1 = wf.process_task_request(clients[0], fl_ctx)
    assert data1["DXO"]["data"]["w"].item() == 1.0
    weight.add_(10)
    _, _, data2 = wf.process_task_request(clients[1], fl_ctx)

    assert data1["DXO"]["data"]["w"].item() == 1.0
    assert data2["DXO"]["data"]["w"].item() == 1.0
    assert data1["DXO"]["data"]["w"].data_ptr() != weight.data_ptr()
    assert data2["DXO"]["data"]["w"].data_ptr() != weight.data_ptr()


def test_broadcast_preserves_torch_tensor_storage_and_isolates_headers_and_containers():
    torch = pytest.importorskip("torch")
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[])
    fl_ctx = wf._engine.new_context()

    weight = torch.arange(16, dtype=torch.float32)
    param = torch.nn.Parameter(torch.ones(8, dtype=torch.float32), requires_grad=True)
    listed = torch.full((4,), 2.0, dtype=torch.float32)
    tupled = torch.full((4,), 3.0, dtype=torch.float32)
    shared = DXO(
        data_kind=DataKind.WEIGHTS,
        data={"w": weight, "p": param, "list": [listed], "tuple": (tupled,)},
        meta={"tags": ["init"], "nested": {"k": 1}},
    ).to_shareable()
    shared.set_header("custom", "orig")
    shared.add_cookie("c", "orig_cookie")

    task = Task("train", shared, props={TaskPropKey.SHARE_BROADCAST_TENSORS: True})
    wf.broadcast(task, fl_ctx, targets=clients, min_responses=2)

    _, _, data1 = wf.process_task_request(clients[0], fl_ctx)
    task.data["DXO"]["meta"]["tags"].append("mutated_after_first_send")
    task.data["DXO"]["meta"]["nested"]["k"] = 99
    _, _, data2 = wf.process_task_request(clients[1], fl_ctx)

    for data in (data1, data2):
        assert data["DXO"]["data"]["w"].data_ptr() == weight.data_ptr()
        assert data["DXO"]["data"]["p"].data_ptr() == param.data_ptr()
        assert data["DXO"]["data"]["list"][0].data_ptr() == listed.data_ptr()
        assert data["DXO"]["data"]["tuple"][0].data_ptr() == tupled.data_ptr()
        assert data["DXO"]["data"]["w"] is weight
        assert data["DXO"]["data"]["p"] is param

    data1.set_header("custom", "client1")
    data1.add_cookie("c", "cookie1")
    data1["top_level"] = "only_client1"

    assert data2.get_header("custom") == "orig"
    assert data2.get_cookie("c") == "orig_cookie"
    assert "top_level" not in data2
    assert task.data.get_header("custom") == "orig"
    assert task.data.get_cookie("c") == "orig_cookie"
    assert "top_level" not in task.data

    assert data1["DXO"]["meta"]["tags"] == ["init"]
    assert data2["DXO"]["meta"]["tags"] == ["init"]
    assert data1["DXO"]["meta"]["nested"]["k"] == 1
    assert data2["DXO"]["meta"]["nested"]["k"] == 1
    assert data1["DXO"]["data"] is not task.data["DXO"]["data"]
    assert data1["DXO"]["data"]["list"] is not task.data["DXO"]["data"]["list"]


def test_broadcast_handles_cyclic_containers_and_still_deepcopies_numpy():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[])
    fl_ctx = wf._engine.new_context()

    weight = torch.arange(8, dtype=torch.float32)
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    cycle = {}
    cycle["self"] = cycle
    cycle["w"] = weight
    data = Shareable({"cycle": cycle, "arr": arr})

    task = Task("train", data, props={TaskPropKey.SHARE_BROADCAST_TENSORS: True})
    wf.broadcast(task, fl_ctx, targets=clients, min_responses=2)

    _, _, data1 = wf.process_task_request(clients[0], fl_ctx)
    arr[0] = 999.0
    _, _, data2 = wf.process_task_request(clients[1], fl_ctx)

    assert data1["cycle"]["self"] is data1["cycle"]
    assert data1["cycle"]["w"] is weight
    assert data2["cycle"]["w"].data_ptr() == weight.data_ptr()
    assert data1["arr"][0] == 1.0
    assert data2["arr"][0] == 1.0


@pytest.mark.parametrize("stub_torch", [None, SimpleNamespace(Tensor=object())])
def test_broadcast_fallback_without_real_torch_module(monkeypatch, stub_torch):
    if stub_torch is None:
        monkeypatch.delitem(sys.modules, "torch", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "torch", stub_torch)

    clients = [Client("site-1", "tok-1"), Client("site-2", "tok-2")]
    wf = _make_wf_comm(clients, dead_names=[])
    fl_ctx = wf._engine.new_context()

    data = Shareable({"nested": {"items": [1, 2]}})
    task = Task("train", data, props={TaskPropKey.SHARE_BROADCAST_TENSORS: True})
    wf.broadcast(task, fl_ctx, targets=clients, min_responses=2)

    _, _, data1 = wf.process_task_request(clients[0], fl_ctx)
    data["nested"]["items"].append(3)
    _, _, data2 = wf.process_task_request(clients[1], fl_ctx)

    if stub_torch is None:
        assert "torch" not in sys.modules
    assert data1["nested"] is not data["nested"]
    assert data1["nested"]["items"] == [1, 2]
    assert data2["nested"]["items"] == [1, 2]


def test_deepcopy_broadcast_data_skips_scalars_in_cycle_guard():
    pytest.importorskip("torch")
    import tracemalloc

    from nvflare.apis.impl.wf_comm_server import _deepcopy_broadcast_data

    data = [float(i) for i in range(200_000)]
    tracemalloc.start()
    try:
        copied = _deepcopy_broadcast_data(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert copied == data
    assert copied is not data
    assert peak < 4 * 1024 * 1024
