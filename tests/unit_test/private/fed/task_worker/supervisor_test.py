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


import errno
import json
import os
import signal
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.fl_constant import ReturnCode, TaskResultReceipt
from nvflare.apis.shareable import Shareable
from nvflare.apis.task_launcher_spec import TaskExecutionInterrupted, TaskLaunchError, TaskSettlementError
from nvflare.private.fed.resource_stats import task_rollup
from nvflare.private.fed.task_worker import protocol
from nvflare.private.fed.task_worker import supervisor as supervisor_module
from nvflare.private.fed.task_worker.artifacts import FileTaskArtifactStore, IncompleteTaskArtifactError
from nvflare.private.fed.task_worker.protocol import read_bootstrap
from nvflare.private.fed.task_worker.supervisor import TaskSupervisor, TaskSupervisorOptions
from tests.task_supervisor_test_utils import RUNNING, SETTLED, UNSETTLED, _attempt, _payload, _records
from tests.timing_utils import isolate_time


@pytest.fixture
def polling(tmp_path, monkeypatch):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    state = SimpleNamespace(
        supervisor=supervisor, attempt=attempt, handle=handle, now=100.0, waits=[], reads=0, on_wait=None
    )
    clock = isolate_time(monkeypatch, protocol, supervisor_module)
    monkeypatch.setattr(clock, "monotonic", lambda: state.now)

    def advance(seconds):
        state.now += seconds

    def wait(seconds):
        # A broken retry window must fail promptly with a controlled clock.
        assert len(state.waits) < 200
        state.waits.append(seconds)
        advance(seconds)
        if state.on_wait:
            state.on_wait()

    monkeypatch.setattr(clock, "sleep", advance)
    original_wait = supervisor._wait

    def controlled_wait(owned, *args, **kwargs):
        monkeypatch.setattr(owned.cancel_requested, "wait", wait)
        return original_wait(owned, *args, **kwargs)

    monkeypatch.setattr(supervisor, "_wait", controlled_wait)
    return state


def test_poll_read_grace_recovers_after_the_fixed_open_retry_window(polling, tmp_path, monkeypatch):
    marker = tmp_path / "progress"
    marker.write_bytes(b"progress")
    real_open = os.open

    def transient_open(name, flags, *args, **kwargs):
        if name == marker.name:
            polling.reads += 1
            assert polling.reads < 200
            if polling.now < 100.6:
                raise BlockingIOError(errno.EAGAIN, "try again", name)
        return real_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(protocol.os, "open", transient_open)

    def deadline_provider():
        with protocol._open_regular(str(marker)) as stream:
            assert stream.read() == b"progress"

    polling.attempt["deadline_provider"] = deadline_provider
    assert polling.supervisor.run(**polling.attempt).result["value"] == 2
    assert polling.now >= 100.6
    assert len(polling.waits) >= 2
    polling.handle.cancel.assert_not_called()
    polling.attempt["launcher"].launch_task.assert_called_once()


@pytest.mark.parametrize("grace", [0, 0.5, 30.0])
@pytest.mark.parametrize("path", ["progress", "completion"])
def test_poll_read_grace_expires_even_when_other_reads_succeed(polling, grace, path):
    error = BlockingIOError(errno.EAGAIN, "still unavailable", path)

    def unreadable(*args):
        polling.reads += 1
        polling.now += 0.25
        raise error

    if path == "progress":
        polling.attempt["deadline_provider"] = unreadable
    else:
        polling.attempt["deadline_provider"] = Mock(return_value=None)
        polling.attempt["store"].read_completion = Mock(side_effect=unreadable)
        polling.attempt["launcher"].completion_requires_settlement = False
        polling.attempt["launcher"].cleanup_owned_by_parent = True
        polling.handle.poll.return_value = RUNNING
    polling.attempt["options"] = TaskSupervisorOptions(poll_read_retry_timeout=grace)
    with pytest.raises(BlockingIOError) as raised:
        polling.supervisor.run(**polling.attempt)
    assert raised.value is error
    assert grace <= polling.now - 100 < grace + 0.3
    assert bool(polling.waits) is (grace > 0)
    polling.handle.cancel.assert_called_once()


@pytest.mark.parametrize("deadline", ["worker", "result"])
def test_poll_read_grace_cannot_extend_known_execution_deadlines(polling, deadline):
    def deadline_provider():
        polling.reads += 1
        if polling.reads == 1:
            return 100.6 if deadline == "result" else None
        polling.now += 0.25
        raise BlockingIOError(errno.EAGAIN, "unreadable progress")

    polling.attempt["deadline_provider"] = deadline_provider
    polling.handle.poll.return_value = RUNNING
    polling.attempt["options"] = TaskSupervisorOptions(worker_timeout=0.6 if deadline == "worker" else None)
    with pytest.raises(TimeoutError, match="task worker timed out"):
        polling.supervisor.run(**polling.attempt)
    assert 100.6 <= polling.now < 100.9
    polling.handle.poll.assert_called_once()
    polling.handle.cancel.assert_called_once()


def test_poll_read_grace_does_not_start_another_read_after_expiry(polling):
    error = BlockingIOError(errno.EAGAIN, "unreadable progress")

    def deadline_provider():
        polling.reads += 1
        if polling.reads == 1:
            polling.now += 0.25
            raise error

    polling.attempt["deadline_provider"] = deadline_provider
    polling.attempt["options"] = TaskSupervisorOptions(poll_read_retry_timeout=0.3)
    with pytest.raises(BlockingIOError) as raised:
        polling.supervisor.run(**polling.attempt)
    assert raised.value is error
    assert polling.reads == 1
    assert polling.now == pytest.approx(100.3)


@pytest.mark.parametrize("deadline", ["worker", "result"])
@pytest.mark.parametrize("completion_state", ["readable", "missing", "busy"])
def test_completion_available_after_slow_scheduler_poll_crosses_deadline(polling, deadline, completion_state):
    attempt, handle = polling.attempt, polling.handle
    attempt["launcher"].completion_requires_settlement = False
    attempt["launcher"].cleanup_owned_by_parent = True
    attempt["options"] = TaskSupervisorOptions(worker_timeout=0.5 if deadline == "worker" else None)
    attempt["deadline_provider"] = lambda: 100.5 if deadline == "result" else None
    handle.result_received = Mock()
    completion = Path(attempt["store"].attempt_dir(attempt["bootstrap"].identity), "completion.json")
    if completion_state == "busy":
        attempt["store"].read_completion = Mock(side_effect=BlockingIOError(errno.EAGAIN, "completion is busy"))

    def slow_poll():
        assert completion.is_file()
        if completion_state == "missing":
            completion.unlink()
        polling.now += 0.7
        return RUNNING

    handle.poll.side_effect = slow_poll
    if completion_state == "readable":
        assert polling.supervisor.run(**attempt).result["value"] == 2
        handle.result_received.assert_called_once()
        handle.cancel.assert_not_called()
    else:
        with pytest.raises(TimeoutError, match="task worker timed out"):
            polling.supervisor.run(**attempt)
        handle.result_received.assert_not_called()
        handle.cancel.assert_called_once()
    handle.poll.assert_called_once()
    assert polling.now > 100.5


@pytest.mark.parametrize("deadline", ["worker", "result"])
def test_readable_completion_recovered_near_execution_deadline_is_preserved(polling, deadline):
    store = polling.attempt["store"]
    read_completion = store.read_completion

    def observed_completion(identity):
        polling.reads += 1
        polling.now += 0.25
        if polling.reads == 1:
            raise BlockingIOError(errno.EAGAIN, "completion temporarily unreadable")
        return read_completion(identity)

    store.read_completion = observed_completion
    polling.attempt["launcher"].completion_requires_settlement = False
    polling.attempt["launcher"].cleanup_owned_by_parent = True
    polling.attempt["deadline_provider"] = lambda: 100.4 if deadline == "result" else None
    polling.attempt["options"] = TaskSupervisorOptions(worker_timeout=0.4 if deadline == "worker" else None)
    polling.handle.poll.return_value = RUNNING
    polling.handle.result_received = Mock()
    assert polling.supervisor.run(**polling.attempt).result["value"] == 2
    assert polling.reads >= 2
    assert polling.now > 100.4
    polling.handle.result_received.assert_called_once()
    polling.handle.cancel.assert_not_called()


@pytest.mark.parametrize("grace", [0, 30.0])
def test_abort_is_observed_during_an_unreadable_poll(polling, grace):
    def deadline_provider():
        polling.reads += 1
        polling.now += 0.25
        if polling.reads == 2:
            polling.attempt["abort_signal"].trigger(True)
            raise BlockingIOError(errno.EAGAIN, "unreadable progress")

    polling.attempt["deadline_provider"] = deadline_provider
    polling.attempt["options"] = TaskSupervisorOptions(poll_read_retry_timeout=grace)
    polling.handle.poll.return_value = RUNNING
    assert polling.supervisor.run(**polling.attempt).aborted
    assert polling.reads == 2
    polling.handle.cancel.assert_called_once()
    assert polling.now < 101


def test_abort_between_read_retries_does_not_wait_for_the_grace_period(polling):
    def deadline_provider():
        polling.reads += 1
        polling.now += 0.25
        raise BlockingIOError(errno.EAGAIN, "unreadable progress")

    polling.attempt["deadline_provider"] = deadline_provider
    polling.on_wait = lambda: polling.attempt["abort_signal"].trigger(True)
    assert polling.supervisor.run(**polling.attempt).aborted
    assert polling.reads == 1
    assert len(polling.waits) == 1
    polling.handle.cancel.assert_called_once()
    assert polling.now < 100.4


def test_successful_polling_pass_resets_the_read_grace_period(polling):
    def deadline_provider():
        polling.reads += 1
        polling.now += 0.25
        if polling.reads in (1, 3):
            raise BlockingIOError(errno.EAGAIN, "unreadable progress")

    polling.attempt["deadline_provider"] = deadline_provider
    polling.attempt["options"] = TaskSupervisorOptions(poll_read_retry_timeout=0.5)
    polling.handle.poll.side_effect = [RUNNING, UNSETTLED]
    assert polling.supervisor.run(**polling.attempt).result["value"] == 2
    assert polling.reads == 4
    assert polling.now > 101
    polling.handle.cancel.assert_not_called()


@pytest.mark.parametrize("failure", [PermissionError(errno.EACCES, "denied"), ValueError("invalid marker")])
def test_poll_read_grace_does_not_hide_permanent_errors(polling, failure):
    polling.attempt["deadline_provider"] = Mock(side_effect=failure)
    with pytest.raises(type(failure)) as raised:
        polling.supervisor.run(**polling.attempt)
    assert raised.value is failure
    assert not polling.waits
    polling.attempt["deadline_provider"].assert_called_once()
    polling.handle.cancel.assert_called_once()


def test_launcher_poll_errors_do_not_use_the_filesystem_grace_period(polling):
    error = BlockingIOError(errno.EAGAIN, "launcher unavailable")
    polling.handle.poll.side_effect = error
    with pytest.raises(BlockingIOError) as raised:
        polling.supervisor.run(**polling.attempt)
    assert raised.value is error
    assert not polling.waits
    polling.handle.poll.assert_called_once()


@pytest.mark.parametrize("settlement", ["timeout", "settled"])
def test_completion_read_can_retry_after_a_settlement_wait(polling, settlement):
    store = polling.attempt["store"]
    read_completion = store.read_completion

    def observed_completion(identity):
        polling.reads += 1
        if polling.reads == 1:
            raise IncompleteTaskArtifactError("not yet published") from FileNotFoundError()
        if polling.reads == 2:
            polling.now += 0.25
            raise BlockingIOError(errno.EAGAIN, "completion temporarily unreadable")
        return read_completion(identity)

    store.read_completion = observed_completion
    polling.attempt["launcher"].completion_requires_settlement = False
    polling.attempt["launcher"].cleanup_owned_by_parent = True
    polling.handle.result_received = Mock()
    polling.attempt["options"] = TaskSupervisorOptions(poll_read_retry_timeout=0.5)

    def settle(**kwargs):
        # Work before the first failing read must not consume its grace period.
        polling.now += 1
        if settlement == "timeout":
            raise TimeoutError("accounting unavailable")
        return SETTLED

    polling.handle.wait_for_settlement.side_effect = settle
    assert polling.supervisor.run(**polling.attempt).result["value"] == 2
    assert polling.waits
    assert not polling.supervisor.settlement_unconfirmed
    polling.handle.result_received.assert_called_once()
    polling.handle.cancel.assert_not_called()
    if settlement == "timeout":
        polling.handle.poll.assert_called_once()


@pytest.mark.parametrize("grace", [0, 0.3, 0.5, 30.0])
@pytest.mark.parametrize("failure", ["timeout", "settlement", "other"])
def test_completion_read_retries_preserve_settlement_failure(polling, grace, failure):
    errors = {
        "timeout": TimeoutError("original settlement timeout"),
        "settlement": TaskSettlementError("original settlement failure", UNSETTLED),
        "other": RuntimeError("original scheduler failure"),
    }
    error = errors[failure]
    cause = RuntimeError("native cleanup failed") if failure == "settlement" else None
    if cause is not None:
        error.__cause__ = cause
    after_settlement = False

    def poll():
        nonlocal after_settlement
        after_settlement = False
        return UNSETTLED

    def settle(*, timeout):
        nonlocal after_settlement
        polling.now += timeout
        after_settlement = True
        raise error

    def read_completion(identity):
        polling.reads += 1
        assert polling.reads < 200
        if not after_settlement:
            raise IncompleteTaskArtifactError("not yet published") from FileNotFoundError()
        polling.now += 0.25
        raise BlockingIOError(errno.EAGAIN, "completion temporarily unreadable")

    polling.attempt["store"].read_completion = read_completion
    polling.attempt["launcher"].completion_requires_settlement = False
    polling.attempt["launcher"].cleanup_owned_by_parent = True
    polling.attempt["options"] = TaskSupervisorOptions(poll_read_retry_timeout=grace)
    polling.handle.poll.side_effect = poll
    polling.handle.wait_for_settlement.side_effect = settle
    with pytest.raises(type(error)) as raised:
        polling.supervisor.run(**polling.attempt)
    assert raised.value is error
    assert raised.value.__suppress_context__
    assert raised.value.__cause__ is cause
    assert 110 + grace <= polling.now < 110 + grace + 0.3
    polling.handle.poll.assert_called_once()
    polling.handle.wait_for_settlement.assert_called_once_with(timeout=10.0)
    assert polling.handle.cancel.call_count == (0 if failure == "settlement" else 1)
    assert polling.supervisor.settlement_unconfirmed is (failure == "settlement")
    assert polling.supervisor.owns_execution is (failure == "settlement")
    failed = [record for record in _records(polling.attempt) if record["event"] == "failed"]
    assert failed[-1]["error_type"] == type(error).__name__
    assert failed[-1]["message"] == str(error)


@pytest.mark.parametrize("outcome", ["missing", "abort", "worker_timeout", "result_timeout"])
def test_completion_retry_after_settlement_failure_respects_missing_abort_and_deadlines(polling, outcome):
    error = TimeoutError("original settlement timeout")

    def read_completion(identity):
        polling.reads += 1
        if polling.reads == 1 or (outcome == "missing" and polling.reads >= 3):
            raise IncompleteTaskArtifactError("not yet published") from FileNotFoundError()
        polling.now += 0.25
        raise BlockingIOError(errno.EAGAIN, "completion temporarily unreadable")

    def settle(*, timeout):
        polling.now += 1
        raise error

    def on_wait():
        if outcome == "abort":
            polling.attempt["abort_signal"].trigger(True)
        elif outcome.endswith("timeout"):
            polling.now = 102.0

    polling.attempt["store"].read_completion = read_completion
    polling.attempt["launcher"].completion_requires_settlement = False
    polling.attempt["launcher"].cleanup_owned_by_parent = True
    polling.attempt["options"] = TaskSupervisorOptions(worker_timeout=2 if outcome == "worker_timeout" else None)
    if outcome == "result_timeout":
        polling.attempt["deadline_provider"] = lambda: 102.0
    polling.handle.wait_for_settlement.side_effect = settle
    polling.on_wait = on_wait
    if outcome == "abort":
        assert polling.supervisor.run(**polling.attempt).aborted
    else:
        with pytest.raises(TimeoutError) as raised:
            polling.supervisor.run(**polling.attempt)
        if outcome == "missing":
            assert raised.value is error
        else:
            assert str(raised.value) == "task worker timed out"
    assert polling.handle.poll.call_count == (2 if outcome == "missing" else 1)
    polling.handle.wait_for_settlement.assert_called_once()
    polling.handle.cancel.assert_called_once()
    assert len(polling.waits) == 1
    assert not polling.supervisor.owns_execution
    assert not polling.supervisor.settlement_unconfirmed


@pytest.mark.parametrize("failure", ["timeout", "settlement"])
@pytest.mark.parametrize("outcome", ["abort", "worker_timeout", "result_timeout"])
@pytest.mark.parametrize("stage", ["read", "poll"])
def test_missing_completion_retry_rechecks_abort_and_deadlines(polling, failure, outcome, stage):
    error = (
        TimeoutError("original settlement timeout")
        if failure == "timeout"
        else TaskSettlementError("original settlement failure", UNSETTLED)
    )

    def arrive():
        if outcome == "abort":
            polling.attempt["abort_signal"].trigger(True)
        else:
            polling.now = 101.0

    def read_completion(identity):
        polling.reads += 1
        assert polling.reads <= 4
        if polling.reads == 2:
            raise BlockingIOError(errno.EAGAIN, "completion temporarily unreadable")
        if polling.reads == 3 and stage == "read":
            arrive()
        raise IncompleteTaskArtifactError("not yet published") from FileNotFoundError()

    def poll():
        if polling.reads == 3 and stage == "poll":
            arrive()
        return UNSETTLED

    polling.attempt["store"].read_completion = read_completion
    polling.attempt["launcher"].completion_requires_settlement = False
    polling.attempt["launcher"].cleanup_owned_by_parent = True
    polling.attempt["options"] = TaskSupervisorOptions(worker_timeout=1 if outcome == "worker_timeout" else None)
    if outcome == "result_timeout":
        polling.attempt["deadline_provider"] = lambda: 101.0
    polling.handle.poll.side_effect = poll
    polling.handle.wait_for_settlement.side_effect = error
    if outcome == "abort":
        assert polling.supervisor.run(**polling.attempt).aborted
    else:
        with pytest.raises(TimeoutError, match="task worker timed out"):
            polling.supervisor.run(**polling.attempt)
    assert polling.reads == (3 if stage == "read" else 4)
    assert polling.handle.poll.call_count == (1 if stage == "read" else 2)
    polling.handle.wait_for_settlement.assert_called_once()
    polling.handle.cancel.assert_called_once()
    assert not polling.supervisor.owns_execution
    assert not polling.supervisor.settlement_unconfirmed


@pytest.mark.parametrize("state", ["PREEMPTED", "TIMEOUT", "FAILED", "cancelled", "unconfirmed"])
def test_settlement_observed_after_completion_read_retry_preserves_recovery(polling, state):
    status = replace(
        SETTLED,
        exit_code=137,
        retryable=state != "FAILED",
        failure_reason=state,
        cancel_requested=state == "cancelled",
        settled=state != "unconfirmed",
    )
    error = TimeoutError("accounting is still catching up")
    launch = polling.attempt["launcher"].launch_task.side_effect

    def missing_completion(request):
        handle = launch(request)
        (_payload(polling.attempt).parent / "completion.json").unlink()
        return handle

    read_completion = polling.attempt["store"].read_completion

    def transient_completion(identity):
        polling.reads += 1
        if polling.reads == 2:
            raise BlockingIOError(errno.EAGAIN, "completion temporarily unreadable")
        return read_completion(identity)

    polling.attempt["store"].read_completion = transient_completion
    polling.attempt["launcher"].completion_requires_settlement = False
    polling.attempt["launcher"].cleanup_owned_by_parent = True
    polling.attempt["launcher"].launch_task.side_effect = missing_completion
    polling.handle.poll.side_effect = [UNSETTLED, status]
    polling.handle.wait_for_settlement.side_effect = error
    expected = (
        TimeoutError
        if state == "unconfirmed"
        else TaskExecutionInterrupted if state in ("PREEMPTED", "TIMEOUT") else IncompleteTaskArtifactError
    )
    with pytest.raises(expected) as raised:
        polling.supervisor.run(**polling.attempt)
    if state == "unconfirmed":
        assert raised.value is error
        polling.handle.cancel.assert_called_once()
    else:
        polling.handle.cancel.assert_not_called()
    assert polling.handle.poll.call_count == 2
    polling.handle.wait_for_settlement.assert_called_once()
    assert not polling.supervisor.owns_execution
    assert not polling.supervisor.settlement_unconfirmed


@pytest.mark.parametrize("retry", ["available", "busy_available", "busy_missing"])
def test_completion_published_during_settlement_recheck_is_preserved(polling, retry):
    error = TimeoutError("accounting is still catching up")
    launch = polling.attempt["launcher"].launch_task.side_effect
    completion = _payload(polling.attempt).parent / "completion.json"
    saved = []

    def delay_completion(request):
        handle = launch(request)
        saved.append(completion.read_bytes())
        completion.unlink()
        return handle

    def poll():
        if polling.reads == 3:
            completion.write_bytes(saved[0])
        return UNSETTLED

    read_completion = polling.attempt["store"].read_completion

    def transient_completion(identity):
        polling.reads += 1
        assert polling.reads <= 6
        if polling.reads == 2 or (polling.reads == 4 and retry != "available"):
            raise BlockingIOError(errno.EAGAIN, "completion temporarily unreadable")
        if polling.reads == 5 and retry == "busy_missing":
            completion.unlink()
        return read_completion(identity)

    polling.attempt["store"].read_completion = transient_completion
    polling.attempt["launcher"].completion_requires_settlement = False
    polling.attempt["launcher"].cleanup_owned_by_parent = True
    polling.attempt["launcher"].launch_task.side_effect = delay_completion
    polling.attempt["options"] = TaskSupervisorOptions(poll_read_retry_timeout=0.5)
    polling.handle.poll.side_effect = poll
    polling.handle.wait_for_settlement.side_effect = [error, SETTLED]
    polling.handle.result_received = Mock()
    if retry == "busy_missing":
        with pytest.raises(TimeoutError) as raised:
            polling.supervisor.run(**polling.attempt)
        assert raised.value is error
        polling.handle.cancel.assert_called_once()
        polling.handle.wait_for_settlement.assert_called_once()
    else:
        assert polling.supervisor.run(**polling.attempt).result["value"] == 2
        polling.handle.cancel.assert_not_called()
        polling.handle.result_received.assert_called_once()
        assert polling.handle.wait_for_settlement.call_count == 2  # Includes the normal parent cleanup handoff.
    assert polling.handle.poll.call_count == 2
    assert len(polling.waits) == (1 if retry == "available" else 2)
    assert not polling.supervisor.owns_execution
    assert not polling.supervisor.settlement_unconfirmed


@pytest.mark.parametrize("deadline", ["worker", "result"])
@pytest.mark.parametrize("settlement", ["timeout", "settled"])
def test_completion_published_during_deadline_shortened_settlement_is_preserved(polling, deadline, settlement):
    attempt, handle = polling.attempt, polling.handle
    attempt["launcher"].completion_requires_settlement = False
    attempt["launcher"].cleanup_owned_by_parent = True
    attempt["options"] = TaskSupervisorOptions(worker_timeout=1.0 if deadline == "worker" else None)
    attempt["deadline_provider"] = lambda: 101.0 if deadline == "result" else None
    handle.result_received = Mock()
    launch = attempt["launcher"].launch_task.side_effect
    completion = Path(attempt["store"].attempt_dir(attempt["bootstrap"].identity), "completion.json")
    saved = []

    def delay_completion(request):
        result = launch(request)
        saved.append(completion.read_bytes())
        completion.unlink()
        return result

    waits = []

    def settle(*, timeout):
        waits.append(timeout)
        if len(waits) == 1:
            assert timeout == pytest.approx(0.1)
            assert not completion.exists()
            polling.now = 100.95
            completion.write_bytes(saved[0])
            polling.now = 101.0
            if settlement == "timeout":
                raise TimeoutError("settlement wait reached execution deadline")
            return SETTLED
        return UNSETTLED if settlement == "timeout" else SETTLED

    attempt["launcher"].launch_task.side_effect = delay_completion
    handle.poll.side_effect = [RUNNING, UNSETTLED]
    polling.on_wait = lambda: setattr(polling, "now", 100.9)
    handle.wait_for_settlement.side_effect = settle
    outcome = polling.supervisor.run(**attempt)
    assert outcome.result["value"] == 2
    assert not outcome.aborted
    assert len(waits) == 2  # Initial settlement wait, then CP-owned cleanup handoff.
    handle.result_received.assert_called_once()
    handle.cancel.assert_not_called()
    assert not polling.supervisor.settlement_unconfirmed
    assert not polling.supervisor.owns_execution
    assert polling.supervisor.read_saved_result(outcome.identity)["value"] == 2


@pytest.mark.parametrize("outcome", ["result", "worker_timeout", "result_timeout", "abort"])
def test_transient_deadline_read_preserves_result_timeout_and_cancellation(tmp_path, monkeypatch, outcome):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    marker = tmp_path / "progress"
    marker.write_bytes(b"progress")
    now, opens = [100.0], []
    clock = isolate_time(monkeypatch, protocol, supervisor_module)
    monkeypatch.setattr(clock, "monotonic", lambda: now[0])

    def sleep(seconds):
        assert len(opens) < 100
        now[0] += seconds
        if outcome == "abort":
            attempt["abort_signal"].trigger(True)

    monkeypatch.setattr(clock, "sleep", sleep)
    real_open = os.open

    def transient_open(name, flags, *args, **kwargs):
        if name == marker.name:
            opens.append(name)
            if len(opens) == 1:
                raise BlockingIOError(errno.EAGAIN, "try again", name)
        return real_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(protocol.os, "open", transient_open)

    def deadline_provider():
        with protocol._open_regular(str(marker)) as stream:
            assert stream.read() == b"progress"
        return 100.005 if outcome == "result_timeout" else None

    attempt["deadline_provider"] = deadline_provider
    if outcome == "worker_timeout":
        attempt["options"] = TaskSupervisorOptions(worker_timeout=0.005)
    if outcome.endswith("timeout"):
        with pytest.raises(TimeoutError, match="task worker timed out"):
            supervisor.run(**attempt)
    else:
        result = supervisor.run(**attempt)
        assert result.aborted == (outcome == "abort")
        if outcome == "result":
            assert result.result["value"] == 2
    assert len(opens) == 2
    attempt["launcher"].launch_task.assert_called_once()
    if outcome == "result":
        handle.cancel.assert_not_called()
    else:
        handle.cancel.assert_called_once()
        handle.poll.assert_not_called()


def test_resources_register_before_launch_and_fold_once_before_result_receipts(tmp_path):
    reducer = Mock(register=Mock(return_value=True))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, _ = _attempt(tmp_path)
    launch = attempt["launcher"].launch_task.side_effect
    read_result = attempt["store"].read_result
    record = {"cpu_consumed": {"cpu_seconds": 2}}

    def with_resources(identity):
        result, completion = read_result(identity)
        return result, replace(completion, diagnostics={"resource_stats": record})

    attempt["store"].read_result = Mock(side_effect=with_resources)

    def checked_launch(request):
        reducer.register.assert_called_once_with(attempt["bootstrap"].identity)
        return launch(request)

    attempt["launcher"].launch_task.side_effect = checked_launch
    outcome = supervisor.run(**attempt)
    reducer.settle.assert_called_once_with(outcome.identity, record, started=True, settled=True)
    assert supervisor.read_saved_result(outcome.identity)["value"] == 2
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    supervisor.end_run()
    assert reducer.settle.call_count == 1


def test_statistics_memory_budget_disables_reporting_without_blocking_the_next_task(tmp_path, monkeypatch):
    monkeypatch.setattr(task_rollup, "_MAX_SCOPES", 1)
    reducer = task_rollup.TaskResourceReducer()
    supervisor = TaskSupervisor(resource_reducer=reducer)
    first, _ = _attempt(tmp_path)
    assert supervisor.run(**first).result["value"] == 2

    second, _ = _attempt(tmp_path, attempt_id="attempt-2")
    launch = second["launcher"].launch_task.side_effect

    def without_reporting(request):
        assert not read_bootstrap(request.argv[-1]).resource_reporting
        return launch(request)

    second["launcher"].launch_task.side_effect = without_reporting
    assert supervisor.run(**second).result["value"] == 2
    second["launcher"].launch_task.assert_called_once()
    assert len(reducer._scopes) == 1


def test_resource_collection_failure_cannot_invalidate_a_valid_result(tmp_path):
    reducer = Mock(register=Mock(side_effect=OSError("statistics unavailable")))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, _ = _attempt(tmp_path)
    outcome = supervisor.run(**attempt)
    assert outcome.result["value"] == 2
    reducer.mark_incomplete.assert_called_once_with()
    reducer.settle.assert_not_called()


def test_unreadable_training_result_leaves_statistics_gap(tmp_path):
    reducer = Mock(register=Mock(return_value=True))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, _ = _attempt(tmp_path)
    attempt["store"].read_result = Mock(side_effect=ValueError("bad training payload"))
    with pytest.raises(ValueError, match="bad training payload"):
        supervisor.run(**attempt)
    reducer.settle.assert_called_once_with(attempt["bootstrap"].identity, None, started=True, settled=True)


@pytest.mark.parametrize("diagnostics", [None, [], {"resource_stats": 42}])
def test_malformed_failure_statistics_preserve_the_training_error(tmp_path, diagnostics):
    reducer = task_rollup.TaskResourceReducer()
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, _ = _attempt(tmp_path)
    attempt["store"].read_result = Mock(side_effect=IncompleteTaskArtifactError("no result"))
    attempt["store"].read_failure = Mock(
        return_value={"error_type": "ValueError", "message": "training failed", "diagnostics": diagnostics}
    )
    with pytest.raises(RuntimeError, match="ValueError: training failed"):
        supervisor.run(**attempt)
    assert not supervisor.owns_execution
    assert reducer.snapshot()["cpu_consumed"]["status"] == "unavailable"


def test_accepted_launch_failure_folds_only_after_normal_owner_cancels(tmp_path):
    reducer = Mock(register=Mock(return_value=True))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, handle = _attempt(tmp_path)

    def launch_error(request):
        handle.request = request
        raise TaskLaunchError("post-spawn failure", handle)

    attempt["launcher"].launch_task.side_effect = launch_error
    with pytest.raises(TaskLaunchError, match="post-spawn failure"):
        supervisor.run(**attempt)
    handle.cancel.assert_called_once_with()
    reducer.settle.assert_called_once_with(attempt["bootstrap"].identity, None, started=True, settled=True)


def test_ambiguous_launch_error_is_not_reported_as_observed_zero_work(tmp_path):
    reducer = Mock(register=Mock(return_value=True))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, _ = _attempt(tmp_path)
    attempt["launcher"].launch_task.side_effect = OSError("lost launch response")
    with pytest.raises(OSError, match="lost launch response"):
        supervisor.run(**attempt)
    reducer.settle.assert_called_once_with(attempt["bootstrap"].identity, None, started=None, settled=False)


def test_late_cleanup_proof_folds_resources_without_clearing_the_runtime_fence(tmp_path):
    reducer = Mock(register=Mock(return_value=True))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, handle = _attempt(tmp_path)

    def aborted_launch(request):
        handle.request = request
        attempt["abort_signal"].trigger(True)
        return handle

    attempt["launcher"].launch_task.side_effect = aborted_launch
    handle.cancel.side_effect = [TaskSettlementError("still alive", UNSETTLED), SETTLED]
    with pytest.raises(TaskSettlementError, match="still alive"):
        supervisor.run(**attempt)
    reducer.settle.assert_called_once_with(attempt["bootstrap"].identity, None, started=True, settled=False)
    supervisor.end_run()
    assert reducer.settle.call_count == 2
    assert reducer.settle.call_args.kwargs == {"started": True, "settled": True}
    assert supervisor.settlement_unconfirmed


def test_cancelled_staging_is_known_never_started_not_a_missing_worker(tmp_path):
    reducer = Mock(register=Mock(return_value=True))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, _ = _attempt(tmp_path)
    make_request = attempt["request_factory"]

    def cancel_before_launch(identity, path):
        request = make_request(identity, path)
        attempt["abort_signal"].trigger(True)
        return request

    attempt["request_factory"] = cancel_before_launch
    assert supervisor.run(**attempt).aborted
    attempt["launcher"].launch_task.assert_not_called()
    reducer.settle.assert_called_once_with(attempt["bootstrap"].identity, None, started=False, settled=False)


@pytest.mark.parametrize("cleanup", ["timeout", "unsettled", "error", "settled"])
def test_parent_owned_completion_survives_unconfirmed_cleanup(tmp_path, cleanup):
    reducer = Mock(register=Mock(return_value=True))
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, handle = _attempt(tmp_path)
    attempt["launcher"].completion_requires_settlement = False
    attempt["launcher"].cleanup_owned_by_parent = True
    handle.result_received = Mock()
    if cleanup == "timeout":
        handle.wait_for_settlement.side_effect = TimeoutError("accounting unavailable")
    elif cleanup == "error":
        handle.wait_for_settlement.side_effect = RuntimeError("controller unavailable")
    else:
        handle.wait_for_settlement.return_value = SETTLED if cleanup == "settled" else UNSETTLED

    outcome = supervisor.run(**attempt, options=TaskSupervisorOptions(settlement_timeout=0.01))

    assert outcome.result["value"] == 2
    assert not outcome.aborted
    assert outcome.execution_status.settled is (cleanup == "settled")
    reducer.settle.assert_called_once_with(
        attempt["bootstrap"].identity, None, started=True, settled=cleanup == "settled"
    )
    assert not supervisor.settlement_unconfirmed
    assert not supervisor.owns_execution
    handle.result_received.assert_called_once_with()
    handle.wait_for_settlement.assert_called_once_with(timeout=0.01)
    assert supervisor.read_saved_result(outcome.identity)["value"] == 2
    issues = supervisor.take_issues()
    assert bool(issues) is (cleanup != "settled")
    if issues:
        assert all(level == "warning" and handle.execution_id in message for level, message in issues)
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    assert _payload(attempt).exists() is (cleanup != "settled")
    second, next_handle = _attempt(tmp_path, attempt_id="attempt-2")
    second["launcher"].completion_requires_settlement = False
    second["launcher"].cleanup_owned_by_parent = True
    next_handle.result_received = Mock()
    assert supervisor.run(**second).result["value"] == 2
    supervisor.end_run()
    handle.cancel.assert_not_called()


def test_parent_owned_result_requires_verified_payload_before_cleanup_handoff(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    attempt["launcher"].completion_requires_settlement = False
    attempt["launcher"].cleanup_owned_by_parent = True
    handle.result_received = Mock()
    launch = attempt["launcher"].launch_task.side_effect

    def corrupt(request):
        result = launch(request)
        _payload(attempt).write_bytes(b"corrupt")
        return result

    attempt["launcher"].launch_task.side_effect = corrupt
    with pytest.raises((ValueError, IncompleteTaskArtifactError)):
        supervisor.run(**attempt)
    handle.result_received.assert_not_called()


def test_completion_published_during_cleanup_wait_preserves_the_result(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    attempt["launcher"].completion_requires_settlement = False
    attempt["launcher"].cleanup_owned_by_parent = True
    handle.result_received = Mock()
    launch = attempt["launcher"].launch_task.side_effect
    saved = []
    path = Path(attempt["store"].attempt_dir(attempt["bootstrap"].identity), "completion.json")

    def delay_completion(request):
        result = launch(request)
        saved.append(path.read_bytes())
        path.unlink()
        return result

    def complete_during_wait(**kwargs):
        path.write_bytes(saved[0])
        raise TimeoutError("accounting is unavailable after completion")

    attempt["launcher"].launch_task.side_effect = delay_completion
    handle.wait_for_settlement.side_effect = complete_during_wait
    assert supervisor.run(**attempt).result["value"] == 2
    assert not supervisor.settlement_unconfirmed
    handle.result_received.assert_called_once_with()


def test_lost_result_acknowledgement_does_not_fail_verified_completion(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    attempt["launcher"].completion_requires_settlement = False
    attempt["launcher"].cleanup_owned_by_parent = True
    handle.result_received = Mock(side_effect=TimeoutError("reply lost"))
    handle.wait_for_settlement.side_effect = TimeoutError("cleanup unavailable")
    outcome = supervisor.run(**attempt)
    assert outcome.result["value"] == 2
    assert not supervisor.owns_execution and not supervisor.settlement_unconfirmed
    assert supervisor.read_saved_result(outcome.identity)["value"] == 2
    assert all(level == "warning" for level, _ in supervisor.take_issues())


def test_completion_before_cleanup_requires_parent_ownership_before_launch(tmp_path):
    attempt, _ = _attempt(tmp_path)
    attempt["launcher"].completion_requires_settlement = False
    with pytest.raises(ValueError, match="parent cleanup owner"):
        TaskSupervisor().run(**attempt)
    attempt["launcher"].launch_task.assert_not_called()


@pytest.mark.parametrize("fault", ["none", "payload", "completion", "released", "unknown"])
def test_saved_result_requires_the_original_retained_validated_completion(tmp_path, fault):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    outcome = supervisor.run(**attempt)
    identity = outcome.identity
    if fault == "payload":
        _payload(attempt).write_bytes(b"corrupt")
    elif fault == "completion":
        path = _payload(attempt).parent / "completion.json"
        record = json.loads(path.read_text())
        record["worker_pid"] += 1
        path.write_text(json.dumps(record))
    elif fault == "released":
        supervisor.record_receipt(identity, TaskResultReceipt.RECEIVED)
    elif fault == "unknown":
        identity = replace(identity, task_name="other")
    if fault == "none":
        assert supervisor.read_saved_result(identity)["value"] == 2
    else:
        with pytest.raises((RuntimeError, ValueError)):
            supervisor.read_saved_result(identity)
    assert attempt["launcher"].launch_task.call_count == 1


def test_worker_failure_reports_original_type_message_and_diagnostics(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)

    def fail(request):
        handle.request = request
        attempt["store"].record_failure(
            attempt["bootstrap"].identity,
            worker_pid=os.getpid(),
            worker_ppid=os.getppid(),
            started_at=1,
            failed_at=2,
            error_type="ValueError",
            message="trainer rejected its input",
        )
        return handle

    attempt["launcher"].launch_task.side_effect = fail
    handle.wait_for_settlement.return_value = replace(SETTLED, exit_code=1, retryable=True)
    with pytest.raises(RuntimeError, match="ValueError: trainer rejected its input.*diagnostics:"):
        supervisor.run(**attempt)
    assert (_payload(attempt).parent / "failure.json").exists()


@pytest.mark.parametrize(
    "case", ["timeout", "explicit_abort", "scheduler_cancel", "rank_error", "nonretryable", "unsettled"]
)
def test_trainer_signal_record_requires_settled_scheduler_interruption(tmp_path, case):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    identity = attempt["bootstrap"].identity
    store = attempt["store"]
    attempt["launcher"].completion_requires_settlement = False
    attempt["launcher"].cleanup_owned_by_parent = True
    status = replace(
        SETTLED,
        exit_code=1,
        failure_reason="Slurm task 34: FAILED" if case == "nonretryable" else "Slurm task 34: TIMEOUT",
        retryable=case != "nonretryable",
        cancel_requested=case == "scheduler_cancel",
        settled=case != "unsettled",
    )
    error_type, message = (
        ("RuntimeError", "external task trainer group failed (exit code 7)")
        if case == "rank_error"
        else ("TaskTrainerTerminationRequested", "external task trainer was cancelled")
    )

    def launch(request):
        handle.request = request
        store.stage_result(identity, Shareable({"value": 2}))
        store.record_failure(
            identity,
            worker_pid=os.getpid(),
            worker_ppid=os.getppid(),
            started_at=1,
            failed_at=2,
            error_type=error_type,
            message=message,
        )
        return handle

    attempt["launcher"].launch_task.side_effect = launch
    handle.wait_for_settlement.return_value = status
    if case == "explicit_abort":
        read_failure = store.read_failure

        def abort_during_read(identity):
            attempt["abort_signal"].trigger(True)
            return read_failure(identity)

        store.read_failure = Mock(side_effect=abort_during_read)
        assert supervisor.run(**attempt).aborted
    elif case == "timeout":
        with pytest.raises(TaskExecutionInterrupted, match="Slurm task 34: TIMEOUT"):
            supervisor.run(**attempt)
    elif case == "unsettled":
        with pytest.raises(TaskSettlementError, match="settlement is unconfirmed"):
            supervisor.run(**attempt)
    else:
        with pytest.raises(RuntimeError, match=f"{error_type}: external task trainer") as raised:
            supervisor.run(**attempt)
        assert type(raised.value) is RuntimeError

    handle.wait_for_settlement.assert_called_once()
    handle.cancel.assert_not_called()
    assert supervisor.settlement_unconfirmed == (case == "unsettled")
    assert not (_payload(attempt).parent / "completion.json").exists()
    assert (_payload(attempt).parent / "failure.json").exists()


def test_native_rejection_without_worker_artifacts_reports_scheduler_reason(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)

    def reject(request):
        handle.request = request
        return handle

    reason = "Slurm task submission failed: Invalid partition name specified"
    attempt["launcher"].launch_task.side_effect = reject
    handle.wait_for_settlement.return_value = replace(SETTLED, exit_code=1, failure_reason=reason)
    with pytest.raises(RuntimeError, match="Invalid partition name specified.*diagnostics:"):
        supervisor.run(**attempt)
    assert not supervisor.settlement_unconfirmed
    assert reason in _records(attempt)[-1]["message"]


def test_launch_error_without_handle_preserves_original_exception(tmp_path):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    attempt["launcher"].launch_task.side_effect = TaskLaunchError("spawn denied", None)
    with pytest.raises(TaskLaunchError, match="spawn denied"):
        supervisor.run(**attempt)
    assert supervisor._active is None
    assert not supervisor.settlement_unconfirmed


def test_group_teardown_does_not_discard_a_committed_result(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    handle.wait_for_settlement.return_value = replace(
        SETTLED, cancel_requested=True, failure_reason="leader exited while descendants remained"
    )
    outcome = supervisor.run(**attempt)
    assert not outcome.aborted
    assert outcome.result["value"] == 2
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    assert _payload(attempt).exists()


@pytest.mark.parametrize("receipt", [TaskResultReceipt.RECEIVED, TaskResultReceipt.TASK_CLOSED])
def test_terminal_receipt_releases_immediately_and_preserves_diagnostics(tmp_path, receipt):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    outcome = supervisor.run(**attempt)
    assert supervisor.record_receipt(outcome.identity, receipt)
    assert not _payload(attempt).exists()

    supervisor.end_run()
    supervisor.end_run()

    assert not _payload(attempt).exists()
    assert (_payload(attempt).parent / "completion.json").exists()
    assert _records(attempt)[-1]["event"] == "released"
    with pytest.raises(RuntimeError, match="stopping"):
        supervisor.run(**_attempt(tmp_path, attempt_id="attempt-2")[0])


@pytest.mark.parametrize("receipt", [None, TaskResultReceipt.RETRY])
def test_unknown_receipt_and_retry_preserve_saved_payload_after_end_run(tmp_path, receipt):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    outcome = supervisor.run(**attempt)
    supervisor.record_receipt(outcome.identity, receipt)
    supervisor.end_run()
    assert _payload(attempt).exists()
    assert supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    assert not _payload(attempt).exists()
    attempt["launcher"].launch_task.assert_called_once()


def test_receipt_uses_full_identity_and_terminal_observation_is_monotonic(tmp_path):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    outcome = supervisor.run(**attempt)
    for name in ("job_id", "site_name", "task_id", "task_name", "attempt_id"):
        assert not supervisor.record_receipt(replace(outcome.identity, **{name: "other"}), TaskResultReceipt.RECEIVED)
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.TASK_CLOSED)
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RETRY)
    supervisor.end_run()
    assert not _payload(attempt).exists()


def test_cleanup_does_not_block_next_assignment_or_another_receipt(tmp_path):
    supervisor = TaskSupervisor()
    first, _ = _attempt(tmp_path)
    outcome = supervisor.run(**first)
    releasing, proceed = threading.Event(), threading.Event()
    release = first["store"].release_payloads

    def blocked_release(identity):
        releasing.set()
        assert proceed.wait(5)
        release(identity)

    first["store"].release_payloads = Mock(side_effect=blocked_release)
    with ThreadPoolExecutor() as pool:
        receipting = pool.submit(supervisor.record_receipt, outcome.identity, TaskResultReceipt.RECEIVED)
        try:
            assert releasing.wait(5)
            second, _ = _attempt(tmp_path, attempt_id="attempt-2")
            next_outcome = supervisor.run(**second)
            supervisor.record_receipt(next_outcome.identity, TaskResultReceipt.RECEIVED)
            supervisor.cleanup_job_payloads()
            assert not _payload(second).exists()
            assert _payload(first).exists()
        finally:
            proceed.set()
        receipting.result(timeout=5)
    assert not _payload(first).exists()
    first["store"].release_payloads.assert_called_once()


def test_cleanup_failure_retains_diagnostics_and_does_not_block_new_work(tmp_path):
    supervisor = TaskSupervisor()
    first, _ = _attempt(tmp_path)
    outcome = supervisor.run(**first)
    first["store"].release_payloads = Mock(side_effect=OSError("release failed"))
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    assert _payload(first).exists()
    assert supervisor.take_issues() == [("warning", "failed to release task payloads: release failed")]
    supervisor.cleanup_job_payloads()
    first["store"].release_payloads.assert_called_once()
    second, _ = _attempt(tmp_path, attempt_id="attempt-2")
    assert supervisor.run(**second).result["value"] == 2


def test_explicit_retention_preserves_all_payloads(tmp_path):
    supervisor = TaskSupervisor(retain_artifacts=True)
    attempt, _ = _attempt(tmp_path)
    outcome = supervisor.run(**attempt)
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    supervisor.end_run()
    assert _payload(attempt).exists()


@pytest.mark.parametrize("failure", ["unsettled", "exception"])
def test_unconfirmed_settlement_retains_handle_and_forever_fences_new_work(tmp_path, failure):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    if failure == "unsettled":
        handle.wait_for_settlement.return_value = UNSETTLED
    else:
        handle.wait_for_settlement.side_effect = TaskSettlementError("lost owner", UNSETTLED)
    attempt["store"].read_result = Mock()

    with pytest.raises(TaskSettlementError):
        supervisor.run(**attempt)

    assert supervisor.settlement_unconfirmed
    assert supervisor._active.handle is handle
    attempt["store"].read_result.assert_not_called()
    supervisor.end_run()  # A later confirmed cancellation does not reset the fence.
    assert supervisor._active.handle is handle
    assert _payload(attempt).exists()
    with pytest.raises(RuntimeError, match="stopping"):
        supervisor.run(**_attempt(tmp_path, attempt_id="attempt-2")[0])


@pytest.mark.parametrize("settled", [True, False])
def test_post_spawn_launch_error_retains_and_cancels_its_owned_handle(tmp_path, settled):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    original = attempt["launcher"].launch_task.side_effect

    def failed_launch(request):
        original(request)
        raise TaskLaunchError("post-spawn failure", handle)

    attempt["launcher"].launch_task.side_effect = failed_launch
    handle.cancel.return_value = SETTLED if settled else UNSETTLED
    attempt["store"].read_result = Mock()
    with pytest.raises(TaskLaunchError if settled else TaskSettlementError):
        supervisor.run(**attempt)
    handle.cancel.assert_called_once()
    attempt["store"].read_result.assert_not_called()
    assert supervisor.settlement_unconfirmed is (not settled)
    with pytest.raises(RuntimeError, match="already owned|stopping"):
        supervisor.run(**attempt)
    assert _payload(attempt).exists()


@pytest.mark.parametrize("operation", ["cancel", "end_run"])
def test_cancellation_during_launch_takes_ownership_when_handle_arrives(tmp_path, operation):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    original = attempt["launcher"].launch_task.side_effect
    launching, proceed = threading.Event(), threading.Event()

    def blocked_launch(request):
        launching.set()
        assert proceed.wait(5)
        return original(request)

    attempt["launcher"].launch_task.side_effect = blocked_launch
    with ThreadPoolExecutor() as pool:
        future = pool.submit(supervisor.run, **attempt)
        try:
            assert launching.wait(5)
            with pytest.raises(RuntimeError, match="active"):
                supervisor.run(**_attempt(tmp_path, attempt_id="attempt-2")[0])
            (supervisor.end_run if operation == "end_run" else supervisor.cancel_active)()
        finally:
            proceed.set()
        assert future.result(timeout=5).aborted
    handle.cancel.assert_called_once()
    handle.wait_for_settlement.assert_not_called()
    assert _payload(attempt).exists()


def test_end_run_during_result_read_waits_and_does_not_publish_or_release(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    reading, proceed = threading.Event(), threading.Event()
    read = attempt["store"].read_result

    def blocked_read(identity):
        reading.set()
        assert proceed.wait(5)
        return read(identity)

    attempt["store"].read_result = blocked_read
    with ThreadPoolExecutor() as pool:
        future = pool.submit(supervisor.run, **attempt)
        try:
            assert reading.wait(5)
            supervisor.end_run()
            assert _payload(attempt).exists()
        finally:
            proceed.set()
        assert future.result(timeout=5).aborted
    assert _payload(attempt).exists()


@pytest.mark.parametrize("stage", ["running", "settling"])
def test_timeout_cancels_and_retains_payload_without_reading(tmp_path, stage):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    if stage == "running":
        handle.poll.return_value = RUNNING
    else:
        handle.wait_for_settlement.side_effect = TimeoutError("settlement timed out")
    attempt["options"] = TaskSupervisorOptions(worker_timeout=0.01, poll_interval=0.001)
    attempt["store"].read_result = Mock()
    with pytest.raises(TimeoutError):
        supervisor.run(**attempt)
    handle.cancel.assert_called_once()
    attempt["store"].read_result.assert_not_called()
    supervisor.end_run()
    assert _payload(attempt).exists()


@pytest.mark.parametrize("cancel_failure", [UNSETTLED, RuntimeError("cancel failed")])
def test_cancellation_failure_is_terminal_ownership_problem(tmp_path, cancel_failure):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    handle.poll.return_value = RUNNING
    if isinstance(cancel_failure, Exception):
        handle.cancel.side_effect = cancel_failure
    else:
        handle.cancel.return_value = cancel_failure
    attempt["options"] = TaskSupervisorOptions(worker_timeout=0.001, poll_interval=0.001)
    with pytest.raises((RuntimeError, TaskSettlementError)):
        supervisor.run(**attempt)
    assert supervisor.settlement_unconfirmed
    assert supervisor._active.handle is handle
    assert _payload(attempt).exists()


@pytest.mark.parametrize("corruption", ["digest", "identity", "pid", "missing_completion"])
def test_completion_validation_failures_preserve_evidence(tmp_path, corruption):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    original = attempt["launcher"].launch_task.side_effect

    def corrupt(request):
        original(request)
        completion_path = _payload(attempt).parent / "completion.json"
        record = json.loads(completion_path.read_text())
        if corruption == "digest":
            _payload(attempt).write_bytes(b"corrupt")
        elif corruption == "identity":
            record["identity"]["attempt_id"] = "stale"
            completion_path.write_text(json.dumps(record))
        elif corruption == "pid":
            handle.process_group_id = record["worker_pid"] + 1
        else:
            completion_path.unlink()
        return handle

    attempt["launcher"].launch_task.side_effect = corrupt
    with pytest.raises((ValueError, IncompleteTaskArtifactError)):
        supervisor.run(**attempt)
    supervisor.end_run()
    assert _payload(attempt).exists()
    assert _records(attempt)[-1]["event"] == "failed"


def test_application_failure_receipt_still_retains_failed_result(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)

    def failed_result(request):
        handle.request = request
        result = Shareable()
        result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
        attempt["store"].commit_result(attempt["bootstrap"].identity, result)
        return handle

    attempt["launcher"].launch_task.side_effect = failed_result
    outcome = supervisor.run(**attempt)
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    supervisor.end_run()
    assert _payload(attempt).exists()


def test_worker_failure_without_completion_is_settled_before_validation(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    handle.wait_for_settlement.return_value = replace(SETTLED, exit_code=2)
    original = attempt["launcher"].launch_task.side_effect

    def incomplete(request):
        original(request)
        (_payload(attempt).parent / "completion.json").unlink()
        return handle

    attempt["launcher"].launch_task.side_effect = incomplete
    with pytest.raises(IncompleteTaskArtifactError):
        supervisor.run(**attempt)
    handle.wait_for_settlement.assert_called_once()
    handle.cancel.assert_not_called()
    supervisor.end_run()
    assert _payload(attempt).exists()


@pytest.mark.parametrize(
    "status",
    [replace(SETTLED, exit_code=7), replace(SETTLED, exit_code=None, termination_signal=signal.SIGKILL)],
)
def test_verified_completion_survives_later_process_failure_but_retains_evidence(tmp_path, status):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    handle.wait_for_settlement.return_value = status
    outcome = supervisor.run(**attempt)
    assert outcome.result["value"] == 2
    assert outcome.execution_status == status
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    supervisor.end_run()
    assert _payload(attempt).exists()
    assert _records(attempt)[1]["termination_signal"] == status.termination_signal


def test_verified_completion_with_failure_diagnostic_retains_payload(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    original = attempt["launcher"].launch_task.side_effect

    def post_publication_failure(request):
        original(request)
        attempt["store"].record_failure(
            attempt["bootstrap"].identity,
            worker_pid=os.getpid(),
            worker_ppid=os.getppid(),
            started_at=1.0,
            failed_at=2.0,
            error_type="OSError",
            message="directory fsync failed after publication",
        )
        return handle

    attempt["launcher"].launch_task.side_effect = post_publication_failure
    outcome = supervisor.run(**attempt)
    assert outcome.result["value"] == 2
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    supervisor.end_run()
    assert _payload(attempt).exists()
    assert (_payload(attempt).parent / "failure.json").exists()


@pytest.mark.parametrize("bootstrap_limit, store_limit", [(None, 1000), (1000, None), (1000, 2000)])
def test_store_and_worker_must_use_same_payload_policy(tmp_path, bootstrap_limit, store_limit):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    attempt["bootstrap"] = replace(attempt["bootstrap"], max_payload_bytes=bootstrap_limit)
    attempt["store"] = FileTaskArtifactStore(attempt["store"].root_dir, max_payload_bytes=store_limit)
    with pytest.raises(ValueError, match="payload policy"):
        supervisor.run(**attempt)
    attempt["launcher"].launch_task.assert_not_called()
    assert not Path(attempt["store"].attempt_dir(attempt["bootstrap"].identity)).exists()


def test_trusted_artifact_directory_alias_matches_store(tmp_path):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    Path(attempt["store"].root_dir).mkdir()
    alias = tmp_path / "artifact-alias"
    alias.symlink_to(attempt["store"].root_dir, target_is_directory=True)
    attempt["bootstrap"] = replace(attempt["bootstrap"], artifact_root=str(alias))
    assert supervisor.run(**attempt).result["value"] == 2


def test_abort_during_settlement_does_not_read_result(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)

    def abort_when_settled(**kwargs):
        attempt["abort_signal"].trigger(True)
        return SETTLED

    handle.wait_for_settlement.side_effect = abort_when_settled
    attempt["store"].read_result = Mock()
    assert supervisor.run(**attempt).aborted
    attempt["store"].read_result.assert_not_called()
    assert _payload(attempt).exists()


def test_mismatched_launch_request_does_not_launch_and_retains_staged_input(tmp_path):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    request_factory = attempt["request_factory"]
    attempt["request_factory"] = lambda identity, path: replace(request_factory(identity, path), attempt_id="stale")
    with pytest.raises(ValueError, match="does not match staged"):
        supervisor.run(**attempt)
    attempt["launcher"].launch_task.assert_not_called()
    supervisor.end_run()
    assert (_payload(attempt).parent / "input.fobs").exists()


def test_end_run_while_worker_lives_keeps_only_unresolved_payloads(tmp_path):
    supervisor = TaskSupervisor()
    first, _ = _attempt(tmp_path)
    outcome = supervisor.run(**first)
    supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
    second, handle = _attempt(tmp_path, attempt_id="attempt-2")
    cancelling, proceed = threading.Event(), threading.Event()
    handle.poll.return_value = RUNNING

    def blocked_cancel():
        cancelling.set()
        assert proceed.wait(5)
        return replace(SETTLED, cancel_requested=True)

    handle.cancel.side_effect = blocked_cancel
    second["options"] = TaskSupervisorOptions(worker_timeout=0.01, poll_interval=0.001)
    with ThreadPoolExecutor() as pool:
        running = pool.submit(supervisor.run, **second)
        ending = None
        try:
            assert cancelling.wait(5)
            ending = pool.submit(supervisor.end_run)
            supervisor.cleanup_job_payloads()
            assert not _payload(first).exists()
            assert _payload(second).exists()
        finally:
            proceed.set()
        with pytest.raises(TimeoutError):
            running.result(timeout=5)
        if ending:
            ending.result(timeout=5)
    assert not _payload(first).exists()
    assert _payload(second).exists()


def test_staging_failure_retains_partial_artifacts_and_fences_identity(tmp_path):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    attempt["store"].write_input = Mock(side_effect=OSError("stage failed"))
    with pytest.raises(OSError, match="stage failed"):
        supervisor.run(**attempt)
    attempt["launcher"].launch_task.assert_not_called()
    with pytest.raises(RuntimeError, match="already owned"):
        supervisor.run(**attempt)
    supervisor.end_run()
    assert Path(attempt["store"].attempt_dir(attempt["bootstrap"].identity)).is_dir()


def test_pretriggered_abort_and_zero_timeout_do_not_stage(tmp_path):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    attempt["abort_signal"].trigger(True)
    assert supervisor.run(**attempt).aborted
    attempt["abort_signal"].reset()
    with pytest.raises(TimeoutError):
        supervisor.run(**attempt, options=TaskSupervisorOptions(worker_timeout=0))
    assert not Path(attempt["store"].attempt_dir(attempt["bootstrap"].identity)).exists()
    attempt["launcher"].launch_task.assert_not_called()


def test_attempt_cannot_relaunch_through_different_launcher_or_task_name(tmp_path):
    supervisor = TaskSupervisor()
    attempt, _ = _attempt(tmp_path)
    supervisor.run(**attempt)
    second, _ = _attempt(tmp_path)
    second["bootstrap"] = replace(
        second["bootstrap"], identity=replace(second["bootstrap"].identity, task_name="other")
    )
    with pytest.raises(RuntimeError, match="already owned"):
        supervisor.run(**second)
    second["launcher"].launch_task.assert_not_called()


@pytest.mark.parametrize("name", ["worker_timeout", "settlement_timeout", "poll_interval", "poll_read_retry_timeout"])
@pytest.mark.parametrize("value", [True, False, "1", -1, float("inf"), float("nan")])
def test_options_reject_invalid_timeouts(name, value):
    with pytest.raises(ValueError, match=name):
        TaskSupervisorOptions(**{name: value})


def test_released_attempts_drop_owned_handles_but_cannot_be_relaunched(tmp_path):
    supervisor = TaskSupervisor()
    released = []
    for index in range(12):
        attempt, _handle = _attempt(tmp_path, attempt_id=f"attempt-{index}")
        outcome = supervisor.run(**attempt)
        released.append(weakref.ref(supervisor._attempts[outcome.identity]))
        assert supervisor.record_receipt(outcome.identity, TaskResultReceipt.RECEIVED)
        assert not _payload(attempt).exists()
        assert all(reference() is None for reference in released)
        with pytest.raises(RuntimeError, match="already owned"):
            supervisor.run(**attempt)
    assert len(supervisor._launch_identities) == 12


def test_tensor_resend_retains_files_and_closed_receipt_preserves_active_mapping(tmp_path):
    import torch
    from safetensors.torch import load

    from nvflare.app_opt.pt.decomposers import TensorDecomposer
    from nvflare.app_opt.pt.tensor_downloader import TensorDownloadable
    from nvflare.fuel.utils import fobs

    fobs.register(TensorDecomposer)
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    identity, store = attempt["bootstrap"].identity, attempt["store"]
    handle.poll.return_value = SETTLED

    def launch(request):
        handle.request = request
        store.commit_result(identity, Shareable({"params": {"w": torch.arange(4.0)}}))
        return handle

    attempt["launcher"].launch_task.side_effect = launch
    outcome = supervisor.run(**attempt)
    sender = TensorDownloadable(outcome.result["params"], 2 * 1024 * 1024)
    directory = Path(store.attempt_dir(identity))
    try:
        assert supervisor.record_receipt(identity, TaskResultReceipt.RETRY)
        assert (directory / "result.T0.safetensors").exists()
        saved = supervisor.read_saved_result(identity)
        assert torch.equal(saved["params"]["w"], torch.arange(4.0))
        assert supervisor.record_receipt(identity, TaskResultReceipt.TASK_CLOSED)
        assert not (directory / "result.T0.safetensors").exists()
        assert torch.equal(load(sender.produce_item(0))["w"], torch.arange(4.0))
    finally:
        sender.release()


def test_result_read_follows_confirmed_settlement(tmp_path):
    supervisor = TaskSupervisor()
    attempt, handle = _attempt(tmp_path)
    store = attempt["store"]
    events = []
    read_result = store.read_result
    handle.wait_for_settlement.side_effect = lambda **_: events.append("settled") or SETTLED
    store.read_result = lambda identity: (events.append("result"), read_result(identity))[1]

    outcome = supervisor.run(**attempt)

    assert outcome.result["value"] == 2
    assert outcome.completion.identity == outcome.identity
    assert not outcome.aborted
    assert events == ["settled", "result"]
    assert [r["event"] for r in _records(attempt)] == ["launched", "settled", "validated"]
    assert supervisor._active is None


@pytest.mark.parametrize("receipt", [TaskResultReceipt.RECEIVED, TaskResultReceipt.TASK_CLOSED])
@pytest.mark.parametrize("readers", [1, 2])
@pytest.mark.parametrize("read_failure", [False, True])
def test_saved_result_readers_hold_payloads_without_holding_compute(tmp_path, receipt, readers, read_failure):
    supervisor = TaskSupervisor()
    first, _ = _attempt(tmp_path)
    outcome = supervisor.run(**first)
    reading, proceed = threading.Barrier(readers + 1), threading.Event()
    read_result = first["store"].read_result

    def blocked_read(identity):
        reading.wait(timeout=5)
        assert proceed.wait(5)
        if read_failure:
            raise OSError("saved result read failed")
        return read_result(identity)

    first["store"].read_result = Mock(side_effect=blocked_read)
    with ThreadPoolExecutor(max_workers=readers) as pool:
        replays = [pool.submit(supervisor.read_saved_result, outcome.identity) for _ in range(readers)]
        try:
            reading.wait(timeout=5)
            assert supervisor.record_receipt(outcome.identity, receipt)
            supervisor.cleanup_job_payloads()
            assert _payload(first).exists()
            second, _ = _attempt(tmp_path, attempt_id="attempt-2")
            next_outcome = supervisor.run(**second)
            supervisor.record_receipt(next_outcome.identity, TaskResultReceipt.RECEIVED)
            assert not _payload(second).exists()
            assert _payload(first).exists()
        finally:
            proceed.set()
        for replay in replays:
            if read_failure:
                with pytest.raises(OSError, match="saved result read failed"):
                    replay.result(timeout=5)
            else:
                assert replay.result(timeout=5)["value"] == 2
    assert _payload(first).exists() is read_failure


@pytest.mark.parametrize("case", ["interrupted", "rejected", "cancelled", "unsettled", "completed"])
@pytest.mark.parametrize("collect_resources", [False, True])
def test_only_settled_worker_loss_without_a_result_requests_cj_recovery(tmp_path, case, collect_resources):
    reducer = task_rollup.TaskResourceReducer() if collect_resources else None
    supervisor = TaskSupervisor(resource_reducer=reducer)
    attempt, handle = _attempt(tmp_path)
    status = replace(
        SETTLED,
        exit_code=137,
        failure_reason="runtime timeout",
        retryable=case != "rejected",
        cancel_requested=case == "cancelled",
        settled=case != "unsettled",
    )
    handle.wait_for_settlement.return_value = status
    if case != "completed":

        def launch(request):
            handle.request = request
            return handle

        attempt["launcher"].launch_task.side_effect = launch
    if case == "completed":
        assert supervisor.run(**attempt).result["value"] == 2
    else:
        error = (
            TaskExecutionInterrupted
            if case == "interrupted"
            else TaskSettlementError if case == "unsettled" else IncompleteTaskArtifactError
        )
        with pytest.raises(error):
            supervisor.run(**attempt)
    assert attempt["launcher"].launch_task.call_count == 1
    assert supervisor.settlement_unconfirmed == (case == "unsettled")
    if reducer is not None:
        # This launcher produces no optional statistics artifact. Recovery must
        # preserve that gap without changing the result/settlement decision.
        snapshot = reducer.snapshot()
        assert snapshot["duration_contained"] is (case != "unsettled")
        for field in ("resource_time", "cpu_consumed", "message_traffic"):
            assert snapshot[field]["status"] == "unavailable"
