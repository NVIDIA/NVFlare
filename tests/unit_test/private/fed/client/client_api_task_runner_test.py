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

import signal
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.client import task_api
from nvflare.fuel.utils import fobs
from nvflare.private.fed.client import client_api_task_runner as task_runner
from nvflare.private.fed.task_worker.artifacts import FileTaskArtifactStore
from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity, TaskTrainerTerminationRequested
from tests.timing_utils import ManualClock, ThreadGroup, join_thread, wait_for


@pytest.fixture
def external_trainer(monkeypatch, tmp_path, isolated_fobs):
    process = Mock(pid=12345)
    process.poll.return_value = None
    executor = Mock()
    executor._build_backend_context.return_value = SimpleNamespace(launch_timeout=1.0, stop_grace_period=2.0)
    identity = TaskAttemptIdentity("job", "site", "task", "train", "attempt")
    store = FileTaskArtifactStore(str(tmp_path))
    store.create_attempt(identity)
    on_log = Mock()
    runner = task_runner._ExternalClientAPITaskRunner(executor, store, identity, (), on_log)
    clock = ManualClock()

    def tick(seconds):
        clock.advance(seconds)
        if clock.monotonic() > 1010.0:
            pytest.fail("task trainer wait exceeded the fake clock budget")

    clock.sleep = Mock(side_effect=tick)
    log_thread = Mock()
    log_thread.is_alive.return_value = False
    current_thread = object()
    analytics_threads = []

    def make_thread(target, **kwargs):
        if target is task_runner.log_subprocess_output:
            return log_thread
        thread = threading.Thread(target=target, **kwargs)
        analytics_threads.append(thread)
        return thread

    monkeypatch.setattr(
        task_runner,
        "threading",
        SimpleNamespace(
            current_thread=lambda: current_thread,
            main_thread=lambda: current_thread,
            Event=threading.Event,
            Thread=make_thread,
        ),
    )
    handlers = Mock()
    monkeypatch.setattr(
        task_runner, "signal", SimpleNamespace(SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT, signal=handlers)
    )
    monkeypatch.setattr(task_runner, "time", clock)
    monkeypatch.setattr(task_api, "time", clock)
    spawn = Mock(return_value=process)
    monkeypatch.setattr(task_runner, "popen_in_new_session", spawn)
    progress = Mock(wraps=task_runner._read_progress)
    monkeypatch.setattr(task_runner, "_read_progress", progress)
    group_alive = Mock(return_value=True)
    terminate = Mock()
    monkeypatch.setattr(runner, "_process_group_alive", group_alive)
    monkeypatch.setattr(runner, "_terminate_process_tree", terminate)
    yield SimpleNamespace(
        run=lambda abort=None: runner._run_trainer(["python", "client.py"], "/job/app", {}, abort or Signal()),
        store=store,
        identity=identity,
        process=process,
        clock=clock,
        spawn=spawn,
        progress=progress,
        group_alive=group_alive,
        terminate=terminate,
        on_log=on_log,
        handlers=handlers,
    )
    for thread in analytics_threads:
        if thread.ident is not None:
            join_thread(thread)


@pytest.mark.parametrize(
    "source,error_type,message",
    [
        ("assignment", RuntimeError, "external task trainer assignment was aborted"),
        ("worker_signal", TaskTrainerTerminationRequested, "external task trainer was cancelled"),
    ],
)
def test_cancel_stops_the_launched_trainer_group(external_trainer, source, error_type, message):
    trainer = external_trainer
    abort = Signal()

    def cancel_after_running(_seconds):
        trainer.process.poll.assert_called_once()
        if source == "assignment":
            abort.trigger("task cancelled")
        else:
            sigterm_handler = trainer.handlers.call_args_list[0].args[1]
            sigterm_handler(signal.SIGTERM, None)

    trainer.clock.sleep.side_effect = cancel_after_running
    with pytest.raises(error_type, match=message) as raised:
        trainer.run(abort)
    assert type(raised.value) is error_type

    trainer.spawn.assert_called_once()
    trainer.terminate.assert_called_once()
    owned, grace = trainer.terminate.call_args.args
    assert owned.process is trainer.process and owned.pgid == trainer.process.pid
    assert grace == 2.0
    trainer.process.stdout.close.assert_called_once()


@pytest.fixture
def queued_metrics(external_trainer):
    directory = Path(external_trainer.store.attempt_dir(external_trainer.identity))
    paths = [directory / f"trainer_analytics_{i}.fobs" for i in range(3)]
    for value, path in reversed(list(enumerate(paths))):
        path.write_bytes(fobs.dumps(value))
    return paths


@pytest.fixture
def staged_result(external_trainer):
    return task_api._write_trainer_result(external_trainer.store, external_trainer.identity, Shareable({"value": 2}))


@pytest.mark.parametrize("cause", ["sigterm_while_running", "sigterm_while_flushing", "rank_failure"])
def test_blocked_analytics_does_not_delay_trainer_cleanup(external_trainer, queued_metrics, staged_result, cause):
    trainer = external_trainer
    flushing = cause == "sigterm_while_flushing"
    if flushing:
        trainer.process.poll.return_value = 0
        trainer.group_alive.return_value = False
    metric_started, release_ack, poll_again, task_returned = (threading.Event() for _ in range(4))
    trainer.clock.sleep.side_effect = poll_again.wait

    def hold_first_ack(metric):
        assert metric == 0
        metric_started.set()
        release_ack.wait()

    def run():
        if cause == "rank_failure":
            error_type, message = RuntimeError, r"trainer group failed \(exit code 3\)"
        else:
            error_type, message = TaskTrainerTerminationRequested, "external task trainer was cancelled"
        with pytest.raises(error_type, match=message) as raised:
            trainer.run()
        assert type(raised.value) is error_type
        task_returned.set()

    trainer.on_log.side_effect = hold_first_ack
    with ThreadGroup(release_ack, poll_again) as workers:
        workers.start(run)
        assert metric_started.wait(5), "metric request never started"
        if flushing:
            wait_for(lambda: _trainer_finalized(trainer), timeout=2)
        assert trainer.terminate.called is flushing
        if cause == "rank_failure":
            trainer.process.poll.return_value = 3
        else:
            assert trainer.handlers.call_count == 2
            sigterm_handler = trainer.handlers.call_args_list[0].args[1]
            sigterm_handler(signal.SIGTERM, None)
        poll_again.set()
        assert task_returned.wait(2), "trainer cleanup waited for the metric acknowledgement"
        trainer.terminate.assert_called_once()
        assert queued_metrics[0].exists(), "test released the metric acknowledgement too early"

    wait_for(lambda: not queued_metrics[0].exists())
    trainer.on_log.assert_called_once_with(0)
    assert all(path.exists() for path in queued_metrics[1:])
    assert (_trainer_finalized(trainer) is not None) is flushing


def _trainer_finalized(trainer):
    return task_api._read_progress(trainer.store, trainer.identity, "script_finalized.json")


def test_successful_trainer_finalizes_while_metric_acknowledgement_is_blocked(
    external_trainer, queued_metrics, staged_result
):
    trainer = external_trainer
    trainer.group_alive.return_value = False
    late_metrics = [(path, path.read_bytes()) for path in queued_metrics[1:]]
    for path, _ in late_metrics:
        path.unlink()
    metric_started, release_ack, poll_again = (threading.Event() for _ in range(3))
    trainer.clock.sleep.side_effect = poll_again.wait
    observed = {}
    results = []

    def result_deadline():
        return task_runner.result_wait_deadline(trainer.store, trainer.identity, None, 1.0, observed_progress=observed)

    deadline = result_deadline()
    assert deadline == trainer.clock.monotonic() + 1

    def deliver_metric(metric):
        if metric == 0:
            metric_started.set()
            release_ack.wait()

    trainer.on_log.side_effect = deliver_metric
    with ThreadGroup(release_ack, poll_again) as workers:
        workers.start(lambda: results.append(trainer.run()))
        assert metric_started.wait(5), "metric request never started"
        for path, payload in late_metrics:
            path.write_bytes(payload)
        trainer.process.poll.return_value = 0
        poll_again.set()
        wait_for(lambda: result_deadline() is None, timeout=2, message="trainer did not finalize during the request")
        trainer.clock.advance(2)
        assert result_deadline() is None
        trainer.on_log.assert_called_once_with(0)
        assert not results

    assert results == [staged_result]
    assert [call.args[0] for call in trainer.on_log.call_args_list] == [0, 1, 2]
    assert all(not path.exists() for path in queued_metrics)


@pytest.mark.parametrize("wrong_artifact_kind", [False, True])
def test_trainer_without_valid_staged_result_does_not_finalize(external_trainer, wrong_artifact_kind):
    trainer = external_trainer
    trainer.process.poll.return_value = 0
    trainer.group_alive.return_value = False
    error_type, message = RuntimeError, "exited without sending a result"
    if wrong_artifact_kind:
        reference = trainer.store.write_input(trainer.identity, Shareable())
        task_api._write_json_exclusive(
            trainer.store.attempt_dir(trainer.identity),
            "trainer_result.json",
            {"identity": trainer.identity.to_dict(), "artifact": reference.to_dict()},
        )
        task_api._mark_progress(trainer.store, trainer.identity, "script_result_sent.json")
        error_type, message = ValueError, "refers to the wrong artifact kind"

    with pytest.raises(error_type, match=message):
        trainer.run()

    assert _trainer_finalized(trainer) is None
    trainer.on_log.assert_not_called()


def test_rejected_metric_stops_the_trainer(external_trainer, queued_metrics):
    trainer = external_trainer
    idle = threading.Event()

    def poll_again(seconds):
        assert trainer.clock.sleep.call_count <= 20, "worker never noticed the rejected metric"
        idle.wait(seconds)

    trainer.clock.sleep.side_effect = poll_again
    trainer.on_log.side_effect = RuntimeError("analytics rejected")

    with pytest.raises(RuntimeError, match="analytics rejected"):
        trainer.run()
    trainer.terminate.assert_called_once()
    trainer.on_log.assert_called_once_with(0)
    assert _trainer_finalized(trainer) is None
    assert all(path.exists() for path in queued_metrics)


def test_trainer_nonzero_exit_fails_after_initialization(external_trainer):
    trainer = external_trainer
    trainer.process.poll.side_effect = [None, 3]
    trainer.progress.return_value = 1000.0

    with pytest.raises(RuntimeError, match=r"trainer group failed \(exit code 3\)"):
        trainer.run()

    trainer.progress.assert_called_once()
    trainer.terminate.assert_called_once()


def test_trainer_without_ready_marker_is_terminated_at_launch_timeout(external_trainer):
    trainer = external_trainer

    with pytest.raises(TimeoutError, match="did not initialize before launch_timeout"):
        trainer.run()

    assert 1001.0 <= trainer.clock.monotonic() <= 1001.1 + 1e-8
    trainer.terminate.assert_called_once()


@pytest.mark.parametrize("group_settles", [True, False])
def test_successful_launcher_waits_for_straggler_cleanup(external_trainer, staged_result, group_settles):
    trainer = external_trainer
    trainer.process.poll.return_value = 0

    def terminate(_owned, _grace):
        trainer.group_alive.return_value = not group_settles

    trainer.terminate.side_effect = terminate
    if group_settles:
        assert trainer.run() == staged_result
    else:
        with pytest.raises(RuntimeError, match="trainer group did not exit after cleanup"):
            trainer.run()
        assert task_api._read_progress(trainer.store, trainer.identity, "script_finalized.json") is None

    assert 1005.0 <= trainer.clock.monotonic() <= 1005.1 + 1e-8
    trainer.terminate.assert_called_once()
