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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.signal import Signal
from nvflare.fuel.utils import fobs
from nvflare.private.fed.client import client_api_task_runner as task_runner
from nvflare.private.fed.task_worker.protocol import TaskTrainerTerminationRequested
from tests.timing_utils import ManualClock


@pytest.fixture
def external_trainer(monkeypatch, tmp_path):
    process = Mock(pid=12345)
    process.poll.return_value = None
    executor = Mock()
    executor._build_backend_context.return_value = SimpleNamespace(launch_timeout=1.0, stop_grace_period=2.0)
    store = Mock()
    store.attempt_dir.return_value = tmp_path
    on_log = Mock()
    runner = task_runner._ExternalClientAPITaskRunner(executor, store, Mock(), (), on_log)
    clock = ManualClock()

    def tick(seconds):
        clock.advance(seconds)
        if clock.monotonic() > 1010.0:
            pytest.fail("task trainer wait exceeded the fake clock budget")

    clock.sleep = Mock(side_effect=tick)
    log_thread = Mock()
    log_thread.is_alive.return_value = False
    current_thread = object()
    monkeypatch.setattr(
        task_runner,
        "threading",
        SimpleNamespace(
            current_thread=lambda: current_thread,
            main_thread=lambda: current_thread,
            Thread=Mock(return_value=log_thread),
        ),
    )
    handlers = Mock()
    monkeypatch.setattr(
        task_runner, "signal", SimpleNamespace(SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT, signal=handlers)
    )
    monkeypatch.setattr(task_runner, "time", clock)
    spawn = Mock(return_value=process)
    monkeypatch.setattr(task_runner, "popen_in_new_session", spawn)
    progress = Mock(return_value=None)
    monkeypatch.setattr(task_runner, "_read_progress", progress)
    group_alive = Mock(return_value=True)
    terminate = Mock()
    monkeypatch.setattr(runner, "_process_group_alive", group_alive)
    monkeypatch.setattr(runner, "_terminate_process_tree", terminate)
    return SimpleNamespace(
        run=lambda abort=None: runner._run_trainer(["python", "client.py"], "/job/app", {}, abort or Signal()),
        process=process,
        clock=clock,
        spawn=spawn,
        progress=progress,
        group_alive=group_alive,
        terminate=terminate,
        on_log=on_log,
        handlers=handlers,
    )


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
def queued_metrics(tmp_path):
    paths = [tmp_path / f"trainer_analytics_{i}.fobs" for i in range(3)]
    for value, path in reversed(list(enumerate(paths))):
        path.write_bytes(fobs.dumps(value))
    return paths


@pytest.mark.parametrize("trainer_running", [True, False])
def test_sigterm_during_analytics_skips_remaining_requests(external_trainer, queued_metrics, trainer_running):
    trainer = external_trainer
    if not trainer_running:
        trainer.process.poll.return_value = 0
        trainer.group_alive.return_value = False

    def cancel_on_first_request(metric):
        assert metric == 0
        assert trainer.terminate.called is not trainer_running
        assert trainer.handlers.call_count == 2  # Worker cancellation handlers still installed.
        sigterm_handler = trainer.handlers.call_args_list[0].args[1]
        sigterm_handler(signal.SIGTERM, None)

    trainer.on_log.side_effect = cancel_on_first_request

    with pytest.raises(TaskTrainerTerminationRequested, match="external task trainer was cancelled"):
        trainer.run()

    trainer.on_log.assert_called_once_with(0)
    assert not queued_metrics[0].exists()
    assert all(path.exists() for path in queued_metrics[1:])
    trainer.terminate.assert_called_once()


def test_trainer_exit_is_checked_between_analytics_requests(external_trainer, queued_metrics):
    trainer = external_trainer
    trainer.process.poll.side_effect = [None, 3]
    trainer.progress.return_value = 1000.0

    with pytest.raises(RuntimeError, match=r"trainer group failed \(exit code 3\)") as raised:
        trainer.run()
    assert type(raised.value) is RuntimeError

    trainer.on_log.assert_called_once_with(0)
    assert all(path.exists() for path in queued_metrics[1:])
    trainer.terminate.assert_called_once()


def test_successful_trainer_flushes_remaining_analytics(external_trainer, queued_metrics):
    trainer = external_trainer
    trainer.process.poll.side_effect = [None, 0]
    trainer.group_alive.return_value = False

    trainer.run()

    assert [call.args[0] for call in trainer.on_log.call_args_list] == [0, 1, 2]
    assert all(not path.exists() for path in queued_metrics)


def test_trainer_sleeps_only_when_no_analytics_are_ready(external_trainer, queued_metrics):
    trainer = external_trainer
    trainer.process.poll.side_effect = [None, None, None, None, 0]
    trainer.group_alive.return_value = False
    trainer.progress.return_value = trainer.clock.monotonic()

    def check_delivery(metric):
        assert trainer.process.poll.call_count == metric + 1
        trainer.clock.sleep.assert_not_called()

    trainer.on_log.side_effect = check_delivery

    trainer.run()

    assert [call.args[0] for call in trainer.on_log.call_args_list] == [0, 1, 2]
    trainer.clock.sleep.assert_called_once_with(0.1)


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
def test_successful_launcher_waits_for_straggler_cleanup(external_trainer, group_settles):
    trainer = external_trainer
    trainer.process.poll.return_value = 0

    def terminate(_owned, _grace):
        trainer.group_alive.return_value = not group_settles

    trainer.terminate.side_effect = terminate
    if group_settles:
        trainer.run()
    else:
        with pytest.raises(RuntimeError, match="trainer group did not exit after cleanup"):
            trainer.run()

    assert 1005.0 <= trainer.clock.monotonic() <= 1005.1 + 1e-8
    trainer.terminate.assert_called_once()
