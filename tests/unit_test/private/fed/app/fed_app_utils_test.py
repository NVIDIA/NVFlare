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

from nvflare.private.fed.app import utils


@pytest.mark.parametrize("version_info", [(3, 11, 0), (3, 13, 0), (3, 14, 0), (3, 15, 0)])
def test_version_check_accepts_supported_python_versions(monkeypatch, version_info):
    monkeypatch.setattr(utils.sys, "version_info", version_info)

    utils.version_check()


@pytest.mark.parametrize(
    "version_info, expected_message",
    [
        (
            (3, 10, 22),
            f"Python versions {utils._format_python_version(utils._HIGHEST_UNSUPPORTED_PYTHON_VERSION)} "
            "and below are not supported",
        ),
        (
            (3, 16, 0),
            f"Python versions {utils._format_python_version(utils._LOWEST_UNSUPPORTED_PYTHON_VERSION)} "
            "and above are not yet supported",
        ),
    ],
)
def test_version_check_rejects_unsupported_python_versions(monkeypatch, version_info, expected_message):
    monkeypatch.setattr(utils.sys, "version_info", version_info)

    with pytest.raises(RuntimeError, match=expected_message):
        utils.version_check()


@pytest.mark.parametrize("watchdog", ["simulator", "runner"])
@pytest.mark.parametrize("platform", ["posix", "nt"])
def test_watchdog_detects_parent_exit(monkeypatch, watchdog, platform):
    stop = Mock()
    stop.is_set.return_value = False
    stop.wait.side_effect = [None, AssertionError("watchdog failed to detect parent exit")]
    local_os = SimpleNamespace(name=platform, getppid=Mock(side_effect=[123, 123, 1]))
    monkeypatch.setattr(utils, "os", local_os)
    probe = Mock(side_effect=[True, False] if platform == "nt" else AssertionError("unexpected procfs probe"))
    monkeypatch.setattr(utils.psutil, "pid_exists", probe)
    runner = Mock()
    cleanup = Mock()
    monkeypatch.setattr(utils, "kill_child_processes", cleanup)
    local_os.getpid = lambda: 456
    local_os.getpgid = lambda pid: pid
    local_os.killpg = Mock()
    local_os.kill = Mock()

    if watchdog == "runner":
        utils.monitor_parent_process(runner, 123, stop)
        runner.stop.assert_called_once_with()
        cleanup.assert_not_called()
    else:
        utils.check_parent_alive(123, stop)
        cleanup.assert_called_once_with(456)
        if platform == "posix":
            local_os.killpg.assert_called_once_with(456, signal.SIGKILL)
        else:
            local_os.kill.assert_called_once_with(456, signal.SIGTERM)
    stop.wait.assert_called_once_with(1)
    if platform == "posix":
        probe.assert_not_called()


@pytest.mark.parametrize("watchdog", ["simulator", "runner"])
def test_requested_stop_does_not_probe_parent(monkeypatch, watchdog):
    stop = Mock()
    stop.is_set.return_value = True
    monkeypatch.setattr(utils, "_parent_process_alive", Mock(side_effect=AssertionError("unexpected probe")))
    local_os = SimpleNamespace(name="posix", getpid=lambda: 456, getpgid=lambda pid: pid, killpg=Mock())
    monkeypatch.setattr(utils, "os", local_os)
    monkeypatch.setattr(utils, "kill_child_processes", Mock())
    runner = Mock()

    if watchdog == "runner":
        utils.monitor_parent_process(runner, 123, stop)
        runner.stop.assert_called_once_with()
    else:
        utils.check_parent_alive(123, stop)
        local_os.killpg.assert_called_once_with(456, signal.SIGKILL)
    stop.wait.assert_not_called()


@pytest.mark.parametrize("probe_error", [None, PermissionError(), ProcessLookupError()])
def test_intermediate_parent_uses_signal_zero_without_procfs(monkeypatch, probe_error, caplog):
    stop = Mock()
    stop.is_set.side_effect = [False, False, True]
    probe = Mock(side_effect=probe_error)
    monkeypatch.setattr(utils, "os", SimpleNamespace(name="posix", getppid=lambda: 321, kill=probe))
    monkeypatch.setattr(utils.psutil, "pid_exists", Mock(side_effect=AssertionError("unexpected procfs probe")))
    runner = Mock()

    utils.monitor_parent_process(runner, 123, stop)

    probe.assert_called_once_with(123, 0)
    runner.stop.assert_called_once_with()
    assert "monitoring PID existence" in caplog.text
    if isinstance(probe_error, ProcessLookupError):
        stop.wait.assert_not_called()
    else:
        stop.wait.assert_called_once_with(1)


@pytest.mark.parametrize("shared_group", [False, True])
@pytest.mark.parametrize("cleanup_error", [None, PermissionError("procfs"), utils.psutil.AccessDenied(456)])
def test_worker_always_terminates_without_signalling_shared_group(monkeypatch, shared_group, cleanup_error, caplog):
    local_os = SimpleNamespace(
        name="posix",
        getpid=lambda: 456,
        getpgid=lambda pid: 123 if shared_group else pid,
        killpg=Mock(),
        kill=Mock(),
    )
    monkeypatch.setattr(utils, "os", local_os)
    monkeypatch.setattr(utils, "kill_child_processes", Mock(side_effect=cleanup_error))
    stop = Mock(is_set=lambda: True)

    utils.check_parent_alive(123, stop)

    if shared_group:
        local_os.kill.assert_called_once_with(456, signal.SIGKILL)
        local_os.killpg.assert_not_called()
    else:
        local_os.killpg.assert_called_once_with(456, signal.SIGKILL)
        local_os.kill.assert_not_called()
    if cleanup_error is not None:
        assert "Cannot clean up all worker descendants" in caplog.text


@pytest.mark.parametrize(
    "child_error", [utils.psutil.NoSuchProcess(789), PermissionError(), utils.psutil.AccessDenied(789)]
)
def test_cleanup_attempts_remaining_descendants(monkeypatch, child_error):
    failed = Mock()
    failed.kill.side_effect = child_error
    living = Mock()
    parent = Mock()
    parent.children.return_value = [failed, living]
    monkeypatch.setattr(utils.psutil, "Process", Mock(return_value=parent))

    if isinstance(child_error, utils.psutil.NoSuchProcess):
        utils.kill_child_processes(456)
    else:
        with pytest.raises(type(child_error)):
            utils.kill_child_processes(456)
    parent.children.assert_called_once_with(recursive=True)
    living.kill.assert_called_once_with()


@pytest.mark.parametrize("stage", ["lookup", "enumeration"])
def test_cleanup_tolerates_parent_exit(monkeypatch, stage):
    parent = Mock()
    factory = Mock(return_value=parent)
    if stage == "lookup":
        factory.side_effect = utils.psutil.NoSuchProcess(456)
    else:
        parent.children.side_effect = utils.psutil.NoSuchProcess(456)
    monkeypatch.setattr(utils.psutil, "Process", factory)

    utils.kill_child_processes(456)


@pytest.mark.parametrize("watchdog", ["simulator", "runner"])
def test_watchdog_stops_when_event_is_set_during_wait(monkeypatch, watchdog):
    stop = Mock()
    stop.is_set.side_effect = [False, False, True]
    local_os = SimpleNamespace(
        name="posix", getppid=lambda: 123, getpid=lambda: 456, getpgid=lambda pid: pid, killpg=Mock()
    )
    monkeypatch.setattr(utils, "os", local_os)
    monkeypatch.setattr(utils, "kill_child_processes", Mock())
    runner = Mock()

    if watchdog == "runner":
        utils.monitor_parent_process(runner, 123, stop)
        runner.stop.assert_called_once_with()
    else:
        utils.check_parent_alive(123, stop)
        local_os.killpg.assert_called_once_with(456, signal.SIGKILL)
    stop.wait.assert_called_once_with(1)
