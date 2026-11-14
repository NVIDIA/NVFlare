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

import json
import logging
import os
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from docker.types.containers import DeviceRequest
from requests import Response
from requests.exceptions import ReadTimeout

from docker import APIClient as DockerAPIClient

# ---------------------------------------------------------------------------
# Stub Docker runtime calls while keeping the SDK's device request normalization.
# ---------------------------------------------------------------------------
_docker_mock = ModuleType("docker")
_docker_errors = ModuleType("docker.errors")
_docker_types = ModuleType("docker.types")


class _NotFound(Exception):
    pass


class _APIError(Exception):
    pass


class _ImageNotFound(_NotFound):
    pass


_docker_errors.NotFound = _NotFound
_docker_errors.APIError = _APIError
_docker_errors.ImageNotFound = _ImageNotFound
_docker_mock.errors = _docker_errors
_docker_mock.types = _docker_types
_docker_types.DeviceRequest = DeviceRequest


class _Mount(dict):
    def __init__(self, target, source, type="volume", read_only=False, **kwargs):
        super().__init__(Target=target, Source=source, Type=type, ReadOnly=read_only, **kwargs)


_docker_types.Mount = _Mount

_docker_models = ModuleType("docker.models")
_docker_models_containers = ModuleType("docker.models.containers")
_docker_models_containers.RUN_CREATE_KWARGS = ["labels"]
_docker_models_containers.RUN_HOST_CONFIG_KWARGS = ["shm_size", "ipc_mode", "device_requests"]
_docker_models.containers = _docker_models_containers
_docker_mock.models = _docker_models

_docker_mock.from_env = MagicMock

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, JobConstants, ReservedKey
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.job_launcher_spec import JobProcessArgs, JobProcessEnv, JobReturnCode
from nvflare.app_common.dataset_config.api import WITHHELD_DATASET_CONFIG
from nvflare.app_common.resource_managers.gpu_resource_manager import GPUResourceManager
from nvflare.app_common.resource_managers.passthrough_resource_manager import PassthroughResourceManager
from nvflare.app_opt.job_launcher import docker_launcher as docker_module
from nvflare.app_opt.job_launcher.docker_launcher import (
    ClientDockerJobLauncher,
    DockerJobHandle,
    DockerJobLauncher,
    ServerDockerJobLauncher,
    _exit_code_to_return_code,
    _safe_workspace_child_path,
    _sanitize_container_name,
)
from nvflare.utils.job_launcher_utils import get_resource_manager_spec
from tests.timing_utils import ThreadGroup, isolate_time


@pytest.fixture(scope="module", autouse=True)
def _isolated_docker_boundary():
    # Scope the stub to this suite, including when another suite imported the
    # launcher first. Collection must not replace the SDK for unrelated tests.
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(docker_module, "docker", _docker_mock)
        for name, module in (
            ("docker", _docker_mock),
            ("docker.errors", _docker_errors),
            ("docker.types", _docker_types),
            ("docker.models", _docker_models),
            ("docker.models.containers", _docker_models_containers),
        ):
            patcher.setitem(sys.modules, name, module)
        yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_docker_client():
    dc = MagicMock()
    dc.ping.return_value = True
    dc.networks.get.return_value = MagicMock()
    return dc


def _make_launcher(cls=None, workspace="/ws", **kwargs):
    """Create a launcher with a pre-wired mock Docker client (no real Docker needed)."""
    if cls is None:
        cls = ClientDockerJobLauncher

    dc = _make_docker_client()
    with patch("docker.from_env", return_value=dc):
        launcher = cls.__new__(cls)
        DockerJobLauncher.__init__(launcher, workspace=workspace, **kwargs)
    launcher._docker_client = dc
    return launcher


def _make_handle(container_id="cid-1", container_name="test-container", docker_client=None, **kwargs):
    if docker_client is None:
        docker_client = _make_docker_client()
    return DockerJobHandle(
        container_id=container_id, container_name=container_name, docker_client=docker_client, **kwargs
    )


def _make_container(status="running", exit_code=0):
    c = MagicMock()
    c.status = status
    c.attrs = {"State": {"ExitCode": exit_code}}
    return c


def _mounts_by_target(mounts):
    return {m["Target"]: m for m in mounts}


# ---------------------------------------------------------------------------
# _sanitize_container_name
# ---------------------------------------------------------------------------


class TestSanitizeContainerName:
    def test_lowercase(self):
        assert _sanitize_container_name("MyContainer") == "mycontainer"

    def test_replaces_invalid_chars(self):
        assert _sanitize_container_name("foo/bar:baz") == "foo-bar-baz"

    def test_strips_leading_hyphens(self):
        assert _sanitize_container_name("-foo") == "foo"

    def test_fallback_on_empty(self):
        assert _sanitize_container_name("") == "nvflare-job"

    def test_allows_dots_underscores(self):
        assert _sanitize_container_name("foo.bar_baz") == "foo.bar_baz"


# ---------------------------------------------------------------------------
# _exit_code_to_return_code
# ---------------------------------------------------------------------------


class TestExitCodeToReturnCode:
    def test_zero_is_success(self):
        assert _exit_code_to_return_code(0) == JobReturnCode.SUCCESS

    def test_aborted_code_is_aborted(self):
        assert _exit_code_to_return_code(JobReturnCode.ABORTED) == JobReturnCode.ABORTED

    def test_nonzero_is_execution_error(self):
        assert _exit_code_to_return_code(1) == JobReturnCode.EXECUTION_ERROR
        assert _exit_code_to_return_code(127) == JobReturnCode.EXECUTION_ERROR


# ---------------------------------------------------------------------------
# _safe_workspace_child_path
# ---------------------------------------------------------------------------


class TestSafeWorkspaceChildPath:
    def test_returns_child_under_workspace(self):
        assert _safe_workspace_child_path("/workspace", "job-1") == "/workspace/job-1"

    def test_allows_reserved_workspace_name_when_requested(self):
        assert _safe_workspace_child_path("/workspace", "startup", allow_reserved=True) == "/workspace/startup"
        assert _safe_workspace_child_path("/workspace", "local", allow_reserved=True) == "/workspace/local"

    def test_rejects_path_escape(self):
        with pytest.raises(RuntimeError, match="single workspace child"):
            _safe_workspace_child_path("/workspace", "../other")

    def test_rejects_nested_child(self):
        with pytest.raises(RuntimeError, match="single workspace child"):
            _safe_workspace_child_path("/workspace", "job-1/../job-2")

    def test_rejects_reserved_workspace_name(self):
        with pytest.raises(RuntimeError, match="reserved workspace name"):
            _safe_workspace_child_path("/workspace", "local")

    def test_rejects_child_symlink(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        target = workspace / "job-2"
        target.mkdir()
        child = workspace / "job-1"
        try:
            child.symlink_to(target, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("symlinks are not supported on this filesystem")

        with pytest.raises(RuntimeError, match="must not be a symlink"):
            _safe_workspace_child_path(str(workspace), "job-1")


# ---------------------------------------------------------------------------
# DockerJobHandle — terminal_state pattern
# ---------------------------------------------------------------------------


class TestDockerJobHandleTerminalState:
    @pytest.mark.parametrize("observation", ["exited", "missing", "unavailable"])
    def test_restart_requires_confirmed_container_exit(self, observation):
        dc = _make_docker_client()
        if observation == "exited":
            dc.containers.get.return_value = _make_container("exited", exit_code=137)
        else:
            dc.containers.get.side_effect = _NotFound() if observation == "missing" else _APIError()
        handle = _make_handle(docker_client=dc)
        handle.poll()
        assert handle.can_restart() is (observation == "exited")
        handle._set_terminating()
        assert not handle.can_restart()

    def test_poll_returns_unknown_while_running(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("running")
        h = _make_handle(docker_client=dc)
        assert h.poll() == JobReturnCode.UNKNOWN

    def test_poll_returns_terminal_state_on_exited_success(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("exited", exit_code=0)
        h = _make_handle(docker_client=dc)
        rc = h.poll()
        assert rc == JobReturnCode.SUCCESS
        assert h.terminal_state == JobReturnCode.SUCCESS

    def test_poll_returns_execution_error_on_nonzero_exit(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("exited", exit_code=1)
        h = _make_handle(docker_client=dc)
        rc = h.poll()
        assert rc == JobReturnCode.EXECUTION_ERROR

    def test_poll_returns_aborted_on_dead(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("dead")
        h = _make_handle(docker_client=dc)
        rc = h.poll()
        assert rc == JobReturnCode.ABORTED

    def test_poll_does_not_query_docker_after_terminal(self):
        """Once terminal_state is set, poll() must return immediately without Docker calls."""
        dc = _make_docker_client()
        h = _make_handle(docker_client=dc)
        h.terminal_state = JobReturnCode.SUCCESS
        rc = h.poll()
        assert rc == JobReturnCode.SUCCESS
        dc.containers.get.assert_not_called()

    def test_poll_container_not_found_sets_aborted(self):
        dc = _make_docker_client()
        dc.containers.get.side_effect = _NotFound()
        h = _make_handle(docker_client=dc)
        # first call sets terminal_state via _get_container returning None
        rc = h.poll()
        assert h.terminal_state == JobReturnCode.ABORTED

    def test_terminal_state_set_once_never_cleared(self):
        dc = _make_docker_client()
        # First call: exited successfully
        dc.containers.get.return_value = _make_container("exited", exit_code=0)
        h = _make_handle(docker_client=dc)
        h.poll()
        assert h.terminal_state == JobReturnCode.SUCCESS
        # Change mock to return dead — terminal_state must not change
        dc.containers.get.return_value = _make_container("dead")
        rc = h.poll()
        assert rc == JobReturnCode.SUCCESS
        assert h.terminal_state == JobReturnCode.SUCCESS

    def test_wait_watcher_caches_exit_code_before_auto_remove(self):
        dc = _make_docker_client()
        dc.containers.get.side_effect = _NotFound()
        container = MagicMock()
        container.wait.return_value = {"StatusCode": 0}
        h = _make_handle(docker_client=dc, container=container, watch_exit=True)

        h.wait()

        assert h.terminal_state == JobReturnCode.SUCCESS
        assert h.poll() == JobReturnCode.SUCCESS

    def test_auto_removed_container_is_unknown_until_wait_watcher_finishes(self):
        dc = _make_docker_client()
        dc.containers.get.side_effect = _NotFound()
        wait_can_finish = threading.Event()

        def wait_for_exit():
            assert wait_can_finish.wait(timeout=5)
            return {"StatusCode": 0}

        container = MagicMock()
        container.wait.side_effect = wait_for_exit
        h = _make_handle(docker_client=dc, container=container, watch_exit=True)

        assert h.poll() == JobReturnCode.UNKNOWN
        assert h.terminal_state is None

        wait_can_finish.set()
        h.wait()
        assert h.terminal_state == JobReturnCode.SUCCESS

    @pytest.mark.parametrize("wait_result", [None, {}, {"StatusCode": None}, {"StatusCode": "bad"}])
    def test_wait_watcher_invalid_result_falls_back_to_container_poll(self, wait_result):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("exited", exit_code=0)
        container = MagicMock()
        container.wait.return_value = wait_result
        h = _make_handle(docker_client=dc, container=container)

        h.wait()

        assert h.terminal_state == JobReturnCode.SUCCESS

    def test_wait_watcher_api_error_falls_back_to_container_poll(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("exited", exit_code=0)
        container = MagicMock()
        container.wait.side_effect = _APIError("wait failed")
        h = _make_handle(docker_client=dc, container=container)

        h.wait()

        assert h.terminal_state == JobReturnCode.SUCCESS


# ---------------------------------------------------------------------------
# DockerJobHandle — terminate
# ---------------------------------------------------------------------------


class TestDockerJobHandleTerminate:
    def test_terminate_sets_terminal_state(self):
        dc = _make_docker_client()
        h = _make_handle(docker_client=dc)
        h.terminate()
        assert h.terminal_state == JobReturnCode.ABORTED

    def test_terminate_retains_ownership_on_api_error(self):
        dc = _make_docker_client()
        dc.containers.get.side_effect = _APIError("oops")
        h = _make_handle(docker_client=dc)
        h.terminate()
        assert h.terminal_state is None
        assert h.poll() == JobReturnCode.UNKNOWN

    def test_failed_stop_waits_through_query_errors_until_container_exits(self, monkeypatch):
        isolate_time(monkeypatch, "nvflare.app_opt.job_launcher.docker_launcher")
        dc = _make_docker_client()
        container = _make_container("running")
        container.stop.side_effect = _APIError("stop failed")
        dc.containers.get.return_value = container
        handle = _make_handle(docker_client=dc)
        handle.terminate()
        assert handle.terminal_state is None
        container.remove.assert_not_called()

        exited = _make_container("exited", exit_code=137)
        dc.containers.get.side_effect = [_APIError("query failed"), exited, exited]
        with patch("nvflare.app_opt.job_launcher.docker_launcher.time.sleep"):
            handle.wait()
        assert handle.terminal_state == JobReturnCode.ABORTED

    def test_terminate_container_not_found_still_sets_aborted(self):
        dc = _make_docker_client()
        dc.containers.get.side_effect = _NotFound()
        h = _make_handle(docker_client=dc)
        h.terminate()
        assert h.terminal_state == JobReturnCode.ABORTED

    def test_terminate_does_not_overwrite_existing_terminal_state(self):
        """If already terminated (e.g. SUCCESS), a second terminate() must not change it."""
        dc = _make_docker_client()
        dc.containers.get.side_effect = _NotFound()
        h = _make_handle(docker_client=dc)
        h.terminal_state = JobReturnCode.SUCCESS
        h.terminate()
        assert h.terminal_state == JobReturnCode.SUCCESS


class TestDockerJobHandleRemovalRace:
    @pytest.fixture
    def removal_race(self):
        dc = _make_docker_client()
        container = _make_container("exited", exit_code=0)
        error = _APIError("removal conflict")
        error.response = SimpleNamespace(status_code=409)
        error.explanation = "removal of container cid-1 is already in progress"
        container.remove.side_effect = error
        dc.containers.get.return_value = container
        # Unlimited startup waiting must not make cancellation cleanup unbounded.
        return _make_handle(docker_client=dc, timeout=None), container, error

    @pytest.mark.parametrize("status", ["created", "running", "exited"])
    @pytest.mark.parametrize("already_removed", [False, True])
    def test_conflict_is_benign_only_after_removal(self, removal_race, status, already_removed, caplog):
        handle, container, _ = removal_race
        container.status = status

        def finish_removal(**kwargs):
            handle.docker_client.containers.get.side_effect = _NotFound()
            if already_removed:
                raise _NotFound()
            return {"StatusCode": 0}

        container.wait.side_effect = finish_removal
        with caplog.at_level(logging.WARNING):
            handle.terminate()

        container.wait.assert_called_once_with(condition="removed", timeout=30)
        assert not caplog.records
        assert handle.poll() == JobReturnCode.ABORTED
        if status == "created":
            container.stop.assert_not_called()
        else:
            container.stop.assert_called_once_with(timeout=0)

    @pytest.mark.parametrize("status", ["created", "running"])
    @pytest.mark.parametrize("failure", ["still_present", "api_error", "timeout", "inspect_error"])
    def test_unconfirmed_removal_is_reported(self, removal_race, status, failure, caplog):
        handle, container, _ = removal_race
        container.status = status
        if failure == "api_error":
            container.wait.side_effect = _APIError("wait failed")
        elif failure == "timeout":
            container.wait.side_effect = ReadTimeout("removal timed out")
        elif failure == "inspect_error":

            def fail_inspection(**kwargs):
                handle.docker_client.containers.get.side_effect = _APIError("inspect failed")
                return {"StatusCode": 0}

            container.wait.side_effect = fail_inspection
        else:
            # Even a successful wait response is insufficient if the container still exists.
            container.wait.return_value = {"StatusCode": 0}

        with caplog.at_level(logging.WARNING):
            handle.terminate()

        container.wait.assert_called_once_with(condition="removed", timeout=30)
        assert any(record.levelno == logging.ERROR for record in caplog.records)
        assert handle.terminal_state == (None if status == "created" else JobReturnCode.ABORTED)

    @pytest.mark.parametrize("container_status", ["created", "running"])
    @pytest.mark.parametrize(
        "status, explanation",
        [
            (409, "container is running"),
            (500, "removal of container cid-1 is already in progress"),
            (403, "permission denied"),
            (None, "removal of container cid-1 is already in progress"),
        ],
    )
    def test_other_api_errors_are_reported(self, removal_race, container_status, status, explanation, caplog):
        handle, container, error = removal_race
        container.status = container_status
        error.response = SimpleNamespace(status_code=status) if status is not None else None
        error.explanation = explanation

        with caplog.at_level(logging.WARNING):
            handle.terminate()

        container.wait.assert_not_called()
        assert any(record.levelno == logging.ERROR for record in caplog.records)


# ---------------------------------------------------------------------------
# DockerJobHandle — natural-exit cleanup
# ---------------------------------------------------------------------------


class TestDockerJobHandleNaturalRemovalRace:
    @pytest.fixture
    def removal(self):
        dc = _make_docker_client()
        container = _make_container("exited", exit_code=0)
        conflict = _APIError("removal conflict")
        conflict.response = SimpleNamespace(status_code=409)
        conflict.explanation = "removal of container cid-1 is already in progress"
        container.remove.side_effect = conflict
        dc.containers.get.return_value = container
        return _make_handle(docker_client=dc, timeout=None), container, conflict

    @pytest.fixture
    def worker_factory(self, monkeypatch):
        # Keep the fake Thread factory local to the launcher, leaving pytest's
        # and the test harness's real threading primitives untouched.
        local_threading = SimpleNamespace(**vars(threading))
        factory = MagicMock()
        local_threading.Thread = factory
        monkeypatch.setattr(docker_module, "threading", local_threading)
        return factory

    @staticmethod
    def observe(handle, operation):
        if operation == "startup":
            assert handle.enter_states(["running"]) is False
        else:
            getattr(handle, operation)()
        assert handle.poll() == JobReturnCode.SUCCESS

    @pytest.mark.parametrize("operation", ["poll", "wait", "startup"])
    @pytest.mark.parametrize(
        "outcome", ["removed", "already_gone", "still_present", "api_error", "timeout", "inspect_error"]
    )
    def test_confirmation_runs_in_background(self, removal, worker_factory, operation, outcome, caplog):
        handle, container, _ = removal
        with caplog.at_level(logging.WARNING):
            self.observe(handle, operation)
            worker_factory.return_value.start.assert_called_once_with()
            container.wait.assert_not_called()
            assert not caplog.records
            # Even overlapping cleanup observations must start only one watcher.
            handle._remove_container()
            worker_factory.assert_called_once()

            def confirm(**kwargs):
                if outcome == "already_gone":
                    raise _NotFound()
                if outcome == "api_error":
                    raise _APIError("wait failed")
                if outcome == "timeout":
                    raise ReadTimeout("removal timed out")
                if outcome == "removed":
                    handle.docker_client.containers.get.side_effect = _NotFound()
                elif outcome == "inspect_error":
                    handle.docker_client.containers.get.side_effect = _APIError("inspect failed")
                return {"StatusCode": 0}

            container.wait.side_effect = confirm
            kwargs = worker_factory.call_args.kwargs
            assert kwargs["daemon"] is True
            kwargs["target"](*kwargs["args"])

        container.wait.assert_called_once_with(condition="removed", timeout=30)
        assert bool(caplog.records) is (outcome not in ("removed", "already_gone"))
        assert all(record.levelno == logging.WARNING for record in caplog.records)
        assert handle.poll() == JobReturnCode.SUCCESS

    @pytest.mark.parametrize("operation", ["poll", "wait", "startup"])
    @pytest.mark.parametrize(
        "status, explanation",
        [
            (409, "container is running"),
            (500, "removal of container cid-1 is already in progress"),
            (403, "permission denied"),
            (None, "unknown error"),
        ],
    )
    def test_other_errors_still_warn(self, removal, worker_factory, operation, status, explanation, caplog):
        handle, container, conflict = removal
        conflict.response = SimpleNamespace(status_code=status) if status is not None else None
        conflict.explanation = explanation
        with caplog.at_level(logging.WARNING):
            self.observe(handle, operation)
        worker_factory.assert_not_called()
        container.wait.assert_not_called()
        assert any(record.levelno == logging.WARNING for record in caplog.records)

    @pytest.mark.parametrize("operation", ["terminate", "poll"])
    @pytest.mark.parametrize("still_present", [True, False])
    def test_wait_error_body_is_reported_only_when_removal_is_unconfirmed(
        self, removal, worker_factory, operation, still_present, caplog
    ):
        handle, container, _ = removal
        reason = "unable to remove filesystem: device or resource busy"
        response = Response()
        response.status_code = 200
        response._content = json.dumps({"StatusCode": 0, "Error": {"Message": reason}}).encode()
        response.headers["Content-Type"] = "application/json"

        # Use the SDK's real wait response decoding with its HTTP boundary
        # mocked. HTTP 200 must not discard the failure carried in the JSON.
        with DockerAPIClient(base_url="http://127.0.0.1:2375", version="1.54") as api:
            with patch.object(api, "_post", return_value=response) as post:

                def wait(**kwargs):
                    result = api.wait(handle.container_id, **kwargs)
                    if not still_present:
                        handle.docker_client.containers.get.side_effect = _NotFound()
                    return result

                container.wait.side_effect = wait
                with caplog.at_level(logging.WARNING):
                    getattr(handle, operation)()
                    if operation == "poll":
                        kwargs = worker_factory.call_args.kwargs
                        kwargs["target"](*kwargs["args"])

                assert post.call_args.kwargs == {"timeout": 30, "params": {"condition": "removed"}}

        cleanup_records = [
            record
            for record in caplog.records
            if record.name == handle.logger.name and record.levelno >= logging.WARNING
        ]
        if still_present:
            expected_level = logging.ERROR if operation == "terminate" else logging.WARNING
            assert any(reason in record.getMessage() and record.levelno == expected_level for record in cleanup_records)
        else:
            assert not cleanup_records
        expected_result = JobReturnCode.ABORTED if operation == "terminate" else JobReturnCode.SUCCESS
        assert handle.poll() == expected_result

    def test_worker_start_failure_still_warns(self, removal, worker_factory, caplog):
        handle, container, _ = removal
        worker_factory.return_value.start.side_effect = RuntimeError("cannot start thread")
        with caplog.at_level(logging.WARNING):
            assert handle.poll() == JobReturnCode.SUCCESS
        container.wait.assert_not_called()
        assert any("cannot start thread" in record.getMessage() for record in caplog.records)

    def test_concurrent_cleanup_starts_one_watcher(self, removal, worker_factory):
        handle, container, conflict = removal
        deleting = threading.Barrier(2)

        def remove(**kwargs):
            deleting.wait(timeout=5)
            raise conflict

        container.remove.side_effect = remove
        with ThreadGroup() as workers:
            workers.start(handle._remove_container)
            workers.start(handle._remove_container)
        worker_factory.assert_called_once()
        worker_factory.return_value.start.assert_called_once_with()
        container.wait.assert_not_called()

    def test_poll_returns_while_confirmation_and_exit_watcher_are_pending(self, removal, caplog):
        handle, container, _ = removal
        exit_entered = threading.Event()
        removal_entered = threading.Event()
        finish_exit = threading.Event()
        finish_removal = threading.Event()
        observed = threading.Event()
        callback_errors = []
        result = []

        def wait_for_container(**kwargs):
            try:
                if kwargs.get("condition") == "removed":
                    assert kwargs == {"condition": "removed", "timeout": 30}
                    removal_entered.set()
                    finish_removal.wait()
                    handle.docker_client.containers.get.side_effect = _NotFound()
                else:
                    exit_entered.set()
                    finish_exit.wait()
                return {"StatusCode": 0}
            except BaseException as error:
                callback_errors.append(error)
                raise

        def poll():
            result.append(handle.poll())
            observed.set()

        container.wait.side_effect = wait_for_container
        try:
            with ThreadGroup(finish_exit, finish_removal) as workers, caplog.at_level(logging.WARNING):
                handle._start_exit_watcher(container)
                assert exit_entered.wait(5)
                workers.start(poll)
                assert removal_entered.wait(5)
                assert observed.wait(5), "poll waited for container removal"
                assert result == [JobReturnCode.SUCCESS]
                assert not finish_exit.is_set() and not finish_removal.is_set()
                assert handle._state_lock.acquire(blocking=False), "state lock held during Docker I/O"
                handle._state_lock.release()
                # Re-observation uses the cached outcome while confirmation waits.
                assert handle.poll() == JobReturnCode.SUCCESS
                handle.wait()
                assert not caplog.records
        finally:
            finish_exit.set()
            finish_removal.set()
            for watcher in (handle._exit_watcher, getattr(handle, "_removal_watcher", None)):
                if watcher is not None:
                    watcher.join(5)
                    assert not watcher.is_alive()
        assert not callback_errors


# ---------------------------------------------------------------------------
# DockerJobHandle — wait
# ---------------------------------------------------------------------------


class TestDockerJobHandleWait:
    @pytest.fixture
    def policy_clock(self, monkeypatch):
        timing = isolate_time(monkeypatch, docker_module)
        clock = SimpleNamespace(value=0.0, waits=0)
        timing.monotonic = lambda: clock.value

        def advance(timeout):
            clock.waits += 1
            assert clock.waits < 250, "Docker completion observation never yielded"
            clock.value += timeout

        timing.sleep = advance
        clock.advance = advance
        return clock

    @pytest.mark.parametrize("cancelled", [False, True])
    @pytest.mark.parametrize("watcher_pending", [False, True])
    def test_wait_yields_during_outage_then_recovers(self, policy_clock, cancelled, watcher_pending):
        dc = _make_docker_client()
        dc.containers.get.side_effect = _APIError("daemon unavailable")
        handle = _make_handle(docker_client=dc)
        if cancelled:
            handle.terminate()
        if watcher_pending:
            handle._exit_watcher = MagicMock()
            handle._exit_watch_done = MagicMock()
            handle._exit_watch_done.is_set.return_value = False
            handle._exit_watch_done.wait.side_effect = policy_clock.advance
        with pytest.raises(TimeoutError):
            handle.wait()
        assert policy_clock.value == 60.0
        assert handle.container_id == "cid-1"
        assert handle.terminal_state is None
        dc.containers.get.side_effect = None
        dc.containers.get.return_value = _make_container("exited", exit_code=0)
        handle.wait()
        assert handle.poll() == (JobReturnCode.ABORTED if cancelled else JobReturnCode.SUCCESS)

    @pytest.mark.parametrize("outage_after_live", [False, True])
    def test_wait_keeps_observing_confirmed_live_jobs(self, policy_clock, outage_after_live):
        dc = _make_docker_client()

        def observe(_identity):
            if policy_clock.value < 180:
                return _make_container("running")
            if outage_after_live:
                raise _APIError("daemon unavailable")
            return _make_container("exited", exit_code=0)

        dc.containers.get.side_effect = observe
        handle = _make_handle(docker_client=dc)
        if outage_after_live:
            with pytest.raises(TimeoutError):
                handle.wait()
            assert policy_clock.value == 239.0
            assert handle.terminal_state is None
        else:
            handle.wait()
            assert policy_clock.value == 180.0
            assert handle.poll() == JobReturnCode.SUCCESS

    def test_cancellation_does_not_renew_window_for_a_surviving_container(self, policy_clock):
        dc = _make_docker_client()
        container = _make_container("running")
        container.stop.side_effect = _APIError("stop not confirmed")
        dc.containers.get.return_value = container
        handle = _make_handle(docker_client=dc)
        handle.terminate()
        with pytest.raises(TimeoutError):
            handle.wait()
        assert policy_clock.value == 60.0
        assert handle.poll() == JobReturnCode.UNKNOWN
        container.remove.assert_not_called()

    @pytest.mark.parametrize("status", ["removing", "unknown"])
    def test_unconfirmed_container_state_does_not_renew_window(self, policy_clock, status):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container(status)
        handle = _make_handle(docker_client=dc)
        with pytest.raises(TimeoutError):
            handle.wait()
        assert policy_clock.value == 60.0
        assert handle.poll() == JobReturnCode.UNKNOWN

    @pytest.mark.parametrize("failure_kind", ["observation-timeout", "terminal-query-error"])
    def test_server_monitor_reports_pending_docker_cleanup_then_retires(
        self, policy_clock, monkeypatch, tmp_path, failure_kind
    ):
        from nvflare.apis.fl_constant import RunProcessKey
        from nvflare.private.fed.server.server_engine import ServerEngine

        timing = isolate_time(monkeypatch, "nvflare.private.fed.server.server_engine")
        dc = _make_docker_client()
        dc.containers.get.side_effect = (
            _APIError("daemon unavailable")
            if failure_kind == "observation-timeout"
            else [_make_container("exited", exit_code=0), ConnectionError("private-daemon-response")]
        )
        handle = _make_handle(docker_client=dc)
        info = {RunProcessKey.JOB_HANDLE: handle, RunProcessKey.PROCESS_FINISHED: True}
        engine = ServerEngine.__new__(ServerEngine)
        engine.lock, engine.logger, engine.engine_info = threading.Lock(), MagicMock(), MagicMock()
        engine.run_processes, engine.exception_run_processes = {"job-1": info}, {}
        engine.job_completion_times = {}
        if failure_kind == "observation-timeout":
            engine._remove_run_processes("job-1", max_wait=0)

        def recover(_interval):
            assert engine.run_processes["job-1"] is info
            assert not info.get(RunProcessKey.PROCESS_EXITED, False)
            dc.containers.get.side_effect = None
            dc.containers.get.return_value = _make_container("exited", exit_code=137)

        timing.sleep = MagicMock(side_effect=recover)
        with patch("nvflare.private.fed.server.server_engine.get_return_code", side_effect=lambda *args: handle.poll()):
            engine.wait_for_complete(str(tmp_path), "job-1", handle)
        timing.sleep.assert_called_once_with(1.0)
        assert "job-1" not in engine.run_processes
        assert handle.poll() == (
            JobReturnCode.ABORTED if failure_kind == "observation-timeout" else JobReturnCode.SUCCESS
        )
        engine.logger.warning.assert_called_once()
        assert "private-daemon-response" not in str(engine.logger.mock_calls)

    def test_cached_liveness_hint_tracks_errors_and_cancellation(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("running")
        handle = _make_handle(docker_client=dc)
        assert handle.last_observation_is_live() is False
        assert handle.poll() == JobReturnCode.UNKNOWN
        reads = dc.containers.get.call_count
        assert handle.last_observation_is_live() is True
        assert dc.containers.get.call_count == reads
        dc.containers.get.side_effect = _APIError("unavailable")
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.last_observation_is_live() is False
        dc.containers.get.side_effect = None
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.last_observation_is_live() is True
        handle._set_terminating()
        assert handle.last_observation_is_live() is False

    def test_wait_returns_immediately_if_terminal(self):
        h = _make_handle()
        h.terminal_state = JobReturnCode.SUCCESS
        h.wait()  # must not block

    def test_wait_sets_terminal_on_exited(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("exited", exit_code=0)
        h = _make_handle(docker_client=dc)
        h.wait()
        assert h.terminal_state == JobReturnCode.SUCCESS


# ---------------------------------------------------------------------------
# DockerJobHandle — enter_states / stuck detection
# ---------------------------------------------------------------------------


class TestDockerJobHandleEnterStates:
    def test_returns_true_when_state_reached(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("running")
        h = _make_handle(docker_client=dc)
        result = h.enter_states(["running"])
        assert result is True

    def test_returns_false_when_terminal_before_state(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("exited", exit_code=1)
        h = _make_handle(docker_client=dc)
        result = h.enter_states(["running"])
        assert result is False
        assert h.terminal_state == JobReturnCode.EXECUTION_ERROR

    def test_timeout_in_created_terminates_and_returns_false(self):
        dc = _make_docker_client()
        dc.containers.get.return_value = _make_container("created")
        h = _make_handle(docker_client=dc, timeout=1)
        result = h.enter_states(["running"])
        assert result is False
        assert h.terminal_state == JobReturnCode.ABORTED

    def test_returns_false_if_already_terminal(self):
        h = _make_handle()
        h.terminal_state = JobReturnCode.ABORTED
        result = h.enter_states(["running"])
        assert result is False


# ---------------------------------------------------------------------------
# DockerJobLauncher — init validation
# ---------------------------------------------------------------------------


class TestDockerJobLauncherInit:
    def test_rejects_whitespace_default_python_path(self):
        with pytest.raises(ValueError, match="default_python_path must be a non-empty string"):
            _make_launcher(default_python_path="   ")

    def test_raises_if_workspace_empty_and_no_env(self):
        """workspace is validated lazily in launch_job, not __init__."""
        with patch.dict("os.environ", {}, clear=True):
            launcher = ClientDockerJobLauncher.__new__(ClientDockerJobLauncher)
            DockerJobLauncher.__init__(launcher, workspace=None)
            launcher._docker_client = _make_docker_client()
            fl_ctx, _ = _make_fl_ctx()
            with pytest.raises(ValueError, match="workspace"):
                launcher.launch_job(_make_job_meta(), fl_ctx)

    def test_workspace_read_from_env_if_not_provided(self):
        dc = _make_docker_client()
        with patch("docker.from_env", return_value=dc):
            with patch.dict("os.environ", {"NVFL_DOCKER_WORKSPACE": "/host/ws"}):
                launcher = ClientDockerJobLauncher.__new__(ClientDockerJobLauncher)
                DockerJobLauncher.__init__(launcher, workspace=None)
        assert launcher.workspace == "/host/ws"

    def test_network_read_from_parent_runtime_env(self):
        with patch.dict("os.environ", {"NVFL_DOCKER_NETWORK": "nvflare-recipe-run"}):
            launcher = _make_launcher(network="configured-network")

        assert launcher.network == "nvflare-recipe-run"

    def test_raises_if_default_job_container_kwargs_contains_reserved_key(self):
        for reserved in (
            "volumes",
            "mounts",
            "network",
            "environment",
            "command",
            "name",
            "detach",
            "auto_remove",
            "user",
            "working_dir",
            # image is job-selected via docker_spec; a site-level default would
            # collide with the positional image arg at containers.run time
            "image",
        ):
            with pytest.raises(ValueError, match="reserved"):
                _make_launcher(default_job_container_kwargs={reserved: "anything"})

    def test_default_job_container_kwargs_non_reserved_accepted(self):
        launcher = _make_launcher(default_job_container_kwargs={"shm_size": "2g", "ipc_mode": "host"})
        assert launcher.default_job_container_kwargs == {"shm_size": "2g", "ipc_mode": "host"}

    def test_default_job_env_accepted(self):
        launcher = _make_launcher(default_job_env={"NCCL_P2P_DISABLE": "1"})
        assert launcher.default_job_env == {"NCCL_P2P_DISABLE": "1"}

    def test_raises_if_docker_not_reachable(self):
        """Docker connectivity is validated lazily in _get_docker_client."""
        dc = _make_docker_client()
        dc.ping.side_effect = Exception("connection refused")
        launcher = ClientDockerJobLauncher.__new__(ClientDockerJobLauncher)
        DockerJobLauncher.__init__(launcher, workspace="/ws")
        with patch("docker.from_env", return_value=dc):
            with pytest.raises(RuntimeError, match="cannot connect"):
                launcher._get_docker_client()

    def test_raises_if_network_not_found(self):
        """Network existence is validated lazily in _get_docker_client."""
        dc = _make_docker_client()
        dc.networks.get.side_effect = _NotFound()
        launcher = ClientDockerJobLauncher.__new__(ClientDockerJobLauncher)
        DockerJobLauncher.__init__(launcher, workspace="/ws")
        with patch("docker.from_env", return_value=dc):
            with pytest.raises(RuntimeError, match="does not exist"):
                launcher._get_docker_client()


# ---------------------------------------------------------------------------
# DockerJobLauncher — launch_job
# ---------------------------------------------------------------------------


_FAKE_STARTUP_FILES = ("rootCA.pem", "client.crt", "client.key", "fed_client.json")
_fake_startup_dir = None


@pytest.fixture(scope="module", autouse=True)
def _shared_startup_kit(tmp_path_factory):
    """A real startup kit directory, shared by the module, so the launcher can list files to bind."""
    global _fake_startup_dir
    _fake_startup_dir = str(tmp_path_factory.mktemp("startup"))
    for name in _FAKE_STARTUP_FILES:
        with open(os.path.join(_fake_startup_dir, name), "w") as f:
            f.write(name)
    yield
    _fake_startup_dir = None


def _make_workspace_obj(startup_dir=None, run_dir="/ws/job-1"):
    workspace_obj = MagicMock()
    workspace_obj.get_startup_kit_dir.return_value = startup_dir or _fake_startup_dir
    workspace_obj.get_run_dir.return_value = run_dir
    workspace_obj.get_app_custom_dir.return_value = ""
    workspace_obj.get_site_custom_dir.return_value = ""
    return workspace_obj


def _make_fl_ctx(
    job_id="job-1",
    exe_module="nvflare.private.fed.app.client.worker_process",
    parent_url="tcp://localhost:8002",
    parent_conn_sec=None,
    identity_name="site-1",
    workspace_path="/ws",
    set_list=None,
    num_of_gpus=None,
    workspace_obj=None,
    secure_mode=False,
    allocated_resources=None,
):
    if workspace_obj is None:
        workspace_obj = _make_workspace_obj()
    fl_ctx = MagicMock(spec=FLContext)
    fl_ctx.get_identity_name.return_value = identity_name

    # JOB_PROCESS_ARGS
    job_args = {
        JobProcessArgs.EXE_MODULE: ("", exe_module),
        JobProcessArgs.PARENT_URL: ("-u", parent_url),
        JobProcessArgs.WORKSPACE: ("-w", workspace_path),
        JobProcessArgs.STARTUP_DIR: ("-s", workspace_path + "/startup"),
    }
    if parent_conn_sec is not None:
        job_args[JobProcessArgs.PARENT_CONN_SEC] = ("--parent_conn_sec", parent_conn_sec)
    fl_ctx.get_prop.side_effect = lambda key, *a, **kw: {
        FLContextKey.JOB_PROCESS_ARGS: job_args,
        FLContextKey.WORKSPACE_OBJECT: workspace_obj,
        FLContextKey.ARGS: SimpleNamespace(set=set_list) if set_list is not None else None,
        FLContextKey.SECURE_MODE: secure_mode,
        FLContextKey.ALLOCATED_RESOURCES: allocated_resources,
    }.get(key)

    return fl_ctx, job_args


def _make_job_meta(job_id="job-1", site_name="site-1", docker_spec=None, resource_spec=None, study=None):
    meta = {
        JobConstants.JOB_ID: job_id,
        "deploy_map": {"app": [site_name]},
    }
    if study is not None:
        meta[JobMetaKey.STUDY.value] = study
    if resource_spec is not None:
        meta[JobMetaKey.RESOURCE_SPEC.value] = resource_spec
    else:
        spec = {"image": "nvflare/nvflare:test"}
        if docker_spec is not None:
            spec.update(docker_spec)
        meta["launcher_spec"] = {site_name: {"docker": spec}}
    return meta


class TestDockerJobLauncherLaunchJob:
    def test_launch_raises_if_image_missing_for_configured_site(self):
        launcher = _make_launcher()
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1", resource_spec={"site-1": {"docker": {}}})

        with pytest.raises(RuntimeError, match="no job image was specified"):
            launcher.launch_job(job_meta, fl_ctx)

    @pytest.mark.parametrize(
        "bad_image,type_name",
        [
            # Truthy non-string values.
            (123, "int"),
            (1.5, "float"),
            (True, "bool"),
            (["nvflare-job", "latest"], "list"),
            ({"name": "nvflare-job"}, "dict"),
            # Falsy non-None non-string values — also non-string, so the
            # isinstance(str) guard fires before the existing falsy-image
            # branch. Both paths are valid error reports; this set pins the
            # type-check path so future refactors don't accidentally let
            # `False` / `0` reach the docker daemon.
            (False, "bool"),
            (0, "int"),
            (0.0, "float"),
            ([], "list"),
            ({}, "dict"),
        ],
    )
    def test_launch_raises_if_image_is_not_a_string(self, bad_image, type_name):
        launcher = _make_launcher()
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1", docker_spec={"image": bad_image})

        with pytest.raises(
            RuntimeError,
            match=rf"launcher_spec docker image for site 'site-1' must be a string, got {type_name}",
        ):
            launcher.launch_job(job_meta, fl_ctx)

    def test_launch_returns_handle(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        container.status = "running"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        set_list = ["label=two words", "cj_launch_id=physical-1"]
        fl_ctx, _ = _make_fl_ctx(set_list=set_list)
        handle = launcher.launch_job(_make_job_meta(), fl_ctx)

        assert handle is not None
        assert isinstance(handle, DockerJobHandle)
        assert dc.containers.run.call_args[1]["auto_remove"] is True
        command = dc.containers.run.call_args.kwargs["command"]
        assert command[command.index("--set") + 1 :] == set_list
        set_list[-1] = "cj_launch_id=physical-2"
        replacement = launcher.launch_job(_make_job_meta(), fl_ctx)
        assert replacement.container_name != handle.container_name
        assert replacement.container_name.startswith("site-1-job-1-")
        command = dc.containers.run.call_args.kwargs["command"]
        assert command[command.index("--set") + 1 :] == set_list

    def test_launch_overrides_parent_url(self):
        """Launcher must derive parent_url from site name + port; localhost must not reach job container."""
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        container.status = "running"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, job_args = _make_fl_ctx(identity_name="site-1", parent_url="tcp://localhost:8004")
        launcher.launch_job(_make_job_meta(), fl_ctx)

        call_kwargs = dc.containers.run.call_args
        command = call_kwargs[1]["command"] if call_kwargs[1] else call_kwargs[0][1]
        command_str = " ".join(str(a) for a in command)
        # Must replace localhost with container name (site name)
        assert "localhost" not in command_str
        assert "tcp://site-1:8004" in command_str

    def test_launch_preserves_secure_parent_url(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx(
            identity_name="site-1",
            parent_url="stcp://localhost:8004/path?option=value",
            parent_conn_sec="mtls",
        )
        launcher.launch_job(_make_job_meta(), fl_ctx)

        command = dc.containers.run.call_args.kwargs["command"]
        assert "stcp://site-1:8004/path?option=value" in command
        assert command[command.index("--parent_conn_sec") + 1] == "mtls"

    @pytest.mark.parametrize(
        ("parent_url", "parent_conn_sec", "message"),
        [
            ("stcp://localhost:8004", "clear", "does not match"),
            ("tcp://localhost:8004", "mtls", "does not match"),
            ("tcp://localhost:8004", "tls", "requires clear or mTLS"),
            ("http://localhost:8004", "clear", "must use shared-file, tcp, or stcp"),
        ],
    )
    def test_launch_rejects_invalid_parent_security(self, parent_url, parent_conn_sec, message):
        launcher = _make_launcher()
        fl_ctx, _ = _make_fl_ctx(parent_url=parent_url, parent_conn_sec=parent_conn_sec)

        with pytest.raises(ValueError, match=message):
            launcher.launch_job(_make_job_meta(), fl_ctx)

    def test_launch_raises_on_missing_job_id(self):
        launcher = _make_launcher()
        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="JOB_ID"):
            launcher.launch_job({}, fl_ctx)

    def test_launch_raises_on_missing_job_process_args(self):
        launcher = _make_launcher()
        fl_ctx = MagicMock(spec=FLContext)
        fl_ctx.get_prop.return_value = None
        fl_ctx.get_identity_name.return_value = "site-1"
        with pytest.raises(RuntimeError):
            launcher.launch_job(_make_job_meta(), fl_ctx)

    def test_launch_preserves_and_mounts_shared_file_parent_url(self):
        launcher = _make_launcher(workspace="/host/workspace")
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        parent_url = "shared-file://0/lustre/nvflare/cellnet/lst_12345678?poll_interval=0.05"
        fl_ctx, _ = _make_fl_ctx(parent_url=parent_url)
        launcher.launch_job(_make_job_meta(), fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        command_str = " ".join(str(a) for a in call_kwargs["command"])
        assert parent_url in command_str
        mounts_by_target = _mounts_by_target(call_kwargs["mounts"])
        listener_mount = mounts_by_target["/lustre/nvflare/cellnet/lst_12345678"]
        assert listener_mount["Source"] == "/lustre/nvflare/cellnet/lst_12345678"
        assert listener_mount["ReadOnly"] is False

    def test_launch_rejects_malformed_shared_file_parent_url(self):
        launcher = _make_launcher(workspace="/host/workspace")
        fl_ctx, _ = _make_fl_ctx(parent_url="shared-file://lustre/not-placeholder")

        with pytest.raises(ValueError, match="invalid shared-file parent URL"):
            launcher.launch_job(_make_job_meta(), fl_ctx)

    @pytest.mark.parametrize("has_site_file", [True, False])
    def test_launch_covers_the_site_dataset_configuration(self, tmp_path, has_site_file):
        local_dir = tmp_path / "local"
        local_dir.mkdir()
        (local_dir / "log_config.json").write_text("{}")
        if has_site_file:
            (local_dir / "datasets.yaml").write_text("format_version: 1\nstudies: {}\n")  # covers every Study
        workspace_obj = _make_workspace_obj()
        workspace_obj.get_site_config_dir.return_value = str(local_dir)
        workspace_obj.get_root_dir.return_value = str(tmp_path)
        launcher = _make_launcher(workspace="/host/workspace")
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx(workspace_obj=workspace_obj)
        launcher.launch_job(_make_job_meta(), fl_ctx)

        mounts = dc.containers.run.call_args[1]["mounts"]
        targets = [m["Target"] for m in mounts]
        # local/ stays bound whole, so the job sees later edits such as a logging-config reload
        assert _mounts_by_target(mounts)["/var/tmp/nvflare/workspace/local"]["Source"] == "/host/workspace/local"
        cover = _mounts_by_target(mounts).get("/var/tmp/nvflare/workspace/local/datasets.yaml")
        if not has_site_file:
            assert cover is None
            return
        assert cover == {
            "Target": "/var/tmp/nvflare/workspace/local/datasets.yaml",
            "Source": "/host/workspace/.nvflare_withheld_datasets.yaml",
            "Type": "bind",
            "ReadOnly": True,
        }
        assert targets.index(cover["Target"]) > targets.index("/var/tmp/nvflare/workspace/local")
        assert (tmp_path / ".nvflare_withheld_datasets.yaml").read_bytes() == WITHHELD_DATASET_CONFIG

    def test_launch_workspace_bind_mounted(self):
        launcher = _make_launcher(workspace="/host/workspace")
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(), fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        mounts = call_kwargs["mounts"]
        assert mounts[0]["Target"] == "/var/tmp/nvflare/workspace"
        startup_targets = [m["Target"] for m in mounts if m["Target"].startswith("/var/tmp/nvflare/workspace/startup")]
        # the kit is bound file by file, without private keys, ahead of local/ and the job workspace
        assert startup_targets == [
            f"/var/tmp/nvflare/workspace/startup/{name}" for name in ("client.crt", "fed_client.json", "rootCA.pem")
        ]
        assert mounts[len(startup_targets) + 1]["Target"] == "/var/tmp/nvflare/workspace/local"
        assert mounts[len(startup_targets) + 2]["Target"] == "/var/tmp/nvflare/workspace/job-1"

        mounts_by_target = _mounts_by_target(call_kwargs["mounts"])
        assert mounts_by_target["/var/tmp/nvflare/workspace"] == {
            "Target": "/var/tmp/nvflare/workspace",
            "Source": None,
            "Type": "tmpfs",
            "ReadOnly": False,
            "tmpfs_mode": 0o1777,
        }
        assert mounts_by_target["/var/tmp/nvflare/workspace/startup/rootCA.pem"] == {
            "Target": "/var/tmp/nvflare/workspace/startup/rootCA.pem",
            "Source": "/host/workspace/startup/rootCA.pem",
            "Type": "bind",
            "ReadOnly": True,
        }
        assert "/var/tmp/nvflare/workspace/startup/client.key" not in mounts_by_target
        assert mounts_by_target["/var/tmp/nvflare/workspace/local"] == {
            "Target": "/var/tmp/nvflare/workspace/local",
            "Source": "/host/workspace/local",
            "Type": "bind",
            "ReadOnly": True,
        }
        assert mounts_by_target["/var/tmp/nvflare/workspace/job-1"] == {
            "Target": "/var/tmp/nvflare/workspace/job-1",
            "Source": "/host/workspace/job-1",
            "Type": "bind",
            "ReadOnly": False,
        }

    def test_secure_launch_with_job_credential_binds_startup_files_without_keys(self, tmp_path):
        startup = tmp_path / "startup"
        startup.mkdir()
        for name in ("rootCA.pem", "client.crt", "client.key", "fed_client.json"):
            (startup / name).write_text(name)
        run_dir = tmp_path / "job-1"
        (run_dir / "job_cert").mkdir(parents=True)
        (run_dir / "job_cert" / "job.crt").write_text("cert")
        (run_dir / "job_cert" / "job.key").write_text("key")
        workspace_obj = _make_workspace_obj(startup_dir=str(startup), run_dir=str(run_dir))

        launcher = _make_launcher(workspace="/host/workspace")
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")
        fl_ctx, _ = _make_fl_ctx(
            workspace_obj=workspace_obj, parent_url="stcp://localhost:8002", parent_conn_sec="mtls", secure_mode=True
        )

        launcher.launch_job(_make_job_meta(), fl_ctx)

        mounts_by_target = _mounts_by_target(dc.containers.run.call_args[1]["mounts"])
        assert "/var/tmp/nvflare/workspace/startup" not in mounts_by_target
        assert "/var/tmp/nvflare/workspace/startup/client.key" not in mounts_by_target
        for name in ("rootCA.pem", "client.crt", "fed_client.json"):
            assert mounts_by_target[f"/var/tmp/nvflare/workspace/startup/{name}"] == {
                "Target": f"/var/tmp/nvflare/workspace/startup/{name}",
                "Source": f"/host/workspace/startup/{name}",
                "Type": "bind",
                "ReadOnly": True,
            }
        assert mounts_by_target["/var/tmp/nvflare/workspace/job-1"]["ReadOnly"] is False

    def test_secure_launch_without_job_credential_is_refused(self, tmp_path):
        launcher = _make_launcher(workspace="/host/workspace")
        dc = launcher._docker_client
        fl_ctx, _ = _make_fl_ctx(
            workspace_obj=_make_workspace_obj(run_dir=str(tmp_path / "job-1")),
            parent_url="stcp://localhost:8002",
            parent_conn_sec="mtls",
            secure_mode=True,
        )

        with pytest.raises(RuntimeError, match="no job credential"):
            launcher.launch_job(_make_job_meta(), fl_ctx)

        dc.containers.run.assert_not_called()

    @pytest.mark.parametrize("parent_conn_sec", [None, "clear"])
    def test_secure_launch_rejects_clear_parent_link(self, parent_conn_sec):
        launcher = _make_launcher(workspace="/host/workspace")
        fl_ctx, _ = _make_fl_ctx(parent_url="tcp://localhost:8002", parent_conn_sec=parent_conn_sec, secure_mode=True)

        with pytest.raises(ValueError, match="requires an mTLS parent connection"):
            launcher.launch_job(_make_job_meta(), fl_ctx)

        launcher._docker_client.containers.run.assert_not_called()

    def test_launch_rejects_job_workspace_path_escape(self):
        launcher = _make_launcher(workspace="/host/workspace")
        dc = launcher._docker_client

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="single workspace child"):
            launcher.launch_job(_make_job_meta(job_id="../other"), fl_ctx)

        dc.containers.run.assert_not_called()

    def test_launch_no_docker_socket_in_job_container(self):
        """Job containers must never receive the Docker socket."""
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(), fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        mounts = call_kwargs.get("mounts", [])
        assert all(m["Source"] != "/var/run/docker.sock" for m in mounts)

    def test_launch_merges_default_job_env(self):
        launcher = _make_launcher(default_job_env={"NCCL_P2P_DISABLE": "1"})
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(), fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        environment = call_kwargs["environment"]
        assert environment["NCCL_P2P_DISABLE"] == "1"
        assert "USER" in environment
        assert "HOME" in environment

    def test_launcher_env_overrides_default_job_env(self):
        launcher = _make_launcher(default_job_env={"USER": "wrong", "HOME": "/bad/home"})
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        with patch.dict("os.environ", {"USER": "actual-user", "HOME": "/real/home"}, clear=False):
            fl_ctx, _ = _make_fl_ctx()
            launcher.launch_job(_make_job_meta(), fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        environment = call_kwargs["environment"]
        assert environment["USER"] == "actual-user"
        assert environment["HOME"] == "/real/home"

    def test_launch_python_path_from_launcher_spec_overrides_default(self):
        launcher = _make_launcher(default_python_path="/usr/bin/python")
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1", docker_spec={"python_path": "/opt/conda/bin/python"})
        launcher.launch_job(job_meta, fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs["command"][0] == "/opt/conda/bin/python"
        assert "python_path" not in call_kwargs

    def test_launch_rejects_whitespace_python_path(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1", docker_spec={"python_path": "   "})

        with pytest.raises(RuntimeError, match="python_path.*non-empty string"):
            launcher.launch_job(job_meta, fl_ctx)
        dc.containers.run.assert_not_called()

    def test_launch_gpu_via_resource_spec_num_of_gpus(self):
        """num_of_gpus in resource_spec.docker is translated to device_requests for the job container."""
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx(identity_name="site-1", allocated_resources={1: 1, 3: 1})
        job_meta = _make_job_meta(site_name="site-1", docker_spec={"num_of_gpus": 2})
        launcher.launch_job(job_meta, fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        device_requests = call_kwargs.get("device_requests")
        assert device_requests == [{"DeviceIDs": ["1", "3"], "Capabilities": [["gpu"]]}]

    def test_launch_rejects_job_controlled_device_requests(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(
            site_name="site-1",
            docker_spec={"num_of_gpus": 1, "device_requests": [{"Count": 4, "Capabilities": [["gpu"]]}]},
        )

        with pytest.raises(RuntimeError, match="unsupported job-controlled Docker option"):
            launcher.launch_job(job_meta, fl_ctx)
        dc.containers.run.assert_not_called()

    @pytest.mark.parametrize(
        "field",
        ["privileged", "pid_mode", "ipc_mode", "devices", "cap_add", "security_opt", "network_mode", "volumes"],
    )
    def test_launch_rejects_isolation_sensitive_job_options(self, field):
        launcher = _make_launcher()
        dc = launcher._docker_client
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1", docker_spec={field: "attacker-controlled"})

        with pytest.raises(RuntimeError, match="unsupported job-controlled Docker option"):
            launcher.launch_job(job_meta, fl_ctx)
        dc.containers.run.assert_not_called()

    def test_launch_rejects_entrypoint_without_locally_authorized_byoc(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1", docker_spec={"entrypoint": "/bin/sh"})

        with pytest.raises(RuntimeError, match="job Docker spec for site 'site-1'.*lacks locally authorized BYOC"):
            launcher.launch_job(job_meta, fl_ctx)
        dc.containers.run.assert_not_called()

    @pytest.mark.parametrize("num_of_gpus", [True, False, "1", 1.5, -1, None])
    def test_launch_rejects_invalid_num_of_gpus(self, num_of_gpus):
        launcher = _make_launcher()
        dc = launcher._docker_client
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1", docker_spec={"num_of_gpus": num_of_gpus})

        with pytest.raises(RuntimeError, match="num_of_gpus.*integer greater than or equal to 0"):
            launcher.launch_job(job_meta, fl_ctx)
        dc.containers.run.assert_not_called()

    def test_launch_forwards_entrypoint_after_local_byoc_authorization(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1", docker_spec={"entrypoint": ["/bin/sh", "-c"]})
        job_meta[AppValidationKey.BYOC] = True

        launcher.launch_job(job_meta, fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs["entrypoint"] == ["/bin/sh", "-c"]
        assert call_kwargs["command"][0:4] == [
            "/usr/local/bin/python",
            "-u",
            "-m",
            "nvflare.private.fed.app.client.worker_process",
        ]

    def test_launch_num_of_gpus_overrides_default_device_requests(self):
        """Job-level num_of_gpus must override site-level default device_requests."""
        launcher = _make_launcher(
            default_job_container_kwargs={"device_requests": [{"Count": 1, "Capabilities": [["gpu"]]}]}
        )
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx(identity_name="site-1", allocated_resources={1: 1, 3: 1})
        job_meta = _make_job_meta(site_name="site-1", docker_spec={"num_of_gpus": 2})
        launcher.launch_job(job_meta, fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs.get("device_requests") == [{"DeviceIDs": ["1", "3"], "Capabilities": [["gpu"]]}]

    def test_launch_num_of_gpus_mixed_with_mode_keys_ignored(self):
        """num_of_gpus at the site level alongside mode keys (nested format) is treated as nested —
        the site-level num_of_gpus is not used as a flat fallback."""
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(
            site_name="site-1",
            resource_spec={"site-1": {"docker": {"image": "nvflare:test"}, "num_of_gpus": 2}},
        )
        launcher.launch_job(job_meta, fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs.get("device_requests") is None

    def test_launch_num_of_gpus_from_flat_resource_spec(self):
        """Option 4: num_of_gpus in flat resource_spec[site] is used by Docker launcher."""
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx(identity_name="site-1", allocated_resources={1: 1, 3: 1})
        job_meta = _make_job_meta(site_name="site-1")
        job_meta[JobMetaKey.RESOURCE_SPEC.value] = {"site-1": {"num_of_gpus": 2}}
        launcher.launch_job(job_meta, fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs.get("device_requests") == [{"DeviceIDs": ["1", "3"], "Capabilities": [["gpu"]]}]

    def test_launch_rejects_gpu_request_without_allocation(self):
        launcher = _make_launcher()
        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="matching GPUResourceManager allocation"):
            launcher.launch_job(_make_job_meta(docker_spec={"num_of_gpus": 1}), fl_ctx)
        launcher._docker_client.containers.run.assert_not_called()

    @pytest.mark.parametrize("source", ["portable", "job", "site", "study"])
    @pytest.mark.parametrize("pinned", [False, True])
    @pytest.mark.parametrize("cls", [ServerDockerJobLauncher, ClientDockerJobLauncher])
    def test_server_and_passthrough_gpu_jobs_preserve_native_requests(self, tmp_path, source, pinned, cls):
        request = {"DeviceIDs": ["3"], "Capabilities": [["gpu"]]} if pinned else {"Count": 2, "Capabilities": [["gpu"]]}
        defaults = {"device_requests": [request]} if source == "site" else {}
        launcher = _make_launcher(cls=cls, default_job_container_kwargs=defaults)
        if source == "study":
            local = tmp_path / "local"
            local.mkdir()
            import yaml

            (local / "study_runtime.yaml").write_text(
                yaml.safe_dump(
                    {
                        "format_version": 2,
                        "studies": {"study-a": {"docker_kwargs": {"device_requests": [request]}}},
                    }
                )
            )
            launcher.WORKSPACE_MOUNT = str(tmp_path)
        dc = launcher._docker_client
        dc.containers.get.return_value = _make_container("running")
        dc.containers.run.return_value = MagicMock(id="server-job")
        site = "server" if cls is ServerDockerJobLauncher else "site-1"
        ctx, _ = _make_fl_ctx(identity_name=site)
        ctx.get_engine().get_component.return_value = PassthroughResourceManager()
        meta = _make_job_meta(site_name=site, docker_spec={"num_of_gpus": 2} if source == "job" else {})
        if source == "portable":
            meta[JobMetaKey.RESOURCE_SPEC.value] = {site: {"num_of_gpus": 2}}
        if source == "study":
            meta[JobMetaKey.STUDY.value] = "study-a"
        launcher.launch_job(meta, ctx)
        actual = dc.containers.run.call_args.kwargs["device_requests"][0]
        expected = request if source in ("site", "study") else {"Count": 2, "Capabilities": [["gpu"]]}
        assert DeviceRequest(**actual) == DeviceRequest(**expected)
        assert "NVIDIA_VISIBLE_DEVICES" not in dc.containers.run.call_args.kwargs["environment"]

    def test_launch_portable_cpu_and_memory(self):
        launcher = _make_launcher(default_job_container_kwargs={"nano_cpus": 1, "mem_limit": 1})
        dc = launcher._docker_client
        container = MagicMock(id="abc123")
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = _make_job_meta(site_name="site-1")
        job_meta[JobMetaKey.RESOURCE_SPEC.value] = {
            "@default": {"num_of_cpus": 4, "memory": "8Gi"},
            "site-1": {"num_of_cpus": 6},
        }

        launcher.launch_job(job_meta, fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs["nano_cpus"] == 6_000_000_000
        assert call_kwargs["mem_limit"] == 8 * 1024**3

    def test_launch_image_from_launcher_spec_default(self):
        """launcher_spec 'default' key applies to all sites that have no explicit entry."""
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        job_meta = {
            JobConstants.JOB_ID: "job-1",
            JobMetaKey.JOB_LAUNCHER_SPEC.value: {
                "default": {"docker": {"image": "default/img:v1"}},
            },
        }
        launcher.launch_job(job_meta, fl_ctx)

        assert dc.containers.run.call_args[0][0] == "default/img:v1"

    @pytest.mark.parametrize("cls", [ClientDockerJobLauncher, ServerDockerJobLauncher])
    @pytest.mark.parametrize("visible_devices", [None, "all"])
    def test_launch_no_gpu_request_preserves_site_visibility(self, cls, visible_devices):
        env = {"NVIDIA_VISIBLE_DEVICES": visible_devices} if visible_devices is not None else {}
        launcher = _make_launcher(cls=cls, default_job_env=env)
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(), fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs.get("device_requests") is None
        expected = visible_devices or ("void" if cls is ClientDockerJobLauncher else None)
        assert call_kwargs["environment"].get("NVIDIA_VISIBLE_DEVICES") == expected

    def test_launch_status_error_returns_handle_without_releasing_gpus(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        dc.containers.get.side_effect = _APIError("daemon unavailable")
        dc.containers.run.return_value.wait.side_effect = _APIError("daemon unavailable")
        manager = GPUResourceManager(1, 0, ignore_host=True, exclusive=True)
        requirement = {"num_of_gpus": 1}
        resource_ctx = FLContext()
        _, token = manager.check_resources(requirement, resource_ctx)
        allocation = manager.allocate_resources(requirement, token, resource_ctx)
        ctx, _ = _make_fl_ctx(allocated_resources=allocation)
        with (
            patch.object(DockerJobHandle, "enter_states", side_effect=RuntimeError("status failed")),
            patch.object(DockerJobHandle, "wait") as wait,
        ):
            handle = launcher.launch_job(_make_job_meta(docker_spec=requirement), ctx)
        wait.assert_not_called()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert not manager.check_resources(requirement, resource_ctx)[0]
        dc.containers.get.side_effect = None
        dc.containers.get.return_value = _make_container("exited", exit_code=137)
        handle.wait()
        assert handle.poll() == JobReturnCode.ABORTED
        manager.free_resources(allocation, token, resource_ctx)
        assert manager.check_resources(requirement, resource_ctx)[0]

    def test_launch_always_returns_handle_even_if_not_running(self):
        """Launcher must always return a handle — caller detects failure via poll()."""
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        # Container never reaches RUNNING (stuck in created → terminated)
        dc.containers.get.return_value = _make_container("exited", exit_code=1)

        fl_ctx, _ = _make_fl_ctx()
        handle = launcher.launch_job(_make_job_meta(), fl_ctx)

        assert handle is not None

    def test_launch_image_not_found_raises(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        dc.containers.run.side_effect = _ImageNotFound("no such image")

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="not found"):
            launcher.launch_job(_make_job_meta(), fl_ctx)


# ---------------------------------------------------------------------------
# DockerJobLauncher — container kwargs merge (site-level defaults + job-level docker_spec)
# ---------------------------------------------------------------------------


class TestContainerKwargsMerge:
    def _run_launch(self, launcher, job_meta):
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")
        fl_ctx, _ = _make_fl_ctx(identity_name="site-1")
        launcher.launch_job(job_meta, fl_ctx)
        return dc.containers.run.call_args[1]

    def test_site_kwargs_passed_when_no_job_kwargs(self):
        launcher = _make_launcher(default_job_container_kwargs={"ipc_mode": "host"})
        call_kwargs = self._run_launch(launcher, _make_job_meta())
        assert call_kwargs.get("ipc_mode") == "host"

    def test_job_kwargs_from_docker_spec_passed(self):
        launcher = _make_launcher()
        job_meta = _make_job_meta(docker_spec={"shm_size": "8g"})
        call_kwargs = self._run_launch(launcher, job_meta)
        assert call_kwargs.get("shm_size") == "8g"

    def test_job_and_site_kwargs_merged(self):
        launcher = _make_launcher(default_job_container_kwargs={"ipc_mode": "host"})
        job_meta = _make_job_meta(docker_spec={"shm_size": "8g"})
        call_kwargs = self._run_launch(launcher, job_meta)
        assert call_kwargs.get("ipc_mode") == "host"
        assert call_kwargs.get("shm_size") == "8g"

    def test_job_kwargs_override_site_kwargs_on_conflict(self):
        launcher = _make_launcher(default_job_container_kwargs={"shm_size": "2g"})
        job_meta = _make_job_meta(docker_spec={"shm_size": "8g"})
        call_kwargs = self._run_launch(launcher, job_meta)
        assert call_kwargs.get("shm_size") == "8g"

    def test_no_kwargs_results_in_no_extra_keys(self):
        launcher = _make_launcher()
        call_kwargs = self._run_launch(launcher, _make_job_meta())
        assert "shm_size" not in call_kwargs
        assert "ipc_mode" not in call_kwargs


# ---------------------------------------------------------------------------
# DockerJobLauncher — image allowlist
# ---------------------------------------------------------------------------


class TestHandleEvent:
    def test_handle_event_always_adds_launcher(self):
        launcher = _make_launcher()
        fl_ctx, _ = _make_fl_ctx()

        with patch("nvflare.app_opt.job_launcher.docker_launcher.add_launcher") as mock_add:
            launcher.handle_event(EventType.BEFORE_JOB_LAUNCH, fl_ctx)
            mock_add.assert_called_once()


# ---------------------------------------------------------------------------
# ClientDockerJobLauncher / ServerDockerJobLauncher — get_module_args
# ---------------------------------------------------------------------------


class TestGetModuleArgs:
    def test_client_launcher_is_concrete(self):
        """ClientDockerJobLauncher must implement get_module_args (not abstract)."""
        launcher = _make_launcher(cls=ClientDockerJobLauncher)
        result = launcher.get_module_args({})
        assert isinstance(result, dict)

    def test_server_launcher_is_concrete(self):
        launcher = _make_launcher(cls=ServerDockerJobLauncher)
        result = launcher.get_module_args({})
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# DockerJobLauncher — credential transport (env, never argv)
# ---------------------------------------------------------------------------


class TestDockerCredentialTransport:
    def test_credentials_in_env_not_command(self):
        launcher = _make_launcher()
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, job_args = _make_fl_ctx()
        job_args.update(
            {
                JobProcessArgs.AUTH_TOKEN: ("-t", "secret-token"),
                JobProcessArgs.TOKEN_SIGNATURE: ("-ts", "secret-signature"),
                JobProcessArgs.SSID: ("-d", "secret-ssid"),
            }
        )
        launcher.launch_job(_make_job_meta(), fl_ctx)

        run_kwargs = dc.containers.run.call_args[1]
        environment = run_kwargs["environment"]
        assert environment[JobProcessEnv.AUTH_TOKEN] == "secret-token"
        assert environment[JobProcessEnv.TOKEN_SIGNATURE] == "secret-signature"
        assert environment[JobProcessEnv.SSID] == "secret-ssid"
        assert "secret-" not in " ".join(str(a) for a in run_kwargs["command"])


# ---------------------------------------------------------------------------
# DockerJobLauncher — study_runtime.yaml (v2)
# ---------------------------------------------------------------------------


class TestDockerJobLauncherStudyRuntime:
    def _write_study_runtime(self, tmp_path, text):
        local_dir = tmp_path / "local"
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "study_runtime.yaml").write_text(text, encoding="utf-8")

    def _make_v2_launcher(self, tmp_path, cls=None):
        launcher = _make_launcher(cls=cls)
        launcher.WORKSPACE_MOUNT = str(tmp_path)
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")
        return launcher, dc

    @pytest.mark.parametrize("cls", [ClientDockerJobLauncher, ServerDockerJobLauncher])
    def test_env_and_secret_env_injected(self, tmp_path, monkeypatch, cls):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    env:\n"
            "      DB_HOST: postgres.internal\n"
            "      NVIDIA_VISIBLE_DEVICES: '3'\n"
            "      USER: site-user\n"
            "    secret_env:\n"
            "      DB_PASSWORD: {source: NVFL_STUDY_A_DB_PASSWORD, key: password}\n",
        )
        monkeypatch.setenv("NVFL_STUDY_A_DB_PASSWORD", "s3cret")
        launcher, dc = self._make_v2_launcher(tmp_path, cls=cls)
        launcher.default_job_env = {"NVIDIA_VISIBLE_DEVICES": "all"}

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)

        environment = dc.containers.run.call_args[1]["environment"]
        assert environment["DB_HOST"] == "postgres.internal"
        assert environment["DB_PASSWORD"] == "s3cret"
        assert environment["NVIDIA_VISIBLE_DEVICES"] == "3"
        # launcher-controlled variables win over site-provided ones
        assert environment["USER"] != "site-user"

    def test_missing_secret_env_source_raises(self, tmp_path, monkeypatch):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    secret_env:\n"
            "      DB_PASSWORD: {source: NVFL_STUDY_A_MISSING, key: password}\n",
        )
        monkeypatch.delenv("NVFL_STUDY_A_MISSING", raising=False)
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="NVFL_STUDY_A_MISSING"):
            launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)
        dc.containers.run.assert_not_called()

    def test_datasets_and_secret_mounts_bind_mounted(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    datasets:\n"
            "      training:\n"
            "        source: /host/data/train\n"
            "        mode: ro\n"
            "    secret_mounts:\n"
            "      db-ca:\n"
            "        source: /host/secrets/db-ca\n"
            "        mount_path: /var/run/nvflare/secrets/db-ca\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)

        mounts_by_target = _mounts_by_target(dc.containers.run.call_args[1]["mounts"])
        assert mounts_by_target["/data/study-a/training"] == {
            "Target": "/data/study-a/training",
            "Source": "/host/data/train",
            "Type": "bind",
            "ReadOnly": True,
        }
        assert mounts_by_target["/var/run/nvflare/secrets/db-ca"] == {
            "Target": "/var/run/nvflare/secrets/db-ca",
            "Source": "/host/secrets/db-ca",
            "Type": "bind",
            "ReadOnly": True,
        }

    def test_rejects_secret_mount_items(self, tmp_path):
        # items is a K8s Secret projection concept; on Docker the admin scopes the
        # source directory instead. Silently mounting the whole directory would
        # expose sibling files the site tried to project out.
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    secret_mounts:\n"
            "      db-ca:\n"
            "        source: /host/secrets\n"
            "        mount_path: /var/run/nvflare/secrets/db-ca\n"
            "        items:\n"
            "          ca.crt: ca.crt\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(ValueError, match="Kubernetes-only"):
            launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)
        dc.containers.run.assert_not_called()

    def test_study_container_image_used_when_job_meta_has_none(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    container:\n      image: registry.example.com/study:v9\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(study="study-a", docker_spec={"image": None}), fl_ctx)

        assert dc.containers.run.call_args[0][0] == "registry.example.com/study:v9"

    def test_job_meta_image_wins_over_study_container_image(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    container:\n      image: registry.example.com/study:v9\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)

        assert dc.containers.run.call_args[0][0] == "nvflare/nvflare:test"

    def test_missing_image_error_mentions_study_runtime(self, tmp_path):
        self._write_study_runtime(tmp_path, "format_version: 2\nstudies: {}\n")
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="container.image"):
            launcher.launch_job(_make_job_meta(study="study-a", docker_spec={"image": None}), fl_ctx)
        dc.containers.run.assert_not_called()

    def test_docker_kwargs_applied_to_job_container(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    docker_kwargs:\n"
            "      shm_size: 8g\n"
            "      ipc_mode: host\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs["shm_size"] == "8g"
        assert call_kwargs["ipc_mode"] == "host"

    def test_job_level_kwargs_win_over_study_docker_kwargs(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    docker_kwargs:\n      shm_size: 8g\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(study="study-a", docker_spec={"shm_size": "2g"}), fl_ctx)

        assert dc.containers.run.call_args[1]["shm_size"] == "2g"

    def test_study_docker_kwargs_win_over_site_defaults(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    docker_kwargs:\n      shm_size: 8g\n",
        )
        launcher = _make_launcher(default_job_container_kwargs={"shm_size": "1g", "labels": {"site": "a"}})
        launcher.WORKSPACE_MOUNT = str(tmp_path)
        dc = launcher._docker_client
        container = MagicMock()
        container.id = "abc123"
        dc.containers.run.return_value = container
        dc.containers.get.return_value = _make_container("running")

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)

        call_kwargs = dc.containers.run.call_args[1]
        assert call_kwargs["shm_size"] == "8g"
        assert call_kwargs["labels"] == {"site": "a"}

    def test_job_num_of_gpus_wins_over_study_device_requests(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    docker_kwargs:\n"
            "      device_requests:\n"
            "        - Count: 4\n"
            "          Capabilities: [[gpu]]\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx(allocated_resources={3: 1})
        launcher.launch_job(_make_job_meta(study="study-a", docker_spec={"num_of_gpus": 1}), fl_ctx)

        assert dc.containers.run.call_args[1]["device_requests"] == [{"DeviceIDs": ["3"], "Capabilities": [["gpu"]]}]

    @pytest.mark.parametrize("managed", [True, False])
    def test_explicit_zero_gpus_drops_study_device_requests(self, tmp_path, managed):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    docker_kwargs:\n"
            "      device_requests:\n"
            "        - Count: 4\n"
            "          Driver: nvidia\n"
            "          Capabilities: [[compute, utility]]\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        if not managed:
            fl_ctx.get_engine().get_component.return_value = PassthroughResourceManager()
        launcher.launch_job(_make_job_meta(study="study-a", docker_spec={"num_of_gpus": 0}), fl_ctx)

        assert not dc.containers.run.call_args[1].get("device_requests")
        assert dc.containers.run.call_args.kwargs["environment"]["NVIDIA_VISIBLE_DEVICES"] == "void"

    @pytest.mark.parametrize("lowercase", [False, True])
    @pytest.mark.parametrize("legacy_count", [None, 1, 2])
    @pytest.mark.parametrize("managed,num_gpu_key", [(True, "num_of_gpus"), (True, "gpus"), (False, "num_of_gpus")])
    @pytest.mark.parametrize("source", ["site", "study"])
    @pytest.mark.parametrize(
        "gpu_request",
        [
            {"Count": 1, "Capabilities": [["gpu"]]},
            {"Count": -1, "Capabilities": [["gpu"]]},
            {"Driver": "nvidia", "Count": 1, "Capabilities": [["compute", "utility"]]},
            {"Count": 1, "Capabilities": [["compute", "utility"]]},
            {"Count": -1, "Capabilities": [["nvidia"]]},
        ],
    )
    def test_gpu_defaults_follow_resource_manager(
        self, tmp_path, source, gpu_request, managed, num_gpu_key, legacy_count, lowercase
    ):
        from nvflare.private.admin_defs import Message
        from nvflare.private.defs import RequestHeader, TrainingTopic
        from nvflare.private.fed.client.client_engine_internal_spec import ClientEngineInternalSpec
        from nvflare.private.fed.client.scheduler_cmds import CheckResourceProcessor
        from nvflare.private.scheduler_constants import ShareableHeader

        launcher, dc = self._make_v2_launcher(tmp_path)
        device_request = gpu_request
        if lowercase:
            device_request = {k.lower(): v for k, v in gpu_request.items()}
        if source == "study":
            import yaml

            self._write_study_runtime(
                tmp_path,
                yaml.safe_dump(
                    {
                        "format_version": 2,
                        "studies": {"study-a": {"docker_kwargs": {"device_requests": [device_request]}}},
                    }
                ),
            )
        else:
            launcher.default_job_container_kwargs = {"device_requests": [device_request]}
        manager = GPUResourceManager(2, 0, ignore_host=True, exclusive=True, num_gpu_key=num_gpu_key)
        if not managed:
            manager = PassthroughResourceManager()
        engine = MagicMock(spec=ClientEngineInternalSpec)
        engine.get_component.return_value = manager
        resource_ctx = FLContextManager(engine=engine, identity_name="site-1").new_context()
        engine.new_context.return_value = resource_ctx
        engine.fire_event.side_effect = launcher.handle_event
        meta = _make_job_meta(study="study-a")
        if legacy_count is not None:
            meta["resource_spec"] = {"site-1": {"process": {"num_of_gpus": legacy_count}}}
        allocated = []
        count = legacy_count or (2 if gpu_request["Count"] == -1 else 1)
        for _ in range(2 // count if managed else 2):
            check = Message(topic=TrainingTopic.CHECK_RESOURCE, body=get_resource_manager_spec(meta, "site-1"))
            check.set_header(RequestHeader.JOB_META, meta)
            reply = CheckResourceProcessor().process(check, engine)
            assert reply.body.get_header(ShareableHeader.IS_RESOURCE_ENOUGH)
            token = reply.body.get_header(ShareableHeader.RESOURCE_RESERVE_TOKEN)
            allocation = manager.allocate_resources({}, token, resource_ctx)
            allocated.append(set(allocation))
            ctx, _ = _make_fl_ctx(allocated_resources=allocation)
            ctx.get_engine.return_value = engine
            launcher.launch_job(meta, ctx)
            actual = dc.containers.run.call_args.kwargs["device_requests"][0]
            if managed:
                assert actual["DeviceIDs"] == [str(i) for i in allocation]
                assert not actual.get("Count")
                assert len(allocation) == count
            else:
                assert not allocation
                expected = {"Count": legacy_count, "Capabilities": [["gpu"]]} if legacy_count else device_request
                assert DeviceRequest(**actual) == DeviceRequest(**expected)
            assert "NVIDIA_VISIBLE_DEVICES" not in dc.containers.run.call_args.kwargs["environment"]
        if managed and len(allocated) == 2:
            assert allocated[0].isdisjoint(allocated[1])
        assert manager.check_resources({num_gpu_key: 1}, resource_ctx)[0] is (not managed)

    @pytest.mark.parametrize("managed,num_gpu_key", [(True, "num_of_gpus"), (True, "gpus"), (False, "num_of_gpus")])
    @pytest.mark.parametrize("count", [0, 1])
    @pytest.mark.parametrize("source", ["docker", "portable", "process"])
    def test_job_gpu_count_overrides_study_default_during_admission(self, count, managed, num_gpu_key, source):
        launcher = _make_launcher()
        launcher._resolve_study_runtime = MagicMock(
            return_value=SimpleNamespace(docker_kwargs={"device_requests": [{"Count": 2, "Capabilities": [["gpu"]]}]})
        )
        engine = MagicMock()
        engine.get_component.return_value = (
            GPUResourceManager(2, 0, ignore_host=True, exclusive=True, num_gpu_key=num_gpu_key)
            if managed
            else PassthroughResourceManager()
        )
        ctx = FLContextManager(engine=engine, identity_name="site-1").new_context()
        meta = _make_job_meta(docker_spec={"num_of_gpus": count} if source == "docker" else {})
        if source != "docker":
            resources = {"num_of_gpus": count}
            meta["resource_spec"] = {"site-1": {"process": resources} if source == "process" else resources}
        ctx.set_prop(FLContextKey.JOB_META, meta)
        requirement = get_resource_manager_spec(meta, "site-1")
        original_requirement = dict(requirement)
        ctx.set_prop(FLContextKey.CLIENT_RESOURCE_SPECS, requirement)
        launcher.handle_event(EventType.BEFORE_CHECK_RESOURCE_MANAGER, ctx)
        assert ctx.get_prop(FLContextKey.JOB_BLOCK_REASON) is None
        assert requirement == ({**original_requirement, num_gpu_key: count} if managed else original_requirement)

    @pytest.mark.parametrize("key", ["DeviceIDs", "device_ids"])
    @pytest.mark.parametrize("managed", [True, False])
    def test_client_pinned_gpu_defaults_require_passthrough(self, tmp_path, key, managed):
        request = {key: ["3"], "capabilities": [["gpu"]]}
        launcher, dc = self._make_v2_launcher(tmp_path)
        launcher.default_job_container_kwargs = {"device_requests": [request]}
        engine = MagicMock()
        engine.get_component.return_value = (
            GPUResourceManager(2, 0, ignore_host=True, exclusive=True) if managed else PassthroughResourceManager()
        )
        ctx = FLContextManager(engine=engine, identity_name="site-1").new_context()
        ctx.set_prop(FLContextKey.JOB_META, _make_job_meta())
        ctx.set_prop(FLContextKey.CLIENT_RESOURCE_SPECS, {})
        launcher.handle_event(EventType.BEFORE_CHECK_RESOURCE_MANAGER, ctx)
        launch_ctx, _ = _make_fl_ctx()
        launch_ctx.get_engine.return_value = engine
        if managed:
            assert "must use Count" in ctx.get_prop(FLContextKey.JOB_BLOCK_REASON)
            with pytest.raises(ValueError, match="must use Count"):
                launcher.launch_job(_make_job_meta(), launch_ctx)
        else:
            assert ctx.get_prop(FLContextKey.JOB_BLOCK_REASON) is None
            launcher.launch_job(_make_job_meta(), launch_ctx)
            assert dc.containers.run.call_args.kwargs["device_requests"] == [request]
            assert "NVIDIA_VISIBLE_DEVICES" not in dc.containers.run.call_args.kwargs["environment"]

    def test_unspecified_job_gpus_require_the_default_allocation(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    docker_kwargs:\n"
            "      device_requests:\n"
            "        - Count: 4\n"
            "          Capabilities: [[gpu]]\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="matching GPUResourceManager allocation"):
            launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)
        dc.containers.run.assert_not_called()

    def test_docker_kwargs_reserved_key_rejected(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    docker_kwargs:\n      environment: {A: b}\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(ValueError, match="launcher-owned"):
            launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)
        dc.containers.run.assert_not_called()

    def test_docker_kwargs_unknown_sdk_key_rejected(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    docker_kwargs:\n      shm_szie: 8g\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="not supported by the installed Docker SDK"):
            launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)
        dc.containers.run.assert_not_called()

    @pytest.mark.parametrize("with_runtime_file", [False, True])
    def test_rejects_legacy_study_data_file(self, tmp_path, with_runtime_file):
        if with_runtime_file:
            self._write_study_runtime(tmp_path, "format_version: 2\nstudies: {}\n")
        (tmp_path / "local").mkdir(parents=True, exist_ok=True)
        (tmp_path / "local" / "study_data.yaml").write_text("study-a: {}\n", encoding="utf-8")
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(RuntimeError, match="no longer supported"):
            launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)
        dc.containers.run.assert_not_called()

    def test_same_source_mounts_to_multiple_targets(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    datasets:\n"
            "      training: {source: /data/shared, mode: ro}\n"
            "      validation: {source: /data/shared, mode: ro}\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)

        mounts_by_target = _mounts_by_target(dc.containers.run.call_args[1]["mounts"])
        assert mounts_by_target["/data/study-a/training"]["Source"] == "/data/shared"
        assert mounts_by_target["/data/study-a/validation"]["Source"] == "/data/shared"

    def test_rejects_pod_template(self, tmp_path):
        self._write_study_runtime(
            tmp_path,
            "format_version: 2\n" "studies:\n" "  study-a:\n" "    pod_template:\n" "      spec: {}\n",
        )
        launcher, dc = self._make_v2_launcher(tmp_path)

        fl_ctx, _ = _make_fl_ctx()
        with pytest.raises(ValueError, match="Kubernetes-only"):
            launcher.launch_job(_make_job_meta(study="study-a"), fl_ctx)
        dc.containers.run.assert_not_called()


def test_local_job_mode_still_delegates_to_docker_launcher():
    launcher = _make_launcher()
    context = FLContext()
    context.set_prop(ReservedKey.IDENTITY_NAME, "site-1")
    meta = {"resource_spec": {"site-1": {"num_of_gpus": 1}}}
    with patch.object(DockerJobLauncher, "launch_job", return_value="job-handle") as launch:
        assert launcher.launch_job(meta, context) == "job-handle"
    launch.assert_called_once_with(meta, context)
