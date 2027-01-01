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
import shlex
import threading
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.client import Client
from nvflare.apis.fl_constant import (
    AdminCommandNames,
    FLContextKey,
    RunProcessKey,
    ServerCommandKey,
    ServerCommandNames,
    SiteType,
)
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.job_launcher_spec import JobProcessArgs, JobReturnCode
from nvflare.apis.shareable import ReturnCode, Shareable
from nvflare.apis.workspace import Workspace
from nvflare.app_common.utils.tensor_disk_offload_context import setup_tensor_disk_offload
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.private.admin_defs import Message, MsgHeader
from nvflare.private.admin_defs import ReturnCode as AdminReturnCode
from nvflare.private.aux_runner import AuxMsgTarget
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, new_cell_message
from nvflare.private.fed.resource_stats.handoff import launch_generation_from_options
from nvflare.private.fed.server import fed_server as server_module
from nvflare.private.fed.server import job_runner as runner_module
from nvflare.private.fed.server import server_engine as engine_module
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.server.server_engine import ServerEngine, server_shutdown
from nvflare.private.fed.server.server_status import ServerStatus
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ObservedLock, ThreadGroup, isolate_time


def test_overlapping_shutdown_schedules_once_and_late_retry_succeeds(tmp_path):
    server = SimpleNamespace(status=ServerStatus.STARTED)
    args = SimpleNamespace(workspace=str(tmp_path), set=[])
    engine = ServerEngine(server, args, None, None)
    engine.lock = ObservedLock(engine.lock)
    submitting = threading.Event()
    release_submit = threading.Event()

    def submit_shutdown(*_):
        submitting.set()
        release_submit.wait()
        return Future()

    def shutdown():
        assert engine.shutdown_server() == ""

    with engine.executor, patch.object(engine.executor, "submit", side_effect=submit_shutdown) as submit:
        with ThreadGroup(release_submit) as workers:
            workers.start(shutdown)
            assert submitting.wait(WAIT_TIMEOUT)
            workers.start(shutdown)
            assert engine.lock.blocked.wait(WAIT_TIMEOUT)
        submit.assert_called_once_with(server_shutdown, server, str(tmp_path / "shutdown.fl"))

    server.status = ServerStatus.SHUTDOWN
    assert engine.shutdown_server() == ""


def test_failed_stop_submission_can_be_retried(tmp_path):
    server = SimpleNamespace(status=ServerStatus.STARTED)
    args = SimpleNamespace(workspace=str(tmp_path), set=[])
    engine = ServerEngine(server, args, None, None)
    with engine.executor, patch.object(engine.executor, "submit") as submit:
        submit.side_effect = [RuntimeError("submission failed"), Future()]
        with pytest.raises(RuntimeError, match="submission failed"):
            engine.shutdown_server()
        assert engine.restart_server() == ""
        assert engine.shutdown_server() == "Server restart has already been scheduled."
        assert submit.call_count == 2


def test_failed_shutdown_worker_can_be_retried(tmp_path):
    server = SimpleNamespace(status=ServerStatus.STARTED)
    args = SimpleNamespace(workspace=str(tmp_path), set=[])
    engine = ServerEngine(server, args, None, None)
    first_attempt = Future()
    with engine.executor, patch.object(engine.executor, "submit", side_effect=[first_attempt, Future()]) as submit:
        assert engine.shutdown_server() == ""
        first_attempt.set_exception(OSError("could not write shutdown marker"))
        assert engine.shutdown_server() == ""
        assert submit.call_count == 2


def test_stopped_server_does_not_submit_another_shutdown_or_restart(tmp_path):
    server = SimpleNamespace(status=ServerStatus.SHUTDOWN)
    args = SimpleNamespace(workspace=str(tmp_path), set=[])
    engine = ServerEngine(server, args, None, None)

    with engine.executor, patch.object(engine.executor, "submit") as submit:
        assert engine.shutdown_server() == ""
        assert engine.restart_server() == "Server has already shut down."
    submit.assert_not_called()


@pytest.fixture(autouse=True)
def isolate_tensor_offload_cleanup(tmp_path, monkeypatch):
    temp = SimpleNamespace(gettempdir=lambda: str(tmp_path))
    monkeypatch.setattr("nvflare.private.fed.server.server_engine.tempfile", temp)


@pytest.mark.parametrize(
    ("stored_byoc", "deployed_byoc", "expected_byoc"),
    [(None, True, True), (True, False, False)],
)
@pytest.mark.parametrize("restored_attempt", [False, True])
@pytest.mark.parametrize("launch_failure", [None, "error", "no-handle"])
def test_start_runner_process_uses_deployed_byoc_decision(
    tmp_path, stored_byoc, deployed_byoc, expected_byoc, restored_attempt, launch_failure
):
    job_id = "job-1"
    tmp_path.joinpath("startup").mkdir()
    tmp_path.joinpath("local").mkdir()
    workspace = Workspace(str(tmp_path), site_name=SiteType.SERVER)
    run_dir = workspace.get_run_dir(job_id)
    Path(run_dir).mkdir(parents=True)
    with open(workspace.get_job_meta_path(job_id), "w") as f:
        json.dump({AppValidationKey.BYOC: deployed_byoc}, f)

    job_meta = {
        "launcher_spec": {"default": {"docker": {"entrypoint": "/bin/sh"}}},
        JobMetaKey.RESOURCE_GENERATION: "a" * 32,
    }
    if stored_byoc is not None:
        job_meta[AppValidationKey.BYOC] = stored_byoc
    job = SimpleNamespace(job_id=job_id, meta=job_meta)

    original_options = [
        "resource_launch_generation=stale",
        "data_dir=/data/train set#1",
        "label=Alice's model",
        r"path=C:\data",
    ]
    args = SimpleNamespace(set=list(original_options), workspace=str(tmp_path))
    cell = MagicMock()
    cell.get_internal_listener_url.return_value = "tcp://server:8002"
    cell.get_root_url_for_child.return_value = "tcp://server:8003"
    cell.get_internal_listener_params.return_value = {}
    site = SimpleNamespace(
        cell=cell,
        server_state=SimpleNamespace(host="localhost", service_port=8002, ssid="ssid"),
    )
    context_manager = FLContextManager(private_stickers={FLContextKey.ARGS: args})
    fl_ctx = context_manager.new_context()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.SITE_OBJ, site, private=True, sticky=False)

    engine = ServerEngine.__new__(ServerEngine)
    engine.server = MagicMock()
    engine.server.sign_auth_token.return_value = "signature"
    engine.client_manager = SimpleNamespace(clients={"token-1": MagicMock()})
    engine.job_runner = MagicMock()
    engine.lock = threading.Lock()
    engine.run_processes = {}
    engine.logger = MagicMock()

    launcher = MagicMock()
    launcher.launch_job.return_value = MagicMock()

    def check_generation_binding(*_):
        assert launch_generation_from_options(fl_ctx.get_prop(FLContextKey.ARGS).set)
        assert "resource_launch_generation=stale" not in fl_ctx.get_prop(FLContextKey.ARGS).set
        assert context_manager.new_context().get_prop(FLContextKey.ARGS) is args
        if launch_failure == "error":
            raise RuntimeError("launch failed")
        if launch_failure == "no-handle":
            return None
        return launcher.launch_job.return_value

    launcher.launch_job.side_effect = check_generation_binding
    with (
        patch("nvflare.private.fed.server.server_engine.get_job_launcher", return_value=launcher) as get_launcher,
        patch("nvflare.private.fed.server.server_engine.threading.Thread") as thread_cls,
    ):
        if launch_failure:
            message = "no job handle" if launch_failure == "no-handle" else "launch failed"
            with pytest.raises(RuntimeError, match=message):
                engine._start_runner_process(job, {}, None, fl_ctx, restored_attempt=restored_attempt)
        else:
            engine._start_runner_process(job, {}, None, fl_ctx, restored_attempt=restored_attempt)

    assert context_manager.new_context().get_prop(FLContextKey.ARGS) is args
    assert fl_ctx.get_prop(FLContextKey.ARGS) is args
    assert args.set == original_options
    if launch_failure:
        assert engine.run_processes == {}
        engine.job_runner.bind_server_resource_launch.assert_not_called()
        thread_cls.return_value.start.assert_not_called()
        return
    assert engine.run_processes[job_id][RunProcessKey.PARTICIPANTS] == {}
    launch_meta = launcher.launch_job.call_args.args[0]
    assert launch_meta.get(AppValidationKey.BYOC, False) is expected_byoc
    assert get_launcher.call_args.args[0] == launch_meta
    assert job.meta == job_meta
    thread_cls.return_value.start.assert_called_once()
    job_args = fl_ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS)
    options = job_args[JobProcessArgs.OPTIONS][1]
    assert shlex.split(options, comments=False)[:3] == original_options[1:]
    assert ("resource_prior_attempt_incomplete=True" in options) is restored_attempt
    assert thread_cls.call_args.kwargs["args"] == [str(tmp_path), job_id, launcher.launch_job.return_value]
    generation = launch_generation_from_options(shlex.split(options))
    engine.job_runner.bind_server_resource_launch.assert_called_once_with(
        job_id, job.meta[JobMetaKey.RESOURCE_GENERATION], generation
    )
    assert "resource_launch_generation=stale" not in options


def test_start_runner_process_requires_deployed_job_metadata(tmp_path):
    tmp_path.joinpath("startup").mkdir()
    tmp_path.joinpath("local").mkdir()
    workspace = Workspace(str(tmp_path), site_name=SiteType.SERVER)
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, private=True, sticky=False)
    job = SimpleNamespace(job_id="job-1", meta={})

    engine = ServerEngine.__new__(ServerEngine)
    with pytest.raises(RuntimeError, match="missing deployed job metadata file for server job 'job-1'"):
        engine._start_runner_process(job, {}, None, fl_ctx)


def _make_cancel_resource_reply(reply=None):
    return ClientReply(client_token="client-token", client_name="site-1", req=None, reply=reply)


def _make_cancel_resource_engine(replies):
    engine = ServerEngine.__new__(ServerEngine)
    engine.get_client_from_name = MagicMock(return_value=SimpleNamespace(token="client-token"))
    engine._send_admin_requests = MagicMock(return_value=replies)
    engine.logger = MagicMock()
    return engine


def test_cancel_client_resources_accepts_successful_acknowledgement():
    reply = Message(topic="reply_cancel_resource", body=Shareable())
    engine = _make_cancel_resource_engine([_make_cancel_resource_reply(reply)])

    engine.cancel_client_resources(
        resource_check_results={"site-1": (True, "reservation-token")},
        resource_reqs={"site-1": {"gpu": 1}},
        fl_ctx=FLContext(),
    )

    engine._send_admin_requests.assert_called_once()


@pytest.mark.parametrize("failure_mode", ["missing", "timeout", "message-error", "invalid-body", "cancellation-error"])
def test_cancel_client_resources_logs_missing_or_failed_acknowledgement(failure_mode):
    if failure_mode == "missing":
        replies = []
    elif failure_mode == "timeout":
        replies = [_make_cancel_resource_reply()]
    else:
        body = "invalid" if failure_mode == "invalid-body" else Shareable()
        reply = Message(topic="reply_cancel_resource", body=body)
        if failure_mode == "message-error":
            reply.set_header(MsgHeader.RETURN_CODE, AdminReturnCode.ERROR)
        elif failure_mode == "cancellation-error":
            body.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
        replies = [_make_cancel_resource_reply(reply)]
    engine = _make_cancel_resource_engine(replies)

    engine.cancel_client_resources(
        resource_check_results={"site-1": (True, "reservation-token")},
        resource_reqs={"site-1": {"gpu": 1}},
        fl_ctx=FLContext(),
    )

    engine.logger.error.assert_called_once()
    assert "site-1" in engine.logger.error.call_args.args[0]


def test_cancel_client_resources_logs_disconnected_client():
    engine = _make_cancel_resource_engine([])
    engine.get_client_from_name.return_value = None

    engine.cancel_client_resources(
        resource_check_results={"site-1": (True, "reservation-token")},
        resource_reqs={"site-1": {"gpu": 1}},
        fl_ctx=FLContext(),
    )

    engine._send_admin_requests.assert_not_called()
    engine.logger.error.assert_called_once()
    assert "site-1" in engine.logger.error.call_args.args[0]


class _FakeClientManager:
    def __init__(self):
        self.disabled = set()
        self.disable_errors = {}
        self.enable_errors = {}

    def is_client_disabled(self, client_name):
        return client_name in self.disabled

    def disable_client(self, client_name):
        if client_name in self.disable_errors:
            raise self.disable_errors[client_name]
        self.disabled.add(client_name)
        return []

    def enable_client(self, client_name):
        if client_name in self.enable_errors:
            raise self.enable_errors[client_name]
        was_disabled = client_name in self.disabled
        self.disabled.discard(client_name)
        return was_disabled


class _FakeServer:
    def __init__(self):
        self.client_manager = _FakeClientManager()
        self.admin_server = None
        self.removed_tokens = []

    def remove_client_data(self, token):
        self.removed_tokens.append(token)


def test_disable_clients_reports_already_disabled_state():
    server = _FakeServer()
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    first = engine.disable_clients(["site-1"])
    second = engine.disable_clients(["site-1"])

    assert first["clients"][0]["already_disabled"] is False
    assert second["clients"][0]["already_disabled"] is True


def test_disable_clients_continues_after_per_client_error():
    server = _FakeServer()
    server.client_manager.disable_errors["site-2"] = RuntimeError("persist failed")
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    result = engine.disable_clients(["site-1", "site-2", "site-3"])

    assert [client["client_name"] for client in result["clients"]] == ["site-1", "site-2", "site-3"]
    assert [client["state"] for client in result["clients"]] == ["disabled", "error", "disabled"]
    assert result["clients"][1]["error"] == "persist failed"
    assert server.client_manager.disabled == {"site-1", "site-3"}


def test_disable_clients_single_error_still_raises():
    server = _FakeServer()
    server.client_manager.disable_errors["site-1"] = RuntimeError("persist failed")
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    try:
        engine.disable_clients(["site-1"])
    except RuntimeError as e:
        assert str(e) == "persist failed"
    else:
        raise AssertionError("expected RuntimeError")


def test_enable_clients_continues_after_per_client_error():
    server = _FakeServer()
    server.client_manager.disabled.update({"site-1", "site-2", "site-3"})
    server.client_manager.enable_errors["site-2"] = RuntimeError("persist failed")
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    result = engine.enable_clients(["site-1", "site-2", "site-3"])

    assert [client["client_name"] for client in result["clients"]] == ["site-1", "site-2", "site-3"]
    assert [client["state"] for client in result["clients"]] == ["enabled", "error", "enabled"]
    assert result["clients"][1]["error"] == "persist failed"
    assert server.client_manager.disabled == {"site-2"}


def test_enable_clients_single_error_still_raises():
    server = _FakeServer()
    server.client_manager.disabled.add("site-1")
    server.client_manager.enable_errors["site-1"] = RuntimeError("persist failed")
    engine = ServerEngine.__new__(ServerEngine)
    engine.server = server

    try:
        engine.enable_clients(["site-1"])
    except RuntimeError as e:
        assert str(e) == "persist failed"
    else:
        raise AssertionError("expected RuntimeError")


def _make_wait_engine(run_process_info, exception_run_processes):
    engine = ServerEngine.__new__(ServerEngine)
    engine.lock = threading.Lock()
    engine.run_processes = {"job-1": run_process_info}
    engine.exception_run_processes = exception_run_processes
    engine.job_completion_times = {}
    engine.engine_info = MagicMock()
    engine.logger = MagicMock()
    return engine


def test_wait_for_complete_preserves_exception_return_code_set_by_fail_run():
    """If fail_run already added the run to exception_run_processes with rc=EXCEPTION,
    a non-zero SJ exit code from the subsequent abort must not overwrite it. Otherwise
    list_jobs would show FINISHED:ABORTED instead of FINISHED:EXECUTION_EXCEPTION.
    """
    run_process_info = {
        RunProcessKey.PARTICIPANTS: {},
        RunProcessKey.PROCESS_RETURN_CODE: ProcessExitCode.EXCEPTION,
    }
    exception_run_processes = {"job-1": run_process_info}
    engine = _make_wait_engine(run_process_info, exception_run_processes)
    process = MagicMock()

    with patch(
        "nvflare.private.fed.server.server_engine.get_return_code",
        return_value=JobReturnCode.ABORTED,
    ):
        engine.wait_for_complete(workspace="/tmp", job_id="job-1", process=process)

    assert run_process_info[RunProcessKey.PROCESS_RETURN_CODE] == ProcessExitCode.EXCEPTION
    assert "job-1" not in engine.run_processes


def test_wait_for_complete_records_nonzero_return_code_for_first_failure():
    """When no external path has marked the run as failed, wait_for_complete should
    still record the SJ's non-zero exit code in exception_run_processes.
    """
    run_process_info = {RunProcessKey.PARTICIPANTS: {}}
    exception_run_processes = {}
    engine = _make_wait_engine(run_process_info, exception_run_processes)
    process = MagicMock()

    with patch(
        "nvflare.private.fed.server.server_engine.get_return_code",
        return_value=ProcessExitCode.EXCEPTION,
    ):
        engine.wait_for_complete(workspace="/tmp", job_id="job-1", process=process)

    assert exception_run_processes["job-1"] is run_process_info
    assert run_process_info[RunProcessKey.PROCESS_RETURN_CODE] == ProcessExitCode.EXCEPTION
    assert "job-1" not in engine.run_processes


@pytest.mark.parametrize("failure_code", [ProcessExitCode.EXCEPTION, ProcessExitCode.UNSAFE_COMPONENT])
@pytest.mark.parametrize("sj_exit_code", [JobReturnCode.SUCCESS, -9])
@pytest.mark.parametrize("report_during", ["cleanup", "status-grace"])
def test_client_failure_after_sj_exit_preserves_server_outcome(failure_code, sj_exit_code, report_during):
    run_process_info = {RunProcessKey.PARTICIPANTS: {}}
    engine = _make_wait_engine(run_process_info, {})
    runner = JobRunner("/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()
    job = SimpleNamespace(job_id="job-1", run_aborted=False)
    runner.running_jobs = {"job-1": job}
    fl_ctx = FLContextManager(engine=engine).new_context()
    reports = []

    def late_failure(*_args):
        assert not run_process_info.get(RunProcessKey.PROCESS_FINISHED, False)
        assert "job-1" in engine.run_processes
        if failure_code == ProcessExitCode.UNSAFE_COMPONENT:
            runner.stop_run("job-1", fl_ctx, from_client=True)
        else:
            runner.fail_run("job-1", failure_code, fl_ctx, from_client=True)
        reports.append(failure_code)
        return []

    with (
        patch("nvflare.private.fed.server.server_engine.get_return_code", return_value=sj_exit_code),
        patch(
            "nvflare.private.fed.server.server_engine.glob.glob",
            side_effect=late_failure if report_during == "cleanup" else lambda *_: [],
        ),
        patch("nvflare.private.fed.server.server_engine.time") as clock,
    ):
        if report_during == "status-grace":
            clock.time.side_effect = [0, 0, 2]
            clock.sleep.side_effect = late_failure
        else:
            clock.time.side_effect = [0, 2]
        engine.wait_for_complete(workspace="/tmp", job_id="job-1", process=MagicMock())

    assert reports == [failure_code]
    assert not job.run_aborted
    runner._stop_run.assert_not_called()
    if sj_exit_code == JobReturnCode.SUCCESS:
        assert not engine.exception_run_processes
    else:
        assert engine.exception_run_processes["job-1"][RunProcessKey.PROCESS_RETURN_CODE] == sj_exit_code
    assert "job-1" not in engine.run_processes


def _job_engine(workspace_root):
    fobs_ctx = {}
    cell = SimpleNamespace(get_fobs_context=lambda: dict(fobs_ctx), update_fobs_context=fobs_ctx.update)
    workspace = SimpleNamespace(get_root_dir=lambda: str(workspace_root))
    return SimpleNamespace(run_manager=None, get_cell=lambda: cell, get_workspace=lambda: workspace)


def test_wait_for_complete_removes_tensor_offload_root_left_by_exited_job(tmp_path):
    """A killed or fail-fast job process never runs its own cleanup; its parent reclaims the root."""
    this_server, other_server = _job_engine(tmp_path / "server_a"), _job_engine(tmp_path / "server_b")
    root_dir = Path(setup_tensor_disk_offload(this_server, True, "job-1", root_dir=str(tmp_path)).root_dir)
    (root_dir / "chunk_0.safetensors").write_bytes(b"accepted update")
    # Custom job ids can start with another job's id.
    other_job_root = Path(setup_tensor_disk_offload(this_server, True, "job-1_retry", root_dir=str(tmp_path)).root_dir)
    # Another server sharing this host and temp dir can run a job with the same custom id.
    other_server_root = Path(setup_tensor_disk_offload(other_server, True, "job-1", root_dir=str(tmp_path)).root_dir)
    # A Swarm client of the same job can share this host and temp dir.
    client_root = tmp_path / "nvflare_tensor_offload_job-1_abc"
    client_root.mkdir()
    engine = _make_wait_engine({RunProcessKey.PARTICIPANTS: {}, RunProcessKey.PROCESS_FINISHED: True}, {})
    root_existed_while_job_ran = []
    process = MagicMock()
    process.wait.side_effect = lambda: root_existed_while_job_ran.append(root_dir.exists())

    with patch("nvflare.private.fed.server.server_engine.get_return_code", return_value=ProcessExitCode.EXCEPTION):
        engine.wait_for_complete(workspace=str(tmp_path / "server_a"), job_id="job-1", process=process)

    assert root_existed_while_job_ran == [True]
    assert not root_dir.exists()
    assert other_job_root.exists() and other_server_root.exists() and client_root.exists()


def _make_remove_engine(run_processes):
    engine = ServerEngine.__new__(ServerEngine)
    engine.lock = threading.Lock()
    engine.run_processes = run_processes
    engine.logger = MagicMock()
    return engine


def _make_abort_engine(job_handle):
    engine = _make_remove_engine({"job-1": {RunProcessKey.JOB_HANDLE: job_handle}})
    engine.engine_info = MagicMock()
    engine.send_command_to_child_runner_process = MagicMock(return_value="OK")
    return engine


def test_abort_app_on_server_schedules_cleanup_in_background_after_in_band_abort():
    """Cleanup must run in a background thread so the admin reply returns within the
    CLI's default cmd_timeout (5.0s). The thread must be non-daemon so process
    exit waits for bounded cleanup instead of orphaning launcher-managed resources.
    """
    job_handle = MagicMock()
    engine = _make_abort_engine(job_handle)
    engine._remove_run_processes = MagicMock()

    with patch("nvflare.private.fed.server.server_engine.threading.Thread") as thread_cls:
        result = engine.abort_app_on_server("job-1")

    assert result == ""
    thread_cls.assert_called_once_with(
        target=engine._remove_run_processes,
        kwargs={"job_id": "job-1", "job_handle": job_handle, "max_wait": 10.0},
        daemon=False,
    )
    thread_cls.return_value.start.assert_called_once()
    engine._remove_run_processes.assert_not_called()


def test_abort_app_on_server_skips_graceful_wait_when_in_band_abort_fails():
    job_handle = MagicMock()
    engine = _make_abort_engine(job_handle)
    engine.send_command_to_child_runner_process.side_effect = RuntimeError("child unavailable")
    engine._remove_run_processes = MagicMock()

    with patch("nvflare.private.fed.server.server_engine.threading.Thread") as thread_cls:
        result = engine.abort_app_on_server("job-1")

    assert result == ""
    thread_cls.assert_called_once_with(
        target=engine._remove_run_processes,
        kwargs={"job_id": "job-1", "job_handle": job_handle, "max_wait": 0.0},
        daemon=False,
    )
    thread_cls.return_value.start.assert_called_once()


def test_remove_run_processes_terminates_job_handle_when_graceful_wait_expires():
    """If the SJ does not exit on its own (e.g. K8s pod hung during shutdown), the
    abort cleanup must call job_handle.terminate() so launcher resources (the K8s
    server pod) are deleted instead of leaking after an admin abort. Without this
    fallback, FINISHED:ABORTED can be reported while the pod stays Running.
    """
    job_handle = MagicMock()
    run_process_info = {RunProcessKey.JOB_HANDLE: job_handle}
    engine = _make_remove_engine({"job-1": run_process_info})

    engine._remove_run_processes("job-1", max_wait=0.0)

    job_handle.terminate.assert_called_once()
    assert engine.run_processes["job-1"] is run_process_info


def test_remove_run_processes_terminates_captured_handle_when_run_exits_gracefully():
    """Even if wait_for_complete pops the entry before max_wait expires, abort
    cleanup must still terminate the captured launcher handle. For K8s this is
    what deletes the server job pod after an admin abort.
    """
    job_handle = MagicMock()
    engine = _make_remove_engine({})  # entry already removed by wait_for_complete

    engine._remove_run_processes("job-1", job_handle=job_handle)

    job_handle.terminate.assert_called_once()


def test_remove_run_processes_has_nothing_to_terminate_without_run_or_handle():
    engine = _make_remove_engine({})  # entry already removed by wait_for_complete

    engine._remove_run_processes("job-1")

    assert "job-1" not in engine.run_processes


def test_remove_run_processes_tolerates_terminate_failure():
    """A failure to delete the launcher resource (e.g. K8s API error) must not crash
    abort cleanup; the completion monitor retains the registration for reconciliation.
    """
    job_handle = MagicMock()
    job_handle.terminate.side_effect = RuntimeError("k8s api down")
    run_process_info = {RunProcessKey.JOB_HANDLE: job_handle}
    engine = _make_remove_engine({"job-1": run_process_info})

    engine._remove_run_processes("job-1", max_wait=0.0)

    job_handle.terminate.assert_called_once()
    assert engine.run_processes["job-1"] is run_process_info


def _basic_engine():
    engine = ServerEngine.__new__(ServerEngine)
    engine.logger = MagicMock()
    engine.lock = threading.Lock()
    engine.client_manager = MagicMock()
    engine.server = MagicMock()
    engine.run_manager = None
    engine.cell = None
    engine.widgets = {}
    engine.asked_to_stop = False
    return engine


def test_client_and_run_manager_accessors_delegate():
    engine = _basic_engine()
    clients = {"token-1": Client("site-1", "token-1")}
    engine.client_manager.get_clients.return_value = clients
    engine.client_manager.get_all_clients_from_inputs.return_value = ([clients["token-1"]], [])
    engine.client_manager.get_client_from_name.return_value = clients["token-1"]

    assert engine.has_relays() is engine.client_manager.has_relays.return_value
    assert engine.get_clients() == [clients["token-1"]]
    assert engine.validate_targets(["site-1"]) == ([clients["token-1"]], [])
    assert engine.get_client_from_name("site-1") is clients["token-1"]
    assert engine.get_run_info() is None

    engine.client_manager = None
    assert not engine.has_relays()


def test_widget_token_and_component_accessors():
    engine = _basic_engine()
    widget = object()
    engine.widgets = {"widget": widget}
    client = Client("site-1", "token-1")
    engine.server.client_manager.clients = {"token-1": client}
    engine.server.runner_config = MagicMock()
    engine.run_manager = MagicMock()

    assert engine.get_widget("widget") is widget
    assert engine.get_client_name_from_token("token-1") == "site-1"
    assert engine.get_client_name_from_token("missing") == ""
    assert engine.get_component("component") is engine.run_manager.get_component.return_value
    engine.add_component("component", widget)
    engine.server.runner_config.add_component.assert_called_once_with("component", widget)
    engine.ask_to_stop()
    assert engine.asked_to_stop


def test_set_run_manager_links_cell_and_registers_widgets():
    engine = _basic_engine()
    engine.cell = object()
    engine.widgets = {"one": object(), "two": object()}
    run_manager = MagicMock()

    engine.set_run_manager(run_manager)

    assert engine.run_manager is run_manager
    assert run_manager.cell is engine.cell
    assert run_manager.add_handler.call_count == 2


@pytest.mark.parametrize("has_run_manager", [False, True])
def test_set_cell_links_run_manager_without_registering_handler(has_run_manager):
    engine = _basic_engine()
    engine.run_manager = MagicMock() if has_run_manager else None
    cell = MagicMock()

    engine.set_cell(cell)

    assert engine.cell is cell
    if has_run_manager:
        assert engine.run_manager.cell is cell
    cell.register_request_cb.assert_not_called()


def test_initialize_comm_links_run_manager_and_registers_handler():
    engine = _basic_engine()
    engine.run_manager = MagicMock()
    cell = MagicMock()

    engine.initialize_comm(cell)

    assert engine.cell is cell
    assert engine.run_manager.cell is cell
    cell.register_request_cb.assert_called_once_with(
        channel=CellChannel.AUX_COMMUNICATION,
        topic="*",
        cb=engine._handle_aux_message,
    )


def test_aux_target_translation_handles_special_clients_and_invalid_input():
    engine = _basic_engine()
    client = Client("site-1", "token-1")
    client.set_fqcn("site-1.job")
    engine.get_client_from_name = MagicMock(side_effect=lambda name: client if name == "site-1" else None)
    engine.get_clients = MagicMock(return_value=[client])

    assert engine._get_aux_msg_target(SiteType.SERVER).fqcn == "server"
    assert not engine._get_aux_msg_target(SiteType.SERVER_PARENT).job_scoped
    assert engine._get_aux_msg_target("site-1").fqcn == "site-1.job"
    assert engine._get_aux_msg_target("missing") is None
    assert [target.name for target in engine._to_aux_msg_targets([])] == ["site-1"]
    assert engine._to_aux_msg_targets(["site-1"])[0].fqcn == "site-1.job"
    assert not engine._to_aux_msg_targets(["missing"])
    with pytest.raises(TypeError, match="invalid target_names"):
        engine._to_aux_msg_targets("site-1")
    with pytest.raises(TypeError, match="target name must be str"):
        engine._to_aux_msg_targets([1])


def test_send_aux_to_targets_delegates_translated_targets():
    engine = _basic_engine()
    engine.run_manager = MagicMock()
    targets = [AuxMsgTarget.server_target()]
    engine._to_aux_msg_targets = MagicMock(return_value=targets)
    request = Shareable()
    fl_ctx = FLContext()

    result = engine.send_aux_to_targets([SiteType.SERVER], "topic", request, 2.0, fl_ctx, True, False)

    assert result is engine.run_manager.aux_runner.send_aux_request.return_value
    engine.run_manager.aux_runner.send_aux_request.assert_called_once_with(
        targets=targets,
        topic="topic",
        request=request,
        timeout=2.0,
        fl_ctx=fl_ctx,
        optional=True,
        secure=False,
    )


def test_multicast_aux_requests_skips_unknown_targets_and_delegates_known_ones():
    engine = _basic_engine()
    engine.run_manager = MagicMock()
    server_target = AuxMsgTarget.server_target()
    engine._get_aux_msg_target = MagicMock(side_effect=lambda name: server_target if name == "server" else None)
    request = Shareable()

    assert engine.multicast_aux_requests("topic", {}, 1.0, FLContext()) == {}
    result = engine.multicast_aux_requests(
        "topic", {"server": request, "missing": Shareable()}, 1.0, FLContext(), optional=True
    )

    assert result is engine.run_manager.aux_runner.multicast_aux_requests.return_value
    assert engine.run_manager.aux_runner.multicast_aux_requests.call_args.kwargs["target_requests"] == [
        (server_target, request)
    ]


def test_send_child_command_supports_fire_and_forget_and_request_reply():
    engine = _basic_engine()
    engine.server.cell.send_request.return_value = MagicMock(
        payload={"value": 1},
        get_header=MagicMock(return_value=CellReturnCode.OK),
    )

    assert engine.send_command_to_child_runner_process("job-1", "command", {}, timeout=0.0, optional=True) is None
    fire_call = engine.server.cell.fire_and_forget.call_args.kwargs
    assert fire_call["targets"] == "server.job-1"
    assert fire_call["topic"] == "command"
    assert fire_call["optional"] is True

    assert engine.send_command_to_child_runner_process("job-1", "command", {"input": 1}) == {"value": 1}
    engine.server.cell.send_request.return_value.get_header.return_value = CellReturnCode.TIMEOUT
    assert engine.send_command_to_child_runner_process("job-1", "command", {}) is None


def test_retrieve_clients_data_validates_parent_response():
    engine = _basic_engine()
    engine.server.cell.send_request.return_value = MagicMock(
        payload={ServerCommandKey.CLIENTS: ["site-1"]},
        get_header=MagicMock(return_value=CellReturnCode.OK),
    )

    assert engine._retrieve_clients_data("job-1") == ["site-1"]
    call = engine.server.cell.send_request.call_args.kwargs
    assert call["target"] == "server"
    assert call["optional"] is True

    engine.server.cell.send_request.return_value.get_header.return_value = CellReturnCode.TIMEOUT
    assert engine._retrieve_clients_data("job-1") is None


def test_dispatch_returns_not_ready_or_delegates():
    engine = _basic_engine()
    request = Shareable()
    fl_ctx = FLContext()

    assert engine.dispatch("topic", request, fl_ctx).get_return_code() == ReturnCode.SERVER_NOT_READY

    engine.run_manager = MagicMock()
    result = engine.dispatch("topic", request, fl_ctx)
    assert result is engine.run_manager.aux_runner.dispatch.return_value


@pytest.mark.parametrize(
    "method_name, command",
    [("show_stats", ServerCommandNames.SHOW_STATS), ("get_errors", ServerCommandNames.GET_ERRORS)],
)
def test_stats_accessors_return_child_data_or_empty_dict(method_name, command):
    engine = _basic_engine()
    engine.send_command_to_child_runner_process = MagicMock(return_value={"value": 1})

    assert getattr(engine, method_name)("job-1") == {"value": 1}
    assert engine.send_command_to_child_runner_process.call_args.kwargs["command_name"] == command

    engine.send_command_to_child_runner_process.side_effect = RuntimeError("unavailable")
    assert getattr(engine, method_name)("job-1") == {}


def test_reset_errors_and_configure_job_log_handle_child_errors():
    engine = _basic_engine()
    engine.send_command_to_child_runner_process = MagicMock(return_value="configuration error")

    assert engine.reset_errors("job-1") == "reset the server error stats for job: job-1"
    assert engine.configure_job_log("job-1", {"level": "DEBUG"}) == "configuration error"
    assert engine.send_command_to_child_runner_process.call_args.kwargs["command_name"] == (
        AdminCommandNames.CONFIGURE_JOB_LOG
    )

    engine.send_command_to_child_runner_process.side_effect = RuntimeError("unavailable")
    assert "Failed to configure_job_log" in engine.configure_job_log("job-1", {})


def test_streamer_preconditions_and_shutdown():
    engine = _basic_engine()
    with pytest.raises(RuntimeError, match="run_manager has not been created"):
        engine.stream_objects("channel", "topic", MagicMock(), [], MagicMock(), FLContext())
    with pytest.raises(RuntimeError, match="run_manager has not been created"):
        engine.register_stream_processing("channel", "topic", MagicMock())

    engine.run_manager = SimpleNamespace(object_streamer=MagicMock())
    engine.shutdown_streamer()
    engine.run_manager.object_streamer.shutdown.assert_called_once()


@pytest.mark.parametrize("timeout", [5.0, 0.0])
def test_blocked_child_command_does_not_block_authenticated_sj_failure(timeout):
    from nvflare.apis.job_def import RunStatus
    from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
    from nvflare.private.defs import CellMessageHeaderKeys, new_cell_message
    from nvflare.private.fed.server.fed_server import FederatedServer
    from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup

    entered, release, reported = threading.Event(), threading.Event(), threading.Event()
    info = {RunProcessKey.PARTICIPANTS: {}}
    engine = _make_wait_engine(info, {})
    server = object.__new__(FederatedServer)
    server.engine = engine
    server.cell = MagicMock()
    engine.server = server

    def blocked_rpc(**_kwargs):
        entered.set()
        release.wait()
        return new_cell_message({}, "OK")

    server.cell.send_request.side_effect = blocked_rpc
    server.cell.fire_and_forget.side_effect = blocked_rpc
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: "server.job-1",
            MessageHeaderKey.TOPIC: ServerCommandNames.UPDATE_RUN_STATUS,
            CellMessageHeaderKeys.JOB_ID: "job-1",
        },
        {"execution_error": True},
    )
    request.set_prop(MessagePropKey.ENDPOINT, SimpleNamespace(name="server.job-1"))

    def report_and_exit():
        reply = server._listen_command(request)
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.OK
        engine.wait_for_complete("/tmp", "job-1", MagicMock())
        reported.set()

    with patch("nvflare.private.fed.server.server_engine.get_return_code", return_value=0):
        with ThreadGroup(release) as workers:
            workers.start(engine.send_command_to_child_runner_process, "job-1", "stats", {}, timeout)
            assert entered.wait(WAIT_TIMEOUT)
            workers.start(report_and_exit)
            assert reported.wait(WAIT_TIMEOUT), "SJ failure reporting blocked behind command RPC"
            assert not release.is_set()
            assert "job-1" not in engine.run_processes
            assert (
                JobRunner._classify_finished_job_status(engine.exception_run_processes["job-1"])
                == RunStatus.FINISHED_EXECUTION_EXCEPTION
            )


@pytest.mark.parametrize("return_code", [0, ProcessExitCode.EXCEPTION])
def test_failed_start_waiter_does_not_recreate_exception_entry(return_code):
    info = {RunProcessKey.PARTICIPANTS: {}, RunProcessKey.PROCESS_FINISHED: True}
    engine = _make_wait_engine(info, {})
    engine.job_completion_times["job-1"] = 12
    runner = JobRunner("/tmp")
    engine.exception_run_processes["job-1"] = info
    info[RunProcessKey.ABORT_REQUESTED] = True
    assert runner._discard_failed_start("job-1", engine)
    assert not engine.job_completion_times
    assert not engine.exception_run_processes
    with patch("nvflare.private.fed.server.server_engine.get_return_code", return_value=return_code):
        engine.wait_for_complete("/tmp", "job-1", MagicMock())
    assert not engine.job_completion_times
    assert not engine.exception_run_processes
    assert not engine.run_processes


def test_launcher_return_code_io_does_not_hold_engine_lock():
    info = {RunProcessKey.PARTICIPANTS: {}, RunProcessKey.PROCESS_FINISHED: True}
    engine = _make_wait_engine(info, {})

    def read_return_code(*_args):
        assert engine.lock.acquire(blocking=False), "launcher I/O holds lifecycle lock"
        engine.lock.release()
        return 0

    with patch("nvflare.private.fed.server.server_engine.get_return_code", side_effect=read_return_code):
        engine.wait_for_complete("/tmp", "job-1", MagicMock())
    assert not engine.run_processes


@pytest.mark.parametrize("report_first", [False, True])
def test_first_completion_timestamp_survives_later_reports_exit_and_slow_cleanup(monkeypatch, report_first):
    clock = ManualClock(now=0)
    monkeypatch.setattr(server_module, "time", clock)
    monkeypatch.setattr(engine_module, "time", clock)
    monkeypatch.setattr(runner_module, "time", clock)
    info = {RunProcessKey.PARTICIPANTS: {}}
    engine = _make_wait_engine(info, {})
    server = server_module.FederatedServer.__new__(server_module.FederatedServer)
    server.engine = engine
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: "server.job-1",
            MessageHeaderKey.TOPIC: ServerCommandNames.UPDATE_RUN_STATUS,
            CellMessageHeaderKeys.JOB_ID: "job-1",
        },
        {"execution_error": False},
    )
    request.set_prop(MessagePropKey.ENDPOINT, SimpleNamespace(name="server.job-1"))
    if report_first:
        server._listen_command(request)
        assert info[RunProcessKey.COMPLETION_OBSERVED_AT] == 0
        clock.advance(10)
        server._listen_command(request)

    def cleanup(_pattern):
        # The exit observer must have recorded time before any cleanup I/O.
        assert info[RunProcessKey.COMPLETION_OBSERVED_AT] == 0
        clock.advance(20)
        server._listen_command(request)
        clock.advance(5)
        server._listen_command(request)
        return []

    def read_return_code(*_args):
        clock.advance(70)
        return 0

    monkeypatch.setattr(engine_module.glob, "glob", cleanup)
    monkeypatch.setattr(engine_module, "get_return_code", read_return_code)
    engine.wait_for_complete("/tmp", "job-1", MagicMock())
    assert engine.job_completion_times == {"job-1": 0}
    assert not engine.run_processes
    runner = JobRunner("/tmp")
    runner.running_jobs["job-1"] = SimpleNamespace(run_aborted=False)
    assert runner.get_client_cleanup_jobs(engine) == set()
    clock.advance(5)
    server._listen_command(request)  # A late report after process retirement must not reset the time.
    assert engine.job_completion_times == {"job-1": 0}
    engine.remove_exception_process("job-1")
    assert not engine.job_completion_times


def test_paused_run_does_not_recreate_completion_timestamp_from_late_waiter():
    info = {
        RunProcessKey.PARTICIPANTS: {},
        RunProcessKey.PROCESS_FINISHED: True,
        RunProcessKey.COMPLETION_OBSERVED_AT: 0,
    }
    engine = _make_wait_engine(info, {})
    engine.job_completion_times["job-1"] = 0
    engine.job_runner = SimpleNamespace(remove_running_job=MagicMock())
    engine.abort_app_on_server = MagicMock()
    engine.pause_server_jobs()
    assert not engine.job_completion_times
    engine.job_runner.remove_running_job.assert_called_once_with("job-1")
    engine.abort_app_on_server.assert_called_once_with("job-1", turn_to_cold=True)
    with (
        patch("nvflare.private.fed.server.server_engine.get_return_code", return_value=0),
        patch("nvflare.private.fed.server.server_engine.glob.glob", return_value=[]),
    ):
        engine.wait_for_complete("/tmp", "job-1", MagicMock())
    assert not engine.job_completion_times
    assert not engine.run_processes


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("pending"), ConnectionError("private-backend-detail"), RuntimeError("private-custom-detail")],
)
def test_wait_for_complete_retains_server_run_until_late_backend_settlement(monkeypatch, failure):
    isolate_time(monkeypatch, "nvflare.private.fed.server.server_engine")
    info = {RunProcessKey.PROCESS_FINISHED: True}
    engine = _make_wait_engine(info, {})
    process = MagicMock()
    attempts = []

    def wait():
        assert engine.run_processes["job-1"] is info
        assert not info.get(RunProcessKey.PROCESS_EXITED, False)
        attempts.append(True)
        if len(attempts) == 1:
            raise failure

    process.wait.side_effect = wait
    with (
        patch("nvflare.private.fed.server.server_engine.time.sleep") as sleep,
        patch("nvflare.private.fed.server.server_engine.get_return_code", return_value=0) as result,
    ):
        sleep.side_effect = lambda _seconds: result.assert_not_called()
        engine.wait_for_complete("/tmp", "job-1", process)
    assert len(attempts) == 2
    sleep.assert_called_once_with(1.0)
    assert "job-1" not in engine.run_processes
    assert info[RunProcessKey.PROCESS_EXITED] is True
    assert "private-backend-detail" not in str(engine.logger.mock_calls)
    assert "private-custom-detail" not in str(engine.logger.mock_calls)


def test_wait_for_complete_retries_result_query_errors(monkeypatch):
    isolate_time(monkeypatch, "nvflare.private.fed.server.server_engine")
    info = {RunProcessKey.PROCESS_FINISHED: True}
    engine = _make_wait_engine(info, {})
    process = MagicMock()

    def still_owned(_seconds):
        assert engine.run_processes["job-1"] is info
        assert info[RunProcessKey.PROCESS_EXITED] is True

    with (
        patch("nvflare.private.fed.server.server_engine.time.sleep", side_effect=still_owned) as sleep,
        patch(
            "nvflare.private.fed.server.server_engine.get_return_code",
            side_effect=[ConnectionError("private-result-detail"), 0],
        ),
    ):
        engine.wait_for_complete("/tmp", "job-1", process)
    process.wait.assert_called_once()
    sleep.assert_called_once_with(1.0)
    assert "job-1" not in engine.run_processes
    assert "private-result-detail" not in str(engine.logger.mock_calls)
