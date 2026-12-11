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

import io
import json
import os
from contextlib import nullcontext
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call, patch
from zipfile import ZipFile

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import ConfigVarName, FLContextKey, RunProcessKey, SystemConfigs, WorkspaceConstants
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.apis.workspace import Workspace
from nvflare.app_common.job_schedulers.job_scheduler import DefaultJobScheduler
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.utils.archive_source import ArchivePlatformUnsupported
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.zip_utils import get_all_file_paths, zip_directory_to_file
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.defs import CellMessageHeaderKeys, JobOutcomeMsgKey, new_cell_message
from nvflare.private.fed.resource_stats.archive_reader import WorkspaceResourceStatsReader
from nvflare.private.fed.resource_stats.handoff import terminal_handoff_path, write_terminal_handoff
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.job_runner import JobRunner, _FinishedJobState
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.training_cmds import TrainingCommandModule
from nvflare.private.fed.utils.job_cert_utils import write_job_cert
from tests.resource_stats_report_test_utils import _participant_summary
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ThreadGroup


def _patch_job_runner_sleep(side_effect):
    """Patch the ``time`` name bound inside the job_runner module only.

    Patching ``job_runner.time.sleep`` would mutate the process-global ``time``
    module, so a leftover daemon thread from another test in the same worker
    calling ``time.sleep`` would run the side effect and trip the loop's stop
    condition early (FLARE-3034).
    """
    return patch(
        "nvflare.private.fed.server.job_runner.time",
        **{"sleep.side_effect": side_effect, "monotonic.return_value": 0.0},
    )


def _make_runner_inputs(num_clients=1):
    runner = JobRunner(workspace_root="/tmp")
    runner.resource_stats.start_job = MagicMock()
    runner.log_info = MagicMock()
    runner.log_warning = MagicMock()
    runner.fire_event = MagicMock()

    fl_ctx = MagicMock()
    engine = MagicMock()
    fl_ctx.get_engine.return_value = engine

    client_obj = MagicMock()
    client_obj.to_dict.return_value = {"name": "site-1"}
    engine.get_job_clients.return_value = {"token-1": client_obj}
    engine.start_app_on_server.return_value = ""
    engine.start_client_job.return_value = [MagicMock()]

    job = MagicMock()
    job.job_id = "job-1"
    job.meta = {JobMetaKey.JOB_NAME.value: "hello-pt"}
    job.min_sites = 0  # no minimum by default
    job.required_sites = None  # no required sites by default

    client_sites = {"site-1": MagicMock()}
    return runner, fl_ctx, engine, job, client_sites


def _make_workspace_save_inputs(run_dir, result_root, log_root, audit_root):
    runner = JobRunner(workspace_root="/tmp")
    runner.log_debug = MagicMock()
    runner.log_warning = MagicMock()

    workspace = MagicMock()
    workspace.get_job_archive_dirs.return_value = (run_dir, result_root, log_root, audit_root)

    job_manager = MagicMock()
    # no stored job by default, so the workspace is archived whole; tests of the outputs split set one with
    # _deployed_job
    job_manager.get_job.return_value = None
    engine = MagicMock()
    engine.get_component.return_value = job_manager

    fl_ctx = MagicMock()
    fl_ctx.get_prop.return_value = "job-1"
    fl_ctx.get_workspace.return_value = workspace
    fl_ctx.get_engine.return_value = engine
    return runner, fl_ctx, job_manager


# ---------------------------------------------------------------------------
# strict flag wiring
# ---------------------------------------------------------------------------


def test_fire_job_lifecycle_event_includes_job_id():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event_with_data = MagicMock()
    fl_ctx = MagicMock()

    runner._fire_job_lifecycle_event(EventType.JOB_STARTED, "job-1", fl_ctx)

    runner.fire_event_with_data.assert_called_once_with(
        EventType.JOB_STARTED, fl_ctx, FLContextKey.EVENT_DATA, {JobMetaKey.JOB_ID.value: "job-1"}
    )


def test_lifecycle_event_delivers_explicit_job_id_to_scheduler():
    scheduler = DefaultJobScheduler(max_jobs=5)
    runner = JobRunner(workspace_root="/tmp")

    engine = MagicMock()
    engine.fire_event.side_effect = lambda event_type, ctx: fire_event_to_components(event_type, [scheduler], ctx)
    fl_ctx = FLContextManager(engine=engine).new_context()
    fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, "wrong-job")  # racy sticky value

    runner._fire_job_lifecycle_event(EventType.JOB_STARTED, "job-1", fl_ctx)

    assert scheduler.scheduled_jobs == ["job-1"]
    assert fl_ctx.get_prop(FLContextKey.EVENT_DATA) is None  # cleaned up after the fire

    runner._fire_job_lifecycle_event(EventType.JOB_COMPLETED, "job-1", fl_ctx)

    assert scheduler.scheduled_jobs == []


@pytest.mark.parametrize("operation", ["mark_run_aborted", "fail_run"])
def test_job_terminal_operations_do_not_change_other_contexts(operation):
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()
    engine = MagicMock()
    engine.exception_run_processes = {}
    engine.run_processes = {}
    manager = FLContextManager(engine=engine)
    contexts = []
    for job_id in ("job-A", "job-B"):
        ctx = manager.new_context()
        job = MagicMock(job_id=job_id)
        runner.running_jobs[job_id] = job
        if operation == "fail_run":
            assert runner.fail_run(job_id, ProcessExitCode.EXCEPTION, ctx) == ""
        else:
            assert runner.mark_run_aborted(job_id, ctx) == ""
        contexts.append(ctx)

    assert [ctx.get_prop(FLContextKey.CURRENT_JOB_ID) for ctx in contexts] == ["job-A", "job-B"]
    assert manager.new_context().get_prop(FLContextKey.CURRENT_JOB_ID) is None


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=False)
def test_start_run_passes_strict_false_when_flag_disabled(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = []  # no timeouts
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()
    runner._fire_job_lifecycle_event = MagicMock()

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    mock_get_bool.assert_called_once()
    mock_check_replies.assert_called_once()
    assert mock_check_replies.call_args.kwargs["strict"] is False
    runner._fire_job_lifecycle_event.assert_called_once_with(EventType.JOB_STARTED, "job-1", fl_ctx)


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_passes_strict_true_when_flag_enabled(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = []  # no timeouts
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    mock_get_bool.assert_called_once()
    mock_check_replies.assert_called_once()
    assert mock_check_replies.call_args.kwargs["strict"] is True


# ---------------------------------------------------------------------------
# timeout exclusion in _start_run
# ---------------------------------------------------------------------------


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_proceeds_when_timed_out_clients_within_min_sites(mock_get_bool, mock_check_replies):
    """When some clients time out but active count >= min_sites, job proceeds with a warning."""
    mock_check_replies.return_value = ["site-2"]  # site-2 timed out
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()
    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1  # require at least 1; site-1 is still active

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    runner.log_warning.assert_called_once()
    warning_msg = runner.log_warning.call_args[0][1]
    assert "site-2" in warning_msg
    assert "timed out" in warning_msg


@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=False)
def test_start_run_non_strict_excludes_timed_out_clients_from_meta(mock_get_bool):
    """Even when strict checking is disabled, JOB_CLIENTS should include only active clients."""
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    ok_reply = Message(topic="reply", body="ok")
    ok_reply.set_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
    req1 = Message(topic="req", body="")
    req2 = Message(topic="req", body="")
    engine.start_client_job.return_value = [
        ClientReply(client_token="token-site-1", client_name="site-1", req=req1, reply=ok_reply),
        ClientReply(client_token="token-site-2", client_name="site-2", req=req2, reply=None),
    ]

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_raises_when_timed_out_clients_breach_min_sites(mock_get_bool, mock_check_replies):
    """When timeouts cause active count to fall below min_sites, _start_run raises."""
    mock_check_replies.return_value = ["site-1", "site-2"]  # both timed out
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()
    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 2  # need at least 2; 0 active after timeouts

    with pytest.raises(RuntimeError, match="min_sites"):
        runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_updates_job_clients_meta_after_timeout_exclusion(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = ["site-2"]
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}
    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_keeps_job_clients_meta_when_no_timeouts(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = []
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}
    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}, {"name": "site-2"}]


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_sets_job_clients_meta_before_start_client_job(mock_get_bool, mock_check_replies):
    mock_check_replies.return_value = []
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    seen_job_clients_meta = {}

    def _start_client_job_side_effect(passed_job, passed_client_sites, passed_fl_ctx):
        seen_job_clients_meta["value"] = passed_job.meta.get(JobMetaKey.JOB_CLIENTS)
        return [MagicMock()]

    engine.start_client_job.side_effect = _start_client_job_side_effect

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert seen_job_clients_meta["value"] == [{"name": "site-1"}, {"name": "site-2"}]


@pytest.mark.parametrize(
    ("section", "file_name"),
    [(SystemConfigs.STARTUP_CONF, "fed_server.json"), (SystemConfigs.RESOURCES_CONF, "resources.json")],
)
def test_job_cert_valid_days_read_from_server_config(tmp_path, section, file_name):
    (tmp_path / file_name).write_text(json.dumps({ConfigVarName.JOB_CERT_VALID_DAYS: 7}))
    ConfigService.reset()
    ConfigService.initialize(section_files={section: file_name}, config_path=[str(tmp_path)])
    try:
        assert JobRunner(workspace_root=str(tmp_path)).job_cert_valid_days == 7
    finally:
        ConfigService.reset()


def test_save_workspace_skips_duplicate_missing_sources(tmp_path):
    missing = str(tmp_path / "missing")
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(missing, missing, missing, missing)

    runner._save_workspace(fl_ctx)

    job_manager.save_workspace.assert_not_called()
    assert runner.log_warning.call_args_list == [
        call(fl_ctx, f"Skipping unavailable workspace archive source for job job-1: {missing}"),
        call(fl_ctx, "No workspace archive sources are available for finished job job-1"),
    ]


def _deployed_job(job_manager, app_files=None, deploy_to=("server",), meta=None):
    """A stored job whose server app holds ``app_files``: path in the app -> content as deployed."""
    data = io.BytesIO()
    with ZipFile(data, "w") as z:
        for name, content in dict(app_files or {}).items():
            z.writestr(name, content)
    job = MagicMock(meta=dict(meta or {}))
    job.get_deployment.return_value = {"app": list(deploy_to)}
    job.get_application.return_value = data.getvalue()
    job_manager.get_job.return_value = job
    return job


def _files(root):
    return sorted(
        os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/") for d, _, files in os.walk(root) for f in files
    )


def _run_dir_with_model(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "app_server").mkdir(parents=True)
    (run_dir / "app_server" / "FL_global_model.pt").write_bytes(b"model")
    (run_dir / "log.txt").write_text("log")
    return run_dir


def _capture_archives(job_manager):
    archived = {}

    def _save_job_outputs(job_id, folders, ctx):
        archived["outputs"] = [f for folder in folders for f in _files(folder)]
        return "/store/job-1/outputs"

    def _save_workspace(job_id, folders, ctx):
        archived["workspace"] = [f for folder in folders for f in _files(folder)]
        return "/store/job-1/workspace"

    job_manager.save_job_outputs.side_effect = _save_job_outputs
    job_manager.save_workspace.side_effect = _save_workspace
    return archived


def _no_link_folders_left(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_save_workspace_stores_the_jobs_outputs_once_apart_from_the_rest(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)
    archived = _capture_archives(job_manager)

    runner._save_workspace(fl_ctx)

    assert archived == {"outputs": ["app_server/FL_global_model.pt"], "workspace": ["log.txt"]}
    assert not run_dir.exists()
    assert _no_link_folders_left(tmp_path)


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("linked_credentials", [False, True])
def test_workspace_download_archive_symlink_policy(tmp_path, monkeypatch, split, linked_credentials):
    job_id = "job-1"
    workspace_root = tmp_path / "workspace"
    (workspace_root / "startup").mkdir(parents=True)
    (workspace_root / "local").mkdir()
    result_root = tmp_path / "results"
    monkeypatch.setenv(WorkspaceConstants.ENV_VAR_RESULT_ROOT, str(result_root))
    monkeypatch.delenv(WorkspaceConstants.ENV_VAR_LOG_ROOT, raising=False)
    monkeypatch.delenv(WorkspaceConstants.ENV_VAR_AUDIT_ROOT, raising=False)
    workspace = Workspace(str(workspace_root), "server")

    run_dir = workspace_root / f"{WorkspaceConstants.WORKSPACE_PREFIX}{job_id}"
    run_dir.mkdir()
    (run_dir / "model.pt").write_bytes(b"model")
    (run_dir / "log.txt").write_bytes(b"log")
    external = tmp_path / "external"
    external.mkdir()
    (external / "sentinel.txt").write_bytes(b"external")
    (run_dir / "external.txt").symlink_to(external / "sentinel.txt")
    (run_dir / "external_dir").symlink_to(external, target_is_directory=True)
    (run_dir / "latest.pt").symlink_to("model.pt")
    if linked_credentials:
        write_job_cert(str(run_dir), b"cert", b"key")
        (run_dir / "job_cert").rename(run_dir / "private-identity")
        (run_dir / "job_cert").symlink_to("private-identity", target_is_directory=True)
    # A configured job result directory is also an archive input. Its name must
    # be checked before a workspace getter can resolve it to another directory.
    unrelated = result_root / "unrelated"
    unrelated.mkdir()
    (unrelated / "sentinel.txt").write_bytes(b"unrelated")
    (result_root / "server" / job_id).symlink_to(unrelated, target_is_directory=True)

    runner, fl_ctx, job = _make_workspace_save_inputs("", "", "", "")
    fl_ctx.get_workspace.return_value = workspace
    monkeypatch.delenv("NVFL_JOB_STORE_ROOT", raising=False)
    store = FilesystemStorage()
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    store.create_object(manager.job_uri(job_id), b"job", {})
    monkeypatch.setattr(manager, "_get_job_store", lambda ctx: store)
    if split:
        _deployed_job(job)
    monkeypatch.setattr(manager, "get_job", job.get_job)
    fl_ctx.get_engine.return_value.get_component.return_value = manager

    if linked_credentials:
        with pytest.raises(OSError, match="job_cert"):
            runner._save_workspace(fl_ctx)
        assert {"workspace", "outputs"}.isdisjoint(store.list_components_of_object(manager.job_uri(job_id)))
        assert (run_dir / "job_cert").is_symlink()
        assert (run_dir / "private-identity" / "job.key").read_bytes() == b"key"
        assert (run_dir / "model.pt").read_bytes() == b"model"
        return

    runner._save_workspace(fl_ctx)

    with ZipFile(io.BytesIO(manager.get_storage_component(job_id, "workspace", fl_ctx))) as archive:
        expected = {"log.txt": b"log"}
        if not split:
            expected["model.pt"] = b"model"
        assert {name: archive.read(name) for name in archive.namelist()} == expected

    if split:
        with ZipFile(io.BytesIO(manager.get_storage_component(job_id, "outputs", fl_ctx))) as archive:
            assert archive.namelist() == ["model.pt"]
            assert archive.read("model.pt") == b"model"
    assert (unrelated / "sentinel.txt").read_bytes() == b"unrelated"
    assert (external / "sentinel.txt").read_bytes() == b"external"
    assert not run_dir.exists()


def test_save_workspace_keeps_the_running_jobs_client_logs_in_the_workspace(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    (run_dir / "site-1").mkdir()
    (run_dir / "site-1" / "log.txt").write_text("client training log")  # streamed by JobLogReceiver
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)  # the stored meta lacks the job's clients
    runner.running_jobs["job-1"] = MagicMock(meta={JobMetaKey.JOB_CLIENTS: [{"name": "site-1"}]})
    archived = _capture_archives(job_manager)

    runner._save_workspace(fl_ctx)

    assert archived == {"outputs": ["app_server/FL_global_model.pt"], "workspace": ["log.txt", "site-1/log.txt"]}


def test_save_workspace_keeps_everything_in_the_workspace_when_nothing_was_produced(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "app_server" / "config").mkdir(parents=True)
    (run_dir / "app_server" / "config" / "config_fed_server.json").write_text("{}")
    (run_dir / "log.txt").write_text("log")
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    runner.log_info = MagicMock()
    _deployed_job(job_manager, {"config/config_fed_server.json": "{}"})
    archived = _capture_archives(job_manager)

    runner._save_workspace(fl_ctx)

    job_manager.save_job_outputs.assert_not_called()
    assert archived == {"workspace": ["app_server/config/config_fed_server.json", "log.txt"]}


@pytest.mark.parametrize("deploy_to", [("server",), ("@ALL",)])
def test_every_file_the_job_produced_is_stored_apart(tmp_path, deploy_to):
    run_dir = _run_dir_with_model(tmp_path)
    for name, content in {
        "app_server/config/config_fed_server.json": "{}",
        "app_server/custom/net.py": "net",
        "metrics/metrics_summary.json": "{}",
        "meta.json": "{}",
    }.items():
        (run_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / name).write_text(content)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager, {"config/config_fed_server.json": "{}", "custom/net.py": "net"}, deploy_to)
    archived = _capture_archives(job_manager)

    runner._save_workspace(fl_ctx)

    # the server app and job files deployed with the job, and the server's log, stay with the rest
    assert archived == {
        "outputs": ["app_server/FL_global_model.pt", "metrics/metrics_summary.json"],
        "workspace": ["app_server/config/config_fed_server.json", "app_server/custom/net.py", "log.txt", "meta.json"],
    }
    job_manager.update_meta.assert_called_once_with("job-1", {"job_outputs_stored": True}, fl_ctx)


def test_a_trained_model_saved_over_the_deployed_seed_checkpoint_is_stored_apart(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    (run_dir / "app_server" / "custom").mkdir()
    (run_dir / "app_server" / "custom" / "seed.pt").write_text("trained")  # shipped as "seed", then rewritten
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager, {"custom/seed.pt": "seed"})
    archived = _capture_archives(job_manager)

    runner._save_workspace(fl_ctx)

    assert archived["outputs"] == ["app_server/FL_global_model.pt", "app_server/custom/seed.pt"]


def test_a_retry_that_cannot_read_the_job_clears_an_earlier_outputs_record(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    runner.log_info = MagicMock()
    _deployed_job(job_manager)
    archived = _capture_archives(job_manager)
    job_manager.save_workspace.side_effect = [OSError("store unavailable"), "/store/job-1/workspace"]

    with pytest.raises(OSError):
        runner._save_workspace(fl_ctx)  # outputs v1 stored and recorded, the workspace save failed
    (run_dir / "app_server" / "FL_global_model.pt").write_text("model v2")
    job_manager.get_job.return_value = None  # the job's meta cannot be read on the retry
    job_manager.update_meta.reset_mock()
    job_manager.save_workspace.side_effect = lambda job_id, folders, ctx: archived.update(
        workspace=[f for folder in folders for f in _files(folder)]
    )

    runner._save_workspace(fl_ctx)

    # stored whole, with v2: downloads must no longer select the v1 outputs archive
    assert archived["workspace"] == ["app_server/FL_global_model.pt", "log.txt"]
    job_manager.update_meta.assert_called_once_with("job-1", {"job_outputs_stored": False}, fl_ctx)


def test_an_unreadable_server_app_keeps_the_workspace_whole(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    job = _deployed_job(job_manager)
    job.get_application.side_effect = RuntimeError("store unavailable")  # its own files could pass as outputs
    archived = _capture_archives(job_manager)

    runner._save_workspace(fl_ctx)

    job_manager.save_job_outputs.assert_not_called()
    assert archived == {"workspace": ["app_server/FL_global_model.pt", "log.txt"]}


@pytest.mark.parametrize("failure", ["raises", "not_saved"])
def test_save_workspace_keeps_outputs_in_the_workspace_when_they_are_not_stored(tmp_path, failure):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)
    archived = _capture_archives(job_manager)
    if failure == "raises":
        job_manager.save_job_outputs.side_effect = OSError("disk full")
    else:
        job_manager.save_job_outputs.side_effect = None
        job_manager.save_job_outputs.return_value = None  # a job store that does not save it

    runner._save_workspace(fl_ctx)

    # nothing was moved, so the model is simply archived with the rest
    assert archived["workspace"] == ["app_server/FL_global_model.pt", "log.txt"]
    assert _no_link_folders_left(tmp_path)


def test_a_retry_after_a_failed_workspace_save_stores_the_same_outputs_again(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    runner.log_exception = MagicMock()
    _deployed_job(job_manager)
    stored_outputs = []
    job_manager.save_job_outputs.side_effect = (
        lambda job_id, folders, ctx: stored_outputs.append([f for folder in folders for f in _files(folder)])
        or "/store/job-1/outputs"
    )
    job_manager.save_workspace.side_effect = [OSError("store unavailable"), "/store/job-1/workspace"]

    with pytest.raises(OSError):
        runner._save_workspace(fl_ctx)
    assert (run_dir / "app_server" / "FL_global_model.pt").exists()  # untouched by the failed attempt
    assert _no_link_folders_left(tmp_path)
    runner._save_workspace(fl_ctx)

    assert stored_outputs == [["app_server/FL_global_model.pt"]] * 2


def test_save_workspace_records_that_the_outputs_are_stored_apart(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)
    _capture_archives(job_manager)

    runner._save_workspace(fl_ctx)

    job_manager.update_meta.assert_called_once_with("job-1", {"job_outputs_stored": True}, fl_ctx)


def test_a_fallback_after_an_earlier_split_clears_the_record(tmp_path, monkeypatch):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    runner.log_info = MagicMock()
    _deployed_job(job_manager, meta={"job_outputs_stored": True})
    archived = _capture_archives(job_manager)

    def cross_device(*args, **kwargs):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", cross_device)

    runner._save_workspace(fl_ctx)

    # the whole workspace is stored, and downloads must not use the older outputs archive
    assert archived == {"workspace": ["app_server/FL_global_model.pt", "log.txt"]}
    job_manager.update_meta.assert_called_once_with("job-1", {"job_outputs_stored": False}, fl_ctx)


def test_a_fallback_clears_the_record_even_when_the_job_cannot_be_read(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    job_manager.get_job.side_effect = RuntimeError("store unavailable")
    archived = _capture_archives(job_manager)

    runner._save_workspace(fl_ctx)

    assert archived == {"workspace": ["app_server/FL_global_model.pt", "log.txt"]}
    job_manager.update_meta.assert_called_once_with("job-1", {"job_outputs_stored": False}, fl_ctx)


def test_a_record_that_may_have_been_set_before_failing_is_cleared(tmp_path):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    _deployed_job(job_manager)  # the meta read before the attempt: not set
    archived = _capture_archives(job_manager)
    # the store saved the record, then raised (e.g. a timeout after the write)
    job_manager.update_meta.side_effect = [RuntimeError("timed out"), None]

    runner._save_workspace(fl_ctx)

    # the workspace is stored whole, so the record must not say the outputs are stored apart
    assert archived["workspace"] == ["app_server/FL_global_model.pt", "log.txt"]
    assert job_manager.update_meta.call_args_list[-1].args == ("job-1", {"job_outputs_stored": False}, fl_ctx)


def test_a_failed_record_clear_fails_the_archival_so_it_is_retried(tmp_path, monkeypatch):
    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    runner.log_info = MagicMock()
    _deployed_job(job_manager, meta={"job_outputs_stored": True})
    job_manager.update_meta.side_effect = RuntimeError("meta store unavailable")
    monkeypatch.setattr(os, "link", MagicMock(side_effect=OSError(18, "Invalid cross-device link")))

    with pytest.raises(RuntimeError):
        runner._save_workspace(fl_ctx)

    job_manager.save_workspace.assert_not_called()
    assert (run_dir / "app_server" / "FL_global_model.pt").exists()  # nothing lost; the retry starts over


def test_a_job_store_without_save_job_outputs_skips_the_split(tmp_path):
    from nvflare.apis.job_def_manager_spec import JobDefManagerSpec

    run_dir = _run_dir_with_model(tmp_path)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))

    class _OlderStore:
        save_job_outputs = JobDefManagerSpec.save_job_outputs

        def __init__(self):
            self.get_job = MagicMock()
            self.archived = None

        def save_workspace(self, job_id, folders, ctx):
            self.archived = [f for folder in folders for f in _files(folder)]
            return "/store/job-1/workspace"

    store = _OlderStore()
    fl_ctx.get_engine.return_value.get_component.return_value = store

    runner._save_workspace(fl_ctx)

    store.get_job.assert_not_called()  # no walk, no links
    assert store.archived == ["app_server/FL_global_model.pt", "log.txt"]


def test_save_workspace_archives_only_existing_deduplicated_sources(tmp_path):
    run_dir = tmp_path / "run"
    result_root = tmp_path / "result"
    missing = str(tmp_path / "missing")
    run_dir.mkdir()
    result_root.mkdir()
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(result_root), missing)
    job_manager.save_workspace.return_value = "/store/job-1/workspace"

    runner._save_workspace(fl_ctx)

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir), str(result_root)], fl_ctx)
    runner.log_warning.assert_called_once_with(
        fl_ctx, f"Skipping unavailable workspace archive source for job job-1: {missing}"
    )
    assert not run_dir.exists()
    assert not result_root.exists()


def test_save_workspace_destroys_job_credential_before_archiving(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "app_server").mkdir()
    (run_dir / "app_server" / "result.txt").write_text("2")
    write_job_cert(str(run_dir), b"cert", b"key")
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(str(run_dir), str(run_dir), str(run_dir), str(run_dir))
    archived = {}

    def _capture(job_id, sources, ctx):
        archived[job_id] = sorted(
            os.path.relpath(f, sources[0]) for f in get_all_file_paths(sources[0]) if os.path.isfile(f)
        )
        return "/store/job-1/workspace"

    job_manager.save_workspace.side_effect = _capture

    runner._save_workspace(fl_ctx)

    assert archived["job-1"] == [os.path.join("app_server", "result.txt")]
    assert not run_dir.exists()


def test_save_workspace_leaves_credentials_outside_a_symlink_untouched(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    other_run = tmp_path / "other"
    write_job_cert(str(other_run), b"other-cert", b"other-key")
    (run_dir / "job_cert").symlink_to(other_run / "job_cert", target_is_directory=True)
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    with pytest.raises(OSError, match="job_cert"):
        runner._save_workspace(fl_ctx)

    job_manager.save_workspace.assert_not_called()
    job_manager.save_job_outputs.assert_not_called()
    assert (other_run / "job_cert" / "job.crt").read_bytes() == b"other-cert"
    assert (other_run / "job_cert" / "job.key").read_bytes() == b"other-key"
    assert (run_dir / "job_cert").is_symlink()


def test_job_completion_reports_unsupported_archiving_without_retrying(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner, ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    runner.fire_event = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    engine = ctx.get_engine.return_value
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    job = MagicMock(job_id="job-1", run_aborted=True)
    runner.running_jobs = {"job-1": job}
    runner._save_workspace = MagicMock(side_effect=ArchivePlatformUnsupported("no-follow operations unavailable"))
    runner.ask_to_stop = False
    with _patch_job_runner_sleep(lambda _: setattr(runner, "ask_to_stop", True)):
        runner._job_complete_process(engine)

    runner._save_workspace.assert_called_once()
    runner.log_exception.assert_not_called()
    assert "Workspace sources were retained" in runner.log_error.call_args.args[1]
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, ctx)
    assert run_dir.is_dir()


def test_save_workspace_tolerates_source_disappearing_during_cleanup(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))

    def _archive_then_remove_source(*_args):
        run_dir.rmdir()
        return "/store/job-1/workspace"

    job_manager.save_workspace.side_effect = _archive_then_remove_source

    runner._save_workspace(fl_ctx)

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], fl_ctx)
    runner.log_warning.assert_called_once_with(
        fl_ctx, f"Workspace archive source disappeared before cleanup for job job-1: {run_dir}"
    )


def test_save_workspace_retries_cleanup_without_rewriting_archive(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    finished_state = _FinishedJobState(status=RunStatus.FINISHED_COMPLETED)

    cleanup_attempts = 0

    def _fail_cleanup_once(_path):
        nonlocal cleanup_attempts
        cleanup_attempts += 1
        if cleanup_attempts == 1:
            raise PermissionError("denied")
        run_dir.rmdir()

    with patch("nvflare.private.fed.server.job_runner.shutil.rmtree", side_effect=_fail_cleanup_once):
        with pytest.raises(PermissionError, match="denied"):
            runner._save_workspace(fl_ctx, finished_state)
        runner._save_workspace(fl_ctx, finished_state)

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], fl_ctx)
    assert finished_state.workspace_archive_written is True
    assert finished_state.workspace_archive_sources == (str(run_dir),)
    assert cleanup_attempts == 2
    assert not run_dir.exists()


def test_save_workspace_retries_remaining_cleanup_after_earlier_source_was_removed(tmp_path):
    run_dir = tmp_path / "run"
    result_root = tmp_path / "result"
    run_dir.mkdir()
    result_root.mkdir()
    runner, fl_ctx, job_manager = _make_workspace_save_inputs(
        str(run_dir), str(run_dir), str(result_root), str(result_root)
    )
    finished_state = _FinishedJobState(status=RunStatus.FINISHED_COMPLETED)

    cleanup_calls = []
    result_cleanup_attempts = 0

    def _fail_second_source_once(path):
        nonlocal result_cleanup_attempts
        cleanup_calls.append(path)
        if path == str(run_dir):
            if not run_dir.exists():
                raise FileNotFoundError(path)
            run_dir.rmdir()
            return

        result_cleanup_attempts += 1
        if result_cleanup_attempts == 1:
            raise PermissionError("denied")
        result_root.rmdir()

    with patch("nvflare.private.fed.server.job_runner.shutil.rmtree", side_effect=_fail_second_source_once):
        with pytest.raises(PermissionError, match="denied"):
            runner._save_workspace(fl_ctx, finished_state)
        runner._save_workspace(fl_ctx, finished_state)

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir), str(result_root)], fl_ctx)
    assert finished_state.workspace_archive_sources == (str(run_dir), str(result_root))
    assert cleanup_calls == [str(run_dir), str(result_root), str(run_dir), str(result_root)]
    runner.log_warning.assert_called_once_with(
        fl_ctx, f"Workspace archive source disappeared before cleanup for job job-1: {run_dir}"
    )
    assert not run_dir.exists()
    assert not result_root.exists()


def test_save_workspace_uses_explicit_job_id_over_sticky_context_id(tmp_path):
    job_a_dir = tmp_path / "job-A"
    job_a_dir.mkdir()
    job_b_dir = tmp_path / "job-B"
    job_b_dir.mkdir()

    runner, fl_ctx, job_manager = _make_workspace_save_inputs("", "", "", "")
    fl_ctx.get_prop.return_value = "job-B"  # racy sticky CURRENT_JOB_ID points at another job
    workspace = fl_ctx.get_workspace.return_value
    workspace.get_job_archive_dirs.side_effect = lambda job_id: (str(tmp_path / job_id),) * 4

    runner._save_workspace(fl_ctx, job_id="job-A")

    job_manager.save_workspace.assert_called_once_with("job-A", [str(job_a_dir)], fl_ctx)
    assert not job_a_dir.exists()
    assert job_b_dir.exists()


def test_job_complete_process_retries_cleanup_without_resaving_workspace(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner, completion_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    runner.fire_event = MagicMock()
    runner.log_exception = MagicMock()
    runner.ask_to_stop = False
    job_manager.save_workspace.return_value = "/store/job-1/workspace"

    engine = completion_ctx.get_engine.return_value
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.new_context.side_effect = [nullcontext(completion_ctx), nullcontext(completion_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = True
    runner.running_jobs = {"job-1": job}

    cleanup_attempts = 0

    def _fail_cleanup_once(_path):
        nonlocal cleanup_attempts
        cleanup_attempts += 1
        if cleanup_attempts == 1:
            raise PermissionError("denied")
        run_dir.rmdir()

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with (
        patch("nvflare.private.fed.server.job_runner.shutil.rmtree", side_effect=_fail_cleanup_once),
        _patch_job_runner_sleep(_stop_after_second_pass),
    ):
        runner._job_complete_process(engine)

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], completion_ctx)
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, completion_ctx)
    runner.log_exception.assert_called_once()
    assert cleanup_attempts == 2
    assert not run_dir.exists()


def test_job_complete_process_publishes_status_after_persistent_cleanup_failure(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner, completion_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    runner.fire_event = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    runner.ask_to_stop = False
    job_manager.save_workspace.return_value = "/store/job-1/workspace"

    engine = completion_ctx.get_engine.return_value
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.new_context.side_effect = [nullcontext(completion_ctx), nullcontext(completion_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = True
    runner.running_jobs = {"job-1": job}

    sleep_count = 0
    clock = ManualClock(now=0)

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True
        else:
            clock.advance(60)

    clock.sleep = _stop_after_second_pass
    with (
        patch("nvflare.private.fed.server.job_runner.shutil.rmtree", side_effect=PermissionError("denied")) as rmtree,
        patch("nvflare.private.fed.server.job_runner.time", clock),
    ):
        runner._job_complete_process(engine)

    job_manager.save_workspace.assert_called_once_with("job-1", [str(run_dir)], completion_ctx)
    assert rmtree.call_args_list == [call(str(run_dir)), call(str(run_dir))]
    runner.log_exception.assert_called_once()
    runner.log_error.assert_called_once_with(
        completion_ctx,
        "Workspace cleanup for finished job (job-1) kept failing for 60 seconds; publishing terminal status with "
        "archived artifacts: PermissionError: denied",
    )
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, completion_ctx)
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, completion_ctx),
        call(EventType.JOB_COMPLETED, completion_ctx),
    ]
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._finished_job_states
    assert run_dir.exists()


def test_job_complete_process_saves_workspace_before_publishing_aborted_status():
    runner = JobRunner(workspace_root="/tmp")
    runner._fire_job_lifecycle_event = MagicMock()
    runner.log_debug = MagicMock()
    runner._save_workspace = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = True
    runner.running_jobs = {"job-1": job}

    parent = MagicMock()
    parent.attach_mock(runner._save_workspace, "save_workspace")
    parent.attach_mock(job_manager.set_status, "set_status")
    parent.attach_mock(runner._fire_job_lifecycle_event, "fire_job_lifecycle_event")

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_first_pass):
        runner._job_complete_process(engine)

    completion_ctx.set_prop.assert_called_once_with(FLContextKey.CURRENT_JOB_ID, "job-1", sticky=False)
    assert parent.mock_calls == [
        call.save_workspace(completion_ctx, ANY, "job-1"),
        call.set_status("job-1", RunStatus.FINISHED_ABORTED, completion_ctx),
        call.fire_job_lifecycle_event(EventType.JOB_ABORTED, "job-1", completion_ctx),
        call.fire_job_lifecycle_event(EventType.JOB_COMPLETED, "job-1", completion_ctx),
    ]
    engine.remove_exception_process.assert_called_once_with("job-1")
    assert "job-1" not in runner.running_jobs


def test_get_finished_job_status_maps_aborted_launcher_return_code_to_finished_aborted():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()

    engine = MagicMock()
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.ABORTED,
        }
    }

    job = MagicMock()
    job.job_id = "job-1"
    job_manager = MagicMock()
    fl_ctx = MagicMock()

    status = runner._get_finished_job_status(engine, job, fl_ctx)

    assert status == RunStatus.FINISHED_ABORTED
    job_manager.set_status.assert_not_called()
    runner.abort_client_run.assert_not_called()


@pytest.mark.parametrize(
    "failure_code, expected_status",
    [
        (ProcessExitCode.CONFIG_ERROR, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (ProcessExitCode.EXCEPTION, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (JobReturnCode.EXECUTION_ERROR, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (ProcessExitCode.INFRASTRUCTURE_ERROR, RunStatus.FINISHED_ABNORMAL),
    ],
)
def test_get_finished_job_status_maps_failure_return_code(failure_code, expected_status):
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()

    engine = MagicMock()
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: failure_code,
        }
    }

    job = MagicMock()
    job.job_id = "job-1"
    job_manager = MagicMock()
    fl_ctx = MagicMock()

    status = runner._get_finished_job_status(engine, job, fl_ctx)

    assert status == expected_status
    job_manager.set_status.assert_not_called()
    runner.abort_client_run.assert_not_called()


@pytest.mark.parametrize(
    "failure_code",
    [
        ProcessExitCode.CONFIG_ERROR,
        ProcessExitCode.EXCEPTION,
        ProcessExitCode.UNSAFE_COMPONENT,
        JobReturnCode.EXECUTION_ERROR,
    ],
)
def test_get_finished_job_status_exception_return_code_overrides_clean_sj_finish(failure_code):
    """fail_run sets PROCESS_RETURN_CODE=EXCEPTION before _stop_run aborts the SJ.
    The SJ's finally clause then sends UPDATE_RUN_STATUS with execution_error=False
    and PROCESS_FINISHED=True. The EXCEPTION code must still win so list_jobs shows
    FINISHED:EXECUTION_EXCEPTION rather than FINISHED:COMPLETED.
    """
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()

    engine = MagicMock()
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: failure_code,
            RunProcessKey.PROCESS_FINISHED: True,
            RunProcessKey.PROCESS_EXE_ERROR: False,
        }
    }

    job = MagicMock()
    job.job_id = "job-1"
    job_manager = MagicMock()
    fl_ctx = MagicMock()

    status = runner._get_finished_job_status(engine, job, fl_ctx)

    assert status == RunStatus.FINISHED_EXECUTION_EXCEPTION
    job_manager.set_status.assert_not_called()


def test_fail_run_records_exception_process_without_setting_aborted_status():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    engine = MagicMock()
    engine.lock = MagicMock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    job = MagicMock()
    job.job_id = "job-1"
    runner.running_jobs = {"job-1": job}

    assert runner.fail_run("job-1", ProcessExitCode.EXCEPTION, fl_ctx) == ""

    engine.lock.__enter__.assert_called_once()
    assert engine.exception_run_processes["job-1"][RunProcessKey.PROCESS_RETURN_CODE] == ProcessExitCode.EXCEPTION
    runner._stop_run.assert_called_once_with("job-1", fl_ctx)
    fl_ctx.set_prop.assert_called_once_with(FLContextKey.CURRENT_JOB_ID, "job-1", sticky=False)


def test_fail_run_preserves_existing_exception_process_entry_under_engine_lock():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    live_run_process = {RunProcessKey.PARTICIPANTS: {"token-1": MagicMock()}}
    existing_exception_process = {
        RunProcessKey.PARTICIPANTS: {},
        RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.ABORTED,
    }
    engine = MagicMock()
    engine.lock = MagicMock()
    engine.run_processes = {"job-1": live_run_process}
    engine.exception_run_processes = {"job-1": existing_exception_process}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    job = MagicMock()
    job.job_id = "job-1"
    runner.running_jobs = {"job-1": job}

    assert runner.fail_run("job-1", ProcessExitCode.EXCEPTION, fl_ctx) == ""

    engine.lock.__enter__.assert_called_once()
    assert engine.exception_run_processes["job-1"] is existing_exception_process
    assert existing_exception_process[RunProcessKey.PROCESS_RETURN_CODE] == ProcessExitCode.EXCEPTION
    assert live_run_process.get(RunProcessKey.PROCESS_RETURN_CODE) is None


@pytest.mark.parametrize(
    "first_code, second_code, expected_code",
    [
        (ProcessExitCode.INFRASTRUCTURE_ERROR, ProcessExitCode.EXCEPTION, ProcessExitCode.INFRASTRUCTURE_ERROR),
        (ProcessExitCode.EXCEPTION, ProcessExitCode.INFRASTRUCTURE_ERROR, ProcessExitCode.INFRASTRUCTURE_ERROR),
        (ProcessExitCode.EXCEPTION, JobReturnCode.ABORTED, ProcessExitCode.EXCEPTION),
        (JobReturnCode.ABORTED, ProcessExitCode.EXCEPTION, ProcessExitCode.EXCEPTION),
    ],
)
def test_fail_run_preserves_failure_precedence(first_code, second_code, expected_code):
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    run_process = {
        RunProcessKey.PARTICIPANTS: {},
        RunProcessKey.PROCESS_RETURN_CODE: first_code,
    }
    engine = MagicMock()
    engine.lock = MagicMock()
    engine.exception_run_processes = {"job-1": run_process}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    runner.running_jobs = {"job-1": MagicMock()}

    assert runner.fail_run("job-1", second_code, fl_ctx) == ""

    assert run_process[RunProcessKey.PROCESS_RETURN_CODE] == expected_code


def test_client_outcome_tracking_api():
    runner = JobRunner(workspace_root="/tmp")
    runner._pending_client_outcomes = {"job-1": {"site-1", "site-2"}, "job-2": set()}

    assert runner.get_client_outcome_jobs() == {"job-1", "job-2"}
    assert runner.get_client_outcome_jobs("site-1") == {"job-1"}
    assert runner.is_client_outcome_pending("job-1", "site-1")
    runner.resolve_client_outcome("job-1", "site-1")
    assert not runner.is_client_outcome_pending("job-1", "site-1")


def test_stop_run_does_not_publish_terminal_status_before_completion():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.fire_event = MagicMock()
    runner._stop_run = MagicMock()

    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value.run_processes = {}

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = False
    runner.running_jobs = {"job-1": job}

    assert runner.stop_run("job-1", fl_ctx) == ""

    runner._stop_run.assert_called_once_with("job-1", fl_ctx)
    assert job.run_aborted is True
    runner.fire_event.assert_not_called()


@pytest.mark.parametrize("dispatch_stage", ["client-abort", "server-abort"])
def test_admin_abort_wins_clean_sj_exit_during_abort_dispatch(dispatch_stage):
    runner = JobRunner("/tmp")
    runner.log_info = MagicMock()
    runner.log_debug = MagicMock()
    runner.fire_event = MagicMock()
    runner._save_workspace = MagicMock()
    engine = MagicMock()
    engine.lock = Lock()
    client = SimpleNamespace(name="site-1")
    engine.client_manager.clients = {"token-1": client}
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {"token-1": client}}}
    engine.exception_run_processes = {}
    ctx = FLContextManager(engine=engine).new_context()
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    job = SimpleNamespace(job_id="job-1", run_aborted=False, meta={})
    runner.running_jobs = {"job-1": job}
    runner._pending_client_outcomes = {"job-1": {"site-1"}}

    def finish_sj_during_rpc(*_args):
        # These are synchronous fake RPC boundaries, not real workers. Verify
        # dispatch holds neither lifecycle lock, then reproduce the exit ordering.
        assert runner.lock.acquire(blocking=False)
        runner.lock.release()
        assert engine.lock.acquire(blocking=False)
        engine.lock.release()
        engine.run_processes.clear()
        with _patch_job_runner_sleep(lambda _: setattr(runner, "ask_to_stop", True)):
            runner._job_complete_process(engine)
        return ""

    runner.abort_client_run = MagicMock(side_effect=finish_sj_during_rpc if dispatch_stage == "client-abort" else None)
    engine.abort_app_on_server.side_effect = finish_sj_during_rpc if dispatch_stage == "server-abort" else None
    engine.abort_app_on_server.return_value = ""

    assert runner.stop_run("job-1", ctx) == ""

    engine.get_component.return_value.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, ctx)
    assert "job-1" not in runner.running_jobs


def test_unsafe_startup_abort_survives_registration_and_clean_sj_exit():
    runner, ctx, engine, job, client_sites = _make_runner_inputs()
    runner.abort_client_run = MagicMock()
    job.run_aborted = False
    engine.lock = Lock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    runner.log_debug = MagicMock()
    runner._save_workspace = MagicMock()
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    client = engine.get_job_clients.return_value["token-1"]
    client.name = "site-1"
    server = object.__new__(FederatedServer)
    server.engine = engine
    server.logger = MagicMock()
    server.client_manager = MagicMock()
    server.client_manager.clients = {"token-1": client}
    server.client_manager.is_from_authorized_client.return_value = True
    engine.job_runner = runner

    def finish_startup_during_abort(*_args):
        # Registration can finish while abort dispatch waits for its fake RPC.
        # The SJ then exits cleanly; its accepted startup abort must survive.
        with engine.lock:
            engine.run_processes.clear()
        with runner.lock:
            runner.running_jobs["job-1"] = job

    runner._stop_run = MagicMock(side_effect=finish_startup_during_abort)

    def report_unsafe_while_start_replies_are_pending(*_args):
        assert "job-1" not in runner.running_jobs
        assert runner.is_client_outcome_pending("job-1", "site-1")
        reply = server.process_job_outcome(
            new_cell_message(
                {CellMessageHeaderKeys.TOKEN: "token-1", MessageHeaderKey.ORIGIN: "site-1"},
                {JobOutcomeMsgKey.JOB_ID: "job-1", JobOutcomeMsgKey.CODE: ProcessExitCode.UNSAFE_COMPONENT},
            )
        )
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
        return [ClientReply("token-1", "site-1", None, Message(topic="start", body=""))]

    engine.start_client_job.side_effect = report_unsafe_while_start_replies_are_pending
    runner._start_run("job-1", job, client_sites, ctx)
    assert not job.run_aborted  # Registration did not copy a flag onto the job object.
    with _patch_job_runner_sleep(lambda _: setattr(runner, "ask_to_stop", True)):
        runner._job_complete_process(engine)

    engine.get_component.return_value.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, ctx)


@pytest.mark.parametrize(
    "code, expected_status",
    [
        (ProcessExitCode.EXCEPTION, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (ProcessExitCode.INFRASTRUCTURE_ERROR, RunStatus.FINISHED_ABNORMAL),
        (ProcessExitCode.UNSAFE_COMPONENT, RunStatus.FINISHED_ABORTED),
        (0, RunStatus.FINISHED_COMPLETED),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("validation", ["accepted", "invalid", "raises"])
def test_start_replies_during_client_statistics_preserve_accepted_verdict(
    monkeypatch, code, expected_status, strict, validation
):
    from nvflare.private.fed.server import job_runner as subject
    from nvflare.private.fed.server.server_state import HotState

    runner, ctx, engine, job, sites = _make_runner_inputs()
    job.run_aborted = False
    engine.lock = Lock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    engine.server.server_state = HotState.__new__(HotState)
    engine.get_cell.return_value = None
    engine.new_context.side_effect = FLContextManager(engine=engine).new_context
    runner.log_debug = MagicMock()
    runner.log_error = MagicMock()
    runner._save_workspace = MagicMock()
    runner._stop_run = MagicMock()
    runner._fire_job_lifecycle_event = MagicMock()
    runner.scheduler = MagicMock()
    runner.scheduler.schedule_job.return_value = (job, sites)
    runner._deploy_job = MagicMock(return_value=("job-1", []))
    runner._check_job_status = MagicMock(
        side_effect=lambda _mgr, _id, status, _ctx: status == RunStatus.FINISHED_ABORTED
    )
    ctx.get_prop.return_value = None
    client = engine.get_job_clients.return_value["token-1"]
    client.name = "site-1"
    server = object.__new__(FederatedServer)
    server.engine = engine
    server.logger = MagicMock()
    server.client_manager = SimpleNamespace(
        clients={"token-1": client}, is_from_authorized_client=lambda token: token == "token-1"
    )
    engine.job_runner = runner
    manager = engine.get_component.return_value
    validation_entered, release_validation = Event(), Event()
    responses = []

    def validate(*_args):
        validation_entered.set()
        release_validation.wait()
        if validation == "raises":
            raise RuntimeError("optional statistics unavailable")
        return validation

    runner.accept_client_resource_report = MagicMock(side_effect=validate)

    def report_outcome():
        responses.append(
            server.process_job_outcome(
                new_cell_message(
                    {CellMessageHeaderKeys.TOKEN: "token-1", MessageHeaderKey.ORIGIN: "site-1"},
                    {
                        JobOutcomeMsgKey.JOB_ID: "job-1",
                        JobOutcomeMsgKey.CODE: code,
                        JobOutcomeMsgKey.RESOURCE_REPORT: {"participant_summary": b"test-report"},
                    },
                )
            )
        )

    # Keep the real handler paused inside the optional validator while real
    # startup consumes the replies and registers the job. No child or transport
    # is launched; the scheduler's completion worker is controlled separately.
    with ThreadGroup(release_validation) as workers:

        def start_replies(*_args):
            assert not runner.running_jobs
            assert runner.is_client_outcome_pending("job-1", "site-1")
            workers.start(report_outcome)
            assert validation_entered.wait(WAIT_TIMEOUT), "outcome handler did not reach statistics validation"
            runner.ask_to_stop = True  # Stop the scheduler after this startup attempt.
            reply = Message(topic="start", body="")
            reply.set_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
            return [ClientReply("token-1", "site-1", None, reply)]

        engine.start_client_job.side_effect = start_replies
        monkeypatch.setattr(subject, "threading", SimpleNamespace(Thread=MagicMock(), Lock=Lock))
        monkeypatch.setattr(subject.ConfigService, "get_bool_var", lambda **_: strict)
        with _patch_job_runner_sleep([None, AssertionError("unexpected scheduler retry")]):
            runner.run(ctx)

        assert manager.set_status.call_args_list == [
            call("job-1", RunStatus.DISPATCHED, ctx),
            call("job-1", RunStatus.RUNNING, ctx),
        ]
        assert runner.running_jobs == {"job-1": job}
        assert not engine.run_processes["job-1"].get(RunProcessKey.STARTUP_FAILED)
        assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]
        runner._fire_job_lifecycle_event.assert_called_once_with(EventType.JOB_STARTED, "job-1", ctx)
        if code in (ProcessExitCode.EXCEPTION, ProcessExitCode.INFRASTRUCTURE_ERROR):
            assert "job-1" not in runner._pending_client_outcomes
            assert engine.exception_run_processes["job-1"][RunProcessKey.PROCESS_RETURN_CODE] == code

    assert len(responses) == 1
    assert responses[0].get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert responses[0].payload[JobOutcomeMsgKey.RESOURCE_REPORT_STATUS] == (
        "server_error" if validation == "raises" else validation
    )
    assert not runner.is_client_outcome_pending("job-1", "site-1")
    assert runner._stop_run.call_count == (0 if code == 0 else 1)
    engine.run_processes.clear()  # SJ exits cleanly after startup.
    runner.ask_to_stop = False
    monkeypatch.setattr(subject, "time", SimpleNamespace(sleep=lambda _: runner.stop()))
    runner._job_complete_process(engine)
    assert manager.set_status.call_args_list[-1] == call("job-1", expected_status, ANY)
    assert not runner.running_jobs


def test_admin_abort_during_archival_preserves_verdict_and_allows_shutdown():
    runner = JobRunner("/tmp")
    runner.log_debug = MagicMock()
    runner.fire_event = MagicMock()
    runner._stop_run = MagicMock()
    engine = MagicMock(spec=ServerEngine)
    engine.lock = Lock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.job_runner = runner
    engine.get_clients.return_value = []
    ctx = FLContextManager(engine=engine).new_context()
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    job = SimpleNamespace(job_id="job-1", run_aborted=False, meta={})
    runner.running_jobs = {"job-1": job}
    module = TrainingCommandModule()
    module._shutdown_app_on_server = MagicMock(return_value="")
    conn = MagicMock(app_ctx=engine)

    def abort_during_archive(*_args):
        assert runner.stop_run("job-1", ctx) == ""
        assert job.run_aborted
        engine.get_component.return_value.set_status.assert_not_called()
        module.shutdown(conn, ["shutdown", "server"])
        module._shutdown_app_on_server.assert_called_once_with(conn)

    runner._save_workspace = MagicMock(side_effect=abort_during_archive)
    with _patch_job_runner_sleep(lambda _: setattr(runner, "ask_to_stop", True)):
        runner._job_complete_process(engine)

    runner._save_workspace.assert_called_once()
    runner._stop_run.assert_called_once_with("job-1", ctx)
    engine.get_component.return_value.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_COMPLETED, ctx)


def test_stop_all_runs_logs_info_for_untracked_run_process():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    engine = MagicMock()
    engine.run_processes = {"job-1": {}}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    runner.running_jobs = {}

    runner.stop_all_runs(fl_ctx)

    runner._stop_run.assert_called_once_with("job-1", fl_ctx)
    assert runner.log_info.call_args_list == [
        call(fl_ctx, "Stop the job run: job-1"),
        call(fl_ctx, "Stop all the running jobs."),
    ]
    assert runner.ask_to_stop is True


def test_mark_run_aborted_logs_info_when_job_not_running():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value.run_processes = {}
    runner.running_jobs = {}

    msg = runner.mark_run_aborted("job-1", fl_ctx)

    assert msg == "Job job-1 is not running."
    runner.log_info.assert_called_once_with(fl_ctx, "Job job-1 is not running. It can not be stopped.")


def test_fail_run_ignores_job_already_finalized():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

    engine = MagicMock()
    engine.lock = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    runner.running_jobs = {}

    msg = runner.fail_run("job-1", ProcessExitCode.EXCEPTION, fl_ctx)

    assert msg == "Job job-1 is not running."
    runner.log_info.assert_called_once_with(fl_ctx, "Job job-1 is not running. It can not be failed.")
    runner._stop_run.assert_not_called()
    assert "job-1" not in engine.exception_run_processes


def test_fail_run_skips_outcome_wait_and_cancels_immediately():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()
    runner._pending_client_outcomes = {"job-1": {"site-1", "site-2"}}
    runner._client_outcome_deadlines = {"job-1": 123.0}

    engine = MagicMock()
    engine.lock = MagicMock()
    engine.run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
        }
    }
    engine.exception_run_processes = {}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    job = MagicMock(job_id="job-1")
    runner.running_jobs = {"job-1": job}

    assert runner.fail_run("job-1", ProcessExitCode.EXCEPTION, fl_ctx) == ""

    assert "job-1" not in runner._pending_client_outcomes
    assert runner._client_outcome_deadlines["job-1"] == 123.0
    runner._stop_run.assert_called_once_with("job-1", fl_ctx)


@pytest.mark.parametrize(
    "failure, report_at, timeout, previous_deadline, finish_at",
    [
        ("server-exit", 7, 900, None, 7),
        ("server-error", None, 900, None, 20),
        ("user-abort", 0, 900, None, 0),
        ("user-abort", 8, 900, None, 8),
        ("launcher-abort", None, 3, None, 3),
        ("server-exit", None, 900, 5, 5),
        ("user-abort", None, 0, None, 0),
    ],
)
def test_failed_jobs_archive_reports_until_complete_or_deadline(
    tmp_path, failure, report_at, timeout, previous_deadline, finish_at
):
    run_dir = tmp_path / "job-1"
    archive = tmp_path / "workspace.zip"
    runner, completion_ctx, job_manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    job_manager.save_workspace.side_effect = lambda jid, folders, ctx: zip_directory_to_file(folders[0], "", archive)
    runner.client_outcome_wait_timeout = timeout
    runner.fire_event = MagicMock()
    runner.log_info = MagicMock()
    clock = ManualClock(now=0)
    runner.abort_client_run = MagicMock(side_effect=lambda *_: clock.advance(2))
    runner._accept_server_resource_report = MagicMock()
    runner.resource_stats.start_job("job-1", ["site-1", "site-2", "never-launched"], run_dir)
    runner.resource_stats.disable_clients("job-1", ["never-launched"])

    def report(site):
        data = json.dumps(_participant_summary(participant_name=site)).encode()
        assert runner.accept_client_resource_report("job-1", site, {"participant_summary": data}) == "accepted"

    report("site-2")
    if report_at == 0:
        report("site-1")
    engine = completion_ctx.get_engine.return_value
    engine.run_processes = {}
    engine.client_manager.clients = {"token": MagicMock()}
    engine.client_manager.clients["token"].name = "site-1"
    failure_process = {RunProcessKey.PARTICIPANTS: engine.client_manager.clients}
    if failure == "server-error":
        failure_process.update({RunProcessKey.PROCESS_FINISHED: True, RunProcessKey.PROCESS_EXE_ERROR: True})
    elif failure == "launcher-abort":
        failure_process[RunProcessKey.PROCESS_RETURN_CODE] = JobReturnCode.ABORTED
    else:
        failure_process[RunProcessKey.PROCESS_RETURN_CODE] = ProcessExitCode.EXCEPTION
    engine.exception_run_processes = {} if failure == "user-abort" else {"job-1": failure_process}
    engine.new_context.return_value = nullcontext(completion_ctx)
    runner.running_jobs = {"job-1": MagicMock(job_id="job-1", run_aborted=failure == "user-abort")}
    if previous_deadline is not None:
        runner._client_outcome_deadlines["job-1"] = previous_deadline

    def poll(seconds):
        assert seconds == 1.0
        if failure != "user-abort":
            runner.abort_client_run.assert_called_once_with("job-1", ["site-1"], completion_ctx)
        if job_manager.set_status.called:
            assert clock.monotonic() == finish_at
            runner.ask_to_stop = True
            return
        assert clock.monotonic() < finish_at
        assert not archive.exists()
        runner.fire_event.assert_not_called()
        clock.advance(seconds)
        if clock.monotonic() == report_at:
            report("site-1")

    with patch(
        "nvflare.private.fed.server.job_runner.time",
        **{"sleep.side_effect": poll, "monotonic.side_effect": clock.monotonic},
    ):
        runner._job_complete_process(engine)

    expected = (
        RunStatus.FINISHED_ABORTED
        if failure in ("user-abort", "launcher-abort")
        else RunStatus.FINISHED_EXECUTION_EXCEPTION
    )
    job_manager.set_status.assert_called_once_with("job-1", expected, completion_ctx)
    job_manager.save_workspace.assert_called_once()
    summary = WorkspaceResourceStatsReader(archive).read_resource_summary()
    sites = {p["participant_name"]: p for p in summary["participants"]}
    assert sites["site-2"]["resource_utilization"] == _participant_summary()["resource_utilization"]
    assert sites["never-launched"]["status"] == "disabled"
    if report_at is None:
        assert sites["site-1"]["status"] == "missing"
    else:
        assert sites["site-1"]["resource_utilization"] == _participant_summary()["resource_utilization"]
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._client_outcome_deadlines


def test_job_complete_process_keeps_client_outcome_barrier_for_clean_unknown_return_code():
    runner = JobRunner(workspace_root="/tmp")
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.UNKNOWN,
            RunProcessKey.PROCESS_FINISHED: True,
            RunProcessKey.PROCESS_EXE_ERROR: False,
        }
    }
    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    runner.running_jobs = {"job-1": MagicMock(job_id="job-1", run_aborted=False)}
    runner._pending_client_outcomes = {"job-1": {"site-1"}}

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_first_pass):
        runner._job_complete_process(engine)

    job_manager.set_status.assert_not_called()
    assert runner._pending_client_outcomes["job-1"] == {"site-1"}


def test_aborted_launcher_without_statistics_finishes_while_another_job_waits(tmp_path):
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()
    runner._save_workspace = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.ABORTED,
        }
    }

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)

    runner.resource_stats.start_job("waiting", ["site-1"], tmp_path / "waiting")
    runner.running_jobs = {
        "waiting": MagicMock(job_id="waiting", run_aborted=True),
        "job-1": MagicMock(job_id="job-1", run_aborted=False),
    }
    runner._pending_client_outcomes = {"job-1": {"site-1"}}

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_first_pass):
        runner._job_complete_process(engine)

    runner._save_workspace.assert_called_once_with(completion_ctx, ANY, "job-1")
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, completion_ctx)
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, completion_ctx),
        call(EventType.JOB_COMPLETED, completion_ctx),
    ]
    engine.remove_exception_process.assert_called_once_with("job-1")
    assert set(runner.running_jobs) == {"waiting"}


@patch("nvflare.private.fed.server.job_runner.ConfigService.get_float_var", return_value=2.0)
def test_job_complete_process_finalizes_server_outcome_after_client_outcome_grace(mock_get_float):
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.logger = MagicMock()
    runner.log_debug = MagicMock()
    runner._save_workspace = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    job_manager = MagicMock()
    engine.get_component.return_value = job_manager
    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)

    job = MagicMock(job_id="job-1", run_aborted=False)
    runner.running_jobs = {"job-1": job}
    runner._pending_client_outcomes = {"job-1": {"site-1"}}

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with patch(
        "nvflare.private.fed.server.job_runner.time",
        **{"sleep.side_effect": _stop_after_second_pass, "monotonic.side_effect": [0.0, 2.0]},
    ):
        runner._job_complete_process(engine)

    mock_get_float.assert_called_once()
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_COMPLETED, completion_ctx)
    assert "site-1" in runner.logger.warning.call_args[0][0]
    assert "job-1" not in runner._client_outcome_deadlines


@pytest.mark.parametrize("failure", ["assembly", "serialization"])
def test_bad_server_handoff_preserves_client_reports_at_job_completion(tmp_path, failure):
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    runner._save_workspace = MagicMock()
    run_dir = tmp_path / "run_job-1"
    runner.resource_stats.start_job("job-1", ["site-1"], run_dir)
    client = _participant_summary()
    assert (
        runner.accept_client_resource_report("job-1", "site-1", {"participant_summary": json.dumps(client).encode()})
        == "accepted"
    )
    runner.bind_server_resource_generation("job-1", "server-launch")
    handoff = {**_participant_summary(participant_name="server"), "launch_generation": "server-launch"}
    path = write_terminal_handoff(run_dir, handoff, launch_generation="server-launch")
    if failure == "assembly":
        del handoff["issues"]
    else:
        handoff["resource_utilization"]["cpu_consumed"]["cpu_seconds"] = float("inf")
    path.write_text(json.dumps(handoff))

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    completion_ctx = MagicMock()
    completion_ctx.get_workspace.return_value.get_run_dir.return_value = str(run_dir)
    engine.new_context.return_value = nullcontext(completion_ctx)
    runner.running_jobs = {"job-1": MagicMock(job_id="job-1", run_aborted=False)}

    with _patch_job_runner_sleep(lambda _: setattr(runner, "ask_to_stop", True)):
        runner._job_complete_process(engine)

    summary = json.loads((run_dir / "resource_stats" / "resource_summary.json").read_text())
    entries = {entry["participant_name"]: entry for entry in summary["participants"]}
    assert entries["site-1"]["resource_utilization"] == _participant_summary()["resource_utilization"]
    assert "status" not in entries["site-1"]
    assert entries["server"]["status"] == "missing"
    assert entries["site-1"]["reported_at"] == client["reported_at"]
    assert not path.exists()
    runner._save_workspace.assert_called_once_with(completion_ctx, ANY, "job-1")
    engine.get_component.return_value.set_status.assert_called_once_with(
        "job-1", RunStatus.FINISHED_COMPLETED, completion_ctx
    )
    assert "job-1" not in runner.running_jobs


def test_job_complete_process_contains_resource_stats_finalization_write_failure():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    runner._save_workspace = MagicMock()
    runner._accept_server_resource_report = MagicMock()
    runner._fire_job_lifecycle_event = MagicMock()
    runner.ask_to_stop = False
    runner.resource_stats.has_job = MagicMock(return_value=True)
    runner.resource_stats.finalize_job = MagicMock(side_effect=OSError("disk full"))
    runner.resource_stats.discard_job_artifacts = MagicMock()

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    parent_cell = engine.get_cell.return_value
    parent_cell.get_fqcn.return_value = "server"
    parent_cell.get_traffic_stats.return_value = {"server.job-1": {"sent": 1, "received": 2}}
    parent_cell.pop_traffic_stats.side_effect = RuntimeError("counter unavailable")
    job_manager = MagicMock()
    engine.get_component.return_value = job_manager
    completion_ctx = MagicMock()
    engine.new_context.return_value = nullcontext(completion_ctx)

    job = MagicMock(job_id="job-1", run_aborted=True)
    job.meta = {}
    runner.running_jobs = {"job-1": job}

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_first_pass) as clock:
        runner._job_complete_process(engine)

    runner.resource_stats.finalize_job.assert_called_once_with("job-1")
    clock.sleep.assert_called_once_with(1.0)
    runner._accept_server_resource_report.assert_called_once_with("job-1", completion_ctx)
    runner.resource_stats.discard_job_artifacts.assert_called_once_with("job-1")
    runner._save_workspace.assert_called_once_with(completion_ctx, ANY, "job-1")
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, completion_ctx)
    runner._fire_job_lifecycle_event.assert_has_calls(
        [
            call(EventType.JOB_ABORTED, "job-1", completion_ctx),
            call(EventType.JOB_COMPLETED, "job-1", completion_ctx),
        ]
    )
    assert "Failed to finalize resource statistics" in runner.log_exception.call_args[0][1]
    parent_cell.pop_traffic_stats.assert_called_once_with("server.job-1")


@pytest.mark.parametrize("aborted", [False, True])
def test_job_completion_retires_parent_peers_after_final_report_archive_and_status(aborted):
    order = []
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner._get_finished_job_status = MagicMock(return_value=RunStatus.FINISHED_COMPLETED)
    runner._accept_server_resource_report = MagicMock(side_effect=lambda *_args: order.append("accept"))
    runner._save_workspace = MagicMock(side_effect=lambda *_args: order.append("archive"))
    runner.resource_stats = MagicMock()
    runner.resource_stats.has_missing_client_reports.return_value = False
    runner.resource_stats.finalize_job.side_effect = lambda *_args: order.append("finalize")
    participants = [{"name": "site-1", "fqcn": "relay-1.site-1"}]
    job = MagicMock(job_id="job-1", run_aborted=aborted)
    job.meta = {JobMetaKey.JOB_CLIENTS: participants}
    runner.running_jobs = {"job-1": job}
    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    job_manager = engine.get_component.return_value
    job_manager.set_status.side_effect = lambda *_args: order.append("status")
    engine.new_context.return_value = nullcontext(MagicMock())

    def retire_before_unregister(cell, job_id, sites):
        assert cell is engine.get_cell.return_value
        assert sites is participants
        assert job_id in runner.running_jobs
        order.append("retire")

    with (
        _patch_job_runner_sleep(lambda _seconds: setattr(runner, "ask_to_stop", True)),
        patch("nvflare.private.fed.server.job_runner.retire_job_traffic", side_effect=retire_before_unregister),
    ):
        runner._job_complete_process(engine)

    assert order == ["accept", "finalize", "archive", "status", "retire"]
    assert "job-1" not in runner.running_jobs


def test_job_complete_process_keeps_processing_jobs_when_save_workspace_fails():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    runner._save_workspace = MagicMock(side_effect=[RuntimeError("storage unavailable"), None])
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    first_ctx = MagicMock()
    second_ctx = MagicMock()
    engine.new_context.side_effect = [nullcontext(first_ctx), nullcontext(second_ctx)]

    first_job = MagicMock()
    first_job.job_id = "job-1"
    first_job.run_aborted = True
    second_job = MagicMock()
    second_job.job_id = "job-2"
    second_job.run_aborted = True
    runner.running_jobs = {"job-1": first_job, "job-2": second_job}

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_first_pass):
        runner._job_complete_process(engine)

    assert runner._save_workspace.call_args_list == [call(first_ctx, ANY, "job-1"), call(second_ctx, ANY, "job-2")]
    runner.log_exception.assert_called_once()
    job_manager.set_status.assert_called_once_with("job-2", RunStatus.FINISHED_ABORTED, second_ctx)
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, second_ctx),
        call(EventType.JOB_COMPLETED, second_ctx),
    ]
    engine.remove_exception_process.assert_called_once_with("job-2")
    assert "job-1" in runner.running_jobs
    assert "job-2" not in runner.running_jobs


def test_job_complete_process_retries_save_without_recomputing_finished_status():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_info = MagicMock()
    runner.log_exception = MagicMock()
    runner.abort_client_run = MagicMock()
    runner._save_workspace = MagicMock(side_effect=[RuntimeError("storage unavailable"), None])
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.ABORTED,
        }
    }

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    first_ctx = MagicMock()
    second_ctx = MagicMock()
    engine.new_context.side_effect = [nullcontext(first_ctx), nullcontext(second_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = False
    runner.running_jobs = {"job-1": job}

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_second_pass):
        runner._job_complete_process(engine)

    assert runner._save_workspace.call_args_list == [call(first_ctx, ANY, "job-1"), call(second_ctx, ANY, "job-1")]
    runner.abort_client_run.assert_called_once_with("job-1", [], first_ctx)
    runner.log_exception.assert_called_once()
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, second_ctx)
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, second_ctx),
        call(EventType.JOB_COMPLETED, second_ctx),
    ]
    engine.remove_exception_process.assert_called_once_with("job-1")
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._finished_job_states


def test_job_complete_process_publishes_terminal_status_after_workspace_save_grace_time():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()
    runner._save_workspace = MagicMock(side_effect=RuntimeError("storage unavailable"))
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.client_manager.clients = {}
    engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: ProcessExitCode.EXCEPTION,
        }
    }

    job_manager = MagicMock()
    engine.get_component.return_value = job_manager

    first_ctx = MagicMock()
    second_ctx = MagicMock()
    engine.new_context.side_effect = [nullcontext(first_ctx), nullcontext(second_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = False
    runner.running_jobs = {"job-1": job}

    sleep_count = 0
    clock = ManualClock(now=0)

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True
        else:
            clock.advance(60)

    clock.sleep = _stop_after_second_pass
    with patch("nvflare.private.fed.server.job_runner.time", clock):
        runner._job_complete_process(engine)

    assert runner._save_workspace.call_args_list == [call(first_ctx, ANY, "job-1"), call(second_ctx, ANY, "job-1")]
    runner.abort_client_run.assert_called_once_with("job-1", [], first_ctx)
    runner.log_exception.assert_called_once()
    runner.log_error.assert_called_once()
    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_EXECUTION_EXCEPTION, second_ctx)
    runner.fire_event.assert_called_once_with(EventType.JOB_COMPLETED, second_ctx)
    engine.remove_exception_process.assert_called_once_with("job-1")
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._finished_job_states


def test_job_complete_process_retries_status_publish_without_resaving_workspace():
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    runner._save_workspace = MagicMock()
    runner.ask_to_stop = False

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {}

    job_manager = MagicMock()
    job_manager.set_status.side_effect = [RuntimeError("storage unavailable"), None]
    engine.get_component.return_value = job_manager

    first_ctx = MagicMock()
    second_ctx = MagicMock()
    engine.new_context.side_effect = [nullcontext(first_ctx), nullcontext(second_ctx)]

    job = MagicMock()
    job.job_id = "job-1"
    job.run_aborted = True
    runner.running_jobs = {"job-1": job}

    sleep_count = 0

    def _stop_after_second_pass(_):
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count == 2:
            runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_second_pass):
        runner._job_complete_process(engine)

    runner._save_workspace.assert_called_once_with(first_ctx, ANY, "job-1")
    assert job_manager.set_status.call_args_list == [
        call("job-1", RunStatus.FINISHED_ABORTED, first_ctx),
        call("job-1", RunStatus.FINISHED_ABORTED, second_ctx),
    ]
    runner.log_exception.assert_called_once()
    assert runner.fire_event.call_args_list == [
        call(EventType.JOB_ABORTED, second_ctx),
        call(EventType.JOB_COMPLETED, second_ctx),
    ]
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._finished_job_states


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_raises_when_required_site_times_out(mock_get_bool, mock_check_replies):
    """A timed-out required site must abort the job even if active_count >= min_sites."""
    mock_check_replies.return_value = ["site-2"]  # site-2 timed out
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}
    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}
    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1  # still satisfied after site-2 drops out
    job.required_sites = ["site-2"]  # but site-2 is required

    with pytest.raises(RuntimeError, match="required client site-2 timed out"):
        runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)


@patch("nvflare.private.fed.server.job_runner.check_client_replies")
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_proceeds_when_non_required_site_times_out(mock_get_bool, mock_check_replies):
    """A timed-out non-required site proceeds normally when min_sites is still satisfied."""
    mock_check_replies.return_value = ["site-2"]  # site-2 timed out but is not required
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}
    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}
    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1
    job.required_sites = ["site-1"]  # site-1 is required, site-2 is not

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]
    runner.log_warning.assert_called_once()


@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_integration_real_reply_check_updates_meta(mock_get_bool):
    """Integration-style check: _start_run + real check_client_replies timeout path."""
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()

    site1 = MagicMock()
    site1.name = "site-1"
    site1.to_dict.return_value = {"name": "site-1"}

    site2 = MagicMock()
    site2.name = "site-2"
    site2.to_dict.return_value = {"name": "site-2"}

    engine.get_job_clients.return_value = {"token-1": site1, "token-2": site2}

    ok_reply = Message(topic="reply", body="ok")
    ok_reply.set_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
    req1 = Message(topic="req", body="")
    req2 = Message(topic="req", body="")
    engine.start_client_job.return_value = [
        ClientReply(client_token="token-site-1", client_name="site-1", req=req1, reply=ok_reply),
        ClientReply(client_token="token-site-2", client_name="site-2", req=req2, reply=None),
    ]

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]
    runner.log_warning.assert_called_once()
    warning_msg = runner.log_warning.call_args[0][1]
    assert "site-2" in warning_msg
    assert "timed out" in warning_msg


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_continues_when_resource_stats_setup_fails(mock_get_bool, mock_check_replies):
    runner, fl_ctx, engine, job, client_sites = _make_runner_inputs()
    runner.resource_stats.start_job = MagicMock(side_effect=OSError("unsafe path"))

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    engine.start_app_on_server.assert_called_once()
    assert "Resource statistics are unavailable" in runner.log_warning.call_args[0][1]


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_registers_resource_participants_without_copying_job_name(mock_get_bool, mock_check_replies):
    runner, fl_ctx, _engine, job, client_sites = _make_runner_inputs()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = "/tmp/run_job-1"

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    runner.resource_stats.start_job.assert_called_once_with("job-1", ["site-1"], "/tmp/run_job-1")


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_keeps_selected_but_not_deployable_client_missing(mock_get_bool, mock_check_replies, tmp_path):
    runner, fl_ctx, engine, job, client_sites = _make_runner_inputs()
    runner.resource_stats = type(runner.resource_stats)()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = str(tmp_path / "run_job-1")

    runner._start_run(
        job_id=job.job_id,
        job=job,
        client_sites=client_sites,
        fl_ctx=fl_ctx,
        expected_client_names=["site-1", "site-2"],
    )
    summary = runner.resource_stats.finalize_job(job.job_id)

    site2 = next(entry for entry in summary["participants"] if entry["participant_name"] == "site-2")
    assert site2["status"] == "missing"
    assert job.meta[JobMetaKey.RESOURCE_PARTICIPANTS] == ["site-1", "site-2"]
    engine.get_component.return_value.update_meta.assert_called_once_with(
        "job-1",
        {JobMetaKey.RESOURCE_PARTICIPANTS.value: ["site-1", "site-2"]},
        fl_ctx,
    )


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_deploy_failed_client_renders_disabled_not_missing(mock_get_bool, mock_check_replies, tmp_path):
    # Mirrors the call sequence run() performs once a site fails to deploy: start
    # the run with that site already excluded from client_sites but still in
    # expected_client_names, then disable it so it is distinguishable from a site
    # that was expected to report and simply never did.
    runner, fl_ctx, engine, job, client_sites = _make_runner_inputs()
    runner.resource_stats = type(runner.resource_stats)()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = str(tmp_path / "run_job-1")
    failed_clients = ["site-2"]

    runner._start_run(
        job_id=job.job_id,
        job=job,
        client_sites=client_sites,
        fl_ctx=fl_ctx,
        expected_client_names=["site-1", "site-2"],
    )
    runner.resource_stats.disable_clients(job.job_id, failed_clients)
    summary = runner.resource_stats.finalize_job(job.job_id)

    site2 = next(entry for entry in summary["participants"] if entry["participant_name"] == "site-2")
    assert site2["status"] == "disabled"


@pytest.mark.parametrize(
    "traffic",
    [None, {"sent_bytes": 0, "received_bytes": 0}, {"sent_bytes": 1024, "received_bytes": 512}],
)
def test_server_handoff_is_bound_and_accepted_before_finalization(tmp_path, traffic):
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.bind_server_resource_generation("job-1", "server-launch")
    run_dir = tmp_path / "run_job-1"
    runner.resource_stats.start_job("job-1", ["site-1"], run_dir)
    workspace = MagicMock()
    workspace.get_run_dir.return_value = str(run_dir)
    fl_ctx = MagicMock()
    fl_ctx.get_workspace.return_value = workspace
    if traffic is not None:
        handoff = _participant_summary()
        handoff["resource_utilization"]["message_traffic"] = traffic
        write_terminal_handoff(run_dir, handoff, launch_generation="server-launch")

    runner._accept_server_resource_report("job-1", fl_ctx)
    summary = runner.resource_stats.finalize_job("job-1")

    server = next(entry for entry in summary["participants"] if entry["participant_name"] == "server")
    assert "status" not in server
    if traffic is None:
        assert server["resource_capacity"] == {"status": "unavailable"}
        assert {"metric": "resource_capacity", "code": "observation_incomplete"} in server["issues"]
        assert server["resource_utilization"]["message_traffic"] == {"status": "unavailable"}
        assert {"metric": "message_traffic", "code": "observation_incomplete"} in server["issues"]
    else:
        assert server["duration_seconds"] == 2
        assert server["resource_utilization"]["message_traffic"] == traffic
        assert server["issues"] == []
    assert not terminal_handoff_path(run_dir, launch_generation="server-launch").exists()
    assert not hasattr(runner, "f3_counters")


def test_restore_running_job_registers_resource_participants_before_server_start(tmp_path):
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.scheduler = MagicMock()
    workspace = MagicMock()
    workspace.get_run_dir.return_value = str(tmp_path / "run_job-1")
    fl_ctx = MagicMock()
    fl_ctx.get_workspace.return_value = workspace
    engine = fl_ctx.get_engine.return_value
    job = MagicMock()
    job.meta = {
        JobMetaKey.JOB_NAME.value: "hello-pt",
        JobMetaKey.RESOURCE_PARTICIPANTS.value: ["site-1", "site-2"],
    }
    engine.get_component.return_value.get_job.return_value = job
    client = MagicMock()
    client.name = "site-1"

    def assert_registered_before_start(*args, **kwargs):
        assert runner.resource_stats.has_job("job-1")
        return ""

    engine.start_app_on_server.side_effect = assert_registered_before_start

    runner.restore_running_job("job-1", {"token-1": client}, None, fl_ctx)

    assert runner.resource_stats.accept_resource_report("job-1", "site-1", {"participant_summary": b"{}"}) == "invalid"
    summary = runner.resource_stats.finalize_job("job-1")
    assert summary["job_id"] == "job-1"
    site2 = next(entry for entry in summary["participants"] if entry["participant_name"] == "site-2")
    assert site2["status"] == "missing"
    assert engine.start_app_on_server.call_args.kwargs["restored_attempt"] is True
    assert engine.start_app_on_server.call_args.kwargs["snapshot"] is None
    runner.scheduler.restore_scheduled_job.assert_called_once_with("job-1")


def _make_restore_inputs(tmp_path):
    runner, fl_ctx, engine, job, _client_sites = _make_runner_inputs()
    runner.scheduler = MagicMock()
    runner.log_error = MagicMock()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = str(tmp_path / "run_job-1")
    engine.get_component.return_value.get_job.return_value = job
    client = MagicMock()
    client.name = "site-1"
    return runner, fl_ctx, engine, job, {"token-1": client}


@pytest.mark.parametrize("raise_on_start", (False, True))
def test_failed_restore_does_not_claim_running_ownership(tmp_path, raise_on_start):
    runner, fl_ctx, engine, _job, clients = _make_restore_inputs(tmp_path)
    if raise_on_start:
        engine.start_app_on_server.side_effect = RuntimeError("launch failed")
    else:
        engine.start_app_on_server.return_value = "launch failed"

    runner.restore_running_job("job-1", clients, None, fl_ctx)

    assert "job-1" not in runner.running_jobs
    runner.scheduler.restore_scheduled_job.assert_not_called()
    runner.log_error.assert_called_once()


@pytest.mark.parametrize("already_running", (False, True))
def test_failed_restore_preserves_existing_running_job(tmp_path, already_running):
    runner, fl_ctx, engine, job, clients = _make_restore_inputs(tmp_path)
    if already_running:
        runner.running_jobs["job-1"] = job
    engine.start_app_on_server.return_value = "launch failed"

    runner.restore_running_job("job-1", clients, None, fl_ctx)

    assert ("job-1" in runner.running_jobs) is already_running
    if already_running:
        assert runner.running_jobs["job-1"] is job
    runner.scheduler.restore_scheduled_job.assert_not_called()
    runner.log_error.assert_called_once()


def test_scheduler_restore_failure_keeps_running_job_owned(tmp_path):
    runner, fl_ctx, _engine, job, clients = _make_restore_inputs(tmp_path)
    runner.scheduler.restore_scheduled_job.side_effect = RuntimeError("scheduler restore failed")

    runner.restore_running_job("job-1", clients, None, fl_ctx)

    assert runner.running_jobs["job-1"] is job
    assert runner._pending_client_outcomes["job-1"] == {"site-1"}
    runner.log_error.assert_called_once()


def test_restore_continues_when_optional_resource_report_setup_fails(tmp_path):
    runner, fl_ctx, _engine, job, clients = _make_restore_inputs(tmp_path)
    runner.resource_stats.start_job.side_effect = RuntimeError("report setup failed")
    runner.resource_stats.forget_job = MagicMock()

    runner.restore_running_job("job-1", clients, None, fl_ctx)

    assert runner.running_jobs["job-1"] is job
    runner.resource_stats.start_job.assert_called_once_with(
        "job-1", ["site-1"], str(tmp_path / "run_job-1"), reset_existing=True
    )
    runner.resource_stats.forget_job.assert_called_once_with("job-1")
    runner.scheduler.restore_scheduled_job.assert_called_once_with("job-1")
    runner.log_warning.assert_called_once()


def test_server_generation_discards_only_matching_failed_launch_and_retires_job(tmp_path):
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.bind_server_resource_generation("job-1", "old-launch")
    runner.discard_server_resource_generation("job-1", "old-launch")
    assert runner._server_resource_generations == {}

    runner.bind_server_resource_generation("job-1", "new-launch")
    runner.discard_server_resource_generation("job-1", "old-launch")
    assert runner._server_resource_generations == {"job-1": "new-launch"}
    runner.scheduler = MagicMock()
    runner.remove_running_job("job-1")
    assert runner._server_resource_generations == {}


@pytest.mark.parametrize("bound_generation", [None, "new-launch"])
def test_server_missing_generation_or_report_never_uses_old_or_unbound_file(tmp_path, bound_generation):
    runner = JobRunner(workspace_root=str(tmp_path))
    run_dir = tmp_path / "run_job-1"
    runner.resource_stats.start_job("job-1", [], run_dir)
    if bound_generation:
        runner.bind_server_resource_generation("job-1", bound_generation)
    # Neither the old generation nor the legacy filename belongs to this execution.
    unavailable = {"status": "unavailable"}
    handoff = {
        "duration_seconds": 10,
        "resource_capacity": unavailable,
        "resource_time": unavailable,
        "resource_utilization": {
            "cpu_consumed": {"cpu_seconds": 99},
            "message_traffic": unavailable,
        },
        "issues": [
            {"metric": metric, "code": "observation_incomplete"}
            for metric in (
                "resource_capacity",
                "resource_time",
                "message_traffic",
            )
        ],
    }
    old_path = write_terminal_handoff(run_dir, handoff, launch_generation="old-launch")
    diagnostic_path = old_path.with_name("terminal_handoff.json")
    diagnostic_path.write_text(json.dumps(handoff))
    fl_ctx = MagicMock()
    fl_ctx.get_workspace.return_value.get_run_dir.return_value = str(run_dir)

    runner.resource_stats.accept_resource_report = MagicMock(return_value="accepted")
    runner._accept_server_resource_report("job-1", fl_ctx)
    server = json.loads(runner.resource_stats.accept_resource_report.call_args.args[2]["participant_summary"])
    assert "duration_seconds" not in server
    assert server["resource_utilization"]["cpu_consumed"] == unavailable
    assert old_path.exists()
    assert diagnostic_path.exists()


def test_job_runner_run_survives_get_jobs_to_schedule_exception(tmp_path):
    from nvflare.apis.storage import StorageException
    from nvflare.private.fed.server.server_state import HotState

    runner = JobRunner(workspace_root=str(tmp_path))
    runner.scheduler = MagicMock()
    runner.scheduler.schedule_job.return_value = (None, {})
    runner.log_error = MagicMock()
    runner.log_debug = MagicMock()

    job_manager = MagicMock()
    call_count = 0

    def side_effect(_fl_ctx):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise StorageException("deleted mid-scan")
        runner.ask_to_stop = True
        return []

    job_manager.get_jobs_to_schedule.side_effect = side_effect

    engine = MagicMock()
    engine.get_component.return_value = job_manager
    engine.server.server_state = HotState(host="localhost", port=8002, ssid="test")
    engine.get_clients.return_value = [MagicMock()]

    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    with (
        _patch_job_runner_sleep(None),
        patch.object(runner, "_job_complete_process"),
    ):
        runner.run(fl_ctx)

    assert call_count == 2
    runner.log_error.assert_called_once()
    runner.scheduler.schedule_job.assert_called_once()


def test_job_runner_run_survives_deploy_failure_status_write_error(tmp_path):
    from nvflare.apis.storage import StorageException
    from nvflare.private.fed.server.server_state import HotState

    runner = JobRunner(workspace_root=str(tmp_path))
    runner.scheduler = MagicMock()
    runner.log_error = MagicMock()
    runner.log_info = MagicMock()
    runner.log_debug = MagicMock()
    runner._deploy_job = MagicMock(side_effect=RuntimeError("deploy boom"))
    runner._cancel_pending_client_resources = MagicMock()
    runner._fire_job_lifecycle_event = MagicMock()

    ready_job = MagicMock()
    ready_job.job_id = "job-1"
    ready_job.meta = {JobMetaKey.STATUS: RunStatus.SUBMITTED}

    job_manager = MagicMock()
    job_manager.get_job.return_value = ready_job
    job_manager.set_status.side_effect = StorageException("read-only filesystem")

    tick = 0

    def get_jobs(_fl_ctx):
        nonlocal tick
        tick += 1
        if tick == 1:
            return [ready_job]
        runner.ask_to_stop = True
        return []

    job_manager.get_jobs_to_schedule.side_effect = get_jobs
    runner.scheduler.schedule_job.side_effect = lambda job_candidates, **_: (
        (job_candidates[0], {"site-1": MagicMock()}) if job_candidates else (None, {})
    )

    engine = MagicMock()
    engine.get_component.return_value = job_manager
    engine.server.server_state = HotState(host="localhost", port=8002, ssid="test")
    engine.get_clients.return_value = [MagicMock()]

    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    with (
        _patch_job_runner_sleep(None),
        patch.object(runner, "_job_complete_process"),
    ):
        runner.run(fl_ctx)

    assert tick == 2
    assert "job-1" not in runner._starting_jobs
    runner._fire_job_lifecycle_event.assert_called_once_with(EventType.JOB_ABORTED, "job-1", fl_ctx)
    assert runner.log_error.call_count == 2


def test_job_runner_run_survives_corrupt_meta_in_check_job_status(tmp_path):
    from nvflare.private.fed.server.server_state import HotState

    runner = JobRunner(workspace_root=str(tmp_path))
    runner.scheduler = MagicMock()
    runner.log_error = MagicMock()
    runner.log_debug = MagicMock()

    ready_job = MagicMock()
    ready_job.job_id = "job-corrupt"

    job_manager = MagicMock()
    job_manager.get_job.side_effect = json.JSONDecodeError("Expecting value", "{bad", 1)

    tick = 0

    def get_jobs(_fl_ctx):
        nonlocal tick
        tick += 1
        if tick == 1:
            return [ready_job]
        runner.ask_to_stop = True
        return []

    job_manager.get_jobs_to_schedule.side_effect = get_jobs
    runner.scheduler.schedule_job.side_effect = lambda job_candidates, **_: (
        (job_candidates[0], {"site-1": MagicMock()}) if job_candidates else (None, {})
    )

    engine = MagicMock()
    engine.get_component.return_value = job_manager
    engine.server.server_state = HotState(host="localhost", port=8002, ssid="test")
    engine.get_clients.return_value = [MagicMock()]

    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    with (
        _patch_job_runner_sleep(None),
        patch.object(runner, "_job_complete_process"),
    ):
        runner.run(fl_ctx)

    assert tick == 2
    runner.log_error.assert_called_once()


@pytest.mark.parametrize("failure_code", [ProcessExitCode.EXCEPTION, ProcessExitCode.INFRASTRUCTURE_ERROR])
def test_accepted_startup_abort_survives_client_teardown_failure(failure_code):
    runner, ctx, engine, job, _ = _make_runner_inputs()
    engine.lock = Lock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    runner._stop_run = MagicMock()
    assert not runner.running_jobs
    assert runner.stop_run("job-1", ctx) == ""
    runner.fail_run("job-1", failure_code, ctx, from_client=True)
    info = engine.exception_run_processes["job-1"]
    assert info[RunProcessKey.PROCESS_RETURN_CODE] == JobReturnCode.ABORTED
    info[RunProcessKey.PROCESS_FINISHED] = True
    runner.running_jobs["job-1"] = job
    assert runner._classify_finished_job_status(info) == RunStatus.FINISHED_ABORTED


@pytest.mark.parametrize("abort_requested", [True, False])
def test_run_cleans_failed_start_before_registration(monkeypatch, abort_requested):
    import nvflare.private.fed.server.job_runner as subject
    from nvflare.private.fed.server.server_state import HotState

    runner, ctx, engine, job, sites = _make_runner_inputs()
    job.run_aborted = False
    job.required_sites = ["site-1"]
    engine.lock = Lock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    engine.server.server_state = HotState.__new__(HotState)
    runner.log_debug = MagicMock()
    runner.log_error = MagicMock()
    runner.scheduler = MagicMock()
    runner.scheduler.schedule_job.return_value = (job, sites)
    runner._deploy_job = MagicMock(return_value=("job-1", []))
    runner._check_job_status = MagicMock(
        side_effect=lambda _mgr, _id, status, _ctx: status == RunStatus.FINISHED_ABORTED
    )
    runner._stop_run = MagicMock()
    ctx.get_prop.return_value = None

    def startup_timeout(*_args):
        assert not runner.running_jobs
        if abort_requested:
            assert runner.stop_run("job-1", ctx) == ""
        runner.ask_to_stop = True
        return [ClientReply("token-1", "site-1", None, None)]

    engine.start_client_job.side_effect = startup_timeout
    monkeypatch.setattr(subject, "threading", SimpleNamespace(Thread=MagicMock(), Lock=Lock))
    monkeypatch.setattr(
        subject,
        "time",
        SimpleNamespace(sleep=MagicMock(side_effect=[None, AssertionError("unexpected scheduler retry")])),
    )
    monkeypatch.setattr(subject.ConfigService, "get_bool_var", lambda **_: True)
    runner.run(ctx)

    assert not runner.running_jobs
    assert not runner._pending_client_outcomes
    assert not engine.exception_run_processes
    assert engine.run_processes["job-1"][RunProcessKey.STARTUP_FAILED]
    engine.get_component.return_value.set_status.assert_any_call(
        "job-1", RunStatus.FINISHED_ABORTED if abort_requested else RunStatus.FAILED_TO_RUN, ctx
    )
    runner.fail_run("job-1", ProcessExitCode.EXCEPTION, ctx, from_client=True)
    assert not engine.exception_run_processes


@pytest.mark.parametrize("client_code", [ProcessExitCode.EXCEPTION, ProcessExitCode.UNSAFE_COMPONENT])
def test_existing_wait_archives_late_client_statistics_without_changing_sj_verdict(monkeypatch, tmp_path, client_code):
    from nvflare.private.fed.server import job_runner as runner_module

    run_dir, archive = tmp_path / "job-1", tmp_path / "workspace.zip"
    runner, ctx, manager = _make_workspace_save_inputs(*([str(run_dir)] * 4))
    manager.save_workspace.side_effect = lambda jid, folders, ctx: zip_directory_to_file(folders[0], "", archive)
    runner.client_outcome_wait_timeout = 900
    runner._fire_job_lifecycle_event = MagicMock()
    runner._accept_server_resource_report = MagicMock()
    runner._stop_run = MagicMock()
    runner.resource_stats.start_job("job-1", ["site-1"], run_dir)
    runner.running_jobs = {"job-1": SimpleNamespace(job_id="job-1", run_aborted=False, meta={})}
    runner._pending_client_outcomes = {"job-1": {"site-1"}}
    engine = ctx.get_engine.return_value
    engine.lock, engine.run_processes, engine.exception_run_processes = Lock(), {}, {}
    engine.job_runner = runner
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    server = object.__new__(FederatedServer)
    server.engine, server.logger, server.client_manager = engine, MagicMock(), MagicMock()
    server.client_manager.is_from_authorized_client.return_value = True
    server.client_manager.clients = {"token": SimpleNamespace(name="site-1")}
    clock, polls = ManualClock(now=0), []
    monkeypatch.setattr(runner_module, "time", clock)

    def poll(_):
        polls.append(clock.monotonic())
        assert len(polls) <= 2, "outcome wait did not resolve after the client report"
        if len(polls) == 1:
            assert not archive.exists()
            assert runner._client_outcome_deadlines["job-1"] == 900
            clock.advance(120)
            reply = server.process_job_outcome(
                new_cell_message(
                    {MessageHeaderKey.ORIGIN: "site-1", CellMessageHeaderKeys.TOKEN: "token"},
                    {
                        JobOutcomeMsgKey.JOB_ID: "job-1",
                        JobOutcomeMsgKey.CODE: client_code,
                        JobOutcomeMsgKey.RESOURCE_REPORT: {
                            "participant_summary": json.dumps(_participant_summary()).encode()
                        },
                    },
                )
            )
            assert reply.payload[JobOutcomeMsgKey.RESOURCE_REPORT_STATUS] == "accepted"
            assert not engine.exception_run_processes
        else:
            runner.ask_to_stop = True

    clock.sleep = poll
    runner._job_complete_process(engine)
    assert polls == [0, 120]
    runner._stop_run.assert_not_called()
    manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_COMPLETED, ctx)
    assert not runner.running_jobs and not runner._client_outcome_deadlines
    summary = WorkspaceResourceStatsReader(archive).read_resource_summary()
    site = next(p for p in summary["participants"] if p["participant_name"] == "site-1")
    assert site["resource_utilization"] == _participant_summary()["resource_utilization"]


def test_admin_abort_still_takes_effect_during_existing_outcome_wait(monkeypatch):
    from nvflare.private.fed.server import job_runner as runner_module

    runner = JobRunner("/tmp")
    runner._stop_run = MagicMock()
    runner._save_workspace = MagicMock()
    runner._fire_job_lifecycle_event = MagicMock()
    job = SimpleNamespace(job_id="job-1", run_aborted=False, meta={})
    runner.running_jobs["job-1"] = job
    runner._pending_client_outcomes["job-1"] = {"site-1"}
    engine = SimpleNamespace(lock=Lock(), run_processes={}, exception_run_processes={})
    manager = MagicMock()
    engine.get_component = lambda _: manager
    engine.get_cell = lambda: None
    engine.remove_exception_process = MagicMock()
    ctx = FLContextManager(engine=engine).new_context()
    engine.new_context = lambda: nullcontext(ctx)
    clock = ManualClock(now=0)
    monkeypatch.setattr(runner_module, "time", clock)
    polls = []

    def poll(_):
        polls.append(clock.monotonic())
        assert len(polls) <= 2, "accepted abort did not bypass the outcome wait"
        if len(polls) == 1:
            manager.set_status.assert_not_called()
            assert "job-1" not in runner._finished_job_states
            assert runner.stop_run("job-1", ctx) == ""
            assert job.run_aborted
            assert runner._client_outcome_deadlines["job-1"] == 900
        else:
            runner.ask_to_stop = True

    clock.sleep = poll
    runner._job_complete_process(engine)
    runner._stop_run.assert_called_once_with("job-1", ctx)
    manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_ABORTED, ctx)
    assert not runner._client_outcome_deadlines


def test_failed_client_cancellation_does_not_skip_sj_cancellation():
    runner, ctx, engine, _, _ = _make_runner_inputs()
    runner.abort_client_run = MagicMock(side_effect=OSError("transport unavailable"))
    engine.client_manager.clients = {"token": SimpleNamespace(name="site-1")}
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: engine.client_manager.clients}}
    engine.abort_app_on_server.return_value = ""
    with pytest.raises(OSError, match="transport unavailable"):
        runner._stop_run("job-1", ctx)
    engine.abort_app_on_server.assert_called_once_with("job-1")


def test_client_cleanup_exception_does_not_stop_completion_of_other_jobs():
    runner, ctx, engine, job, _ = _make_runner_inputs()
    runner.log_debug = MagicMock()
    job.run_aborted = False
    engine.lock = Lock()
    engine.run_processes = {}
    engine.exception_run_processes = {"job-1": {RunProcessKey.PROCESS_RETURN_CODE: ProcessExitCode.EXCEPTION}}
    runner.running_jobs = {
        "job-1": job,
        "job-2": SimpleNamespace(job_id="job-2", run_aborted=False, meta={}),
    }
    runner._abort_clients_after_server_failure = MagicMock(side_effect=OSError("transport unavailable"))
    runner._save_workspace = MagicMock()
    runner.log_exception = MagicMock()
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    with _patch_job_runner_sleep(lambda _: runner.stop()):
        runner._job_complete_process(engine)
    assert engine.get_component.return_value.set_status.call_args_list == [
        call("job-1", RunStatus.FINISHED_EXECUTION_EXCEPTION, ctx),
        call("job-2", RunStatus.FINISHED_COMPLETED, ctx),
    ]
    assert not runner.running_jobs
    runner.log_exception.assert_called_once()
