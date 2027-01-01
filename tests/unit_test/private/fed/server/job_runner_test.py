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
from argparse import Namespace
from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call, patch
from zipfile import ZipFile

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    ConfigVarName,
    FLContextKey,
    RunProcessKey,
    SiteType,
    SystemConfigs,
    WorkspaceConstants,
)
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.apis.storage import StorageException, StorageSpec
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.apis.workspace import Workspace
from nvflare.app_common.job_schedulers.job_scheduler import DefaultJobScheduler
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.utils.archive_source import ArchivePlatformUnsupported
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.zip_utils import get_all_file_paths
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.defs import CellMessageHeaderKeys, JobOutcomeMsgKey, new_cell_message
from nvflare.private.fed.resource_stats.handoff import write_terminal_handoff
from nvflare.private.fed.server import job_runner as subject
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.job_runner import JobRunner, _FinishedJobState
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.server_state import HotState
from nvflare.private.fed.server.training_cmds import TrainingCommandModule
from nvflare.private.fed.utils.job_cert_utils import write_job_cert
from tests.timing_utils import ManualClock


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
        engine.run_processes["job-1"][RunProcessKey.PARTICIPANTS] = {"token-1": client}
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


def test_fail_run_cancels_immediately():
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()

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

    runner._stop_run.assert_called_once_with("job-1", fl_ctx)


def test_aborted_launcher_and_admin_aborted_job_both_finish():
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

    runner.running_jobs = {
        "waiting": MagicMock(job_id="waiting", run_aborted=True),
        "job-1": MagicMock(job_id="job-1", run_aborted=False),
    }

    def _stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_job_runner_sleep(_stop_after_first_pass):
        runner._job_complete_process(engine)

    runner._save_workspace.assert_has_calls([call(completion_ctx, ANY, "waiting"), call(completion_ctx, ANY, "job-1")])
    job_manager.set_status.assert_has_calls(
        [
            call("waiting", RunStatus.FINISHED_ABORTED, completion_ctx),
            call("job-1", RunStatus.FINISHED_ABORTED, completion_ctx),
        ]
    )
    assert not runner.running_jobs


@pytest.mark.parametrize(
    "server_process",
    [
        None,
        {
            RunProcessKey.PARTICIPANTS: {},
            RunProcessKey.PROCESS_RETURN_CODE: JobReturnCode.UNKNOWN,
            RunProcessKey.PROCESS_FINISHED: True,
            RunProcessKey.PROCESS_EXE_ERROR: False,
        },
    ],
    ids=["clean-exit", "explicit-success-unknown-launcher-code"],
)
def test_success_without_cleanup_timestamp_finishes_on_first_poll(server_process):
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_info = MagicMock()
    runner.log_debug = MagicMock()
    runner._save_workspace = MagicMock()
    runner.abort_client_run = MagicMock()

    engine = MagicMock()
    engine.run_processes = {}
    engine.exception_run_processes = {} if server_process is None else {"job-1": server_process}
    engine.job_completion_times = {}  # No invented grace for unknown observation times.
    engine.new_context.side_effect = lambda: nullcontext(completion_ctx)
    job_manager = engine.get_component.return_value
    completion_ctx = MagicMock()
    runner.running_jobs = {"job-1": MagicMock(job_id="job-1", run_aborted=False)}

    runner._pending_client_outcomes["job-1"] = {"site-1"}

    def stop_after_first_pass(_):
        runner.ask_to_stop = True

    with _patch_job_runner_sleep(stop_after_first_pass):
        runner._job_complete_process(engine)

    job_manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_COMPLETED, completion_ctx)
    runner._save_workspace.assert_called_once_with(completion_ctx, ANY, "job-1")
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._pending_client_outcomes


@pytest.mark.parametrize("aborted", [False, True])
def test_job_completion_retires_parent_peers_after_archive_and_status(aborted):
    order = []
    runner = JobRunner(workspace_root="/tmp")
    runner.fire_event = MagicMock()
    runner.log_debug = MagicMock()
    runner._get_finished_job_status = MagicMock(return_value=RunStatus.FINISHED_COMPLETED)
    runner._save_workspace = MagicMock(side_effect=lambda *_args: order.append("archive"))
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

    assert order == ["archive", "status", "retire"]
    assert "job-1" not in runner.running_jobs
    assert "job-1" not in runner._pending_client_outcomes


@pytest.mark.parametrize("queued", [True, False])
def test_job_completion_captures_server_handoff_after_abort_settles(tmp_path, queued):
    job_id, generation, launch_id = "job-1", "epoch", "current"
    observations = {
        "resource_capacity": {},
        "resource_time": {},
        "resource_utilization": {"cpu_consumed": {"cpu_seconds": 2.5}},
        "issues": [],
    }
    previous = write_terminal_handoff(tmp_path, observations, launch_generation="previous")
    handoff = write_terminal_handoff(tmp_path, observations, launch_generation=launch_id)
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.bind_server_resource_launch(job_id, generation, "previous")
    runner.bind_server_resource_launch(job_id, generation, launch_id)
    runner.running_jobs[job_id] = SimpleNamespace(job_id=job_id, run_aborted=True, meta={})
    runner._fire_job_lifecycle_event = MagicMock()

    engine = MagicMock()
    engine.lock = Lock()
    handle = MagicMock()
    engine.run_processes = {job_id: {RunProcessKey.JOB_HANDLE: handle, RunProcessKey.PROCESS_FINISHED: True}}
    engine.job_completion_times = {}
    completion_ctx = FLContextManager(engine=engine).new_context()
    engine.get_workspace.return_value.get_run_dir.return_value = str(tmp_path)
    engine.new_context.return_value = nullcontext(completion_ctx)
    engine.queue_server_resource_report.return_value = queued
    manager = engine.get_component.return_value

    def assert_captured_before_archive(*_):
        assert not handoff.exists()
        assert previous.exists()
        jid, epoch, encoded = engine.queue_server_resource_report.call_args.args
        report = json.loads(encoded)
        assert (jid, epoch, report["participant_name"]) == (job_id, generation, SiteType.SERVER)
        assert report["resource_utilization"]["cpu_consumed"]["cpu_seconds"] == 2.5
        manager.set_status.assert_not_called()

    runner._save_workspace = MagicMock(side_effect=assert_captured_before_archive)
    with patch("nvflare.private.fed.server.server_engine.time", SimpleNamespace(time=lambda: 0)):
        ServerEngine._remove_run_processes(engine, job_id, handle, max_wait=0)
    handle.terminate.assert_called_once()
    assert job_id in engine.run_processes
    with _patch_job_runner_sleep(lambda _: runner.stop()):
        runner._job_complete_process(engine)
    engine.queue_server_resource_report.assert_not_called()
    runner._save_workspace.assert_not_called()
    manager.set_status.assert_not_called()
    assert handoff.exists()

    with (
        patch("nvflare.private.fed.server.server_engine.glob.glob", return_value=[]),
        patch("nvflare.private.fed.server.server_engine.get_return_code", return_value=0),
    ):
        ServerEngine.wait_for_complete(engine, str(tmp_path), job_id, handle)
    assert not engine.run_processes
    runner.ask_to_stop = False
    with _patch_job_runner_sleep(lambda _: runner.stop()):
        runner._job_complete_process(engine)

    engine.queue_server_resource_report.assert_called_once()
    runner._save_workspace.assert_called_once()
    manager.set_status.assert_called_once_with(job_id, RunStatus.FINISHED_ABORTED, completion_ctx)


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
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: engine.get_job_clients.return_value}}

    client_sites = {"site-1": MagicMock(), "site-2": MagicMock()}
    job.min_sites = 1
    job.required_sites = ["site-1"]  # site-1 is required, site-2 is not

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    assert job.meta[JobMetaKey.JOB_CLIENTS] == [{"name": "site-1"}]
    assert runner._pending_client_outcomes["job-1"] == {"site-1"}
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
    engine.get_component.return_value.start_resource_run.side_effect = OSError("store unavailable")

    runner._start_run(job_id=job.job_id, job=job, client_sites=client_sites, fl_ctx=fl_ctx)

    engine.start_app_on_server.assert_called_once()
    assert "Resource statistics are unavailable" in runner.log_warning.call_args[0][1]


@patch("nvflare.private.fed.server.job_runner.check_client_replies", return_value=[])
@patch("nvflare.private.fed.server.job_runner.ConfigService.get_bool_var", return_value=True)
def test_start_run_persists_trusted_resource_roster_before_dispatch(mock_get_bool, mock_check_replies):
    runner, fl_ctx, engine, job, client_sites = _make_runner_inputs()
    manager = engine.get_component.return_value
    job.meta[JobMetaKey.RESOURCE_GENERATION] = "submitted-value"

    def verify_before_client_start(*_args):
        generation = job.meta[JobMetaKey.RESOURCE_GENERATION]
        assert generation != "submitted-value"
        manager.start_resource_run.assert_called_once_with(
            "job-1", generation, ["site-1", "site-2"], fl_ctx, disabled_names={"site-2"}
        )
        return []

    engine.start_client_job.side_effect = verify_before_client_start
    runner._start_run("job-1", job, client_sites, fl_ctx, expected_client_names=["site-1", "site-2"])


def test_restore_running_job_does_not_resume_statistics(tmp_path):
    runner, fl_ctx, engine, job, clients = _make_restore_inputs(tmp_path)
    manager = engine.get_component.return_value
    job.meta[JobMetaKey.RESOURCE_GENERATION] = "persisted-generation"

    def verify_before_server_start(*args, **kwargs):
        assert JobMetaKey.RESOURCE_GENERATION not in job.meta
        return ""

    engine.start_app_on_server.side_effect = verify_before_server_start
    runner.restore_running_job("job-1", clients, None, fl_ctx)

    manager.start_resource_run.assert_not_called()
    assert engine.start_app_on_server.call_args.kwargs["restored_attempt"] is True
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
    runner, ctx, engine, job, sites = _make_runner_inputs()
    job.run_aborted = False
    job.required_sites = ["site-1"]
    engine.lock = Lock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    engine.server.server_state = HotState.__new__(HotState)
    runner.log_debug = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    runner.scheduler = MagicMock()
    runner.scheduler.schedule_job.return_value = (job, sites)
    runner._deploy_job = MagicMock(return_value=("job-1", []))
    runner._load_job_status = MagicMock(return_value=RunStatus.SUBMITTED)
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


@pytest.mark.parametrize("source", ["absent", "application", "var_dict", "cmd_args", "environment"])
def test_client_cleanup_timeout_honors_existing_config_sources(monkeypatch, tmp_path, source):
    for name, value in (
        ("_sections", {}),
        ("_config_path", []),
        ("_cmd_args", None),
        ("_var_dict", None),
        ("_var_values", {}),
    ):
        monkeypatch.setattr(ConfigService, name, value)
    monkeypatch.delenv("NVFLARE_CLIENT_OUTCOME_WAIT_TIMEOUT", raising=False)
    key = ConfigVarName.CLIENT_OUTCOME_WAIT_TIMEOUT
    for filename in ("startup.json", "resources.json"):
        (tmp_path / filename).write_text("{}")
    ConfigService.initialize(
        section_files={SystemConfigs.STARTUP_CONF: "startup.json", SystemConfigs.RESOURCES_CONF: "resources.json"},
        config_path=[str(tmp_path)],
        parsed_args=Namespace(**({key: "120"} if source == "cmd_args" else {})),
        var_dict={key: "120"} if source == "var_dict" else {},
    )
    if source == "application":
        ConfigService.add_section(SystemConfigs.APPLICATION_CONF, {key: 120})
    else:
        assert ConfigService.get_section(SystemConfigs.APPLICATION_CONF) is None
    if source == "environment":
        monkeypatch.setenv("NVFLARE_CLIENT_OUTCOME_WAIT_TIMEOUT", "120")

    runner = JobRunner(str(tmp_path))
    monkeypatch.setattr(subject, "time", ManualClock(now=10))
    engine = SimpleNamespace(job_completion_times={"job-1": 10})
    runner._record_client_cleanup(engine, "job-1", RunStatus.FINISHED_COMPLETED)
    assert runner._client_cleanup_deadlines["job-1"] == (70.0 if source == "absent" else 130.0)


def test_client_outcome_tracking_api():
    runner = JobRunner(workspace_root="/tmp")
    runner._pending_client_outcomes = {"job-1": {"site-1", "site-2"}, "job-2": set()}

    assert runner.get_client_outcome_jobs() == {"job-1", "job-2"}
    assert runner.get_client_outcome_jobs("site-1") == {"job-1"}
    assert runner.is_client_outcome_pending("job-1", "site-1")
    runner.resolve_client_outcome("job-1", "site-1")
    assert not runner.is_client_outcome_pending("job-1", "site-1")


def test_job_runner_run_survives_get_jobs_to_schedule_exception(tmp_path):
    runner = JobRunner(workspace_root=str(tmp_path))
    runner.scheduler = MagicMock()
    runner.scheduler.schedule_job.return_value = (None, {})
    runner.log_exception = MagicMock()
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
        _patch_job_runner_sleep([None, None, AssertionError("scheduler failed to stop after recovery")]),
        patch.object(runner, "_job_complete_process"),
    ):
        runner.run(fl_ctx)

    assert call_count == 2
    runner.log_exception.assert_called_once()
    runner.scheduler.schedule_job.assert_called_once()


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


@pytest.mark.parametrize("fault", ["status_read", "failure_write"])
def test_scheduler_loop_survives_startup_storage_fault(monkeypatch, fault):
    runner, ctx, engine, job, sites = _make_runner_inputs()
    job.meta[JobMetaKey.STATUS] = RunStatus.SUBMITTED
    engine.server.server_state = HotState.__new__(HotState)
    manager = engine.get_component.return_value
    manager.get_job.return_value = job
    if fault == "status_read":
        manager.get_job.side_effect = json.JSONDecodeError("corrupt", "{", 0)
    else:
        manager.set_status.side_effect = StorageException("read-only store")
    runner.scheduler = MagicMock()
    runner.scheduler.schedule_job.side_effect = [(job, sites), (None, {})]
    runner.log_exception = MagicMock()
    runner.log_debug = MagicMock()
    runner._deploy_job = MagicMock(side_effect=RuntimeError("deployment failed"))
    runner._fire_job_lifecycle_event = MagicMock()
    ctx.get_prop.return_value = None
    scans = []

    def scan(_ctx):
        scans.append(True)
        if len(scans) == 2:
            runner.stop()
            return []
        return [job]

    manager.get_jobs_to_schedule.side_effect = scan
    monkeypatch.setattr(subject, "threading", SimpleNamespace(Thread=MagicMock(), Lock=Lock))
    monkeypatch.setattr(
        subject,
        "time",
        SimpleNamespace(
            sleep=MagicMock(side_effect=[None, None, AssertionError("scheduler failed to stop after second pass")])
        ),
    )

    runner.run(ctx)

    assert len(scans) == 2
    engine.cancel_client_resources.assert_called_once()
    assert not runner._starting_jobs
    if fault == "status_read":
        runner._deploy_job.assert_not_called()
        runner._fire_job_lifecycle_event.assert_not_called()
        assert not runner._pending_failed_jobs
        manager.set_status.assert_not_called()
        runner.log_exception.assert_called_once()
    else:
        runner._deploy_job.assert_called_once()
        runner._fire_job_lifecycle_event.assert_called_once_with(EventType.JOB_ABORTED, job.job_id, ctx)
        assert job.job_id in runner._pending_failed_jobs
        assert runner.log_exception.call_count == 2


def test_full_pass_guard_keeps_traceback_and_continues(monkeypatch, tmp_path):
    runner = JobRunner(str(tmp_path))
    ctx = MagicMock()
    runner.log_exception = MagicMock()
    fault = RuntimeError("unexpected scheduling failure")
    passes = []

    def run_pass(*_):
        passes.append(True)
        if len(passes) == 1:
            raise fault
        runner.stop()

    runner._run_scheduling_pass = run_pass
    monkeypatch.setattr(subject, "threading", SimpleNamespace(Thread=MagicMock(), Lock=Lock))
    monkeypatch.setattr(
        subject,
        "time",
        SimpleNamespace(sleep=MagicMock(side_effect=[None, None, AssertionError("scheduler failed to stop")])),
    )
    runner.run(ctx)
    assert len(passes) == 2
    runner.log_exception.assert_called_once_with(ctx, "Error in job scheduling pass")


@pytest.fixture
def storage_fault_scheduler(tmp_path, monkeypatch):
    """Real metadata and admission policy; deployment and transport remain controlled."""
    from nvflare.apis.job_def import new_job_id
    from nvflare.apis.job_scheduler_spec import DispatchInfo

    store = FilesystemStorage(root_dir=str(tmp_path), uri_root="/")
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    manager.uri_root = "jobs"
    monkeypatch.setattr(manager, "_get_job_store", lambda ctx: store)
    bad = new_job_id()
    meta = {JobMetaKey.JOB_ID.value: bad, JobMetaKey.STATUS.value: RunStatus.SUBMITTED.value}
    store.create_object(f"jobs/{bad}", b"data", meta)
    runner = JobRunner(str(tmp_path))
    runner.log_info = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_exception = MagicMock()
    runner._stop_run = MagicMock()
    engine = MagicMock()
    engine.lock = Lock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.job_completion_times = {}
    engine.server.server_state = HotState.__new__(HotState)
    engine.get_clients.return_value = [MagicMock()]
    ctx = FLContextManager(
        engine=engine, identity_name="server", job_id="", public_stickers={}, private_stickers={}
    ).new_context()
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    scheduler = DefaultJobScheduler()
    runner.scheduler = scheduler
    runner.fire_event = lambda event, context: scheduler.handle_event(event, context)
    runner._fire_job_lifecycle_event = MagicMock(wraps=runner._fire_job_lifecycle_event)
    sites = {"site-1": DispatchInfo("app", {}, "reservation")}
    scheduler._try_job = MagicMock(return_value=(0, sites, "scheduled"))
    flags = {"denied": True, "phase": "deploy"}
    update_meta = store.update_meta

    def write(uri, meta, replace=False):
        if flags["denied"] and uri.endswith(bad):
            if (
                flags["phase"] == "deploy"
                or flags["phase"] == "detail"
                and JobMetaKey.JOB_DEPLOY_DETAIL.value in meta
                or flags["phase"] == "running"
                and meta.get(JobMetaKey.STATUS.value) in (RunStatus.RUNNING.value, RunStatus.FAILED_TO_RUN.value)
            ):
                raise StorageException("read-only job directory")
        return update_meta(uri, meta, replace)

    monkeypatch.setattr(store, "update_meta", write)

    def deploy(job, sites, context):
        if job.job_id == bad:
            context.set_prop(FLContextKey.JOB_DEPLOY_DETAIL, {"site-1": "deployment detail"}, sticky=False)
            if flags["phase"] != "running":
                raise RuntimeError("deployment failed")
        return job.job_id, []

    runner._deploy_job = MagicMock(side_effect=deploy)
    runner._start_run = MagicMock(
        side_effect=lambda **kwargs: runner._fire_job_lifecycle_event(
            EventType.JOB_STARTED, kwargs["job_id"], kwargs["fl_ctx"]
        )
    )
    return runner, manager, store, engine, ctx, scheduler, bad, flags


def test_malformed_stored_job_id_does_not_block_healthy_job(storage_fault_scheduler):
    runner, manager, store, engine, ctx, scheduler, bad, flags = storage_fault_scheduler
    flags["denied"] = False
    store.update_meta(f"jobs/{bad}", {JobMetaKey.JOB_ID.value: []}, replace=False)
    store.create_object(
        "jobs/healthy",
        b"data",
        {JobMetaKey.JOB_ID.value: "healthy", JobMetaKey.STATUS.value: RunStatus.SUBMITTED.value},
    )

    for _ in range(3):
        runner._run_scheduling_pass(engine, manager, ctx)

    assert scheduler.scheduled_jobs == ["healthy"]
    assert manager.get_job("healthy", ctx).meta[JobMetaKey.STATUS] == RunStatus.RUNNING
    runner._deploy_job.assert_called_once()


@pytest.mark.parametrize("phase", ["deploy", "running", "detail"])
def test_failed_write_retries_persistence_not_deployment_and_allows_healthy_job(storage_fault_scheduler, phase):
    from nvflare.apis.job_def import new_job_id

    runner, manager, store, engine, ctx, scheduler, bad, flags = storage_fault_scheduler
    flags["phase"] = phase
    for _ in range(3):
        runner._run_scheduling_pass(engine, manager, ctx)
    runner._deploy_job.assert_called_once()
    assert bad in runner._pending_failed_jobs
    assert not runner._starting_jobs
    assert not scheduler.scheduled_jobs
    if phase != "detail":
        assert manager.get_job(bad, ctx).meta[JobMetaKey.STATUS] in (RunStatus.SUBMITTED, RunStatus.DISPATCHED)
    assert runner.log_exception.call_count == 2  # no repeated error flood on later passes

    good = new_job_id()
    store.create_object(
        f"jobs/{good}",
        b"data",
        {
            JobMetaKey.JOB_ID.value: good,
            JobMetaKey.STATUS.value: RunStatus.SUBMITTED.value,
        },
    )
    runner._run_scheduling_pass(engine, manager, ctx)
    assert runner._deploy_job.call_count == 2
    assert manager.get_job(good, ctx).meta[JobMetaKey.STATUS] == RunStatus.RUNNING
    assert scheduler.scheduled_jobs == [good]
    assert bad not in runner.running_jobs

    flags["denied"] = False
    engine.get_clients.return_value = []  # persistence recovery does not require clients
    runner._run_scheduling_pass(engine, manager, ctx)
    assert not runner._pending_failed_jobs
    saved = manager.get_job(bad, ctx).meta
    assert saved[JobMetaKey.STATUS] == RunStatus.FAILED_TO_RUN
    assert saved[JobMetaKey.JOB_DEPLOY_DETAIL] == {"site-1": "deployment detail"}
    assert runner._deploy_job.call_count == 2
    assert scheduler.scheduled_jobs == [good]
    assert runner._fire_job_lifecycle_event.call_args_list.count(call(EventType.JOB_ABORTED, bad, ctx)) == 1


@pytest.mark.parametrize("recovery", ["deleted", "aborted"])
def test_failed_write_recovery_preserves_deletion_and_operator_abort(storage_fault_scheduler, recovery):
    runner, manager, store, engine, ctx, _, bad, flags = storage_fault_scheduler
    runner._run_scheduling_pass(engine, manager, ctx)
    assert bad in runner._pending_failed_jobs
    flags["denied"] = False
    if recovery == "deleted":
        store.delete_object(f"jobs/{bad}")
    else:
        manager.set_status(bad, RunStatus.FINISHED_ABORTED, ctx)
    runner._run_scheduling_pass(engine, manager, ctx)
    assert not runner._pending_failed_jobs
    runner._deploy_job.assert_called_once()
    if recovery == "deleted":
        assert manager.job_exists(bad, ctx) is False
    else:
        assert manager.get_job(bad, ctx).meta[JobMetaKey.STATUS] == RunStatus.FINISHED_ABORTED


def test_unreadable_present_job_is_not_mistaken_for_deleted_job(tmp_path):
    runner = JobRunner(str(tmp_path))
    manager = MagicMock()
    manager.get_job.return_value = None
    manager.job_exists.return_value = True
    runner._pending_failed_jobs["job-1"] = (RunStatus.FAILED_TO_RUN, None)
    runner._retry_failed_job_updates(manager, MagicMock())
    assert "job-1" in runner._pending_failed_jobs
    manager.set_status.assert_not_called()


@pytest.mark.parametrize("corrupt_meta", ["{not json", '{"job_id": "another-job", "status": "SUBMITTED"}'])
def test_real_storage_corruption_after_admission_releases_reservation(tmp_path, storage_fault_scheduler, corrupt_meta):
    runner, manager, store, engine, ctx, scheduler, bad, flags = storage_fault_scheduler
    meta_file = tmp_path / "jobs" / bad / "meta"
    original_meta = meta_file.read_bytes()
    admit = scheduler._try_job.return_value

    def corrupt_after_scan(job, context):
        meta_file.write_text(corrupt_meta)
        return admit

    scheduler._try_job.side_effect = corrupt_after_scan
    runner._run_scheduling_pass(engine, manager, ctx)
    engine.cancel_client_resources.assert_called_once()
    runner._deploy_job.assert_not_called()
    assert not runner._pending_failed_jobs
    assert not runner._starting_jobs
    runner._fire_job_lifecycle_event.assert_not_called()

    flags["denied"] = False
    meta_file.write_bytes(original_meta)
    assert manager.get_job(bad, ctx).meta[JobMetaKey.STATUS] == RunStatus.SUBMITTED
    scheduler._try_job.side_effect = None
    runner._deploy_job.side_effect = None
    runner._deploy_job.return_value = (bad, [])
    runner._run_scheduling_pass(engine, manager, ctx)
    assert not runner._pending_failed_jobs
    assert manager.get_job(bad, ctx).meta[JobMetaKey.STATUS] == RunStatus.RUNNING
    runner._deploy_job.assert_called_once()


@pytest.mark.parametrize("supports_presence", [True, False])
def test_post_deployment_read_failure_does_not_repeat_deployment(
    storage_fault_scheduler, monkeypatch, supports_presence
):
    runner, manager, store, engine, ctx, _, bad, flags = storage_fault_scheduler
    if not supports_presence:
        monkeypatch.setattr(store, "object_exists", StorageSpec.object_exists.__get__(store))
    flags["denied"] = False
    flags["read_denied"] = False
    get_meta = store.get_meta

    def read(uri):
        if flags["read_denied"] and uri.endswith(bad):
            raise StorageException("temporary read failure")
        return get_meta(uri)

    monkeypatch.setattr(store, "get_meta", read)

    def deploy(job, sites, context):
        flags["read_denied"] = True
        return job.job_id, []

    runner._deploy_job.side_effect = deploy
    runner._run_scheduling_pass(engine, manager, ctx)
    assert bad in runner._pending_failed_jobs
    runner._deploy_job.assert_called_once()
    runner._start_run.assert_not_called()
    engine.cancel_client_resources.assert_called_once()
    assert not runner._starting_jobs

    flags["read_denied"] = False
    runner._deploy_job.side_effect = None
    runner._deploy_job.return_value = (bad, [])
    runner._run_scheduling_pass(engine, manager, ctx)
    assert not runner._pending_failed_jobs
    assert manager.get_job(bad, ctx).meta[JobMetaKey.STATUS] == RunStatus.FAILED_TO_RUN
    runner._deploy_job.assert_called_once()
    runner._start_run.assert_not_called()


@pytest.mark.parametrize("fault", ["empty", "wrong_id", "missing_status", "unknown_status"])
def test_invalid_status_reload_keeps_deployment_pending_until_recovery(storage_fault_scheduler, fault):
    runner, manager, store, engine, ctx, _, job_id, flags = storage_fault_scheduler
    flags["denied"] = False
    uri = manager.job_uri(job_id)
    original = store.get_meta(uri)
    damaged = {
        "empty": {},
        "wrong_id": {**original, "job_id": "another-job"},
        "missing_status": {"job_id": job_id},
        "unknown_status": {**original, "status": "unknown"},
    }[fault]

    def deploy(job, sites, context):
        store.update_meta(uri, damaged, replace=True)
        return job.job_id, []

    runner._deploy_job.side_effect = deploy
    runner._run_scheduling_pass(engine, manager, ctx)
    assert job_id in runner._pending_failed_jobs
    assert store.get_meta(uri) == damaged
    engine.cancel_client_resources.assert_called_once()

    store.update_meta(uri, original, replace=True)
    runner._deploy_job.side_effect = None
    runner._deploy_job.return_value = (job_id, [])
    runner._run_scheduling_pass(engine, manager, ctx)
    runner._deploy_job.assert_called_once()
    runner._start_run.assert_not_called()
    assert not runner._pending_failed_jobs
    assert store.get_meta(uri)[JobMetaKey.STATUS] == RunStatus.FAILED_TO_RUN


def test_transient_read_before_deployment_keeps_job_submitted(storage_fault_scheduler, monkeypatch):
    runner, manager, store, engine, ctx, scheduler, job_id, flags = storage_fault_scheduler
    flags["denied"] = False
    get_meta = store.get_meta
    reads_to_fail = []
    admitted = scheduler._try_job.return_value

    def admit(job, context):
        reads_to_fail.append(True)
        return admitted

    def read(uri):
        if reads_to_fail and uri.endswith(job_id):
            reads_to_fail.pop()
            raise StorageException("one transient status read failure")
        return get_meta(uri)

    scheduler._try_job.side_effect = admit
    monkeypatch.setattr(store, "get_meta", read)
    runner._run_scheduling_pass(engine, manager, ctx)

    assert manager.get_job(job_id, ctx).meta[JobMetaKey.STATUS] == RunStatus.SUBMITTED
    assert not runner._pending_failed_jobs
    assert not runner._starting_jobs
    runner._deploy_job.assert_not_called()
    runner._fire_job_lifecycle_event.assert_not_called()
    engine.cancel_client_resources.assert_called_once()

    scheduler._try_job.side_effect = None
    runner._deploy_job.side_effect = None
    runner._deploy_job.return_value = (job_id, [])
    runner._run_scheduling_pass(engine, manager, ctx)
    runner._deploy_job.assert_called_once()
    assert manager.get_job(job_id, ctx).meta[JobMetaKey.STATUS] == RunStatus.RUNNING


def test_deleted_pending_job_clears_retry_without_optional_presence_api(storage_fault_scheduler, monkeypatch):
    from nvflare.apis.job_def_manager_spec import JobDefManagerSpec

    runner, manager, store, engine, ctx, _, job_id, _ = storage_fault_scheduler
    monkeypatch.setattr(manager, "job_exists", JobDefManagerSpec.job_exists.__get__(manager))
    runner._run_scheduling_pass(engine, manager, ctx)
    assert job_id in runner._pending_failed_jobs
    store.delete_object(f"jobs/{job_id}")

    for _ in range(3):
        runner._run_scheduling_pass(engine, manager, ctx)
    assert not runner._pending_failed_jobs
    runner._deploy_job.assert_called_once()


def test_deleted_after_deployment_does_not_create_retry_without_optional_presence_api(
    storage_fault_scheduler, monkeypatch
):
    from nvflare.apis.job_def_manager_spec import JobDefManagerSpec

    runner, manager, store, engine, ctx, _, job_id, _ = storage_fault_scheduler
    monkeypatch.setattr(manager, "job_exists", JobDefManagerSpec.job_exists.__get__(manager))

    def deploy(job, sites, context):
        store.delete_object(f"jobs/{job.job_id}")
        return job.job_id, []

    runner._deploy_job.side_effect = deploy
    runner._run_scheduling_pass(engine, manager, ctx)
    assert not runner._pending_failed_jobs
    assert not runner._starting_jobs
    runner._start_run.assert_not_called()
    engine.cancel_client_resources.assert_called_once()
