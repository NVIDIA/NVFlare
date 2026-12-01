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

"""Required SJ result upload precedes the final report, with fake runtime boundaries."""

from threading import Lock
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock

import pytest

from nvflare.apis.fl_constant import RunProcessKey
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.job_def import RunStatus
from nvflare.app_opt.job_launcher import workspace_cell_transfer
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.private.fed.app import job_process_cleanup
from nvflare.private.fed.app.server import runner_process
from nvflare.private.fed.server import job_runner, server_app_runner, server_engine
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.server_engine import ServerEngine


@pytest.mark.parametrize("upload_error", [False, True])
@pytest.mark.parametrize("workflow_error", [False, True])
@pytest.mark.parametrize("stats_error", [False, True])
def test_required_result_upload_precedes_final_report_and_parent_publication(
    monkeypatch, tmp_path, upload_error, workflow_error, stats_error
):
    # Exercise both real runner layers, the real upload error wrapper, the SJ
    # status handler and the parent's waiter/completion loop. No process, Cell,
    # stream, security service or Kubernetes API is started.
    events = []
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    args = SimpleNamespace(
        set=[],
        workspace=str(tmp_path),
        job_id="job-1",
        app_root=str(tmp_path),
        root_url="root",
        parent_url="parent",
        host="localhost",
        port="8002",
        token_signature="signature",
        ssid="session",
    )
    parent_engine = ServerEngine.__new__(ServerEngine)
    parent_engine.lock = Lock()
    info = {RunProcessKey.PARTICIPANTS: {}}
    parent_engine.run_processes = {"job-1": info}
    parent_engine.exception_run_processes = {}
    parent_engine.engine_info = MagicMock()
    parent_engine.logger = MagicMock()
    parent_engine.client_manager = SimpleNamespace(clients={})
    parent_contexts = FLContextManager(engine=parent_engine)
    parent_engine.new_context = parent_contexts.new_context
    parent_engine.get_cell = lambda: None
    manager = MagicMock()
    parent_engine.get_component = lambda _: manager
    parent = FederatedServer.__new__(FederatedServer)
    parent.engine = parent_engine

    child = MagicMock()
    child_engine = ServerEngine.__new__(ServerEngine)
    child.engine = child_engine
    child_engine.server = child
    child_engine.engine_info = MagicMock()
    child_engine.run_manager = None
    child_engine.sync_clients_from_main_process = MagicMock()
    child_contexts = FLContextManager(engine=child_engine, job_id="job-1")
    child_engine.new_context = child_contexts.new_context
    child.create_job_cell.return_value = child.cell
    child.command_agent.wait_for_callbacks.return_value = True
    child.cell.stop.side_effect = lambda: events.append("cell-stop")

    def final_report(*, topic, message, **kwargs):
        events.append("final-report")
        message.set_header(MessageHeaderKey.TOPIC, topic)
        message.set_header(MessageHeaderKey.ORIGIN, "server.job-1")
        message.set_prop(MessagePropKey.ENDPOINT, Endpoint("server.job-1"))
        reply = parent._listen_command(message)
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.OK

    child.cell.fire_and_forget.side_effect = final_report

    def workflow(*args):
        events.append("workflow")
        if workflow_error:
            raise RuntimeError("workflow failed")

    child.start_run.side_effect = workflow
    config = MagicMock()
    config.deployer.create_fl_server.return_value = ({}, child)
    monkeypatch.setattr(runner_process, "FLServerStarterConfiger", lambda **_: config)
    monkeypatch.setattr(server_app_runner, "ServerJsonConfigurator", MagicMock())
    monkeypatch.setattr(server_app_runner, "_set_up_run_config", MagicMock())
    monkeypatch.setattr(runner_process, "threading", SimpleNamespace(Thread=MagicMock(), Event=MagicMock()))
    monkeypatch.setattr(runner_process.os, "chdir", lambda _: None)
    for name in (
        "download_workspace",
        "refresh_custom_dir_import_path",
        "set_stats_pool_config_for_job",
        "fobs_initialize",
        "security_init_for_job",
        "configure_logging",
        "register_ext_decomposers",
        "set_add_auth_headers_filters",
        "write_terminal_handoff",
    ):
        monkeypatch.setattr(runner_process, name, MagicMock())
    monkeypatch.setattr(runner_process, "get_script_logger", MagicMock())
    collector = MagicMock()
    if stats_error:
        collector.finish.side_effect = OSError("optional statistics unavailable")
    monkeypatch.setattr(runner_process, "JobResourceCollector", lambda **_: collector)
    monkeypatch.setattr(runner_process, "create_stats_pool_files_for_job", lambda *_: None)
    monkeypatch.setattr(job_process_cleanup, "shutdown_f3_streaming", lambda: events.append("streams-stop"))
    monkeypatch.setattr(job_process_cleanup, "security_close", lambda: events.append("security-close"))

    def upload(*_):
        events.append("upload")
        assert not info.get(RunProcessKey.PROCESS_FINISHED), "SJ reported final status before required upload"
        if upload_error:
            raise RuntimeError("required upload failed")
        events.append("parent-results-ready")

    monkeypatch.setattr(workspace_cell_transfer, "upload_results", upload)
    expected_error = "workflow failed" if workflow_error else "required upload failed"
    if workflow_error or upload_error:
        with pytest.raises(RuntimeError, match=expected_error):
            runner_process.main(args)
    else:
        runner_process.main(args)
    assert events.index("upload") < events.index("cell-stop")
    assert events[-3:] == ["streams-stop", "cell-stop", "security-close"]
    config.deployer.close.assert_called_once()
    # A secondary upload error does not replace an already-reported workflow
    # failure. Otherwise failed upload must leave success unreported.
    if upload_error and not workflow_error:
        assert "final-report" not in events
    else:
        assert events.index("upload") < events.index("final-report") < events.index("streams-stop")
    if not upload_error:
        assert events.index("parent-results-ready") < events.index("final-report")

    process = MagicMock()
    process.wait.side_effect = lambda: events.append("process-exit")
    process.poll.return_value = ProcessExitCode.EXCEPTION if upload_error or workflow_error else 0
    # Skip the existing two-second status-report reconciliation with an isolated
    # clock that exceeds its bound on the second read; no frozen-clock polling.
    reads = iter((0.0, 3.0))
    monkeypatch.setattr(server_engine, "time", SimpleNamespace(time=lambda: next(reads)))
    parent_engine.wait_for_complete(str(tmp_path), "job-1", process)
    runner = job_runner.JobRunner(str(tmp_path))
    runner.running_jobs["job-1"] = SimpleNamespace(job_id="job-1", run_aborted=False, meta={})
    runner._save_workspace = MagicMock(side_effect=lambda *_: events.append("parent-archive"))
    runner.abort_client_run = MagicMock()
    runner._fire_job_lifecycle_event = MagicMock()
    monkeypatch.setattr(job_runner, "time", SimpleNamespace(sleep=lambda _: runner.stop()))
    runner._job_complete_process(parent_engine)
    expected = (
        RunStatus.FINISHED_EXECUTION_EXCEPTION if workflow_error or upload_error else RunStatus.FINISHED_COMPLETED
    )
    manager.set_status.assert_called_once_with("job-1", expected, ANY)
    assert events.index("process-exit") < events.index("parent-archive")
    if expected == RunStatus.FINISHED_COMPLETED:
        assert events.index("parent-results-ready") < events.index("process-exit")
    assert not runner.running_jobs


def test_app_runner_default_still_reports_terminal_status(monkeypatch, tmp_path):
    # Direct app-runner callers retain the existing reporting contract. Only the
    # isolated process opts into reporting after its required upload callback.
    engine = MagicMock(spec=ServerEngine)
    engine.engine_info = MagicMock()
    server = MagicMock(engine=engine)
    monkeypatch.setattr(server_app_runner, "ServerJsonConfigurator", MagicMock())
    monkeypatch.setattr(server_app_runner, "_set_up_run_config", MagicMock())
    server_app_runner.ServerAppRunner(server).start_server_app(
        MagicMock(), SimpleNamespace(server_config="config.json"), str(tmp_path), "job-1", None, MagicMock()
    )
    engine.update_job_run_status.assert_called_once()
    server.stop_training.assert_called_once()
