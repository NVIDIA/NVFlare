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

"""SJ failure exit status survives loss of the terminal message, with fake runtime boundaries."""

from threading import Lock
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock

import pytest

from nvflare.apis.fl_constant import FLContextKey, RunProcessKey
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.job_def import RunStatus
from nvflare.app_opt.job_launcher import workspace_cell_transfer
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3 import mpm as mpm_module
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.private.defs import CellMessageHeaderKeys, JobOutcomeMsgKey, new_cell_message
from nvflare.private.fed.app import job_process_cleanup
from nvflare.private.fed.app.server import runner_process
from nvflare.private.fed.resource_stats.handoff import LAUNCH_GENERATION_OPTION
from nvflare.private.fed.server import job_runner, server_app_runner, server_engine
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.server_engine import ServerEngine


@pytest.mark.parametrize("failure", [None, "runner", "panic", "upload"])
@pytest.mark.parametrize("deliver_report", [False, True])
@pytest.mark.parametrize("stats_error", [False, True])
def test_sj_failure_exit_status_survives_terminal_report_loss(
    monkeypatch, tmp_path, failure, deliver_report, stats_error
):
    # Run real child main/app-runner/error handling, MPM return-code mapping,
    # parent status/outcome handlers, waiter and final publication. Every process,
    # thread, Cell, stream and security boundary is controlled in this interpreter.
    events = []
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    args = SimpleNamespace(
        set=[f"{LAUNCH_GENERATION_OPTION}=test-launch"],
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
    parent_engine.job_completion_times = {}
    parent_engine.engine_info = MagicMock()
    parent_engine.logger = MagicMock()
    client = SimpleNamespace(name="site-1")
    parent_engine.client_manager = MagicMock()
    parent_engine.client_manager.clients = {"token": client}
    parent_engine.client_manager.is_from_authorized_client.return_value = True
    parent_contexts = FLContextManager(engine=parent_engine)
    parent_engine.new_context = parent_contexts.new_context
    parent_engine.get_cell = lambda: None
    manager = MagicMock()
    parent_engine.get_component = lambda _: manager
    parent = FederatedServer.__new__(FederatedServer)
    parent.engine = parent_engine
    parent.logger = MagicMock()
    parent.client_manager = parent_engine.client_manager
    runner = job_runner.JobRunner(str(tmp_path))
    parent_engine.job_runner = runner
    runner.running_jobs["job-1"] = SimpleNamespace(job_id="job-1", run_aborted=False, meta={})
    runner._pending_client_outcomes["job-1"] = {"site-1"}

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

    report_replies = []

    def final_report(*, topic, message, **kwargs):
        events.append("final-report")
        if not deliver_report:
            return
        message.set_header(MessageHeaderKey.TOPIC, topic)
        message.set_header(MessageHeaderKey.ORIGIN, "server.job-1")
        message.set_prop(MessagePropKey.ENDPOINT, Endpoint("server.job-1"))
        reply = parent._listen_command(message)
        report_replies.append(reply.get_header(MessageHeaderKey.RETURN_CODE))

    child.cell.fire_and_forget.side_effect = final_report

    def workflow():
        events.append("workflow")
        if failure == "runner":
            raise RuntimeError("server runner failed to initialize")
        if failure == "panic":
            with child_engine.new_context() as ctx:
                ctx.set_prop(FLContextKey.FATAL_SYSTEM_ERROR, True, private=True, sticky=True)

    child.server_runner.run.side_effect = workflow
    child.start_run.side_effect = lambda *_: FederatedServer.run_engine(child)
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
        if failure == "upload":
            raise RuntimeError("required upload failed")

    monkeypatch.setattr(workspace_cell_transfer, "upload_results", upload)
    monitor = mpm_module.MainProcessMonitor
    monkeypatch.setattr(monitor, "_stopping", False)
    monkeypatch.setattr(monitor, "_logger", MagicMock())
    monkeypatch.setattr(monitor, "_start_shutdown", lambda *_: events.append("mpm-shutdown"))
    monkeypatch.setattr(mpm_module.AioContext, "close_global_context", lambda: None)
    monkeypatch.setattr(
        mpm_module,
        "threading",
        SimpleNamespace(current_thread=lambda: SimpleNamespace(name="MainThread"), enumerate=lambda: []),
    )
    rc = monitor.run(main_func=lambda: runner_process.main(args), run_dir=str(tmp_path / "job-1"))
    # This is the code sys.exit receives in runner_process.__main__. Feed it
    # directly into the parent's real launcher-return-code reader below.
    process_exit_code = 0 if rc is None else rc
    assert report_replies == ([CellReturnCode.OK] if deliver_report else [])
    assert events.index("workflow") < events.index("final-report") < events.index("upload")
    assert events.index("upload") < events.index("streams-stop") < events.index("cell-stop")
    assert events.index("cell-stop") < events.index("security-close") < events.index("mpm-shutdown")
    config.deployer.close.assert_called_once()
    collector.finish.assert_called_once()

    process = MagicMock()
    process.poll.return_value = process_exit_code
    process.wait.side_effect = lambda: events.append("process-exit")
    # The missing-report reconciliation has a finite two-read clock budget.
    reads = iter((0.0, 3.0))
    monkeypatch.setattr(server_engine, "time", SimpleNamespace(time=lambda: next(reads), monotonic=lambda: 0.0))
    monkeypatch.setattr(server_engine, "tempfile", SimpleNamespace(gettempdir=lambda: str(tmp_path)))
    parent_engine.wait_for_complete(str(tmp_path), "job-1", process)
    reply = parent.process_job_outcome(
        new_cell_message(
            {CellMessageHeaderKeys.TOKEN: "token", MessageHeaderKey.ORIGIN: "site-1"},
            {JobOutcomeMsgKey.JOB_ID: "job-1", JobOutcomeMsgKey.CODE: ProcessExitCode.EXCEPTION},
        )
    )
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == CellReturnCode.OK
    assert not runner.is_client_outcome_pending("job-1", "site-1")
    runner._save_workspace = MagicMock(side_effect=lambda *_: events.append("parent-archive"))
    runner.abort_client_run = MagicMock()
    runner._fire_job_lifecycle_event = MagicMock()
    monkeypatch.setattr(job_runner, "time", SimpleNamespace(sleep=lambda _: runner.stop(), monotonic=lambda: 0.0))
    runner._job_complete_process(parent_engine)
    expected = RunStatus.FINISHED_EXECUTION_EXCEPTION if failure else RunStatus.FINISHED_COMPLETED
    manager.set_status.assert_called_once_with("job-1", expected, ANY)
    assert events.index("process-exit") < events.index("parent-archive")
    assert process_exit_code == (ProcessExitCode.EXCEPTION if failure else 0)
    assert not runner.running_jobs
