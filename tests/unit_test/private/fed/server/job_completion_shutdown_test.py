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

"""Completion/shutdown policy through real handlers and a fake admin transport."""

from contextlib import nullcontext
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import RunProcessKey
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.flare_api import flare_api
from nvflare.fuel.flare_api.api_spec import InternalError
from nvflare.fuel.flare_api.flare_api import Session
from nvflare.fuel.hci.client.api import APIStatus, ResultKey
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue
from nvflare.private.fed.server import job_cmds, job_runner, training_cmds
from nvflare.private.fed.server.job_cmds import JobCommandModule
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.training_cmds import TrainingCommandModule
from nvflare.tool.api_utils import shutdown_system_by_session
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, ThreadGroup

pytestmark = pytest.mark.timeout(10)
JOB_ID = "123e4567-e89b-42d3-a456-426614174000"


@pytest.mark.parametrize(
    "terminal_status",
    [RunStatus.FINISHED_COMPLETED, RunStatus.FINISHED_ABORTED, RunStatus.FINISHED_EXECUTION_EXCEPTION],
)
@pytest.mark.parametrize("stall", [None, "archive", "publication"])
def test_shutdown_waits_for_selected_verdict_publication(monkeypatch, tmp_path, terminal_status, stall):
    job = SimpleNamespace(
        job_id=JOB_ID,
        run_aborted=terminal_status == RunStatus.FINISHED_ABORTED,
        meta={JobMetaKey.STATUS: RunStatus.RUNNING},
    )
    archive_entered, release_archive, published = Event(), Event(), Event()
    archived = []
    statuses = []
    publication_attempts = []

    def publish(job_id, status, _ctx):
        assert archived, "terminal status must follow workspace archival"
        assert status == terminal_status
        publication_attempts.append(status)
        if stall == "publication" and not release_archive.is_set():
            raise OSError("job store full")
        statuses.append(status)
        job.meta[JobMetaKey.STATUS] = status
        published.set()

    manager = SimpleNamespace(get_job=lambda *_: job, set_status=publish)
    runner = JobRunner(str(tmp_path))
    runner.running_jobs[JOB_ID] = job
    runner._fire_job_lifecycle_event = MagicMock()
    runner.abort_client_run = MagicMock()
    exception = (
        {JOB_ID: {RunProcessKey.PARTICIPANTS: {}, RunProcessKey.PROCESS_RETURN_CODE: ProcessExitCode.EXCEPTION}}
        if terminal_status == RunStatus.FINISHED_EXECUTION_EXCEPTION
        else {}
    )
    engine = SimpleNamespace(
        lock=Lock(),
        run_processes={},
        exception_run_processes=exception,
        job_runner=runner,
        job_def_manager=manager,
        client_manager=SimpleNamespace(clients={}),
        get_component=lambda _: manager,
        get_cell=lambda: None,
        remove_exception_process=lambda _: None,
        has_relays=lambda: False,
    )
    ctx = FLContextManager(engine=engine).new_context()
    engine.new_context = lambda: nullcontext(ctx)
    runner_clock = ManualClock(now=0)

    def completion_sleep(_):
        if stall == "publication" and not published.is_set():
            if len(publication_attempts) >= 3:
                archive_entered.set()
                release_archive.wait()
        else:
            runner.ask_to_stop = True

    runner_clock.sleep = completion_sleep
    monkeypatch.setattr(job_runner, "time", runner_clock)
    monkeypatch.setattr(job_cmds, "record", MagicMock())
    monkeypatch.setattr(training_cmds, "ServerEngine", SimpleNamespace)
    shutdown_module = TrainingCommandModule()
    shutdown_module._shutdown_app_on_clients = MagicMock(return_value=True)
    shutdown_module._shutdown_app_on_server = MagicMock(return_value="")

    def archive(*_args):
        if stall != "publication":
            archive_entered.set()
            release_archive.wait()  # ThreadGroup releases this on failure too.
        archived.append(True)

    runner._save_workspace = archive
    replies = []

    def dispatch(command, props=None):
        metadata = []

        def append_reply(_message, meta=None):
            metadata.append(meta or {MetaKey.STATUS: MetaStatusValue.OK})

        conn = SimpleNamespace(
            app_ctx=engine,
            get_prop=lambda *_: JOB_ID,
            append_string=lambda *_: None,
            append_success=append_reply,
            append_error=append_reply,
        )
        if command.startswith("shutdown "):
            shutdown_module.shutdown(conn, command.split())
        else:
            JobCommandModule().abort_job(conn, command.split())
        replies.append(metadata[-1][MetaKey.STATUS])
        return {ResultKey.STATUS: APIStatus.SUCCESS, ResultKey.META: metadata[-1]}

    session = object.__new__(Session)
    session.api = SimpleNamespace(closed=False, session_expired_reason=None, do_command=dispatch)
    session.list_jobs = lambda: [{"job_id": JOB_ID, "status": job.meta[JobMetaKey.STATUS]}]

    session._close_ignore_errors = MagicMock()
    clock = ManualClock(now=0)
    monkeypatch.setattr(flare_api, "time", clock)

    def retry_sleep(delay):
        clock.advance(delay)
        if stall is None:
            release_archive.set()
            assert published.wait(WAIT_TIMEOUT), "completion did not publish after archival was released"

    # Policy clocks are isolated; thread readiness and cleanup use real waits.
    clock.sleep = retry_sleep
    with ThreadGroup(release_archive) as workers:
        workers.start(runner._job_complete_process, engine)
        assert archive_entered.wait(WAIT_TIMEOUT)
        assert job.meta[JobMetaKey.STATUS] == RunStatus.RUNNING
        result = shutdown_system_by_session(session, wait=False, verbose=False)
        shutdown_module._shutdown_app_on_server.assert_called_once()
        if stall:
            assert clock.monotonic() == 90
            assert not published.is_set()
            assert result["finishing_job_ids"] == [JOB_ID]
            assert result["active_jobs_aborted"] is False
            assert runner._finished_job_states[JOB_ID].status == terminal_status
            if stall == "publication":
                assert len(publication_attempts) == 3
        else:
            assert published.is_set()
            assert archived
            assert result["finishing_job_ids"] == []
            assert replies == [MetaStatusValue.JOB_FINISHING, MetaStatusValue.OK, MetaStatusValue.OK]

    assert statuses == [terminal_status]
    assert job.meta[JobMetaKey.STATUS] == terminal_status
    assert JOB_ID not in runner.running_jobs
    first_audit = job_cmds.record.call_args_list[0]
    assert first_audit.args == ("job.abort.retry_required",)
    assert first_audit.kwargs["reason"] == "job_finishing"


@pytest.mark.parametrize("error", ["could not abort", "Job is already finishing."])
def test_shutdown_does_not_swallow_untyped_abort_failures(error):
    # A RUNNING store entry and a failed abort are not evidence of completion,
    # even when the human-readable error happens to mention finishing.
    from nvflare.fuel.hci.proto import make_meta

    session = object.__new__(Session)
    transport = MagicMock(
        return_value={
            ResultKey.STATUS: APIStatus.SUCCESS,
            ResultKey.META: make_meta(MetaStatusValue.INTERNAL_ERROR, error),
        }
    )
    session.api = SimpleNamespace(closed=False, session_expired_reason=None, do_command=transport)
    session.list_jobs = lambda: [{"job_id": JOB_ID, "status": RunStatus.RUNNING}]
    session.shutdown = MagicMock()

    with pytest.raises(InternalError):
        shutdown_system_by_session(session, wait=False, verbose=False)

    transport.assert_called_once()
    session.shutdown.assert_not_called()
