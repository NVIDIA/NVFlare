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
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_scheduler_spec import DispatchInfo
from nvflare.app_common.resource_managers.gpu_resource_manager import GPUResourceManager
from nvflare.fuel.hci.conn import Connection
from nvflare.private.fed.server import job_runner as runner_module
from nvflare.private.fed.server.job_cmds import JobCommandModule
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.server_state import HotState
from tests.timing_utils import ThreadGroup


@pytest.fixture
def admission(tmp_path, monkeypatch):
    runner = JobRunner(str(tmp_path))
    runner._job_complete_process = MagicMock()
    runner.log_debug = MagicMock()
    runner.log_info = MagicMock()
    runner.log_error = MagicMock()
    runner.log_exception = MagicMock()
    runner.fire_event = MagicMock()
    runner._fire_job_lifecycle_event = MagicMock()
    engine, ctx, manager = MagicMock(), MagicMock(), MagicMock()
    ctx.get_engine.return_value = engine
    ctx.get_prop.side_effect = lambda key, *args: ["site-1: OK"] if key == FLContextKey.JOB_DEPLOY_DETAIL else None
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    engine.get_component.return_value = manager
    engine.job_def_manager = manager
    engine.job_runner = runner
    engine.lock = threading.Lock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    engine.server.server_state = HotState()
    job = SimpleNamespace(
        job_id="job-1",
        meta={JobMetaKey.SCHEDULE_COUNT: 1, JobMetaKey.LAST_SCHEDULE_TIME: 0, JobMetaKey.SCHEDULE_HISTORY: []},
    )
    statuses = {job.job_id: RunStatus.SUBMITTED.value, "other-job": RunStatus.SUBMITTED.value}
    manager.get_job.side_effect = lambda jid, _: SimpleNamespace(meta={JobMetaKey.STATUS: statuses[jid]})
    manager.set_status.side_effect = lambda jid, status, _: statuses.__setitem__(jid, status.value)
    runner.scheduler = MagicMock()
    sites = {"site-1": DispatchInfo("app", {"gpu": 1}, "reservation-1")}

    def schedule(**kwargs):
        return job, sites

    runner.scheduler.schedule_job.side_effect = schedule
    runner._deploy_job = MagicMock(return_value=(job.job_id, []))
    runner._start_run = MagicMock()
    runner._stop_run = MagicMock()
    polls = []

    def poll(_):
        polls.append(None)
        assert len(polls) <= 2, "scheduler exceeded its one-admission budget"
        if len(polls) == 2:
            runner.stop()

    monkeypatch.setattr(runner_module, "time", SimpleNamespace(sleep=poll))

    def abort(jid=job.job_id):
        conn = Connection(app_ctx=engine)
        conn.set_prop(JobCommandModule.JOB_ID, jid)
        JobCommandModule().abort_job(conn, [])
        return json.loads(conn.close())

    return SimpleNamespace(
        runner=runner, engine=engine, ctx=ctx, manager=manager, statuses=statuses, abort=abort, sites=sites
    )


@pytest.mark.parametrize("window", ["control", "selection", "after_check", "deploy", "deploy_error"])
def test_abort_wins_prevents_launch(admission, window):
    a = admission
    responses = []
    if window == "selection":
        responses.append(a.abort())
    if window == "after_check":
        original = a.runner._check_job_status

        def check(*args):
            result = original(*args)
            if not responses:
                responses.append(a.abort())
            return result

        a.runner._check_job_status = check
    if window in ("deploy", "deploy_error"):

        def deploy(*args):
            responses.append(a.abort())
            if window == "deploy_error":
                raise RuntimeError("deployment failed")
            return "job-1", []

        a.runner._deploy_job.side_effect = deploy
    a.runner.run(a.ctx)
    if window == "control":
        assert a.statuses["job-1"] == RunStatus.RUNNING
        a.ctx.set_prop.assert_any_call(FLContextKey.CURRENT_JOB_ID, "job-1", sticky=False)
        a.runner._start_run.assert_called_once()
    else:
        assert responses[0]["meta"]["status"] == "ok"
        assert "before running" in responses[0]["meta"]["info"]
        assert a.statuses["job-1"] == RunStatus.FINISHED_ABORTED
        a.runner._start_run.assert_not_called()
    assert not a.runner._starting_jobs
    assert not hasattr(a.runner, "f3_counters")


@pytest.mark.parametrize("stage", ["deploy", "metadata", "start"])
@pytest.mark.parametrize("secure_logging", ["false", "true"])
def test_abort_while_slow_operation_is_outstanding(admission, stage, secure_logging, monkeypatch):
    monkeypatch.setenv("NVFLARE_SECURE_LOGGING", secure_logging)
    a = admission
    entered, release = threading.Event(), threading.Event()

    def gated(*args, **kwargs):
        entered.set()
        release.wait()
        return "job-1", []

    operation = {"deploy": a.runner._deploy_job, "metadata": a.manager.update_meta, "start": a.runner._start_run}[stage]
    operation.side_effect = gated
    responses, abort_done = [], threading.Event()

    def request_aborts():
        try:
            responses.append(a.abort("other-job"))
            responses.append(a.abort())
        finally:
            abort_done.set()

    with ThreadGroup(release) as workers:
        thread = workers.start(a.runner.run, a.ctx)
        assert entered.wait(5)
        # Keep the abort on an owned worker so a lock regression fails within
        # a bound and the main thread can still release the launch/deploy gate.
        workers.start(request_aborts)
        assert abort_done.wait(5), "abort blocked behind startup I/O"
        assert len(responses) == 2
        assert responses[0]["meta"]["status"] == "ok"
        response = responses[1]
        if stage == "deploy":
            assert response["meta"]["status"] == "ok"
        else:
            assert response["meta"]["status"] == "error"
            assert "is starting; retry abort" in response["meta"]["info"]
    assert not thread.is_alive()
    a.runner.log_error.assert_not_called()
    assert a.statuses["job-1"] == (RunStatus.FINISHED_ABORTED if stage == "deploy" else RunStatus.RUNNING)
    if stage == "start":
        a.runner.stop_run = MagicMock(return_value="")
        assert a.abort()["meta"]["status"] == "ok"
        a.runner.stop_run.assert_called_once_with("job-1", a.ctx)


@pytest.mark.parametrize("failure", ["deploy", "start", "stop", "cancel"])
def test_failure_releases_start_claim_and_preserves_abort(admission, failure):
    a = admission
    if failure == "deploy":
        a.runner._deploy_job.side_effect = RuntimeError("deploy failed")
    else:
        a.runner._start_run.side_effect = RuntimeError("start failed")
        if failure == "stop":
            a.runner._stop_run.side_effect = RuntimeError("stop failed")
        if failure == "cancel":
            a.engine.cancel_client_resources.side_effect = RuntimeError("cancellation failed")
    a.runner.run(a.ctx)
    assert not a.runner._starting_jobs
    assert a.statuses["job-1"] == RunStatus.FAILED_TO_RUN
    a.engine.cancel_client_resources.assert_called_once()
    assert a.abort()["meta"]["status"] == "ok"


@pytest.mark.parametrize("failure", ["server_error", "server_exception", "client_exception"])
def test_start_failure_releases_pending_gpu_reservations(admission, monkeypatch, failure):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    a = admission
    ctx = FLContext()
    managers = {
        site: GPUResourceManager(2, 0, ignore_host=True, exclusive=True, expiration_period=300)
        for site in ("site-1", "site-2")
    }
    requirement = {"num_of_gpus": 1}
    a.sites.clear()
    a.sites["server"] = DispatchInfo("app", {}, None)
    for site, manager in managers.items():
        enough, token = manager.check_resources(requirement, ctx)
        assert enough
        a.sites[site] = DispatchInfo("app", requirement, token)

    def cancel(resource_check_results, resource_reqs, fl_ctx):
        for site, (_, token) in resource_check_results.items():
            managers[site].cancel_resources(resource_reqs[site], token, ctx)

    a.engine.cancel_client_resources.side_effect = cancel
    a.runner._start_run = JobRunner._start_run.__get__(a.runner)
    a.engine.get_job_clients.return_value = {}
    a.engine.start_app_on_server.return_value = "missing image" if failure == "server_error" else ""
    if failure == "server_exception":
        a.engine.start_app_on_server.side_effect = RuntimeError("missing image")
    allocated = {}

    def start_clients(*args):
        allocated["site-1"] = managers["site-1"].allocate_resources(requirement, a.sites["site-1"].token, ctx)
        raise RuntimeError("client startup failed")

    a.engine.start_client_job.side_effect = start_clients
    a.runner.run(a.ctx)

    assert a.statuses["job-1"] == RunStatus.FAILED_TO_RUN
    if failure != "client_exception":
        a.engine.start_client_job.assert_not_called()
    # No expiration thread or clock advance: pending reservations are reusable
    # immediately, while a GPU already allocated to a started client stays held.
    for site, manager in managers.items():
        enough, _ = manager.check_resources({"num_of_gpus": 2}, ctx)
        assert enough is (site not in allocated)


@pytest.mark.parametrize(
    "terminal_status",
    [RunStatus.FINISHED_COMPLETED, RunStatus.FINISHED_ABORTED, RunStatus.FINISHED_EXECUTION_EXCEPTION],
)
def test_short_job_cannot_finish_before_running_status_is_persisted(admission, monkeypatch, terminal_status):
    from nvflare.apis.fl_constant import RunProcessKey
    from nvflare.fuel.common.exit_codes import ProcessExitCode

    a = admission
    writes, archived, pending_write_verdicts = [], [], []
    # Drive completion passes at the fake store boundary; no background worker
    # or transport is needed to exercise this startup/publication ordering.
    monkeypatch.setattr(runner_module, "threading", SimpleNamespace(Thread=MagicMock()))
    a.runner._save_workspace = MagicMock(side_effect=lambda *_: archived.append("job-1"))
    a.runner.abort_client_run = MagicMock()
    a.engine.client_manager.clients = {}

    def complete_once():
        was_stopping = a.runner.ask_to_stop
        a.runner.ask_to_stop = False
        try:
            with monkeypatch.context() as local:
                local.setattr(
                    runner_module, "time", SimpleNamespace(sleep=lambda _: a.runner.stop(), monotonic=lambda: 0.0)
                )
                JobRunner._job_complete_process(a.runner, a.engine)
        finally:
            a.runner.ask_to_stop = was_stopping

    def short_job(**kwargs):
        kwargs["job"].run_aborted = terminal_status == RunStatus.FINISHED_ABORTED
        if terminal_status == RunStatus.FINISHED_EXECUTION_EXCEPTION:
            a.engine.exception_run_processes["job-1"] = {
                RunProcessKey.PROCESS_RETURN_CODE: ProcessExitCode.EXCEPTION,
                RunProcessKey.PARTICIPANTS: {},
            }
        # The fake SJ has already exited: there is no run_processes entry.
        assert not a.engine.run_processes

    def persist(jid, status, _ctx):
        if status == RunStatus.RUNNING:
            # Simulate the completion thread progressing while this store write
            # is pending. A premature terminal write must not be overwritten.
            complete_once()
            pending_write_verdicts.append(a.statuses[jid])
        a.statuses[jid] = status.value
        writes.append(status)

    a.runner._start_run.side_effect = short_job
    a.manager.set_status.side_effect = persist
    a.runner.run(a.ctx)
    complete_once()

    assert pending_write_verdicts == [RunStatus.DISPATCHED]
    assert writes == [RunStatus.DISPATCHED, RunStatus.RUNNING, terminal_status]
    assert a.statuses["job-1"] == terminal_status
    assert archived == ["job-1"]
    assert not a.runner.running_jobs
    assert not a.runner._finished_job_states
    a.runner.log_error.assert_not_called()


def test_shutdown_wins_deployment_race_and_releases_reservations(admission):
    a = admission

    def deploy(*args):
        assert a.runner.begin_shutdown(a.engine) is None
        return "job-1", []

    a.runner._deploy_job.side_effect = deploy
    a.runner.run(a.ctx)
    assert a.statuses["job-1"] == RunStatus.SUBMITTED
    a.runner._start_run.assert_not_called()
    a.engine.cancel_client_resources.assert_called_once_with(
        {"site-1": (True, "reservation-1")}, {"site-1": {"gpu": 1}}, a.ctx
    )
    assert not a.runner._starting_jobs


@pytest.mark.parametrize("stage", ["launch", "running_write"])
def test_shutdown_rejects_start_claim_before_registration(admission, stage):
    a = admission
    blocked = []

    def check():
        assert not a.runner.running_jobs
        blocked.append(a.runner.begin_shutdown(a.engine))
        assert not a.runner._shutdown_requests

    if stage == "launch":
        a.runner._start_run.side_effect = lambda **_: check()
    else:
        original = a.manager.set_status.side_effect

        def persist(jid, status, ctx):
            if status == RunStatus.RUNNING:
                check()
            original(jid, status, ctx)

        a.manager.set_status.side_effect = persist
    a.runner.run(a.ctx)
    assert blocked == ["job-1"]
    assert a.statuses["job-1"] == RunStatus.RUNNING


def test_shutdown_admission_gate_prevents_scheduler_work(admission):
    a = admission
    assert a.runner.begin_shutdown(a.engine) is None
    a.runner.run(a.ctx)
    a.runner.scheduler.schedule_job.assert_not_called()
    a.runner._start_run.assert_not_called()


def test_scheduler_stop_during_sleep_prevents_admission(admission, monkeypatch):
    a = admission
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(sleep=lambda _: a.runner.stop()))
    a.runner.run(a.ctx)
    a.runner.scheduler.schedule_job.assert_not_called()
    a.runner._start_run.assert_not_called()
