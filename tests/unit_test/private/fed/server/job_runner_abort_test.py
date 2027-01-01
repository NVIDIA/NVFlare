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

from nvflare.apis.fl_constant import FLContextKey, RunProcessKey
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.job_def import JobMetaKey, RunStatus, job_from_meta
from nvflare.apis.job_scheduler_spec import DispatchInfo
from nvflare.app_common.job_schedulers.job_scheduler import DefaultJobScheduler
from nvflare.app_common.resource_managers.gpu_resource_manager import GPUResourceManager
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import MetaStatusValue
from nvflare.private.fed.server import job_runner as runner_module
from nvflare.private.fed.server.job_cmds import JobCommandModule
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.server_state import HotState
from tests.timing_utils import WAIT_TIMEOUT, ObservedLock, ThreadGroup, join_thread, wait_for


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
    engine.get_workspace.return_value = None
    engine.server.server_state = HotState()
    job = SimpleNamespace(
        job_id="job-1",
        meta={JobMetaKey.SCHEDULE_COUNT: 1, JobMetaKey.LAST_SCHEDULE_TIME: 0, JobMetaKey.SCHEDULE_HISTORY: []},
    )
    statuses = {job.job_id: RunStatus.SUBMITTED.value, "other-job": RunStatus.SUBMITTED.value}
    manager.get_job.side_effect = lambda jid, _: (
        SimpleNamespace(job_id=jid, meta={JobMetaKey.STATUS: statuses[jid]}) if jid in statuses else None
    )
    manager.set_status.side_effect = lambda jid, status, _: statuses.__setitem__(jid, status.value)
    manager.delete.side_effect = lambda jid, _: statuses.pop(jid)
    runner.scheduler = MagicMock()
    sites = {"site-1": DispatchInfo("app", {"gpu": 1}, "reservation-1")}

    def schedule(**kwargs):
        runner.stop()  # Execute exactly this admission; no polling sleeps or background leaks.
        return job, sites

    runner.scheduler.schedule_job.side_effect = schedule
    runner._deploy_job = MagicMock(return_value=(job.job_id, []))
    runner._start_run = MagicMock()
    runner._stop_run = MagicMock()
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(sleep=lambda _: None))

    def abort(jid=job.job_id):
        conn = Connection(app_ctx=engine)
        conn.set_prop(JobCommandModule.JOB_ID, jid)
        JobCommandModule().abort_job(conn, [])
        return json.loads(conn.close())

    def delete(jid=job.job_id):
        conn = Connection(app_ctx=engine)
        conn.set_prop(JobCommandModule.JOB_ID, jid)
        # Authorization previously loaded the job while it was still submitted.
        conn.set_prop(JobCommandModule.JOB, SimpleNamespace(meta={JobMetaKey.STATUS: RunStatus.SUBMITTED}))
        JobCommandModule().delete_job(conn, [])
        return json.loads(conn.close())

    return SimpleNamespace(
        runner=runner,
        engine=engine,
        ctx=ctx,
        manager=manager,
        statuses=statuses,
        abort=abort,
        delete=delete,
        sites=sites,
    )


def _schedule_exhausted(admission, *job_ids):
    jobs = [job_from_meta({"job_id": jid, "status": RunStatus.SUBMITTED.value, "schedule_count": 1}) for jid in job_ids]
    with FLContextManager(engine=admission.engine).new_context() as ctx:
        DefaultJobScheduler(max_schedule_count=1).schedule_job(admission.manager, jobs, ctx)


def test_abort_survives_scheduler_writing_another_jobs_history(admission):
    entered, release = threading.Event(), threading.Event()

    def refresh(job, keys, ctx):
        if job.job_id == "other-job":
            entered.set()
            release.wait()

    admission.manager.refresh_meta.side_effect = refresh
    responses = []
    with ThreadGroup(release) as workers:
        workers.start(_schedule_exhausted, admission, "job-1", "other-job")
        assert entered.wait(WAIT_TIMEOUT)
        join_thread(workers.start(lambda: responses.append(admission.abort())))
        assert "before running" in responses[0]["meta"]["info"]
        assert admission.statuses["job-1"] == RunStatus.FINISHED_ABORTED

    assert admission.statuses["job-1"] == RunStatus.FINISHED_ABORTED
    assert admission.statuses["other-job"] == RunStatus.FINISHED_CANT_SCHEDULE


@pytest.mark.parametrize("operation", ["refresh_meta", "get_job", "set_status"])
def test_scheduling_update_serializes_with_abort(admission, operation):
    lock = ObservedLock()
    admission.runner._job_start_locks["job-1"] = lock
    entered, release = threading.Event(), threading.Event()
    storage_call = getattr(admission.manager, operation)
    original = storage_call.side_effect

    def gated(*args):
        # Pause the terminal status reload, not the earlier history check.
        if operation == "get_job" and not admission.manager.refresh_meta.called:
            return original(*args)
        if not entered.is_set():
            entered.set()
            release.wait()
        if original:
            return original(*args)

    storage_call.side_effect = gated
    replies = []
    with ThreadGroup(release) as workers:
        workers.start(_schedule_exhausted, admission, "job-1")
        assert entered.wait(WAIT_TIMEOUT)
        abort = workers.start(lambda: replies.append(admission.abort()))
        wait_for(lambda: lock.blocked.is_set() or not abort.is_alive())
        assert lock.blocked.is_set(), "abort did not contend with the scheduler update"

    assert replies[0]["meta"]["status"] == MetaStatusValue.OK
    if "before running" in replies[0]["meta"]["info"]:
        assert operation == "refresh_meta"
        assert admission.statuses["job-1"] == RunStatus.FINISHED_ABORTED
    else:
        assert "already completed" in replies[0]["meta"]["info"]
        assert admission.statuses["job-1"] == RunStatus.FINISHED_CANT_SCHEDULE


@pytest.mark.parametrize("window", ["control", "selection", "after_check", "deploy", "deploy_error"])
def test_abort_wins_prevents_launch(admission, window):
    a = admission
    responses = []
    if window == "selection":
        responses.append(a.abort())
    if window == "after_check":
        original = a.runner.log_info

        def log_info(fl_ctx, msg):
            if msg.startswith("Got the job:"):
                responses.append(a.abort())
            original(fl_ctx, msg)

        a.runner.log_info = log_info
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


@pytest.mark.parametrize("stage", ["deploy", "dispatch", "running"])
def test_delete_rejects_stale_authorization_after_admission(admission, stage):
    a = admission
    entered, release = threading.Event(), threading.Event()
    if stage != "running":
        operation = a.runner._deploy_job if stage == "deploy" else a.manager.set_status
        original = operation.side_effect

        def run_operation(*args):
            if stage == "deploy" or args[1] == RunStatus.DISPATCHED:
                entered.set()
                release.wait()
            if original:
                return original(*args)
            return operation.return_value

        operation.side_effect = run_operation

    responses = []
    with ThreadGroup(release) as workers:
        if stage == "running":
            a.runner.run(a.ctx)
        else:
            workers.start(a.runner.run, a.ctx)
            assert entered.wait(5), f"scheduler did not enter {stage}"
            assert a.statuses["job-1"] == RunStatus.SUBMITTED
        delete = workers.start(lambda: responses.append(a.delete()))
        join_thread(delete, timeout=5)
        assert responses[0]["meta"]["status"] == MetaStatusValue.JOB_RUNNING
        a.manager.delete.assert_not_called()
    a.runner._start_run.assert_called_once()
    assert a.statuses["job-1"] == RunStatus.RUNNING


def test_delete_wins_against_a_selected_candidate(admission, monkeypatch):
    a = admission
    start_lock = ObservedLock()
    monkeypatch.setattr(a.runner, "_job_start_locks", {"job-1": start_lock}, raising=False)
    deleting, release = threading.Event(), threading.Event()
    delete_from_store = a.manager.delete.side_effect

    def delete(jid, ctx):
        deleting.set()
        release.wait()
        delete_from_store(jid, ctx)

    a.manager.delete.side_effect = delete
    responses = []
    with ThreadGroup(release) as workers:
        workers.start(lambda: responses.append(a.delete()))
        assert deleting.wait(5), "delete did not reach the store"
        workers.start(a.runner.run, a.ctx)
        assert start_lock.blocked.wait(5), "admission did not contend on the deletion lock"
        a.runner._deploy_job.assert_not_called()

    assert responses[0]["meta"]["status"] == MetaStatusValue.OK
    assert "job-1" not in a.statuses
    a.runner._deploy_job.assert_not_called()
    a.runner._start_run.assert_not_called()
    a.engine.cancel_client_resources.assert_called_once_with(
        {"site-1": (True, "reservation-1")}, {"site-1": {"gpu": 1}}, a.ctx
    )
    assert not a.runner._starting_jobs
    assert a.delete()["meta"]["status"] == MetaStatusValue.INVALID_JOB_ID
    assert a.abort()["meta"]["status"] == MetaStatusValue.INVALID_JOB_ID


def test_slow_delete_does_not_block_unrelated_job_admission(admission):
    a = admission
    a.statuses["other-job"] = RunStatus.FINISHED_COMPLETED
    deleting, release = threading.Event(), threading.Event()
    delete_from_store = a.manager.delete.side_effect

    def delete(jid, ctx):
        deleting.set()
        release.wait()
        delete_from_store(jid, ctx)

    a.manager.delete.side_effect = delete
    responses = []
    with ThreadGroup(release) as workers:
        workers.start(lambda: responses.append(a.delete("other-job")))
        assert deleting.wait(5), "delete did not reach the store"
        startup = workers.start(a.runner.run, a.ctx)
        join_thread(startup, timeout=5)
        a.runner._start_run.assert_called_once()
        assert a.statuses["job-1"] == RunStatus.RUNNING

    assert responses[0]["meta"]["status"] == MetaStatusValue.OK
    assert "other-job" not in a.statuses


@pytest.mark.parametrize("stage", ["admission_read", "abort_write"])
def test_slow_status_io_does_not_block_unrelated_abort(admission, stage):
    a = admission
    entered, release = threading.Event(), threading.Event()
    operation = a.manager.get_job if stage == "admission_read" else a.manager.set_status
    original = operation.side_effect

    def gated(job_id, *args):
        if job_id == "job-1":
            entered.set()
            release.wait()
        return original(job_id, *args)

    operation.side_effect = gated
    replies = []
    with ThreadGroup(release) as workers:
        if stage == "admission_read":
            workers.start(a.runner.run, a.ctx)
        else:
            workers.start(a.runner.abort_before_start, "job-1", a.ctx)
        assert entered.wait(WAIT_TIMEOUT), "job-1 did not reach the storage operation"
        other_abort = workers.start(lambda: replies.append(a.abort("other-job")))
        join_thread(other_abort)
        assert replies[0]["meta"]["status"] == MetaStatusValue.OK
        assert a.statuses["other-job"] == RunStatus.FINISHED_ABORTED

    expected = RunStatus.RUNNING if stage == "admission_read" else RunStatus.FINISHED_ABORTED
    assert a.statuses["job-1"] == expected


@pytest.mark.parametrize("stage", ["deploy", "metadata", "start"])
@pytest.mark.parametrize("secure_logging", ["false", "true"])
def test_abort_while_slow_operation_is_outstanding(admission, stage, secure_logging, monkeypatch):
    monkeypatch.setenv("NVFLARE_SECURE_LOGGING", secure_logging)
    a = admission
    entered, release = threading.Event(), threading.Event()

    def gated(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return "job-1", []

    operation = {"deploy": a.runner._deploy_job, "metadata": a.manager.update_meta, "start": a.runner._start_run}[stage]
    operation.side_effect = gated
    thread = threading.Thread(target=a.runner.run, args=(a.ctx,))
    thread.start()
    try:
        assert entered.wait(5)
        # This also proves a slow launch/deployment does not lock out unrelated aborts.
        assert a.abort("other-job")["meta"]["status"] == "ok"
        response = a.abort()
        if stage == "deploy":
            assert response["meta"]["status"] == "ok"
        else:
            assert response["meta"]["status"] == "error"
            assert "is starting; retry abort" in response["meta"]["info"]
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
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
    a = admission
    writes, archived, pending_write_verdicts = [], [], []
    # Drive completion passes at the fake store boundary; no background worker
    # or transport is needed to exercise this startup/publication ordering.
    monkeypatch.setattr(runner_module, "threading", SimpleNamespace(Thread=MagicMock(), Lock=threading.Lock))
    a.runner._save_workspace = MagicMock(side_effect=lambda *_: archived.append("job-1"))
    a.runner.abort_client_run = MagicMock()
    a.engine.client_manager.clients = {}

    def complete_once():
        a.runner.ask_to_stop = False
        try:
            with monkeypatch.context() as local:
                local.setattr(
                    runner_module, "time", SimpleNamespace(sleep=lambda _: a.runner.stop(), monotonic=lambda: 0.0)
                )
                JobRunner._job_complete_process(a.runner, a.engine)
        finally:
            a.runner.stop()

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


@pytest.mark.parametrize("stage", ["launch", "running_write"])
def test_starting_job_blocks_shutdown_until_it_is_registered(admission, stage):
    a = admission
    blocked = []

    def check():
        assert not a.runner.running_jobs
        blocked.append(a.runner.get_job_blocking_shutdown())

    if stage == "launch":
        a.runner._start_run.side_effect = lambda **_: check()
    else:
        original = a.manager.set_status.side_effect

        def persist(jid, status, ctx):
            if status == RunStatus.RUNNING:
                check()
            original(jid, status, ctx)

        a.manager.set_status.side_effect = persist
    assert a.runner.get_job_blocking_shutdown() is None
    a.runner.run(a.ctx)
    assert blocked == ["job-1"]
    assert a.statuses["job-1"] == RunStatus.RUNNING
    assert not a.runner._starting_jobs
