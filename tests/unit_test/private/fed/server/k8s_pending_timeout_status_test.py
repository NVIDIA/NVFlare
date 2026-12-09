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
"""End-to-end verification: when a K8s job pod is stuck Pending past the
launcher's pending_timeout (e.g. cluster resources unavailable), list_jobs
must show FINISHED:EXECUTION_EXCEPTION — both for the server's SJ pod and
for a client's CJ pod.

The pieces are exercised individually in their own test modules; this file
chains them so a single regression test covers the full pipeline:

  Server scenario:
    K8sJobHandle (Pending → terminate)
      → poll() == JobReturnCode.EXCEPTION
      → ServerEngine.wait_for_complete records exception_run_processes
      → JobRunner._get_finished_job_status → FINISHED_EXECUTION_EXCEPTION

  Client scenario (the job cannot continue without that client):
    K8sJobHandle (Pending → terminate)
      → poll() == JobReturnCode.EXCEPTION
      → ClientExecutor.REPORTABLE_JOB_FAILURES has reason for code
      → JobRunner.process_client_outcome tells the SJ the client's job is gone
      → WFCommServer treats the client as disconnected and its job policy is violated
      → the SJ reports an execution error
      → JobRunner._get_finished_job_status → FINISHED_EXECUTION_EXCEPTION
"""

import threading
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.client import Client
from nvflare.apis.fl_constant import FLContextKey, RunProcessKey
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.impl.wf_comm_server import WFCommServer
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.app_opt.job_launcher.k8s_launcher import K8sJobHandle, PodPhase
from nvflare.private.fed.client.client_executor import REPORTABLE_JOB_FAILURES
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.server_engine import ServerEngine
from tests.timing_utils import isolate_time


def _stuck_pending_handle(pending_timeout=0):
    """Build a real K8sJobHandle whose pod waits for cluster resources forever.

    Using pending_timeout=0 makes the resource-wait path fail fast, so the
    test doesn't have to wait the default 120s. We patch time.sleep at the call
    site to keep the loop tight.
    """
    api = MagicMock()
    resp = MagicMock()
    resp.status.phase = PodPhase.PENDING.value
    resp.status.node_name = None
    condition = MagicMock()
    condition.type = "PodScheduled"
    condition.status = "False"
    condition.reason = "Unschedulable"
    condition.message = "0/1 nodes are available: 1 Insufficient nvidia.com/gpu."
    resp.status.conditions = [condition]
    resp.status.container_statuses = []
    resp.status.init_container_statuses = []
    api.read_namespaced_pod.return_value = resp

    job_config = {
        "name": "stuck-pod",
        "image": "test:latest",
        "container_name": "ctr",
        "command": "nvflare.private.fed.app.client.worker_process",
        "volume_mount_list": [],
        "volume_list": [],
        "module_args": {},
    }
    return K8sJobHandle(
        job_id="job-1",
        api_instance=api,
        job_config=job_config,
        pending_timeout=pending_timeout,
    )


@patch("nvflare.app_opt.job_launcher.k8s_launcher.time.sleep")
def test_k8s_launcher_returns_exception_when_pod_stuck_pending(_mock_sleep):
    """Sanity: the K8s launcher's contract is that stuck-pending → EXCEPTION."""
    handle = _stuck_pending_handle(pending_timeout=0)

    from nvflare.app_opt.job_launcher.k8s_launcher import JobState

    assert handle.enter_states([JobState.RUNNING]) is False
    assert handle.poll() == JobReturnCode.EXCEPTION


@patch("nvflare.app_opt.job_launcher.k8s_launcher.time.sleep")
def test_server_side_pending_timeout_reports_finished_execution_exception(_mock_sleep):
    """Server's SJ pod stuck pending → list_jobs shows FINISHED:EXECUTION_EXCEPTION.

    Wires the real K8sJobHandle through ServerEngine.wait_for_complete and
    JobRunner._get_finished_job_status, then asserts the finished status value.
    """
    # 1. K8s pod stuck pending → poll() = EXCEPTION (101).
    handle = _stuck_pending_handle(pending_timeout=0)
    from nvflare.app_opt.job_launcher.k8s_launcher import JobState

    handle.enter_states([JobState.RUNNING])
    assert handle.poll() == JobReturnCode.EXCEPTION

    # 2. ServerEngine.wait_for_complete reads the launcher's return code and
    #    records the run as exception_run_processes.
    engine = ServerEngine.__new__(ServerEngine)
    engine.lock = threading.Lock()
    run_process_info = {
        RunProcessKey.PARTICIPANTS: {},
        RunProcessKey.JOB_HANDLE: handle,
    }
    engine.run_processes = {"job-1": run_process_info}
    engine.exception_run_processes = {}
    engine.engine_info = MagicMock()
    engine.logger = MagicMock()
    engine.client_manager = MagicMock()
    engine.client_manager.clients = {}

    # get_return_code prefers the rc_file then falls back to handle.poll();
    # patch it so we exercise the actual launcher contract via poll().
    with patch(
        "nvflare.private.fed.server.server_engine.get_return_code",
        return_value=handle.poll(),
    ):
        engine.wait_for_complete(workspace="/tmp", job_id="job-1", process=handle)

    assert "job-1" in engine.exception_run_processes
    assert engine.exception_run_processes["job-1"][RunProcessKey.PROCESS_RETURN_CODE] == JobReturnCode.EXCEPTION
    assert "job-1" not in engine.run_processes  # popped after wait

    # 3. JobRunner._get_finished_job_status maps EXCEPTION → FINISHED_EXECUTION_EXCEPTION.
    #    The completion loop persists this status after saving workspace.
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner.abort_client_run = MagicMock()

    job = MagicMock()
    job.job_id = "job-1"
    fl_ctx = MagicMock()

    status = runner._get_finished_job_status(engine, job, fl_ctx)

    assert status == RunStatus.FINISHED_EXECUTION_EXCEPTION


@patch("nvflare.app_opt.job_launcher.k8s_launcher.time.sleep")
def test_client_side_pending_timeout_reports_finished_execution_exception(_mock_sleep):
    """The only client's CJ pod stuck pending → list_jobs shows FINISHED:EXECUTION_EXCEPTION.

    Wires the real K8sJobHandle through the client's REPORTABLE_JOB_FAILURES
    contract, JobRunner.process_client_outcome, the SJ's dead-client policy and
    finally JobRunner._get_finished_job_status. Asserts the finished status value.
    """
    # 1. K8s CJ pod stuck pending → poll() = EXCEPTION (101).
    handle = _stuck_pending_handle(pending_timeout=0)
    from nvflare.app_opt.job_launcher.k8s_launcher import JobState

    handle.enter_states([JobState.RUNNING])
    launcher_return_code = handle.poll()
    assert launcher_return_code == JobReturnCode.EXCEPTION

    # 2. Client recognizes this as a reportable failure and would send
    #    REPORT_JOB_OUTCOME with that exact code.
    assert launcher_return_code in REPORTABLE_JOB_FAILURES
    assert REPORTABLE_JOB_FAILURES[launcher_return_code]

    # 3. The server parent records no failure and does not abort the SJ. It tells
    #    the SJ that this client's job is gone, as a confirmed report.
    runner = JobRunner(workspace_root="/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()
    runner._pending_client_outcomes = {"job-1": {"site-1"}}

    engine = MagicMock()
    engine.lock = threading.Lock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine

    job = MagicMock()
    job.job_id = "job-1"
    runner.running_jobs = {"job-1": job}

    runner.process_client_outcome("job-1", "site-1", launcher_return_code, None, fl_ctx)

    assert not engine.exception_run_processes
    runner._stop_run.assert_not_called()
    engine.notify_dead_job.assert_called_once()
    assert engine.notify_dead_job.call_args.args[:2] == ("job-1", "site-1")
    assert engine.notify_dead_job.call_args.kwargs == {"confirmed": True}

    # 4. The SJ treats a confirmed report as a disconnect without a grace period.
    #    With no client left, its job policy is violated and it panics.
    sj_engine = MagicMock()
    sj_ctx = FLContextManager(engine=sj_engine, identity_name="server", job_id="job-1").new_context()
    sj_ctx.set_prop(FLContextKey.JOB_META, {JobMetaKey.MIN_CLIENTS: 1})
    sj_engine.new_context.return_value = sj_ctx
    sj_engine.get_clients.return_value = [Client("site-1", "token-1")]
    communicator = WFCommServer()
    communicator._engine = sj_engine

    communicator.process_dead_client_report("site-1", sj_ctx, confirmed=True)
    communicator._check_dead_clients()

    assert communicator._job_policy_violated()

    # 5. The panicking SJ reports an execution error with UPDATE_RUN_STATUS, which
    #    the server parent records before the SJ exits.
    engine.exception_run_processes["job-1"] = {
        RunProcessKey.PARTICIPANTS: {},
        RunProcessKey.PROCESS_FINISHED: True,
        RunProcessKey.PROCESS_EXE_ERROR: True,
    }

    status = runner._get_finished_job_status(engine, job, fl_ctx)

    assert status == RunStatus.FINISHED_EXECUTION_EXCEPTION


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_opt.job_launcher.k8s_launcher",
    )
