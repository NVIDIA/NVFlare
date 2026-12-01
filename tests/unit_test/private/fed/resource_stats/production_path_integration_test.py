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

"""Verify late resource reports through authenticated server receipt and queries."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.storage import WORKSPACE
from nvflare.app_common.job_schedulers.job_scheduler import DefaultJobScheduler
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.traffic_stats import PeerTrafficCounters
from nvflare.private.defs import CellMessageHeaderKeys, JobOutcomeMsgKey, new_cell_message
from nvflare.private.fed.resource_stats.collector import JobResourceCollector, assemble_participant_summary
from nvflare.private.fed.resource_stats.handoff import read_terminal_handoff, write_terminal_handoff
from nvflare.private.fed.resource_stats.measurements import canonical_json_bytes, sum_job_totals
from nvflare.private.fed.resource_stats.message_traffic import snapshot_message_traffic
from nvflare.private.fed.server import job_runner
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.job_cmds import JobCommandModule
from nvflare.private.fed.server.server_state import HotState
from nvflare.tool.resources.resources_output import render_job_resources


class _Connection:
    def __init__(self, engine, job_id):
        self.app_ctx = engine
        self._props = {
            JobCommandModule.JOB_ID: job_id,
            JobCommandModule.JOB: SimpleNamespace(
                job_id=job_id,
                meta={
                    JobMetaKey.JOB_NAME.value: "hello-pt",
                    JobMetaKey.STATUS.value: RunStatus.FINISHED_COMPLETED,
                },
            ),
        }
        self.dicts = []
        self.errors = []

    def get_prop(self, key, default=None):
        return self._props.get(key, default)

    def append_dict(self, value, meta=None):
        self.dicts.append((value, meta))

    def append_error(self, value, meta=None):
        self.errors.append((value, meta))


def _terminal_handoff(run_dir, *, seconds, cpu_units, memory_bytes, gpu_count, sent_bytes=0, received_bytes=0):
    start_ns = 8_000_000_000_000_000_000
    elapsed_ns = int(seconds * 1_000_000_000)
    ticks = iter((start_ns, start_ns + elapsed_ns))
    collector = JobResourceCollector(
        clock_ns=lambda: next(ticks),
        capacity_probe=lambda: {
            "cpu": {"units": cpu_units},
            "memory": {"bytes": memory_bytes},
            "gpu": {"count": gpu_count},
        },
    )

    # Exercise the real primitive and report adapter. Received bytes come from
    # the local receive counter, never a peer's claim about bytes it sent.
    class JobCell:
        def __init__(self):
            self.traffic = PeerTrafficCounters()

        def get_traffic_stats(self):
            return self.traffic.snapshot()

    cell = JobCell()
    cell.traffic.record_sent("adjacent-peer", sent_bytes)
    cell.traffic.record_received("adjacent-peer", received_bytes)
    write_terminal_handoff(
        run_dir, collector.finish(message_traffic=snapshot_message_traffic(cell)), launch_generation="test-launch"
    )
    return read_terminal_handoff(run_dir, expected_generation="test-launch")


def test_authenticated_report_arrives_after_terminal_publication_and_slot_release(tmp_path, monkeypatch):
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    store = FilesystemStorage()
    monkeypatch.setattr(manager, "_get_job_store", lambda _ctx: store)
    ctx = FLContext()
    job_id = manager.create({JobMetaKey.JOB_NAME.value: "hello-pt"}, b"job archive", ctx)[JobMetaKey.JOB_ID]
    participant_name, generation = "site-1", "test-epoch"
    manager.start_resource_run(job_id, generation, [participant_name], ctx)
    manager.set_status(job_id, RunStatus.RUNNING, ctx)
    runner = job_runner.JobRunner(str(tmp_path))
    scheduler = DefaultJobScheduler()
    scheduler.restore_scheduled_job(job_id)
    runner.running_jobs[job_id] = manager.get_job(job_id, ctx)
    workspace_bytes = b"already published workspace"
    runner._save_workspace = lambda context, _state, jid: manager.save_workspace(jid, workspace_bytes, context)
    engine = SimpleNamespace(
        job_def_manager=manager,
        resource_query_lock=threading.Lock(),
        get_component=lambda _: manager,
        get_cell=lambda: None,
        lock=threading.Lock(),
        run_processes={},
        exception_run_processes={},
        job_completion_times={job_id: 0.0},
        remove_exception_process=lambda jid: None,
        fire_event=scheduler.handle_event,
    )
    engine.new_context = FLContextManager(engine=engine).new_context
    monkeypatch.setattr(job_runner, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda _: runner.stop()))
    runner._job_complete_process(engine)
    assert not scheduler.scheduled_jobs
    assert manager.get_job(job_id, ctx).meta[JobMetaKey.STATUS] == RunStatus.FINISHED_COMPLETED
    assert runner._client_cleanup_deadlines[job_id] == 60.0

    module = JobCommandModule()
    before = _Connection(engine, job_id)
    module.get_job_resources(before, ["get_job_resources", job_id])
    assert before.dicts[0][0]["resource_summary"]["participants"][0]["status"] == "missing"
    monkeypatch.setattr(module, "_is_resource_job_authorized", lambda *_: True)
    previous_study = _Connection(engine, job_id)
    module.get_study_resources(previous_study, ["get_study_resources"])
    assert previous_study.dicts[0][0]["totals"]["resource_utilization"]["message_traffic"] == {"status": "unavailable"}

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    report = assemble_participant_summary(
        job_id=job_id,
        participant_name=participant_name,
        child_handoff=_terminal_handoff(
            run_dir,
            seconds=2223.5,
            cpu_units=8,
            memory_bytes=64 * 2**30,
            gpu_count=2,
            sent_bytes=5_000_000,
            received_bytes=3_000_000,
        ),
    )
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.server_state = HotState()
    server.client_manager = SimpleNamespace(
        is_from_authorized_client=lambda token: token == "token-1",
        clients={"token-1": SimpleNamespace(name=participant_name)},
    )
    server.engine = engine
    request = new_cell_message(
        {CellMessageHeaderKeys.TOKEN: "token-1", MessageHeaderKey.ORIGIN: "spoofed-participant"},
        {
            JobOutcomeMsgKey.JOB_ID: job_id,
            JobOutcomeMsgKey.RESOURCE_GENERATION: generation,
            JobOutcomeMsgKey.RESOURCE_REPORT: {"participant_summary": canonical_json_bytes(report)},
        },
    )
    reply = server.process_job_outcome(request)
    assert reply.payload == {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: "accepted"}

    after = _Connection(engine, job_id)
    module.get_job_resources(after, ["get_job_resources", job_id, "--site", participant_name])
    result = after.dicts[0][0]
    assert result["participant_summary"] == report
    assert result["job_name"] == "hello-pt"
    assert "GPU" in render_job_resources(result["resource_summary"], result["participant_summary"])
    totals = sum_job_totals(result["resource_summary"]["participants"])
    assert totals["resource_time"]["cpu"]["unit_seconds"] == 17788
    study = _Connection(engine, job_id)
    module.get_study_resources(study, ["get_study_resources"])
    assert study.dicts[0][0]["jobs"][0]["totals"] == totals

    assert manager.get_job(job_id, ctx).meta[JobMetaKey.STATUS] == RunStatus.FINISHED_COMPLETED
    assert store.get_data(manager.job_uri(job_id), WORKSPACE) == workspace_bytes
