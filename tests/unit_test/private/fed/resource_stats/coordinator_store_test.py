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

"""Exercise durable report receipt through the filesystem job store."""

import threading
from copy import deepcopy

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.storage import RESOURCE_STATS, StorageException
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.private.fed.resource_stats import coordinator
from nvflare.private.fed.resource_stats.measurements import canonical_json_bytes
from tests.resource_stats_report_test_utils import _participant_summary
from tests.timing_utils import ObservedLock, ThreadGroup


@pytest.fixture
def job_store(tmp_path, monkeypatch):
    storage = FilesystemStorage()
    monkeypatch.setattr(SimpleJobDefManager, "_get_job_store", lambda self, ctx: storage)
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    ctx = FLContext()
    job_id = manager.create({}, b"test job", ctx)[JobMetaKey.JOB_ID]
    return manager, storage, job_id, ctx


def _report(job_id, site, cpu_seconds=1.5):
    report = _participant_summary(job_id, site)
    report["resource_utilization"]["cpu_consumed"]["cpu_seconds"] = cpu_seconds
    return {"participant_summary": canonical_json_bytes(report)}


def test_report_commit_survives_restart_and_retries(job_store):
    manager, storage, job_id, ctx = job_store
    manager.start_resource_run(job_id, "epoch", ["site-1", "site-2"], ctx, disabled_names=["site-2"])
    report = _report(job_id, "site-1")
    assert manager.accept_resource_report(job_id, "epoch", "site-1", report, ctx) == "accepted"
    summary = manager.get_resource_summary(job_id, ctx)
    participants = summary["participants"]
    assert participants[0]["participant_name"] == "site-1"
    assert participants[1]["status"] == "disabled"
    assert participants[2]["status"] == "missing"

    restarted = SimpleJobDefManager(uri_root=manager.uri_root)
    assert restarted.get_resource_generation(job_id, ctx) == "epoch"
    assert restarted.accept_resource_report(job_id, "epoch", "site-1", report, ctx) == "duplicate"
    assert restarted.accept_resource_report(job_id, "epoch", "site-1", _report(job_id, "site-1", 2), ctx) == "conflict"
    assert restarted.accept_resource_report(job_id, "epoch", "site-2", _report(job_id, "site-2"), ctx) == "not_expected"
    assert restarted.get_resource_summary(job_id, ctx) == summary
    assert not any(component.startswith(RESOURCE_STATS) for component in restarted.list_components(job_id, ctx))
    with pytest.raises(StorageException, match="private"):
        restarted.get_storage_component(job_id, coordinator.report_component("site-1"), ctx)

    clone = restarted.clone(job_id, {JobMetaKey.RESOURCE_GENERATION: "untrusted"}, ctx)
    assert JobMetaKey.RESOURCE_GENERATION not in clone
    assert restarted.get_resource_generation(clone[JobMetaKey.JOB_ID], ctx) is None


def test_wrong_generation_and_sender_cannot_write_report(job_store):
    manager, _, job_id, ctx = job_store
    manager.start_resource_run(job_id, "prior", ["site-1"], ctx)
    site_report = _report(job_id, "site-1")
    assert manager.accept_resource_report(job_id, "prior", "site-1", site_report, ctx) == "accepted"
    manager.start_resource_run(job_id, "current", ["site-1"], ctx)
    assert manager.accept_resource_report(job_id, "prior", "site-1", site_report, ctx) == "not_expected"
    assert manager.accept_resource_report(job_id, "current", "site-2", site_report, ctx) == "not_expected"
    assert manager.get_resource_summary(job_id, ctx)["participants"][0]["status"] == "missing"

    wrong_identity = _report(job_id, "site-2")
    assert manager.accept_resource_report(job_id, "current", "site-1", wrong_identity, ctx) == "invalid"
    assert manager.get_resource_summary(job_id, ctx)["participants"][0]["status"] == "invalid"
    assert manager.accept_resource_report(job_id, "current", "site-1", site_report, ctx) == "accepted"
    assert "status" not in manager.get_resource_summary(job_id, ctx)["participants"][0]


def test_interrupted_manifest_write_can_retry(job_store, monkeypatch):
    manager, store, job_id, ctx = job_store
    manager.start_resource_run(job_id, "epoch", ["site-1"], ctx)
    report = _report(job_id, "site-1")
    update = store.update_object

    def interrupted(uri, data, component):
        if component == RESOURCE_STATS:
            raise StorageException("manifest commit interrupted")
        return update(uri, data, component)

    with monkeypatch.context() as patch:
        patch.setattr(store, "update_object", interrupted)
        with pytest.raises(StorageException, match="interrupted"):
            manager.accept_resource_report(job_id, "epoch", "site-1", report, ctx)
    restarted = SimpleJobDefManager(uri_root=manager.uri_root)
    assert restarted.get_resource_summary(job_id, ctx)["participants"][0]["status"] == "missing"
    assert restarted.accept_resource_report(job_id, "epoch", "site-1", report, ctx) == "accepted"


def test_budget_includes_roster_and_preserves_accepted_reports(job_store, monkeypatch):
    manager, _, job_id, ctx = job_store
    manager.start_resource_run(job_id, "epoch", ["site-1", "site-2"], ctx)
    assert manager.accept_resource_report(job_id, "epoch", "site-1", _report(job_id, "site-1"), ctx) == "accepted"
    current = manager.get_resource_summary(job_id, ctx)
    # The next report would be valid in isolation. Its composed entry needs more
    # space than the gap it would replace.
    reserved = deepcopy(current)
    for entry in reserved["participants"][1:]:
        entry.update(status="invalid", received_at="9999-12-31T23:59:59.999999Z")
    monkeypatch.setattr(coordinator, "MAX_RESOURCE_SUMMARY_BYTES", len(canonical_json_bytes(reserved)))
    assert manager.accept_resource_report(job_id, "epoch", "site-2", _report(job_id, "site-2"), ctx) == "too_large"
    assert manager.get_resource_summary(job_id, ctx) == current


def test_deletion_waits_for_commit_and_late_reports_cannot_recreate_job(job_store, monkeypatch):
    manager, store, job_id, ctx = job_store
    manager.start_resource_run(job_id, "epoch", ["site-1"], ctx)
    uri = manager.job_uri(job_id)
    lock = ObservedLock()
    manager._resource_reports._locks[uri] = lock
    entered, release = threading.Event(), threading.Event()
    update = store.update_object

    def blocked_slot(uri, data, component):
        if component == coordinator.report_component("site-1"):
            entered.set()
            release.wait()
        return update(uri, data, component)

    monkeypatch.setattr(store, "update_object", blocked_slot)
    results = []

    def accept():
        results.append(manager.accept_resource_report(job_id, "epoch", "site-1", _report(job_id, "site-1"), ctx))

    with ThreadGroup(release) as threads:
        threads.start(accept)
        assert entered.wait(2)
        threads.start(manager.delete, job_id, ctx)
        assert lock.blocked.wait(2)
        assert store.object_exists(uri)

    assert results == ["accepted"]
    assert not store.object_exists(uri)
    accept()
    assert results[-1] == "not_expected"
    assert not store.object_exists(uri)
