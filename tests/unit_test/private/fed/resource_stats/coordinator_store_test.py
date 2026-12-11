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

"""Exercise report receipt and queries through the filesystem job store."""

import io
import threading
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.job_def_manager_spec import JobDefManagerSpec
from nvflare.apis.storage import OUTPUTS, RESOURCE_STATS, WORKSPACE, StorageException, StorageSpec
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.private.fed.resource_stats import archive_reader, coordinator
from nvflare.private.fed.resource_stats.archive_reader import read_job_resource_summary
from nvflare.private.fed.resource_stats.measurements import canonical_json_bytes
from tests.resource_stats_report_test_utils import _participant_summary, _resource_summary
from tests.timing_utils import ObservedLock, ThreadGroup


@pytest.fixture
def job_store(tmp_path, monkeypatch):
    storage = FilesystemStorage()
    monkeypatch.setattr(SimpleJobDefManager, "_get_job_store", lambda self, ctx: storage)
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    ctx = FLContext()
    job_id = manager.create({JobMetaKey.JOB_ID.value: "job-1"}, b"test job", ctx)[JobMetaKey.JOB_ID]
    return manager, storage, job_id, ctx


def _report(job_id, site, cpu_seconds=1.5):
    report = _participant_summary(job_id, site)
    report["resource_utilization"]["cpu_consumed"]["cpu_seconds"] = cpu_seconds
    return canonical_json_bytes(report)


def _archive(*summaries):
    with io.BytesIO() as stream:
        with ZipFile(stream, "w") as archive:
            for summary in summaries:
                archive.writestr(archive_reader.RESOURCE_SUMMARY_MEMBER, summary)
        return stream.getvalue()


@pytest.mark.parametrize(
    ("workspace_summary", "outputs_stored", "outputs_present", "staged"),
    [
        (True, True, True, [WORKSPACE]),
        (False, True, True, [WORKSPACE, OUTPUTS]),
        (False, False, True, [WORKSPACE]),
        (False, True, False, [WORKSPACE]),
    ],
)
def test_archive_only_job_queries(job_store, monkeypatch, workspace_summary, outputs_stored, outputs_present, staged):
    manager, store, job_id, ctx = job_store
    monkeypatch.setattr(SimpleJobDefManager, "get_resource_summary", JobDefManagerSpec.get_resource_summary)
    summary = _resource_summary(job_id)
    stored_report = _archive(canonical_json_bytes(summary))
    manager.save_workspace(job_id, stored_report if workspace_summary else _archive(), ctx)
    if outputs_present:
        store.update_object(manager.job_uri(job_id), stored_report, OUTPUTS)
    meta = {JobMetaKey.JOB_OUTPUTS_STORED.value: outputs_stored}
    manager.update_meta(job_id, meta, ctx)
    stage = Mock(wraps=store.get_data_for_download)
    monkeypatch.setattr(store, "get_data_for_download", stage)

    if workspace_summary or (outputs_stored and outputs_present):
        result = read_job_resource_summary(manager, job_id, meta, ctx)
        assert result == summary
        assert coordinator.project_participant(result, "site-1") == _participant_summary(job_id)
    else:
        with pytest.raises(StorageException, match="unavailable"):
            read_job_resource_summary(manager, job_id, meta, ctx)
    assert [call.args[1] for call in stage.call_args_list] == staged
    assert all(not Path(call.args[2]).parent.exists() for call in stage.call_args_list)


@pytest.mark.parametrize("corruption", ["invalid", "wrong-job", "duplicate", "metadata-size", "member-size"])
def test_invalid_workspace_does_not_fall_back_to_outputs(job_store, monkeypatch, corruption):
    manager, store, job_id, ctx = job_store
    valid = canonical_json_bytes(_resource_summary(job_id))
    if corruption == "duplicate":
        with pytest.warns(UserWarning, match="Duplicate name"):
            workspace = _archive(valid, valid)
    else:
        data = canonical_json_bytes(_resource_summary("another-job")) if corruption == "wrong-job" else valid
        workspace = _archive(b"invalid" if corruption == "invalid" else data)
    manager.save_workspace(job_id, workspace, ctx)
    store.update_object(manager.job_uri(job_id), _archive(valid), OUTPUTS)
    manager.update_meta(job_id, {JobMetaKey.JOB_OUTPUTS_STORED.value: True}, ctx)
    if corruption == "metadata-size":
        monkeypatch.setattr(archive_reader, "_MAX_ZIP_METADATA_BYTES", 64)
    if corruption == "member-size":
        monkeypatch.setattr(archive_reader, "MAX_RESOURCE_SUMMARY_BYTES", 64)
    stage = Mock(wraps=store.get_data_for_download)
    monkeypatch.setattr(store, "get_data_for_download", stage)

    with pytest.raises(ValueError):
        read_job_resource_summary(manager, job_id, manager.get_job(job_id, ctx).meta, ctx)
    assert [call.args[1] for call in stage.call_args_list] == [WORKSPACE]


@pytest.mark.parametrize("corruption", ["malformed", "wrong-job", "incomplete"])
def test_current_manifest_never_falls_back_to_workspace(job_store, monkeypatch, corruption):
    manager, store, job_id, ctx = job_store
    manager.save_workspace(job_id, _archive(canonical_json_bytes(_resource_summary(job_id))), ctx)
    data = (
        b"invalid"
        if corruption == "malformed"
        else canonical_json_bytes({"job_id": "another-job" if corruption == "wrong-job" else job_id})
    )
    store.update_object(manager.job_uri(job_id), data, RESOURCE_STATS)
    stage = Mock(wraps=store.get_data_for_download)
    monkeypatch.setattr(store, "get_data_for_download", stage)

    with pytest.raises((StorageException, ValueError)):
        read_job_resource_summary(manager, job_id, {}, ctx)
    stage.assert_not_called()


@pytest.mark.parametrize(
    ("value", "replacement"),
    [(b'"site-1"', b'"site-2"'), (b'"client"', b'"server"'), (b'"cpu_seconds": 1.5', b'"cpu_seconds": "x"')],
)
def test_corrupt_stored_report_cannot_use_archive_fallback(job_store, value, replacement):
    manager, store, job_id, ctx = job_store
    manager.save_workspace(job_id, _archive(canonical_json_bytes(_resource_summary(job_id))), ctx)
    manager.start_resource_run(job_id, "epoch", ["site-1"], ctx)
    assert manager.accept_resource_report(job_id, "epoch", "site-1", _report(job_id, "site-1"), ctx) == "accepted"
    uri = manager.job_uri(job_id)
    component = coordinator.report_component("site-1")
    data = store.get_data(uri, component)
    assert value in data and len(value) == len(replacement)
    store.update_object(uri, data.replace(value, replacement, 1), component)

    with pytest.raises(ValueError):
        read_job_resource_summary(manager, job_id, {}, ctx)


def test_saved_report_reads_and_duplicate_retries(job_store, monkeypatch):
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
    update = Mock(wraps=storage.update_object)
    monkeypatch.setattr(storage, "update_object", update)
    assert restarted.accept_resource_report(job_id, "epoch", "site-1", report, ctx) == "duplicate"
    update.assert_not_called()
    assert restarted.accept_resource_report(job_id, "epoch", "site-1", _report(job_id, "site-1", 2), ctx) == "conflict"
    assert restarted.accept_resource_report(job_id, "epoch", "site-2", _report(job_id, "site-2"), ctx) == "not_expected"
    assert restarted.get_resource_summary(job_id, ctx) == summary
    assert not any(component.startswith(RESOURCE_STATS) for component in restarted.list_components(job_id, ctx))
    with pytest.raises(StorageException, match="private"):
        restarted.get_storage_component(job_id, coordinator.report_component("site-1"), ctx)

    clone = restarted.clone(job_id, {JobMetaKey.RESOURCE_GENERATION: "untrusted"}, ctx)
    assert JobMetaKey.RESOURCE_GENERATION not in clone
    assert restarted.get_resource_summary(clone[JobMetaKey.JOB_ID], ctx) is None


def test_reports_work_without_authoritative_presence_check(job_store, monkeypatch):
    manager, store, job_id, ctx = job_store
    object_exists = store.object_exists
    monkeypatch.setattr(FilesystemStorage, "object_exists", StorageSpec.object_exists)

    manager.start_resource_run(job_id, "epoch", ["site-1"], ctx)
    report = _report(job_id, "site-1")
    assert manager.accept_resource_report(job_id, "epoch", "site-1", report, ctx) == "accepted"
    assert coordinator.project_participant(manager.get_resource_summary(job_id, ctx), "site-1") == _participant_summary(
        job_id
    )

    manager.delete(job_id, ctx)
    with pytest.raises(StorageException, match="does not exist"):
        manager.accept_resource_report(job_id, "epoch", "site-1", report, ctx)
    monkeypatch.setattr(store, "list_components_of_object", lambda _: None)
    assert manager.accept_resource_report(job_id, "epoch", "site-1", report, ctx) == "not_expected"
    assert not object_exists(manager.job_uri(job_id))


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
    manager._resource_reports._locks[uri.casefold()] = lock
    # Model a case-insensitive store for the ID alias used by deletion.
    object_path = store._object_path
    alias = job_id.upper()
    alias_uri = manager.job_uri(alias)
    monkeypatch.setattr(store, "_object_path", lambda value: object_path(uri if value == alias_uri else value))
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
        threads.start(manager.delete, alias, ctx)
        assert lock.blocked.wait(2)
        assert store.object_exists(uri)

    assert results == ["accepted"]
    assert not store.object_exists(uri)
    accept()
    assert results[-1] == "not_expected"
    assert not store.object_exists(uri)
