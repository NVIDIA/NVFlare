# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

import datetime
import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from unittest import mock

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl import job_def_manager as subject
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus, job_from_meta, new_job_id
from nvflare.apis.storage import OUTPUTS, WORKSPACE, StorageException, StorageSpec
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.fuel.utils.zip_utils import zip_directory_to_bytes
from nvflare.private.fed.server.job_meta_validator import JobMetaValidator
from tests.timing_utils import ManualClock


class TestJobManager(unittest.TestCase):
    def setUp(self) -> None:
        dir_path = os.path.dirname(os.path.realpath(__file__))
        self.uri_root = tempfile.mkdtemp()
        self.data_folder = os.path.join(dir_path, "../../data/jobs")
        self.job_manager = SimpleJobDefManager(uri_root=self.uri_root)
        self.fl_ctx = FLContext()

    def tearDown(self) -> None:
        shutil.rmtree(self.uri_root)

    def test_create_job(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            data, meta = self._create_job()
            content = self.job_manager.get_content(meta, self.fl_ctx)
            assert content == data

    def test_authoritative_job_presence(self):
        with mock.patch.object(self.job_manager, "_get_job_store", return_value=FilesystemStorage()):
            _, meta = self._create_job()
            job_id = meta[JobMetaKey.JOB_ID.value]
            assert self.job_manager.job_exists(job_id, self.fl_ctx) is True
            self.job_manager.delete(job_id, self.fl_ctx)
            assert self.job_manager.job_exists(job_id, self.fl_ctx) is False

    def test_job_presence_propagates_storage_permission_failure(self):
        with mock.patch.object(self.job_manager, "_get_job_store", return_value=FilesystemStorage()):
            _, meta = self._create_job()
            with mock.patch("nvflare.app_common.storages.filesystem_storage.os.stat", side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    self.job_manager.job_exists(meta[JobMetaKey.JOB_ID.value], self.fl_ctx)

    def test_get_app_rejects_stored_config_alias(self):
        data = io.BytesIO(zip_directory_to_bytes(self.data_folder, "valid_job"))
        with zipfile.ZipFile(data, "a") as archive:
            archive.writestr("valid_job/sag/config/./config_fed_server.json", '{"flower_app_path":"local/app"}')

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=FilesystemStorage()):
            meta = self.job_manager.create({JobMetaKey.JOB_FOLDER_NAME: "valid_job"}, data.getvalue(), self.fl_ctx)
            with self.assertRaisesRegex(ValueError, "zip entry"):
                self.job_manager.get_app(job_from_meta(meta), "sag", self.fl_ctx)

    def test_get_app_rejects_escaping_job_folder_name(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            _, meta = self._create_job()
            meta[JobMetaKey.JOB_FOLDER_NAME.value] = "../../outside"
            with self.assertRaisesRegex(ValueError, "job folder.*escapes"):
                self.job_manager.get_app(job_from_meta(meta), "sag", self.fl_ctx)

    def _create_job(self):
        data = zip_directory_to_bytes(self.data_folder, "valid_job")
        folder_name = "valid_job"
        job_validator = JobMetaValidator()
        valid, error, meta = job_validator.validate(folder_name, data)
        meta = self.job_manager.create(meta, data, self.fl_ctx)
        return data, meta

    def test_save_workspace(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            data, meta = self._create_job()
            job_id = meta.get(JobMetaKey.JOB_ID)
            self.job_manager.save_workspace(job_id, data, self.fl_ctx)
            result = self.job_manager.get_storage_component(job_id, WORKSPACE, self.fl_ctx)
            assert result == data

    def test_save_job_outputs_stores_the_outputs_folder_as_its_own_archive(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            data, meta = self._create_job()
            job_id = meta.get(JobMetaKey.JOB_ID)
            staging = os.path.join(self.uri_root, "staging")
            os.makedirs(os.path.join(staging, "app_server"))
            with open(os.path.join(staging, "app_server", "FL_global_model.pt"), "wb") as f:
                f.write(b"model")

            assert self.job_manager.save_job_outputs(job_id, [staging], self.fl_ctx)

            archive = self.job_manager.get_storage_component(job_id, OUTPUTS, self.fl_ctx)
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                assert [n for n in z.namelist() if not n.endswith("/")] == ["app_server/FL_global_model.pt"]

    def test_outputs_is_a_valid_storage_component(self):
        assert StorageSpec.is_valid_component(OUTPUTS)

    def test_create_rejects_traversing_job_id(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            meta = {JobMetaKey.JOB_ID.value: "../outside"}
            with self.assertRaises(ValueError):
                self.job_manager.create(meta, b"data", self.fl_ctx)

    def test_create_does_not_overwrite_existing_job_id(self):
        with mock.patch("nvflare.apis.impl.job_def_manager.SimpleJobDefManager._get_job_store") as mock_store:
            mock_store.return_value = FilesystemStorage()

            data, meta = self._create_job()
            with self.assertRaises(StorageException):
                self.job_manager.create(dict(meta), b"replacement", self.fl_ctx)

            content = self.job_manager.get_content(meta, self.fl_ctx)
            assert content == data

    def test_set_running_status_records_canonical_start_time(self):
        store = mock.MagicMock()

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            self.job_manager.set_status("job-1", RunStatus.RUNNING, self.fl_ctx)

        meta = store.update_meta.call_args.kwargs["meta"]
        start_time = datetime.datetime.fromisoformat(meta[JobMetaKey.START_TIME.value])
        assert start_time.tzinfo is not None
        assert start_time.utcoffset() == datetime.timedelta(0)

    def test_set_abnormal_status_records_duration_from_canonical_start(self):
        store = mock.MagicMock()
        end_time = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
        start_time = end_time - datetime.timedelta(seconds=1)
        store.get_meta.return_value = {JobMetaKey.START_TIME.value: start_time.isoformat()}

        with (
            mock.patch.object(self.job_manager, "_get_job_store", return_value=store),
            mock.patch("nvflare.apis.impl.job_def_manager.datetime") as clock,
        ):
            clock.datetime.fromisoformat.side_effect = datetime.datetime.fromisoformat
            # Honor tz like the real clock so naive/aware mixing still raises.
            clock.datetime.now.side_effect = lambda tz=None: (
                end_time.astimezone(tz) if tz else end_time.replace(tzinfo=None)
            )
            clock.timezone.utc = datetime.timezone.utc
            self.job_manager.set_status("job-1", RunStatus.FINISHED_ABNORMAL, self.fl_ctx)

        meta = store.update_meta.call_args.kwargs["meta"]
        duration = datetime.timedelta(seconds=float(meta[JobMetaKey.DURATION.value].split(":")[-1]))
        assert duration == datetime.timedelta(seconds=1)

    def test_set_abnormal_status_records_duration(self):
        store = mock.MagicMock()
        start_time = datetime.datetime.now() - datetime.timedelta(seconds=1)
        store.get_meta.return_value = {JobMetaKey.START_TIME.value: str(start_time)}

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            self.job_manager.set_status("job-1", RunStatus.FINISHED_ABNORMAL, self.fl_ctx)

        meta = store.update_meta.call_args.kwargs["meta"]
        assert meta[JobMetaKey.STATUS.value] == RunStatus.FINISHED_ABNORMAL.value
        assert JobMetaKey.DURATION.value in meta

    def test_set_abnormal_status_without_start_time(self):
        store = mock.MagicMock()
        store.get_meta.return_value = {}

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            self.job_manager.set_status("job-1", RunStatus.FINISHED_ABNORMAL, self.fl_ctx)

        meta = store.update_meta.call_args.kwargs["meta"]
        assert meta == {JobMetaKey.STATUS.value: RunStatus.FINISHED_ABNORMAL.value}

    def test_scan_skips_job_deleted_before_meta_read(self):
        store = mock.MagicMock()
        store.list_objects.return_value = ["jobs/gone", "jobs/valid"]
        valid_meta = {
            JobMetaKey.JOB_ID.value: "valid",
            JobMetaKey.JOB_NAME.value: "valid_job",
            JobMetaKey.STATUS.value: RunStatus.SUBMITTED.value,
            JobMetaKey.MIN_CLIENTS.value: 1,
            JobMetaKey.MANDATORY_CLIENTS.value: [],
            JobMetaKey.RESOURCE_SPEC.value: {},
            JobMetaKey.DEPLOY_MAP.value: {"app": ["@ALL"]},
            JobMetaKey.SUBMIT_TIME.value: 0.0,
        }
        store.get_meta.side_effect = [
            StorageException("object jobs/gone does not exist"),
            valid_meta,
        ]
        store.object_exists.return_value = False

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            self.job_manager.log_debug = mock.MagicMock()
            jobs = self.job_manager.get_jobs_to_schedule(self.fl_ctx)

        assert [job.job_id for job in jobs] == ["valid"]

    def test_scheduling_scan_skips_storage_error_when_job_still_exists(self):
        store = mock.MagicMock()
        store.list_objects.return_value = ["jobs/corrupt"]
        store.get_meta.side_effect = StorageException("permission denied")
        store.object_exists.return_value = True

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            assert self.job_manager.get_jobs_to_schedule(self.fl_ctx) == []
            store.object_exists.assert_not_called()

    def test_get_all_jobs_raises_when_listed_job_is_incomplete(self):
        store = mock.MagicMock()
        store.list_objects.return_value = ["jobs/incomplete"]
        store.get_meta.side_effect = StorageException("missing metadata")
        # Even if object_exists returns False (e.g., archive missing while study meta remains),
        # non-scheduling scans must still surface the storage error.
        store.object_exists.return_value = False

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            with self.assertRaises(StorageException):
                self.job_manager.get_all_jobs(self.fl_ctx)

    def test_scheduling_scan_does_not_require_object_exists(self):
        store = mock.MagicMock()
        store.list_objects.return_value = ["jobs/unreadable"]
        store.get_meta.side_effect = StorageException("read failed")
        store.object_exists.side_effect = NotImplementedError()

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            assert self.job_manager.get_jobs_to_schedule(self.fl_ctx) == []
            store.object_exists.assert_not_called()

    def test_scan_warning_uses_secure_format_exception(self):
        store = mock.MagicMock()
        store.list_objects.return_value = ["jobs/gone"]
        err = StorageException("sensitive raw storage path /tmp/secret")
        store.get_meta.side_effect = err
        store.object_exists.return_value = False

        with (
            mock.patch.object(self.job_manager, "_get_job_store", return_value=store),
            mock.patch(
                "nvflare.apis.impl.job_def_manager.secure_format_exception",
                return_value="REDACTED",
            ) as mock_fmt,
        ):
            self.job_manager.log_warning = mock.MagicMock()
            jobs = self.job_manager.get_jobs_to_schedule(self.fl_ctx)

        assert jobs == []
        mock_fmt.assert_called_once_with(err)
        logged_msg = self.job_manager.log_warning.call_args[0][1]
        assert "REDACTED" in logged_msg
        assert "sensitive raw storage path" not in logged_msg


@pytest.fixture
def filesystem_job_scan(tmp_path, monkeypatch):
    store = FilesystemStorage(root_dir=str(tmp_path), uri_root="/")
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    manager.uri_root = "jobs"
    monkeypatch.setattr(manager, "_get_job_store", lambda ctx: store)
    manager.log_warning = mock.Mock()
    bad, good = new_job_id(), new_job_id()
    for jid in (bad, good):
        store.create_object(
            f"jobs/{jid}",
            b"data",
            {
                JobMetaKey.JOB_ID.value: jid,
                JobMetaKey.STATUS.value: RunStatus.SUBMITTED.value,
            },
        )
    return manager, store, bad, good


# What an admin listing does with the damaged record.
_FAILS, _OMITS, _LISTS = "fails", "omits", "lists"


@pytest.mark.parametrize(
    "corrupt_meta, listing",
    [
        ("{not json", _FAILS),
        ("[1]", _FAILS),
        ("[]", _OMITS),
        ("123", _FAILS),
        ("null", _OMITS),
        ("{}", _OMITS),
        (json.dumps("not a literal"), _FAILS),
        (json.dumps({"status": RunStatus.SUBMITTED.value}), _LISTS),
        (json.dumps({"status": RunStatus.SUBMITTED.value, "job_id": ""}), _LISTS),
        (json.dumps({"status": RunStatus.SUBMITTED.value, "job_id": []}), _LISTS),
        (json.dumps({"status": RunStatus.SUBMITTED.value, "job_id": "other-job"}), _LISTS),
        (json.dumps({"status": RunStatus.FINISHED_COMPLETED.value, "job_id": "other-job"}), _LISTS),
    ],
)
def test_real_storage_corrupt_job_does_not_hide_healthy_job(tmp_path, filesystem_job_scan, corrupt_meta, listing):
    manager, store, bad, good = filesystem_job_scan
    (tmp_path / "jobs" / bad / "meta").write_text(corrupt_meta)

    for _ in range(3):
        assert [job.job_id for job in manager.get_jobs_to_schedule(FLContext())] == [good]
    manager.log_warning.assert_called_once()
    assert not (tmp_path / "jobs" / bad / "scheduled").exists()
    # Unreadable metadata fails an admin listing. A readable record with a wrong job ID must not:
    # administrators need the listing to find it.
    statuses = [RunStatus.SUBMITTED, RunStatus.FINISHED_COMPLETED]
    for list_jobs in (
        lambda: manager.get_all_jobs(FLContext()),
        lambda: manager.get_jobs_by_status(statuses, FLContext()),
        lambda: manager.get_jobs_waiting_for_review("reviewer", FLContext()),
    ):
        if listing == _FAILS:
            with pytest.raises((ValueError, SyntaxError, AttributeError)):
                list_jobs()
        else:
            jobs = list_jobs()
            assert good in [job.job_id for job in jobs]
            assert len(jobs) == (2 if listing == _LISTS else 1)


def test_unknown_status_is_not_tagged_and_can_be_scheduled_after_repair(filesystem_job_scan):
    manager, store, bad, good = filesystem_job_scan
    uri = manager.job_uri(bad)
    store.update_meta(uri, {"status": "unknown"}, replace=False)
    assert [job.job_id for job in manager.get_jobs_to_schedule(FLContext())] == [good]
    store.update_meta(uri, {"status": RunStatus.SUBMITTED.value}, replace=False)
    assert {job.job_id for job in manager.get_jobs_to_schedule(FLContext())} == {bad, good}


@pytest.mark.parametrize("failure", [StorageException("read denied"), OSError("tag denied")])
def test_scheduling_scan_isolates_read_and_tag_failures(filesystem_job_scan, monkeypatch, failure):
    manager, store, bad, good = filesystem_job_scan
    if isinstance(failure, StorageException):
        get_meta = store.get_meta

        def read(uri):
            if uri.endswith(bad):
                raise failure
            return get_meta(uri)

        monkeypatch.setattr(store, "get_meta", read)
    else:
        store.update_meta(f"jobs/{bad}", {JobMetaKey.STATUS.value: RunStatus.FINISHED_COMPLETED.value}, replace=False)
        tag_object = store.tag_object

        def tag(uri, tag):
            if uri.endswith(bad):
                raise failure
            return tag_object(uri, tag)

        monkeypatch.setattr(store, "tag_object", tag)

    assert [job.job_id for job in manager.get_jobs_to_schedule(FLContext())] == [good]
    manager.log_warning.assert_called_once()
    assert bad in manager._unreadable_job_warn_times


def test_scan_warning_throttle_recovery_and_deletion(tmp_path, filesystem_job_scan, monkeypatch):
    manager, store, bad, good = filesystem_job_scan
    clock = ManualClock(now=0)
    monkeypatch.setattr(subject, "time", clock)
    meta_file = tmp_path / "jobs" / bad / "meta"
    original_meta = meta_file.read_bytes()
    meta_file.write_text("null")
    ctx = FLContext()
    for advance in (0, 59, 1):
        clock.advance(advance)
        assert [job.job_id for job in manager.get_jobs_to_schedule(ctx)] == [good]
    assert manager.log_warning.call_count == 2
    meta_file.write_bytes(original_meta)
    assert {job.job_id for job in manager.get_jobs_to_schedule(ctx)} == {bad, good}
    assert not manager._unreadable_job_warn_times
    meta_file.write_text("null")
    manager.get_jobs_to_schedule(ctx)
    assert manager.log_warning.call_count == 3
    store.delete_object(f"jobs/{bad}")
    manager.get_jobs_to_schedule(ctx)
    assert not manager._unreadable_job_warn_times
    store.delete_object(f"jobs/{good}")
    assert manager.get_jobs_to_schedule(ctx) == []


def test_store_listing_failure_is_not_silently_skipped(filesystem_job_scan, monkeypatch):
    manager, store, _, _ = filesystem_job_scan
    monkeypatch.setattr(store, "list_objects", mock.Mock(side_effect=StorageException("store unavailable")))
    with pytest.raises(StorageException, match="store unavailable"):
        manager.get_jobs_to_schedule(FLContext())
