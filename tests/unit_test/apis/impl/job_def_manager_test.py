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
import os
import shutil
import tempfile
import unittest
import zipfile
from unittest import mock

from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus, job_from_meta
from nvflare.apis.storage import OUTPUTS, WORKSPACE, StorageException, StorageSpec
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage, _read
from nvflare.fuel.utils.zip_utils import zip_directory_to_bytes
from nvflare.private.fed.server.job_meta_validator import JobMetaValidator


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

    def test_scan_skips_job_deleted_after_listing(self):
        # A queued job can be deleted between list_objects and the per-job get_meta
        # read (an ordinary admin delete_job). The scan must skip the vanished job
        # instead of letting StorageException abort the whole pass, which would stop
        # job scheduling until the server restarts.
        store = mock.MagicMock()
        store.list_objects.return_value = ["root/job-a", "root/job-b"]

        def get_meta(uri):
            if uri.endswith("job-a"):
                raise StorageException("object root/job-a does not exist")
            return {"some": "meta"}

        store.get_meta.side_effect = get_meta
        # The scan re-checks the store to tell a genuinely vanished job apart from
        # a meta file that exists but can't be read. job-a is gone; job-b is intact.
        store.object_exists.side_effect = lambda uri: not uri.endswith("job-a")

        scanned = []
        job_filter = mock.MagicMock()

        def filter_job(info):
            scanned.append(info.job_id)
            return True

        job_filter.filter_job.side_effect = filter_job

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            self.job_manager._scan(job_filter, self.fl_ctx)

        assert scanned == ["job-b"]

    def test_scan_skips_job_deleted_after_existence_check(self):
        # A job can vanish in the window between get_meta's own existence check and
        # the meta read, which surfaces as a read failure ("failed to read content")
        # rather than an absence. The scan must still recognize the job as gone and
        # skip it instead of letting the read error stop the scheduling thread.
        store = mock.MagicMock()
        store.list_objects.return_value = ["root/job-a", "root/job-b"]

        def get_meta(uri):
            if uri.endswith("job-a"):
                raise StorageException("failed to read content: [Errno 2] No such file or directory: 'meta'")
            return {"some": "meta"}

        store.get_meta.side_effect = get_meta
        # job-a is gone by the time the scan re-checks; job-b is still intact.
        store.object_exists.side_effect = lambda uri: not uri.endswith("job-a")

        scanned = []
        job_filter = mock.MagicMock()

        def filter_job(info):
            scanned.append(info.job_id)
            return True

        job_filter.filter_job.side_effect = filter_job

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            self.job_manager._scan(job_filter, self.fl_ctx)

        assert scanned == ["job-b"]

    def test_scan_skips_job_whose_meta_file_is_deleted_on_disk(self):
        # End-to-end over the real FilesystemStorage, reproducing a job deleted in
        # the window after the scan lists the store but before get_meta reads the
        # meta file: the read fails ("failed to read content"), yet object_exists
        # reports the job gone, so the scan skips it instead of aborting the pass.
        # The deletion happens during the read (not before listing) because
        # list_objects only returns jobs that still have a meta file.
        base_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base_dir, ignore_errors=True)
        uri_root = os.path.join(base_dir, "jobs")
        os.makedirs(uri_root, exist_ok=True)
        # Point the job manager at the same uri_root the store serves so job uris
        # resolve inside it (production keeps these aligned).
        self.job_manager.uri_root = uri_root
        store = FilesystemStorage(root_dir=base_dir, uri_root=uri_root)
        job_id = "job-abc"
        job_uri = os.path.join(uri_root, job_id)
        store.create_object(job_uri, b"job-data", {"some": "meta"})
        meta_path = os.path.join(store._object_path(job_uri), "meta")

        read_attempts = []

        def get_meta_deleting_meta(uri):
            # Delete the meta file the moment the scan asks for it, landing the
            # job in the window between listing and reading. Delegate to the real
            # read afterwards so the failure is the genuine one the scan must skip.
            if uri.endswith(job_id):
                os.remove(meta_path)
            read_attempts.append(uri)
            return _read(os.path.join(store._object_path(uri), "meta"))

        scanned = []
        job_filter = mock.MagicMock()

        def filter_job(info):
            scanned.append(info.job_id)
            return True

        job_filter.filter_job.side_effect = filter_job

        with mock.patch.object(store, "get_meta", side_effect=get_meta_deleting_meta):
            with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
                self.job_manager._scan(job_filter, self.fl_ctx)

        # The failing read was genuinely reached, and the job was skipped, not scanned.
        assert read_attempts, "scan never attempted the meta read"
        assert job_id not in scanned

    def test_scan_propagates_read_failure_when_presence_check_unsupported(self):
        # A custom store that doesn't implement object_exists (the base raises
        # NotImplementedError) can't tell a vanished job from an unreadable one.
        # The scan must then keep the prior fail-closed behavior and surface the
        # read error instead of dropping the job on the strength of a missing check.
        store = mock.MagicMock(spec=StorageSpec)
        store.list_objects.return_value = ["root/job-a"]
        store.get_meta.side_effect = StorageException("failed to read content: [Errno 2] No such file or directory: 'meta'")
        store.object_exists.side_effect = NotImplementedError(
            "authoritative object presence is not supported by this storage provider"
        )

        job_filter = mock.MagicMock()

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            with self.assertRaises(StorageException):
                self.job_manager._scan(job_filter, self.fl_ctx)

        job_filter.filter_job.assert_not_called()

    def test_scan_propagates_unreadable_meta(self):
        # A meta file that exists but can't be read is a different failure from a
        # vanished job. It must propagate so destructive callers (e.g. study removal,
        # which counts jobs as a delete guard) fail closed instead of mistaking an
        # unreadable job for an absent one and deleting around it.
        store = mock.MagicMock()
        store.list_objects.return_value = ["root/job-a"]

        def get_meta(uri):
            raise StorageException("failed to read content: [Errno 13] Permission denied: 'meta'")

        store.get_meta.side_effect = get_meta

        job_filter = mock.MagicMock()

        with mock.patch.object(self.job_manager, "_get_job_store", return_value=store):
            with self.assertRaises(StorageException):
                self.job_manager._scan(job_filter, self.fl_ctx)

        job_filter.filter_job.assert_not_called()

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
