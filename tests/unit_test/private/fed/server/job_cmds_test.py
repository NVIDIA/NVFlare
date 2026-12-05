# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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
import errno
import gc
import io
import shutil
import threading
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import pytest

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    SUBMIT_TOKEN_JOB_DELETED_STATUS,
    FLContextKey,
    ReservedKey,
    ReturnCode,
    ServerCommandKey,
    WorkspaceConstants,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.apis.job_def import JobMetaKey, RunStatus, SubmitRecordKey, SubmitRecordState
from nvflare.apis.shareable import Shareable
from nvflare.apis.storage import StorageException
from nvflare.apis.streaming import StreamContextKey
from nvflare.apis.workspace import Workspace
from nvflare.app_common.logging.constants import client_log_staging_root
from nvflare.app_common.logging.job_log_receiver import JobLogReceiver
from nvflare.app_common.logging.log_staging import ClientLogStaging
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.app_common.streamers.log_streamer import KEY_FILE_NAME
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue
from nvflare.fuel.hci.server.authz import PreAuthzReturnCode
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.lighter.tool_consts import NVFLARE_SUBMITTER_CRT_FILE
from nvflare.private.admin_defs import MsgHeader, error_reply, ok_reply
from nvflare.private.fed.resource_stats.measurements import SCHEMA_VERSION, canonical_json_bytes
from nvflare.private.fed.server import cmd_utils as cmd_utils_module
from nvflare.private.fed.server import job_cmds as job_cmds_module
from nvflare.private.fed.server.job_cmds import (
    JobCommandModule,
    _create_get_job_log_cmd_parser,
    _create_list_job_cmd_parser,
)
from nvflare.private.fed.server.job_outputs import link_job_outputs
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.message_send import ClientReply
from tests.resource_stats_report_test_utils import _participant_summary, _resource_summary
from tests.timing_utils import ObservedLock, ThreadGroup

TEST_CASES = [
    (
        ["-d", "-u", "12345", "-n", "hello_", "-m", "3"],
        Namespace(u=True, d=True, job_id="12345", m=3, n="hello_", r=False, submit_token=None),
    ),
    (
        ["12345", "-d", "-u", "-n", "hello_", "-m", "3"],
        Namespace(u=True, d=True, job_id="12345", m=3, n="hello_", r=False, submit_token=None),
    ),
    (
        ["-d", "-u", "-n", "hello_", "-m", "3"],
        Namespace(u=True, d=True, job_id=None, m=3, n="hello_", r=False, submit_token=None),
    ),
    (
        ["-u", "-n", "hello_", "-m", "5"],
        Namespace(u=True, d=False, job_id=None, m=5, n="hello_", r=False, submit_token=None),
    ),
    (["-u"], Namespace(u=True, d=False, job_id=None, m=None, n=None, r=False, submit_token=None)),
    (["-r"], Namespace(u=False, d=False, job_id=None, m=None, n=None, r=True, submit_token=None)),
    (["nvflare"], Namespace(u=False, d=False, job_id="nvflare", m=None, n=None, r=False, submit_token=None)),
]


class TestListJobCmdParser:
    @pytest.mark.parametrize("args, expected_args", TEST_CASES)
    def test_parse_args(self, args: list[str], expected_args):
        parser = _create_list_job_cmd_parser()
        parsed_args = parser.parse_args(args)
        assert parsed_args == expected_args


class TestGetJobLogCmdParser:
    def test_parse_args_defaults_to_server(self):
        parser = _create_get_job_log_cmd_parser()
        parsed_args = parser.parse_args(["job-123"])
        assert parsed_args == Namespace(job_id="job-123", target="server", log_file_name="log.txt", tail_bytes=None)

    def test_parse_args_accepts_target(self):
        parser = _create_get_job_log_cmd_parser()
        parsed_args = parser.parse_args(["job-123", "site-1"])
        assert parsed_args == Namespace(job_id="job-123", target="site-1", log_file_name="log.txt", tail_bytes=None)

    def test_parse_args_accepts_internal_log_file_name(self):
        parser = _create_get_job_log_cmd_parser()
        parsed_args = parser.parse_args(["job-123", "site-1", "log.json"])
        assert parsed_args == Namespace(job_id="job-123", target="site-1", log_file_name="log.json", tail_bytes=None)


class _MockConnection:
    def __init__(self, cmd_props=None, app_ctx=None, props=None):
        self._props = dict(props or {})
        self._props.setdefault(ConnProps.CMD_PROPS, cmd_props)
        self.app_ctx = app_ctx
        self.errors = []
        self.strings = []
        self.successes = []
        self.dicts = []
        self.tables = []
        self.meta = {}

    def get_prop(self, key, default=None):
        return self._props.get(key, default)

    def set_prop(self, key, value):
        self._props[key] = value

    def append_error(self, msg, meta=None):
        self.errors.append((msg, meta))
        if meta:
            self.update_meta(meta)

    def append_string(self, msg, meta=None):
        self.strings.append((msg, meta))

    def append_success(self, msg, meta=None):
        self.successes.append((msg, meta))

    def append_dict(self, data, meta=None):
        self.dicts.append((data, meta))

    def append_table(self, headers, name=None):
        table = _MockTable(headers=headers, name=name)
        self.tables.append(table)
        return table

    def update_meta(self, meta):
        self.meta.update(meta)


class _MockTable:
    def __init__(self, headers, name=None):
        self.headers = headers
        self.name = name
        self.rows = []

    def add_row(self, row, meta=None):
        self.rows.append((row, meta))


class _FakeJobMetaValidator:
    def validate(self, folder_name, zip_file_name):
        assert folder_name == "job_folder"
        assert zip_file_name == "job.zip"
        return True, "", {}


class _FakeJobMetaValidatorFolderOnly:
    def validate(self, folder_name, zip_file_name):
        assert folder_name == "job_folder"
        return True, "", {}


class _FakeJobDefManager:
    def __init__(self):
        self.created_meta = None
        self.cloned_meta = None
        self.content = None

    def create(self, meta, uploaded_content, fl_ctx):
        self.created_meta = dict(meta)
        result = dict(meta)
        result[JobMetaKey.JOB_ID.value] = "new-job-id"
        return result

    def clone(self, from_jid, meta, fl_ctx):
        self.cloned_meta = dict(meta)
        result = dict(meta)
        result[JobMetaKey.JOB_ID.value] = "cloned-job-id"
        return result

    def get_content(self, meta, fl_ctx):
        return self.content


class _FakeSubmitTokenJobDefManager:
    def __init__(self):
        self.create_count = 0
        self.new_record_count = 0
        self.created_metas = []
        self.jobs = {}
        self.records = {}

    def create(self, meta, uploaded_content, fl_ctx):
        self.create_count += 1
        result = dict(meta)
        result[JobMetaKey.JOB_ID.value] = result.get(JobMetaKey.JOB_ID.value) or f"job-{self.create_count}"
        self.created_metas.append(result)
        self.jobs[result[JobMetaKey.JOB_ID.value]] = _FakeListedJob(result)
        return result

    def get_job(self, jid, fl_ctx):
        return self.jobs.get(jid)

    def get_all_jobs(self, fl_ctx):
        return list(self.jobs.values())

    def delete(self, jid, fl_ctx):
        self.jobs.pop(jid, None)

    def mark_submit_records_job_deleted(self, job_id, deleted_by, fl_ctx):
        if isinstance(deleted_by, dict):
            deleted_by_info = {
                "name": deleted_by.get("name", ""),
                "org": deleted_by.get("org", ""),
                "role": deleted_by.get("role", ""),
            }
        else:
            deleted_by_info = {
                "name": getattr(deleted_by, "name", ""),
                "org": getattr(deleted_by, "org", ""),
                "role": getattr(deleted_by, "role", ""),
            }
        updated = []
        for record in self.records.values():
            if record.get(SubmitRecordKey.JOB_ID.value) != job_id:
                continue
            if record.get(SubmitRecordKey.STATE.value) == SubmitRecordState.JOB_DELETED.value:
                continue
            record[SubmitRecordKey.STATE.value] = SubmitRecordState.JOB_DELETED.value
            record[SubmitRecordKey.DELETED_TIME.value] = "2026-04-30T10:00:00-07:00"
            record[SubmitRecordKey.DELETED_BY.value] = deleted_by_info
            updated.append(dict(record))
        return updated

    def _record_key(self, study, submitter, submit_token):
        if isinstance(submitter, dict):
            submitter_key = (
                submitter.get("name", ""),
                submitter.get("org", ""),
                submitter.get("role", ""),
            )
        else:
            submitter_key = (
                getattr(submitter, "name", ""),
                getattr(submitter, "org", ""),
                getattr(submitter, "role", ""),
            )
        return study, submitter_key, submit_token

    def get_submit_record(self, study, submitter, submit_token, fl_ctx):
        return self.records.get(self._record_key(study, submitter, submit_token))

    def new_submit_record(
        self,
        study,
        submitter,
        submit_token,
        job_content_hash,
        job_name="",
        job_folder_name="",
        job_id=None,
        state=SubmitRecordState.CREATING.value,
    ):
        self.new_record_count += 1
        if isinstance(submitter, dict):
            submitter_info = submitter
        else:
            submitter_info = {
                "name": getattr(submitter, "name", ""),
                "org": getattr(submitter, "org", ""),
                "role": getattr(submitter, "role", ""),
            }
        return {
            SubmitRecordKey.SCHEMA_VERSION.value: 1,
            SubmitRecordKey.STATE.value: state,
            SubmitRecordKey.SUBMIT_TOKEN.value: submit_token,
            SubmitRecordKey.JOB_ID.value: job_id or f"reserved-job-{self.new_record_count}",
            SubmitRecordKey.STUDY.value: study,
            SubmitRecordKey.SUBMITTER_NAME.value: submitter_info.get("name", ""),
            SubmitRecordKey.SUBMITTER_ORG.value: submitter_info.get("org", ""),
            SubmitRecordKey.SUBMITTER_ROLE.value: submitter_info.get("role", ""),
            SubmitRecordKey.JOB_NAME.value: job_name,
            SubmitRecordKey.JOB_FOLDER_NAME.value: job_folder_name,
            SubmitRecordKey.JOB_CONTENT_HASH.value: job_content_hash,
            SubmitRecordKey.SUBMIT_TIME.value: "2026-04-29T10:00:00-07:00",
        }

    def create_submit_record(self, record, fl_ctx):
        submitter = {
            "name": record.get(SubmitRecordKey.SUBMITTER_NAME.value, ""),
            "org": record.get(SubmitRecordKey.SUBMITTER_ORG.value, ""),
            "role": record.get(SubmitRecordKey.SUBMITTER_ROLE.value, ""),
        }
        key = self._record_key(
            record[SubmitRecordKey.STUDY.value],
            submitter,
            record[SubmitRecordKey.SUBMIT_TOKEN.value],
        )
        if key in self.records:
            raise RuntimeError("submit record already exists")
        self.records[key] = dict(record)
        return True

    def update_submit_record(self, record, fl_ctx):
        submitter = {
            "name": record.get(SubmitRecordKey.SUBMITTER_NAME.value, ""),
            "org": record.get(SubmitRecordKey.SUBMITTER_ORG.value, ""),
            "role": record.get(SubmitRecordKey.SUBMITTER_ROLE.value, ""),
        }
        self.records[
            self._record_key(record[SubmitRecordKey.STUDY.value], submitter, record[SubmitRecordKey.SUBMIT_TOKEN.value])
        ] = dict(record)
        return dict(record)

    def get_job_by_submit_token(self, study, submitter, submit_token, fl_ctx):
        record = self.get_submit_record(study, submitter, submit_token, fl_ctx)
        if not record:
            return None
        return self.get_job(record.get(SubmitRecordKey.JOB_ID.value), fl_ctx)


class _BrokenSubmitTokenJobDefManager(_FakeSubmitTokenJobDefManager):
    def new_submit_record(self, *args, **kwargs):
        record = super().new_submit_record(*args, **kwargs)
        record.pop(SubmitRecordKey.JOB_ID.value, None)
        return record


class _DelayedVisibleSubmitTokenJobDefManager(_FakeSubmitTokenJobDefManager):
    def __init__(self):
        super().__init__()
        self.get_job_count = 0
        self.visible_job_id = None

    def get_job(self, jid, fl_ctx):
        self.get_job_count += 1
        if self.get_job_count >= 2 and jid == self.visible_job_id:
            return _FakeListedJob({JobMetaKey.JOB_ID.value: jid})
        return None


class _FakeEngine:
    def __init__(self):
        self.job_def_manager = _FakeJobDefManager()
        self.submit_event_meta = None

    def new_context(self):
        from nvflare.apis.fl_context import FLContext

        return FLContext()

    def fire_event(self, event_type, fl_ctx):
        assert event_type == EventType.SUBMIT_JOB
        self.submit_event_meta = dict(fl_ctx.get_prop(FLContextKey.JOB_META, {}))


class _FakeListedJob:
    def __init__(self, meta):
        self.meta = meta
        self.job_id = meta.get(JobMetaKey.JOB_ID.value)


class _FakeListJobDefManager:
    def __init__(self, jobs):
        self.jobs = jobs

    def list_components(self, jid, fl_ctx):
        return []

    def get_all_jobs(self, fl_ctx):
        return self.jobs

    def get_job(self, jid, fl_ctx):
        for job in self.jobs:
            if job.meta.get(JobMetaKey.JOB_ID.value) == jid:
                return job
        return None


class _FakeListEngine:
    def __init__(self, jobs):
        self.job_def_manager = _FakeListJobDefManager(jobs)
        self.resource_query_lock = threading.Lock()

    def new_context(self):
        from nvflare.apis.fl_context import FLContext

        return FLContext()


class _FakeListComponentsJobDefManager:
    def __init__(self, components):
        self.components = components
        self.jid = None

    def list_components(self, jid, fl_ctx):
        self.jid = jid
        return self.components


class _FakeListComponentsEngine:
    def __init__(self, components):
        self.job_def_manager = _FakeListComponentsJobDefManager(components)

    def new_context(self):
        from nvflare.apis.fl_context import FLContext

        return FLContext()


class _FakeWorkspace:
    def __init__(self, root_dir):
        self.root_dir = str(root_dir)

    def get_log_root(self, job_id=None):
        path = Path(self.root_dir) / str(job_id)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)


class _FakeServerEngine:
    def __init__(self, workspace):
        self.workspace = workspace
        self.job_def_manager = MagicMock()
        self.configure_job_log = MagicMock(return_value=None)
        self._clients = []

    def get_workspace(self):
        return self.workspace

    def new_context(self):
        from nvflare.apis.fl_context import FLContext

        return FLContext()

    def get_clients(self):
        return list(self._clients)

    def validate_targets(self, client_names):
        by_name = {c.name: c for c in self._clients}
        clients = []
        invalid = []
        for client_name in client_names:
            client = by_name.get(client_name)
            if client:
                clients.append(client)
            else:
                invalid.append(client_name)
        return clients, invalid


class _FakeClient:
    def __init__(self, name, token):
        self.name = name
        self.token = token


class _FakeStudyRegistry:
    def __init__(self, sites=None):
        self.sites = sites or {}

    def has_study(self, study):
        return study in self.sites

    def get_sites(self, study):
        return self.sites.get(study)

    def get_studies(self):
        return {study: {"site_orgs": {"org": sorted(sites)}} for study, sites in self.sites.items()}


class _FakeStudyRegistryService:
    registry = None

    @staticmethod
    def get_registry():
        return _FakeStudyRegistryService.registry


class _FakeJobMetaValidatorWithMeta:
    def __init__(self, meta):
        self.meta = meta

    def validate(self, folder_name, zip_file_name):
        assert folder_name == "job_folder"
        assert zip_file_name == "job.zip"
        return True, "", dict(self.meta)


def _zip_bytes(files):
    output = io.BytesIO()
    with ZipFile(output, "w") as zip_file:
        for name, content in files.items():
            zip_file.writestr(name, content)
    return output.getvalue()


def _submit_conn(engine, uploaded_content, study="default", user_name="submitter"):
    return _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.FILE_LOCATION: uploaded_content,
            ConnProps.ACTIVE_STUDY: study,
            ConnProps.USER_NAME: user_name,
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "role",
        },
    )


def _submitted_job_id(conn):
    assert conn.errors == []
    assert conn.successes
    return conn.successes[-1][1][MetaKey.JOB_ID]


def test_submit_job_exposes_study_in_submit_event(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidator)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    conn = _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.FILE_LOCATION: "job.zip",
            ConnProps.ACTIVE_STUDY: "cancer-research",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "role",
        },
    )

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder"])

    assert conn.errors == []
    assert len(conn.successes) == 1
    assert engine.submit_event_meta == {JobMetaKey.STUDY.value: "cancer-research"}
    assert engine.job_def_manager.created_meta[JobMetaKey.STUDY.value] == "cancer-research"


def test_submit_job_defaults_study_when_cmd_props_missing(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidator)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    conn = _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.FILE_LOCATION: "job.zip",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "role",
        },
    )

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder"])

    assert conn.errors == []
    assert engine.submit_event_meta == {JobMetaKey.STUDY.value: "default"}
    assert engine.job_def_manager.created_meta[JobMetaKey.STUDY.value] == "default"


def test_server_list_parser_accepts_submit_token():
    parser = _create_list_job_cmd_parser()
    parsed_args = parser.parse_args(["--submit-token", "retry.01:A_b-c"])

    assert parsed_args.submit_token == "retry.01:A_b-c"


@pytest.mark.parametrize("token", ["", "bad token", "bad/token", "x" * 129])
def test_submit_job_rejects_invalid_submit_token(monkeypatch, token):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidatorFolderOnly)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    conn = _submit_conn(engine, _zip_bytes({"meta.json": "{}"}))

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder", "--submit-token", token])

    assert len(conn.errors) == 1
    assert "submit_token" in conn.errors[0][0]
    assert engine.job_def_manager.created_meta is None


def test_same_submit_token_same_content_returns_same_job(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidatorFolderOnly)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = _FakeSubmitTokenJobDefManager()
    content = _zip_bytes({"meta.json": "{}", "app/config/config_fed_server.json": "{}"})

    conn1 = _submit_conn(engine, content, study="study-a")
    JobCommandModule().submit_job(conn1, ["submit_job", "job_folder", "--submit-token", "retry-1"])
    conn2 = _submit_conn(engine, content, study="study-a")
    JobCommandModule().submit_job(conn2, ["submit_job", "job_folder", "--submit-token", "retry-1"])

    assert _submitted_job_id(conn1) == _submitted_job_id(conn2)
    assert engine.job_def_manager.create_count == 1
    assert engine.job_def_manager.new_record_count == 1


def test_same_submit_token_after_job_deleted_returns_deleted_status():
    manager = _FakeSubmitTokenJobDefManager()
    submitter = {"name": "admin@nvidia.com", "org": "nvidia", "role": "project_admin"}
    record = manager.new_submit_record(
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        job_name="job-name",
        job_folder_name="job_folder",
    )
    record[SubmitRecordKey.STATE.value] = SubmitRecordState.JOB_DELETED.value
    record[SubmitRecordKey.DELETED_TIME.value] = "2026-04-30T10:00:00-07:00"
    manager.records[manager._record_key("default", submitter, "retry-1")] = record
    conn = _MockConnection()

    job_id = JobCommandModule()._handle_submit_token_record_locked(
        conn=conn,
        job_def_manager=manager,
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        meta={JobMetaKey.JOB_NAME.value: "job-name"},
        folder_name="job_folder",
        zip_file_name="missing-job.zip",
        fl_ctx=None,
    )

    assert job_id is None
    assert len(conn.errors) == 1
    assert "SUBMIT_TOKEN_JOB_DELETED" in conn.errors[0][0]
    assert conn.errors[0][1][MetaKey.STATUS] == SUBMIT_TOKEN_JOB_DELETED_STATUS
    assert conn.errors[0][1][MetaKey.JOB_ID] == record[SubmitRecordKey.JOB_ID.value]
    assert manager.create_count == 0


def test_same_submit_token_different_content_conflicts(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidatorFolderOnly)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = _FakeSubmitTokenJobDefManager()

    conn1 = _submit_conn(engine, _zip_bytes({"meta.json": "{}", "app/config/config_fed_server.json": "{}"}))
    JobCommandModule().submit_job(conn1, ["submit_job", "job_folder", "--submit-token", "retry-1"])
    conn2 = _submit_conn(
        engine,
        _zip_bytes({"meta.json": "{}", "app/config/config_fed_server.json": "{}", "app/custom.txt": "changed"}),
    )
    JobCommandModule().submit_job(conn2, ["submit_job", "job_folder", "--submit-token", "retry-1"])

    assert _submitted_job_id(conn1)
    assert len(conn2.errors) == 1
    assert "SUBMIT_TOKEN_CONFLICT" in conn2.errors[0][0]
    assert engine.job_def_manager.create_count == 1


def test_delete_job_marks_submit_record_job_deleted(tmp_path):
    manager = _FakeSubmitTokenJobDefManager()
    submitter = {"name": "submitter", "org": "org", "role": "role"}
    record = manager.new_submit_record(
        study="study-a",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
    )
    job_id = record[SubmitRecordKey.JOB_ID.value]
    manager.records[manager._record_key("study-a", submitter, "retry-1")] = record
    manager.jobs[job_id] = _FakeListedJob(
        {JobMetaKey.JOB_ID.value: job_id, JobMetaKey.STATUS: RunStatus.SUBMITTED.value}
    )
    engine = _FakeEngine()
    engine.job_def_manager = manager
    engine.job_runner = JobRunner(str(tmp_path))
    conn = _MockConnection(
        app_ctx=engine,
        props={
            JobCommandModule.JOB: manager.jobs[job_id],
            JobCommandModule.JOB_ID: job_id,
            ConnProps.USER_NAME: "admin@nvidia.com",
            ConnProps.USER_ORG: "nvidia",
            ConnProps.USER_ROLE: "project_admin",
        },
    )

    JobCommandModule().delete_job(conn, ["delete_job", job_id])

    updated = manager.get_submit_record("study-a", submitter, "retry-1", None)
    assert conn.errors == []
    assert updated[SubmitRecordKey.STATE.value] == SubmitRecordState.JOB_DELETED.value
    assert updated[SubmitRecordKey.DELETED_BY.value] == {
        "name": "admin@nvidia.com",
        "org": "nvidia",
        "role": "project_admin",
    }
    assert conn.successes[0][1]["submit_records_marked_deleted"] == 1


def test_same_submit_token_different_study_is_independent(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidatorFolderOnly)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = _FakeSubmitTokenJobDefManager()
    content_a = _zip_bytes({"meta.json": "{}", "app/config/config_fed_server.json": "study-a"})
    content_b = _zip_bytes({"meta.json": "{}", "app/config/config_fed_server.json": "study-b"})

    conn1 = _submit_conn(engine, content_a, study="study-a")
    JobCommandModule().submit_job(conn1, ["submit_job", "job_folder", "--submit-token", "retry-1"])
    conn2 = _submit_conn(engine, content_b, study="study-b")
    JobCommandModule().submit_job(conn2, ["submit_job", "job_folder", "--submit-token", "retry-1"])

    assert _submitted_job_id(conn1) != _submitted_job_id(conn2)
    assert engine.job_def_manager.create_count == 2
    assert conn2.errors == []


def test_no_submit_token_keeps_duplicate_submit_behavior(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidatorFolderOnly)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = _FakeSubmitTokenJobDefManager()
    content = _zip_bytes({"meta.json": "{}", "app/config/config_fed_server.json": "{}"})

    conn1 = _submit_conn(engine, content)
    JobCommandModule().submit_job(conn1, ["submit_job", "job_folder"])
    conn2 = _submit_conn(engine, content)
    JobCommandModule().submit_job(conn2, ["submit_job", "job_folder"])

    assert _submitted_job_id(conn1) != _submitted_job_id(conn2)
    assert engine.job_def_manager.create_count == 2


def test_submit_token_is_not_written_to_job_meta(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidatorFolderOnly)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = _FakeSubmitTokenJobDefManager()
    conn = _submit_conn(engine, _zip_bytes({"meta.json": "{}", "app/config/config_fed_server.json": "{}"}))

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder", "--submit-token", "retry-1"])

    assert _submitted_job_id(conn)
    assert "submit_token" not in engine.job_def_manager.created_metas[0]


def test_submit_token_record_handling_does_not_mutate_caller_meta():
    manager = _FakeSubmitTokenJobDefManager()
    meta = {JobMetaKey.JOB_NAME.value: "job-name"}
    original_meta = dict(meta)

    job_id = JobCommandModule()._handle_submit_token_record_locked(
        conn=_MockConnection(),
        job_def_manager=manager,
        study="default",
        submitter={"name": "admin@nvidia.com", "org": "nvidia", "role": "project_admin"},
        submit_token="retry-1",
        job_content_hash="hash-1",
        meta=meta,
        folder_name="job_folder",
        zip_file_name="job.zip",
        fl_ctx=None,
    )

    assert job_id == "reserved-job-1"
    assert meta == original_meta
    assert manager.created_metas[0][JobMetaKey.JOB_ID.value] == "reserved-job-1"


def test_submit_token_recovery_repairs_record_missing_job_id(tmp_path):
    manager = _FakeSubmitTokenJobDefManager()
    submitter = {"name": "admin@nvidia.com", "org": "nvidia", "role": "project_admin"}
    zip_file = tmp_path / "job.zip"
    zip_file.write_bytes(b"job content")
    existing = manager.new_submit_record(
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        job_name="job-name",
        job_folder_name="job_folder",
    )
    existing.pop(SubmitRecordKey.JOB_ID.value)
    manager.records[manager._record_key("default", submitter, "retry-1")] = existing

    job_id = JobCommandModule()._handle_submit_token_record_locked(
        conn=_MockConnection(),
        job_def_manager=manager,
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        meta={JobMetaKey.JOB_NAME.value: "job-name"},
        folder_name="job_folder",
        zip_file_name=str(zip_file),
        fl_ctx=None,
    )

    repaired = manager.get_submit_record("default", submitter, "retry-1", None)
    assert job_id == "reserved-job-2"
    assert repaired[SubmitRecordKey.JOB_ID.value] == job_id
    assert repaired[SubmitRecordKey.STATE.value] == SubmitRecordState.CREATED.value
    assert manager.created_metas[0][JobMetaKey.JOB_ID.value] == job_id


def test_submit_token_recovery_rejects_repaired_record_without_job_id(tmp_path):
    manager = _BrokenSubmitTokenJobDefManager()
    submitter = {"name": "admin@nvidia.com", "org": "nvidia", "role": "project_admin"}
    zip_file = tmp_path / "job.zip"
    zip_file.write_bytes(b"job content")
    existing = _FakeSubmitTokenJobDefManager.new_submit_record(
        manager,
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        job_name="job-name",
        job_folder_name="job_folder",
    )
    existing.pop(SubmitRecordKey.JOB_ID.value)
    manager.records[manager._record_key("default", submitter, "retry-1")] = existing

    with pytest.raises(RuntimeError, match="missing job_id"):
        JobCommandModule()._handle_submit_token_record_locked(
            conn=_MockConnection(),
            job_def_manager=manager,
            study="default",
            submitter=submitter,
            submit_token="retry-1",
            job_content_hash="hash-1",
            meta={JobMetaKey.JOB_NAME.value: "job-name"},
            folder_name="job_folder",
            zip_file_name=str(zip_file),
            fl_ctx=None,
        )

    assert manager.create_count == 0


def test_submit_token_recovery_rejects_missing_uploaded_content():
    manager = _FakeSubmitTokenJobDefManager()
    submitter = {"name": "admin@nvidia.com", "org": "nvidia", "role": "project_admin"}
    existing = manager.new_submit_record(
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        job_name="job-name",
        job_folder_name="job_folder",
    )
    existing.pop(SubmitRecordKey.JOB_ID.value)
    manager.records[manager._record_key("default", submitter, "retry-1")] = existing

    with pytest.raises(RuntimeError, match="uploaded job content is no longer available"):
        JobCommandModule()._handle_submit_token_record_locked(
            conn=_MockConnection(),
            job_def_manager=manager,
            study="default",
            submitter=submitter,
            submit_token="retry-1",
            job_content_hash="hash-1",
            meta={JobMetaKey.JOB_NAME.value: "job-name"},
            folder_name="job_folder",
            zip_file_name="missing-job.zip",
            fl_ctx=None,
        )

    assert manager.create_count == 0


def test_submit_token_recovery_rechecks_existing_job_before_create(tmp_path):
    manager = _DelayedVisibleSubmitTokenJobDefManager()
    submitter = {"name": "admin@nvidia.com", "org": "nvidia", "role": "project_admin"}
    zip_file = tmp_path / "job.zip"
    zip_file.write_bytes(b"job content")
    existing = manager.new_submit_record(
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        job_name="job-name",
        job_folder_name="job_folder",
    )
    job_id = existing[SubmitRecordKey.JOB_ID.value]
    manager.visible_job_id = job_id
    manager.records[manager._record_key("default", submitter, "retry-1")] = existing

    recovered_job_id = JobCommandModule()._handle_submit_token_record_locked(
        conn=_MockConnection(),
        job_def_manager=manager,
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        meta={JobMetaKey.JOB_NAME.value: "job-name"},
        folder_name="job_folder",
        zip_file_name=str(zip_file),
        fl_ctx=None,
    )

    repaired = manager.get_submit_record("default", submitter, "retry-1", None)
    assert recovered_job_id == job_id
    assert repaired[SubmitRecordKey.STATE.value] == SubmitRecordState.CREATED.value
    assert manager.create_count == 0


def test_submit_token_create_record_false_recovers_existing_record(monkeypatch, tmp_path):
    manager = _FakeSubmitTokenJobDefManager()
    submitter = {"name": "admin@nvidia.com", "org": "nvidia", "role": "project_admin"}
    zip_file = tmp_path / "job.zip"
    zip_file.write_bytes(b"job content")

    def fake_create_submit_record(self, job_def_manager, record, fl_ctx):
        submitter_info = {
            "name": record.get(SubmitRecordKey.SUBMITTER_NAME.value, ""),
            "org": record.get(SubmitRecordKey.SUBMITTER_ORG.value, ""),
            "role": record.get(SubmitRecordKey.SUBMITTER_ROLE.value, ""),
        }
        manager.records[
            manager._record_key(
                record[SubmitRecordKey.STUDY.value], submitter_info, record[SubmitRecordKey.SUBMIT_TOKEN.value]
            )
        ] = dict(record)
        return False

    monkeypatch.setattr(JobCommandModule, "_create_submit_record", fake_create_submit_record)

    job_id = JobCommandModule()._handle_submit_token_record_locked(
        conn=_MockConnection(),
        job_def_manager=manager,
        study="default",
        submitter=submitter,
        submit_token="retry-1",
        job_content_hash="hash-1",
        meta={JobMetaKey.JOB_NAME.value: "job-name"},
        folder_name="job_folder",
        zip_file_name=str(zip_file),
        fl_ctx=None,
    )

    record = manager.get_submit_record("default", submitter, "retry-1", None)
    assert job_id == record[SubmitRecordKey.JOB_ID.value]
    assert record[SubmitRecordKey.STATE.value] == SubmitRecordState.CREATED.value
    assert manager.create_count == 1
    assert manager.created_metas[0][JobMetaKey.JOB_ID.value] == job_id


def test_user_job_meta_submit_token_is_stripped_before_submit_event(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidatorFolderOnly)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = _FakeSubmitTokenJobDefManager()
    conn = _submit_conn(
        engine,
        _zip_bytes({"meta.json": '{"submit_token": "from-user-meta"}', "app/config/config_fed_server.json": "{}"}),
    )

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder"])

    assert _submitted_job_id(conn)
    assert "submit_token" not in engine.submit_event_meta
    assert "submit_token" not in engine.job_def_manager.created_metas[0]


def test_canonical_hash_ignores_signature_artifacts(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobMetaValidator", _FakeJobMetaValidatorFolderOnly)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = _FakeSubmitTokenJobDefManager()
    base_files = {"meta.json": "{}", "app/config/config_fed_server.json": "{}"}
    signed_files = dict(base_files)
    signed_files[".__nvfl_sig.json"] = '{"signature": "volatile"}'
    signed_files[NVFLARE_SUBMITTER_CRT_FILE] = "volatile cert"

    conn1 = _submit_conn(engine, _zip_bytes(base_files))
    JobCommandModule().submit_job(conn1, ["submit_job", "job_folder", "--submit-token", "retry-1"])
    conn2 = _submit_conn(engine, _zip_bytes(signed_files))
    JobCommandModule().submit_job(conn2, ["submit_job", "job_folder", "--submit-token", "retry-1"])

    assert _submitted_job_id(conn1) == _submitted_job_id(conn2)
    assert engine.job_def_manager.create_count == 1


def test_list_jobs_by_submit_token_returns_expected_job(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([])
    manager = _FakeSubmitTokenJobDefManager()
    meta = {
        JobMetaKey.JOB_ID.value: "job-1",
        JobMetaKey.JOB_NAME.value: "hello",
        JobMetaKey.STUDY.value: "study-a",
    }
    manager.jobs["job-1"] = _FakeListedJob(meta)
    manager.records[
        (
            "study-a",
            ("submitter", "org", "role"),
            "retry-1",
        )
    ] = {
        "study": "study-a",
        "submitter_name": "submitter",
        "submitter_org": "org",
        "submitter_role": "role",
        "submit_token": "retry-1",
        "job_id": "job-1",
        "job_content_hash": "sha256:abc",
    }
    engine.job_def_manager = manager
    conn = _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.ACTIVE_STUDY: "study-a",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "role",
        },
    )

    JobCommandModule().list_jobs(conn, ["list_jobs", "--submit-token", "retry-1"])

    assert conn.errors == []
    assert len(conn.tables) == 1
    assert conn.tables[0].rows[0][1][MetaKey.JOB_ID] == "job-1"


def test_list_jobs_by_submit_token_returns_deleted_status(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([])
    manager = _FakeSubmitTokenJobDefManager()
    manager.records[
        (
            "study-a",
            ("submitter", "org", "role"),
            "retry-1",
        )
    ] = {
        "study": "study-a",
        "submitter_name": "submitter",
        "submitter_org": "org",
        "submitter_role": "role",
        "submit_token": "retry-1",
        "job_id": "job-1",
        "job_content_hash": "sha256:abc",
        "state": "job_deleted",
        "deleted_time": "2026-04-30T10:00:00-07:00",
    }
    engine.job_def_manager = manager
    conn = _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.ACTIVE_STUDY: "study-a",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "role",
        },
    )

    JobCommandModule().list_jobs(conn, ["list_jobs", "--submit-token", "retry-1"])

    assert len(conn.errors) == 1
    assert "SUBMIT_TOKEN_JOB_DELETED" in conn.errors[0][0]
    assert conn.errors[0][1][MetaKey.STATUS] == SUBMIT_TOKEN_JOB_DELETED_STATUS
    assert conn.errors[0][1][MetaKey.JOB_ID] == "job-1"
    assert conn.tables == []


def test_list_job_components_returns_empty_list_for_system_components(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListComponentsEngine(["data", "meta", "workspace", "outputs"])
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().list_job_components(conn, ["list_job_components", "job-1"])

    assert conn.errors == []
    assert conn.strings == []
    assert len(conn.successes) == 1
    msg, meta = conn.successes[0]
    assert msg == ""
    assert meta[MetaKey.STATUS] == MetaStatusValue.OK
    assert meta[MetaKey.JOB_COMPONENTS] == []
    assert engine.job_def_manager.jid == "job-1"


def test_clone_job_preserves_source_study(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    source_job = _FakeListedJob(
        {
            JobMetaKey.JOB_ID.value: "source-job",
            JobMetaKey.JOB_NAME.value: "source",
            JobMetaKey.STUDY.value: "cancer-research",
        }
    )
    engine = _FakeEngine()
    conn = _MockConnection(
        app_ctx=engine,
        props={
            JobCommandModule.JOB: source_job,
            JobCommandModule.JOB_ID: "source-job",
            ConnProps.ACTIVE_STUDY: "multiple-sclerosis",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "role",
        },
    )

    JobCommandModule().clone_job(conn, ["clone_job", "source-job"])

    assert conn.errors == []
    assert engine.job_def_manager.cloned_meta[JobMetaKey.STUDY.value] == "cancer-research"


def test_clone_job_command_help_is_deprecated():
    clone_spec = next(spec for spec in JobCommandModule().get_spec().cmd_specs if spec.name == "clone_job")

    assert "[DEPRECATED]" in clone_spec.description
    assert "nvflare job submit -j JOB_FOLDER" in clone_spec.description


def test_clone_job_preserves_byoc_flag(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    source_job = _FakeListedJob(
        {
            JobMetaKey.JOB_ID.value: "source-job",
            JobMetaKey.JOB_NAME.value: "source",
            AppValidationKey.BYOC: True,
        }
    )
    engine = _FakeEngine()
    conn = _MockConnection(
        app_ctx=engine,
        props={
            JobCommandModule.JOB: source_job,
            JobCommandModule.JOB_ID: "source-job",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "role",
        },
    )

    JobCommandModule().clone_job(conn, ["clone_job", "source-job"])

    assert conn.errors == []
    assert engine.job_def_manager.cloned_meta[AppValidationKey.BYOC] is True


def test_list_jobs_filters_legacy_jobs_into_default_study(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    jobs = [
        _FakeListedJob({JobMetaKey.JOB_ID.value: "legacy-job", JobMetaKey.JOB_NAME.value: "legacy"}),
        _FakeListedJob(
            {
                JobMetaKey.JOB_ID.value: "study-job",
                JobMetaKey.JOB_NAME.value: "study",
                JobMetaKey.STUDY.value: "cancer-research",
            }
        ),
    ]
    conn = _MockConnection(app_ctx=_FakeListEngine(jobs), props={ConnProps.ACTIVE_STUDY: "default"})

    JobCommandModule().list_jobs(conn, ["list_jobs"])

    assert conn.errors == []
    assert len(conn.tables) == 1
    assert len(conn.tables[0].rows) == 1
    assert conn.tables[0].rows[0][1][JobMetaKey.STUDY.value] == "default"
    assert conn.tables[0].rows[0][1][MetaKey.JOB_ID] == "legacy-job"


def test_list_jobs_defaults_to_default_study_when_session_study_missing(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    jobs = [
        _FakeListedJob({JobMetaKey.JOB_ID.value: "legacy-job", JobMetaKey.JOB_NAME.value: "legacy"}),
        _FakeListedJob(
            {
                JobMetaKey.JOB_ID.value: "study-job",
                JobMetaKey.JOB_NAME.value: "study",
                JobMetaKey.STUDY.value: "cancer-research",
            }
        ),
    ]
    conn = _MockConnection(app_ctx=_FakeListEngine(jobs))

    JobCommandModule().list_jobs(conn, ["list_jobs"])

    assert conn.errors == []
    assert conn.strings == []
    assert len(conn.tables) == 1
    assert len(conn.tables[0].rows) == 1
    assert conn.tables[0].rows[0][1][JobMetaKey.STUDY.value] == "default"
    assert len(conn.successes) == 1


def test_get_study_resources_refuses_oversized_response(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(job_cmds_module, "MAX_STUDY_SUMMARY_BYTES", 1)
    conn = _MockConnection(app_ctx=_FakeListEngine([]), props={ConnProps.ACTIVE_STUDY: "default"})

    JobCommandModule().get_study_resources(conn, ["get_study_resources"])

    assert conn.dicts == []
    assert "exceeds 1 bytes" in conn.errors[0][0]


def test_get_study_resources_enforces_incremental_row_byte_budget(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(job_cmds_module, "MAX_STUDY_SUMMARY_BYTES", 10)
    monkeypatch.setattr(job_cmds_module, "canonical_json_bytes", lambda _value: b"123456")
    monkeypatch.setattr(
        job_cmds_module,
        "sum_study_totals",
        lambda _rows: pytest.fail("study totals must not be derived after the row budget is exhausted"),
    )
    jobs = [
        _FakeListedJob({JobMetaKey.JOB_ID.value: "job-1", JobMetaKey.STATUS.value: RunStatus.RUNNING}),
        _FakeListedJob({JobMetaKey.JOB_ID.value: "job-2", JobMetaKey.STATUS.value: RunStatus.RUNNING}),
    ]
    conn = _MockConnection(app_ctx=_FakeListEngine(jobs), props={ConnProps.ACTIVE_STUDY: "default"})

    JobCommandModule().get_study_resources(conn, ["get_study_resources"])

    assert conn.dicts == []
    assert conn.errors[0][0] == "study resource rows exceed 10 bytes"


def test_get_study_resources_normalizes_run_status_enum(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    job = _FakeListedJob(
        {
            JobMetaKey.JOB_ID.value: "job-1",
            JobMetaKey.STATUS.value: RunStatus.RUNNING,
        }
    )
    conn = _MockConnection(app_ctx=_FakeListEngine([job]), props={ConnProps.ACTIVE_STUDY: "default"})

    JobCommandModule().get_study_resources(conn, ["get_study_resources"])

    result, _meta = conn.dicts[0]
    assert result["jobs"] == [
        {"job_id": "job-1", "job_name": "job-1", "job_status": "RUNNING", "resource_data": "nonterminal"}
    ]


def test_get_study_resources_stages_workspace_instead_of_loading_component(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(
        job_cmds_module,
        "sum_job_totals",
        lambda participants: {"marker": participants[0]},
    )
    monkeypatch.setattr(job_cmds_module, "sum_study_totals", lambda rows: {"derived": True})
    job = _FakeListedJob(
        {
            JobMetaKey.JOB_ID.value: "job-1",
            JobMetaKey.STATUS.value: RunStatus.FINISHED_COMPLETED,
        }
    )
    engine = _FakeListEngine([job])
    staged_paths = []

    def _stage_workspace(jid, download_dir, component, download_file, fl_ctx):
        archive_path = Path(download_dir) / jid / download_file
        archive_path.parent.mkdir(parents=True)
        archive_path.write_bytes(b"staged workspace")
        staged_paths.append(archive_path)

    class _PathReader:
        def __init__(self, workspace_path, *, outputs_archive=None):
            assert Path(workspace_path).read_bytes() == b"staged workspace"

        @staticmethod
        def read_resource_summary():
            return {"schema_version": SCHEMA_VERSION, "job_id": "job-1", "participants": ["included"]}

    engine.job_def_manager.get_storage_for_download = MagicMock(side_effect=_stage_workspace)
    engine.job_def_manager.get_storage_component = MagicMock(
        side_effect=AssertionError("study query must not materialize workspace bytes")
    )
    monkeypatch.setattr(job_cmds_module, "WorkspaceResourceStatsReader", _PathReader)
    conn = _MockConnection(app_ctx=engine, props={ConnProps.ACTIVE_STUDY: "default"})

    JobCommandModule().get_study_resources(conn, ["get_study_resources"])

    assert conn.errors == []
    result, _meta = conn.dicts[0]
    assert result["jobs"] == [
        {
            "job_id": "job-1",
            "job_name": "job-1",
            "job_status": RunStatus.FINISHED_COMPLETED.value,
            "resource_data": "included",
            "totals": {"marker": "included"},
        }
    ]
    engine.job_def_manager.get_storage_for_download.assert_called_once()
    engine.job_def_manager.get_storage_component.assert_not_called()
    assert len(staged_paths) == 1
    assert not staged_paths[0].exists()


def test_get_study_resources_uses_job_metadata_name_without_archived_copy(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(
        job_cmds_module,
        "sum_job_totals",
        lambda participants: {"marker": participants},
    )
    monkeypatch.setattr(job_cmds_module, "sum_study_totals", lambda rows: {"derived": True})
    job = _FakeListedJob(
        {
            JobMetaKey.JOB_ID.value: "job-1",
            JobMetaKey.JOB_NAME.value: "trusted-name",
            JobMetaKey.STATUS.value: RunStatus.FINISHED_COMPLETED,
        }
    )
    engine = _FakeListEngine([job])

    def _stage_workspace(jid, download_dir, component, download_file, fl_ctx):
        archive_path = Path(download_dir) / jid / download_file
        archive_path.parent.mkdir(parents=True)
        archive_path.write_bytes(b"staged workspace")

    class _PathReader:
        archive_job_id = "job-1"

        def __init__(self, workspace_path, *, outputs_archive=None):
            assert Path(workspace_path).read_bytes() == b"staged workspace"

        @staticmethod
        def read_resource_summary():
            return {
                "schema_version": SCHEMA_VERSION,
                "job_id": _PathReader.archive_job_id,
                "participants": [],
            }

    engine.job_def_manager.get_storage_for_download = MagicMock(side_effect=_stage_workspace)
    monkeypatch.setattr(job_cmds_module, "WorkspaceResourceStatsReader", _PathReader)
    conn = _MockConnection(app_ctx=engine, props={ConnProps.ACTIVE_STUDY: "default"})

    JobCommandModule().get_study_resources(conn, ["get_study_resources"])

    assert conn.errors == []
    result, _meta = conn.dicts[0]
    assert result["jobs"] == [
        {
            "job_id": "job-1",
            "job_name": "trusted-name",
            "job_status": RunStatus.FINISHED_COMPLETED.value,
            "resource_data": "included",
            "totals": {"marker": []},
        }
    ]

    _PathReader.archive_job_id = "job-2"
    mismatch_conn = _MockConnection(app_ctx=engine, props={ConnProps.ACTIVE_STUDY: "default"})
    JobCommandModule().get_study_resources(mismatch_conn, ["get_study_resources"])
    assert mismatch_conn.errors == []
    assert mismatch_conn.dicts[0][0]["jobs"] == [
        {
            "job_id": "job-1",
            "job_name": "trusted-name",
            "job_status": RunStatus.FINISHED_COMPLETED.value,
            "resource_data": "unavailable",
        }
    ]


def test_list_jobs_ignores_duration_parse_failures(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    jobs = [
        _FakeListedJob(
            {
                JobMetaKey.JOB_ID.value: "job-1",
                JobMetaKey.JOB_NAME.value: "broken-duration",
                JobMetaKey.STATUS.value: RunStatus.RUNNING.value,
                JobMetaKey.START_TIME.value: "not-a-timestamp",
            }
        )
    ]
    conn = _MockConnection(app_ctx=_FakeListEngine(jobs), props={ConnProps.ACTIVE_STUDY: "default"})

    JobCommandModule().list_jobs(conn, ["list_jobs"])

    assert conn.errors == []
    assert len(conn.tables) == 1
    assert len(conn.tables[0].rows) == 1
    first_row, _row_meta = conn.tables[0].rows[0]
    assert first_row[0] == "job-1"


def test_set_duration_uses_offset_aware_start_time():
    start_time = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=1)
    job = _FakeListedJob(
        {
            JobMetaKey.STATUS.value: RunStatus.RUNNING.value,
            JobMetaKey.START_TIME.value: start_time.isoformat(),
        }
    )

    JobCommandModule._set_duration(job)

    assert JobMetaKey.DURATION.value in job.meta


def test_list_jobs_shows_execution_exception_status(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    jobs = [
        _FakeListedJob(
            {
                JobMetaKey.JOB_ID.value: "job-1",
                JobMetaKey.JOB_NAME.value: "k8s-pending-timeout",
                JobMetaKey.STATUS.value: RunStatus.FINISHED_EXECUTION_EXCEPTION.value,
            }
        )
    ]
    conn = _MockConnection(app_ctx=_FakeListEngine(jobs), props={ConnProps.ACTIVE_STUDY: "default"})

    JobCommandModule().list_jobs(conn, ["list_jobs"])

    assert conn.errors == []
    assert len(conn.tables) == 1
    assert len(conn.tables[0].rows) == 1
    first_row, row_meta = conn.tables[0].rows[0]
    assert first_row[2] == RunStatus.FINISHED_EXECUTION_EXCEPTION.value
    assert row_meta[MetaKey.STATUS] == RunStatus.FINISHED_EXECUTION_EXCEPTION.value


def test_job_match_tolerates_missing_job_id_and_name():
    assert JobCommandModule._job_match({}, "job", "name", "", "default") is False


def test_get_job_meta_normalizes_legacy_job_study(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    jobs = [_FakeListedJob({JobMetaKey.JOB_ID.value: "legacy-job", JobMetaKey.JOB_NAME.value: "legacy"})]
    conn = _MockConnection(app_ctx=_FakeListEngine(jobs), props={JobCommandModule.JOB_ID: "legacy-job"})

    JobCommandModule().get_job_meta(conn, ["get_job_meta", "legacy-job"])

    assert conn.errors == []
    assert len(conn.dicts) == 1
    assert conn.dicts[0][0][JobMetaKey.STUDY.value] == "default"


def test_get_job_meta_uses_canonical_missing_job_message(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    job_id = "123e4567-e89b-42d3-a456-426614174000"
    conn = _MockConnection(app_ctx=_FakeListEngine([]), props={JobCommandModule.JOB_ID: job_id})

    JobCommandModule().get_job_meta(conn, ["get_job_meta", job_id])

    assert conn.errors and conn.errors[0][0] == f"no such job: {job_id}"
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.INVALID_JOB_ID


def test_list_job_components_uses_canonical_missing_job_message(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    job_id = "123e4567-e89b-42d3-a456-426614174000"
    engine = _FakeServerEngine(_FakeWorkspace(tmp_path))
    engine.job_def_manager.list_components.return_value = []
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: job_id})

    JobCommandModule().list_job_components(conn, ["list_job_components", job_id])

    assert conn.errors and conn.errors[0][0] == f"no such job: {job_id}"
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.INVALID_JOB_ID


@pytest.mark.parametrize("file_name, data_type", [("log.txt", "LOG_log.txt"), ("error_log.txt", "ERRORLOG")])
def test_get_job_log_client_target_returns_persisted_log(tmp_path, monkeypatch, file_name, data_type):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_client_data.return_value = b"client line1\nclient line2\n"
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1", file_name])

    payload, _meta = conn.dicts[0]
    assert payload == {"logs": {"site-1": "client line1\nclient line2\n"}}
    engine.job_def_manager.get_client_data.assert_called_once()
    assert engine.job_def_manager.get_client_data.call_args.kwargs["data_type"] == data_type


def test_get_job_log_client_target_reads_live_workspace_log(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    client_log = Path(workspace.get_log_root("job-1")) / "site-1" / WorkspaceConstants.LOG_FILE_NAME
    client_log.parent.mkdir(parents=True, exist_ok=True)
    client_log.write_text("live client log\n", encoding="utf-8")
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1"])

    payload, _meta = conn.dicts[0]
    assert payload == {"logs": {"site-1": "live client log\n"}}
    engine.job_def_manager.get_storage_component.assert_not_called()
    engine.job_def_manager.get_client_data.assert_not_called()


def test_get_job_log_returns_selected_live_json_log_only(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    log_root = Path(workspace.get_log_root("job-1"))
    (log_root / WorkspaceConstants.LOG_FILE_NAME).write_text("text server log\n", encoding="utf-8")
    (log_root / "log.json").write_text('{"asctime": "2026-04-30 10:00:00", "message": "json server log"}\n')
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "server", "log.json"])

    payload, _meta = conn.dicts[0]
    assert payload == {"logs": {"server": '{"asctime": "2026-04-30 10:00:00", "message": "json server log"}\n'}}


@pytest.mark.parametrize("file_name", ["log.json", "error_log.txt"])
def test_get_job_log_client_target_reads_selected_log(tmp_path, monkeypatch, file_name):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_client_data.return_value = None
    client_json = Path(workspace.get_log_root("job-1")) / "site-1" / file_name
    client_json.parent.mkdir(parents=True, exist_ok=True)
    client_json.write_text('{"asctime": "2026-04-30 10:00:00", "message": "client json"}\n', encoding="utf-8")
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1", file_name])

    payload, _meta = conn.dicts[0]
    assert payload["logs"] == {"site-1": '{"asctime": "2026-04-30 10:00:00", "message": "client json"}\n'}
    assert "unavailable" not in payload
    engine.job_def_manager.get_storage_component.assert_not_called()
    engine.job_def_manager.get_client_data.assert_not_called()


def test_get_job_log_client_target_reads_stored_workspace_log(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes({"site-1/log.txt": "stored client log\n"})
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1"])

    payload, _meta = conn.dicts[0]
    assert payload == {"logs": {"site-1": "stored client log\n"}}
    engine.job_def_manager.get_client_data.assert_not_called()


def test_get_job_log_client_target_reads_stored_workspace_json_log(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_client_data.return_value = None
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes(
        {"site-1/log.json": '{"asctime": "2026-04-30 10:00:00", "message": "stored client json"}\n'}
    )
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1", "log.json"])

    payload, _meta = conn.dicts[0]
    assert payload["logs"] == {"site-1": '{"asctime": "2026-04-30 10:00:00", "message": "stored client json"}\n'}
    engine.job_def_manager.get_client_data.assert_not_called()


def test_get_job_log_truncates_large_output(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})
    log_file = Path(workspace.get_log_root("job-1")) / WorkspaceConstants.LOG_FILE_NAME
    log_file.write_text("a" * 12 + "\n" + "b" * 12 + "\n", encoding="utf-8")

    monkeypatch.setattr(JobCommandModule, "MAX_RETURNED_JOB_LOG_BYTES", 16)

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1"])

    payload, _meta = conn.dicts[0]
    assert "truncated to last 16 bytes" in payload["logs"]["server"]
    assert payload["logs"]["server"].endswith("aa\n" + "b" * 12 + "\n")


def test_get_job_log_tail_bytes_keeps_notice_and_complete_records(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})
    log_file = Path(workspace.get_log_root("job-1")) / "log.json"
    log_file.write_text('{"message":"' + "x" * 80 + '"}\n{"message":"second"}\n', encoding="utf-8")

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "server", "log.json", "--tail-bytes", "65"])

    payload, _meta = conn.dicts[0]
    text = payload["logs"]["server"]
    assert text.startswith("... output truncated ...\n")
    assert text.endswith('{"message":"second"}\n')
    assert "x" * 20 not in text
    assert all(line.startswith(("... output truncated", "{")) for line in text.splitlines())


def test_decode_job_log_data_honors_zero_byte_cap(monkeypatch):
    monkeypatch.setattr(JobCommandModule, "MAX_RETURNED_JOB_LOG_BYTES", 0)

    result = JobCommandModule()._decode_job_log_data(b"discard all log bytes")

    assert result == "... output truncated to last 0 bytes ...\n"


def test_collect_job_log_lines_keeps_true_end_past_byte_cap(tmp_path, monkeypatch):
    log_file = tmp_path / "long.log"
    log_file.write_text("old-data\n" * 4 + "FINAL ERROR\n", encoding="utf-8")
    monkeypatch.setattr(JobCommandModule, "MAX_RETURNED_JOB_LOG_BYTES", 20)

    result = "".join(JobCommandModule()._collect_job_log_lines(str(log_file)))

    assert result.endswith("FINAL ERROR\n")
    assert "old-data\nold-data\n" not in result


def test_collect_job_log_lines_keeps_tail_of_single_oversized_line(tmp_path, monkeypatch):
    log_file = tmp_path / "single-line.log"
    log_file.write_text("discard-this-true-end", encoding="utf-8")
    monkeypatch.setattr(JobCommandModule, "MAX_RETURNED_JOB_LOG_BYTES", len("true-end"))

    result = "".join(JobCommandModule()._collect_job_log_lines(str(log_file)))

    assert result.endswith("true-end")
    assert "discard-this" not in result


def test_get_job_log_reads_server_log_from_stored_workspace_when_live_log_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes(
        {WorkspaceConstants.LOG_FILE_NAME: "stored server log\n"}
    )
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "server"])

    payload, _meta = conn.dicts[0]
    assert payload["logs"]["server"] == "stored server log\n"
    engine.job_def_manager.get_storage_component.assert_called_once()


def test_get_job_log_keeps_end_of_large_stored_workspace_log(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes(
        {WorkspaceConstants.LOG_FILE_NAME: "discard-this-FINAL ERROR\n"}
    )
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})
    monkeypatch.setattr(JobCommandModule, "MAX_RETURNED_JOB_LOG_BYTES", len("FINAL ERROR\n"))

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "server"])

    payload, _meta = conn.dicts[0]
    assert payload["logs"]["server"].endswith("FINAL ERROR\n")
    assert "discard-this" not in payload["logs"]["server"]


def test_get_job_log_reads_nested_server_log_from_stored_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes(
        {"server/log.txt": "stored server log\n", "site-1/log.txt": "stored client log\n"}
    )
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "server"])

    payload, _meta = conn.dicts[0]
    assert payload["logs"]["server"] == "stored server log\n"


def test_find_server_log_member_does_not_use_client_log():
    assert JobCommandModule._find_server_log_member(["site-1/log.txt"]) is None
    assert JobCommandModule._find_server_log_member(["workspace/server/log.txt"]) == "workspace/server/log.txt"


def test_get_job_log_client_target_truncates_large_log(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_client_data.return_value = b"discard-this-FINAL-END"
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    monkeypatch.setattr(JobCommandModule, "MAX_RETURNED_JOB_LOG_BYTES", 16)

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1"])

    payload, _meta = conn.dicts[0]
    assert payload["logs"]["site-1"].endswith("this-FINAL-END")
    assert "discard" not in payload["logs"]["site-1"]
    assert "truncated to last 16 bytes" in payload["logs"]["site-1"]


def test_get_job_log_client_target_returns_structured_error_for_invalid_job_def_manager(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", type("ExpectedJobDefManager", (), {}))
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1"])

    assert conn.dicts == []
    assert len(conn.errors) == 1
    message, meta = conn.errors[0]
    assert "job_def_manager in engine is not of type JobDefManagerSpec" in message
    assert meta[MetaKey.STATUS] == MetaStatusValue.INTERNAL_ERROR


def test_get_job_log_all_returns_structured_error_for_invalid_job_def_manager(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", type("ExpectedJobDefManager", (), {}))
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "all"])

    assert conn.dicts == []
    assert len(conn.errors) == 1
    message, meta = conn.errors[0]
    assert "job_def_manager in engine is not of type JobDefManagerSpec" in message
    assert meta[MetaKey.STATUS] == MetaStatusValue.INTERNAL_ERROR


def test_get_job_log_all_returns_available_client_logs_and_unavailable_sites(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    log_file = Path(workspace.get_log_root("job-1")) / WorkspaceConstants.LOG_FILE_NAME
    log_file.write_text("server line\n", encoding="utf-8")
    engine.job_def_manager.list_components.return_value = ["LOG_log.txt_site-1", "meta", "workspace"]
    engine.job_def_manager.get_client_data.side_effect = lambda jid, client_name, data_type, fl_ctx: (
        b"client line\n" if client_name == "site-1" else None
    )
    job = _FakeListedJob({JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1", "site-2"]}})
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1", JobCommandModule.JOB: job})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "all"])

    payload, _meta = conn.dicts[0]
    assert payload["logs"] == {"server": "server line\n", "site-1": "client line\n"}
    assert payload["unavailable"] == {"site-2": "client log stream not available for this job"}


def test_get_job_log_all_returns_workspace_client_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.list_components.return_value = []
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes(
        {
            "log.txt": "server line\n",
            "site-1/log.txt": "site-1 line\n",
            "site-2/log.txt": "site-2 line\n",
        }
    )
    job = _FakeListedJob({JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1", "site-2"]}})
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1", JobCommandModule.JOB: job})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "all"])

    payload, _meta = conn.dicts[0]
    assert payload == {
        "logs": {
            "server": "server line\n",
            "site-1": "site-1 line\n",
            "site-2": "site-2 line\n",
        }
    }
    engine.job_def_manager.get_storage_component.assert_called_once()


def test_get_job_log_all_reads_workspace_zip_once_for_client_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    server_log = Path(workspace.get_log_root("job-1")) / WorkspaceConstants.LOG_FILE_NAME
    server_log.write_text("server line\n", encoding="utf-8")
    engine.job_def_manager.list_components.return_value = []
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes(
        {
            "site-1/log.txt": "site-1 line\n",
            "site-2/log.txt": "site-2 line\n",
            "site-3/log.txt": "site-3 line\n",
        }
    )
    job = _FakeListedJob({JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1", "site-2", "site-3"]}})
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1", JobCommandModule.JOB: job})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "all"])

    payload, _meta = conn.dicts[0]
    assert payload == {
        "logs": {
            "server": "server line\n",
            "site-1": "site-1 line\n",
            "site-2": "site-2 line\n",
            "site-3": "site-3 line\n",
        }
    }
    engine.job_def_manager.get_storage_component.assert_called_once()
    engine.job_def_manager.get_client_data.assert_not_called()


def test_get_job_log_all_does_not_read_workspace_zip_per_client(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.list_components.return_value = []
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes(
        {
            "site-1/log.txt": "site-1 line\n",
            "site-2/log.txt": "site-2 line\n",
            "site-3/log.txt": "site-3 line\n",
        }
    )
    job = _FakeListedJob({JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1", "site-2", "site-3"]}})
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1", JobCommandModule.JOB: job})

    with patch.object(
        JobCommandModule,
        "_read_stored_client_job_log",
        side_effect=AssertionError("all-sites log retrieval should not read the workspace ZIP per client"),
    ):
        JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "all"])

    payload, _meta = conn.dicts[0]
    assert payload == {
        "logs": {
            "site-1": "site-1 line\n",
            "site-2": "site-2 line\n",
            "site-3": "site-3 line\n",
        },
        "unavailable": {"server": "server log not available for this job"},
    }
    engine.job_def_manager.get_storage_component.assert_called_once()


def test_get_job_log_all_marks_missing_server_log_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.list_components.return_value = []
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes({"site-1/log.txt": "site-1 line\n"})
    job = _FakeListedJob({JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1"]}})
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1", JobCommandModule.JOB: job})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "all"])

    payload, _meta = conn.dicts[0]
    assert payload == {
        "logs": {"site-1": "site-1 line\n"},
        "unavailable": {"server": "server log not available for this job"},
    }


def test_get_job_log_all_includes_empty_server_log_file(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    server_log = Path(workspace.get_log_root("job-1")) / WorkspaceConstants.LOG_FILE_NAME
    server_log.write_text("", encoding="utf-8")
    engine.job_def_manager.list_components.return_value = []
    engine.job_def_manager.get_storage_component.return_value = _zip_bytes({"site-1/log.txt": "site-1 line\n"})
    job = _FakeListedJob({JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1"]}})
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1", JobCommandModule.JOB: job})

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "all"])

    payload, _meta = conn.dicts[0]
    assert payload == {"logs": {"server": "", "site-1": "site-1 line\n"}}


def test_configure_job_log_all_targets_server_and_clients(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_job.return_value = _FakeListedJob({JobMetaKey.STATUS.value: RunStatus.RUNNING.value})
    conn = _MockConnection(app_ctx=engine)
    module = JobCommandModule()
    client_replies = [ClientReply(client_token="token-a", client_name="site-a", req=None, reply=ok_reply())]
    monkeypatch.setattr(module, "send_request_to_clients", lambda conn, message: client_replies)
    processed = []
    monkeypatch.setattr(module, "process_replies_to_table", lambda conn, replies: processed.append(replies))

    module.configure_job_log(conn, ["configure_job_log", "job-1", "all", "DEBUG"])

    engine.configure_job_log.assert_called_once_with("job-1", "DEBUG")
    assert processed == [client_replies]
    assert any("successfully configured server job job-1 log" in msg for msg, _meta in conn.strings)
    assert not conn.meta


def test_configure_job_log_all_handles_no_connected_clients(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_job.return_value = _FakeListedJob({JobMetaKey.STATUS.value: RunStatus.RUNNING.value})
    conn = _MockConnection(
        app_ctx=engine,
        props={JobCommandModule.TARGET_CLIENT_TOKENS: [], JobCommandModule.TARGET_CLIENTS: {}},
    )

    JobCommandModule().configure_job_log(conn, ["configure_job_log", "job-1", "all", "DEBUG"])

    engine.configure_job_log.assert_called_once_with("job-1", "DEBUG")
    assert ("no responses from clients", None) in conn.strings
    assert len(conn.tables) == 1
    assert conn.tables[0].rows == []
    assert not conn.errors
    assert not conn.meta


def test_configure_job_log_specific_client_target_is_honored(tmp_path, monkeypatch):
    monkeypatch.setattr(cmd_utils_module, "ServerEngineSpec", object)
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    job_id = "123e4567-e89b-42d3-a456-426614174000"
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine._clients = [_FakeClient("site-a", "token-a"), _FakeClient("site-b", "token-b")]
    engine.job_def_manager.get_job.return_value = _FakeListedJob(
        {
            JobMetaKey.STATUS.value: RunStatus.RUNNING,
            JobMetaKey.STUDY.value: "default",
        }
    )
    conn = _MockConnection(app_ctx=engine, props={ConnProps.ACTIVE_STUDY: "default"})
    module = JobCommandModule()

    rc = module.authorize_configure_job_log(conn, ["configure_job_log", job_id, "client", "site-a", "DEBUG"])

    assert rc == PreAuthzReturnCode.REQUIRE_AUTHZ
    assert conn.get_prop(JobCommandModule.TARGET_CLIENT_TOKENS) == ["token-a"]
    assert conn.get_prop(JobCommandModule.TARGET_CLIENT_NAMES) == ["site-a"]

    def _send_request_to_clients(conn, message):
        assert conn.get_prop(JobCommandModule.TARGET_CLIENT_TOKENS) == ["token-a"]
        assert conn.get_prop(JobCommandModule.TARGET_CLIENT_NAMES) == ["site-a"]
        return [ClientReply(client_token="token-a", client_name="site-a", req=None, reply=ok_reply())]

    processed = []
    monkeypatch.setattr(module, "send_request_to_clients", _send_request_to_clients)
    monkeypatch.setattr(module, "process_replies_to_table", lambda conn, replies: processed.append(replies))

    module.configure_job_log(conn, ["configure_job_log", job_id, "client", "site-a", "DEBUG"])

    engine.configure_job_log.assert_not_called()
    assert len(processed) == 1
    assert not conn.meta


def _reply_with_return_code(return_code, body):
    reply = ok_reply(body=body)
    reply.set_header(MsgHeader.RETURN_CODE, return_code)
    return reply


@pytest.mark.parametrize(
    "reply, expected_info",
    [
        (error_reply("log configuration refused"), "log configuration refused"),
        (_reply_with_return_code("timeout", "request timed out"), "request timed out"),
        (None, "no reply"),
    ],
)
def test_configure_job_log_client_failure_sets_error_meta(tmp_path, monkeypatch, reply, expected_info):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_job.return_value = _FakeListedJob({JobMetaKey.STATUS.value: RunStatus.RUNNING.value})
    conn = _MockConnection(app_ctx=engine)
    module = JobCommandModule()
    client_reply = ClientReply(client_token="token-a", client_name="site-a", req=None, reply=reply)
    monkeypatch.setattr(module, "send_request_to_clients", lambda conn, message: [client_reply])

    module.configure_job_log(conn, ["configure_job_log", "job-1", "client", "site-a", "DEBUG"])

    assert conn.meta[MetaKey.STATUS] == MetaStatusValue.ERROR
    assert "site-a" in conn.meta[MetaKey.INFO]
    assert expected_info in conn.meta[MetaKey.INFO]
    assert conn.errors == [(conn.meta[MetaKey.INFO], conn.meta)]


def test_configure_job_log_no_client_responses_sets_error_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_job.return_value = _FakeListedJob({JobMetaKey.STATUS.value: RunStatus.RUNNING.value})
    conn = _MockConnection(
        app_ctx=engine,
        props={JobCommandModule.TARGET_CLIENTS: {"token-a": "site-a"}},
    )
    module = JobCommandModule()
    monkeypatch.setattr(module, "send_request_to_clients", lambda conn, message: [])

    module.configure_job_log(conn, ["configure_job_log", "job-1", "client", "site-a", "DEBUG"])

    assert conn.meta == {
        MetaKey.STATUS: MetaStatusValue.ERROR,
        MetaKey.INFO: "site-a: no reply",
    }
    assert conn.errors == [("site-a: no reply", conn.meta)]


def test_configure_job_log_partial_client_responses_set_error_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_job.return_value = _FakeListedJob({JobMetaKey.STATUS.value: RunStatus.RUNNING.value})
    conn = _MockConnection(
        app_ctx=engine,
        props={JobCommandModule.TARGET_CLIENTS: {"token-a": "site-a", "token-b": "site-b"}},
    )
    module = JobCommandModule()
    client_reply = ClientReply(client_token="token-a", client_name="site-a", req=None, reply=ok_reply())
    monkeypatch.setattr(module, "send_request_to_clients", lambda conn, message: [client_reply])

    module.configure_job_log(conn, ["configure_job_log", "job-1", "client", "site-a", "site-b", "DEBUG"])

    assert conn.meta == {
        MetaKey.STATUS: MetaStatusValue.ERROR,
        MetaKey.INFO: "site-b: no reply",
    }
    assert conn.errors == [("site-b: no reply", conn.meta)]


def test_authorize_job_id_hides_jobs_from_other_studies(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(job_cmds_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
    monkeypatch.setattr(
        _FakeStudyRegistryService,
        "registry",
        _FakeStudyRegistry(sites={"cancer-research": {"site1"}}),
        raising=False,
    )

    job_id = "123e4567-e89b-42d3-a456-426614174000"
    study_job = _FakeListedJob(
        {
            JobMetaKey.JOB_ID.value: job_id,
            JobMetaKey.JOB_NAME.value: "study",
            JobMetaKey.STUDY.value: "cancer-research",
            JobMetaKey.SUBMITTER_NAME.value: "submitter",
            JobMetaKey.SUBMITTER_ORG.value: "org",
            JobMetaKey.SUBMITTER_ROLE.value: "cert_admin",
        }
    )
    conn = _MockConnection(
        app_ctx=_FakeListEngine([study_job]),
        props={ConnProps.ACTIVE_STUDY: "multiple-sclerosis"},
    )

    rc = JobCommandModule().authorize_job_id(conn, ["authorize_job_id", job_id])

    assert rc == PreAuthzReturnCode.ERROR
    assert conn.errors and conn.errors[0][0] == f"no such job: {job_id}"
    assert conn.get_prop(JobCommandModule.JOB) is None
    assert conn.get_prop(ConnProps.SUBMITTER_ROLE) is None


def test_authorize_job_id_hides_non_default_jobs_from_default_session_without_registry(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(job_cmds_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
    monkeypatch.setattr(_FakeStudyRegistryService, "registry", None, raising=False)

    job_id = "123e4567-e89b-42d3-a456-426614174002"
    study_job = _FakeListedJob(
        {
            JobMetaKey.JOB_ID.value: job_id,
            JobMetaKey.JOB_NAME.value: "study",
            JobMetaKey.STUDY.value: "legacy-study",
            JobMetaKey.SUBMITTER_NAME.value: "submitter",
            JobMetaKey.SUBMITTER_ORG.value: "org",
            JobMetaKey.SUBMITTER_ROLE.value: "cert_admin",
        }
    )
    conn = _MockConnection(
        app_ctx=_FakeListEngine([study_job]),
        props={ConnProps.ACTIVE_STUDY: "default"},
    )

    rc = JobCommandModule().authorize_job_id(conn, ["authorize_job_id", job_id])

    assert rc == PreAuthzReturnCode.ERROR
    assert conn.errors and conn.errors[0][0] == f"no such job: {job_id}"
    assert conn.get_prop(JobCommandModule.JOB) is None
    assert conn.get_prop(ConnProps.SUBMITTER_ROLE) is None


def test_authorize_job_id_keeps_cert_role_before_authz(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(job_cmds_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
    monkeypatch.setattr(cmd_utils_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
    monkeypatch.setattr(
        _FakeStudyRegistryService,
        "registry",
        _FakeStudyRegistry(sites={"cancer-research": {"site1"}}),
        raising=False,
    )

    job_id = "123e4567-e89b-42d3-a456-426614174001"
    study_job = _FakeListedJob(
        {
            JobMetaKey.JOB_ID.value: job_id,
            JobMetaKey.JOB_NAME.value: "study",
            JobMetaKey.STUDY.value: "cancer-research",
            JobMetaKey.SUBMITTER_NAME.value: "submitter",
            JobMetaKey.SUBMITTER_ORG.value: "org",
            JobMetaKey.SUBMITTER_ROLE.value: "project_admin",
        }
    )
    conn = _MockConnection(
        app_ctx=_FakeListEngine([study_job]),
        props={
            ConnProps.ACTIVE_STUDY: "cancer-research",
            ConnProps.USER_NAME: "admin@nvidia.com",
            ConnProps.USER_ROLE: "project_admin",
        },
    )

    rc = JobCommandModule().authorize_job_id(conn, ["authorize_job_id", job_id])

    assert rc == PreAuthzReturnCode.REQUIRE_AUTHZ
    assert conn.get_prop(ConnProps.USER_ROLE) == "project_admin"


def test_abort_job_marks_submitted_job_finished_aborted(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = MagicMock()
    engine.job_runner = MagicMock()
    job = _FakeListedJob({JobMetaKey.STATUS.value: RunStatus.SUBMITTED.value})
    job.job_id = "job-123"
    engine.job_def_manager.get_job.return_value = job
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-123"})

    engine.job_runner.abort_before_start.return_value = RunStatus.SUBMITTED.value
    JobCommandModule().abort_job(conn, ["abort_job", "job-123"])

    engine.job_runner.abort_before_start.assert_called_once()
    engine.job_runner.stop_run.assert_not_called()
    assert any("Aborted the job job-123 before running it." in msg for msg, _meta in conn.strings)


def test_abort_job_handles_missing_status_without_attribute_error(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    engine = _FakeEngine()
    engine.job_def_manager = MagicMock()
    job = _FakeListedJob({})
    job.job_id = "job-123"
    engine.job_def_manager.get_job.return_value = job
    engine.job_runner = MagicMock()
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-123"})

    engine.job_runner.abort_before_start.return_value = None
    JobCommandModule().abort_job(conn, ["abort_job", "job-123"])

    engine.job_runner.stop_run.assert_called_once()
    assert engine.job_runner.stop_run.call_args[0][0] == "job-123"


def test_submit_job_persists_cert_submitter_role(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(job_cmds_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
    monkeypatch.setattr(cmd_utils_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
    monkeypatch.setattr(
        _FakeStudyRegistryService,
        "registry",
        _FakeStudyRegistry(sites={"cancer-research": {"site1"}}),
        raising=False,
    )
    monkeypatch.setattr(
        job_cmds_module,
        "JobMetaValidator",
        lambda: _FakeJobMetaValidatorWithMeta(
            {
                JobMetaKey.JOB_NAME.value: "study-job",
                JobMetaKey.DEPLOY_MAP.value: {"app1": ["server", "site1"]},
            }
        ),
    )

    engine = _FakeEngine()
    conn = _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.FILE_LOCATION: "job.zip",
            ConnProps.ACTIVE_STUDY: "cancer-research",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "cert_admin",
        },
    )

    rc = JobCommandModule().command_authz_required(conn, ["submit_job"])
    assert rc == PreAuthzReturnCode.REQUIRE_AUTHZ

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder"])

    assert conn.errors == []
    assert len(conn.successes) == 1
    assert engine.job_def_manager.created_meta[JobMetaKey.SUBMITTER_ROLE.value] == "cert_admin"


def test_submit_job_rejects_deploy_map_sites_outside_study(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(job_cmds_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
    monkeypatch.setattr(
        _FakeStudyRegistryService,
        "registry",
        _FakeStudyRegistry(sites={"cancer-research": {"site1", "site2"}}),
        raising=False,
    )
    monkeypatch.setattr(
        job_cmds_module,
        "JobMetaValidator",
        lambda: _FakeJobMetaValidatorWithMeta(
            {
                JobMetaKey.JOB_NAME.value: "study-job",
                JobMetaKey.DEPLOY_MAP.value: {"app1": ["server", "site1", "site3"]},
            }
        ),
    )

    engine = _FakeEngine()
    conn = _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.FILE_LOCATION: "job.zip",
            ConnProps.ACTIVE_STUDY: "cancer-research",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "cert_admin",
        },
    )

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder"])

    assert conn.errors
    assert "site 'site3' is not enrolled in study 'cancer-research'" in conn.errors[0][0]


def test_download_job_rejects_unfinished_job_before_packaging(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine(
        [_FakeListedJob({JobMetaKey.JOB_ID.value: "job-1", JobMetaKey.STATUS.value: RunStatus.RUNNING.value})]
    )
    engine.job_def_manager.get_storage_for_download = MagicMock()
    conn = _MockConnection(app_ctx=engine, props={ConnProps.DOWNLOAD_DIR: str(tmp_path)})

    JobCommandModule().download_job(conn, ["download_job", "job-1"])

    assert conn.errors
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.JOB_RUNNING
    engine.job_def_manager.get_storage_for_download.assert_not_called()


def test_download_job_uses_canonical_missing_job_message(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    job_id = "123e4567-e89b-42d3-a456-426614174000"
    engine = _FakeListEngine([])
    engine.job_def_manager.get_storage_for_download = MagicMock()
    conn = _MockConnection(app_ctx=engine, props={ConnProps.DOWNLOAD_DIR: str(tmp_path)})

    JobCommandModule().download_job(conn, ["download_job", job_id])

    assert conn.errors and conn.errors[0][0] == f"no such job: {job_id}"
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.INVALID_JOB_ID
    engine.job_def_manager.get_storage_for_download.assert_not_called()


def test_download_job_packages_all_default_components_for_finished_job(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine(
        [_FakeListedJob({JobMetaKey.JOB_ID.value: "job-1", JobMetaKey.STATUS.value: RunStatus.FINISHED_ABORTED.value})]
    )
    engine.job_def_manager.get_storage_for_download = MagicMock()
    conn = _MockConnection(app_ctx=engine, props={ConnProps.DOWNLOAD_DIR: str(tmp_path)})
    module = JobCommandModule()
    module.download_folder = MagicMock()

    module.download_job(conn, ["download_job", "job-1"])

    assert conn.errors == []
    assert engine.job_def_manager.get_storage_for_download.call_count == 3
    module.download_folder.assert_called_once()


def _symlink_store(tmp_path, job_id, workspace_files, outputs_files=None):
    """A job store that prepares downloads as symlinks to its stored components, as FilesystemStorage does."""
    store = tmp_path / "store" / job_id
    store.mkdir(parents=True)
    (store / "data").write_bytes(b"job zip")
    (store / "meta").write_text("{}")
    for component, files in (("workspace", workspace_files), ("outputs", outputs_files)):
        if files is not None:
            with ZipFile(store / component, "w") as z:
                for name, data in files.items():
                    z.writestr(name, data)

    def get_storage_for_download(jid, download_dir, component, download_file, fl_ctx):
        target_dir = Path(download_dir) / jid
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / download_file
        if target.exists() or target.is_symlink():
            target.unlink()
        if (store / component).exists():  # FilesystemStorage skips a component the job does not have
            target.symlink_to(store / component)

    return store, get_storage_for_download


def _use_store(engine, tmp_path, workspace_files, outputs_files=None):
    store, engine.job_def_manager.get_storage_for_download = _symlink_store(
        tmp_path, "job-1", workspace_files, outputs_files
    )
    engine.job_def_manager.list_components = lambda jid, fl_ctx: sorted(p.name for p in store.iterdir())
    return store


def _download(engine, tmp_path, cmd_props=None):
    props = {ConnProps.DOWNLOAD_DIR: str(tmp_path / "tx")}
    if cmd_props is not None:
        props[ConnProps.CMD_PROPS] = cmd_props
    conn = _MockConnection(app_ctx=engine, props=props)
    module = JobCommandModule()
    prepared = {}
    reply = {}

    def download_folder(conn, tx_id, folder_name, reply_meta=None):
        folder = tmp_path / "tx" / tx_id / folder_name
        prepared.update({p.name: p for p in folder.iterdir()})
        reply["meta"] = reply_meta

    module.download_folder = download_folder
    module.download_job(conn, ["download_job", "job-1"])
    assert conn.errors == []
    return prepared, reply["meta"]


_WORKSPACE = {"app_server/FL_global_model.pt": b"model", "metrics/metrics_summary.json": b"{}", "log.txt": b"log"}


def _finished_job(status=RunStatus.FINISHED_COMPLETED.value, stored=False):
    meta = {JobMetaKey.JOB_ID.value: "job-1", JobMetaKey.STATUS.value: status}
    if stored:
        meta[JobMetaKey.JOB_OUTPUTS_STORED.value] = True  # recorded at job end
    return _FakeListedJob(meta)


_OUTPUTS = {"app_server/FL_global_model.pt": b"model"}


def test_download_job_outputs_only_serves_the_stored_outputs_archive_like_a_full_download(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job(stored=True)])
    store = _use_store(engine, tmp_path, _WORKSPACE, _OUTPUTS)

    prepared, reply_meta = _download(engine, tmp_path, {"outputs_only": True})

    assert sorted(prepared) == ["meta.json", "workspace.zip"]
    # no archive work before the reply: workspace.zip is a link to the stored outputs archive
    assert prepared["workspace.zip"].resolve() == (store / "outputs").resolve()
    with ZipFile(prepared["workspace.zip"]) as z:
        assert z.namelist() == ["app_server/FL_global_model.pt"]
    assert reply_meta == {MetaKey.OUTPUTS_ONLY: True}  # what was asked for: only the marker, no note


@pytest.mark.parametrize(
    "job, reason",
    [
        (_finished_job(status=RunStatus.FINISHED_EXECUTION_EXCEPTION.value), "did not complete successfully"),
        (_finished_job(), "the job's outputs were not stored apart"),  # none produced, or an older job
    ],
)
def test_download_job_outputs_only_falls_back_to_the_whole_job(monkeypatch, tmp_path, job, reason):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([job])
    _use_store(engine, tmp_path, _WORKSPACE)

    prepared, reply_meta = _download(engine, tmp_path, {"outputs_only": True})

    assert sorted(prepared) == ["job.zip", "meta.json", "workspace.zip"]
    with ZipFile(prepared["workspace.zip"]) as z:
        assert sorted(z.namelist()) == sorted(_WORKSPACE)
    assert reply_meta[MetaKey.OUTPUTS_NOTE].startswith("the whole job was downloaded because")
    assert reason in reply_meta[MetaKey.OUTPUTS_NOTE]
    assert MetaKey.OUTPUTS_ONLY not in reply_meta


def test_download_job_outputs_only_never_asks_a_store_for_a_missing_outputs_component(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job()])
    _use_store(engine, tmp_path, _WORKSPACE)
    prepare = engine.job_def_manager.get_storage_for_download

    def strict_prepare(jid, download_dir, component, download_file, fl_ctx):
        if component == "outputs":
            raise StorageException("no such component")  # a store that raises for a missing component
        prepare(jid, download_dir, component, download_file, fl_ctx)

    engine.job_def_manager.get_storage_for_download = strict_prepare

    prepared, reply_meta = _download(engine, tmp_path, {"outputs_only": True})

    assert sorted(prepared) == ["job.zip", "meta.json", "workspace.zip"]
    assert reply_meta[MetaKey.OUTPUTS_NOTE]


def test_a_full_download_without_the_outputs_archive_returns_the_rest_and_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job(stored=True)])
    _use_store(engine, tmp_path, {"log.txt": b"log"})  # the outputs component is gone

    prepared, reply_meta = _download(engine, tmp_path)

    assert sorted(prepared) == ["job.zip", "meta.json", "workspace.zip"]
    assert "does not include its outputs" in reply_meta[MetaKey.OUTPUTS_NOTE]


def test_a_full_download_uses_the_job_it_loaded_to_select_the_outputs_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job(stored=True)])
    _use_store(engine, tmp_path, {"log.txt": b"log"}, _OUTPUTS)
    get_job = engine.job_def_manager.get_job
    lookups = []

    def get_job_once(jid, fl_ctx):
        lookups.append(jid)
        return get_job(jid, fl_ctx) if len(lookups) == 1 else None  # a later lookup hits a transient store error

    engine.job_def_manager.get_job = get_job_once

    prepared, reply_meta = _download(engine, tmp_path)

    assert sorted(prepared) == ["job.zip", "meta.json", "outputs.zip", "workspace.zip"]
    assert MetaKey.OUTPUTS_NOTE not in reply_meta


def test_a_partly_prepared_outputs_archive_is_dropped_and_reported_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job(stored=True)])
    _use_store(engine, tmp_path, {"log.txt": b"log"}, _OUTPUTS)
    prepare = engine.job_def_manager.get_storage_for_download

    def copying_store_that_fails(jid, download_dir, component, download_file, fl_ctx):
        if component == "outputs":
            target = Path(download_dir) / jid / download_file
            target.write_bytes(b"PK\x03\x04 partial")  # a copy cut short
            raise StorageException("connection reset")
        prepare(jid, download_dir, component, download_file, fl_ctx)

    engine.job_def_manager.get_storage_for_download = copying_store_that_fails

    prepared, reply_meta = _download(engine, tmp_path)

    assert sorted(prepared) == ["job.zip", "meta.json", "workspace.zip"]
    assert "does not include its outputs" in reply_meta[MetaKey.OUTPUTS_NOTE]


def test_an_outputs_only_download_without_the_outputs_archive_returns_the_whole_job_and_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job(stored=True)])
    _use_store(engine, tmp_path, {"log.txt": b"log"})
    prepare = engine.job_def_manager.get_storage_for_download

    def strict_prepare(jid, download_dir, component, download_file, fl_ctx):
        if component == "outputs":
            raise StorageException("no such component")  # a store that raises for a missing component
        prepare(jid, download_dir, component, download_file, fl_ctx)

    engine.job_def_manager.get_storage_for_download = strict_prepare

    prepared, reply_meta = _download(engine, tmp_path, {"outputs_only": True})

    assert sorted(prepared) == ["job.zip", "meta.json", "workspace.zip"]
    note = reply_meta[MetaKey.OUTPUTS_NOTE]
    assert note.startswith("the whole job was downloaded because the job's outputs archive cannot be read")
    assert note.count("cannot be read from the job store") == 1  # not repeated


@pytest.mark.parametrize("cmd_props", [None, {}, {"outputs_only": "yes"}])
def test_download_job_without_outputs_only_is_unchanged_for_a_job_without_outputs(monkeypatch, tmp_path, cmd_props):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job()])
    _use_store(engine, tmp_path, _WORKSPACE)

    prepared, reply_meta = _download(engine, tmp_path, cmd_props)

    assert sorted(prepared) == ["job.zip", "meta.json", "workspace.zip"]
    assert reply_meta is None


def test_full_download_works_when_the_store_cannot_list_components(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job()])
    _use_store(engine, tmp_path, _WORKSPACE)

    def broken_list(jid, fl_ctx):
        raise StorageException("listing unsupported")

    engine.job_def_manager.list_components = broken_list

    prepared, reply_meta = _download(engine, tmp_path)

    assert sorted(prepared) == ["job.zip", "meta.json", "workspace.zip"]
    assert reply_meta is None


def test_full_download_sends_both_archives_into_the_workspace_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    engine = _FakeListEngine([_finished_job(stored=True)])
    store = _use_store(engine, tmp_path, {"log.txt": b"log"}, _OUTPUTS)

    prepared, reply_meta = _download(engine, tmp_path)

    assert sorted(prepared) == ["job.zip", "meta.json", "outputs.zip", "workspace.zip"]
    # both stored archives are linked, with no work before the reply
    assert prepared["outputs.zip"].resolve() == (store / "outputs").resolve()
    assert reply_meta == {MetaKey.UNZIP_INTO: {"outputs.zip": "workspace"}}


def test_submit_job_drops_a_submitted_outputs_stored_record(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(
        job_cmds_module,
        "JobMetaValidator",
        lambda: _FakeJobMetaValidatorWithMeta({JobMetaKey.JOB_OUTPUTS_STORED.value: True}),
    )
    engine = _FakeEngine()
    conn = _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.FILE_LOCATION: "job.zip",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "role",
        },
    )

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder"])

    assert conn.errors == []
    assert JobMetaKey.JOB_OUTPUTS_STORED.value not in engine.job_def_manager.created_meta


def test_get_job_log_returns_server_log(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)

    workspace = _FakeWorkspace(tmp_path)
    log_file = Path(workspace.get_log_root("job-123")) / WorkspaceConstants.LOG_FILE_NAME
    log_file.write_text("line1\nERROR line2\nline3\n", encoding="utf-8")

    conn = _MockConnection(
        app_ctx=_FakeServerEngine(workspace),
        props={JobCommandModule.JOB_ID: "job-123"},
    )

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-123"])

    assert conn.errors == []
    assert conn.dicts[0][0] == {"logs": {"server": "line1\nERROR line2\nline3\n"}}
    assert conn.dicts[0][1][MetaKey.STATUS].lower() == "ok"


def test_get_job_log_specific_missing_client_returns_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)

    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager.get_client_data.return_value = None

    conn = _MockConnection(
        app_ctx=engine,
        props={JobCommandModule.JOB_ID: "job-123"},
    )

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-123", "site-2"])

    assert conn.errors == []
    assert conn.dicts[0][0] == {
        "logs": {},
        "unavailable": {"site-2": "client log stream not available for this job"},
    }


def test_get_job_log_missing_server_file_marks_server_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)

    workspace = _FakeWorkspace(tmp_path)
    conn = _MockConnection(
        app_ctx=_FakeServerEngine(workspace),
        props={JobCommandModule.JOB_ID: "job-123"},
    )

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-123"])

    assert conn.errors == []
    assert conn.dicts[0][0] == {
        "logs": {},
        "unavailable": {"server": "server log not available for this job"},
    }
    assert conn.successes == []


def test_get_job_log_handles_file_deleted_after_exists(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)

    workspace = _FakeWorkspace(tmp_path)
    conn = _MockConnection(
        app_ctx=_FakeServerEngine(workspace),
        props={JobCommandModule.JOB_ID: "job-123"},
    )

    monkeypatch.setattr(job_cmds_module.os.path, "exists", lambda _path: True)

    def _raise_deleted(*_args, **_kwargs):
        raise FileNotFoundError("deleted during read")

    monkeypatch.setattr(JobCommandModule, "_collect_job_log_lines", _raise_deleted)

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-123"])

    assert conn.errors == []
    assert conn.dicts[0][0] == {
        "logs": {},
        "unavailable": {"server": "server log not available for this job"},
    }


def test_get_job_log_mismatched_job_id_sources_returns_error(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)

    workspace = _FakeWorkspace(tmp_path)
    conn = _MockConnection(
        app_ctx=_FakeServerEngine(workspace),
        props={JobCommandModule.JOB_ID: "job-from-prop"},
    )

    JobCommandModule().get_job_log(conn, ["get_job_log", "job-from-arg"])

    assert conn.dicts == []
    assert conn.errors
    assert "job_id mismatch between connection property and parsed argument" in conn.errors[0][0]


def test_get_job_log_accepts_same_job_id_with_different_case(monkeypatch, tmp_path):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)

    workspace = _FakeWorkspace(tmp_path)
    log_file = Path(workspace.get_log_root("job-abc123")) / WorkspaceConstants.LOG_FILE_NAME
    log_file.write_text("line1\n", encoding="utf-8")
    conn = _MockConnection(
        app_ctx=_FakeServerEngine(workspace),
        props={JobCommandModule.JOB_ID: "job-abc123"},
    )

    JobCommandModule().get_job_log(conn, ["get_job_log", "JOB-ABC123"])

    assert conn.errors == []
    assert conn.dicts[0][0] == {"logs": {"server": "line1\n"}}


def test_submit_job_reports_all_deploy_map_sites_outside_study(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(job_cmds_module, "StudyRegistryService", _FakeStudyRegistryService, raising=False)
    monkeypatch.setattr(
        _FakeStudyRegistryService,
        "registry",
        _FakeStudyRegistry(sites={"cancer-research": {"site1"}}),
        raising=False,
    )
    monkeypatch.setattr(
        job_cmds_module,
        "JobMetaValidator",
        lambda: _FakeJobMetaValidatorWithMeta(
            {
                JobMetaKey.JOB_NAME.value: "study-job",
                JobMetaKey.DEPLOY_MAP.value: {"app1": ["server", "site2"], "app2": ["site3", "site2"]},
            }
        ),
    )

    engine = _FakeEngine()
    conn = _MockConnection(
        app_ctx=engine,
        props={
            ConnProps.FILE_LOCATION: "job.zip",
            ConnProps.ACTIVE_STUDY: "cancer-research",
            ConnProps.USER_NAME: "submitter",
            ConnProps.USER_ORG: "org",
            ConnProps.USER_ROLE: "cert_admin",
        },
    )

    JobCommandModule().submit_job(conn, ["submit_job", "job_folder"])

    assert conn.errors
    assert conn.errors[0][0] == "sites 'site2', 'site3' are not enrolled in study 'cancer-research'"
    assert engine.job_def_manager.created_meta is None
    assert conn.successes == []


def test_get_job_log_rejects_removed_tail_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", object)
    job_id = "job-123"
    log_root = tmp_path / job_id
    log_root.mkdir(parents=True)
    log_path = log_root / WorkspaceConstants.LOG_FILE_NAME
    log_path.write_text("line1\nline2\nline3\n")

    class _FakeWorkspace:
        def get_log_root(self, _job_id):
            assert _job_id == job_id
            return str(log_root)

    class _FakeEngine:
        job_def_manager = None

        def get_workspace(self):
            return _FakeWorkspace()

    conn = _MockConnection(app_ctx=_FakeEngine(), props={JobCommandModule.JOB_ID: job_id})

    JobCommandModule().get_job_log(conn, ["get_job_log", job_id, "-n", "0"])

    assert len(conn.errors) == 1
    msg, meta = conn.errors[0]
    assert "unrecognized arguments" in msg
    assert meta[MetaKey.STATUS] == "syntax_error"


def test_do_app_command_success_sets_ok_meta(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngineInternalSpec", object)
    engine = _FakeEngine()
    engine.run_processes = {"job-123": object()}
    result = Shareable()
    result.set_return_code(ReturnCode.OK)
    result[ServerCommandKey.DATA] = {"answer": 42}
    engine.send_app_command = MagicMock(return_value=result)
    conn = _MockConnection(
        app_ctx=engine,
        props={
            JobCommandModule.JOB_ID: "job-123",
            ConnProps.CMD_PROPS: {"k": "v"},
        },
    )

    JobCommandModule().do_app_command(conn, ["app_command", "job-123", "topic"])

    assert conn.errors == []
    assert conn.dicts[0][0] == {"answer": 42}
    assert conn.dicts[0][1][MetaKey.STATUS] == "ok"


def test_do_app_command_preserves_zero_timeout(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngineInternalSpec", object)
    engine = _FakeEngine()
    engine.run_processes = {"job-123": object()}
    result = Shareable()
    result.set_return_code(ReturnCode.OK)
    result[ServerCommandKey.DATA] = {"answer": 42}
    engine.send_app_command = MagicMock(return_value=result)
    conn = _MockConnection(
        app_ctx=engine,
        props={
            JobCommandModule.JOB_ID: "job-123",
            ConnProps.CMD_PROPS: {"k": "v"},
            ConnProps.CMD_TIMEOUT: 0,
        },
    )

    JobCommandModule().do_app_command(conn, ["app_command", "job-123", "topic"])

    engine.send_app_command.assert_called_once_with("job-123", "topic", {"k": "v"}, 0)


def test_do_app_command_usage_error_uses_append_error(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "ServerEngineInternalSpec", object)
    conn = _MockConnection(
        app_ctx=_FakeEngine(),
        props={ConnProps.CMD_ENTRY: type("_CmdEntry", (), {"usage": "app_command job_id topic"})()},
    )

    JobCommandModule().do_app_command(conn, ["app_command", "job-123"])

    assert conn.errors
    assert conn.strings == []
    assert conn.errors[0][0] == "Usage: app_command job_id topic"
    assert conn.errors[0][1][MetaKey.STATUS] == "syntax_error"


def test_submit_token_locks_are_weakly_released():
    submitter = {"name": "admin@nvidia.com", "org": "nvidia", "role": "lead"}
    token = "weak-lock-token"
    key = ("study", submitter["name"], submitter["org"], submitter["role"], token)

    lock = JobCommandModule._submit_token_lock("study", submitter, token)

    assert JobCommandModule._submit_token_locks.get(key) is lock
    del lock
    gc.collect()
    assert key not in JobCommandModule._submit_token_locks


@pytest.mark.parametrize("source", ["live", "workspace", "component"])
def test_requested_byte_limit_applies_before_log_response(tmp_path, monkeypatch, source):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path)
    engine = _FakeServerEngine(workspace)
    text = "α" * 10000 + "\nValueError: training failed\n"
    if source == "live":
        log = Path(workspace.get_log_root("job-1")) / "site-1" / "error_log.txt"
        log.parent.mkdir(parents=True)
        log.write_text(text)
    elif source == "workspace":
        engine.job_def_manager.get_storage_component.return_value = _zip_bytes({"site-1/error_log.txt": text})
    else:
        engine.job_def_manager.get_client_data.return_value = text.encode()
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})
    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1", "error_log.txt", "--tail-bytes", "65"])
    assert not conn.errors
    payload, _ = conn.dicts[0]
    returned = payload["logs"]["site-1"]
    assert len(returned.encode("utf-8")) <= 65
    assert returned.endswith("ValueError: training failed\n")
    assert "�" not in returned


@pytest.mark.parametrize("limit", ["0", "-1", "not-an-integer"])
def test_invalid_log_byte_limit_rejected_before_reading(tmp_path, limit):
    engine = _FakeServerEngine(_FakeWorkspace(tmp_path))
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1"})
    JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", "site-1", "--tail-bytes", limit])
    assert conn.errors
    assert not conn.dicts
    engine.job_def_manager.get_client_data.assert_not_called()


@pytest.fixture
def resource_query_engine(monkeypatch):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(JobCommandModule, "_is_resource_job_authorized", staticmethod(lambda *_: True))
    monkeypatch.setattr(job_cmds_module, "sum_job_totals", lambda _: {"derived": True})
    monkeypatch.setattr(job_cmds_module, "sum_study_totals", lambda _: {"derived": True})

    class Reader:
        def __init__(self, workspace_path, *, outputs_archive=None):
            self.path = Path(workspace_path)
            assert self.path.read_bytes() == b"staged archive"

        def read_resource_summary(self):
            return {"job_id": self.path.parent.name, "participants": []}

    monkeypatch.setattr(job_cmds_module, "WorkspaceResourceStatsReader", Reader)

    def create(job_ids=("job-1",)):
        jobs = [
            _FakeListedJob({JobMetaKey.JOB_ID.value: jid, JobMetaKey.STATUS.value: RunStatus.FINISHED_COMPLETED})
            for jid in job_ids
        ]
        engine = _FakeListEngine(jobs)
        engine.resource_query_lock = ObservedLock()
        paths = []

        def stage(jid, download_dir, component, download_file, fl_ctx):
            assert all(not path.exists() for path in paths)
            path = Path(download_dir) / jid / download_file
            path.parent.mkdir(parents=True)
            path.write_bytes(b"staged archive")
            paths.append(path)

        engine.job_def_manager.get_storage_for_download = MagicMock(side_effect=stage)
        return engine, paths, Reader, stage

    return create


def _resource_query_connection(engine):
    job = engine.job_def_manager.jobs[0]
    return _MockConnection(
        app_ctx=engine,
        props={
            JobCommandModule.JOB: job,
            JobCommandModule.JOB_ID: job.job_id,
            ConnProps.ACTIVE_STUDY: "default",
        },
    )


def _invoke_resource_query(kind, conn):
    module = JobCommandModule()
    if kind == "job":
        module.get_job_resources(conn, ["get_job_resources", conn.get_prop(JobCommandModule.JOB_ID)])
    else:
        module.get_study_resources(conn, ["get_study_resources"])


@pytest.mark.parametrize(
    "kind,failure",
    [
        ("job", "staging"),
        ("study", "staging"),
        ("job", "reader"),
        ("study", "reader"),
        ("study", "authorization"),
        ("job", "unexpected"),
        ("study", "unexpected"),
    ],
)
def test_resource_query_slot_and_archives_are_cleaned_up_after_failure(
    resource_query_engine, monkeypatch, kind, failure
):
    engine, paths, reader, stage = resource_query_engine()

    def fail_staging(*args, **kwargs):
        stage(*args, **kwargs)
        raise OSError("staging failed")

    class BrokenReader:
        def __init__(self, workspace_path, *, outputs_archive=None):
            assert Path(workspace_path).exists()
            if failure == "unexpected":
                raise RuntimeError("unexpected reader failure")
            raise job_cmds_module.WorkspaceResourceStatsError("reader failed")

    if failure == "staging":
        engine.job_def_manager.get_storage_for_download.side_effect = fail_staging
    elif failure in {"reader", "unexpected"}:
        monkeypatch.setattr(job_cmds_module, "WorkspaceResourceStatsReader", BrokenReader)
    else:
        monkeypatch.setattr(
            JobCommandModule,
            "_is_resource_job_authorized",
            staticmethod(MagicMock(side_effect=RuntimeError("authorization failed"))),
        )
    failed = _resource_query_connection(engine)
    if failure == "unexpected":
        with pytest.raises(RuntimeError, match="unexpected reader failure"):
            _invoke_resource_query(kind, failed)
    else:
        _invoke_resource_query(kind, failed)
        assert failed.errors or failed.dicts[0][0]["jobs"][0]["resource_data"] == "unavailable"
    assert all(not path.exists() for path in paths)
    assert not engine.resource_query_lock.lock.locked()

    engine.job_def_manager.get_storage_for_download.side_effect = stage
    monkeypatch.setattr(job_cmds_module, "WorkspaceResourceStatsReader", reader)
    monkeypatch.setattr(JobCommandModule, "_is_resource_job_authorized", staticmethod(lambda *_: True))
    retry = _resource_query_connection(engine)
    _invoke_resource_query(kind, retry)
    assert retry.errors == []
    assert retry.dicts
    assert all(not path.exists() for path in paths)


def test_resource_query_early_budget_error_releases_admission_slot(resource_query_engine, monkeypatch):
    engine, paths, _, _ = resource_query_engine()
    monkeypatch.setattr(job_cmds_module, "MAX_STUDY_JOBS", 0)
    conn = _resource_query_connection(engine)
    JobCommandModule().get_study_resources(conn, ["get_study_resources"])
    assert "more than 0 accessible retained jobs" in conn.errors[0][0]
    assert conn.errors[0][1][MetaKey.STATUS] == MetaStatusValue.ERROR
    assert not engine.resource_query_lock.lock.locked()
    _invoke_resource_query("job", _resource_query_connection(engine))
    assert len(paths) == 1 and not paths[0].exists()


@pytest.mark.parametrize("kind", ["job", "study"])
def test_resource_query_reply_failure_releases_slot_for_retry(resource_query_engine, kind):
    engine, paths, _, _ = resource_query_engine()
    failed = _resource_query_connection(engine)
    failed.append_dict = MagicMock(side_effect=RuntimeError("connection closed"))

    with pytest.raises(RuntimeError, match="connection closed"):
        _invoke_resource_query(kind, failed)

    assert all(not path.exists() for path in paths)
    assert not engine.resource_query_lock.lock.locked()
    retry = _resource_query_connection(engine)
    _invoke_resource_query(kind, retry)
    assert retry.errors == []
    assert retry.dicts
    assert all(not path.exists() for path in paths)


@pytest.mark.parametrize("kind", ["job", "study"])
def test_resource_query_context_failure_releases_slot_for_retry(resource_query_engine, kind):
    engine, paths, _, _ = resource_query_engine()
    context = engine.new_context
    engine.new_context = MagicMock(side_effect=RuntimeError("context failed"))

    with pytest.raises(RuntimeError, match="context failed"):
        _invoke_resource_query(kind, _resource_query_connection(engine))

    engine.job_def_manager.get_storage_for_download.assert_not_called()
    assert not engine.resource_query_lock.lock.locked()
    engine.new_context = context
    retry = _resource_query_connection(engine)
    _invoke_resource_query(kind, retry)
    assert retry.errors == []
    assert retry.dicts
    assert all(not path.exists() for path in paths)


@pytest.mark.parametrize(
    "scenario,first_kind,second_kind",
    [
        ("same_server", "job", "study"),
        ("same_server", "study", "job"),
        ("between_archives", "study", "job"),
        ("other_server", "job", "study"),
        ("other_command", "study", None),
    ],
)
def test_resource_queries_hold_one_server_slot_until_cleanup(
    resource_query_engine, monkeypatch, scenario, first_kind, second_kind
):
    engine, paths, _, stage = resource_query_engine(
        ("job-1", "job-2") if scenario == "between_archives" else ("job-1",)
    )
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()

    def blocked_stage(*args, **kwargs):
        stage(*args, **kwargs)
        entered.set()
        release.wait()

    def blocked_totals(participants):
        if len(paths) == 1:
            assert not paths[0].exists()
            entered.set()
            release.wait()
        return {"derived": True}

    if scenario == "between_archives":
        monkeypatch.setattr(job_cmds_module, "sum_job_totals", blocked_totals)
    else:
        engine.job_def_manager.get_storage_for_download.side_effect = blocked_stage
    second_engine, extra_paths = engine, []
    if scenario == "other_server":
        second_engine, extra_paths, _, _ = resource_query_engine()
    first, second = _resource_query_connection(engine), _resource_query_connection(second_engine)
    engine.job_def_manager.list_components = MagicMock(return_value=["workspace"])

    def second_query():
        if second_kind:
            _invoke_resource_query(second_kind, second)
        else:
            JobCommandModule().list_job_components(second, ["list_job_components", "job-1"])
        returned.set()

    busy = scenario in {"same_server", "between_archives"}
    with ThreadGroup(release) as threads:
        threads.start(_invoke_resource_query, first_kind, first)
        assert entered.wait(2), "first query did not reach the held boundary"
        threads.start(second_query)
        if busy:
            assert engine.resource_query_lock.blocked.wait(1), "second query did not contend for the slot"
        assert returned.wait(1), "another query or command was queued"
        assert not release.is_set()
        if busy:
            assert second.errors[0][0] == "resource query busy; retry later"
            assert second.errors[0][1][MetaKey.STATUS] == MetaStatusValue.ERROR
            assert not second.dicts
            assert engine.job_def_manager.get_storage_for_download.call_count == 1
        else:
            assert not second.errors
        if scenario == "other_command":
            assert second.successes
            engine.job_def_manager.list_components.assert_called_once()
        if scenario == "other_server":
            assert second.dicts
            assert not second_engine.resource_query_lock.blocked.is_set()
    assert not first.errors and first.dicts
    assert all(not path.exists() for path in paths + extra_paths)
    if scenario == "between_archives":
        assert len(first.dicts[0][0]["jobs"]) == 2
        assert len(paths) == 2
    retry = _resource_query_connection(engine)
    _invoke_resource_query("job", retry)
    assert not retry.errors and retry.dicts
    assert all(not path.exists() for path in paths)


def _query_resource_archives(monkeypatch, tmp_path, workspace, outputs, *, stored=True, study=False):
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    monkeypatch.setattr(JobCommandModule, "_is_resource_job_authorized", staticmethod(lambda *_: True))
    engine = _FakeListEngine([_finished_job(stored=stored)])
    _use_store(engine, tmp_path, workspace, outputs)
    prepare = engine.job_def_manager.get_storage_for_download
    engine.job_def_manager.get_storage_for_download = MagicMock(wraps=prepare)
    conn = _resource_query_connection(engine)
    if study:
        JobCommandModule().get_study_resources(conn, ["get_study_resources"])
    else:
        JobCommandModule().get_job_resources(conn, ["get_job_resources", "job-1", "--site", "site-1"])
    calls = engine.job_def_manager.get_storage_for_download.call_args_list
    assert all(not Path(call.kwargs["download_dir"]).exists() for call in calls)
    assert not engine.resource_query_lock.locked()
    return conn, [call.kwargs["component"] for call in calls]


@pytest.mark.parametrize(
    "summary_output,stored,study",
    [(False, False, False), (False, True, False), (True, True, False), (False, True, True), (True, True, True)],
)
def test_resource_queries_read_summary_once_for_job_and_site(monkeypatch, tmp_path, summary_output, stored, study):
    summary, participant = _resource_summary(), _participant_summary()
    workspace, outputs = {}, {}
    (outputs if summary_output else workspace)["resource_stats/resource_summary.json"] = canonical_json_bytes(summary)
    if not summary_output:
        outputs["resource_stats/resource_summary.json"] = b"must prefer workspace"
    conn, fetched = _query_resource_archives(monkeypatch, tmp_path, workspace, outputs, stored=stored, study=study)
    assert not conn.errors
    result = conn.dicts[0][0]
    if study:
        assert result["coverage"]["included_jobs"] == 1
        assert result["jobs"][0]["totals"]["resource_utilization"]["cpu_consumed"] == {"cpu_seconds": 1.5}
    else:
        assert result["resource_summary"] == summary
        assert result["participant_summary"] == participant
    assert fetched == ["workspace"] + (["outputs"] if summary_output else [])


@pytest.mark.parametrize(
    "status,message",
    [
        (None, "The selected site is not a participant in this job."),
        ("missing", "The selected site has no accepted resource report."),
        ("disabled", "Resource reporting was disabled for the selected site."),
    ],
)
def test_site_query_returns_actionable_error_from_the_archived_roster(monkeypatch, tmp_path, status, message):
    monkeypatch.setenv("NVFLARE_SECURE_LOGGING", "1")
    summary = _resource_summary()
    summary["participants"][0]["participant_name"] = "site-2"
    if status:
        summary["participants"].append({"participant_name": "site-1", "role": "client", "status": status})
    workspace = {"resource_stats/resource_summary.json": canonical_json_bytes(summary)}

    conn, fetched = _query_resource_archives(monkeypatch, tmp_path, workspace, {})

    assert not conn.dicts
    assert conn.errors == [(message, {MetaKey.STATUS: MetaStatusValue.ERROR, MetaKey.INFO: message})]
    assert fetched == ["workspace"]


@pytest.mark.parametrize("stored,study", [(True, False), (True, True), (False, False), (False, True)])
def test_resource_queries_keep_missing_outputs_unavailable(monkeypatch, tmp_path, stored, study):
    outputs = None if stored else {"resource_stats/resource_summary.json": canonical_json_bytes(_resource_summary())}
    conn, fetched = _query_resource_archives(monkeypatch, tmp_path, {}, outputs, stored=stored, study=study)
    if study:
        result = conn.dicts[0][0]
        assert result["coverage"] == {
            "selected_jobs": 1,
            "included_jobs": 0,
            "unavailable_jobs": 1,
            "nonterminal_jobs": 0,
        }
        assert result["totals"]["resource_utilization"]["cpu_consumed"] == {"status": "unavailable"}
    else:
        assert conn.errors and not conn.dicts
    assert fetched == ["workspace"] + (["outputs"] if stored else [])


def test_resource_reports_survive_the_produced_outputs_split(monkeypatch, tmp_path):
    run = tmp_path / "run"
    files = {
        "resource_stats/resource_summary.json": canonical_json_bytes(_resource_summary()),
        "log.txt": b"log",
    }
    for name, data in files.items():
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    split = link_job_outputs([str(run)])
    assert split is not None
    try:
        split.link_rest()
        assert sorted(split.found) == sorted(name for name in files if name.startswith("resource_stats/"))
        workspace, outputs = [
            {str(path.relative_to(folder)): path.read_bytes() for path in Path(folder).rglob("*") if path.is_file()}
            for folder in (split.rest_dirs[0], split.output_dirs[0])
        ]
        conn, fetched = _query_resource_archives(monkeypatch, tmp_path, workspace, outputs)
        assert not conn.errors
        assert conn.dicts[0][0]["resource_summary"] == _resource_summary()
        assert conn.dicts[0][0]["participant_summary"] == _participant_summary()
        assert fetched == ["workspace", "outputs"]
    finally:
        assert not split.remove()


def _staged_log_deletion_case(tmp_path, monkeypatch, external_log_root=False):
    root = tmp_path / "workspace"
    (root / "startup").mkdir(parents=True)
    (root / "local").mkdir()
    workspace = Workspace(str(root), site_name="server")
    workspace.log_root = str(tmp_path / "external-log-root") if external_log_root else None
    manager = SimpleJobDefManager(uri_root=str(tmp_path / "jobs"))
    store = FilesystemStorage()
    monkeypatch.setattr(manager, "_get_job_store", lambda fl_ctx: store)
    engine = _FakeServerEngine(workspace)
    engine.job_def_manager = manager
    engine.job_runner = JobRunner(str(root))
    engine.get_component = lambda name: manager
    engine.get_client_from_name = lambda name: None
    engine.fire_event = lambda event_type, fl_ctx: None
    fl_ctx = FLContext()
    fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    fl_ctx.put(FLContextKey.CLIENT_NAME, "site-1", private=True, sticky=False)
    peer = FLContext()
    peer.put(ReservedKey.IDENTITY_NAME, "site-1", private=True, sticky=False)
    peer.put(ReservedKey.RUN_NUM, "job-1", private=True, sticky=False)
    fl_ctx.set_peer_context(peer)
    manager.create({JobMetaKey.JOB_ID.value: "job-1"}, b"job content", fl_ctx)
    manager.set_status("job-1", RunStatus.FINISHED_ABORTED, fl_ctx)
    conn = _MockConnection(
        app_ctx=engine,
        props={JobCommandModule.JOB: manager.get_job("job-1", fl_ctx), JobCommandModule.JOB_ID: "job-1"},
    )
    path = Path(client_log_staging_root(workspace)) / "job-1/site-1/log.txt"
    return JobLogReceiver(), fl_ctx, conn, path


@pytest.mark.parametrize("external_log_root", [False, True])
def test_delete_job_removes_closed_partial_logs(tmp_path, monkeypatch, external_log_root):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch, external_log_root)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"retained partial\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    assert path.read_bytes() == b"retained partial\n"
    JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
    assert conn.errors == []
    assert fl_ctx.get_engine().job_def_manager.get_job("job-1", fl_ctx) is None
    assert not path.parent.parent.exists()
    assert list(path.parents[2].iterdir()) == [path.parents[2] / ".lock"]


@pytest.mark.parametrize("rc", [ReturnCode.OK, ReturnCode.TIMEOUT])
def test_delete_job_drains_active_streams_without_recreating_deleted_job(tmp_path, monkeypatch, rc):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    other_receiver = JobLogReceiver()
    first = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: rc}
    second = {KEY_FILE_NAME: "log.json", StreamContextKey.RC: rc}
    receiver._on_chunk_received(b"before deletion\n", first, fl_ctx)
    other_receiver._on_chunk_received(b"other stream\n", second, fl_ctx)
    manager = fl_ctx.get_engine().job_def_manager
    monkeypatch.setattr(manager, "set_client_data", MagicMock(wraps=manager.set_client_data))
    JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
    assert conn.errors == []
    assert path.read_bytes() == b"before deletion\n"
    # A delayed/stale job-store response must not override an explicit deletion.
    with patch.object(manager, "get_job", return_value=conn.get_prop(JobCommandModule.JOB)):
        with pytest.raises(ValueError, match="deleted or unknown job"):
            JobLogReceiver()._on_chunk_received(b"late data", {KEY_FILE_NAME: "late.txt"}, fl_ctx)
    with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing"):
        JobLogReceiver()._register(EventType.SYSTEM_START, fl_ctx)
    assert path.read_bytes() == b"before deletion\n"
    receiver._on_chunk_received(b"after deletion\n", first, fl_ctx)
    assert path.read_bytes() == b"before deletion\nafter deletion\n"
    receiver._on_stream_done(first, fl_ctx)
    assert not path.exists()
    assert path.with_name("log.json").exists()
    other_receiver._on_stream_done(second, fl_ctx)
    assert not path.parent.parent.exists()
    manager.set_client_data.assert_not_called()
    assert manager.get_job("job-1", fl_ctx) is None
    with pytest.raises(ValueError, match="deleted or unknown job"):
        receiver._on_chunk_received(b"late data", {KEY_FILE_NAME: "late.txt"}, fl_ctx)
    assert not path.parent.parent.exists()


def test_failed_job_deletion_retains_partial_logs(tmp_path, monkeypatch):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"retained partial\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    monkeypatch.setattr(
        fl_ctx.get_engine().job_def_manager, "delete", MagicMock(side_effect=RuntimeError("store error"))
    )
    JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
    assert len(conn.errors) == 1
    assert path.read_bytes() == b"retained partial\n"
    assert fl_ctx.get_engine().job_def_manager.get_job("job-1", fl_ctx) is not None
    assert not (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()
    assert not (path.parents[1] / ClientLogStaging.DELETED_MARKER).exists()


def test_receiver_restart_removes_abandoned_deleted_job_logs(tmp_path, monkeypatch):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"retained partial\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    # Simulate a server failure after deletion was recorded but before cleanup.
    with ClientLogStaging(fl_ctx.get_engine().get_workspace()).locked() as staging:
        staging.prepare_delete("job-1")
        fl_ctx.get_engine().job_def_manager.delete("job-1", fl_ctx)
        staging.mark_deleted("job-1")
    restarted = JobLogReceiver()
    with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing"):
        restarted._register(EventType.SYSTEM_START, fl_ctx)
    assert not path.parent.parent.exists()


@pytest.mark.parametrize("failure", [SystemExit("server stopped"), OSError(errno.ENOSPC, "disk full")])
def test_delete_intent_recovers_interruption_after_store_deletion(tmp_path, monkeypatch, failure):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"retained partial\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    with patch.object(ClientLogStaging, "mark_deleted", side_effect=failure):
        if isinstance(failure, SystemExit):
            with pytest.raises(SystemExit):
                JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
        else:
            JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
            assert len(conn.errors) == 1
    assert not fl_ctx.get_engine().job_def_manager.job_exists("job-1", fl_ctx)
    assert path.read_bytes() == b"retained partial\n"
    assert (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()
    with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing"):
        JobLogReceiver()._register(EventType.SYSTEM_START, fl_ctx)
    assert not path.parent.parent.exists()


def test_intent_write_failure_does_not_delete_job(tmp_path, monkeypatch):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"keep log\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    manager = fl_ctx.get_engine().job_def_manager
    monkeypatch.setattr(manager, "delete", MagicMock(wraps=manager.delete))
    with patch("nvflare.app_common.logging.log_staging.os.fsync", side_effect=OSError(errno.ENOSPC, "disk full")):
        JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
    assert len(conn.errors) == 1
    manager.delete.assert_not_called()
    assert manager.job_exists("job-1", fl_ctx)
    assert path.read_bytes() == b"keep log\n"
    # Preparation failure cancels immediately; delayed error uploads need no restart.
    assert path.read_bytes() == b"keep log\n"
    assert not (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()
    late_stream = {KEY_FILE_NAME: "error_log.txt", StreamContextKey.RC: ReturnCode.OK}
    receiver._on_chunk_received(b"delayed error\n", late_stream, fl_ctx)
    receiver._on_stream_done(late_stream, fl_ctx)
    assert manager.get_client_data("job-1", "site-1", "ERRORLOG", fl_ctx) == b"delayed error\n"


def test_new_stream_recovers_intent_after_failed_rollback(tmp_path, monkeypatch):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"keep log\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    manager = fl_ctx.get_engine().job_def_manager
    monkeypatch.setattr(manager, "delete", MagicMock(wraps=manager.delete))
    with patch("nvflare.app_common.logging.log_staging.os.fsync", side_effect=OSError(errno.ENOSPC, "disk full")):
        with patch.object(ClientLogStaging, "cancel_delete", side_effect=PermissionError("rollback unavailable")):
            JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
    assert len(conn.errors) == 1
    manager.delete.assert_not_called()
    assert (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()
    late_stream = {KEY_FILE_NAME: "error_log.txt", StreamContextKey.RC: ReturnCode.OK}
    receiver._on_chunk_received(b"delayed error\n", late_stream, fl_ctx)
    receiver._on_stream_done(late_stream, fl_ctx)
    assert manager.get_client_data("job-1", "site-1", "ERRORLOG", fl_ctx) == b"delayed error\n"
    assert path.read_bytes() == b"keep log\n"
    assert not (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()


@pytest.mark.parametrize("failure", [PermissionError("store unavailable"), NotImplementedError("unsupported")])
def test_new_stream_preserves_unresolved_intent_on_lookup_failure(tmp_path, monkeypatch, failure):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"keep log\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    with ClientLogStaging(fl_ctx.get_engine().get_workspace()).locked() as staging:
        staging.prepare_delete("job-1")
    manager = fl_ctx.get_engine().job_def_manager
    late_stream = {KEY_FILE_NAME: "error_log.txt", StreamContextKey.RC: ReturnCode.OK}
    with patch.object(manager, "job_exists", side_effect=failure):
        with pytest.raises(type(failure)):
            receiver._on_chunk_received(b"delayed error\n", late_stream, fl_ctx)
    assert (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()
    assert path.read_bytes() == b"keep log\n"
    assert not path.with_name("error_log.txt").exists()
    receiver._on_chunk_received(b"delayed error\n", late_stream, fl_ctx)
    receiver._on_stream_done(late_stream, fl_ctx)
    assert manager.get_client_data("job-1", "site-1", "ERRORLOG", fl_ctx) == b"delayed error\n"


def test_new_stream_recovery_cannot_recreate_deleted_job(tmp_path, monkeypatch):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"retained partial\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    manager = fl_ctx.get_engine().job_def_manager
    with ClientLogStaging(fl_ctx.get_engine().get_workspace()).locked() as staging:
        staging.prepare_delete("job-1")
        manager.delete("job-1", fl_ctx)
    with patch.object(manager, "get_job", return_value=conn.get_prop(JobCommandModule.JOB)):
        with pytest.raises(ValueError, match="deleted or unknown job"):
            receiver._on_chunk_received(b"late error", {KEY_FILE_NAME: "error_log.txt"}, fl_ctx)
    assert manager.job_exists("job-1", fl_ctx) is False
    assert not path.parent.parent.exists()


def test_delete_intent_before_store_mutation_preserves_existing_job(tmp_path, monkeypatch):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"keep log\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    with patch.object(fl_ctx.get_engine().job_def_manager, "delete", side_effect=SystemExit("server stopped")):
        with pytest.raises(SystemExit):
            JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
    assert (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()
    assert fl_ctx.get_engine().job_def_manager.job_exists("job-1", fl_ctx)
    with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing"):
        JobLogReceiver()._register(EventType.SYSTEM_START, fl_ctx)
    assert path.read_bytes() == b"keep log\n"
    assert not (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()


@pytest.mark.parametrize("failure", [PermissionError("store unavailable"), NotImplementedError("unsupported"), None])
def test_uncertain_deletion_recovery_preserves_logs_and_intent(tmp_path, monkeypatch, failure):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.TIMEOUT}
    receiver._on_chunk_received(b"keep until confirmed\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    with ClientLogStaging(fl_ctx.get_engine().get_workspace()).locked() as staging:
        staging.prepare_delete("job-1")
    manager = fl_ctx.get_engine().job_def_manager
    lookup = MagicMock(side_effect=failure) if failure else MagicMock(return_value=None)
    with patch.object(manager, "job_exists", lookup):
        with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing"):
            JobLogReceiver()._register(EventType.SYSTEM_START, fl_ctx)
    assert path.read_bytes() == b"keep until confirmed\n"
    assert (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()
    # Confirmed presence cancels the intent, without relying on get_job(None).
    with patch.object(manager, "get_job", return_value=None):
        with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing"):
            JobLogReceiver()._register(EventType.SYSTEM_START, fl_ctx)
    assert path.read_bytes() == b"keep until confirmed\n"
    assert not (path.parents[1] / ClientLogStaging.DELETE_INTENT).exists()


def test_missing_job_metadata_does_not_authorize_removing_logs(tmp_path, monkeypatch):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.OK}
    receiver._on_chunk_received(b"keep on storage outage\n", stream, fl_ctx)
    monkeypatch.setattr(fl_ctx.get_engine().job_def_manager, "get_job", lambda *args: None)
    receiver._on_stream_done(stream, fl_ctx)
    restarted = JobLogReceiver()
    with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing"):
        restarted._register(EventType.SYSTEM_START, fl_ctx)
    assert path.read_bytes() == b"keep on storage outage\n"


def test_duplicate_stream_cannot_truncate_an_active_log(tmp_path, monkeypatch):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.OK}
    receiver._on_chunk_received(b"preserve active log\n", stream, fl_ctx)
    try:
        with pytest.raises(ValueError, match="active stream"):
            JobLogReceiver()._on_chunk_received(b"overwrite", {KEY_FILE_NAME: "log.txt"}, fl_ctx)
        assert path.read_bytes() == b"preserve active log\n"
    finally:
        receiver._on_stream_done(stream, fl_ctx)


@pytest.mark.parametrize("first_operation", ["delete", "publish"])
def test_job_deletion_and_log_publication_are_serialized(tmp_path, monkeypatch, first_operation):
    receiver, fl_ctx, conn, path = _staged_log_deletion_case(tmp_path, monkeypatch)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.OK}
    receiver._on_chunk_received(b"complete log\n", stream, fl_ctx)
    manager = fl_ctx.get_engine().job_def_manager
    entered = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    second_attempted = threading.Event()
    errors = []
    operations = {"delete": manager.delete, "publish": manager.set_client_data}

    def block_first(*args, **kwargs):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test did not release first operation")
        return operations[first_operation](*args, **kwargs)

    def observe_second(*args, **kwargs):
        second_entered.set()
        return operations["publish" if first_operation == "delete" else "delete"](*args, **kwargs)

    monkeypatch.setattr(manager, "delete", block_first if first_operation == "delete" else observe_second)
    monkeypatch.setattr(manager, "set_client_data", block_first if first_operation == "publish" else observe_second)

    def run(operation, second=False):
        try:
            if second:
                second_attempted.set()
            if operation == "delete":
                JobCommandModule().delete_job(conn, ["delete_job", "job-1"])
            else:
                receiver._on_stream_done(stream, fl_ctx)
        except Exception as ex:
            errors.append(ex)

    first = threading.Thread(target=run, args=(first_operation,))
    second = threading.Thread(target=run, args=("publish" if first_operation == "delete" else "delete", True))
    try:
        first.start()
        assert entered.wait(5)
        second.start()
        assert second_attempted.wait(5)
        assert not second_entered.wait(0.1)
    finally:
        release.set()
        first.join(timeout=5)
        if second.ident is not None:
            second.join(timeout=5)
    assert not first.is_alive() and not second.is_alive()
    assert errors == []
    assert conn.errors == []
    assert manager.get_job("job-1", fl_ctx) is None
    assert not path.parent.parent.exists()
    # When deletion wins, the stream is discarded without entering publication.
    assert second_entered.is_set() == (first_operation == "publish")


@pytest.mark.parametrize("target", ["site-1", "all"])
@pytest.mark.parametrize("file_name", ["log.txt", "log.json"])
def test_get_job_log_reads_default_receiver_while_stream_is_open(tmp_path, monkeypatch, target, file_name):
    monkeypatch.setattr(job_cmds_module, "ServerEngine", _FakeServerEngine)
    monkeypatch.setattr(job_cmds_module, "JobDefManagerSpec", object)
    workspace = _FakeWorkspace(tmp_path / "external-log-root")
    engine = _FakeServerEngine(workspace)
    engine.get_client_from_name = lambda name: None
    engine.get_component = lambda name: engine.job_def_manager
    engine.job_def_manager.get_storage_component.return_value = None
    engine.job_def_manager.list_components.return_value = []
    engine.job_def_manager.get_client_data.return_value = None
    job = _FakeListedJob({JobMetaKey.DEPLOY_MAP.value: {"app": ["server", "site-1"]}})
    conn = _MockConnection(app_ctx=engine, props={JobCommandModule.JOB_ID: "job-1", JobCommandModule.JOB: job})
    peer = FLContext()
    peer.put(ReservedKey.IDENTITY_NAME, "site-1", private=True, sticky=False)
    peer.put(ReservedKey.RUN_NUM, "job-1", private=True, sticky=False)
    fl_ctx = FLContext()
    fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    fl_ctx.put(FLContextKey.CLIENT_NAME, "site-1", private=True, sticky=False)
    fl_ctx.set_peer_context(peer)
    receiver = JobLogReceiver()
    stream = {KEY_FILE_NAME: file_name, StreamContextKey.RC: ReturnCode.OK}
    try:
        receiver._on_chunk_received(b"round started\n", stream, fl_ctx)
        engine.job_def_manager.set_client_data.assert_not_called()
        JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", target, file_name])
        payload, _ = conn.dicts.pop()
        assert payload["logs"]["site-1"] == "round started\n"
        # Abort/failure cleanup removes per-job run and external log directories
        # before client streams necessarily reach EOF. Active staging must survive.
        shutil.rmtree(workspace.get_log_root("job-1"))
        receiver._on_chunk_received(b"batch finished\n", stream, fl_ctx)
        JobCommandModule().get_job_log(conn, ["get_job_log", "job-1", target, file_name])
        payload, _ = conn.dicts.pop()
        assert payload["logs"]["site-1"] == "round started\nbatch finished\n"
        engine.job_def_manager.set_client_data.assert_not_called()
        engine.job_def_manager.get_client_data.assert_not_called()
    finally:
        receiver._on_stream_done(stream, fl_ctx)
    args = engine.job_def_manager.set_client_data.call_args.args
    assert args[0] == "job-1"
    assert args[2] == "site-1"
    assert Path(args[1]).read_bytes() == b"round started\nbatch finished\n"
