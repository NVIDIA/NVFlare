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

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.signal import Signal
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.streaming.download_service import ProduceRC, _PropKey
from nvflare.fuel.f3.streaming.file_downloader import FileDownloadable
from nvflare.fuel.f3.streaming.transfer_progress import TransferProgressState
from nvflare.fuel.hci.client.api import AdminAPI
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.client.file_transfer import FileTransferModule
from nvflare.fuel.hci.cmd_arg_utils import split_to_args
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import MetaKey, ProtoKey
from nvflare.fuel.hci.server.binary_transfer import BinaryTransfer
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.hci.server.sess import SessionManager
from tests.admin_session_test_utils import register_admin_transport
from tests.timing_utils import isolate_time
from tests.unit_test.fuel.f3.streaming.download_test_utils import (
    make_service_no_monitor,
    pull_request,
    run_monitor_once,
)


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _Cell:
    def __init__(self):
        self.events = []

    def fire_and_forget(self, **kwargs):
        self.events.append(kwargs)


def _new_session(manager, name, cert_exp=None):
    _, grant = register_admin_transport(manager, user=name, cert_exp=cert_exp or 9999999999)
    session, _ = manager.create_session(grant, "org", "role")
    return session


@pytest.fixture
def make_manager(monkeypatch, request):
    def create(cell, clock, idle_timeout=1800):
        time_module = isolate_time(monkeypatch, "nvflare.fuel.hci.server.sess")
        monkeypatch.setattr(time_module, "time", clock)
        monkeypatch.setattr("nvflare.fuel.hci.server.sess.threading.Thread.start", lambda _: None)
        manager = SessionManager(cell, idle_timeout=idle_timeout)
        request.addfinalizer(manager.shutdown)
        return manager

    return create


def test_progress_keeps_only_the_owning_session_alive_past_idle_timeout(make_manager):
    clock = _Clock()
    manager = make_manager(_Cell(), clock, idle_timeout=10)
    progressing = _new_session(manager, "progressing")
    idle = _new_session(manager, "idle")
    progressing_cancel = MagicMock()
    idle_cancel = MagicMock()
    assert manager.bind_download(progressing.sess_id, "tx-progressing", progressing_cancel)
    assert manager.bind_download(idle.sess_id, "tx-idle", idle_cancel)

    clock.advance(9)
    assert not manager.mark_download_active(idle.sess_id, "tx-progressing")
    assert not manager.mark_download_active(progressing.sess_id, "unbound-tx")
    assert manager.mark_download_active(progressing.sess_id, "tx-progressing")
    clock.advance(2)
    manager.check_sessions()

    assert manager.get_sessions() == [progressing]
    progressing_cancel.assert_not_called()
    idle_cancel.assert_called_once_with()

    clock.advance(7)
    assert manager.mark_download_active(progressing.sess_id, "tx-progressing")
    manager.check_sessions()
    assert manager.get_sessions() == [progressing]


def test_stalled_download_and_certificate_expiry_end_the_activity_scope(make_manager):
    clock = _Clock()
    cell = _Cell()
    manager = make_manager(cell, clock, idle_timeout=10)
    stalled = _new_session(manager, "stalled")
    expired_cert = _new_session(manager, "expired-cert", cert_exp=5)
    stalled_cancel = MagicMock()
    expired_cancel = MagicMock()
    assert manager.bind_download(stalled.sess_id, "tx-stalled", stalled_cancel)
    assert manager.bind_download(expired_cert.sess_id, "tx-expired", expired_cancel)

    clock.advance(5)
    assert not manager.mark_download_active(expired_cert.sess_id, "tx-expired")
    manager.check_sessions()
    expired_cancel.assert_called_once_with()

    clock.advance(6)
    manager.check_sessions()
    stalled_cancel.assert_called_once_with()
    assert manager.get_sessions() == []
    assert len(cell.events) == 2


def test_logout_cancels_bound_download_but_completed_download_is_detached(make_manager):
    cell = _Cell()
    manager = make_manager(cell, _Clock())
    active = _new_session(manager, "active")
    completed = _new_session(manager, "completed")
    active_cancel = MagicMock()
    completed_cancel = MagicMock()
    assert manager.bind_download(active.sess_id, "tx-active", active_cancel)
    assert manager.bind_download(completed.sess_id, "tx-completed", completed_cancel)

    manager.end_download(completed.sess_id, "tx-completed")
    manager.end_session_by_id(active.sess_id)
    manager.end_session_by_id(completed.sess_id)

    active_cancel.assert_called_once_with()
    completed_cancel.assert_not_called()
    assert cell.events == []


def test_session_teardown_isolates_notification_and_cancel_failures(make_manager):
    cell = MagicMock()
    cell.fire_and_forget.side_effect = RuntimeError("notification failed")
    manager = make_manager(cell, _Clock())
    session = _new_session(manager, "admin")
    failing_cancel = MagicMock(side_effect=RuntimeError("cancel failed"))
    successful_cancel = MagicMock()
    assert manager.bind_download(session.sess_id, "tx-failing", failing_cancel)
    assert manager.bind_download(session.sess_id, "tx-successful", successful_cancel)

    manager.end_session_by_id(session.sess_id, "idle timeout")

    failing_cancel.assert_called_once_with()
    successful_cancel.assert_called_once_with()
    assert manager.get_sessions() == []
    assert manager.downloads == {}


@pytest.mark.parametrize(
    (
        "admin_timeout",
        "session_idle_timeout",
        "session_monitor_interval",
        "expected_download_timeout",
        "expected_progress_interval",
    ),
    [
        (10, 1800, 5, 1805, 30.0),
        (2400, 1800, 5, 2400, 30.0),
        (20, 9, 5, 20, 3.0),
    ],
)
def test_binary_transfer_binds_verified_progress_and_detaches_on_failure(
    monkeypatch,
    tmp_path,
    admin_timeout,
    session_idle_timeout,
    session_monitor_interval,
    expected_download_timeout,
    expected_progress_interval,
):
    download_root = tmp_path / "download"
    source_folder = download_root / "command-tx" / "job-1"
    source_folder.mkdir(parents=True)
    (source_folder / "result.zip").write_bytes(b"result")

    created = {}

    class _Downloader:
        def __init__(self, **kwargs):
            created.update(kwargs)
            self.tx_id = "stream-tx"
            self.delete_transaction = MagicMock()

        def add_object(self, obj, ref_id=None):
            return "ref-1"

    monkeypatch.setattr("nvflare.fuel.hci.server.binary_transfer.ObjectDownloader", _Downloader)

    session_mgr = MagicMock(idle_timeout=session_idle_timeout, monitor_interval=session_monitor_interval)
    session_mgr.bind_download.return_value = True
    admin = SimpleNamespace(timeout=admin_timeout, sess_mgr=session_mgr)
    cell = MagicMock()
    cell.get_fqcn.return_value = "server"
    engine = MagicMock()
    engine.get_cell.return_value = cell
    session = SimpleNamespace(sess_id="session-1", origin_fqcn="admin-cell")
    conn = Connection(
        props={
            ConnProps.DOWNLOAD_DIR: str(download_root),
            ConnProps.ENGINE: engine,
            ConnProps.ADMIN_SERVER: admin,
            ConnProps.SESSION: session,
        }
    )

    BinaryTransfer().download_folder(conn, "command-tx", "job-1")

    session_mgr.bind_download.assert_called_once()
    assert created["receiver_ids"] == (session.origin_fqcn,)
    assert created["timeout"] == expected_download_timeout
    assert created["progress_interval"] == expected_progress_interval
    progress_cb = created["progress_cb"]
    progress_cb(tx_id="stream-tx", bytes_done=0, state=TransferProgressState.ACTIVE)
    progress_cb(tx_id="stream-tx", bytes_done=10, state=TransferProgressState.ACTIVE)
    progress_cb(tx_id="stream-tx", bytes_done=10, state=TransferProgressState.COMPLETED)
    session_mgr.mark_download_active.assert_called_once_with("session-1", "stream-tx")

    created["transaction_done_cb"](
        "stream-tx",
        "timed_out",
        [],
        tx_path=created["tx_path"],
        session_mgr=created["session_mgr"],
        session_id=created["session_id"],
    )
    session_mgr.end_download.assert_called_once_with("session-1", "stream-tx")


def test_binary_transfer_cancels_bound_download_when_setup_fails(monkeypatch, tmp_path):
    download_root = tmp_path / "download"
    source_folder = download_root / "command-tx" / "job-1"
    source_folder.mkdir(parents=True)
    (source_folder / "result.zip").write_bytes(b"result")

    created = {}

    class _Downloader:
        def __init__(self, **kwargs):
            created.update(kwargs)
            self.tx_id = "stream-tx"
            self.delete_transaction = MagicMock()
            created["downloader"] = self

    monkeypatch.setattr("nvflare.fuel.hci.server.binary_transfer.ObjectDownloader", _Downloader)
    monkeypatch.setattr(
        "nvflare.fuel.hci.server.binary_transfer.add_file", MagicMock(side_effect=RuntimeError("setup failed"))
    )

    session_mgr = MagicMock(idle_timeout=1800, monitor_interval=5)
    session_mgr.bind_download.return_value = True
    admin = SimpleNamespace(timeout=10, sess_mgr=session_mgr)
    cell = MagicMock()
    cell.get_fqcn.return_value = "server"
    engine = MagicMock()
    engine.get_cell.return_value = cell
    session = SimpleNamespace(sess_id="session-1", origin_fqcn="admin-cell")
    conn = Connection(
        props={
            ConnProps.DOWNLOAD_DIR: str(download_root),
            ConnProps.ENGINE: engine,
            ConnProps.ADMIN_SERVER: admin,
            ConnProps.SESSION: session,
        }
    )

    with pytest.raises(RuntimeError, match="setup failed"):
        BinaryTransfer().download_folder(conn, "command-tx", "job-1")

    session_mgr.bind_download.assert_called_once()
    created["downloader"].delete_transaction.assert_called_once_with()


def test_result_download_reference_survives_default_retry_envelope_and_resumes(make_manager, monkeypatch, tmp_path):
    clock = _Clock()
    session_mgr = make_manager(_Cell(), clock, idle_timeout=1800)
    session = _new_session(session_mgr, "admin")
    service = make_service_no_monitor()
    created = {}

    download_root = tmp_path / "download"
    source_folder = download_root / "command-tx" / "job-1"
    source_folder.mkdir(parents=True)
    source = source_folder / "result.bin"
    expected = b"0123456789abcdef"
    source.write_bytes(expected)

    class _Downloader:
        def __init__(
            self,
            cell,
            timeout,
            num_receivers,
            transaction_done_cb,
            progress_cb,
            progress_interval,
            **cb_kwargs,
        ):
            created["timeout"] = timeout
            self.tx_id = service.new_transaction(
                cell=cell,
                timeout=timeout,
                num_receivers=num_receivers,
                transaction_done_cb=transaction_done_cb,
                progress_cb=progress_cb,
                progress_interval=progress_interval,
                **cb_kwargs,
            )
            created["tx_id"] = self.tx_id

        def add_object(self, obj, ref_id=None):
            ref_id = service.add_object(self.tx_id, obj, ref_id=ref_id)
            created["ref_id"] = ref_id
            return ref_id

        def delete_transaction(self):
            service.delete_transaction(self.tx_id)

    def _add_small_file(downloader, file_name):
        return downloader.add_object(FileDownloadable(file_name, chunk_size=4))

    monkeypatch.setattr("nvflare.fuel.hci.server.binary_transfer.ObjectDownloader", _Downloader)
    monkeypatch.setattr("nvflare.fuel.hci.server.binary_transfer.add_file", _add_small_file)

    admin = SimpleNamespace(timeout=10, sess_mgr=session_mgr)
    cell = MagicMock()
    cell.get_fqcn.return_value = "server"
    engine = MagicMock()
    engine.get_cell.return_value = cell
    conn = Connection(
        props={
            ConnProps.DOWNLOAD_DIR: str(download_root),
            ConnProps.ENGINE: engine,
            ConnProps.ADMIN_SERVER: admin,
            ConnProps.SESSION: session,
        }
    )

    BinaryTransfer().download_folder(conn, "command-tx", "job-1")

    tx_id = created["tx_id"]
    ref_id = created["ref_id"]
    assert created["timeout"] == session_mgr.idle_timeout + session_mgr.monitor_interval

    first_reply = service._handle_download(pull_request(ref_id, session.origin_fqcn))
    assert first_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert first_reply.payload[_PropKey.STATUS] == ProduceRC.OK
    received = bytearray(first_reply.payload[_PropKey.DATA])
    committed_state = first_reply.payload[_PropKey.STATE]

    # Simulate all three timed-out requests failing to reach the producer. The final
    # permitted request starts at 29 seconds and can arrive near its 5-second deadline.
    for quiet_seconds in (7, 9, 13, 5):
        clock.advance(quiet_seconds)
        run_monitor_once(service, now=clock.now)
        session_mgr.check_sessions()
        assert service.get_transaction_id(ref_id) == tx_id

    state = committed_state
    while True:
        reply = service._handle_download(pull_request(ref_id, session.origin_fqcn, state=state))
        status = reply.payload[_PropKey.STATUS]
        if status == ProduceRC.EOF:
            break
        assert status == ProduceRC.OK
        received.extend(reply.payload[_PropKey.DATA])
        state = reply.payload[_PropKey.STATE]

    assert len(received) == len(expected)
    assert hashlib.sha256(received).digest() == hashlib.sha256(expected).digest()

    # Legacy receivers settle on the monitor pass after the terminal reply has left
    # the request path. Drive that pass explicitly because this test suppresses the
    # real monitor thread.
    run_monitor_once(service, now=service._tx_table[tx_id].last_active_time)
    assert not source_folder.exists()
    assert session_mgr.downloads == {}


def test_progressing_download_outlives_idle_timeout_with_matching_size_and_hash(make_manager, monkeypatch, tmp_path):
    clock = _Clock()
    manager = make_manager(_Cell(), clock, idle_timeout=5)
    session = _new_session(manager, "admin")
    source = tmp_path / "result.bin"
    expected = b"0123456789abcdef"
    source.write_bytes(expected)
    service = make_service_no_monitor()

    def progress_cb(tx_id, bytes_done, state, **kwargs):
        if bytes_done > 0 and state == TransferProgressState.ACTIVE:
            manager.mark_download_active(session.sess_id, tx_id)

    tx_id = service.new_transaction(
        cell=MagicMock(),
        timeout=100,
        num_receivers=1,
        progress_cb=progress_cb,
        progress_interval=0,
        transaction_done_cb=lambda finished_tx_id, *_args: manager.end_download(session.sess_id, finished_tx_id),
    )
    ref_id = service.add_object(tx_id, FileDownloadable(str(source), chunk_size=4))
    assert manager.bind_download(session.sess_id, tx_id, lambda: service.delete_transaction(tx_id))

    received = bytearray()
    state = None
    while True:
        reply = service._handle_download(pull_request(ref_id, "admin-cell", state=state))
        status = reply.payload[_PropKey.STATUS]
        if status == ProduceRC.EOF:
            break
        received.extend(reply.payload[_PropKey.DATA])
        state = reply.payload[_PropKey.STATE]
        clock.advance(4)
        manager.check_sessions()
        assert manager.get_sessions() == [session]

    assert clock.now > manager.idle_timeout
    assert len(received) == len(expected)
    assert hashlib.sha256(received).digest() == hashlib.sha256(expected).digest()
    service.delete_transaction(tx_id)
    assert manager.downloads == {}


def test_session_expiry_aborts_active_download():
    api = AdminAPI.__new__(AdminAPI)
    api.session_expired_reason = None
    api.session_abort_signal = Signal()
    api.debug = MagicMock()
    api.close = MagicMock()
    api.fire_session_event = MagicMock()

    message = SimpleNamespace(payload="idle timeout")
    api._handle_session_expired(message)

    assert api.session_expired_reason == "idle timeout"
    assert api.session_abort_signal.triggered
    assert api.session_abort_signal.value == "idle timeout"
    api.close.assert_called_once_with()


@pytest.mark.parametrize("error", [None, "aborted"], ids=["success", "failure"])
def test_download_receives_in_private_staging_and_removes_it(monkeypatch, tmp_path, error):
    destination = tmp_path / "results" / "result"
    data = b"downloaded bytes"

    def receive(location, **_kwargs):
        staging = Path(location)
        assert staging.parent == destination.parent
        if os.name == "posix":
            assert staging.stat().st_mode & 0o077 == 0
        incoming = staging / "incoming"
        incoming.write_bytes(data)
        return error, str(incoming)

    monkeypatch.setattr("nvflare.fuel.hci.client.api.downloader.download_file", receive)
    api = AdminAPI.__new__(AdminAPI)
    api.cell = MagicMock()
    api.file_download_progress_timeout = 1
    api.session_abort_signal = Signal()
    api.logger = MagicMock()
    api._print_hci = MagicMock()

    size = api.download_file("server", "ref-1", str(destination))

    if error:
        assert size is None
        assert list(destination.parent.iterdir()) == []
    else:
        assert size == len(data)
        assert destination.read_bytes() == data
        assert list(destination.parent.iterdir()) == [destination]


def test_pull_folder_failure_removes_only_its_own_transaction_directory(tmp_path):
    module = FileTransferModule(str(tmp_path), str(tmp_path))
    existing = tmp_path / "job-1__tx-1"
    existing.mkdir()
    (existing / "previous-result").write_bytes(b"complete")
    failure = {ProtoKey.STATUS: APIStatus.ERROR_RUNTIME, ProtoKey.DETAILS: "download failed"}
    api = MagicMock()
    api.server_execute.return_value = {
        ProtoKey.STATUS: APIStatus.SUCCESS,
        ProtoKey.META: {
            MetaKey.FILES: [["result", "ref-1"]],
            MetaKey.TX_ID: "tx-1",
            MetaKey.SOURCE_FQCN: "server",
        },
    }

    def fail_transfer(command):
        _, _, local_tx_id, _, folder_name, _, _ = split_to_args(command)
        tx_path = tmp_path / f"{folder_name}__{local_tx_id}"
        assert tx_path.is_dir()
        assert tx_path != existing
        (tx_path / "partial-result").write_bytes(b"incomplete")
        return failure

    api.do_command.side_effect = fail_transfer
    command_entry = MagicMock()
    command_entry.full_command_name.return_value = "download_job"
    ctx = MagicMock()
    ctx.get_command_entry.return_value = command_entry
    ctx.get_api.return_value = api

    assert module.pull_folder(["pull_folder", "job-1"], ctx) == failure
    assert list(tmp_path.iterdir()) == [existing]
    assert (existing / "previous-result").read_bytes() == b"complete"


@pytest.mark.parametrize("props", [None, {"outputs_only": True}])
def test_pull_folder_forwards_command_props_to_the_server(tmp_path, props):
    module = FileTransferModule(str(tmp_path), str(tmp_path))
    api = MagicMock()
    api.server_execute.return_value = {ProtoKey.STATUS: APIStatus.SUCCESS, ProtoKey.META: {}}
    command_entry = MagicMock()
    command_entry.full_command_name.return_value = "download_job"
    ctx = MagicMock()
    ctx.get_command_entry.return_value = command_entry
    ctx.get_api.return_value = api
    ctx.get_command_props.return_value = props

    module.pull_folder(["download_job", "job-1"], ctx)

    api.server_execute.assert_called_once_with("download_job job-1", props=props)


@pytest.mark.parametrize("reply_meta", [None, {MetaKey.OUTPUTS_NOTE: "the whole job was downloaded because x"}])
def test_download_folder_adds_reply_meta_beside_the_file_list(monkeypatch, tmp_path, reply_meta):
    source_folder = tmp_path / "download" / "command-tx" / "job-1"
    source_folder.mkdir(parents=True)
    (source_folder / "meta.json").write_text("{}")

    class _Downloader:
        def __init__(self, **kwargs):
            self.tx_id = "stream-tx"
            self.delete_transaction = MagicMock()

        def add_object(self, obj, ref_id=None):
            return "ref-1"

    monkeypatch.setattr("nvflare.fuel.hci.server.binary_transfer.ObjectDownloader", _Downloader)
    session_mgr = MagicMock(idle_timeout=60.0, monitor_interval=5.0)
    session_mgr.bind_download.return_value = True
    engine = MagicMock()
    engine.get_cell.return_value.get_fqcn.return_value = "server"
    conn = Connection(
        props={
            ConnProps.DOWNLOAD_DIR: str(tmp_path / "download"),
            ConnProps.ENGINE: engine,
            ConnProps.ADMIN_SERVER: SimpleNamespace(timeout=10.0, sess_mgr=session_mgr),
            ConnProps.SESSION: SimpleNamespace(sess_id="session-1", origin_fqcn="admin-cell"),
        }
    )
    conn.append_string = MagicMock()

    BinaryTransfer().download_folder(conn, "command-tx", "job-1", reply_meta=reply_meta)

    meta = conn.append_string.call_args.kwargs["meta"]
    assert meta[MetaKey.FILES] and meta[MetaKey.TX_ID] == "command-tx"
    for key, value in (reply_meta or {}).items():
        assert meta[key] == value
    if reply_meta is None:
        assert MetaKey.OUTPUTS_NOTE not in meta


def test_pull_folder_passes_the_servers_outputs_only_report_to_the_caller(tmp_path):
    module = FileTransferModule(str(tmp_path), str(tmp_path))
    api = MagicMock()
    api.server_execute.return_value = {
        ProtoKey.STATUS: APIStatus.SUCCESS,
        ProtoKey.META: {
            MetaKey.FILES: [["meta.json", "ref-1"]],
            MetaKey.TX_ID: "tx-1",
            MetaKey.SOURCE_FQCN: "server",
            MetaKey.OUTPUTS_NOTE: "the whole job was downloaded because it produced no output files",
            MetaKey.OUTPUTS_ONLY: False,
        },
    }
    api.do_command.return_value = {ProtoKey.STATUS: APIStatus.SUCCESS}
    command_entry = MagicMock()
    command_entry.full_command_name.return_value = "download_job"
    ctx = MagicMock()
    ctx.get_command_entry.return_value = command_entry
    ctx.get_api.return_value = api

    result = module.pull_folder(["download_job", "job-1"], ctx)

    assert (
        result[ProtoKey.META][MetaKey.OUTPUTS_NOTE]
        == "the whole job was downloaded because it produced no output files"
    )
    assert result[ProtoKey.META][MetaKey.OUTPUTS_ONLY] is False
    assert MetaKey.FILES not in result[ProtoKey.META]


def test_pull_folder_unzips_a_mapped_archive_into_the_named_folder(tmp_path):
    import zipfile

    module = FileTransferModule(str(tmp_path), str(tmp_path))
    archives = {
        "workspace.zip": {"log.txt": b"current log"},
        # a declared log is in both archives; the outputs archive's copy is from when the outputs were stored
        "outputs.zip": {"app_server/FL_global_model.pt": b"model", "log.txt": b"older log"},
    }
    api = MagicMock()
    api.server_execute.return_value = {
        ProtoKey.STATUS: APIStatus.SUCCESS,
        ProtoKey.META: {
            MetaKey.FILES: [["workspace.zip", "ref-1"], ["outputs.zip", "ref-2"]],
            MetaKey.TX_ID: "tx-1",
            MetaKey.SOURCE_FQCN: "server",
            MetaKey.UNZIP_INTO: {"outputs.zip": "workspace", "bad.zip": "../escape"},
        },
    }

    def download(command):
        _, _, local_tx_id, _, folder_name, name, *_ = split_to_args(command)
        file_path = Path(module.download_dir).resolve() / f"{folder_name}__{local_tx_id}" / name
        with zipfile.ZipFile(file_path, "w") as z:
            for member, data in archives[name].items():
                z.writestr(member, data)
        return {ProtoKey.STATUS: APIStatus.SUCCESS, ProtoKey.APP_DATA: str(file_path)}

    api.do_command.side_effect = download
    command_entry = MagicMock()
    command_entry.full_command_name.return_value = "download_job"
    ctx = MagicMock()
    ctx.get_command_entry.return_value = command_entry
    ctx.get_api.return_value = api

    result = module.pull_folder(["download_job", "job-1"], ctx)

    workspace = os.path.join(result[ProtoKey.META][MetaKey.LOCATION], "workspace")
    assert sorted(
        os.path.relpath(os.path.join(d, f), workspace) for d, _, files in os.walk(workspace) for f in files
    ) == [os.path.join("app_server", "FL_global_model.pt"), "log.txt"]
    with open(os.path.join(workspace, "log.txt"), "rb") as f:
        assert f.read() == b"current log"  # the workspace archive's copy wins


def test_unzip_targets_keep_only_plain_folder_names():
    targets = FileTransferModule._unzip_targets(
        {"outputs.zip": "workspace", "a.zip": "../up", "b.zip": "x/y", "../c.zip": "workspace", "d.zip": ""}
    )

    assert targets == {"outputs.zip": "workspace"}


def test_logout_after_expiry_does_not_use_stopped_messenger():
    api = AdminAPI.__new__(AdminAPI)
    api.closed = True
    api.in_logout = False
    api.session_expired_reason = "idle timeout"
    api.server_execute = MagicMock()

    assert api.logout() is None
    api.server_execute.assert_not_called()


def test_logout_without_cell_closes_without_sending():
    api = AdminAPI.__new__(AdminAPI)
    api.closed = False
    api.in_logout = False
    api.cell = None
    api.close = MagicMock()
    api.server_execute = MagicMock()

    assert api.logout() is None
    api.close.assert_called_once_with()
    api.server_execute.assert_not_called()


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.fuel.hci.server.sess",
    )
