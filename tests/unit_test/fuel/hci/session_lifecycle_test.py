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
import uuid
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.fl_constant import ReservedKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import FLCommunicationError
from nvflare.apis.shareable import Shareable
from nvflare.app_common.streamers.file_streamer import _KEY_DATA as KEY_DATA
from nvflare.app_common.streamers.file_streamer import _KEY_DATA_SIZE as KEY_DATA_SIZE
from nvflare.app_common.streamers.file_streamer import _KEY_EOF as KEY_EOF
from nvflare.app_common.streamers.file_streamer import _KEY_FILE_SIZE as KEY_FILE_SIZE
from nvflare.app_common.streamers.file_streamer import FileStreamer, _ChunkProducer
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as CellReturnCode
from nvflare.fuel.f3.message import Message
from nvflare.fuel.flare_api.api_spec import AuthenticationError
from nvflare.fuel.flare_api.flare_api import Session, new_session
from nvflare.fuel.hci.client import api as admin_api
from nvflare.fuel.hci.client.api import AdminAPI, ResultKey
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import ProtoKey, ReplyKeyword, StreamChannel
from nvflare.fuel.hci.server import sess
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.hci.server.hci import AdminServer
from nvflare.fuel.hci.server.login import LoginModule
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.stream_runner import TOPIC_STREAM_REQUEST, HeaderKey, ObjectStreamer


class _AdminRequests:
    def __init__(self, monkeypatch, tmp_path):
        self.now = 100
        self.staging = tmp_path
        self.origin = "admin-cell"
        self.peer = object()
        monkeypatch.setattr(sess, "time", SimpleNamespace(time=lambda: self.now))
        monkeypatch.setattr(sess, "threading", SimpleNamespace(Lock=threading.Lock, Thread=Mock()))
        self.verifier = Mock()
        self.verifier.verify.return_value = True
        monkeypatch.setattr(sess, "TokenVerifier", Mock(return_value=self.verifier))
        self.manager = sess.SessionManager(Mock(), idle_timeout=10)
        self.session = self.manager.create_session("operator", "test-org", "lead", self.origin, peer=self.peer)

        identity = Mock(sign=Mock(return_value="test-signature"))
        token = self.session.make_token(identity)
        self.conn_data = json.dumps(
            {
                ProtoKey.DATA: [
                    {ProtoKey.TYPE: ProtoKey.COMMAND, ProtoKey.DATA: "submit_job"},
                    {ProtoKey.TYPE: ProtoKey.TOKEN, ProtoKey.DATA: token},
                ]
            }
        )
        login = LoginModule(self.manager)
        self.server = AdminServer.__new__(AdminServer)
        self.server.engine = None
        self.server.extra_conn_props = None
        self.server.logger = Mock()
        self.server.sess_mgr = self.manager
        self.server.get_id_asserter = Mock(return_value=identity)
        self.server.cmd_reg = Mock(conn_props={})
        self.uploaded = None

        def process(conn, command):
            assert command == "submit_job"
            if login.pre_command(conn, [command]):
                staged_file = conn.get_prop(ConnProps.FILE_LOCATION)
                if staged_file:
                    with open(staged_file, "rb") as archive:
                        self.uploaded = archive.read()
                conn.append_string("handled")

        self.server.cmd_reg.process_command.side_effect = process
        self.streamer = ObjectStreamer(Mock())
        self.engine = ServerEngine.__new__(ServerEngine)
        self.engine.new_context = FLContext
        self.engine.register_stream_processing = self.streamer.register_stream_processing
        self.engine.run_manager = SimpleNamespace(aux_runner=SimpleNamespace(dispatch=self.streamer._handle_request))
        ctx = FLContext()
        ctx.set_prop(ReservedKey.ENGINE, self.engine, private=True, sticky=False)
        FileStreamer.register_stream_processing(
            fl_ctx=ctx,
            channel=StreamChannel.UPLOAD,
            topic="*",
            dest_dir=str(self.staging),
            stream_done_cb=self.server._process_upload,
            prepare_cb=self.server._prepare_upload,
            chunk_consumed_cb=self.server._upload_chunk_consumed,
            remove_file_on_completion=True,
        )

    def message(self, origin, peer, payload):
        headers = {MessageHeaderKey.ORIGIN: origin} if origin is not None else {}
        msg = Message(headers=headers, payload=payload)
        msg.set_prop(MessagePropKey.ADMIN_PEER, peer)
        return msg

    def command(self, origin, peer):
        reply = self.server._process_admin_request(self.message(origin, peer, self.conn_data))
        return _response_data(reply.payload)

    def chunk(self, tx_id, seq, *, origin, peer, data=b"x", size=1, eof=True):
        request = Shareable({KEY_DATA: data, KEY_DATA_SIZE: len(data), KEY_EOF: eof})
        request.set_header(HeaderKey.TX_ID, tx_id)
        request.set_header(HeaderKey.CHANNEL, StreamChannel.UPLOAD)
        request.set_header(HeaderKey.TOPIC, "folder")
        request.set_header(HeaderKey.SEQ, seq)
        if seq == 0:
            request.set_header(HeaderKey.CTX, {"conn_data": self.conn_data, KEY_FILE_SIZE: size})
        msg = self.message(origin, peer, request)
        msg.set_header(MessageHeaderKey.TOPIC, TOPIC_STREAM_REQUEST)
        return self.engine._handle_aux_message(msg).payload

    def upload(self, origin, peer):
        reply = self.chunk(str(uuid.uuid4()), 0, origin=origin, peer=peer)
        if reply.get_return_code() != ReturnCode.OK:
            assert list(self.staging.iterdir()) == []
            return []
        return _response_data(reply.get_header(HeaderKey.END_RESULT))


def _response_data(response):
    return [item[ProtoKey.DATA] for item in json.loads(response)[ProtoKey.DATA]]


@pytest.mark.parametrize(
    "identity",
    [None, ("admin-cell", "other-admin", b"registered-leaf"), ("admin-cell", "operator", b"other-leaf")],
)
def test_login_must_match_registration_on_the_same_transport(admin, monkeypatch, identity):
    cert = SimpleNamespace(fingerprint=lambda _algorithm: b"registered-leaf")
    monkeypatch.setattr("nvflare.fuel.hci.server.login.load_crt_bytes", lambda _data: cert)
    monkeypatch.setattr("nvflare.fuel.hci.server.login.cert_to_dict", lambda _cert: {})
    monkeypatch.setattr("nvflare.fuel.hci.server.login.get_identity_info", lambda _data: {})
    hci = Mock()
    hci.get_id_verifier.return_value.verify_common_name.return_value = True
    transport = SimpleNamespace(admin_registration=identity)
    conn = Connection(
        props={
            ConnProps.CMD_HEADERS: {"cert": b"test-cert", "signature": b"test-signature"},
            ConnProps.HCI_SERVER: hci,
            ConnProps.REQUEST: admin.message(admin.origin, transport, None),
        }
    )
    before = dict(admin.manager.sessions)
    LoginModule(admin.manager).handle_cert_login(conn, ["CERT_LOGIN", "operator"])
    assert _response_data(conn.close()) == ["REJECT"]
    assert admin.manager.sessions == before


@pytest.fixture
def admin(monkeypatch, tmp_path):
    requests = _AdminRequests(monkeypatch, tmp_path)
    try:
        yield requests
    finally:
        requests.manager.end_session_by_id(requests.session.sess_id)
        requests.streamer.shutdown()


@pytest.mark.parametrize("send", ["command", "upload"])
@pytest.mark.parametrize(
    "condition", ["logout", "expiry", "wrong_origin", "missing_origin", "missing_peer", "bad_signature"]
)
def test_only_live_verified_requests_are_accepted(admin, send, condition):
    assert getattr(admin, send)(admin.origin, admin.peer) == ["handled"]
    origin, peer = admin.origin, admin.peer
    if condition == "logout":
        admin.manager.end_session_by_id(admin.session.sess_id)
    elif condition == "expiry":
        admin.session.cert_exp = admin.now + 1
        admin.now += 1
    elif condition == "wrong_origin":
        origin = "different-cell"
    elif condition == "missing_origin":
        origin = None
    elif condition == "missing_peer":
        peer = None
    elif condition == "bad_signature":
        admin.verifier.verify.return_value = False

    result = getattr(admin, send)(origin, peer)
    assert "handled" not in result
    assert ReplyKeyword.SESSION_INACTIVE in result
    assert list(admin.staging.iterdir()) == []


def test_rejected_upload_finishes_on_first_nonterminal_chunk(admin):
    admin.manager.end_session_by_id(admin.session.sess_id)
    producer = _ChunkProducer(BytesIO(b"ab"), chunk_size=1, timeout=1.0)
    producer.produce({}, FLContext())
    assert not producer.eof
    reply = admin.chunk("upload", 0, origin=admin.origin, peer=admin.peer, data=b"a", size=2, eof=False)
    assert producer.process_replies({"server": reply}, {}, FLContext()) == {"server": reply}
    assert ReplyKeyword.SESSION_INACTIVE in _response_data(reply.get_header(HeaderKey.END_RESULT))
    assert list(admin.staging.iterdir()) == []


def test_upload_progress_refreshes_session_and_removes_completed_staging(admin):
    origin, peer = admin.origin, admin.peer
    admin.now += 9
    reply = admin.chunk("upload", 0, origin=origin, peer=peer, data=b"a", size=2, eof=False)
    assert reply.get_return_code() == ReturnCode.OK
    assert admin.session.last_active_time == admin.now
    assert len(list(admin.staging.iterdir())) == 1

    admin.now += 9
    admin.manager.check_sessions()
    reply = admin.chunk("upload", 1, origin=origin, peer=peer, data=b"b")
    assert reply.get_return_code() == ReturnCode.OK
    assert _response_data(reply.get_header(HeaderKey.END_RESULT)) == ["handled"]
    assert admin.uploaded == b"ab"
    assert admin.session.last_active_time == admin.now
    assert list(admin.staging.iterdir()) == []
    assert admin.manager.uploads == {}


def test_idle_upload_is_finalized_and_staging_removed(admin):
    origin, peer = admin.origin, admin.peer
    reply = admin.chunk("upload", 0, origin=origin, peer=peer, size=2, eof=False)
    assert reply.get_return_code() == ReturnCode.OK
    assert len(list(admin.staging.iterdir())) == 1

    admin.now += 11
    admin.manager.check_sessions()

    assert not admin.manager.get_sessions()
    assert admin.streamer.tx_table == {}
    assert list(admin.staging.iterdir()) == []
    assert admin.uploaded is None


def test_later_upload_chunks_must_come_from_original_connection(admin):
    first = admin.chunk("upload", 0, origin=admin.origin, peer=admin.peer, data=b"a", size=2, eof=False)
    assert first.get_return_code() == ReturnCode.OK

    rejected = admin.chunk("upload", 1, origin=admin.origin, peer=object(), data=b"x")
    assert rejected.get_return_code() == CellReturnCode.UNAUTHENTICATED
    admin.server.cmd_reg.process_command.assert_not_called()

    last = admin.chunk("upload", 1, origin=admin.origin, peer=admin.peer, data=b"b")
    assert last.get_return_code() == ReturnCode.OK
    assert admin.uploaded == b"ab"
    assert list(admin.staging.iterdir()) == []


@pytest.fixture
def reconnect_api():
    return AdminAPI(
        user_name="admin",
        admin_config={"ca_cert": "rootCA.pem", "client_cert": "client.crt", "client_key": "client.key"},
        cmd_modules=[],
    )


def test_admin_reconnect_replaces_the_registered_cell(monkeypatch, reconnect_api):
    api = reconnect_api
    api.cell = old_cell = Mock()
    previous_abort_signal = api.session_abort_signal
    replacement = Mock()
    api.token = "old-session"
    api.server_sess_active = True
    api.fire_session_event = Mock()
    expired = Message({}, "idle timeout")
    old_cell.stop.side_effect = lambda: api._handle_session_expired(expired, source_cell=old_cell)
    monkeypatch.setattr(admin_api, "Cell", Mock(return_value=replacement))
    monkeypatch.setattr(admin_api, "NetAgent", Mock())
    api._register_cell = Mock()

    api.connect(timeout=1.0)
    api._handle_session_expired(expired, source_cell=old_cell)

    old_cell.stop.assert_called_once_with()
    replacement.start.assert_called_once_with()
    api._register_cell.assert_called_once_with(replacement, api.session_abort_signal, 1.0)
    assert api.cell is replacement
    assert not api.closed
    replacement.stop.assert_not_called()
    api.fire_session_event.assert_not_called()
    assert previous_abort_signal.triggered
    assert not api.session_abort_signal.triggered
    assert api.token is None
    assert not api.is_ready()


@pytest.mark.parametrize("close_during_registration", [False, True])
def test_close_during_reconnect_releases_the_connection(monkeypatch, reconnect_api, close_during_registration):
    api = reconnect_api
    api.cell = old_cell = Mock()
    api.object_streamer = old_streamer = Mock()
    replacement = Mock()
    create_cell = Mock(return_value=replacement)
    create_streamer = Mock()
    auth = Mock()
    monkeypatch.setattr(admin_api, "Cell", create_cell)
    monkeypatch.setattr(admin_api, "NetAgent", Mock())
    monkeypatch.setattr(admin_api, "Authenticator", Mock(return_value=auth))
    monkeypatch.setattr(admin_api, "ObjectStreamer", create_streamer)

    def register(**kwargs):
        api.close()
        assert kwargs["abort_signal"].triggered
        return "token", "signature", "session", Mock(spec=admin_api.TokenVerifier)

    if close_during_registration:
        auth.authenticate.side_effect = register
    else:
        old_cell.stop.side_effect = api.close

    with pytest.raises(FLCommunicationError, match="admin session was closed"):
        api.connect(timeout=1.0)

    assert api.closed
    assert api.cell is None
    assert api.object_streamer is None
    old_cell.stop.assert_called_once_with()
    old_streamer.shutdown.assert_called_once_with()
    create_streamer.assert_not_called()
    if close_during_registration:
        replacement.start.assert_called_once_with()
        replacement.stop.assert_called_once_with()
    else:
        create_cell.assert_not_called()


def test_failed_admin_login_clears_ready_state():
    api = AdminAPI.__new__(AdminAPI)
    api.server_sess_active = True
    api.fire_session_event = Mock()
    api.debug = Mock()
    api._try_login = Mock(return_value={ResultKey.STATUS: APIStatus.ERROR_AUTHENTICATION})

    assert api.login()[ResultKey.STATUS] == APIStatus.ERROR_AUTHENTICATION
    assert not api.is_ready()


def test_try_connect_propagates_login_rejection():
    session = Session.__new__(Session)
    session.api = Mock(closed=False)
    session.api.login.return_value = {
        ResultKey.STATUS: APIStatus.ERROR_AUTHENTICATION,
        ResultKey.DETAILS: "certificate login rejected",
    }

    with pytest.raises(AuthenticationError, match="certificate login rejected"):
        session.try_connect(1.0)


def test_new_session_closes_connection_and_preserves_login_error(monkeypatch):
    session = Mock()
    session.try_connect.side_effect = AuthenticationError("certificate login rejected")
    session.close.side_effect = RuntimeError("cleanup failed")
    monkeypatch.setattr("nvflare.fuel.flare_api.flare_api.Session", Mock(return_value=session))

    with pytest.raises(AuthenticationError, match="certificate login rejected"):
        new_session("admin", "kit")

    session.close.assert_called_once_with()
