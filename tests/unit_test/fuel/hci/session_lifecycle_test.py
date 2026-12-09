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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.streamers.file_streamer import FileStreamer
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.message import Message
from nvflare.fuel.flare_api.api_spec import SessionClosed
from nvflare.fuel.flare_api.flare_api import Session
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue, ProtoKey, ReplyKeyword
from nvflare.fuel.hci.server import sess
from nvflare.fuel.hci.server.hci import AdminServer
from nvflare.fuel.hci.server.login import LoginModule
from nvflare.private.fed.server.server_engine import ServerEngine


@pytest.fixture(params=["command", "upload"])
def admin_request(monkeypatch, request):
    monkeypatch.setattr(sess, "threading", SimpleNamespace(Lock=threading.Lock, Thread=Mock()))
    verifier = Mock()
    verifier.verify.return_value = True
    monkeypatch.setattr(sess, "TokenVerifier", Mock(return_value=verifier))
    monkeypatch.setattr(FileStreamer, "get_file_location", Mock(return_value="uploaded-job.zip"))
    manager = sess.SessionManager(Mock())
    login = LoginModule.__new__(LoginModule)
    login.session_mgr = manager
    identity = Mock(sign=Mock(return_value="test-signature"))
    session = manager.create_session("operator", "test-org", "lead", "admin-cell")
    token = session.make_token(identity)
    command = "list_jobs"
    conn_data = json.dumps(
        {
            ProtoKey.DATA: [
                {ProtoKey.TYPE: ProtoKey.COMMAND, ProtoKey.DATA: command},
                {ProtoKey.TYPE: ProtoKey.TOKEN, ProtoKey.DATA: token},
            ]
        }
    )

    server = AdminServer.__new__(AdminServer)
    server.engine = Mock()
    server.extra_conn_props = None
    server.logger = Mock()
    server.get_id_asserter = Mock(return_value=identity)
    server.cmd_reg = Mock(conn_props={})

    def process(conn, received_command):
        assert received_command == command
        if login.pre_command(conn, [received_command]):
            conn.append_string("handled")

    server.cmd_reg.process_command.side_effect = process

    def send(origin):
        headers = {MessageHeaderKey.ORIGIN: origin} if origin is not None else {}
        if request.param == "command":
            reply = server._process_admin_request(Message(headers=headers, payload=conn_data)).payload
        else:
            engine = ServerEngine.__new__(ServerEngine)
            engine.new_context = FLContext

            def dispatch(topic, request, fl_ctx):
                stream_ctx = {"conn_data": conn_data}
                return Shareable({"reply": server._process_upload(stream_ctx, fl_ctx)})

            engine.run_manager = SimpleNamespace(aux_runner=SimpleNamespace(dispatch=dispatch))
            reply = engine._handle_aux_message(Message(headers=headers, payload=Shareable())).payload["reply"]
        return [item[ProtoKey.DATA] for item in json.loads(reply)[ProtoKey.DATA]]

    return manager, session, verifier, send


def test_admin_command_requires_current_session(admin_request):
    manager, session, _, send = admin_request

    assert send("admin-cell") == ["handled"]
    manager.end_session_by_id(session.sess_id)

    assert ReplyKeyword.SESSION_INACTIVE in send("admin-cell")
    assert manager.get_sessions() == []


@pytest.mark.parametrize(
    "origin, signature_valid",
    [("different-cell", True), (None, True), ("admin-cell", False)],
    ids=["wrong-origin", "missing-origin", "signature-rejected"],
)
def test_rejected_request_leaves_live_session_usable(admin_request, origin, signature_valid):
    manager, session, verifier, send = admin_request
    verifier.verify.return_value = signature_valid

    rejected = send(origin)
    assert ReplyKeyword.SESSION_INACTIVE in rejected
    assert "handled" not in rejected
    assert manager.get_sessions() == [session]

    verifier.verify.return_value = True
    assert send("admin-cell") == ["handled"]


def test_closed_session_status_takes_precedence_over_generic_error():
    session = Session.__new__(Session)
    reply = {
        ProtoKey.STATUS: APIStatus.ERROR_INACTIVE_SESSION,
        ProtoKey.META: {MetaKey.STATUS: MetaStatusValue.ERROR},
    }
    session.api = Mock(closed=False, session_expired_reason=None, do_command=Mock(return_value=reply))

    with pytest.raises(SessionClosed):
        session._do_command("list_jobs")
