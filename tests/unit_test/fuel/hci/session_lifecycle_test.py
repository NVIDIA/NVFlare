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

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.message import Message
from nvflare.fuel.flare_api.api_spec import SessionClosed
from nvflare.fuel.flare_api.flare_api import Session
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import MetaKey, MetaStatusValue, ProtoKey, ReplyKeyword
from nvflare.fuel.hci.server import sess
from nvflare.fuel.hci.server.constants import ConnProps
from nvflare.fuel.hci.server.login import LoginModule


@pytest.mark.parametrize("streamed_upload", [False, True], ids=["command", "upload"])
def test_admin_command_requires_current_session(monkeypatch, streamed_upload):
    monkeypatch.setattr(sess, "threading", SimpleNamespace(Lock=threading.Lock, Thread=Mock()))
    monkeypatch.setattr(sess, "TokenVerifier", Mock(return_value=Mock(verify=Mock(return_value=True))))
    manager = sess.SessionManager(Mock())
    login = LoginModule.__new__(LoginModule)
    login.session_mgr = manager
    identity = Mock(sign=Mock(return_value="test-signature"))
    session = manager.create_session("operator", "test-org", "lead", "admin-cell")
    token = session.make_token(identity)
    conn = Connection(props={ConnProps.HCI_SERVER: Mock(get_id_asserter=Mock(return_value=identity))})
    if streamed_upload:
        conn.set_prop(ConnProps.UPLOAD_ORIGIN, "admin-cell")
        conn.set_prop(ConnProps.FILE_LOCATION, "uploaded-job.zip")
    else:
        request = Message(headers={MessageHeaderKey.ORIGIN: "admin-cell"})
        conn.set_prop(ConnProps.REQUEST, request)
    conn.request = {ProtoKey.DATA: [{ProtoKey.TYPE: ProtoKey.TOKEN, ProtoKey.DATA: token}]}

    assert login.pre_command(conn, ["list_jobs"]) is True
    assert conn.get_prop(ConnProps.SESSION) is session
    manager.end_session_by_id(session.sess_id)

    assert login.pre_command(conn, ["list_jobs"]) is False
    assert any(item[ProtoKey.DATA] == ReplyKeyword.SESSION_INACTIVE for item in conn.buffer.data)
    assert manager.get_sessions() == []


def test_closed_session_status_takes_precedence_over_generic_error():
    session = Session.__new__(Session)
    reply = {
        ProtoKey.STATUS: APIStatus.ERROR_INACTIVE_SESSION,
        ProtoKey.META: {MetaKey.STATUS: MetaStatusValue.ERROR},
    }
    session.api = Mock(closed=False, session_expired_reason=None, do_command=Mock(return_value=reply))

    with pytest.raises(SessionClosed):
        session._do_command("list_jobs")
