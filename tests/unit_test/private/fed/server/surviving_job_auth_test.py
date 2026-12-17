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

from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import RunProcessKey, ServerCommandKey, ServerCommandNames
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.fuel.f3.cellnet.defs import CellChannelTopic, MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.streaming.stream_const import STREAM_CHANNEL, STREAM_DATA_TOPIC
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, sign_content
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, ClientType, new_cell_message
from nvflare.private.fed.server.client_manager import ClientManager
from nvflare.private.fed.server.fed_server import FederatedServer


@pytest.fixture(scope="module")
def signing_identity():
    key, public_key = generate_keys()
    return key, generate_cert(Identity("server"), Identity("server"), key, public_key)


@pytest.fixture(params=["site-1", "relay.site-1"])
def surviving_job(request, signing_identity):
    key, cert = signing_identity
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.cell = SimpleNamespace(get_fqcn=lambda: "server")
    server._get_id_asserter = lambda: SimpleNamespace(cert=cert)
    server.client_manager = manager = ClientManager()
    login = new_cell_message(
        {
            CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR,
            CellMessageHeaderKeys.CLIENT_NAME: "site-1",
            CellMessageHeaderKeys.CLIENT_IP: "127.0.0.1",
            MessageHeaderKey.ORIGIN: request.param,
        },
        Shareable(),
    )
    original = manager.authenticate(login, FLContext())
    server.engine = SimpleNamespace(
        lock=Lock(), run_processes={"job-a": {RunProcessKey.PARTICIPANTS: {original.token: original}}}
    )
    replacement = manager.authenticate(login, FLContext())
    assert replacement.token != original.token
    assert original.token not in manager.clients

    def message(origin=None, name="site-1", token=None, signature=None, peer=None, **headers):
        token = original.token if token is None else token
        origin = f"{request.param}.job-a" if origin is None else origin
        msg = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: origin,
                MessageHeaderKey.DESTINATION: "server",
                MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                CellMessageHeaderKeys.CLIENT_NAME: name,
                CellMessageHeaderKeys.TOKEN: token,
                CellMessageHeaderKeys.TOKEN_SIGNATURE: signature or sign_content(name + token, key),
                **headers,
            },
            None,
        )
        msg.set_prop(MessagePropKey.ENDPOINT, Endpoint(peer or origin))
        return msg

    return server, original, replacement, message


def test_surviving_job_streams_and_recovery_query(surviving_job):
    server, original, replacement, message = surviving_job
    assert server._validate_auth_headers(message(peer=original.get_fqcn())) is None
    query = message(
        **{
            MessageHeaderKey.CHANNEL: CellChannel.SERVER_PARENT_LISTENER,
            MessageHeaderKey.TOPIC: ServerCommandNames.GET_CLIENTS,
            CellMessageHeaderKeys.JOB_ID: "job-a",
        }
    )
    assert server._validate_auth_headers(query) is None
    reply = server._listen_command(query)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload[ServerCommandKey.CLIENTS] == {}
    assert set(server.client_manager.clients) == {replacement.token}
    assert server._validate_auth_headers(message(origin=replacement.get_fqcn(), token=replacement.token)) is None


@pytest.mark.parametrize(
    "case",
    [
        "parent",
        "other-job",
        "descendant",
        "other-site",
        "wrong-name",
        "unknown-token",
        "bad-signature",
        "untrusted-peer",
        "finished",
        "disabled",
        "missing-fqcn",
        "removed-participant",
    ],
)
def test_superseded_token_remains_job_scoped(surviving_job, case):
    server, original, _, message = surviving_job
    kwargs = {}
    if case == "parent":
        kwargs["origin"] = original.get_fqcn()
    elif case == "other-job":
        kwargs["origin"] = f"{original.get_fqcn()}.job-b"
        server.engine.run_processes["job-b"] = {RunProcessKey.PARTICIPANTS: {}}
    elif case == "descendant":
        kwargs["origin"] = f"{original.get_fqcn()}.job-a.child"
    elif case == "other-site":
        kwargs["origin"] = "site-2.job-a"
    elif case == "wrong-name":
        kwargs["name"] = "site-2"
    elif case == "unknown-token":
        kwargs["token"] = "unknown"
    elif case == "bad-signature":
        kwargs["signature"] = b"invalid"
    elif case == "untrusted-peer":
        kwargs["peer"] = "site-2"
    elif case == "finished":
        server.engine.run_processes.clear()
    elif case == "disabled":
        server.client_manager.disable_client("site-1")
    elif case == "missing-fqcn":
        original.set_fqcn(None)
    elif case == "removed-participant":
        server.engine.run_processes["job-a"][RunProcessKey.PARTICIPANTS].clear()
    reply = server._validate_auth_headers(message(**kwargs))
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


def test_surviving_job_cannot_query_another_job(surviving_job):
    server, _, _, message = surviving_job
    server.engine.run_processes["job-b"] = {RunProcessKey.PARTICIPANTS: {}}
    reply = server._listen_command(
        message(
            **{
                MessageHeaderKey.TOPIC: ServerCommandNames.GET_CLIENTS,
                CellMessageHeaderKeys.JOB_ID: "job-b",
            }
        )
    )
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


@pytest.fixture
def heartbeat_site(surviving_job):
    server, _, _, _ = surviving_job
    server.engine.new_context = lambda: nullcontext(FLContext())
    server.engine.fire_event = MagicMock()
    server.server_state = SimpleNamespace(heartbeat=lambda ctx: {})
    server.tokens = {}
    server.task_meta_info = MagicMock(return_value={})
    server.admin_server = None
    server._sync_client_jobs = MagicMock(return_value=[])
    return surviving_job


@pytest.mark.parametrize("remove", ["job", "participant"])
def test_job_heartbeat_cannot_restore_site_registration(heartbeat_site, remove):
    server, original, replacement, message = heartbeat_site
    server.client_manager.remove_client(replacement.token)
    assert not server.client_manager.clients
    assert server._validate_auth_headers(message()) is None
    heartbeat = message(
        **{
            MessageHeaderKey.CHANNEL: CellChannel.SERVER_MAIN,
            MessageHeaderKey.TOPIC: CellChannelTopic.HEART_BEAT,
        }
    )
    heartbeat.payload = Shareable()
    reply = server._validate_auth_headers(heartbeat)
    if reply is None:
        # Mirror dispatch so the regression also detects actual token promotion.
        reply = server.client_heartbeat(heartbeat)
    assert original.token not in server.client_manager.clients
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    server.engine.fire_event.assert_not_called()
    assert server._validate_auth_headers(message()) is None

    if remove == "job":
        server.engine.run_processes.clear()
    else:
        server.engine.run_processes["job-a"][RunProcessKey.PARTICIPANTS].clear()
    for origin in (original.get_fqcn(), f"{original.get_fqcn()}.job-a"):
        reply = server._validate_auth_headers(message(origin=origin))
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


def test_parent_heartbeat_can_still_restore_site_registration(heartbeat_site):
    server, _, replacement, message = heartbeat_site
    server.client_manager.remove_client(replacement.token)
    heartbeat = message(
        origin=replacement.get_fqcn(),
        token=replacement.token,
        **{
            MessageHeaderKey.CHANNEL: CellChannel.SERVER_MAIN,
            MessageHeaderKey.TOPIC: CellChannelTopic.HEART_BEAT,
        },
    )
    heartbeat.payload = Shareable()
    assert server._validate_auth_headers(heartbeat) is None
    reply = server.client_heartbeat(heartbeat)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert set(server.client_manager.clients) == {replacement.token}
    assert server.client_manager.clients[replacement.token].get_fqcn() == replacement.get_fqcn()
