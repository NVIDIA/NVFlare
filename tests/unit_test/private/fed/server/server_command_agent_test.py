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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.client import Client
from nvflare.apis.fl_constant import FedEventHeader, FLContextKey, ReservedKey
from nvflare.apis.fl_constant import ReturnCode as FLReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.fuel.f3.cellnet.core_cell import ReturnCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.private.aux_runner import AuxRunner
from nvflare.private.defs import CellMessageHeaderKeys, InternalFLContextKey
from nvflare.private.fed.server.server_command_agent import ServerCommandAgent
from nvflare.private.fed.server.server_commands import ServerCommands
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.widgets.fed_event import ServerFedEventRunner


class TestAuxCommunicateAuthCheck:
    """Verify that aux_communicate returns early when authentication fails."""

    def test_dispatch_not_called_on_auth_failure(self):
        mock_engine = MagicMock()
        mock_fl_ctx = MagicMock()
        mock_engine.new_context.return_value.__enter__ = MagicMock(return_value=mock_fl_ctx)
        mock_engine.new_context.return_value.__exit__ = MagicMock(return_value=False)
        mock_fl_ctx.get_engine.return_value = mock_engine

        # authentication_check returns an error string
        mock_engine.server.server_state.aux_communicate.return_value = "state_ok"
        mock_engine.server.authentication_check.return_value = "auth_failed"

        agent = ServerCommandAgent(engine=mock_engine, cell=MagicMock())

        request = CellMessage()
        request.payload = {"test": "data"}
        request.set_header(MessageHeaderKey.TOPIC, "test_topic")
        result = agent.aux_communicate(request)

        assert not mock_engine.dispatch.called, "engine.dispatch should NOT be called when authentication fails"
        assert result is not None, "aux_communicate should return an error reply, not None"
        assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR


def test_aux_communicate_binds_authenticated_sender_for_job_log_streams():
    engine = MagicMock()
    fl_ctx = FLContext()
    fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    engine.new_context.return_value.__enter__.return_value = fl_ctx
    engine.server.server_state.aux_communicate.return_value = {}
    engine.server.authentication_check.return_value = None
    engine.dispatch.return_value = Shareable()
    request = CellMessage(
        {MessageHeaderKey.TOPIC: "log_stream", CellMessageHeaderKeys.CLIENT_NAME: "site-1"}, Shareable()
    )

    with patch("nvflare.private.fed.server.server_command_agent.gen_new_peer_ctx", return_value=FLContext()):
        result = ServerCommandAgent(engine=engine, cell=MagicMock()).aux_communicate(request)

    assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert fl_ctx.get_prop(FLContextKey.CLIENT_NAME) == "site-1"
    engine.dispatch.assert_called_once_with(topic="log_stream", request=request.payload, fl_ctx=fl_ctx)


@pytest.mark.parametrize(
    "name, token, origin, endpoint, connector, accepted",
    [
        ("site-1", "token-1", "site-1.job-a", "server", "backbone", True),
        ("site-1", "token-1", "site-1.job-a", "server", "in-process", True),
        ("site-1", "token-1", "site-1.job-a", "server", "ad-hoc", False),
        ("site-1", "token-1", "site-1.job-a", "site-1.job-a", "ad-hoc", False),
        ("site-1", "token-1", "site-1.job-a", None, "backbone", False),
        ("site-1", "token-1", "site-1.job-b", "server", "backbone", False),
        ("site-1", "token-1", "site-2.job-a", "server", "backbone", False),
        ("site-1", "token-2", "site-1.job-a", "server", "backbone", False),
        ("site-1", None, "site-1.job-a", "server", "backbone", False),
        ("site-1", "unknown", "site-1.job-a", "server", "backbone", False),
        ("site-2", "token-2", "relay.site-2.job-a", "server", "backbone", True),
        ("site-2", "token-2", "site-2.job-a", "server", "backbone", False),
        ("server_parent", "token-3", "server_parent.job-a", "server", "backbone", True),
    ],
)
def test_job_fed_events_require_registered_sender_on_custom_topic(name, token, origin, endpoint, connector, accepted):
    engine = MagicMock()
    ctx = FLContext()
    ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    ctx.put(ReservedKey.RUN_NUM, "job-a", private=True, sticky=False)
    engine.new_context.return_value.__enter__.return_value = ctx
    engine.server.authentication_check.return_value = None
    clients = [Client("site-1", "token-1"), Client("site-2", "token-2"), Client("server_parent", "token-3")]
    clients[1].set_fqcn("relay.site-2")
    engine.server.client_manager.clients = {client.token: client for client in clients}
    cell = MagicMock()
    cell.core_cell.bb_int_connector.handle = "backbone"
    receiver = ServerFedEventRunner(topic="custom.events")
    receiver.poster = MagicMock()
    aux = AuxRunner(engine)
    aux.register_aux_message_handler(receiver.topic, receiver._receive)
    engine.dispatch = aux.dispatch
    event = Shareable()
    event.set_peer_props({ReservedKey.IDENTITY_NAME: name, InternalFLContextKey.VERIFIED_AUX_CLIENT_NAME: name})
    event.set_header(FedEventHeader.EVENT_TYPE, "fed.test")
    event.set_header(FedEventHeader.TIMESTAMP, 1.0)
    event.set_header(FedEventHeader.EVENT_ID, "event-1")
    request = CellMessage(
        {
            MessageHeaderKey.TOPIC: receiver.topic,
            MessageHeaderKey.ORIGIN: origin,
            CellMessageHeaderKeys.CLIENT_NAME: name,
            CellMessageHeaderKeys.TOKEN: token,
        },
        event,
    )
    if endpoint:
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(endpoint))
    if connector == "in-process":
        parent = MagicMock()
        parent.communicator.local_endpoint = request.get_prop(MessagePropKey.ENDPOINT)
        cell.core_cell.ALL_CELLS = {"server": parent}
    else:
        request.set_prop(MessagePropKey.CONNECTION, SimpleNamespace(connector=SimpleNamespace(handle=connector)))

    result = ServerCommandAgent(engine, cell).aux_communicate(request)

    assert result.payload.get_return_code() == (FLReturnCode.OK if accepted else FLReturnCode.BAD_PEER_CONTEXT)
    assert receiver.in_events == ([event] if accepted else [])
    assert bool(receiver.received_event_ids) == accepted
    assert InternalFLContextKey.VERIFIED_AUX_CLIENT_NAME not in ctx.get_all_public_props()


@pytest.mark.parametrize("token, expected", [("token-1", "site-1"), ("unknown", None)])
def test_server_parent_binds_client_to_registered_parent_cell(token, expected):
    engine = MagicMock()
    ctx = FLContext()
    engine.new_context.return_value.__enter__.return_value = ctx
    engine.client_manager.clients = {"token-1": Client("site-1", "token-1")}
    engine.run_manager.aux_runner.dispatch.return_value = Shareable()
    request = CellMessage(
        {
            MessageHeaderKey.TOPIC: "fed.event",
            MessageHeaderKey.ORIGIN: "site-1",
            CellMessageHeaderKeys.CLIENT_NAME: "site-1",
            CellMessageHeaderKeys.TOKEN: token,
        },
        Shareable(),
    )
    request.set_prop(MessagePropKey.ENDPOINT, Endpoint("site-1"))

    ServerEngine._handle_aux_message(engine, request)

    assert ctx.get_prop(InternalFLContextKey.VERIFIED_AUX_CLIENT_NAME) == expected
    assert ctx.get_prop(FLContextKey.CLIENT_NAME) == "site-1"


def test_stopped_server_command_agent_rejects_requests_without_engine_access():
    engine = MagicMock()
    agent = ServerCommandAgent(engine=engine, cell=MagicMock())
    agent.shutdown()
    request = CellMessage()

    execute_reply = agent.execute_command(request)
    aux_reply = agent.aux_communicate(request)

    assert execute_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.SERVICE_UNAVAILABLE
    assert aux_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.SERVICE_UNAVAILABLE
    engine.new_context.assert_not_called()


@pytest.mark.parametrize(
    "origin,peer",
    [
        ("site-1.attacker", "server"),  # authenticated client traffic relayed by the server
        ("server", "site-1.attacker"),  # claimed server origin on a direct client connection
        ("server", None),
    ],
)
def test_control_commands_require_parent_origin_and_transport_peer(monkeypatch, origin, peer):
    engine = MagicMock()
    command = MagicMock()
    monkeypatch.setattr(ServerCommands, "get_command", lambda name: command)
    request = CellMessage({MessageHeaderKey.TOPIC: "abort", MessageHeaderKey.ORIGIN: origin}, Shareable())
    # A wire header with a property key is not receiver-owned transport provenance.
    request.set_header(MessagePropKey.ENDPOINT, SimpleNamespace(name="server"))
    if peer is not None:
        request.set_prop(MessagePropKey.ENDPOINT, SimpleNamespace(name=peer))

    reply = ServerCommandAgent(engine, MagicMock()).execute_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.AUTHENTICATION_ERROR
    command.process.assert_not_called()
    engine.new_context.assert_not_called()


def test_parent_can_issue_status_command(monkeypatch):
    command = MagicMock()
    command.process.return_value = Shareable({"result": "parent command processed"})
    monkeypatch.setattr(ServerCommands, "get_command", lambda name: command)
    request = CellMessage({MessageHeaderKey.TOPIC: "show_stats", MessageHeaderKey.ORIGIN: "server"}, Shareable())
    request.set_prop(MessagePropKey.ENDPOINT, SimpleNamespace(name="server"))

    reply = ServerCommandAgent(MagicMock(), MagicMock()).execute_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
    assert reply.payload["result"] == "parent command processed"
