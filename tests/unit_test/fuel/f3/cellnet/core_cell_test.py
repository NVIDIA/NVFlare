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

import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.fuel.f3.cellnet.connector_manager import ConnectorManager
from nvflare.fuel.f3.cellnet.core_cell import (
    CellAgent,
    CertificateExchanger,
    CoreCell,
    TargetMessage,
    _is_failed_cert_exchange,
    _validate_url,
    _Waiter,
)
from nvflare.fuel.f3.cellnet.credential_manager import CredentialManager
from nvflare.fuel.f3.cellnet.defs import CellChannel, MessageHeaderKey, MessagePropKey, MessageType, ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN, FqcnInfo
from nvflare.fuel.f3.cellnet.identity import CellIdentityResolver
from nvflare.fuel.f3.cellnet.registry import Registry
from nvflare.fuel.f3.communicator import Communicator
from nvflare.fuel.f3.drivers.connector_info import Mode
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.endpoint import Endpoint, EndpointState
from nvflare.fuel.f3.message import Message
from nvflare.fuel.f3.mpm import MainProcessMonitor
from nvflare.fuel.f3.sfm.conn_manager import ConnManager, HandshakeKeys
from nvflare.fuel.f3.stats_pool import StatsPoolManager
from nvflare.fuel.f3.streaming.stream_const import STREAM_CHANNEL
from nvflare.fuel.sec.authn import add_server_path_reply_authentication_headers
from nvflare.private.defs import AUTH_CLIENT_NAME_FOR_SJ, CellMessageHeaderKeys


def _cell(fqcn="site-1"):
    cell = CoreCell.__new__(CoreCell)
    cell.my_info = FqcnInfo(fqcn)
    cell.logger = logging.getLogger(__name__)
    cell.fobs_ctx = {"base": 1}
    cell.root_url = "tcp://server:8002"
    cell.running = True
    cell.agents = {}
    cell.ext_listeners = {}
    cell.ALL_CELLS = {}
    cell.bb_int_connector = None
    return cell


def test_target_message_round_trip_adds_routing_headers():
    message = Message(headers={"existing": "value"}, payload={"data": 1})

    restored = TargetMessage.from_dict(TargetMessage("site-1", "channel", "topic", message).to_dict())

    assert restored.target == "site-1"
    assert restored.channel == "channel"
    assert restored.topic == "topic"
    assert restored.message.payload == {"data": 1}
    assert restored.message.get_header(MessageHeaderKey.DESTINATION) == "site-1"
    assert restored.message.get_header(MessageHeaderKey.CHANNEL) == "channel"
    assert restored.message.get_header(MessageHeaderKey.TOPIC) == "topic"


@pytest.mark.parametrize(
    "header, value",
    [
        (MessageHeaderKey.MSG_TYPE, MessageType.REQ),
        (MessageHeaderKey.DESTINATION, "site-2"),
        (MessageHeaderKey.REQ_ID, {}),
        (MessageHeaderKey.ORIGIN, []),
    ],
)
def test_pending_reply_identity_requires_local_reply_with_valid_routing_headers(header, value):
    cell = _cell("server")
    identity = ("site-1", "registration")
    request = Message()
    request.set_prop(MessagePropKey.EXPECTED_REPLY_IDENTITY, identity)
    waiter = _Waiter({"site-1": TargetMessage("site-1", "channel", "topic", request)})
    cell.waiters = {waiter.id: waiter}
    reply = Message(
        headers={
            MessageHeaderKey.MSG_TYPE: MessageType.REPLY,
            MessageHeaderKey.DESTINATION: "server",
            MessageHeaderKey.REQ_ID: waiter.id,
            MessageHeaderKey.ORIGIN: "site-1",
            MessageHeaderKey.CHANNEL: "channel",
            MessageHeaderKey.TOPIC: "topic",
        }
    )
    assert cell.matches_pending_reply_identity(reply, identity)

    reply.set_header(header, value)
    assert not cell.matches_pending_reply_identity(reply, identity)


@pytest.mark.parametrize(
    "receiver,peer,origin,allowed",
    [
        ("server", "server.job-a", "server.job-a", True),
        ("server", "site-1.job-a", "site-1.job-a", True),
        ("site-1", "site-1.job-a", "site-1.job-a", True),
        ("server", "site-1", "site-1.job-a", True),
        ("relay", "relay.site-1", "relay.site-1.job-a", True),
        ("server", "relay", "relay.site-1.job-a", True),
        ("server", "site-1.job-a", "server.job-a", False),
        ("server", "site-1.job-b", "site-1.job-a", False),
        ("site-1", "site-1.job-a", "server.job-a", False),
        ("site-1", "site-1.job-a", "site-1.job-b", False),
        ("site-1", "site-1.job-a", "site-1.job-ab", False),
        ("server", "server.job-a", "server.job-b", False),
    ],
)
def test_parent_listener_checks_sender_before_dispatch_or_forward(receiver, peer, origin, allowed):
    cell = _cell(receiver)
    cell.received_msg_counter_pool = MagicMock()
    cell.received_msg_size_pool = MagicMock()
    cell.sent_msg_counter_pool = MagicMock()
    cell.in_filter_reg = Registry()
    cell.message_interceptor = None
    cell._forward = MagicMock()
    cell._process_request = MagicMock(return_value=Message({MessageHeaderKey.RETURN_CODE: ReturnCode.OK}))
    cell._send_reply = MagicMock()
    cell._add_to_route = MagicMock()
    request = Message(
        {
            MessageHeaderKey.MSG_TYPE: MessageType.REQ,
            MessageHeaderKey.CHANNEL: CellChannel.SERVER_PARENT_LISTENER,
            MessageHeaderKey.TOPIC: "get_clients",
            MessageHeaderKey.ORIGIN: origin,
            MessageHeaderKey.DESTINATION: "server",
            MessageHeaderKey.REPLY_EXPECTED: True,
            MessageHeaderKey.REQ_ID: "request-1",
            MessageHeaderKey.SERVER_TRANSIT_REQUIRED: True,
        }
    )

    cell._process_received_msg(Endpoint(peer), None, request)

    if allowed:
        if receiver == "server":
            cell._process_request.assert_called_once_with(origin, request)
            assert cell._send_reply.call_args.args[0].get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        else:
            cell._forward.assert_called_once()
    else:
        cell._process_request.assert_not_called()
        cell._forward.assert_not_called()
        reply, target = cell._send_reply.call_args.args
        assert target.name == peer
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
        assert reply.get_header(MessageHeaderKey.DESTINATION) == peer
        assert reply.get_header(MessageHeaderKey.REQ_ID) == ["request-1"]


def test_cell_agent_validates_fqcn():
    agent = CellAgent("SITE-1", Endpoint("site-1"))

    assert agent.get_fqcn() == "SITE-1"
    with pytest.raises(ValueError, match="Invalid FQCN"):
        CellAgent("bad name", Endpoint("bad"))


@pytest.mark.parametrize(
    "channel,receiver,peer,origin,allowed",
    [
        (CellChannel.CLIENT_MAIN, "site-2", "server", "server", True),
        (CellChannel.CLIENT_MAIN, "relay-1.relay-2", "relay-1", "server", True),
        (CellChannel.CLIENT_MAIN, "relay", "relay.site-1", "server", False),
        (CellChannel.CLIENT_MAIN, "relay.site-2", "relay.site-1", "server", False),
        (CellChannel.CLIENT_COMMAND, "site-2", "server", "server", True),
        (CellChannel.CLIENT_COMMAND, "relay-1.relay-2", "relay-1", "server", True),
        (CellChannel.CLIENT_COMMAND, "relay", "relay.site-1", "server", False),
        (CellChannel.CLIENT_COMMAND, "relay.site-2", "relay.site-1", "server", False),
        (CellChannel.CLIENT_COMMAND, "relay", "relay.site-1", "relay.site-2", False),
        (CellChannel.CLIENT_COMMAND, "relay", "relay.site-1", "relay.site-1", True),
        (CellChannel.CLIENT_COMMAND, "relay", "relay.site-1", "relay.site-1.job", True),
        (STREAM_CHANNEL, "site-1", "site-1.job-b", "server.job-a", False),
        (STREAM_CHANNEL, "site-1", "site-1.job-b", "site-1.job-a", False),
        (STREAM_CHANNEL, "site-1", "site-1.job-b", "site-1.job-b", True),
        (STREAM_CHANNEL, "site-1", "server", "server.job-a", True),
        ("custom", "site-1", "site-1.job-b", "server.job-a", False),
        ("custom", "site-1", "site-1.job-b", "site-1.job-b.child", True),
    ],
)
@pytest.mark.parametrize("security", [None, "mtls", "tls", "clear"])
def test_request_origin_is_checked_at_every_hop(channel, receiver, peer, origin, allowed, security):
    cell = _cell(receiver)
    cell.received_msg_counter_pool = MagicMock()
    cell.sent_msg_counter_pool = MagicMock()
    cell.in_filter_reg = Registry()
    cell.message_interceptor = None
    cell._forward = MagicMock()
    cell._send_reply = MagicMock()
    cell._record_traffic = MagicMock()
    request = Message(
        {
            MessageHeaderKey.MSG_TYPE: MessageType.REQ,
            MessageHeaderKey.CHANNEL: channel,
            MessageHeaderKey.TOPIC: "admin",
            MessageHeaderKey.ORIGIN: origin,
            MessageHeaderKey.DESTINATION: "relay.site-2.child",
            MessageHeaderKey.REPLY_EXPECTED: True,
            MessageHeaderKey.REQ_ID: "request-1",
            # A forged route/marker cannot substitute for the actual transport endpoint.
            MessageHeaderKey.ROUTE: [("server", 0)],
            MessageHeaderKey.SERVER_TRANSIT_REQUIRED: True,
        }
    )
    cell.msg_travel_stats_pool = MagicMock()

    connection = None
    if security:
        connection = SimpleNamespace(
            connector=SimpleNamespace(mode=Mode.PASSIVE, params={"scheme": "stcp", "connection_security": security}),
            get_conn_properties=lambda: {},
        )
        if peer == "server" or peer == FQCN.get_parent(receiver):
            allowed = allowed and security == "mtls"
    cell._process_received_msg(Endpoint(peer), connection, request)

    if allowed:
        cell._forward.assert_called_once()
        cell._send_reply.assert_not_called()
    else:
        cell._forward.assert_not_called()
        reply, target = cell._send_reply.call_args.args
        assert target.name == peer
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
        assert reply.get_header(MessageHeaderKey.DESTINATION) == peer


def test_origin_rejection_frame_does_not_carry_server_job_credentials(clean_core_cells):
    cell = _core_cell("server.job-a")
    cell.add_outgoing_reply_filter(
        "*",
        "*",
        add_server_path_reply_authentication_headers,
        client_name=AUTH_CLIENT_NAME_FOR_SJ,
        auth_token="test-token",
        token_signature="test-signature",
        ssid="test-session",
    )
    connector = SimpleNamespace(
        handle="external-listener",
        mode=Mode.PASSIVE,
        params={"scheme": "stcp", "connection_security": "tls"},
        driver=MagicMock(),
    )
    connection = MagicMock(connector=connector)
    connection.get_conn_properties.return_value = {}
    link = MagicMock(conn=connection)
    peer = "server.job-b"
    manager = cell.communicator.conn_manager
    manager.update_endpoint(link, {HandshakeKeys.ENDPOINT_NAME: peer})
    request = Message(
        {
            MessageHeaderKey.MSG_TYPE: MessageType.REQ,
            MessageHeaderKey.CHANNEL: CellChannel.CLIENT_COMMAND,
            MessageHeaderKey.TOPIC: "test",
            MessageHeaderKey.ORIGIN: peer,
            MessageHeaderKey.DESTINATION: cell.get_fqcn(),
            MessageHeaderKey.REPLY_EXPECTED: True,
            MessageHeaderKey.REQ_ID: "request-1",
        }
    )

    cell._process_received_msg(manager.find_endpoint(peer), connection, request)

    link.send_data.assert_called_once()
    headers = link.send_data.call_args.args[2]
    assert headers[MessageHeaderKey.RETURN_CODE] == ReturnCode.UNAUTHENTICATED
    assert headers[MessageHeaderKey.DESTINATION] == peer
    assert headers[MessageHeaderKey.REQ_ID] == ["request-1"]
    for key in (
        CellMessageHeaderKeys.CLIENT_NAME,
        CellMessageHeaderKeys.TOKEN,
        CellMessageHeaderKeys.TOKEN_SIGNATURE,
        CellMessageHeaderKeys.SSID,
    ):
        assert key not in headers


@pytest.mark.parametrize(
    "mode,security,next_hop",
    [
        (Mode.PASSIVE, "mtls", "site-1.job-a"),
        (Mode.PASSIVE, "tls", "server"),
        (Mode.PASSIVE, "clear", "server"),
        (Mode.ACTIVE, "mtls", "server"),
    ],
)
@pytest.mark.parametrize("root_route", ["network", "in-process", "unavailable"])
def test_server_job_routes_over_backbone_when_cached_peer_path_is_unverified(
    mode, security, next_hop, root_route, caplog
):
    cell = _cell("server.job-a")
    cell.agents["site-1.job-a"] = SimpleNamespace(endpoint=Endpoint("site-1.job-a"))
    if root_route == "in-process":
        cell.ALL_CELLS["server"] = object()
    elif root_route == "network":
        cell.agents["server"] = SimpleNamespace(endpoint=Endpoint("server"))
        cell.bb_int_connector = SimpleNamespace(handle="backbone")
    connector = SimpleNamespace(mode=mode, params={"scheme": "stcp", "connection_security": security})
    cell.communicator = MagicMock()
    cell.communicator.conn_manager.get_connections.return_value = [
        SimpleNamespace(conn=SimpleNamespace(connector=connector))
    ]
    cell.communicator.conn_manager.has_connection_on_connector.return_value = root_route == "network"

    error, endpoint = cell._find_endpoint("site-1.job-a", Message())

    if root_route == "unavailable" and next_hop == "server":
        assert error == ReturnCode.TARGET_UNREACHABLE
        assert endpoint is None
        assert "trusted backbone unavailable for server job traffic to site-1.job-a" in caplog.text
    else:
        assert not error
        assert endpoint.name == next_hop


@pytest.mark.parametrize("replacement", [None, "before-route", "before-send"])
@pytest.mark.parametrize("route", ["backbone", "direct"])
def test_server_job_sends_requests_only_on_trusted_connections(replacement, route):
    cell = _cell("server.job-a")
    cell.max_msg_size = 4096
    cell.out_req_filter_reg = Registry()
    cell.connector_manager = MagicMock()
    cell.connector_manager.is_adhoc_allowed.return_value = False
    cell.sent_msg_counter_pool = MagicMock()
    cell.sent_msg_size_pool = MagicMock()
    cell._record_traffic = MagicMock()
    cell.bb_int_connector = SimpleNamespace(handle="configured-backbone")

    manager = ConnManager.__new__(ConnManager)
    manager.local_endpoint = Endpoint(cell.get_fqcn())
    manager.lock = threading.Lock()
    manager.sfm_endpoints = {}
    manager.monitors = []
    manager.identity_resolver = CellIdentityResolver(
        local_fqcn=cell.get_fqcn(), prefix_identity_map={"site-1": "site-1"}
    )
    manager.send_frame_stats = MagicMock()
    cell.communicator = Communicator.__new__(Communicator)
    cell.communicator.conn_manager = manager

    def link(handle, mode, security="tls"):
        connector = SimpleNamespace(
            handle=handle, mode=mode, params={"scheme": "stcp", "connection_security": security}, driver=MagicMock()
        )
        connection = MagicMock(connector=connector)
        connection.get_conn_properties.return_value = {DriverParams.PEER_CN: "site-1"}
        return MagicMock(conn=connection)

    backbone = link("configured-backbone", Mode.ACTIVE)
    unverified = link("external-listener", Mode.PASSIVE)
    direct = link("external-listener", Mode.PASSIVE, "mtls" if route == "direct" else "tls")
    target = "site-1.job-a"
    root = FQCN.ROOT_SERVER
    manager.update_endpoint(backbone, {HandshakeKeys.ENDPOINT_NAME: root})
    manager.update_endpoint(direct, {HandshakeKeys.ENDPOINT_NAME: target})
    cell.agents = {name: SimpleNamespace(endpoint=manager.find_endpoint(name)) for name in (root, target)}

    def replace_connection():
        name = target if route == "direct" else root
        manager.update_endpoint(unverified, {HandshakeKeys.ENDPOINT_NAME: name})
        assert manager.find_endpoint(name).state == EndpointState.READY

    def add_job_credentials(message):
        message.set_header(CellMessageHeaderKeys.TOKEN, "test-token")
        message.set_header(CellMessageHeaderKeys.TOKEN_SIGNATURE, "test-signature")
        if replacement == "before-send":
            replace_connection()

    if replacement == "before-route":
        replace_connection()
    cell.add_outgoing_request_filter("*", "*", add_job_credentials)
    result = cell._send_to_targets("job-channel", "end-workflow", [target], Message({}, b"request"))

    if not replacement or (route == "direct" and replacement == "before-route"):
        assert result == {target: ""}
        use_direct = route == "direct" and not replacement
        used, unused = (direct, backbone) if use_direct else (backbone, direct)
        used.send_data.assert_called_once()
        unused.send_data.assert_not_called()
        headers = used.send_data.call_args.args[2]
        assert headers[MessageHeaderKey.TO_CELL] == (target if use_direct else root)
        assert headers[CellMessageHeaderKeys.TOKEN] == "test-token"
        assert headers[CellMessageHeaderKeys.TOKEN_SIGNATURE] == "test-signature"
    else:
        assert result == {target: ReturnCode.TARGET_UNREACHABLE}
        backbone.send_data.assert_not_called()
        direct.send_data.assert_not_called()
    unverified.send_data.assert_not_called()


@pytest.mark.parametrize(
    "peer,mode,handle,security,allowed",
    [
        ("server.job-a", Mode.PASSIVE, "listener", "clear", False),
        ("server.job-a", Mode.PASSIVE, "listener", "tls", False),
        ("server", Mode.ACTIVE, "ad-hoc", "tls", False),
        ("relay.site-1", Mode.ACTIVE, "ad-hoc", "clear", False),
        ("server", Mode.ACTIVE, "backbone", "tls", True),
        ("relay.site-1", Mode.ACTIVE, "parent", "clear", True),
        ("server.job-a", Mode.PASSIVE, "listener", "mtls", True),
    ],
)
def test_server_requests_require_mtls_or_configured_upstream_before_forwarding(peer, mode, handle, security, allowed):
    cell = _cell("relay.site-1.job-b")
    cell.received_msg_counter_pool = MagicMock()
    cell.sent_msg_counter_pool = MagicMock()
    cell.in_filter_reg = Registry()
    cell.message_interceptor = None
    cell.bb_ext_connector = SimpleNamespace(handle="backbone")
    cell.bb_int_connector = SimpleNamespace(handle="parent")
    cell._forward = MagicMock()
    cell._send_reply = MagicMock()
    cell._record_traffic = MagicMock()
    request = Message(
        {
            MessageHeaderKey.MSG_TYPE: MessageType.REQ,
            MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
            MessageHeaderKey.TOPIC: "data",
            MessageHeaderKey.ORIGIN: "server.job-a",
            MessageHeaderKey.DESTINATION: "relay.site-1.job-b.child",
            MessageHeaderKey.REPLY_EXPECTED: True,
            MessageHeaderKey.REQ_ID: "request-1",
        }
    )
    connection = SimpleNamespace(
        connector=SimpleNamespace(mode=mode, handle=handle, params={"scheme": "stcp", "connection_security": security}),
        get_conn_properties=lambda: {},
    )

    cell._process_received_msg(Endpoint(peer), connection, request)

    if allowed:
        cell._forward.assert_called_once()
        cell._send_reply.assert_not_called()
    else:
        cell._forward.assert_not_called()
        reply, target = cell._send_reply.call_args.args
        assert target.name == peer
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
        assert reply.get_header(MessageHeaderKey.DESTINATION) == peer


@pytest.fixture
def clean_core_cells():
    original_cells = dict(CoreCell.ALL_CELLS)
    original_pools = dict(StatsPoolManager.pools)
    CoreCell.ALL_CELLS.clear()
    StatsPoolManager.pools.clear()
    yield
    for cell in CoreCell.ALL_CELLS.values():
        cell.running = False
    CoreCell.ALL_CELLS.clear()
    CoreCell.ALL_CELLS.update(original_cells)
    StatsPoolManager.pools.clear()
    StatsPoolManager.pools.update(original_pools)


def _core_cell(fqcn):
    return CoreCell(fqcn=fqcn, root_url="tcp://127.0.0.1:8002", secure=False, credentials={})


def test_core_cell_registers_under_the_name_it_reports(clean_core_cells):
    # A padded name used to key ALL_CELLS as given while my_info held the stripped
    # spelling, so every lookup for the canonical name missed the cell.
    cell = _core_cell(" server")

    assert cell.my_info.fqcn == FQCN.ROOT_SERVER
    assert list(CoreCell.ALL_CELLS) == [FQCN.ROOT_SERVER]
    assert FQCN.ROOT_SERVER in CoreCell.ALL_CELLS


def test_core_cell_rejects_a_duplicate_that_differs_only_by_padding(clean_core_cells):
    _core_cell(" server")

    with pytest.raises(ValueError, match="already a cell named"):
        _core_cell("server")


def test_cell_agent_still_accepts_a_padded_fqcn():
    # validate no longer strips, so the constructor has to normalize first for this
    # name to keep working.
    assert CellAgent(" site-1 ", Endpoint("site-1")).get_fqcn() == "site-1"


@pytest.mark.parametrize("bad_fqcn", [None, 42])
def test_constructors_report_a_non_str_fqcn_as_value_error(bad_fqcn, clean_core_cells):
    with pytest.raises(ValueError, match="must be str"):
        CellAgent(bad_fqcn, Endpoint("site-1"))

    with pytest.raises(ValueError, match="must be str"):
        _core_cell(bad_fqcn)


@pytest.mark.parametrize(
    "url, expected",
    [
        ("tcp://localhost:8002", True),
        ("http://example.test", True),
        ("localhost:8002", False),
        ("", False),
        (None, False),
    ],
)
def test_validate_url(url, expected):
    assert _validate_url(url) is expected


def test_failed_certificate_exchange_requires_matching_channel_topic_and_code():
    failed = Message(headers={MessageHeaderKey.RETURN_CODE: ReturnCode.PROCESS_EXCEPTION})
    ok = Message(headers={MessageHeaderKey.RETURN_CODE: ReturnCode.OK})

    assert _is_failed_cert_exchange("credential_manager", "key_exchange", failed)
    assert not _is_failed_cert_exchange("credential_manager", "key_exchange", ok)
    assert not _is_failed_cert_exchange("other", "key_exchange", failed)
    assert not _is_failed_cert_exchange("credential_manager", "key_exchange", None)


def test_certificate_exchanger_uses_cache_then_remote_exchange():
    core_cell = MagicMock()
    manager = MagicMock()
    manager.get_certificate.side_effect = [b"cached", None]
    manager.create_request.return_value = b"request"
    manager.process_response.return_value = b"remote"
    core_cell.send_request.return_value = Message(payload=b"response")
    exchanger = CertificateExchanger(core_cell, manager)

    assert exchanger.get_certificate("site-1") == b"cached"
    assert exchanger.get_certificate("site-2") == b"remote"
    manager.create_request.assert_called_once()
    manager.process_response.assert_called_once_with(core_cell.send_request.return_value)


def test_certificate_exchanger_reports_empty_response_and_handles_requests():
    core_cell = MagicMock()
    manager = MagicMock()
    core_cell.send_request.return_value = Message(
        headers={MessageHeaderKey.RETURN_CODE: ReturnCode.PROCESS_EXCEPTION}, payload=None
    )
    exchanger = CertificateExchanger(core_cell, manager)

    with pytest.raises(RuntimeError, match="Cert exchanged to site-1 failed"):
        exchanger.exchange_certificate("site-1")

    manager.process_request.return_value = b"reply"
    assert exchanger._handle_cert_request(Message(payload=b"request")).payload == b"reply"


def test_reconnected_endpoint_invalidates_direct_and_routed_peer_certificates():
    cell = _cell()
    cell.agent_lock = threading.Lock()
    cell.cell_connected_cb = None
    manager = CredentialManager.__new__(CredentialManager)
    manager.lock = threading.Lock()
    manager.cert_cache = {"server": b"old-server", "site-2": b"old-routed-peer"}
    cell.credential_manager = manager
    endpoint = Endpoint("server")
    endpoint.state = EndpointState.READY

    cell.state_change(endpoint)

    assert not manager.cert_cache
    assert cell.agents["server"].endpoint is endpoint


def test_fobs_context_is_validated_and_copied():
    cell = _cell()

    cell.update_fobs_context({"added": 2})
    context = cell.get_fobs_context({"local": 3})
    context["base"] = 99

    assert cell.fobs_ctx == {"base": 1, "added": 2}
    assert context == {"base": 99, "added": 2, "local": 3}
    with pytest.raises(ValueError, match="props must be dict"):
        cell.update_fobs_context([])


@pytest.mark.parametrize(
    "fqcn, agents, local_cells, listeners, expected",
    [
        ("server", [], [], ["tcp://server:8002"], True),
        ("server", [], [], [], False),
        ("site-1", ["server"], [], [], True),
        ("site-1", [], ["server"], [], True),
        ("site-1.job", ["site-1"], [], [], True),
        ("site-1.job", [], [], [], False),
    ],
)
def test_backbone_readiness(fqcn, agents, local_cells, listeners, expected):
    cell = _cell(fqcn)
    cell.agents = {name: object() for name in agents}
    cell.ALL_CELLS = {name: object() for name in local_cells}
    cell.ext_listeners = {name: object() for name in listeners}

    assert cell.is_backbone_ready() is expected
    cell.running = False
    assert not cell.is_backbone_ready()


def test_connection_queries_handle_local_connected_and_routed_cells():
    cell = _cell()
    cell.ALL_CELLS = {"local": object()}
    cell.agents = {"connected": object()}
    cell._find_endpoint = MagicMock(return_value=("", Endpoint("route")))

    assert cell.is_cell_connected("local")
    assert cell.is_cell_connected("connected")
    assert not cell.is_cell_connected("missing")
    assert cell.is_cell_reachable("local")
    assert cell.is_cell_reachable("routed")


def test_listener_accessors_and_callbacks():
    cell = _cell()
    cell.int_listener = None

    assert cell.get_internal_listener_url() is None
    assert cell.get_internal_listener_params() is None

    cell.int_listener = SimpleNamespace(
        get_connection_url=lambda: "tcp://parent:9000", get_connection_params=lambda: {"secure": True}
    )
    assert cell.get_internal_listener_url() == "tcp://parent:9000"
    assert cell.get_internal_listener_params() == {"secure": True}

    def callback():
        return None

    cell.set_cell_connected_cb(callback, 1, key=2)
    cell.set_cell_disconnected_cb(callback, 3, key=4)
    cell.set_message_interceptor(callback, 5, key=6)
    assert cell.cell_connected_cb_args == (1,)
    assert cell.cell_disconnected_cb_kwargs == {"key": 4}
    assert cell.message_interceptor_args == (5,)

    for setter in (cell.set_cell_connected_cb, cell.set_cell_disconnected_cb, cell.set_message_interceptor):
        with pytest.raises(ValueError, match="not callable"):
            setter(None)


def test_make_internal_listener_forwards_listener_override():
    cell = _cell("site-1.job-1")
    cell.int_listener = None
    cell.connector_manager = MagicMock()
    cell.connector_manager.get_internal_listener.return_value = SimpleNamespace(
        get_connection_url=lambda: "tcp://localhost:49152"
    )
    resources = {
        DriverParams.HOST.value: "localhost",
        DriverParams.CONNECTION_SECURITY.value: "clear",
    }

    cell.make_internal_listener("tcp", resources)

    cell.connector_manager.get_internal_listener.assert_called_once_with("tcp", resources)
    assert cell.get_internal_listener_url() == "tcp://localhost:49152"


def test_internal_listener_host_overrides_default_resources():
    comm_configurator = MagicMock()
    comm_configurator.get_config.return_value = None

    manager = ConnectorManager(
        communicator=MagicMock(),
        secure=False,
        comm_configurator=comm_configurator,
        internal_listener_host="127.0.0.1",
    )

    assert manager.int_resources[DriverParams.HOST.value] == "127.0.0.1"
    assert manager.int_resources[DriverParams.LISTEN_HOST.value] == "127.0.0.1"


def test_configured_internal_host_overrides_internal_listener_host():
    comm_configurator = MagicMock()
    comm_configurator.get_config.return_value = {
        "internal": {
            "scheme": "tcp",
            "resources": {
                DriverParams.HOST.value: "0.0.0.0",
                DriverParams.PORT.value: 19100,
            },
        }
    }

    manager = ConnectorManager(
        communicator=MagicMock(),
        secure=False,
        comm_configurator=comm_configurator,
        internal_listener_host="127.0.0.1",
    )

    assert manager.int_resources[DriverParams.HOST.value] == "0.0.0.0"
    assert DriverParams.LISTEN_HOST.value not in manager.int_resources
    assert manager.int_resources[DriverParams.PORT.value] == 19100


def test_internal_listener_override_does_not_mutate_configured_resources():
    configured_resources = {
        DriverParams.HOST.value: "localhost",
        DriverParams.LISTEN_HOST.value: "localhost",
        DriverParams.PORTS.value: "8102-8102",
        DriverParams.CONNECTION_SECURITY.value: "mtls",
    }
    comm_configurator = MagicMock()
    comm_configurator.get_internal_connection_scheme.return_value = "stcp"
    comm_configurator.get_config.return_value = {
        "internal": {
            "scheme": "stcp",
            "resources": configured_resources,
        }
    }
    communicator = MagicMock()
    communicator.start_listener.return_value = ("handle", "tcp://localhost:49152", {})
    manager = ConnectorManager(
        communicator=communicator,
        secure=True,
        comm_configurator=comm_configurator,
    )
    listener_resources = {
        DriverParams.HOST.value: "localhost",
        DriverParams.CONNECTION_SECURITY.value: "clear",
    }

    listener = manager.get_internal_listener("tcp", listener_resources)

    assert listener.get_connection_url() == "tcp://localhost:49152"
    communicator.start_listener.assert_called_once_with("tcp", {"secure": False, **listener_resources})
    assert manager.int_scheme == "stcp"
    assert manager.int_resources == configured_resources


def test_public_send_reply_applies_filters_before_server_transit_routing():
    cell = _cell("site-2.job")
    cell.out_reply_filter_reg = Registry()
    cell.received_msg_counter_pool = MagicMock()
    cell._stats_category = MagicMock(return_value="reply:test")
    cell._send_to_endpoint = MagicMock(return_value="")
    cell._find_endpoint = MagicMock(
        side_effect=[
            ("", Endpoint("site-1.job")),
            ("", Endpoint("server")),
        ]
    )

    def require_server_transit(message):
        message.set_header(MessageHeaderKey.SERVER_TRANSIT_REQUIRED, True)

    cell.add_outgoing_reply_filter("*", "*", require_server_transit)

    rc = cell.send_reply(Message(), "site-1.job", ["req-1"])

    assert rc == ""
    assert cell._find_endpoint.call_count == 2
    assert cell._send_to_endpoint.call_args.args[0].name == "server"


def test_send_reply_reports_comm_error_when_server_transit_path_is_unreachable():
    cell = _cell("site-2.job")
    cell.out_reply_filter_reg = Registry()
    cell.received_msg_counter_pool = MagicMock()
    cell._find_endpoint = MagicMock(return_value=(ReturnCode.TARGET_UNREACHABLE, None))
    cell._send_to_endpoint = MagicMock()
    reply = Message(
        headers={
            MessageHeaderKey.DESTINATION: "site-1.job",
            MessageHeaderKey.SERVER_TRANSIT_REQUIRED: True,
        }
    )

    rc = cell._send_reply(reply, Endpoint("site-1.job"))

    assert rc == ReturnCode.COMM_ERROR
    cell._send_to_endpoint.assert_not_called()


@pytest.mark.parametrize(
    "security,backbone_ready,apply_filters,next_hop",
    [
        ("tls", True, True, "server"),
        ("tls", True, False, "server"),
        ("tls", False, True, None),
        ("mtls", True, True, "site-1.job-a"),
    ],
)
def test_server_job_routes_certificate_replies_on_trusted_connections(
    security, backbone_ready, apply_filters, next_hop
):
    cell = _cell("server.job-a")
    cell.received_msg_counter_pool = MagicMock()
    cell.communicator = MagicMock()
    cell._send_to_endpoint = MagicMock(return_value="")
    cell.bb_int_connector = SimpleNamespace(handle="configured-backbone")
    cell.agents["server"] = SimpleNamespace(endpoint=Endpoint("server"))
    cell.out_reply_filter_reg = Registry()
    credentials = {
        CellMessageHeaderKeys.CLIENT_NAME: AUTH_CLIENT_NAME_FOR_SJ,
        CellMessageHeaderKeys.TOKEN: "test-job-token",
        CellMessageHeaderKeys.TOKEN_SIGNATURE: "test-job-signature",
        CellMessageHeaderKeys.SSID: "test-session",
    }
    cell.add_outgoing_reply_filter(
        "*",
        "*",
        add_server_path_reply_authentication_headers,
        client_name=credentials[CellMessageHeaderKeys.CLIENT_NAME],
        auth_token=credentials[CellMessageHeaderKeys.TOKEN],
        token_signature=credentials[CellMessageHeaderKeys.TOKEN_SIGNATURE],
        ssid=credentials[CellMessageHeaderKeys.SSID],
    )
    connector = SimpleNamespace(mode=Mode.PASSIVE, params={"scheme": "stcp", "connection_security": security})
    cell.communicator.conn_manager.get_connections.return_value = [
        SimpleNamespace(conn=SimpleNamespace(connector=connector))
    ]
    cell.communicator.conn_manager.has_connection_on_connector.return_value = backbone_ready
    peer = Endpoint("site-1.job-a")
    reply = Message(
        headers={
            MessageHeaderKey.ORIGIN: cell.get_fqcn(),
            MessageHeaderKey.DESTINATION: peer.name,
            MessageHeaderKey.TO_CELL: peer.name,
            MessageHeaderKey.MSG_TYPE: MessageType.REPLY,
        }
    )

    result = cell._send_reply(reply, peer, apply_filters=apply_filters)

    if next_hop:
        assert result == ""
        assert cell._send_to_endpoint.call_args.args[0].name == next_hop
        assert reply.get_header(MessageHeaderKey.TO_CELL) == next_hop
        assert reply.get_header(MessageHeaderKey.DESTINATION) == peer.name
        if next_hop == "server" and apply_filters:
            assert {key: reply.get_header(key) for key in credentials} == credentials
        else:
            assert all(reply.get_header(key) is None for key in credentials)
    else:
        assert result == ReturnCode.COMM_ERROR
        cell._send_to_endpoint.assert_not_called()


def test_server_transit_request_does_not_advertise_ad_hoc_connector():
    cell = _cell("site-1")
    cell.out_req_filter_reg = Registry()
    cell.sent_msg_counter_pool = MagicMock()
    cell.connector_manager = MagicMock()
    cell.connector_manager.is_adhoc_allowed.return_value = True
    cell._create_external_listener = MagicMock()
    cell._send_to_endpoint = MagicMock(return_value="")
    cell._find_endpoint = MagicMock(
        side_effect=[
            ("", Endpoint("site-2")),
            ("", Endpoint("server")),
        ]
    )

    def require_server_transit(message):
        message.set_header(MessageHeaderKey.SERVER_TRANSIT_REQUIRED, True)

    cell.add_outgoing_request_filter("*", "*", require_server_transit)
    target_message = TargetMessage("site-2", "peer", "ping", Message(payload="hello"))

    result = cell._send_target_messages({"site-2": target_message})

    assert result == {"site-2": ""}
    cell._create_external_listener.assert_not_called()
    sent_message = cell._send_to_endpoint.call_args.args[1]
    assert sent_message.get_header(MessageHeaderKey.CONN_URL) is None


def test_encrypt_and_decrypt_secure_payload():
    cell = _cell()
    cell.cert_ex = MagicMock()
    cell.cert_ex.get_certificate.side_effect = [b"target-cert", b"origin-cert"]
    cell.credential_manager = MagicMock()
    cell.credential_manager.encrypt.return_value = b"encrypted"
    cell.credential_manager.decrypt.return_value = b"clear"
    message = Message(
        headers={
            MessageHeaderKey.SECURE: True,
            MessageHeaderKey.DESTINATION: "site-2",
            MessageHeaderKey.ORIGIN: "site-2",
        },
        payload=bytearray(b"clear"),
    )

    cell.encrypt_payload(message)
    assert message.payload == b"encrypted"
    assert message.get_header(MessageHeaderKey.CLEAR_PAYLOAD_LEN) == 5
    assert message.get_header(MessageHeaderKey.ENCRYPTED)

    cell.decrypt_payload(message)
    assert message.payload == b"clear"
    assert not message.get_header(MessageHeaderKey.ENCRYPTED, False)


def _key_exchange_request(optional):
    return Message(
        headers={
            MessageHeaderKey.CHANNEL: "credential_manager",
            MessageHeaderKey.TOPIC: "key_exchange",
            MessageHeaderKey.MSG_TYPE: MessageType.REQ,
            MessageHeaderKey.ORIGIN: "site-1.job",
            MessageHeaderKey.DESTINATION: "site-1.trainer",
            MessageHeaderKey.OPTIONAL: optional,
        },
        payload={},
    )


@pytest.mark.parametrize("optional", [True, False])
def test_key_exchange_inherits_optional_from_the_secure_message_that_needs_it(optional):
    # A probe for a peer that has not connected yet is sent optional. Its key
    # exchange must be optional too, or every relay without a route logs an ERROR.
    cell = _cell("site-1.job")
    cell.req_reg = Registry()
    cell.credential_manager = MagicMock()
    cell.credential_manager.get_certificate.return_value = None
    cell.cert_ex = CertificateExchanger(cell, cell.credential_manager)
    cell.send_request = MagicMock(
        return_value=Message(headers={MessageHeaderKey.RETURN_CODE: ReturnCode.COMM_ERROR}, payload=None)
    )
    message = Message(
        headers={
            MessageHeaderKey.SECURE: True,
            MessageHeaderKey.OPTIONAL: optional,
            MessageHeaderKey.DESTINATION: "site-1.trainer",
        },
        payload=b"clear",
    )

    with pytest.raises(RuntimeError, match="Cert exchanged to site-1.trainer failed"):
        cell.encrypt_payload(message)

    cell.send_request.assert_called_once()
    assert cell.send_request.call_args.args[:3] == ("credential_manager", "key_exchange", "site-1.trainer")
    assert cell.send_request.call_args.kwargs["optional"] is optional


@pytest.mark.parametrize("optional,expected_level", [(True, logging.DEBUG), (False, logging.ERROR)])
def test_relay_without_route_logs_key_exchange_by_its_optional_flag(optional, expected_level, caplog, monkeypatch):
    monkeypatch.setattr(MainProcessMonitor, "_stopping", False)
    cell = _cell("site-1")
    cell._find_endpoint = MagicMock(return_value=(ReturnCode.TARGET_UNREACHABLE, None))
    cell.error_handler_reg = Registry()

    with caplog.at_level(logging.DEBUG, logger=cell.logger.name):
        cell._forward(
            Endpoint("site-1.job"), "site-1.job", "site-1.trainer", MessageType.REQ, _key_exchange_request(optional)
        )

    levels = [r.levelno for r in caplog.records if "cannot forward req: no path" in r.getMessage()]
    assert levels == [expected_level]


def test_rejected_key_exchange_is_logged_as_error_even_when_request_is_optional(caplog, monkeypatch):
    monkeypatch.setattr(MainProcessMonitor, "_stopping", False)
    cell = _cell("site-1.trainer")
    cell.req_reg = Registry()
    manager = MagicMock()
    manager.process_request.side_effect = RuntimeError("identity mismatch")
    exchanger = CertificateExchanger(cell, manager)

    with caplog.at_level(logging.DEBUG, logger=cell.logger.name):
        reply = cell._try_cb(_key_exchange_request(optional=True), exchanger._handle_cert_request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.PROCESS_EXCEPTION
    levels = [r.levelno for r in caplog.records if "exception from CB _handle_cert_request" in r.getMessage()]
    assert levels == [logging.ERROR]


@pytest.mark.parametrize("cell_cipher, expected", [(None, False), (MagicMock(), True)])
def test_supports_secure_messages_requires_cell_cipher(cell_cipher, expected):
    cell = _cell()
    cell.credential_manager = SimpleNamespace(cell_cipher=cell_cipher)

    assert cell.supports_secure_messages() is expected


@pytest.mark.parametrize("payload", ["text", 1, {}])
def test_encrypt_rejects_unsupported_payload(payload):
    cell = _cell()
    message = Message(headers={MessageHeaderKey.SECURE: True, MessageHeaderKey.DESTINATION: "site-2"}, payload=payload)

    with pytest.raises(RuntimeError, match="Payload type"):
        cell.encrypt_payload(message)
