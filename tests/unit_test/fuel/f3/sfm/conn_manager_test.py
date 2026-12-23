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

from hashlib import sha256
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.fuel.f3.comm_error import CommError
from nvflare.fuel.f3.connection import ConnState
from nvflare.fuel.f3.drivers.connector_info import Mode
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.endpoint import Endpoint, EndpointState
from nvflare.fuel.f3.sfm.conn_manager import ConnManager
from nvflare.fuel.f3.sfm.constants import HandshakeKeys
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup


@pytest.mark.parametrize("binding", ["certificate", "connection"])
def test_pinned_reply_is_only_sent_to_the_authenticated_peer(binding):
    def selected_connection(cert):
        props = {DriverParams.PEER_CERT.value: cert} if binding == "certificate" else {}
        return SimpleNamespace(
            conn=SimpleNamespace(
                get_conn_properties=lambda: props,
                connector=SimpleNamespace(driver=Mock()),
            ),
            send_data=Mock(),
        )

    original = selected_connection(b"original")
    replacement = selected_connection(b"replacement")
    peer = sha256(b"original").digest() if binding == "certificate" else original.conn
    endpoint = Endpoint("admin")
    endpoint.state = EndpointState.READY
    route = Mock(endpoint=endpoint)
    route.get_connection.return_value = original
    manager = object.__new__(ConnManager)
    manager.local_endpoint = Endpoint("server")
    manager.sfm_endpoints = {endpoint.name: route}
    manager.send_frame_stats = Mock()

    manager.send_message(endpoint, 1, {}, b"reply", target_peer=peer)
    original.send_data.assert_called_once()

    route.get_connection.return_value = replacement
    with pytest.raises(CommError, match="Authenticated peer changed"):
        manager.send_message(endpoint, 1, {}, b"reply", target_peer=peer)
    replacement.send_data.assert_not_called()


def _register_connection(manager, name):
    conn = Mock(connector=SimpleNamespace(mode=Mode.PASSIVE, params={}), state=ConnState.CONNECTED)
    conn.name = name
    conn.get_conn_properties.return_value = {}
    manager.handle_new_connection(conn)
    return manager.sfm_conns[name]


def test_replacement_is_ready_before_evicted_transport_closes(monkeypatch):
    manager = ConnManager(Endpoint("server"))
    original = _register_connection(manager, "CN1")
    manager.update_endpoint(original, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    replacement = _register_connection(manager, "CN2")
    notifications = []
    route = original.sfm_endpoint
    add_connection = route.add_connection

    def check_attachment(link):
        assert manager.lock.locked(), "attachment must share the teardown lock"
        return add_connection(link)

    def check_eviction():
        assert replacement.sfm_endpoint is route
        assert not manager.lock.locked()
        assert not route.lock.locked()
        assert manager.find_endpoint("site-1").state == EndpointState.READY
        assert route.get_connection(0) is replacement

    def check_notification(endpoint):
        original.conn.close.assert_called_once_with()
        notifications.append(endpoint.state)

    monkeypatch.setattr(route, "add_connection", check_attachment)
    original.conn.close.side_effect = check_eviction
    monitor = Mock()
    monitor.state_change.side_effect = check_notification
    manager.add_endpoint_monitor(monitor)
    manager.update_endpoint(replacement, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    assert notifications == [EndpointState.READY]

    manager.close_connection(original.conn)
    assert manager.find_endpoint("site-1").state == EndpointState.READY
    manager.close_connection(replacement.conn)
    assert manager.find_endpoint("site-1").state == EndpointState.DISCONNECTED
    assert notifications == [EndpointState.READY, EndpointState.DISCONNECTED]


def test_closed_connection_does_not_replace_ready_endpoint():
    manager = ConnManager(Endpoint("server"))
    original = _register_connection(manager, "CN1")
    manager.update_endpoint(original, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    replacement = _register_connection(manager, "CN2")
    replacement.conn.state = ConnState.CLOSED
    manager.close_connection(replacement.conn)

    manager.update_endpoint(replacement, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

    assert replacement.sfm_endpoint is None
    assert manager.find_endpoint("site-1").state == EndpointState.READY
    assert manager.get_connections("site-1") == [original]
    original.conn.close.assert_not_called()


def test_superseded_handshake_does_not_republish_endpoint():
    manager = ConnManager(Endpoint("server"))
    original = _register_connection(manager, "CN1")
    manager.update_endpoint(original, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    replacement = _register_connection(manager, "CN2")
    latest = _register_connection(manager, "CN3")
    notifications = []
    monitor = Mock()
    monitor.state_change.side_effect = lambda endpoint: notifications.append(endpoint.state)
    manager.add_endpoint_monitor(monitor)

    def complete_newer_handshake():
        assert not manager.lock.locked()
        assert not original.sfm_endpoint.lock.locked()
        manager.update_endpoint(latest, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
        manager.close_connection(latest.conn)

    original.conn.close.side_effect = complete_newer_handshake
    manager.update_endpoint(replacement, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

    assert manager.find_endpoint("site-1").state == EndpointState.DISCONNECTED
    assert notifications == [EndpointState.READY, EndpointState.DISCONNECTED]


def test_disconnect_notification_cannot_overtake_ready(monkeypatch):
    manager = ConnManager(Endpoint("server"))
    first = _register_connection(manager, "CN1")
    replacement = _register_connection(manager, "CN2")
    ready_started = Event()
    release_ready = Event()
    replacement_closed = Event()
    notifications = []
    monitor = Mock()
    monitor.state_change.side_effect = lambda endpoint: notifications.append(
        (endpoint.get_prop("connection"), endpoint.state)
    )
    manager.add_endpoint_monitor(monitor)
    notify_monitors = manager.notify_monitors

    def pause_first_ready(endpoint):
        if endpoint.get_prop("connection") == "first":
            ready_started.set()
            release_ready.wait()
        notify_monitors(endpoint)

    def replace_and_close():
        manager.update_endpoint(replacement, {HandshakeKeys.ENDPOINT_NAME: "site-1", "connection": "replacement"})
        manager.close_connection(replacement.conn)
        replacement_closed.set()

    monkeypatch.setattr(manager, "notify_monitors", pause_first_ready)
    with ThreadGroup(release_ready) as threads:
        threads.start(manager.update_endpoint, first, {HandshakeKeys.ENDPOINT_NAME: "site-1", "connection": "first"})
        assert ready_started.wait(WAIT_TIMEOUT)
        threads.start(replace_and_close)
        assert replacement_closed.wait(WAIT_TIMEOUT)
        assert manager.find_endpoint("site-1").state == EndpointState.DISCONNECTED
        assert notifications == []

    assert notifications == [("first", EndpointState.READY), ("replacement", EndpointState.DISCONNECTED)]


def test_monitor_failure_does_not_stop_notification_delivery():
    manager = ConnManager(Endpoint("server"))
    connection = _register_connection(manager, "CN1")
    manager.add_endpoint_monitor(Mock(state_change=Mock(side_effect=RuntimeError("monitor failed"))))
    notifications = []
    monitor = Mock()
    monitor.state_change.side_effect = lambda endpoint: notifications.append(endpoint.state)
    manager.add_endpoint_monitor(monitor)

    manager.update_endpoint(connection, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    manager.close_connection(connection.conn)

    assert notifications == [EndpointState.READY, EndpointState.DISCONNECTED]
