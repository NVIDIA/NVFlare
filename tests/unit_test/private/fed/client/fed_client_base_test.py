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

import socket
import ssl
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import ConnectionSecurity, ConnPropKey, SecureTrainConst
from nvflare.apis.signal import Signal
from nvflare.fuel.f3.cellnet.identity import CellIdentityResolver
from nvflare.fuel.f3.communicator import Communicator
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import get_ssl_context
from nvflare.fuel.f3.drivers.tcp_driver import TcpDriver
from nvflare.fuel.f3.endpoint import Endpoint, EndpointState
from nvflare.fuel.f3.sfm.constants import HandshakeKeys
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key
from nvflare.private.fed.client import client_engine, fed_client_base, upgrade
from nvflare.private.fed.client.fed_client_base import FederatedClientBase
from tests.timing_utils import WAIT_TIMEOUT, ObservedLock, ThreadGroup, wait_for

_SITE_ARGS = {
    SecureTrainConst.SSL_ROOT_CERT: "rootCA.pem",
    SecureTrainConst.SSL_CERT: "client.crt",
    SecureTrainConst.PRIVATE_KEY: "client.key",
}
# in a job process the configer has already made the job credential the ssl_cert / ssl_private_key
_JOB_ARGS = {
    SecureTrainConst.SSL_ROOT_CERT: "rootCA.pem",
    SecureTrainConst.SSL_CERT: "job.crt",
    SecureTrainConst.PRIVATE_KEY: "job.key",
}


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("initial_state", [EndpointState.ERROR, None])
@pytest.mark.parametrize("scheme, probe_scheme", [("tcp", "tcp"), ("atcp", "tcp"), ("satcp", "stcp")])
def test_upgrade_probe_retries_and_cleans_up(monkeypatch, initial_state, cancel, scheme, probe_scheme):
    signal = Signal()
    probes = [MagicMock(), MagicMock()]
    factory = MagicMock(side_effect=probes)
    monkeypatch.setattr(upgrade, "Communicator", factory)
    monkeypatch.setattr(upgrade.MainProcessMonitor, "_stopping", False)

    def report(probe, state):
        if state is not None:
            endpoint = Endpoint("server")
            endpoint.state = state
            probe.register_monitor.call_args.args[0].state_change(endpoint)

    probes[0].start.side_effect = lambda: report(probes[0], initial_state)
    probes[1].start.side_effect = lambda: signal.trigger(True) if cancel else report(probes[1], EndpointState.READY)
    with pytest.raises(RuntimeError, match="cancelled") if cancel else nullcontext():
        upgrade.wait_for_server(
            "site-1",
            "server",
            f"{scheme}://localhost:8002",
            False,
            {},
            None,
            {},
            signal,
            retry_interval=0.01,
            timeout=0.01,
        )
    assert factory.call_count == 2
    for call, probe in zip(factory.call_args_list, probes):
        assert call.args[0].name == "site-1.upgrade-probe"
        assert probe.add_connector.call_args.args[0] == f"{probe_scheme}://localhost:8002"
        assert probe.add_connector.call_args.kwargs["resources"][DriverParams.QUIET_RECONNECT.value] is True
        probe.stop.assert_called_once()
        probe.send.assert_not_called()
        probe.register_message_receiver.assert_not_called()


def _make_client():
    client = FederatedClientBase.__new__(FederatedClientBase)
    client._shutdown_lock = threading.Lock()
    client._log_upload_lock = threading.Lock()
    client.communicator = SimpleNamespace(heartbeat_done=False)
    client.cell = MagicMock()
    client.engine = None
    client.client_name = "site-1"
    client.logger = MagicMock()
    client.terminate = MagicMock()
    client.logout_client = MagicMock()
    return client


def _create_cell_credentials(monkeypatch, job_id, client_args, conn_props=None):
    captured = {}

    class _FakeCell:
        def __init__(self, **kwargs):
            assert job_id or "probe" in captured
            captured.update(kwargs)

        def start(self):
            pass

        def stop(self):
            pass

    if conn_props is None:
        conn_props = {ConnPropKey.CP_CONN_PROPS: {ConnPropKey.FQCN: "site-1", ConnPropKey.URL: "tcp://cp:1"}}
    monkeypatch.setattr(fed_client_base, "Cell", _FakeCell)
    monkeypatch.setattr(fed_client_base, "wait_for_server", lambda **kwargs: captured.update(probe=kwargs))
    monkeypatch.setattr(fed_client_base, "NetAgent", lambda cell: MagicMock())
    monkeypatch.setattr(fed_client_base.mpm, "add_cleanup_cb", lambda cb: None)
    monkeypatch.setattr(
        fed_client_base, "get_scope_property", lambda name, key, default=None: conn_props.get(key, default)
    )

    client = _make_client()
    client.secure_train = True
    client.client_args = dict(client_args)
    client.args = SimpleNamespace(job_id=job_id)
    client.abort_signal = Signal()
    client.communicator = MagicMock()
    client.engine_create_timeout = 1.0
    client.cell_check_frequency = 0.001
    client.engine = MagicMock()
    client.client_runner = MagicMock()

    client._create_cell("localhost:8002", "grpc")
    return captured


def test_cp_cell_uses_site_credential(monkeypatch):
    captured = _create_cell_credentials(monkeypatch, None, _SITE_ARGS)
    credentials = captured["credentials"]

    assert credentials[DriverParams.CLIENT_CERT.value] == "client.crt"
    assert credentials[DriverParams.CLIENT_KEY.value] == "client.key"
    assert DriverParams.SERVER_CERT.value not in credentials
    assert captured["probe"]["credentials"] == credentials
    assert captured["probe"]["fqcn"] == "site-1"
    assert captured["probe"]["peer_fqcn"] == "server"
    assert captured["probe"]["url"] == "grpc://localhost:8002"
    assert captured["probe"]["retry_interval"] == 60.0


def test_cj_cell_uses_job_credential_in_both_tls_roles(monkeypatch):
    captured = _create_cell_credentials(monkeypatch, "job-1", _JOB_ARGS)
    credentials = captured["credentials"]

    assert "probe" not in captured
    assert credentials[DriverParams.CLIENT_CERT.value] == "job.crt"
    assert credentials[DriverParams.CLIENT_KEY.value] == "job.key"
    assert credentials[DriverParams.SERVER_CERT.value] == "job.crt"
    assert credentials[DriverParams.SERVER_KEY.value] == "job.key"


def test_cells_under_the_cj_authenticate_as_the_job_and_cp_cells_are_unchanged(monkeypatch):
    """Task workers join the job cell with its own credential; the CP keeps per-child identities."""
    cj = _create_cell_credentials(monkeypatch, "job-1", _JOB_ARGS)
    assert cj["auth_identity_map"]["site-1.job-1"] == cj["auth_identity"]
    cp = _create_cell_credentials(monkeypatch, None, _SITE_ARGS)
    assert set(cp["auth_identity_map"]) == {"site-1"}


@pytest.fixture
def probe_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(upgrade.MainProcessMonitor, "_stopping", False)
    root_key, root_pub = generate_keys()
    root = Identity("probe-test-ca")
    ca_path = tmp_path / "rootCA.pem"
    ca_path.write_bytes(serialize_cert(generate_cert(root, root, root_key, root_pub, ca=True)))
    credentials = []
    for name, role in [("localhost", "server"), ("site-1", "client")]:
        key, pub = generate_keys()
        cert_path, key_path = tmp_path / f"{role}.crt", tmp_path / f"{role}.key"
        cert_path.write_bytes(serialize_cert(generate_cert(Identity(name), root, root_key, pub)))
        key_path.write_bytes(serialize_pri_key(key))
        credentials.append({"ca_cert": str(ca_path), f"{role}_cert": str(cert_path), f"{role}_key": str(key_path)})
    return credentials


@pytest.mark.timeout(15)
@pytest.mark.parametrize("scheme", ["stcp", "satcp"])
@pytest.mark.parametrize("reply_after_stop", [False, True])
def test_upgrade_probe_cancels_stalled_tls(monkeypatch, probe_credentials, scheme, reply_after_stop):
    server_credentials, credentials = probe_credentials
    signal = Signal()
    stopped = threading.Event()
    shutdown = TcpDriver.shutdown

    def record_shutdown(driver):
        shutdown(driver)
        stopped.set()

    monkeypatch.setattr(TcpDriver, "shutdown", record_shutdown)
    with socket.socket() as listener, ThreadPoolExecutor(1) as executor:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(5)
        future = executor.submit(
            upgrade.wait_for_server,
            "site-1",
            "server",
            f"{scheme}://127.0.0.1:{listener.getsockname()[1]}",
            True,
            credentials,
            None,
            {},
            signal,
            60,
            60,  # Cancellation must release TLS well before its connection timeout.
        )
        connection = None
        try:
            connection, _ = listener.accept()
            signal.trigger(True)
            # Cancellation must finish while the peer stays open and sends no TLS reply.
            with pytest.raises(RuntimeError, match="cancelled"):
                future.result(timeout=3)
            if reply_after_stop:
                assert stopped.wait(2)
                context = get_ssl_context({**server_credentials, "scheme": "stcp"}, ssl_server=True)
                connection.settimeout(3)
                # Shutdown wakes the pending handshake, then the connecting
                # thread closes its socket before the probe returns.
                with pytest.raises((ssl.SSLError, ConnectionResetError, BrokenPipeError)):
                    with context.wrap_socket(connection, server_side=True):
                        pass
            else:
                with connection:
                    connection.settimeout(1)
                    with suppress(ConnectionResetError, BrokenPipeError):
                        while connection.recv(4096):
                            pass  # EOF, a reset or a broken pipe confirms the probe closed its socket.
        finally:
            signal.trigger(True)
            if connection:
                connection.close()


@pytest.mark.timeout(15)
@pytest.mark.parametrize("security", [ConnectionSecurity.MTLS, ConnectionSecurity.CLEAR])
@pytest.mark.parametrize("use_aio", [False, True])
def test_upgrade_probe_through_relay(monkeypatch, probe_credentials, security, use_aio):
    server_credentials, client_credentials = probe_credentials
    server_credentials[DriverParams.CONNECTION_SECURITY] = security
    relay = Communicator(Endpoint("relay-a", conn_props=server_credentials), CellIdentityResolver("relay-a"))
    connections = []
    handshake_names = []
    update_endpoint = relay.conn_manager.update_endpoint

    def track_handshake(sfm_conn, data):
        # The probe can close as soon as it receives READY, before attachment.
        name = data[HandshakeKeys.ENDPOINT_NAME]
        update_endpoint(sfm_conn, data)
        handshake_names.append(name)

    monkeypatch.setattr(relay.conn_manager, "update_endpoint", track_handshake)
    try:
        scheme = "atcp" if use_aio else "tcp"
        if security == ConnectionSecurity.MTLS:
            scheme = "s" + scheme
        handle, url, _ = relay.start_listener(scheme, {"host": "127.0.0.1"})
        driver = relay.conn_manager.connectors[handle].driver
        add_connection = driver.add_connection

        def track_connection(connection):
            connections.append(connection)
            return add_connection(connection)

        monkeypatch.setattr(driver, "add_connection", track_connection)
        captured = _create_cell_credentials(
            monkeypatch,
            None,
            {
                SecureTrainConst.SSL_ROOT_CERT: client_credentials["ca_cert"],
                SecureTrainConst.SSL_CERT: client_credentials["client_cert"],
                SecureTrainConst.PRIVATE_KEY: client_credentials["client_key"],
                ConnPropKey.CONNECTION_SECURITY: (
                    ConnectionSecurity.CLEAR if security == ConnectionSecurity.MTLS else ConnectionSecurity.MTLS
                ),
                "upgrade_probe_interval": 0.01,
            },
            {
                ConnPropKey.CP_CONN_PROPS: {ConnPropKey.FQCN: "relay-a.site-1"},
                ConnPropKey.RELAY_CONN_PROPS: {
                    ConnPropKey.FQCN: "relay-a",
                    ConnPropKey.URL: url,
                    ConnPropKey.AUTH_IDENTITY: "localhost",
                    ConnPropKey.CONNECTION_SECURITY: security,
                },
            },
        )
        assert captured["root_url"] is None
        assert captured["parent_url"] == url  # The real cell keeps its configured transport.
        probe_args = captured["probe"]
        signal = probe_args["abort_signal"]
        with ThreadPoolExecutor(1) as executor:
            try:
                executor.submit(upgrade.wait_for_server, **probe_args, timeout=1).result(timeout=5)
            finally:
                signal.trigger(True)
        wait_for(
            lambda: "relay-a.site-1.upgrade-probe" in handshake_names,
            timeout=5,
            message="relay did not see the probe",
        )
        assert "relay-a.site-1" not in handshake_names
    finally:
        # Async listener teardown also needs writers already removed from the connection registry.
        for connection in connections:
            connection.close()
        relay.stop()


def test_send_request_before_shutdown_skips_after_close():
    client = _make_client()
    reply = MagicMock()
    client.cell.send_request.return_value = reply

    assert client.send_request_before_shutdown(topic="terminal_outcome") is reply

    client.close()

    assert client.communicator.heartbeat_done is True
    assert client.send_request_before_shutdown(topic="terminal_outcome") is None
    client.cell.send_request.assert_called_once_with(topic="terminal_outcome")
    client.logout_client.assert_called_once()


@pytest.mark.parametrize("marker_name", ["shutdown.fl", "restart.fl"])
def test_shutdown_publishes_marker_after_upload_and_before_logout(tmp_path, monkeypatch, marker_name):
    client = _make_client()
    client._log_upload_lock = ObservedLock()
    marker = tmp_path / marker_name
    marker_at_logout = []
    client.logout_client.side_effect = lambda ctx: marker_at_logout.append(marker.exists())
    monkeypatch.setattr(client_engine, "security_close", MagicMock())
    entered = threading.Event()
    release = threading.Event()

    def upload():
        entered.set()
        release.wait()

    with ThreadGroup(release) as workers:
        workers.start(client.upload_log_before_shutdown, upload)
        assert entered.wait(WAIT_TIMEOUT)
        workers.start(client_engine.shutdown_client, client, str(marker))
        assert client._log_upload_lock.blocked.wait(WAIT_TIMEOUT)
        assert client.communicator.heartbeat_done
        assert not marker.exists(), "supervisor grace period started while the upload was pending"
        client.logout_client.assert_not_called()

    assert marker_at_logout == [True]
    assert client.status == client_engine.ClientStatus.STOPPED


def test_close_waits_for_terminal_request_before_logout():
    client = _make_client()
    client._shutdown_lock = ObservedLock(client._shutdown_lock)
    request_started = threading.Event()
    release_request = threading.Event()
    close_entered = threading.Event()

    def send_request(**_kwargs):
        request_started.set()
        assert release_request.wait(WAIT_TIMEOUT)
        return MagicMock()

    client.cell.send_request.side_effect = send_request
    client.terminate.side_effect = close_entered.set

    with ThreadGroup(release_request) as workers:
        workers.start(client.send_request_before_shutdown, topic="outcome")
        assert request_started.wait(WAIT_TIMEOUT)
        workers.start(client.close)
        assert client._shutdown_lock.blocked.wait(WAIT_TIMEOUT), "close did not wait for the terminal request"
        assert not close_entered.is_set()
        client.logout_client.assert_not_called()
    assert client.communicator.heartbeat_done is True
    client.logout_client.assert_called_once()
