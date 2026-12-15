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
"""TLS hostname verification over live F3 listeners.

The site option tls_verify_hostname overrides each driver's established default.

Each listener here is at localhost. Its certificate names its participant (site-1), unless a test asks for
one that names the host.
"""

import asyncio
import json
import select
import socket
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import grpc
import pytest

from nvflare.fuel.f3 import communicator
from nvflare.fuel.f3.communicator import Communicator
from nvflare.fuel.f3.drivers.aio_grpc_driver import AioGrpcDriver
from nvflare.fuel.f3.drivers.aio_http_driver import AioHttpDriver
from nvflare.fuel.f3.drivers.aio_tcp_driver import AioTcpDriver
from nvflare.fuel.f3.drivers.connector_info import ConnectorInfo, Mode
from nvflare.fuel.f3.drivers.grpc.utils import (
    get_grpc_client_credentials,
    get_grpc_client_options,
    prepare_grpc_client_tls,
    prepare_grpc_client_tls_aio,
    probe_grpc_listener,
    probe_grpc_listener_aio,
    probe_grpc_peer_cert,
    probe_grpc_peer_cert_aio,
    probe_grpc_tls_name,
    probe_grpc_tls_name_aio,
)
from nvflare.fuel.f3.drivers.grpc_driver import GrpcDriver
from nvflare.fuel.f3.drivers.net_utils import parse_url
from nvflare.fuel.f3.drivers.socket_conn import SocketConnection
from nvflare.fuel.f3.drivers.tcp_driver import TcpDriver
from nvflare.fuel.f3.endpoint import Endpoint, EndpointMonitor, EndpointState
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key
from nvflare.tool.package_checker.utils import check_grpc_server_running, check_socket_server_running
from tests.timing_utils import ThreadGroup

# The URL scheme that makes a child connect with each driver, and the scheme its listener is started with.
# A listener advertises stcp or grpcs whichever implementation serves it.
DRIVERS = {
    "stcp": TcpDriver,
    "satcp": AioTcpDriver,
    "https": AioHttpDriver,
    "grpcs": GrpcDriver,
    "agrpcs": AioGrpcDriver,
}
LISTENER_SCHEME = {"stcp": "tcp", "satcp": "tcp", "https": "http", "grpcs": "grpc", "agrpcs": "grpc"}
# every driver with mTLS, and the gRPC drivers with one-way TLS too
DRIVER_MODES = [(driver, "mtls") for driver in DRIVERS] + [("grpcs", "tls"), ("agrpcs", "tls")]
# how long a child that must be refused is given to connect; one that is accepted connects well within it
REFUSAL_WAIT = 3.0


def _site_option(value):
    """Use the driver's default for an omitted site setting."""
    return patch(
        "nvflare.fuel.f3.comm_config.CommConfigurator.get_tls_verify_hostname",
        autospec=True,
        side_effect=lambda self, default=False: default if value is None else value,
    )


class _Pki:
    """One project CA that signs a certificate per participant, valid for the participant name or given hosts."""

    def __init__(self, folder, ca_name="rootCA"):
        self.folder = folder
        self.ca_key, ca_pub = generate_keys()
        self.ca = Identity(ca_name)
        self.ca_path = folder / "rootCA.pem"
        self.ca_path.write_bytes(serialize_cert(generate_cert(self.ca, self.ca, self.ca_key, ca_pub, ca=True)))

    def credentials(self, name: str, host: str = None) -> dict:
        key, pub = generate_keys()
        cert = generate_cert(Identity(name), self.ca, self.ca_key, pub, server_default_host=host)
        cert_path, key_path = self.folder / f"{name}.crt", self.folder / f"{name}.key"
        cert_path.write_bytes(serialize_cert(cert))
        key_path.write_bytes(serialize_pri_key(key))
        return {
            "ca_cert": str(self.ca_path),
            "client_cert": str(cert_path),
            "client_key": str(key_path),
            # a participant that listens presents the same certificate
            "server_cert": str(cert_path),
            "server_key": str(key_path),
        }


class _ReadyMonitor(EndpointMonitor):
    def __init__(self):
        self.ready = Event()

    def state_change(self, endpoint: Endpoint):
        if endpoint.state == EndpointState.READY:
            self.ready.set()


@pytest.fixture
def pki(tmp_path):
    return _Pki(tmp_path)


def _wait_until_listening(url: str, timeout: float = 10.0):
    """A listener starts in the background: return once it accepts connections, so that a refused
    connection is never mistaken for a refused certificate."""
    params = parse_url(url)
    deadline = time.monotonic() + timeout
    while True:
        try:
            socket.create_connection((params["host"], int(params["port"])), timeout=1.0).close()
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


@pytest.fixture
def start_listener(pki):
    """Start live TLS listeners at localhost, as a parent process opens for its job processes.

    Returns the URL that makes a child connect with the given driver.
    """
    owners = []

    def start(name: str, cert_host: str = None, driver: str = "stcp", security: str = "mtls") -> str:
        owner = Communicator(Endpoint(name, conn_props=pki.credentials(name, cert_host)))
        owners.append(owner)
        owner.start()
        resources = {"host": "localhost", "connection_security": security}
        _, connect_url, _ = owner.start_listener(LISTENER_SCHEME[driver], resources)
        _wait_until_listening(connect_url)
        return f"{driver}://{connect_url.split('://')[1]}"

    try:
        yield start
    finally:
        for owner in owners:
            owner.stop()


def _child_connects(url: str, credentials: dict, security: str = "mtls", wait: float = 15.0) -> bool:
    """Connect the way a job process does with the parent URL it is launched with."""
    child = Communicator(Endpoint("site-1.job", conn_props=credentials))
    monitor = _ReadyMonitor()
    child.register_monitor(monitor)
    try:
        child.add_connector(url, Mode.ACTIVE, False, {"connection_security": security})
        child.start()
        return monitor.ready.wait(wait)
    finally:
        child.stop()


def _tcp_driver_connect(url: str, credentials: dict):
    """Run the TCP driver's connect for this URL. It raises when the client must not accept the certificate."""
    driver = TcpDriver()
    driver.register_conn_monitor(MagicMock())
    params = {**parse_url(url), **credentials, "connection_security": "mtls", "connect_timeout": 5}
    connector = ConnectorInfo("test", driver, params, Mode.ACTIVE, 0, 0, False, Event())
    # return once connected, instead of serving the connection until the peer closes it
    with patch.object(SocketConnection, "read_loop"):
        driver.connect(connector)


def _grpc_params(url: str, credentials: dict, security: str) -> dict:
    """What a gRPC driver is given to connect to this listener."""
    return {**parse_url(url), **credentials, "connection_security": security, "connect_timeout": 5}


def _grpc_call_status(params: dict, cert_name: str = None, peer_cert: bytes = None) -> grpc.StatusCode:
    """Open the channel a gRPC driver opens, and report how a call on it ends.

    The listener does not serve the method called: UNIMPLEMENTED is its answer, so the channel accepted the
    listener certificate. UNAVAILABLE means that gRPC rejected the certificate.
    """
    channel = grpc.secure_channel(
        f"{params['host']}:{params['port']}",
        options=get_grpc_client_options(None, cert_name),
        credentials=get_grpc_client_credentials(params, peer_cert=peer_cert),
    )
    try:
        channel.unary_unary("/tls_hostname_verification_test/NotServed")(b"", timeout=10)
    except grpc.RpcError as error:
        return error.code()
    finally:
        channel.close()
    raise AssertionError("the listener answered a method it does not serve")


def test_each_url_scheme_runs_its_own_driver():
    communicator.load_comm_drivers()
    assert {scheme: communicator.driver_mgr.find_driver_class(f"{scheme}://localhost:8002") for scheme in DRIVERS} == (
        DRIVERS
    )


@pytest.mark.parametrize("driver, security", DRIVER_MODES)
def test_a_certificate_without_the_host_name_connects_when_the_check_is_off(driver, security, start_listener, pki):
    listener = start_listener("site-1", driver=driver, security=security)
    assert listener == listener.split("?")[0], "the listener URL carries no extra parameters"
    with _site_option(False):
        assert _child_connects(listener, pki.credentials("job"), security)


@pytest.mark.parametrize("driver, security", DRIVER_MODES)
def test_checked_child_connects_when_the_certificate_names_the_host(driver, security, start_listener, pki):
    listener = start_listener("site-1", cert_host="localhost", driver=driver, security=security)
    with _site_option(True):
        assert _child_connects(listener, pki.credentials("job"), security)


def test_site_option_rejects_a_certificate_without_the_host_name(start_listener, pki):
    listener = start_listener("site-1")
    with _site_option(True), pytest.raises(ssl.SSLCertVerificationError, match="[Hh]ostname mismatch"):
        _tcp_driver_connect(listener, pki.credentials("job"))


def test_checked_child_rejects_another_participant_at_the_same_host(start_listener, pki):
    """A certificate from the same CA, issued to another participant, answers the address."""
    parent = start_listener("site-1", cert_host="localhost")
    impostor = start_listener("site-2")
    job = pki.credentials("job")
    with _site_option(True):
        _tcp_driver_connect(parent, job)
        with pytest.raises(ssl.SSLCertVerificationError, match="[Hh]ostname mismatch"):
            _tcp_driver_connect(impostor, job)


@pytest.mark.parametrize("driver", ["satcp", "https"])
def test_async_drivers_site_option_refuses_a_certificate_without_the_host_name(driver, start_listener, pki):
    """These drivers report a refused certificate only in their logs: the child stays unconnected."""
    listener = start_listener("site-1", driver=driver)
    with _site_option(True):
        assert not _child_connects(listener, pki.credentials("job"), wait=REFUSAL_WAIT)


# gRPC always checks the certificate against a name. With the site option off, the gRPC drivers give it a name
# from the certificate when the certificate is not valid for the host.


def test_grpc_site_option_rejects_a_certificate_without_the_host_name(start_listener, pki):
    """mTLS: the drivers verify the listener before they open a channel, and that fails."""
    params = _grpc_params(start_listener("site-1", driver="grpcs"), pki.credentials("job"), "mtls")
    with _site_option(True):
        with pytest.raises(ssl.SSLCertVerificationError, match="[Hh]ostname mismatch"):
            probe_grpc_listener(params)
        with pytest.raises(ssl.SSLCertVerificationError, match="[Hh]ostname mismatch"):
            asyncio.run(probe_grpc_listener_aio(params))


def test_one_way_tls_grpc_site_option_rejects_a_certificate_without_the_host_name(start_listener, pki):
    """One-way TLS: the drivers open the channel as before, and gRPC's own check rejects the certificate."""
    listener = start_listener("site-1", driver="grpcs", security="tls")
    params = _grpc_params(listener, pki.credentials("job"), "tls")
    with _site_option(None):
        assert probe_grpc_tls_name(params) is None
        assert asyncio.run(probe_grpc_tls_name_aio(params)) is None
        assert _grpc_call_status(params) == grpc.StatusCode.UNAVAILABLE
    with _site_option(False):
        # the same channel is accepted once it is given the name the drivers give it while the check is off
        cert_name = probe_grpc_tls_name(params)
        assert cert_name == asyncio.run(probe_grpc_tls_name_aio(params)) == "site-1"
        assert _grpc_call_status(params, cert_name) == grpc.StatusCode.UNIMPLEMENTED


def test_one_way_tls_grpc_that_trusts_a_custom_ca_checks_the_host_name_whatever_the_site_option(start_listener, pki):
    """A custom CA may issue certificates outside the project, so the host name is what identifies the server."""
    credentials = {**pki.credentials("job"), "custom_ca_cert": str(pki.ca_path)}
    unnamed = _grpc_params(start_listener("site-1", driver="grpcs", security="tls"), credentials, "tls")
    named = start_listener("site-2", cert_host="localhost", driver="grpcs", security="tls")
    with _site_option(False):
        # the drivers give the channel no name, and gRPC rejects the certificate
        assert probe_grpc_tls_name(unnamed) is None
        assert asyncio.run(probe_grpc_tls_name_aio(unnamed)) is None
        assert _grpc_call_status(unnamed) == grpc.StatusCode.UNAVAILABLE
        assert _grpc_call_status(_grpc_params(named, credentials, "tls")) == grpc.StatusCode.UNIMPLEMENTED


@pytest.mark.parametrize("driver", ["grpcs", "agrpcs"])
def test_grpc_preflight_uses_checked_kit_policy_and_requires_hostname_with_custom_ca(
    start_listener, pki, tmp_path, driver
):
    listener = start_listener("site-1", driver=driver, security="tls")
    target = parse_url(listener)
    startup = tmp_path / "kit" / "startup"
    local = startup.parent / "local"
    startup.mkdir(parents=True)
    local.mkdir()
    (startup / "fed_admin.json").write_text(json.dumps({"admin": {"connection_security": "tls"}}))
    ca_pem = pki.ca_path.read_bytes()
    (startup / "rootCA.pem").write_bytes(ca_pem)
    (local / "comm_config.json").write_text(json.dumps({"tls_verify_hostname": False}))

    assert check_grpc_server_running(str(startup), target["host"], int(target["port"]))
    (startup / "customRootCA.pem").write_bytes(ca_pem)
    assert not check_grpc_server_running(str(startup), target["host"], int(target["port"]))


@pytest.mark.parametrize("driver", ["grpcs", "agrpcs"])
def test_grpc_preflight_and_runtime_verify_the_configured_certificate_name(start_listener, pki, tmp_path, driver):
    listener = start_listener("site-1", driver=driver)
    target = parse_url(listener)
    credentials = pki.credentials("site-1.job")
    startup = tmp_path / "kit" / "startup"
    local = startup.parent / "local"
    startup.mkdir(parents=True)
    local.mkdir()
    for key, filename in (("ca_cert", "rootCA.pem"), ("client_cert", "client.crt"), ("client_key", "client.key")):
        (startup / filename).write_bytes(Path(credentials[key]).read_bytes())
    (startup / "fed_admin.json").write_text(json.dumps({"admin": {"connection_security": "mtls"}}))
    comm_config = local / "comm_config.json"
    comm_config.write_text(json.dumps({"tls_verify_hostname": True}))

    assert not check_grpc_server_running(str(startup), target["host"], int(target["port"]))
    options = [["grpc.ssl_target_name_override", "site-1"]]
    comm_config.write_text(json.dumps({"tls_verify_hostname": True, "grpc": {"options": options}}))
    credentials.update(tls_verify_hostname=True, grpc_options=options)

    assert _child_connects(listener, credentials)
    assert check_grpc_server_running(str(startup), target["host"], int(target["port"]))


def test_grpc_with_the_check_off_still_verifies_the_ca(start_listener, pki, tmp_path_factory):
    other_project = _Pki(tmp_path_factory.mktemp("other_project"), ca_name="otherRootCA").credentials("job")
    mtls = _grpc_params(start_listener("site-1", driver="grpcs"), other_project, "mtls")
    one_way = _grpc_params(start_listener("site-2", driver="grpcs", security="tls"), other_project, "tls")
    with _site_option(False):
        with pytest.raises(ssl.SSLCertVerificationError) as sync_error:
            probe_grpc_listener(mtls)
        with pytest.raises(ssl.SSLCertVerificationError) as async_error:
            asyncio.run(probe_grpc_listener_aio(mtls))
        # OpenSSL can report a self-signed chain, a missing issuer, or an unverified leaf.
        untrusted_chain_codes = {19, 20, 21}
        assert sync_error.value.verify_code in untrusted_chain_codes
        assert async_error.value.verify_code in untrusted_chain_codes
        # one-way TLS: no name is given, and the channel trusts only the configured CA
        assert probe_grpc_tls_name(one_way) is None
        assert _grpc_call_status(one_way) == grpc.StatusCode.UNAVAILABLE


@pytest.mark.parametrize("driver, scheme", [("stcp", "tcp"), ("satcp", "atcp"), ("https", "http")])
def test_socket_preflight_verifies_hostname_for_configured_scheme(start_listener, pki, tmp_path, driver, scheme):
    listener = start_listener("site-1", driver=driver)
    target = parse_url(listener)
    credentials = pki.credentials("site-1.job")
    startup = tmp_path / "kit" / "startup"
    local = startup.parent / "local"
    startup.mkdir(parents=True)
    local.mkdir()
    for key, filename in (("ca_cert", "rootCA.pem"), ("client_cert", "client.crt"), ("client_key", "client.key")):
        (startup / filename).write_bytes(Path(credentials[key]).read_bytes())
    (startup / "fed_admin.json").write_text(json.dumps({"admin": {"connection_security": "mtls"}}))
    config = local / "comm_config.json"

    config.write_text(json.dumps({"tls_verify_hostname": False}))
    assert check_socket_server_running(str(startup), target["host"], int(target["port"]), scheme=scheme)
    config.write_text(json.dumps({"tls_verify_hostname": True}))
    assert not check_socket_server_running(str(startup), target["host"], int(target["port"]), scheme=scheme)


def _serve_connect_proxy(listener, target, allow):
    """Handle one CONNECT request and forward the TLS bytes to the loopback listener."""
    client, _ = listener.accept()
    with client:
        client.settimeout(5)
        host, port = target
        with client.makefile("rb") as request:
            assert request.readline(8192) == f"CONNECT {host}:{port} HTTP/1.1\r\n".encode("ascii")
            headers = {}
            for line in iter(lambda: request.readline(8192), b"\r\n"):
                assert line, "proxy client closed before completing its request"
                header, value = line.split(b":", 1)
                headers[header.lower()] = value.strip()
        assert headers[b"host"] == f"{host}:{port}".encode("ascii")
        assert headers[b"proxy-authorization"] == b"Basic dXNlcjpwQHNz"
        if not allow:
            client.sendall(b"HTTP/1.1 407 Proxy Authentication Required\r\n\r\n")
            return

        with socket.create_connection(target, timeout=5) as server:
            client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            peers = {client: server, server: client}
            while True:
                readable, _, _ = select.select(peers, [], [], 5)
                assert readable, "TLS probe did not close or send data through the tunnel"
                for source in readable:
                    try:
                        data = source.recv(8192)
                        if not data:
                            return
                        peers[source].sendall(data)
                    except (BrokenPipeError, ConnectionResetError):
                        return


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("allow", [True, False])
def test_grpc_certificate_probe_uses_authenticated_connect_proxy(start_listener, pki, monkeypatch, asynchronous, allow):
    listener = start_listener("site-1", cert_host="localhost", driver="grpcs", security="tls")
    params = _grpc_params(listener, pki.credentials("site-1.job"), "tls")
    target = (params["host"], int(params["port"]))
    server_cert = ssl.PEM_cert_to_DER_cert((pki.folder / "site-1.crt").read_text())
    monkeypatch.setenv("no_grpc_proxy", "")

    def probe():
        if asynchronous:
            return asyncio.run(probe_grpc_peer_cert_aio(params, options))
        return probe_grpc_peer_cert(params, options)

    with ThreadGroup() as workers, socket.create_server(("127.0.0.1", 0)) as proxy:
        proxy.settimeout(5)
        options = [("grpc.http_proxy", f"http://user:p%40ss@127.0.0.1:{proxy.getsockname()[1]}")]
        workers.start(_serve_connect_proxy, proxy, target, allow)
        if allow:
            assert probe() == server_cert
        else:
            with pytest.raises(OSError, match="proxy did not establish a tunnel"):
                probe()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_grpc_probe_tries_next_address_when_first_closes_during_tls(start_listener, pki, monkeypatch, asynchronous):
    name = "probe-target.test"
    listener = start_listener("site-1", cert_host=name, driver="grpcs")
    params = _grpc_params(listener, pki.credentials("site-1.job"), "mtls")
    params.update(host=name, tls_verify_hostname=False)
    server_cert = ssl.PEM_cert_to_DER_cert((pki.folder / "site-1.crt").read_text())
    target = parse_url(listener)
    resolve = socket.getaddrinfo
    valid_addresses = resolve(target["host"], int(target["port"]), type=socket.SOCK_STREAM)

    def close_during_tls(sink):
        conn, _ = sink.accept()
        with conn:
            conn.settimeout(5)
            assert conn.recv(1) == b"\x16", "expected a TLS handshake on the first address"

    with socket.create_server(("127.0.0.1", 0)) as broken, ThreadPoolExecutor(max_workers=1) as workers:
        broken.settimeout(5)
        addresses = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", broken.getsockname())]
        addresses.extend(valid_addresses)

        def resolve_probe(host, port, *args, **kwargs):
            if host == name:
                return addresses
            return resolve(host, port, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", resolve_probe)
        monkeypatch.setenv("no_grpc_proxy", name)
        first_attempt = workers.submit(close_during_tls, broken)
        try:
            if asynchronous:
                result = asyncio.run(prepare_grpc_client_tls_aio(params))
            else:
                result = prepare_grpc_client_tls(params)
            assert result == (server_cert, None)
        finally:
            first_attempt.result(timeout=6)
