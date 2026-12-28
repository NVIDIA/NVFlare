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

import asyncio
import datetime
import errno
import ipaddress
import socket
import ssl
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.x509.oid import NameOID

from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.drivers import aio_grpc_driver, grpc_driver, net_utils
from nvflare.fuel.f3.drivers.connector_info import Mode
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.grpc import utils as grpc_utils
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.sfm.conn_manager import ConnManager
from nvflare.fuel.sec.cert_uri import CELL_URI_KIND, cert_uri
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key
from tests.timing_utils import CheckedThread, ManualClock


def _cert_pem(common_name: str, scoped: bool) -> bytes:
    key, pub_key = generate_keys()
    uri_names = [cert_uri(CELL_URI_KIND, "site-1.job-1")] if scoped else None
    cert = generate_cert(Identity(common_name), Identity(common_name), key, pub_key, uri_names=uri_names)
    return serialize_cert(cert)


def _der(pem: bytes) -> bytes:
    return x509.load_pem_x509_certificate(pem).public_bytes(serialization.Encoding.DER)


def _authenticated_context(cert_pem: bytes):
    context = MagicMock()
    context.peer.return_value = "ipv4:127.0.0.1:50001"
    context.auth_context.return_value = {"x509_common_name": [b"site-1"], "x509_pem_cert": [cert_pem]}
    return context


def _server():
    server = MagicMock()
    server.connector.params = {DriverParams.HOST.value: "localhost", DriverParams.PORT.value: "8002"}
    return server


def test_explicit_empty_grpc_proxy_disables_general_proxy(monkeypatch):
    monkeypatch.delenv("no_grpc_proxy", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("grpc_proxy", "")
    monkeypatch.setenv("https_proxy", "http://proxy.example:3128")

    assert grpc_utils._proxy_for_target("listener.example", 8443, None) is None

    monkeypatch.setenv("grpc_proxy", "http://proxy.example:3128")
    assert grpc_utils._proxy_for_target("listener.example", 8443, [("grpc.http_proxy", "")]) is None


def test_explicit_empty_grpc_bypass_does_not_use_general_bypass(monkeypatch):
    monkeypatch.setenv("grpc_proxy", "http://proxy.example:3128")
    monkeypatch.setenv("no_grpc_proxy", "")
    monkeypatch.setenv("no_proxy", "listener.example")

    assert grpc_utils._proxy_for_target("listener.example", 8443, None) == ("proxy.example", 3128, None)


def test_probe_connect_reserves_time_for_fallback_address(monkeypatch):
    clock = ManualClock(now=0)
    monkeypatch.setattr(grpc_utils, "time", clock)
    ipv6, ipv4 = MagicMock(), MagicMock()
    pending = MagicMock(closed=False)
    pending.resolve_addresses.return_value = [
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::1", 8443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 8443)),
    ]

    def stalled_address(address):
        clock.advance(ipv6.settimeout.call_args.args[0])
        raise TimeoutError

    ipv6.connect.side_effect = stalled_address
    monkeypatch.setattr(grpc_utils.socket, "socket", MagicMock(side_effect=[ipv6, ipv4]))
    assert grpc_utils._connect_raw("example", 8443, 10, pending) is ipv4
    ipv6.close.assert_called_once()
    ipv4.connect.assert_called_once_with(("127.0.0.1", 8443))
    ipv4.settimeout.assert_called_once_with(5.0)


def test_probe_connect_tries_ipv4_when_ipv6_socket_creation_fails(monkeypatch):
    ipv4 = MagicMock()
    ipv4_address = ("127.0.0.1", 8443)
    pending = MagicMock(closed=False)
    pending.resolve_addresses.return_value = [
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::1", 8443, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ipv4_address),
    ]
    open_socket = MagicMock(side_effect=[OSError(errno.EAFNOSUPPORT, "IPv6 unavailable"), ipv4])
    monkeypatch.setattr(grpc_utils, "socket", SimpleNamespace(socket=open_socket))

    assert grpc_utils._connect_raw("example", 8443, None, pending) is ipv4

    assert open_socket.call_args_list == [
        call(socket.AF_INET6, socket.SOCK_STREAM, 0),
        call(socket.AF_INET, socket.SOCK_STREAM, 0),
    ]
    pending.register.assert_called_once_with(ipv4)
    pending.release.assert_not_called()
    ipv4.connect.assert_called_once_with(ipv4_address)
    ipv4.close.assert_not_called()


def test_probe_deadline_is_shared_across_proxy_response_reads(monkeypatch):
    clock = ManualClock(now=0)
    monkeypatch.setattr(grpc_utils, "time", clock)
    raw, context = MagicMock(), MagicMock()
    monkeypatch.setattr(grpc_utils, "_connect_raw", MagicMock(return_value=raw))
    monkeypatch.setattr(
        grpc_utils,
        "_probe_config",
        MagicMock(return_value=(context, "listener", 443, "listener", 1.0, ("proxy", 80, None))),
    )
    timeouts = []

    def receive(size):
        timeout = raw.settimeout.call_args.args[0]
        timeouts.append(timeout)
        clock.advance(0.4)
        # Finite response on the old implementation, so a regression fails promptly.
        return b"x" if len(timeouts) < 4 else b"\r\n\r\n"

    raw.recv.side_effect = receive
    with pytest.raises(TimeoutError, match="certificate probe timed out"):
        grpc_utils.probe_grpc_peer_cert({})
    assert timeouts == pytest.approx([1.0, 0.6, 0.2])
    context.wrap_socket.assert_not_called()
    raw.close.assert_called_once()


def test_grpc_connector_stop_does_not_wait_for_stalled_dns(tmp_path, monkeypatch):
    ca_key, ca_public = generate_keys()
    ca_cert = generate_cert(Identity("rootCA"), Identity("rootCA"), ca_key, ca_public, ca=True)
    client_key, client_public = generate_keys()
    client_cert = generate_cert(Identity("site-1"), Identity("rootCA"), ca_key, client_public)
    for name, data in {
        "rootCA.pem": serialize_cert(ca_cert),
        "client.crt": serialize_cert(client_cert),
        "client.key": serialize_pri_key(client_key),
    }.items():
        (tmp_path / name).write_bytes(data)

    entered, release = threading.Event(), threading.Event()

    def stalled_lookup(*args, **kwargs):
        entered.set()
        release.wait(10)
        return []

    monkeypatch.setenv("no_grpc_proxy", "listener.invalid")
    manager = ConnManager(Endpoint("site-1"))
    driver = grpc_driver.GrpcDriver()
    manager.add_connector(
        driver,
        {
            DriverParams.SCHEME.value: "grpcs",
            DriverParams.HOST.value: "listener.invalid",
            DriverParams.PORT.value: 8443,
            DriverParams.CA_CERT.value: str(tmp_path / "rootCA.pem"),
            DriverParams.CLIENT_CERT.value: str(tmp_path / "client.crt"),
            DriverParams.CLIENT_KEY.value: str(tmp_path / "client.key"),
            DriverParams.CONNECT_TIMEOUT.value: None,
        },
        Mode.ACTIVE,
    )
    stopper = CheckedThread(target=manager.stop)
    stopped_promptly = False
    with patch.object(grpc_utils.socket, "getaddrinfo", side_effect=stalled_lookup):
        try:
            manager.start()
            assert entered.wait(3), "certificate probe did not reach DNS"
            stopper.start()
            stopper.join(timeout=3)
            stopped_promptly = not stopper.is_alive()
        finally:
            release.set()
            if stopper.ident is None:
                stopper.start()
            stopper.join(timeout=5)
            resolver = driver.pending_probes.resolver_job
            if resolver:
                resolver["thread"].join(timeout=5)
                assert not resolver["thread"].is_alive()
            assert not stopper.is_alive()
            stopper.raise_if_failed()
    assert stopped_promptly, "stalled DNS delayed connector shutdown"


@pytest.mark.parametrize("scoped", [True, False])
def test_grpc_servicer_records_peer_identity_of_authenticated_stream(scoped):
    servicer = grpc_driver.Servicer(_server())
    pem = _cert_pem("site-1", scoped)

    with (
        patch.object(grpc_driver, "StreamConnection") as connection_cls,
        patch.object(grpc_driver.threading, "Thread"),
    ):
        connection_cls.return_value.generate_output.return_value = iter([])
        list(servicer.Stream(iter([]), _authenticated_context(pem)))

    conn_props = connection_cls.call_args.args[2]
    assert conn_props[DriverParams.PEER_CN.value] == "site-1"
    assert conn_props[DriverParams.PEER_CERT.value] == _der(pem)


@pytest.mark.parametrize("scoped", [True, False])
def test_aio_grpc_servicer_records_peer_identity_of_authenticated_stream(scoped):
    servicer = aio_grpc_driver.Servicer(_server(), aio_ctx=MagicMock())
    pem = _cert_pem("site-1", scoped)

    async def consume():
        async for _ in servicer.Stream(iter([]), _authenticated_context(pem)):
            pass

    with patch.object(aio_grpc_driver, "AioStreamSession") as session_cls:
        session_cls.return_value.read_oq = AsyncMock(side_effect=asyncio.CancelledError())
        asyncio.run(consume())

    conn_props = session_cls.call_args.kwargs["conn_props"]
    assert conn_props[DriverParams.PEER_CN.value] == "site-1"
    assert conn_props[DriverParams.PEER_CERT.value] == _der(pem)


def _listener_cert(dns_names=(), addresses=(), common_name="server", subject_alt_name=None) -> bytes:
    key, public_key = generate_keys()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)] if common_name else [])
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(public_key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
    )
    names = [x509.DNSName(name) for name in dns_names]
    names += [x509.IPAddress(ipaddress.ip_address(address)) for address in addresses]
    if names:
        subject_alt_name = x509.SubjectAlternativeName(names)
    if subject_alt_name:
        builder = builder.add_extension(subject_alt_name, critical=False)
    return builder.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.DER)


def _verification_error(verify_code: int) -> ssl.SSLCertVerificationError:
    error = ssl.SSLCertVerificationError(1, "certificate verify failed")
    error.verify_code = verify_code
    return error


HOSTNAME_MISMATCH, IP_ADDRESS_MISMATCH, UNKNOWN_ISSUER = 62, 64, 20


def _site_option(value: bool):
    """The site's explicit tls_verify_hostname setting in comm_config.json."""
    return patch.object(grpc_utils, "hostname_verification_enabled", return_value=value)


@pytest.mark.parametrize(
    "dns_names, addresses, expected",
    [
        (["*.fl.example.com", "server1.example.com"], ["10.1.2.3"], "server1.example.com"),
        ([], ["10.1.2.3"], "10.1.2.3"),
        (["*.fl.example.com"], ["10.1.2.3"], "10.1.2.3"),
        (["*.fl.example.com"], [], "host.fl.example.com"),
        ([], [], "server"),
    ],
)
def test_name_for_the_grpc_check_is_one_the_certificate_is_valid_for(dns_names, addresses, expected):
    assert grpc_utils._cert_host_name(_listener_cert(dns_names, addresses)) == expected


def test_no_name_is_given_to_grpc_when_the_certificate_has_none_it_accepts():
    # gRPC ignores the common name of a certificate that has subject alternative names
    uri_only = x509.SubjectAlternativeName([x509.UniformResourceIdentifier("spiffe://fl/server")])

    with pytest.raises(ValueError, match="no DNS name and no IP address"):
        grpc_utils._cert_host_name(_listener_cert(subject_alt_name=uri_only))


def test_legacy_grpc_certificate_without_san_requires_a_common_name():
    with pytest.raises(ValueError, match="no subject alternative name and no common name"):
        grpc_utils._cert_host_name(_listener_cert(common_name=None))


@pytest.mark.parametrize("site_option", [True, False])
def test_grpc_channel_is_unchanged_when_the_certificate_is_valid_for_the_host(site_option):
    cert = _listener_cert(["localhost"])
    with _site_option(site_option), patch.object(grpc_utils, "probe_grpc_peer_cert", return_value=cert) as probe:
        assert grpc_utils.probe_grpc_listener({}, [("grpc.keepalive_time_ms", 1)]) == (cert, None)

    assert probe.call_count == 1


@pytest.mark.parametrize("aio", [False, True])
def test_grpc_process_reports_that_the_host_check_is_off_when_its_certificates_are_valid(aio, monkeypatch):
    # the notice is how an operator learns of the default: it must not wait for a certificate that fails
    monkeypatch.setattr(net_utils, "_hostname_check_off_logged", False)
    monkeypatch.setattr(CommConfigurator, "get_tls_verify_hostname", lambda self, default=False: False)
    cert = _listener_cert(["localhost"])
    with (
        patch.object(net_utils, "log") as log,
        patch.object(grpc_utils, "probe_grpc_peer_cert", return_value=cert),
        patch.object(grpc_utils, "probe_grpc_peer_cert_aio", AsyncMock(return_value=cert)),
    ):
        for _ in range(2):
            if aio:
                assert asyncio.run(grpc_utils.probe_grpc_listener_aio({})) == (cert, None)
            else:
                assert grpc_utils.probe_grpc_listener({}) == (cert, None)

    assert [call.args[0].split(":")[0] for call in log.info.call_args_list] == ["TLS hostname verification is off"]


@pytest.mark.parametrize("mismatch", [HOSTNAME_MISMATCH, IP_ADDRESS_MISMATCH])
def test_grpc_is_given_a_certificate_name_while_the_host_check_is_off(mismatch):
    cert = _listener_cert(["server.example.com"])
    probes = []

    def probe(params, options=None, pending=None, check_hostname=True):
        probes.append(check_hostname)
        if check_hostname:
            raise _verification_error(mismatch)
        return cert

    with _site_option(False), patch.object(grpc_utils, "probe_grpc_peer_cert", probe):
        assert grpc_utils.probe_grpc_listener({}) == (cert, "server.example.com")

    assert probes == [True, False]


def test_grpc_rejects_a_certificate_without_the_host_name_when_the_site_turns_the_check_on():
    error = _verification_error(HOSTNAME_MISMATCH)
    with _site_option(True), patch.object(grpc_utils, "probe_grpc_peer_cert", side_effect=error) as probe:
        with pytest.raises(ssl.SSLCertVerificationError):
            grpc_utils.probe_grpc_listener({})

    assert probe.call_count == 1


def test_grpc_with_the_host_check_off_still_rejects_a_certificate_from_another_ca():
    error = _verification_error(UNKNOWN_ISSUER)
    with _site_option(False), patch.object(grpc_utils, "probe_grpc_peer_cert", side_effect=error) as probe:
        with pytest.raises(ssl.SSLCertVerificationError):
            grpc_utils.probe_grpc_listener({})

    assert probe.call_count == 1


def test_aio_grpc_is_given_a_certificate_name_while_the_host_check_is_off():
    cert = _listener_cert(["server.example.com"])
    probes = []

    async def probe(params, options=None, check_hostname=True):
        probes.append(check_hostname)
        if check_hostname:
            raise _verification_error(HOSTNAME_MISMATCH)
        return cert

    with _site_option(False), patch.object(grpc_utils, "probe_grpc_peer_cert_aio", probe):
        assert asyncio.run(grpc_utils.probe_grpc_listener_aio({})) == (cert, "server.example.com")
        assert asyncio.run(grpc_utils.probe_grpc_tls_name_aio({})) == "server.example.com"

    assert probes == [True, False, True, False]


def test_aio_grpc_rejects_a_certificate_without_the_host_name_when_the_site_turns_the_check_on():
    error = _verification_error(HOSTNAME_MISMATCH)
    with (
        _site_option(True),
        patch.object(grpc_utils, "probe_grpc_peer_cert_aio", AsyncMock(side_effect=error)) as probe,
    ):
        with pytest.raises(ssl.SSLCertVerificationError):
            asyncio.run(grpc_utils.probe_grpc_listener_aio({}))

    assert probe.call_count == 1


@pytest.mark.parametrize("site_option", [None, True])
def test_one_way_tls_grpc_is_not_probed_when_hostname_verification_is_enabled(site_option, monkeypatch):
    monkeypatch.setattr(
        CommConfigurator,
        "get_tls_verify_hostname",
        lambda self, default=False: default if site_option is None else True,
    )
    with (
        patch.object(grpc_utils, "probe_grpc_peer_cert") as probe,
        patch.object(grpc_utils, "probe_grpc_peer_cert_aio") as aio_probe,
    ):
        assert grpc_utils.probe_grpc_tls_name({}) is None
        assert asyncio.run(grpc_utils.probe_grpc_tls_name_aio({})) is None

    probe.assert_not_called()
    aio_probe.assert_not_called()


def test_one_way_tls_grpc_that_trusts_a_custom_ca_keeps_checking_the_host_it_connects_to(monkeypatch):
    # a custom CA may issue certificates outside the project: the site option does not turn this check off
    monkeypatch.setattr(net_utils, "_hostname_check_off_logged", False)
    params = {
        DriverParams.CUSTOM_CA_CERT.value: "/path/of/customRoot.pem",
        DriverParams.TLS_VERIFY_HOSTNAME.value: False,
    }
    with (
        patch.object(net_utils, "log") as log,
        patch.object(grpc_utils, "probe_grpc_peer_cert") as probe,
        patch.object(grpc_utils, "probe_grpc_peer_cert_aio") as aio_probe,
    ):
        assert grpc_utils.probe_grpc_tls_name(params) is None
        assert asyncio.run(grpc_utils.probe_grpc_tls_name_aio(params)) is None

    probe.assert_not_called()
    aio_probe.assert_not_called()
    log.info.assert_not_called()


def test_one_way_tls_grpc_checks_the_host_it_connects_to_when_the_probe_fails():
    refused = ConnectionRefusedError("refused")
    with (
        _site_option(False),
        patch.object(grpc_utils, "probe_grpc_peer_cert", side_effect=refused),
        patch.object(grpc_utils, "probe_grpc_peer_cert_aio", AsyncMock(side_effect=refused)),
    ):
        assert grpc_utils.probe_grpc_tls_name({}) is None
        assert asyncio.run(grpc_utils.probe_grpc_tls_name_aio({})) is None


@pytest.mark.parametrize("aio", [False, True])
@pytest.mark.parametrize("security", ["mtls", "tls", "clear"])
@pytest.mark.parametrize(
    "kit_options",
    [None, [("grpc.ssl_target_name_override", "kit.example"), ("grpc.keepalive_time_ms", 20000)]],
)
def test_grpc_driver_uses_probed_name_in_secure_channel(aio, security, kit_options):
    module = aio_grpc_driver if aio else grpc_driver
    with patch.object(grpc_driver.GrpcDriver, "setup_grpc_env_var"):
        driver = module.AioGrpcDriver() if aio else module.GrpcDriver()
    grpc = module.grpc.aio if aio else module.grpc
    auth = "probe_grpc_listener" if security == "mtls" else "probe_grpc_tls_name"
    probe = f"{auth}_aio" if aio else auth
    cert_name = "server.internal"
    peer_cert = _listener_cert(dns_names=[cert_name]) if security == "mtls" else None
    probe_result = (peer_cert, cert_name) if security == "mtls" else cert_name
    session = "AioStreamSession" if aio else "StreamConnection"
    driver.options = [("grpc.ssl_target_name_override", "other-kit.example")]
    secure = security != "clear"
    connector = MagicMock(
        params={
            "scheme": "grpcs" if secure else "grpc",
            "connection_security": security,
            "host": "listener.example.com",
            "port": 8002,
            DriverParams.GRPC_OPTIONS.value: kit_options,
        }
    )
    connector.stopped.is_set.return_value = False
    with (
        patch.object(module, probe, return_value=probe_result) as name_probe,
        patch.object(module, "get_grpc_client_credentials") as credentials,
        patch.object(module, "StreamerStub"),
        patch.object(module, session),
        patch.object(driver, "add_connection", return_value=False),
        patch.object(grpc, "secure_channel" if secure else "insecure_channel") as channel,
    ):
        if aio:
            channel.return_value.close = AsyncMock()
            asyncio.run(driver._start_connect(connector, MagicMock()))
        else:
            driver.connect(connector)

    base_options = module.GRPC_DEFAULT_OPTIONS if kit_options is None else kit_options
    assert channel.call_args.args == ("listener.example.com:8002",)
    if not secure:
        name_probe.assert_not_called()
        credentials.assert_not_called()
        assert channel.call_args.kwargs["options"] == base_options
        return

    name_probe.assert_called_once()
    assert name_probe.call_args.args[1] == base_options
    credentials.assert_called_once_with(connector.params, peer_cert=peer_cert)
    actual_options = dict(channel.call_args.kwargs["options"])
    assert actual_options.pop("grpc.ssl_target_name_override") == cert_name
    expected_options = dict(base_options)
    expected_options.pop("grpc.ssl_target_name_override", None)
    assert actual_options == expected_options


def test_one_way_tls_probe_trusts_what_the_channel_trusts_and_sends_no_client_certificate(tmp_path):
    key, public_key = generate_keys()
    ca_file = tmp_path / "customCA.pem"
    ca_file.write_bytes(serialize_cert(generate_cert(Identity("ca"), Identity("ca"), key, public_key, ca=True)))
    params = {
        DriverParams.HOST.value: "localhost",
        DriverParams.PORT.value: 8002,
        DriverParams.CONNECTION_SECURITY.value: "tls",
        DriverParams.CA_CERT.value: str(tmp_path / "not_used.pem"),
        DriverParams.CUSTOM_CA_CERT.value: str(ca_file),
    }

    context = grpc_utils._probe_config(params, None, check_hostname=False)[0]

    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is False
    assert [ca["subject"] for ca in context.get_ca_certs()] == [((("commonName", "ca"),),)]
    assert grpc_utils._probe_config(params, None)[0].check_hostname is True

    with patch.object(grpc_utils, "_probe_async", return_value=b"verified cert") as handshake:
        assert asyncio.run(grpc_utils.probe_grpc_peer_cert_aio(params, check_hostname=False)) == b"verified cert"
    async_context, host, port, *_ = handshake.await_args.args
    assert (host, port) == ("localhost", 8002)
    assert async_context.verify_mode == ssl.CERT_REQUIRED
    assert async_context.check_hostname is False


def test_grpc_channel_checks_the_given_certificate_name():
    driver_options = [
        ("grpc.max_send_message_length", 1),
        ("grpc.ssl_target_name_override", "configured"),
        # gRPC refuses a call whose authority the certificate is not valid for
        ("grpc.default_authority", "configured:8002"),
    ]

    options = grpc_utils.get_grpc_client_options(driver_options, "server.example.com")

    assert options == [("grpc.max_send_message_length", 1), ("grpc.ssl_target_name_override", "server.example.com")]
    assert len(driver_options) == 3, "the driver's own options are shared by its connections"
    assert grpc_utils.get_grpc_client_options(driver_options) == driver_options
