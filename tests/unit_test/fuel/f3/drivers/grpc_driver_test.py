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
import ipaddress
import socket
import ssl
import threading
from unittest.mock import AsyncMock, Mock, patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.x509.oid import NameOID

from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.drivers import aio_grpc_driver, grpc_driver, net_utils
from nvflare.fuel.f3.drivers.connector_info import ConnectorInfo, Mode
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.grpc import utils as grpc_utils
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert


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

    async def probe(params, options=None, check_hostname=True, *, pending=None):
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


@pytest.mark.parametrize("security", ["tls", "mtls"])
@pytest.mark.parametrize("site_policy", [None, True])
def test_grpc_preserves_native_tls_when_hostname_verification_is_enabled(security, site_policy):
    params = {"connection_security": security, "tls_verify_hostname": site_policy}
    with (
        patch.object(grpc_utils, "probe_grpc_peer_cert") as sync_probe,
        patch.object(grpc_utils, "probe_grpc_peer_cert_aio") as async_probe,
    ):
        assert grpc_utils.prepare_grpc_client_tls(params) == (None, None)
        assert asyncio.run(grpc_utils.prepare_grpc_client_tls_aio(params)) == (None, None)
    sync_probe.assert_not_called()
    async_probe.assert_not_awaited()


def test_aio_grpc_cancels_a_wait_for_daemon_dns():
    lookup_started = threading.Event()
    release_lookup = threading.Event()
    lookup_threads = []
    pending = grpc_utils.PendingProbeSockets()

    def lookup(host, port, *, type):
        lookup_threads.append(threading.current_thread())
        lookup_started.set()
        assert release_lookup.wait(5)
        return [(socket.AF_INET, type, 0, "", ("127.0.0.1", port))]

    async def exercise():
        connection = asyncio.create_task(
            grpc_utils._probe_async(None, "listener.example", 8002, "listener.example", None, pending)
        )
        try:
            for _ in range(100):
                if lookup_started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert lookup_started.is_set()
            assert lookup_threads[0].daemon
            pending.cancel()
            with pytest.raises(ConnectionAbortedError):
                await asyncio.wait_for(connection, timeout=1)
        finally:
            release_lookup.set()
            if not connection.done():
                connection.cancel()
                await asyncio.gather(connection, return_exceptions=True)

    with patch.object(grpc_utils.socket, "getaddrinfo", side_effect=lookup):
        asyncio.run(exercise())
        if lookup_threads:
            lookup_threads[0].join(timeout=2)
            assert not lookup_threads[0].is_alive()


@pytest.mark.parametrize("first_stalls", [True, False])
def test_aio_grpc_falls_back_to_the_other_address_family(first_stalls):
    pending = grpc_utils.PendingProbeSockets()
    ipv6 = ("::1", 8002, 0, 0)
    ipv4 = ("127.0.0.1", 8002)
    addresses = [
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ipv6),
        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::2", 8002, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ipv4),
    ]

    async def exercise():
        attempts = []
        ipv6_started = asyncio.Event()
        cancelled = asyncio.Event()

        async def connect(raw, address):
            attempts.append((raw, address))
            if raw.family == socket.AF_INET6:
                if address == ipv6:
                    ipv6_started.set()
                    if not first_stalls:
                        raise ConnectionRefusedError("IPv6 address refused the connection")
                try:
                    await asyncio.Future()
                finally:
                    cancelled.set()
            assert ipv6_started.is_set()
            assert address == ipv4

        async def open_tls_stream(*, sock, ssl, server_hostname):
            assert sock is attempts[1][0]
            return None, Mock(transport=Mock(abort=sock.close))

        loop = asyncio.get_running_loop()
        delay = 0.25 if first_stalls else 5
        with (
            patch.object(grpc_utils, "_HAPPY_EYEBALLS_DELAY", delay),
            patch.object(pending, "resolve_addresses_aio", return_value=addresses),
            patch.object(loop, "sock_connect", side_effect=connect),
            patch.object(asyncio, "open_connection", side_effect=open_tls_stream),
            patch.object(grpc_utils, "_verified_peer_cert", return_value=b"verified certificate"),
        ):
            probe = grpc_utils._probe_async(None, "listener.example", 8002, "listener.example", None, pending)
            assert await asyncio.wait_for(probe, timeout=3) == b"verified certificate"
        assert cancelled.is_set() is first_stalls
        assert all(raw.fileno() == -1 for raw, _ in attempts)
        assert [address for _, address in attempts[:2]] == [ipv6, ipv4]

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "host, options, variables, expected",
    [
        ("example.test", [], {"https_proxy": "http://proxy.test"}, ("proxy.test", 443, None)),
        (
            "example.test",
            [("grpc.http_proxy", b"http://kit-proxy.test:8080")],
            {"grpc_proxy": "http://env-proxy.test"},
            ("kit-proxy.test", 8080, None),
        ),
        ("example.test", [("grpc.http_proxy", "")], {"grpc_proxy": "http://proxy.test"}, None),
        ("example.test", [("grpc.enable_http_proxy", 0)], {"grpc_proxy": "http://proxy.test"}, None),
        ("node.example.test", [], {"no_proxy": "other.test, .EXAMPLE.TEST"}, None),
        ("10.11.12.13", [], {"no_grpc_proxy": "10.0.0.0/8"}, None),
        (
            "node.example.test",
            [],
            {"no_proxy": ".example.test", "no_grpc_proxy": "", "http_proxy": "http://proxy.test:8080"},
            ("proxy.test", 8080, None),
        ),
        ("example.test", [("grpc.http_proxy", "https://unsupported.test")], {}, None),
        ("example.test", [("grpc.http_proxy", "http://invalid.test:port")], {}, None),
    ],
)
def test_grpc_probe_uses_channel_proxy_policy(monkeypatch, host, options, variables, expected):
    for name in ("grpc_proxy", "https_proxy", "http_proxy", "no_grpc_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    assert grpc_utils._proxy_for_target(host, 8002, options) == expected


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("kit_options", [None, [("grpc.default_authority", "selected-kit.test")]])
def test_grpc_clear_channel_uses_selected_kit_options_and_closes_if_startup_fails(asynchronous, kit_options):
    module = aio_grpc_driver if asynchronous else grpc_driver
    driver = module.AioGrpcDriver() if asynchronous else module.GrpcDriver()
    driver.options = [("grpc.default_authority", "other-kit.test")]
    params = {"scheme": "grpc", "host": "listener.test", "port": 8002, "grpc_options": kit_options}
    connector = ConnectorInfo("test", driver, params, Mode.ACTIVE, 0, 0, False, threading.Event())
    transport = module.grpc.aio if asynchronous else module.grpc
    close = AsyncMock() if asynchronous else Mock()

    with (
        patch.object(transport, "insecure_channel", return_value=Mock(close=close)) as open_channel,
        patch.object(module, "StreamerStub", side_effect=RuntimeError("stream setup failed")),
    ):
        if asynchronous:
            context = module._ConnCtx()
            asyncio.run(driver._start_connect(connector, None, context))
            assert "stream setup failed" in context.error
            assert context.waiter.is_set()
            close.assert_awaited_once_with()
        else:
            driver.connect(connector)
            close.assert_called_once_with()

    expected = module.GRPC_DEFAULT_OPTIONS if kit_options is None else kit_options
    open_channel.assert_called_once_with("listener.test:8002", options=expected)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_grpc_does_not_create_channel_if_connector_stops_during_probe(asynchronous):
    module = aio_grpc_driver if asynchronous else grpc_driver
    driver = module.AioGrpcDriver() if asynchronous else module.GrpcDriver()
    params = {"scheme": "grpcs", "host": "listener.test", "port": 8002}
    connector = ConnectorInfo("test", driver, params, Mode.ACTIVE, 0, 0, False, threading.Event())

    def stop_during_probe(*_):
        connector.stopped.set()
        return None, None

    if asynchronous:
        with (
            patch.object(module, "prepare_grpc_client_tls_aio", side_effect=stop_during_probe) as probe,
            patch.object(module.grpc.aio, "secure_channel") as open_channel,
        ):
            context = module._ConnCtx()
            asyncio.run(driver._start_connect(connector, None, context))
        probe.assert_awaited_once()
        assert context.waiter.is_set()
    else:
        with (
            patch.object(module, "prepare_grpc_client_tls", side_effect=stop_during_probe) as probe,
            patch.object(module.grpc, "secure_channel") as open_channel,
        ):
            driver.connect(connector)
        probe.assert_called_once()

    open_channel.assert_not_called()


def test_grpc_probe_does_not_retry_an_address_after_certificate_rejection():
    error = _verification_error(UNKNOWN_ISSUER)
    addresses = [
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 8002)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.2", 8002)),
    ]
    pending = grpc_utils.PendingProbeSockets()
    tls_socket = Mock()
    tls_socket.do_handshake.side_effect = error
    context = Mock()
    context.wrap_socket.return_value = tls_socket
    with (
        patch.object(
            grpc_utils, "_probe_config", return_value=(context, "listener.test", 8002, "listener.test", 5, None)
        ),
        patch.object(pending, "resolve_addresses", return_value=addresses),
        patch.object(grpc_utils.socket, "socket") as socket_factory,
        pytest.raises(ssl.SSLCertVerificationError) as result,
    ):
        grpc_utils.probe_grpc_peer_cert({}, pending=pending)

    assert result.value is error
    socket_factory.assert_called_once()
    tls_socket.close.assert_called_once()
    assert not pending.sockets


def test_aio_grpc_probe_does_not_retry_an_address_after_certificate_rejection():
    error = _verification_error(UNKNOWN_ISSUER)
    addresses = [
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 8002)),
        (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.2", 8002)),
    ]
    pending = grpc_utils.PendingProbeSockets()
    with (
        patch.object(pending, "resolve_addresses_aio", return_value=addresses),
        patch.object(grpc_utils, "_probe_address_aio", side_effect=error) as attempt,
        pytest.raises(ssl.SSLCertVerificationError) as result,
    ):
        asyncio.run(grpc_utils._probe_async(None, "listener.test", 8002, "listener.test", None, pending))

    assert result.value is error
    attempt.assert_awaited_once()
