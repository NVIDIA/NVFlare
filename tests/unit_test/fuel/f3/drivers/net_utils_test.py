# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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
import ssl
from pathlib import Path
from unittest.mock import patch

import pytest

from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import encode_url, get_ssl_context, get_tcp_urls, parse_url, short_url
from nvflare.fuel.f3.drivers.tcp_driver import TcpDriver
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key


class TestNetUtils:
    @pytest.mark.parametrize(("ssl_server", "source_role"), [(True, "client"), (False, "server")])
    @patch("nvflare.fuel.f3.drivers.net_utils.ssl.create_default_context")
    def test_mtls_context_reuses_complete_participant_pair(self, mock_context, ssl_server, source_role):
        cert = f"{source_role}.crt"
        key = f"{source_role}.key"
        params = {
            DriverParams.SCHEME.value: "stcp",
            DriverParams.CA_CERT.value: "rootCA.pem",
            f"{source_role}_cert": cert,
            f"{source_role}_key": key,
        }

        get_ssl_context(params, ssl_server=ssl_server)

        mock_context.return_value.load_cert_chain.assert_called_once_with(certfile=cert, keyfile=key)

    def test_encode_url(self):

        params = {
            DriverParams.SCHEME.value: "tcp",
            DriverParams.HOST.value: "flare.test.com",
            DriverParams.PORT.value: 1234,
            "b": "test value",
            "a": 123,
            "r": False,
        }

        url = encode_url(params)
        assert url == "tcp://flare.test.com:1234?b=test+value&a=123&r=False"

    def test_parse_url(self):
        url = "grpc://test.com:8002?a=123&b=test"
        params = parse_url(url)
        assert params.get(DriverParams.URL) == url
        assert int(params.get(DriverParams.PORT)) == 8002
        assert params.get("a") == "123"
        assert params.get("b") == "test"

    @patch("nvflare.fuel.f3.drivers.net_utils.get_open_tcp_port", return_value=1234)
    def test_tcp_listener_uses_explicit_listening_host(self, _):
        resources = {
            DriverParams.HOST.value: "127.0.0.1",
            DriverParams.LISTEN_HOST.value: "127.0.0.1",
        }

        assert get_tcp_urls("tcp", resources) == ("tcp://127.0.0.1:1234", "tcp://127.0.0.1:1234")

    @pytest.mark.parametrize("host", [None, "localhost", "LOCALHOST."])
    @patch("nvflare.fuel.f3.drivers.net_utils.get_open_tcp_port", return_value=1234)
    def test_tcp_listener_defaults_localhost_to_ipv4_loopback(self, _, host):
        resources = {} if host is None else {DriverParams.HOST.value: host}

        assert get_tcp_urls("tcp", resources) == (
            f"tcp://{host or 'localhost'}:1234",
            "tcp://127.0.0.1:1234",
        )

    @pytest.mark.parametrize("host", ["127.0.0.1", "127.42.0.9"])
    @patch("nvflare.fuel.f3.drivers.net_utils.get_open_tcp_port", return_value=1234)
    def test_tcp_listener_defaults_ipv4_loopback_literal_to_itself(self, _, host):
        assert get_tcp_urls("tcp", {DriverParams.HOST.value: host}) == (
            f"tcp://{host}:1234",
            f"tcp://{host}:1234",
        )

    @pytest.mark.parametrize("host", ["server.example", "::1"])
    @patch("nvflare.fuel.f3.drivers.net_utils.get_open_tcp_port", return_value=1234)
    def test_tcp_listener_default_remains_wildcard(self, _, host):
        assert get_tcp_urls("tcp", {DriverParams.HOST.value: host}) == (
            f"tcp://{host}:1234",
            "tcp://0:1234",
        )

    @patch("nvflare.fuel.f3.drivers.net_utils.get_open_tcp_port", return_value=1234)
    def test_mtls_tcp_listener_advertises_stcp_end_to_end(self, _):
        resources = {
            DriverParams.HOST.value: "site-1",
            DriverParams.CONNECTION_SECURITY.value: "mtls",
        }

        assert TcpDriver.get_urls("tcp", resources) == ("stcp://site-1:1234", "stcp://0:1234")

    @pytest.mark.parametrize(
        "params, expected",
        [
            ({"scheme": "tcp", "host": "site-1", "port": 8002}, "tcp://site-1:8002"),
            ({"scheme": "grpc", "host": "localhost"}, "grpc://localhost"),
            ({"url": "tcp://old:9999", "scheme": "grpc"}, "tcp://old:9999"),
        ],
    )
    def test_short_url_does_not_require_optional_url_fields(self, params, expected):
        assert short_url(params) == expected


def _site_option(value):
    """The site's tls_verify_hostname setting in comm_config.json; False when the site does not set it."""
    return patch("nvflare.fuel.f3.comm_config.CommConfigurator.get_tls_verify_hostname", return_value=value)


class _Pki:
    """A project CA and one server certificate, issued the way provisioning issues them."""

    def __init__(self, folder, default_host=None, host_names=None):
        self.folder = folder
        ca_key, ca_public_key = generate_keys()
        ca = Identity("rootCA")
        self.ca_cert = self._write("rootCA.pem", serialize_cert(generate_cert(ca, ca, ca_key, ca_public_key, ca=True)))
        key, public_key = generate_keys()
        cert = generate_cert(
            Identity("server"),
            ca,
            ca_key,
            public_key,
            server_default_host=default_host,
            server_additional_hosts=host_names,
        )
        self.server_cert = self._write("server.crt", serialize_cert(cert))
        self.server_key = self._write("server.key", serialize_pri_key(key))

    def _write(self, name, data):
        path = self.folder / name
        path.write_bytes(data)
        return str(path)


def _tls_handshake(pki, host, **client_certs):
    """Handshake between the contexts F3 builds for a client and a listener, with no socket in between.

    Raises what the client raises when it must not accept the server certificate for this host.
    """
    tls = {DriverParams.SCHEME.value: "stcp", DriverParams.CONNECTION_SECURITY.value: "tls"}
    client_ctx = get_ssl_context({**tls, DriverParams.CA_CERT.value: pki.ca_cert, **client_certs}, ssl_server=False)
    server_ctx = get_ssl_context(
        {
            **tls,
            DriverParams.CA_CERT.value: pki.ca_cert,
            DriverParams.SERVER_CERT.value: pki.server_cert,
            DriverParams.SERVER_KEY.value: pki.server_key,
        },
        ssl_server=True,
    )
    to_client, to_server = ssl.MemoryBIO(), ssl.MemoryBIO()
    client = client_ctx.wrap_bio(to_client, to_server, server_hostname=host)
    server = server_ctx.wrap_bio(to_server, to_client, server_side=True)
    pending = [client, server]
    for _ in range(10):
        for side in list(pending):
            try:
                side.do_handshake()
                pending.remove(side)
            except ssl.SSLWantReadError:
                pass
        if not pending:
            return
    raise AssertionError("TLS handshake did not complete")


class TestHostnameVerification:
    CLIENT = {DriverParams.SCHEME.value: "stcp", DriverParams.CA_CERT.value: "rootCA.pem"}

    @pytest.fixture
    def pki(self, tmp_path):
        return _Pki(tmp_path, default_host="fl.example.com", host_names=["*.cluster.example.com"])

    def test_check_is_off_unless_the_site_turns_it_on(self):
        with _site_option(False), patch("nvflare.fuel.f3.drivers.net_utils.ssl.SSLContext.load_verify_locations"):
            ctx = get_ssl_context(dict(self.CLIENT), ssl_server=False)
        assert ctx.check_hostname is False
        assert ctx.verify_mode == ssl.CERT_REQUIRED  # the CA is verified either way

    def test_site_option_turns_the_check_on(self):
        with _site_option(True), patch("nvflare.fuel.f3.drivers.net_utils.ssl.SSLContext.load_verify_locations"):
            ctx = get_ssl_context(dict(self.CLIENT), ssl_server=False)
        assert ctx.check_hostname is True
        assert ctx.verify_mode == ssl.CERT_REQUIRED

    @pytest.mark.parametrize("ca_param", ["ca_cert", "custom_ca_cert"])
    def test_matching_hostname_does_not_allow_an_ambient_issuer(self, pki, tmp_path_factory, monkeypatch, ca_param):
        other_ca = _Pki(tmp_path_factory.mktemp("other_ca")).ca_cert
        monkeypatch.setenv("SSL_CERT_FILE", pki.ca_cert)
        issuer = ssl.PEM_cert_to_DER_cert(Path(pki.ca_cert).read_text())
        assert issuer in ssl.create_default_context().get_ca_certs(binary_form=True)

        with _site_option(True):
            _tls_handshake(pki, "fl.example.com", ca_cert=other_ca, custom_ca_cert=pki.ca_cert)
            with pytest.raises(ssl.SSLCertVerificationError):
                _tls_handshake(pki, "fl.example.com", **{ca_param: other_ca})

    def test_mtls_trusts_only_the_provisioned_bundle(self, pki, tmp_path_factory, monkeypatch):
        roots = [Path(_Pki(tmp_path_factory.mktemp("root")).ca_cert).read_text() for _ in range(2)]
        bundle = pki.folder / "bundle.pem"
        bundle.write_text("".join(roots))
        monkeypatch.setenv("SSL_CERT_FILE", pki.ca_cert)
        params = {"scheme": "stcp", "ca_cert": str(bundle), "custom_ca_cert": pki.ca_cert}
        ctx = get_ssl_context(params, ssl_server=False)
        assert set(ctx.get_ca_certs(binary_form=True)) == {ssl.PEM_cert_to_DER_cert(root) for root in roots}

    def test_listener_context_does_not_check_hostnames(self, pki):
        params = {
            DriverParams.SCHEME.value: "stcp",
            DriverParams.CA_CERT.value: pki.ca_cert,
            DriverParams.SERVER_CERT.value: pki.server_cert,
            DriverParams.SERVER_KEY.value: pki.server_key,
        }
        with _site_option(True):
            assert get_ssl_context(params, ssl_server=True).check_hostname is False

    @pytest.mark.parametrize("host", ["fl.example.com", "node1.cluster.example.com", "NODE-7.Cluster.Example.Com"])
    def test_checked_client_accepts_hosts_the_certificate_names(self, pki, host):
        with _site_option(True):
            _tls_handshake(pki, host)

    @pytest.mark.parametrize(
        "host",
        [
            "other.example.com",  # not in the certificate
            "cluster.example.com",  # a wildcard does not cover its own domain
            "a.b.cluster.example.com",  # nor more than one label
        ],
    )
    def test_checked_client_rejects_hosts_the_certificate_does_not_name(self, pki, host):
        with _site_option(True), pytest.raises(ssl.SSLCertVerificationError, match="[Hh]ostname mismatch"):
            _tls_handshake(pki, host)

    def test_unchecked_client_accepts_any_host_but_still_verifies_the_ca(self, pki, tmp_path_factory):
        with _site_option(False):
            _tls_handshake(pki, "other.example.com")
            other_ca = _Pki(tmp_path_factory.mktemp("other_ca")).ca_cert
            with pytest.raises(ssl.SSLCertVerificationError, match="certificate verify failed"):
                _tls_handshake(pki, "fl.example.com", ca_cert=other_ca)
