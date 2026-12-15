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
from unittest.mock import patch

import pytest

from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import (
    encode_url,
    get_ssl_context,
    get_tcp_urls,
    hostname_verification_enabled,
    parse_url,
)
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key


class TestNetUtils:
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
            DriverParams.HOST.value: "server.example",
            DriverParams.LISTEN_HOST.value: "127.0.0.1",
        }

        assert get_tcp_urls("tcp", resources) == ("tcp://server.example:1234", "tcp://127.0.0.1:1234")

    @patch("nvflare.fuel.f3.drivers.net_utils.get_open_tcp_port", return_value=1234)
    def test_tcp_listener_default_remains_wildcard(self, _):
        assert get_tcp_urls("tcp", {DriverParams.HOST.value: "server.example"}) == (
            "tcp://server.example:1234",
            "tcp://0:1234",
        )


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


def _tls_handshake(pki, host, ca_cert=None):
    """Handshake between the contexts F3 builds for a client and a listener, with no socket in between.

    Raises what the client raises when it must not accept the server certificate for this host.
    """
    tls = {DriverParams.SCHEME.value: "stcp", DriverParams.CONNECTION_SECURITY.value: "tls"}
    client_ctx = get_ssl_context({**tls, DriverParams.CA_CERT.value: ca_cert or pki.ca_cert}, ssl_server=False)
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


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("configured, expected", [("false", False), ("true", True), (None, None)])
def test_tls_hostname_policy_parses_connector_parameters(default, configured, expected):
    params = parse_url(f"grpcs://listener.test:8002?tls_verify_hostname={configured}")
    if configured is None:
        params[DriverParams.TLS_VERIFY_HOSTNAME.value] = None
    assert hostname_verification_enabled(default=default, params=params) is (default if expected is None else expected)


def test_tls_hostname_policy_rejects_invalid_url_value():
    params = parse_url("grpcs://listener.test:8002?tls_verify_hostname=invalid")
    with pytest.raises(ValueError, match="tls_verify_hostname must be a boolean"):
        hostname_verification_enabled(default=True, params=params)
