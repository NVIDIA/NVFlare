# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

import json
import shutil
import tempfile
from ssl import SSLCertVerificationError
from unittest.mock import MagicMock, patch

import pytest
from requests import Response

from nvflare.fuel.f3.drivers.grpc import utils as grpc_utils
from nvflare.fuel.utils.network_utils import get_open_ports
from nvflare.tool.package_checker import utils
from nvflare.tool.package_checker.utils import (
    NVFlareRole,
    get_required_args_for_overseer_agent,
    try_bind_address,
    try_write_dir,
)


def _mock_response(code) -> Response:
    resp = MagicMock(spec=Response)
    resp.json.return_value = {}
    resp.status_code = code
    return resp


class TestUtils:
    def test_try_write_exist(self):
        tempdir = tempfile.mkdtemp()
        assert try_write_dir(tempdir) is None
        shutil.rmtree(tempdir)

    def test_try_write_non_exist(self):
        tempdir = tempfile.mkdtemp()
        shutil.rmtree(tempdir)
        assert try_write_dir(tempdir) is None

    def test_try_write_exception(self):
        with patch("os.path.exists", side_effect=OSError("Test")):
            assert try_write_dir("hello").args == OSError("Test").args

    def test_try_bind_address(self):
        assert try_bind_address(host="localhost", port=get_open_ports(1)[0]) is None

    def test_try_bind_address_error(self):
        host = "localhost"
        port = get_open_ports(1)[0]
        with patch("socket.socket.bind", side_effect=OSError("Test")):
            assert try_bind_address(host=host, port=port).args == OSError("Test").args

    @pytest.mark.parametrize(
        "overseer_agent_class, role, result",
        [
            ("nvflare.ha.dummy_overseer_agent.DummyOverseerAgent", NVFlareRole.SERVER, ["sp_end_point"]),
            ("nvflare.ha.dummy_overseer_agent.DummyOverseerAgent", NVFlareRole.CLIENT, ["sp_end_point"]),
            ("nvflare.ha.dummy_overseer_agent.DummyOverseerAgent", NVFlareRole.ADMIN, ["sp_end_point"]),
        ],
    )
    def test_get_required_args_for_overseer_agent(self, overseer_agent_class, role, result):
        assert get_required_args_for_overseer_agent(overseer_agent_class, role) == result


@pytest.mark.parametrize("security", ["mtls", "tls"])
def test_grpc_preflight_passes_kit_policy_and_cert_name_to_channel(tmp_path, security):
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "fed_admin.json").write_text(json.dumps({"admin": {"connection_security": security}}))
    local = tmp_path / "local"
    local.mkdir()
    options = [["grpc.ssl_target_name_override", "configured.example"], ["grpc.default_authority", "old.example"]]
    (local / "comm_config.json").write_text(json.dumps({"tls_verify_hostname": False, "grpc": {"options": options}}))
    cert_name = "server.internal"
    peer_cert = b"verified listener leaf"

    with (
        patch.object(grpc_utils, "probe_grpc_listener", return_value=(peer_cert, cert_name)) as mtls_probe,
        patch.object(grpc_utils, "probe_grpc_tls_name", return_value=cert_name) as tls_probe,
        patch.object(utils, "get_grpc_client_credentials") as credentials,
        patch.object(utils.grpc, "composite_channel_credentials") as composite,
        patch.object(utils.grpc, "secure_channel") as channel,
        patch.object(utils.grpc, "channel_ready_future") as ready,
    ):
        assert utils.check_grpc_server_running(str(startup), "listener.example.com", 8002)

    probe = mtls_probe if security == "mtls" else tls_probe
    other_probe = tls_probe if security == "mtls" else mtls_probe
    probe.assert_called_once()
    other_probe.assert_not_called()
    params = probe.call_args.args[0]
    assert probe.call_args.args[1] == options
    assert params["tls_verify_hostname"] is False
    assert (params["host"], params["port"]) == ("listener.example.com", 8002)
    credentials.assert_called_once_with(params, peer_cert=peer_cert if security == "mtls" else None)
    channel.assert_called_once_with(
        target="listener.example.com:8002",
        credentials=composite.return_value,
        options=[("grpc.ssl_target_name_override", cert_name)],
    )
    ready.assert_called_once_with(channel.return_value)
    channel.return_value.close.assert_called_once()


def test_grpc_preflight_rejects_certificate_probe_failure(tmp_path):
    startup = tmp_path / "startup"
    startup.mkdir()
    with (
        patch.object(utils, "prepare_grpc_client_tls", side_effect=SSLCertVerificationError("certificate rejected")),
        patch.object(utils.grpc, "secure_channel") as channel,
    ):
        assert not utils.check_grpc_server_running(str(startup), "listener.example.com", 8002)

    channel.assert_not_called()


def test_clear_grpc_preflight_uses_kit_channel_options(tmp_path):
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "fed_admin.json").write_text(json.dumps({"admin": {"connection_security": "clear"}}))
    local = tmp_path / "local"
    local.mkdir()
    options = [["grpc.default_authority", "proxy.example"]]
    (local / "comm_config.json").write_text(json.dumps({"grpc": {"options": options}}))

    with (
        patch.object(utils.grpc, "insecure_channel") as channel,
        patch.object(utils.grpc, "channel_ready_future") as ready,
        patch.object(utils, "prepare_grpc_client_tls") as probe,
    ):
        assert utils.check_grpc_server_running(str(startup), "listener.example.com", 8002)

    probe.assert_not_called()
    channel.assert_called_once_with(target="listener.example.com:8002", options=options)
    ready.assert_called_once_with(channel.return_value)
    channel.return_value.close.assert_called_once()


@pytest.mark.parametrize("scheme", ["tcp", "grpc"])
def test_clear_preflight_ignores_null_credential_fields(tmp_path, scheme):
    startup = tmp_path / "startup"
    startup.mkdir()
    config = {
        "connection_security": "clear",
        "ssl_root_cert": None,
        "ssl_cert": None,
        "ssl_private_key": None,
    }
    (startup / "fed_client.json").write_text(json.dumps({"client": config}))

    with (
        patch.object(utils, "enhance_credential_info") as credentials,
        patch.object(utils.socket, "create_connection") as socket_connect,
        patch.object(utils.grpc, "insecure_channel") as channel,
        patch.object(utils.grpc, "channel_ready_future"),
    ):
        if scheme == "tcp":
            assert utils.check_socket_server_running(str(startup), "server.test", 8002, scheme=scheme)
            socket_connect.assert_called_once_with(("server.test", 8002), timeout=10)
        else:
            assert utils.check_grpc_server_running(str(startup), "server.test", 8002)
            channel.assert_called_once_with(target="server.test:8002", options=None)
    credentials.assert_not_called()


@pytest.mark.parametrize("security", ["tls", "mtls"])
def test_secure_preflight_defaults_null_credential_fields(tmp_path, security):
    startup = tmp_path / "startup"
    startup.mkdir()
    config = {"connection_security": security, "ca_cert": None, "client_cert": None, "client_key": None}
    (startup / "fed_admin.json").write_text(json.dumps({"admin": config}))
    params = utils._client_probe_params(str(startup))
    assert params["ca_cert"] == str(startup / "rootCA.pem")
    if security == "tls":
        assert "client_cert" not in params
        assert "client_key" not in params
    else:
        assert params["client_cert"] == str(startup / "client.crt")
        assert params["client_key"] == str(startup / "client.key")
