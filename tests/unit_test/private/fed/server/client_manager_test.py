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

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.x509.oid import ExtendedKeyUsageOID

from nvflare.apis.client import Client, ClientPropKey
from nvflare.apis.fl_constant import ConnectionSecurity, FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.fuel.f3.cellnet.defs import IdentityChallengeKey, MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.sec.admin_cert import ENROLLED_ORG, ENROLLED_ROLE, ENROLLMENT_CA_NAME
from nvflare.lighter.utils import Identity, generate_cert, generate_keys
from nvflare.private.defs import (
    CellMessageHeaderKeys,
    ClientRegSession,
    ClientType,
    InternalFLContextKey,
    new_cell_message,
)
from nvflare.private.fed.server.client_manager import ClientManager
from nvflare.private.fed.server.study_cmds import StudyCommandModule


def _make_request(client_name: str) -> MagicMock:
    shareable = Shareable()
    shareable[IdentityChallengeKey.CERT] = b"fake-cert"
    shareable[IdentityChallengeKey.SIGNATURE] = b"fake-signature"

    request = MagicMock()
    request.payload = shareable
    headers = {
        CellMessageHeaderKeys.CLIENT_NAME: client_name,
        MessageHeaderKey.ORIGIN: f"{client_name}@site",
    }
    request.get_header.side_effect = lambda key: headers.get(key)
    return request


def _make_fl_ctx(secure_mode: bool, client_name: str) -> MagicMock:
    reg = ClientRegSession(client_name)
    fl_ctx = MagicMock()

    def _get_prop(key, default=None):
        if key == FLContextKey.SECURE_MODE:
            return secure_mode
        if key == InternalFLContextKey.CLIENT_REG_SESSION:
            return reg
        return default

    fl_ctx.get_prop.side_effect = _get_prop
    return fl_ctx


def test_authenticated_client_stores_org_extracted_from_cert():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    request = _make_request("site-a")
    fl_ctx = _make_fl_ctx(secure_mode=True, client_name="site-a")
    verifier = MagicMock()
    cert = _make_cert("site-a", "org_a")

    with (
        patch.object(manager, "_get_id_verifier", return_value=verifier),
        patch("nvflare.private.fed.server.client_manager.load_crt_chain_bytes", return_value=[cert]),
        patch("nvflare.private.fed.server.client_manager.get_org_from_cert", return_value="org_a"),
        patch.object(manager, "_set_client_props"),
    ):
        client = manager.authenticated_client(request, fl_ctx, ClientType.REGULAR)

    assert client is not None
    assert client.get_prop(ClientPropKey.ORG) == "org_a"
    verifier.verify_common_name.assert_called_once_with(
        asserted_cn="site-a",
        asserter_cert=cert,
        signature=b"fake-signature",
        nonce=fl_ctx.get_prop(InternalFLContextKey.CLIENT_REG_SESSION).nonce,
        intermediate_certs=[],
        expected_eku=ExtendedKeyUsageOID.CLIENT_AUTH,
    )


def test_enrolled_user_certificate_cannot_register_a_site():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    name = "alice@users.noreply.github.com"
    cert = _make_cert(name, ENROLLED_ORG, role=ENROLLED_ROLE, issuer=ENROLLMENT_CA_NAME)

    with (
        patch.object(manager, "_get_id_verifier", return_value=MagicMock()),
        patch("nvflare.private.fed.server.client_manager.load_crt_chain_bytes", return_value=[cert]),
        patch.object(manager, "_set_client_props"),
    ):
        client = manager.authenticated_client(
            _make_request(name), _make_fl_ctx(secure_mode=True, client_name=name), ClientType.REGULAR
        )

    assert client is None


def test_authenticated_client_sets_empty_org_when_secure_mode_is_disabled():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    request = _make_request("site-a")
    fl_ctx = _make_fl_ctx(secure_mode=False, client_name="site-a")

    with patch.object(manager, "_set_client_props"):
        client = manager.authenticated_client(request, fl_ctx, ClientType.REGULAR)

    assert client is not None
    assert client.get_prop(ClientPropKey.ORG, "") == ""


def test_disable_client_persists_and_removes_active_client(tmp_path):
    disabled_file = tmp_path / "disabled_clients.json"
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    manager.set_disabled_clients_file(str(disabled_file))
    client = Client("site-a", "token-a")
    manager.clients[client.token] = client
    manager.name_to_clients[client.name] = client

    removed_tokens = manager.disable_client("site-a")

    assert removed_tokens == ["token-a"]
    assert "token-a" not in manager.clients
    assert "site-a" not in manager.name_to_clients
    assert manager.is_client_disabled("site-a")
    assert json.loads(disabled_file.read_text()) == {"disabled_clients": ["site-a"]}

    reloaded = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    reloaded.set_disabled_clients_file(str(disabled_file))
    assert reloaded.is_client_disabled("site-a")


def test_disabled_clients_file_load_failure_fails_closed(tmp_path):
    disabled_file = tmp_path / "disabled_clients.json"
    disabled_file.write_text("{broken-json", encoding="utf-8")
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)

    with pytest.raises(json.JSONDecodeError):
        manager.set_disabled_clients_file(str(disabled_file))


def test_disabled_clients_file_rejects_bare_list_schema(tmp_path):
    disabled_file = tmp_path / "disabled_clients.json"
    disabled_file.write_text(json.dumps(["site-a"]), encoding="utf-8")
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)

    with pytest.raises(ValueError, match="JSON object"):
        manager.set_disabled_clients_file(str(disabled_file))


def test_disable_client_restores_active_client_when_persist_fails():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    client = Client("site-a", "token-a")
    manager.clients[client.token] = client
    manager.name_to_clients[client.name] = client
    manager._save_disabled_clients = MagicMock(side_effect=OSError("disk full"))

    with pytest.raises(OSError):
        manager.disable_client("site-a")

    assert not manager.is_client_disabled("site-a")
    assert manager.clients["token-a"] is client
    assert manager.name_to_clients["site-a"] is client


def test_disable_enable_persist_while_holding_client_manager_lock():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    lock_states = []

    def fake_save(_snapshot):
        lock_states.append(manager.lock.locked())

    manager._save_disabled_clients = fake_save

    manager.disable_client("site-a")
    manager.enable_client("site-a")

    assert lock_states == [True, True]


def test_save_disabled_clients_removes_tmp_on_replace_failure(tmp_path):
    disabled_file = tmp_path / "disabled_clients.json"
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    manager.set_disabled_clients_file(str(disabled_file))

    with patch("nvflare.private.fed.server.client_manager.os.replace", side_effect=OSError("replace failed")):
        with pytest.raises(OSError):
            manager._save_disabled_clients({"site-a"})

    assert list(tmp_path.glob("disabled_clients.json.*.tmp")) == []


def test_remove_client_unknown_token_returns_none():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)

    assert manager.remove_client("unknown-token") is None


def test_enable_client_persists_and_allows_client(tmp_path):
    disabled_file = tmp_path / "disabled_clients.json"
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    manager.set_disabled_clients_file(str(disabled_file))
    manager.disable_client("site-a")

    assert manager.enable_client("site-a") is True

    assert not manager.is_client_disabled("site-a")
    assert json.loads(disabled_file.read_text()) == {"disabled_clients": []}


def test_disabled_clients_file_can_be_bare_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    manager.set_disabled_clients_file("disabled_clients.json")

    manager.disable_client("site-a")

    assert json.loads((tmp_path / "disabled_clients.json").read_text()) == {"disabled_clients": ["site-a"]}


def test_disabled_client_save_runs_under_manager_lock():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    calls = []

    def assert_unlocked_save(_disabled_clients):
        acquired = manager.lock.acquire(blocking=False)
        if acquired:
            manager.lock.release()
        calls.append(acquired)

    manager._save_disabled_clients = assert_unlocked_save

    manager.disable_client("site-a")
    manager.enable_client("site-a")

    assert calls == [False, False]


def test_disabled_client_registration_is_rejected():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    manager.disable_client("site-a")
    request = _make_request("site-a")
    fl_ctx = _make_fl_ctx(secure_mode=False, client_name="site-a")

    client = manager.authenticated_client(request, fl_ctx, ClientType.REGULAR)

    assert client is None
    fl_ctx.set_prop.assert_called_with(FLContextKey.UNAUTHENTICATED, "Client 'site-a' is disabled", sticky=False)


def test_disabled_client_heartbeat_does_not_reactivate():
    manager = ClientManager(project_name="project", min_num_clients=1, max_num_clients=10)
    manager.disable_client("site-a")
    fl_ctx = MagicMock()

    reactivated = manager.heartbeat("token-a", "site-a", "site-a@server", fl_ctx)

    assert reactivated is False
    assert "token-a" not in manager.clients
    fl_ctx.set_prop.assert_called_with(FLContextKey.UNAUTHENTICATED, "Client 'site-a' is disabled", sticky=False)


def test_set_client_props_sets_site_config():
    site_config = {"format_version": 1, "labels": {"region": "us-east"}}
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.CLIENT_SITE_CONFIG, site_config, private=True, sticky=False)

    client = Client(name="site-1", token="token")
    ClientManager._set_client_props(client, "server.site-1", fl_ctx)

    assert client.get_site_config() == site_config


MTLS_PARAMS = {DriverParams.SCHEME.value: "grpcs"}


def _make_cert(common_name: str, org: str, role: str = None, issuer: str = "root"):
    pri_key, pub_key = generate_keys()
    return generate_cert(Identity(common_name, org=org, role=role), Identity(issuer), pri_key, pub_key)


def _make_peer_cert(common_name: str, org: str) -> bytes:
    return _make_cert(common_name, org).public_bytes(serialization.Encoding.DER)


def _make_heartbeat_request(peer_name: str, peer_cert: bytes = None, conn_params: dict = None):
    """A heartbeat as the server cell receives it: the endpoint and connection it arrived on."""
    connection = MagicMock()
    connection.connector.params = MTLS_PARAMS if conn_params is None else conn_params
    connection.get_conn_properties.return_value = {DriverParams.PEER_CERT.value: peer_cert} if peer_cert else {}
    request = new_cell_message({})
    request.set_prop(MessagePropKey.ENDPOINT, Endpoint(peer_name))
    request.set_prop(MessagePropKey.CONNECTION, connection)
    return request


def _register_in_full(manager: ClientManager, client_name: str, org: str) -> Client:
    with (
        patch.object(manager, "_get_id_verifier", return_value=MagicMock()),
        patch(
            "nvflare.private.fed.server.client_manager.load_crt_chain_bytes",
            return_value=[_make_cert(client_name, org)],
        ),
        patch("nvflare.private.fed.server.client_manager.get_org_from_cert", return_value=org),
        patch.object(manager, "_set_client_props"),
    ):
        client = manager.authenticated_client(
            _make_request(client_name), _make_fl_ctx(secure_mode=True, client_name=client_name), ClientType.REGULAR
        )
    manager.clients[client.token] = client
    manager.name_to_clients[client.name] = client
    return client


def test_heartbeat_after_server_restart_restores_org_from_direct_mtls_peer():
    client = _register_in_full(ClientManager(project_name="project"), "site-a", "org_a")
    restarted = ClientManager(project_name="project")
    request = _make_heartbeat_request("site-a", _make_peer_cert("site-a", "org_a"))

    reactivated = restarted.heartbeat(client.token, "site-a", "site-a", FLContext(), request=request)

    assert reactivated is True
    assert restarted.get_client_from_name("site-a").get_prop(ClientPropKey.ORG) == "org_a"
    engine = SimpleNamespace(client_manager=restarted)
    assert StudyCommandModule._validate_sites_for_org(engine, ["site-a"], "org_a") == []


@pytest.mark.parametrize(
    "client_fqcn, request_factory",
    [
        # The transport peer is the relay, so its certificate says nothing about the client.
        (
            "relay-1.site-a",
            lambda: _make_heartbeat_request("relay-1", _make_peer_cert("relay-1", "org_relay")),
        ),
        # Each relay guard alone, with a peer certificate that would otherwise pass the CN check.
        ("relay-1.site-a", lambda: _make_heartbeat_request("site-a", _make_peer_cert("site-a", "org_a"))),
        ("site-a", lambda: _make_heartbeat_request("relay-1", _make_peer_cert("site-a", "org_a"))),
        ("site-a", lambda: _make_heartbeat_request("site-a", _make_peer_cert("site-b", "org_b"))),
        (
            "site-a",
            lambda: _make_heartbeat_request(
                "site-a",
                conn_params={**MTLS_PARAMS, DriverParams.CONNECTION_SECURITY.value: ConnectionSecurity.TLS},
            ),
        ),
        (
            "site-a",
            lambda: _make_heartbeat_request(
                "site-a", _make_peer_cert("site-a", "org_a"), conn_params={DriverParams.SCHEME.value: "grpc"}
            ),
        ),
        ("site-a", lambda: None),
    ],
    ids=[
        "relayed",
        "origin-not-the-client",
        "endpoint-not-the-client",
        "peer-cn-mismatch",
        "tls-without-client-cert",
        "insecure",
        "no-request",
    ],
)
def test_heartbeat_reactivation_takes_org_only_from_the_clients_own_mtls_cert(client_fqcn, request_factory):
    manager = ClientManager(project_name="project")

    reactivated = manager.heartbeat("token-a", "site-a", client_fqcn, FLContext(), request=request_factory())

    assert reactivated is True
    assert manager.get_client_from_name("site-a").get_prop(ClientPropKey.ORG) is None


def test_heartbeat_reactivation_without_org_warns_in_secure_mode(caplog):
    manager = ClientManager(project_name="project")
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.SECURE_MODE, True, private=True, sticky=False)

    with caplog.at_level(logging.WARNING):
        manager.heartbeat("token-a", "site-a", "relay-1.site-a", fl_ctx, request=_make_heartbeat_request("relay-1"))

    assert "site-a" in caplog.text and "organization" in caplog.text
