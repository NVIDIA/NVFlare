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
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.fl_context import FLContext
from nvflare.fuel.f3.cellnet.core_cell import CoreCell
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey, ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FqcnInfo
from nvflare.fuel.f3.drivers.connector_info import Mode
from nvflare.fuel.f3.endpoint import Endpoint, EndpointState
from nvflare.fuel.f3.message import Message
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, sign_content
from nvflare.private.defs import CellMessageHeaderKeys
from nvflare.private.fed.app.relay.relay import _RelayAuth, _validate_auth_headers
from nvflare.private.fed.authenticator import Authenticator
from nvflare.private.fed.utils.identity_utils import TokenVerifier, encode_auth_token


def _relay_core_cell(fqcn="relay-1"):
    core_cell = CoreCell.__new__(CoreCell)
    core_cell.my_info = FqcnInfo(fqcn)
    return core_cell


def _server_transit_message(incoming_endpoint):
    message = Message(
        headers={
            MessageHeaderKey.ORIGIN: "site-1.job",
            MessageHeaderKey.SERVER_TRANSIT_REQUIRED: True,
            MessageHeaderKey.ROUTE: [("site-1", 0.0), ("server", 1.0)],
        }
    )
    message.set_prop(MessagePropKey.ENDPOINT, Endpoint(incoming_endpoint))
    return message


@pytest.mark.parametrize(("relay_fqcn", "upstream_fqcn"), [("relay-1", "server"), ("relay-1.relay-2", "relay-1")])
def test_relay_accepts_sanitized_server_transit_from_configured_upstream(relay_fqcn, upstream_fqcn):
    core_cell = _relay_core_cell(relay_fqcn)
    message = _server_transit_message(upstream_fqcn)

    with patch("nvflare.private.fed.app.relay.relay.validate_auth_headers") as validate:
        result = _validate_auth_headers(
            message,
            token_verifier=MagicMock(),
            logger=MagicMock(),
            local_cell_fqcn=relay_fqcn,
            core_cell=core_cell,
        )

    assert result is None
    validate.assert_not_called()


def test_relay_does_not_trust_forged_server_route_from_child():
    core_cell = _relay_core_cell()
    message = _server_transit_message("relay-1.site-1")
    expected = Message(payload="rejected")

    with patch("nvflare.private.fed.app.relay.relay.validate_auth_headers", return_value=expected) as validate:
        result = _validate_auth_headers(
            message,
            token_verifier=MagicMock(),
            logger=MagicMock(),
            local_cell_fqcn="relay-1",
            core_cell=core_cell,
        )

    assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
    validate.assert_not_called()


@pytest.fixture
def relay_auth():
    key, public_key = generate_keys()
    cert = generate_cert(Identity("server", "org"), Identity("server", "org"), key, public_key)
    verifier = TokenVerifier(cert)
    signature = sign_content(encode_auth_token("relay-1", "token"), key)
    authenticator = MagicMock(client_name="relay-1")
    authenticator.challenge_server.return_value = ("nonce", verifier)
    return _RelayAuth(
        authenticator,
        FLContext(),
        ("token", signature, "ssid", verifier),
        threading.Event(),
        logging.getLogger(__name__),
    )


def _signed_message(auth_result, name="relay-1"):
    return Message(
        headers={
            MessageHeaderKey.ORIGIN: name,
            CellMessageHeaderKeys.CLIENT_NAME: name,
            CellMessageHeaderKeys.TOKEN: auth_result[0],
            CellMessageHeaderKeys.TOKEN_SIGNATURE: auth_result[1],
        }
    )


def test_relay_new_server_key_recovery_and_repeated_replacement(relay_auth):
    for _ in range(2):
        old = relay_auth.auth_result
        key, public_key = generate_keys()
        cert = generate_cert(Identity("server", "org"), Identity("server", "org"), key, public_key)
        signature = sign_content(encode_auth_token("relay-1", "new-token"), key)
        new = ("new-token", signature, "new-ssid", TokenVerifier(cert))
        message = _signed_message(new)
        assert relay_auth.validate(message).get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
        relay_auth.authenticator.challenge_server.return_value = ("nonce", new[3])
        relay_auth.authenticator.authenticate.return_value = new
        relay_auth.refresh()
        assert relay_auth.auth_result is new
        assert relay_auth.validate(message) is None
        assert (
            relay_auth.validate(_signed_message(old)).get_header(MessageHeaderKey.RETURN_CODE)
            == ReturnCode.UNAUTHENTICATED
        )
        outgoing = Message()
        relay_auth.add_request_headers(outgoing)
        assert outgoing.get_header(CellMessageHeaderKeys.TOKEN_SIGNATURE) == new[1]
        assert outgoing.get_header(CellMessageHeaderKeys.SSID) == new[2]
        outgoing.set_header(MessageHeaderKey.ORIGIN, "server")
        relay_auth.add_reply_headers(outgoing)
        assert outgoing.get_header(CellMessageHeaderKeys.TOKEN_SIGNATURE) == new[1]


def test_relay_same_key_and_invalid_tokens_do_not_replace_session(relay_auth):
    old = relay_auth.auth_result
    for _ in range(3):
        assert relay_auth.validate(_signed_message(("forged", "bad-signature"))) is not None
    relay_auth.refresh()
    relay_auth.refresh()
    relay_auth.authenticator.challenge_server.assert_called_once()
    relay_auth.authenticator.authenticate.assert_not_called()
    assert relay_auth.auth_result is old
    assert relay_auth.validate(_signed_message(old)) is None


@pytest.mark.parametrize(
    "failure", ["untrusted-challenge", "unreachable", "registration-timeout", "cancel-challenge", "cancel-registration"]
)
def test_relay_failed_or_cancelled_recovery_preserves_authenticated_state(relay_auth, failure):
    old = relay_auth.auth_result
    verifier = MagicMock()
    verifier.verify.return_value = False
    relay_auth.authenticator.challenge_server.return_value = ("nonce", verifier)
    if failure == "untrusted-challenge":
        relay_auth.authenticator.challenge_server.side_effect = ValueError("untrusted challenge")
    elif failure == "unreachable":
        relay_auth.authenticator.challenge_server.return_value = (None, None)
    elif failure == "registration-timeout":
        relay_auth.authenticator.authenticate.side_effect = TimeoutError()
    elif failure == "cancel-challenge":

        def cancel():
            relay_auth.stop_event.set()
            return "nonce", verifier

        relay_auth.authenticator.challenge_server.side_effect = cancel
    else:

        def cancel(*args):
            relay_auth.stop_event.set()
            return ("new-token", "new-signature", "new-ssid", verifier)

        relay_auth.authenticator.authenticate.side_effect = cancel
    relay_auth.refresh_needed.set()
    relay_auth.refresh()
    relay_auth.refresh()
    relay_auth.authenticator.challenge_server.assert_called_once()
    assert relay_auth.auth_result is old
    assert relay_auth.validate(_signed_message(old)) is None
    assert relay_auth.validate(_signed_message(("forged", "bad-signature"))) is not None


def test_relay_no_recovery_without_rejection_or_after_stop(relay_auth):
    relay_auth.refresh()
    assert relay_auth.validate(_signed_message(relay_auth.auth_result)) is None
    relay_auth.refresh()
    relay_auth.stop_event.set()
    relay_auth.refresh_needed.set()
    relay_auth.refresh()
    relay_auth.authenticator.challenge_server.assert_not_called()


def test_relay_registration_recovery_is_bounded_and_retries_after_later_rejection(relay_auth, monkeypatch):
    old = relay_auth.auth_result
    auth = Authenticator(MagicMock(), "project", "relay-1", "relay", "server", True, None, None, None, 5, 2)
    relay_auth = _RelayAuth(auth, FLContext(), old, threading.Event(), logging.getLogger(__name__))
    verifier = MagicMock()
    verifier.verify.return_value = False
    # First detect a changed key, then the server disappears during registration.
    auth.challenge_server = MagicMock(side_effect=[("nonce", verifier), (None, None)])
    clock = iter([0, 6])
    monkeypatch.setattr("nvflare.private.fed.authenticator.time", SimpleNamespace(time=lambda: next(clock)))
    assert relay_auth.validate(_signed_message(("forged", "bad-signature"))) is not None
    relay_auth.refresh()
    assert relay_auth.auth_result is old
    assert auth.challenge_server.call_count == 2
    auth.challenge_server.side_effect = None
    auth.challenge_server.return_value = ("nonce", old[3])
    assert relay_auth.validate(_signed_message(("forged", "bad-signature"))) is not None
    relay_auth.refresh()
    assert auth.challenge_server.call_count == 3
    assert relay_auth.auth_result is old


def test_relay_reauthenticates_on_same_key_server_reconnect(relay_auth):
    old = relay_auth.auth_result
    replacement = ("replacement-token", "replacement-signature", "ssid", old[3])
    relay_auth.authenticator.authenticate.return_value = replacement
    endpoint = Endpoint("server")
    endpoint.state = EndpointState.READY
    relay_auth.state_change(endpoint)
    relay_auth.authenticator.authenticate.assert_not_called()
    relay_auth.refresh()
    relay_auth.authenticator.authenticate.assert_called_once()
    assert relay_auth.auth_result is replacement
    relay_auth.refresh()
    relay_auth.authenticator.authenticate.assert_called_once()


def test_relay_does_not_accept_tls_listener_as_sanitized_upstream():
    message = _server_transit_message("server")
    message.set_prop(
        MessagePropKey.CONNECTION,
        SimpleNamespace(connector=SimpleNamespace(mode=Mode.PASSIVE, params={"connection_security": "tls"})),
    )
    result = _validate_auth_headers(message, MagicMock(), MagicMock(), "relay-1", _relay_core_cell())
    assert result.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED


def test_relay_retries_failed_registration_after_reconnect(relay_auth):
    endpoint = Endpoint("server")
    endpoint.state = EndpointState.READY
    relay_auth.state_change(endpoint)
    relay_auth.authenticator.authenticate.side_effect = [RuntimeError("server not ready"), relay_auth.auth_result]
    relay_auth.refresh()
    assert relay_auth.registration_needed.is_set()
    relay_auth.refresh()
    assert relay_auth.authenticator.authenticate.call_count == 2
    assert not relay_auth.registration_needed.is_set()


def test_relay_retries_reconnect_when_server_challenge_is_temporarily_unavailable(relay_auth):
    endpoint = Endpoint("server")
    endpoint.state = EndpointState.READY
    relay_auth.state_change(endpoint)
    relay_auth.authenticator.challenge_server.side_effect = [(None, None), ("nonce", relay_auth.auth_result[3])]
    relay_auth.authenticator.authenticate.return_value = relay_auth.auth_result
    relay_auth.refresh()
    assert relay_auth.registration_needed.is_set()
    assert relay_auth.refresh_needed.is_set()
    relay_auth.authenticator.authenticate.assert_not_called()
    relay_auth.refresh()
    relay_auth.authenticator.authenticate.assert_called_once()
    assert not relay_auth.registration_needed.is_set()
    assert not relay_auth.refresh_needed.is_set()


def test_secure_relay_startup_connects_reconnect_monitor_and_auth_filters(tmp_path, monkeypatch, relay_auth):
    import nvflare.private.fed.app.relay.relay as relay_module

    startup = tmp_path / "startup"
    startup.mkdir()
    (tmp_path / "local").mkdir()
    (startup / "relay.json").write_text(
        json.dumps(
            {
                "project_name": "test-project",
                "server_identity": "server",
                "identity": "relay-2",
                "connect_to": {"fqcn": "relay-1", "address": "localhost:8002", "scheme": "stcp"},
            }
        )
    )
    cell = MagicMock()

    # Stop at the mocked transport boundary: no listener, worker or polling
    # loop is started. Reconnect behavior below uses the installed real monitor.
    def stopped_monitor(stop_event, workspace):
        stop_event.set()
        return MagicMock()

    monkeypatch.setattr(relay_module, "CellnetMonitor", stopped_monitor)
    monkeypatch.setattr(relay_module, "configure_logging", lambda workspace: None)
    monkeypatch.setattr(relay_module.ConfigService, "initialize", lambda **kwargs: None)
    (startup / "rootCA.pem").write_text("inert")
    monkeypatch.setattr(relay_module, "enhance_credential_info", lambda credentials: None)
    monkeypatch.setattr(relay_module, "Cell", lambda **kwargs: cell)
    monkeypatch.setattr(relay_module, "NetAgent", lambda *args, **kwargs: None)
    monkeypatch.setattr(relay_module, "Authenticator", lambda **kwargs: relay_auth.authenticator)
    original = relay_auth.auth_result
    replacement = ("renewed", "renewed-signature", "renewed-ssid", original[3])
    relay_auth.authenticator.authenticate.side_effect = [original, replacement]
    relay_module.main(SimpleNamespace(workspace=str(tmp_path), relay_config="relay.json", set=["secure_train=true"]))

    monitor = cell.core_cell.communicator.register_monitor.call_args.args[0]
    assert isinstance(monitor, _RelayAuth)
    assert monitor.parent_fqcn == "relay-1"
    monitor.stop_event.clear()
    parent = Endpoint("relay-1")
    parent.state = EndpointState.READY
    monitor.state_change(parent)
    monitor.refresh()
    assert monitor.auth_result is replacement
    request = Message()
    installed_filter = cell.core_cell.add_outgoing_request_filter.call_args.kwargs["cb"]
    installed_filter(request)
    assert request.get_header(CellMessageHeaderKeys.TOKEN) == "renewed"
    assert request.get_header(CellMessageHeaderKeys.TOKEN_SIGNATURE) == "renewed-signature"
    cell.stop.assert_called_once()


def test_nested_relay_renews_binding_without_parent_reconnect_or_key_change(relay_auth, monkeypatch):
    import nvflare.private.fed.app.relay.relay as relay_module
    from nvflare.private.fed.server.auth_registry import NonRegularAuthRegistry

    now = [0.0]
    monkeypatch.setattr(relay_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    registry = NonRegularAuthRegistry()  # The restarted root has no old binding.
    nested = _RelayAuth(
        relay_auth.authenticator,
        FLContext(),
        relay_auth.auth_result,
        threading.Event(),
        logging.getLogger(__name__),
        parent_fqcn="outer-relay",
    )
    replacement = ("renewed", "signature", "ssid", nested.auth_result[3])

    def authenticate(*_args):
        registry.register("relay-1", replacement[0], "outer-relay.relay-1", Endpoint("outer-relay"))
        return replacement

    nested.authenticator.authenticate.side_effect = authenticate
    nested.refresh()
    nested.authenticator.authenticate.assert_not_called()
    assert registry.resolve("relay-1", "token") is None
    # No endpoint event and the signing key still verifies the old token.
    now[0] = 60.0
    nested.refresh()
    assert nested.auth_result is replacement
    assert registry.resolve("relay-1", "renewed") == "outer-relay.relay-1"
    nested.refresh()
    nested.authenticator.authenticate.assert_called_once()
