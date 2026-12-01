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
from unittest.mock import Mock, patch

import pytest

from nvflare.apis.fl_constant import ConnectionSecurity
from nvflare.fuel.f3.cellnet.defs import CellChannel
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.message import Message
from nvflare.fuel.hci.client.api import AdminAPI, ResultKey, _LoginReplyProcessor, _ServerReplyJsonProcessor
from nvflare.fuel.hci.client.api_spec import AdminConfigKey, CommandContext
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.proto import InternalCommands, ProtoKey, ReplyKeyword
from nvflare.tool import cli_output


@pytest.mark.parametrize("output_format", ["txt", "json", "jsonl"])
def test_admin_api_passes_server_identity_without_logging_registration_token(capsys, monkeypatch, output_format):
    monkeypatch.setattr(cli_output, "_output_format", output_format)
    cell_kwargs = {}
    authenticator_kwargs = {}

    class _FakeCell:
        def __init__(self, **kwargs):
            cell_kwargs.update(kwargs)
            self.core_cell = Mock()

        def register_request_cb(self, **kwargs):
            pass

        def get_fqcn(self):
            return "admin@nvidia.com"

        def start(self):
            pass

    class _FakeTokenVerifier:
        pass

    class _FakeAuthenticator:
        def __init__(self, **kwargs):
            authenticator_kwargs.update(kwargs)

        def authenticate(self, shared_fl_ctx, abort_signal):
            return "registration-secret", "registration-signature", "ssid", _FakeTokenVerifier()

    admin_config = {
        AdminConfigKey.CONNECTION_SECURITY: ConnectionSecurity.MTLS,
        AdminConfigKey.PROJECT_NAME: "project",
        AdminConfigKey.SERVER_IDENTITY: "gcp-server",
        AdminConfigKey.CONNECTION_SCHEME: "tcp",
        AdminConfigKey.CA_CERT: "rootCA.pem",
        AdminConfigKey.CLIENT_CERT: "client.crt",
        AdminConfigKey.CLIENT_KEY: "client.key",
        AdminConfigKey.HOST: "35.192.226.99",
        AdminConfigKey.PORT: 8003,
    }
    api = AdminAPI(user_name="admin@nvidia.com", admin_config=admin_config, cmd_modules=[], debug=True)

    with (
        patch("nvflare.fuel.hci.client.api.Authenticator", _FakeAuthenticator),
        patch("nvflare.fuel.hci.client.api.AuxRunner", Mock()),
        patch("nvflare.fuel.hci.client.api.Cell", _FakeCell),
        patch("nvflare.fuel.hci.client.api.NetAgent", Mock()),
        patch("nvflare.fuel.hci.client.api.ObjectStreamer", Mock()),
        patch("nvflare.fuel.hci.client.api.TokenVerifier", _FakeTokenVerifier),
        patch("nvflare.fuel.hci.client.api.set_add_auth_headers_filters") as add_filters,
    ):
        api.connect()

    assert cell_kwargs["auth_identity_map"] == {FQCN.ROOT_SERVER: "gcp-server"}
    assert authenticator_kwargs["expected_sp_identity"] == "gcp-server"
    add_filters.assert_called_once_with(
        api.cell, api.user_name, "registration-secret", "registration-signature", "ssid"
    )
    captured = capsys.readouterr()
    diagnostic = captured.out + captured.err
    assert "Successfully authenticated to gcp-server" in diagnostic
    assert "registration-secret" not in diagnostic
    assert "registration-signature" not in diagnostic


@pytest.mark.parametrize("output_format", ["txt", "json", "jsonl"])
@pytest.mark.parametrize("debug", [False, True])
def test_login_reply_redacts_diagnostics_without_changing_session_token(capsys, monkeypatch, output_format, debug):
    monkeypatch.setattr(cli_output, "_output_format", output_format)
    api = AdminAPI(
        user_name="admin@nvidia.com",
        admin_config={
            AdminConfigKey.CA_CERT: "rootCA.pem",
            AdminConfigKey.CLIENT_CERT: "client.crt",
            AdminConfigKey.CLIENT_KEY: "client.key",
        },
        cmd_modules=[],
        debug=debug,
    )
    ctx = CommandContext()
    ctx.set_api(api)
    ctx.set_reply_processor(_LoginReplyProcessor())
    response = {
        ProtoKey.DATA: [
            {ProtoKey.TYPE: ProtoKey.STRING, ProtoKey.DATA: "OK"},
            {ProtoKey.TYPE: ProtoKey.TOKEN, ProtoKey.DATA: "signed-session-secret"},
        ],
        ProtoKey.META: {
            "registration_token": "registration-secret",
            "diagnostic": "-----BEGIN PRIVATE KEY-----\nprivate-key-secret\n-----END PRIVATE KEY-----",
        },
    }

    with (
        patch("nvflare.fuel.hci.client.api.sanitize_cli_output", wraps=cli_output.sanitize_cli_output) as sanitize,
        patch.object(api, "debug", wraps=api.debug) as debug_output,
    ):
        _ServerReplyJsonProcessor(ctx).process_server_reply(response)

    if debug:
        sanitize.assert_called_once_with(response)
        debug_output.assert_called_once()
    else:
        sanitize.assert_not_called()
        debug_output.assert_not_called()

    assert api.token == "signed-session-secret"
    assert api.login_result == "OK"
    assert ctx.get_command_result() is response
    assert response[ProtoKey.DATA][1][ProtoKey.DATA] == "signed-session-secret"
    assert response[ProtoKey.META]["registration_token"] == "registration-secret"
    captured = capsys.readouterr()
    diagnostic = captured.out + captured.err
    for secret in ("signed-session-secret", "registration-secret", "private-key-secret", "BEGIN PRIVATE KEY"):
        assert secret not in diagnostic
    if debug:
        assert "Server Reply:" in diagnostic
        assert "OK" in diagnostic
        assert "<redacted>" in diagnostic
    else:
        assert diagnostic == ""


@pytest.mark.parametrize("status", [APIStatus.SUCCESS, APIStatus.ERROR_AUTHENTICATION])
def test_login_logs_status_without_dumping_result(capsys, monkeypatch, status):
    api = AdminAPI(
        user_name="admin@nvidia.com",
        admin_config={
            AdminConfigKey.CA_CERT: "rootCA.pem",
            AdminConfigKey.CLIENT_CERT: "client.crt",
            AdminConfigKey.CLIENT_KEY: "client.key",
        },
        cmd_modules=[],
        debug=True,
    )
    result = {
        ResultKey.STATUS: status,
        ResultKey.DETAILS: [{ProtoKey.TYPE: ProtoKey.TOKEN, ProtoKey.DATA: "signed-session-secret"}],
    }
    monkeypatch.setattr(api, "_try_login", lambda: result)

    assert api.login() is result

    captured = capsys.readouterr()
    diagnostic = captured.out + captured.err
    assert f"login status: {status}" in diagnostic
    assert "signed-session-secret" not in diagnostic


@pytest.fixture
def session_status_api():
    api = AdminAPI(
        user_name="admin@nvidia.com",
        admin_config={
            AdminConfigKey.CA_CERT: "rootCA.pem",
            AdminConfigKey.CLIENT_CERT: "client.crt",
            AdminConfigKey.CLIENT_KEY: "client.key",
        },
        cmd_modules=[],
    )
    api.cell = Mock()
    api.token = "signed-session-token"
    api.server_sess_active = True
    return api


def test_session_status_uses_current_cell_without_recovery(session_status_api, monkeypatch):
    api = session_status_api
    status = {
        "state": "active",
        "certificate_expires_at": 200,
        "idle_expires_at": 230,
        "expires_at": 200,
    }
    unexpected = Mock(side_effect=AssertionError("session status must not execute a normal command"))
    for name in ("_recover_cell_session", "ensure_client_cert_valid", "fire_event"):
        monkeypatch.setattr(api, name, unexpected)
    api.cell.send_request.return_value = Message(
        payload=json.dumps(
            {
                ProtoKey.DATA: [
                    {ProtoKey.TYPE: ProtoKey.DICT, ProtoKey.DATA: {**status, "session_token": "unapproved-field"}}
                ]
            }
        )
    )

    assert api.get_session_status() == status
    request = api.cell.send_request.call_args.kwargs
    assert request["channel"] == CellChannel.HCI
    assert request["target"] == FQCN.ROOT_SERVER
    assert json.loads(request["request"].payload)[ProtoKey.DATA] == [
        {ProtoKey.TYPE: ProtoKey.COMMAND, ProtoKey.DATA: InternalCommands.SESSION_STATUS},
        {ProtoKey.TYPE: ProtoKey.TOKEN, ProtoKey.DATA: api.token},
    ]
    unexpected.assert_not_called()


@pytest.mark.parametrize(
    "reply_data,expected_state,expected_reason",
    [
        ('Unknown command "_session_status"', "unavailable", "unsupported_server"),
        (ReplyKeyword.SESSION_INACTIVE, "inactive", None),
        ("unexpected private server reply", "unavailable", "invalid_reply"),
        (None, "unavailable", "server_unreachable"),
    ],
)
def test_session_status_handles_older_server_or_unavailable_response(
    session_status_api, reply_data, expected_state, expected_reason
):
    api = session_status_api
    api.cell.send_request.return_value = Message(
        payload=(
            json.dumps({ProtoKey.DATA: [{ProtoKey.TYPE: ProtoKey.ERROR, ProtoKey.DATA: reply_data}]})
            if reply_data
            else None
        )
    )

    status = api.get_session_status()

    assert status["state"] == expected_state
    assert status.get("reason") == expected_reason
    assert status["expires_at"] is None


@pytest.mark.parametrize("deadline", [True, -1, float("nan"), float("inf"), 253402300800, 200, "120"])
def test_session_status_rejects_unusable_deadlines(session_status_api, deadline):
    api = session_status_api
    api.cell.send_request.return_value = Message(
        payload=json.dumps(
            {
                ProtoKey.DATA: [
                    {
                        ProtoKey.TYPE: ProtoKey.DICT,
                        ProtoKey.DATA: {
                            "state": "active",
                            "certificate_expires_at": 120,
                            "idle_expires_at": 200,
                            "expires_at": deadline,
                        },
                    }
                ]
            }
        )
    )

    status = api.get_session_status()

    assert status["state"] == "unavailable"
    assert status["reason"] == "invalid_reply"
    assert status["expires_at"] is None


@pytest.mark.parametrize("expired", [False, True])
def test_session_status_does_not_send_without_session(session_status_api, expired):
    api = session_status_api
    api.token = None
    if expired:
        api.session_expired_reason = "internal server detail"

    assert api.get_session_status() == {
        "state": "expired" if expired else "inactive",
        "certificate_expires_at": None,
        "idle_expires_at": None,
        "expires_at": None,
    }
    api.cell.send_request.assert_not_called()
