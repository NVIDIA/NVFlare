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

import argparse
import json
import os
import sys
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest

from nvflare import cli as cli_mod
from nvflare.cli_exception import CLIException
from nvflare.fuel.common.excepts import AdminCertAcquisitionError
from nvflare.fuel.flare_api.api_spec import AuthenticationError, AuthorizationError
from nvflare.tool import auth_cli, cli_output, cli_schema
from nvflare.tool.resources import resources_cli


def test_auth_hint_for_unknown_study():
    assert cli_mod._auth_hint_from_detail("unknown study 'cancer_research'") == (
        "Verify the study name or create the study with 'nvflare study register', then try again."
    )


def test_auth_hint_for_missing_study_mapping():
    assert cli_mod._auth_hint_from_detail("user 'admin@nvidia.com' is not mapped to study 'cancer_research'") == (
        "Add this user to the study's admins list with 'nvflare study add-user', then try again."
    )


def test_auth_hint_for_invalid_study_name():
    assert cli_mod._auth_hint_from_detail("invalid study name 'bad study'") == ("Use a valid study name and try again.")


def test_auth_hint_defaults_to_credentials():
    assert cli_mod._auth_hint_from_detail("Incorrect user name or password") == "Check startup kit credentials."


def test_auth_hint_uses_cert_specific_guidance_for_cert_error():
    assert cli_mod._auth_hint_from_detail("certificate validation failed") == (
        "Check that the startup kit certificate, key, and root CA match the server trust chain."
    )


def test_auth_hint_uses_structured_auth_code():
    assert cli_mod._auth_hint_from_detail(
        "Incorrect user name or password", auth_code="AUTH_STUDY_USER_NOT_MAPPED"
    ) == ("Add this user to the study's admins list with 'nvflare study add-user', then try again.")


def test_run_uses_study_specific_auth_hint_in_json_mode(capsys):
    auth_error = AuthenticationError("unknown study 'cancer_research'")
    auth_error.auth_code = "AUTH_UNKNOWN_STUDY"

    args = MagicMock()
    args.format = "json"
    args.connect_timeout = 5.0
    args.sub_command = "job"
    args.version = False

    with patch.object(cli_mod, "parse_args", return_value=(MagicMock(), args, {})):
        with patch.object(cli_output, "_output_format", "json"):
            with patch("nvflare.tool.cli_output.set_output_format"):
                with patch("nvflare.tool.cli_output.set_connect_timeout"):
                    with patch.object(cli_mod, "handlers", {"job": lambda _args: (_ for _ in ()).throw(auth_error)}):
                        with pytest.raises(SystemExit) as exc_info:
                            cli_mod.run("nvflare")

    assert exc_info.value.code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "AUTH_FAILED"
    assert payload["hint"].startswith("Verify the study name or create the study")
    assert payload["data"]["auth_code"] == "AUTH_UNKNOWN_STUDY"


@pytest.mark.parametrize(
    "reason, code, guidance",
    [
        ("invalid_san", "AUTH_ADMIN_INVALID_SAN", "study URI SANs"),
        ("key_mismatch", "AUTH_ADMIN_KEY_MISMATCH", "same issuance"),
        ("unknown provider error", "AUTH_ADMIN_ISSUANCE_FAILED", "CA reachability"),
    ],
)
def test_cli_uses_safe_acquisition_diagnostics(monkeypatch, capsys, reason, code, guidance):
    def fail_acquisition(_args):
        raise AdminCertAcquisitionError("provider returned sensitive raw output", reason)

    monkeypatch.setattr("sys.argv", ["nvflare", "--format", "json", "system", "status"])
    monkeypatch.setitem(cli_mod.handlers, "system", fail_acquisition)
    monkeypatch.setattr(cli_output, "_output_format", "txt")
    with pytest.raises(SystemExit) as exc:
        cli_mod.run("nvflare")

    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert exc.value.code == 2
    assert payload["error_code"] == "AUTH_FAILED"
    assert payload["data"]["auth_code"] == code
    assert guidance in payload["hint"]
    assert "sensitive raw output" not in output.out + output.err


def test_auth_status_schema_does_not_inspect_a_kit(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["nvflare", "auth", "status", "--schema"])
    with patch("nvflare.tool.auth_cli.inspect_auth_status", side_effect=AssertionError("inspected a kit")):
        with pytest.raises(SystemExit) as exc:
            cli_mod.run("nvflare")

    assert exc.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "nvflare auth status"
    assert payload["mutating"] is False
    assert {"--startup-kit", "--kit-id", "--study"}.issubset({arg["name"] for arg in payload["args"]})


def test_auth_login_verifies_selected_study_and_closes_its_session(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        ["nvflare", "auth", "login", "--study", "research", "--kit-id", "research-admin", "--format", "json"],
    )
    monkeypatch.setattr(cli_output, "_output_format", "txt")
    session = MagicMock()
    session.api.user_name = "alice@example.org"
    session.api.token = "session-token-not-for-output"
    session.get_session_status.return_value = {
        "state": "active",
        "certificate_expires_at": 1893456000,
        "idle_expires_at": 1893455100,
        "expires_at": 1893455100,
    }

    with (
        patch("nvflare.tool.auth_cli.resolve_admin_user_and_dir_for_args", return_value=("generic-sso-kit", "/kit")),
        patch("nvflare.tool.auth_cli.new_cli_session", return_value=session) as connect,
    ):
        cli_mod.run("nvflare")

    connect.assert_called_once_with(
        username="generic-sso-kit", startup_kit_location="/kit", timeout=5.0, study="research", capture_output=False
    )
    session.close.assert_called_once()
    output = capsys.readouterr()
    report = json.loads(output.out)["data"]
    assert report["identity"]["username"] == "alice@example.org"
    assert report["study"] == {"selected": "research", "server_authorization": "verified"}
    assert report["session_at_login"]["certificate_expires_at"] == "2030-01-01T00:00:00Z"
    assert report["session_at_login"]["expires_at"] == "2029-12-31T23:45:00Z"
    assert report["session"]["state"] == "local_connection_closed"
    assert report["idp"]["state"] == "not_checked"
    assert "session-token-not-for-output" not in output.out + output.err


def test_auth_login_validates_study_before_connecting(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["nvflare", "auth", "login", "--study", "bad study", "--format", "json"])
    with patch("nvflare.tool.auth_cli.new_cli_session") as connect, pytest.raises(SystemExit) as exc:
        cli_mod.run("nvflare")

    assert exc.value.code == 4
    assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_ARGS"
    connect.assert_not_called()


def test_auth_login_closes_session_if_status_lookup_fails(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["nvflare", "auth", "login", "--format", "json"])
    monkeypatch.setattr(cli_output, "_output_format", "txt")
    session = MagicMock()
    session.get_session_status.side_effect = RuntimeError("status unavailable")

    with (
        patch("nvflare.tool.auth_cli.resolve_admin_user_and_dir_for_args", return_value=("admin", "/kit")),
        patch("nvflare.tool.auth_cli.new_cli_session", return_value=session),
        pytest.raises(SystemExit) as exc,
    ):
        cli_mod.run("nvflare")

    assert exc.value.code == 5
    assert json.loads(capsys.readouterr().out)["error_code"] == "INTERNAL_ERROR"
    session.close.assert_called_once()


@pytest.mark.parametrize("error", [BrokenPipeError, KeyboardInterrupt])
def test_auth_login_restores_stdout_if_the_final_flush_fails(monkeypatch, capfd, error):
    monkeypatch.setattr(cli_output, "_output_format", "json")
    original_fd = os.fstat(1)
    original_inheritable = os.get_inheritable(1)
    stdout = MagicMock(wraps=sys.stdout)
    stdout.flush.side_effect = [None, error()]

    with monkeypatch.context() as streams:
        streams.setattr(sys, "stdout", stdout)
        with pytest.raises(error), auth_cli._login_output():
            os.write(1, b"provider output\n")

        assert sys.stdout is stdout
        assert os.path.samestat(os.fstat(1), original_fd)
        assert os.get_inheritable(1) == original_inheritable
        os.write(1, b"result output\n")

    captured = capfd.readouterr()
    assert captured.out == "result output\n"
    assert captured.err == "provider output\n"


def test_auth_logout_dispatches_local_cache_operation(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["nvflare", "auth", "logout", "--kit-id", "research-admin", "--format", "json"])
    monkeypatch.setattr(cli_output, "_output_format", "txt")
    report = {"cache": {"state": "cleared"}}
    clear = MagicMock(return_value=report)
    with (
        patch.dict("nvflare.tool.auth_cli._AUTH_HANDLERS", {"logout": clear}),
        patch("nvflare.tool.auth_cli.new_cli_session") as connect,
    ):
        cli_mod.run("nvflare")

    assert clear.call_args.args[0].kit_id == "research-admin"
    assert json.loads(capsys.readouterr().out)["data"] == report
    connect.assert_not_called()


def test_run_uses_cert_specific_hint_for_error_cert_in_json_mode(capsys):
    auth_error = AuthenticationError("certificate validation failed")

    args = MagicMock()
    args.format = "json"
    args.connect_timeout = 5.0
    args.sub_command = "job"
    args.version = False

    with patch.object(cli_mod, "parse_args", return_value=(MagicMock(), args, {})):
        with patch.object(cli_output, "_output_format", "json"):
            with patch("nvflare.tool.cli_output.set_output_format"):
                with patch("nvflare.tool.cli_output.set_connect_timeout"):
                    with patch.object(cli_mod, "handlers", {"job": lambda _args: (_ for _ in ()).throw(auth_error)}):
                        with pytest.raises(SystemExit) as exc_info:
                            cli_mod.run("nvflare")

    assert exc_info.value.code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "AUTH_FAILED"
    assert payload["hint"] == "Check that the startup kit certificate, key, and root CA match the server trust chain."


def test_run_routes_authorization_error_through_auth_failed_envelope(capsys):
    auth_error = AuthorizationError("user not authorized for the action 'configure_job_log'")

    args = MagicMock()
    args.format = "json"
    args.connect_timeout = 5.0
    args.sub_command = "job"
    args.version = False

    with patch.object(cli_mod, "parse_args", return_value=(MagicMock(), args, {})):
        with patch.object(cli_output, "_output_format", "json"):
            with patch("nvflare.tool.cli_output.set_output_format"):
                with patch("nvflare.tool.cli_output.set_connect_timeout"):
                    with patch.object(cli_mod, "handlers", {"job": lambda _args: (_ for _ in ()).throw(auth_error)}):
                        with pytest.raises(SystemExit) as exc_info:
                            cli_mod.run("nvflare")

    assert exc_info.value.code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "AUTH_FAILED"
    assert payload["message"] == "Authorization failed. — user not authorized for the action 'configure_job_log'"


@pytest.mark.parametrize("job_id, study", [("job-1", None), (None, "study-1")])
def test_resources_authorization_denial_uses_existing_cli_exit_and_envelope(monkeypatch, capsys, job_id, study):

    parser = argparse.ArgumentParser(prog="nvflare")
    resources_cli.def_resources_cli_parser(parser.add_subparsers(dest="command"))
    error = AuthorizationError("not authorized for resource statistics")

    class Session:
        def get_job_resources(self, job_id, site=None):
            raise error

        def get_study_resources(self):
            raise error

    args = MagicMock()
    args.format = "json"
    args.connect_timeout = 5.0
    args.sub_command = "resources"
    args.version = False
    args.job_id, args.study, args.site = job_id, study, None
    args.since = args.until = None
    monkeypatch.setattr(resources_cli, "_resources_session", lambda *args, **kwargs: nullcontext(Session()))
    monkeypatch.setattr(cli_schema, "handle_schema_flag", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli_mod, "parse_args", lambda *_args, **_kwargs: (parser, args, {}))
    monkeypatch.setattr(cli_mod, "handlers", {"resources": resources_cli.handle_resources_cmd})
    monkeypatch.setattr(cli_output, "_output_format", "json")
    monkeypatch.setattr(cli_output, "set_output_format", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli_output, "set_connect_timeout", lambda *args, **kwargs: None)

    with pytest.raises(SystemExit) as raised:
        cli_mod.run("nvflare")

    assert raised.value.code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "AUTH_FAILED"
    assert "Authorization failed" in payload["message"]
    assert payload["error_code"] != "RESOURCE_DATA_UNAVAILABLE"


def test_run_routes_cli_exception_through_error_envelope(capsys):
    args = MagicMock()
    args.format = "json"
    args.connect_timeout = 5.0
    args.sub_command = "job"
    args.version = False

    with patch.object(cli_mod, "parse_args", return_value=(MagicMock(), args, {})):
        with patch.object(cli_output, "_output_format", "json"):
            with patch("nvflare.tool.cli_output.set_output_format"):
                with patch("nvflare.tool.cli_output.set_connect_timeout"):
                    with patch.object(
                        cli_mod, "handlers", {"job": lambda _args: (_ for _ in ()).throw(CLIException("boom"))}
                    ):
                        with pytest.raises(SystemExit) as exc_info:
                            cli_mod.run("nvflare")

    assert exc_info.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "CLI_ERROR"
    assert payload["message"].endswith("boom")


def test_run_routes_missing_handler_to_invalid_args_envelope(capsys):
    args = MagicMock()
    args.format = "json"
    args.connect_timeout = 5.0
    args.sub_command = "bogus"
    args.version = False

    with patch.object(cli_mod, "parse_args", return_value=(MagicMock(), args, {})):
        with patch.object(cli_output, "_output_format", "json"):
            with patch("nvflare.tool.cli_output.set_output_format"):
                with patch("nvflare.tool.cli_output.set_connect_timeout"):
                    with patch.object(cli_mod, "handlers", {}):
                        with pytest.raises(SystemExit) as exc_info:
                            cli_mod.run("nvflare")

    assert exc_info.value.code == 4
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "INVALID_ARGS"
    assert "unknown command: bogus" in payload["message"].lower()
