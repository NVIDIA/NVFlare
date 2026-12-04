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
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest

from nvflare import cli as cli_mod
from nvflare.cli_exception import CLIException
from nvflare.fuel.flare_api.api_spec import AuthenticationError, AuthorizationError
from nvflare.tool import cli_output, cli_schema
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


@pytest.mark.parametrize("command", ["stop", "prepare", "clean"])
@pytest.mark.parametrize("finishing", [True, False])
def test_poc_shutdown_handlers_preserve_pending_completion(monkeypatch, capsys, tmp_path, command, finishing):
    import sys

    from nvflare.fuel.flare_api.api_spec import JobFinishing
    from nvflare.tool.poc import poc_commands
    from nvflare.tool.poc.service_constants import FlareServiceConstants as SC

    workspace = tmp_path / "poc"
    workspace.mkdir()
    sentinel = workspace / "keep.txt"
    sentinel.write_text("workspace must survive pending shutdown")
    project = {"name": "example_project"}
    services = {SC.FLARE_SERVER: "server", SC.FLARE_PROJ_ADMIN: "admin@nvidia.com"}
    error = JobFinishing("System shutdown was not sent; still archiving") if finishing else RuntimeError("real failure")
    stop = MagicMock(side_effect=error)
    provision = MagicMock()
    monkeypatch.setattr(
        sys, "argv", ["nvflare", "--format", "json", "poc", command] + (["--force"] if command != "stop" else [])
    )
    monkeypatch.setattr(poc_commands, "get_poc_workspace", lambda: str(workspace))
    monkeypatch.setattr(poc_commands, "_get_active_startup_kit_id_safely", lambda: None)
    monkeypatch.setattr(poc_commands, "setup_service_config", lambda _: (project, services))
    monkeypatch.setattr(poc_commands, "is_poc_ready", lambda *_: True)
    monkeypatch.setattr(poc_commands, "is_poc_running", lambda *_: True)
    monkeypatch.setattr(poc_commands, "_stop_poc", stop)
    monkeypatch.setattr(poc_commands, "prepare_poc_provision", provision)
    monkeypatch.setattr(poc_commands, "_clean_poc_config", MagicMock())
    monkeypatch.setattr(cli_output, "_output_format", "json")

    with pytest.raises(SystemExit) as caught:
        cli_mod.run("nvflare")

    assert caught.value.code == (3 if finishing else 5)
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == ("JOB_FINISHING" if finishing else "INTERNAL_ERROR")
    assert str(error) in payload["message"]
    stop.assert_called_once()
    provision.assert_not_called()
    assert sentinel.exists()
