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
from argparse import Namespace
from unittest.mock import MagicMock, patch

import pytest

from nvflare.tool import cli_output
from nvflare.tool.package_checker.check_rule import CheckServerAvailable
from nvflare.tool.preflight_check import check_packages, check_pki_doctor


def test_check_packages_does_not_double_exit_after_output_ok(tmp_path):
    (tmp_path / "startup").mkdir()
    args = MagicMock(package_path=str(tmp_path))

    checker = MagicMock()
    checker.should_be_checked.return_value = False
    checker.check.return_value = 0

    with patch("nvflare.tool.cli_schema.handle_schema_flag"):
        with patch("nvflare.tool.preflight_check.ServerPackageChecker", return_value=checker):
            with patch("nvflare.tool.preflight_check.ClientPackageChecker", return_value=checker):
                with patch("nvflare.tool.preflight_check.NVFlareConsolePackageChecker", return_value=checker):
                    with patch("nvflare.tool.cli_output.output_ok", side_effect=SystemExit(1)) as mock_output_ok:
                        with pytest.raises(SystemExit) as exc_info:
                            check_packages(args)

    assert exc_info.value.code == 1
    mock_output_ok.assert_called_once()


def test_doctor_and_preflight_report_same_credential_failure(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli_output, "_output_format", "json")
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "fed_client.json").write_text(json.dumps({"client": {"ssl_root_cert": "absent.pem"}}))
    args = Namespace(package_path=str(tmp_path), _argv=[])
    results = []

    with patch.object(CheckServerAvailable, "__call__") as probe:
        for command in (check_pki_doctor, check_packages):
            with pytest.raises(SystemExit) as exc_info:
                command(args)
            assert exc_info.value.code == 1
            results.append(json.loads(capsys.readouterr().out)["data"])
    probe.assert_not_called()

    doctor, preflight = results
    assert doctor["overall"] == preflight["overall"] == "fail"
    assert doctor["startup_readiness"] == "not_checked"
    assert doctor["scope"] == "credentials"
    client_check = next(check for check in preflight["checks"] if check["component"] == "client")
    assert doctor["checks"] == [client_check]
    diagnostic = client_check["diagnostics"][0]
    assert diagnostic["code"] == "CREDENTIAL_FILE_MISSING"
    assert diagnostic["severity"] == "error"
    assert "startup/absent.pem" in diagnostic["message"]
