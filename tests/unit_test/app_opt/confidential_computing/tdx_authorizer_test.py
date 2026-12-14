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

from subprocess import CompletedProcess
from unittest.mock import Mock

import pytest

from nvflare.app_opt.confidential_computing import tdx_authorizer


@pytest.mark.parametrize(
    "return_code, diagnostic, expected",
    [
        pytest.param(0, "", True, id="success"),
        pytest.param(0, "Verification warning\n", True, id="success-with-warning"),
        pytest.param(0, "Error: verification rejected\n", False, id="verifier-rejection"),
        pytest.param(1, "", False, id="failed-without-diagnostic"),
        pytest.param(2, "Verifier unavailable\n", False, id="failed-with-diagnostic"),
        pytest.param(-15, "", False, id="terminated"),
    ],
)
def test_verify_checks_cli_result(monkeypatch, tmp_path, return_code, diagnostic, expected):
    authorizer = tdx_authorizer.TDXAuthorizer("tdx-cli", str(tmp_path))

    def complete(command, *, stdout, stderr, start_new_session):
        assert start_new_session is True
        assert command == ["tdx-cli", "verify", "--config", str(tmp_path / "config.json"), "--token", "test-token"]
        stdout.write("verifier output\n")
        stderr.write(diagnostic)
        return CompletedProcess(command, return_code)

    monkeypatch.setattr(tdx_authorizer.subprocess, "run", complete)

    assert authorizer.verify("test-token") is expected
    assert (tmp_path / tdx_authorizer.VERIFY_FILE).read_text() == "verifier output\n"
    assert (tmp_path / tdx_authorizer.ERROR_FILE).read_text() == diagnostic


def test_verify_rejects_cli_launch_failure(monkeypatch, tmp_path):
    authorizer = tdx_authorizer.TDXAuthorizer("tdx-cli", str(tmp_path))
    run = Mock(side_effect=FileNotFoundError)
    monkeypatch.setattr(tdx_authorizer.subprocess, "run", run)

    assert authorizer.verify("test-token") is False
    run.assert_called_once()
