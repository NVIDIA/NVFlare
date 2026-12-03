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
from unittest.mock import patch

import pytest
from cryptography import x509

from nvflare.fuel.sec.admin_cert import MAX_ADMIN_STUDIES
from nvflare.fuel.sec.cert_uri import ADMIN_STUDY_URI_PREFIX
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key
from nvflare.tool.package_checker.check_rule import CHECK_PASSED, CheckResult, CheckServerAvailable
from nvflare.tool.package_checker.nvflare_console_package_checker import NVFlareConsolePackageChecker
from nvflare.tool.package_checker.package_checker import CheckStatus, PackageChecker
from nvflare.tool.package_checker.utils import NVFlareRole


def _write_admin_cert_provider_config(package_dir, *, root_extensions=None):
    startup = package_dir / "startup"
    startup.mkdir()
    (startup / "fed_admin.json").write_text(
        json.dumps(
            {
                "admin": {
                    "host": "localhost",
                    "port": 8003,
                    "scheme": "grpc",
                    "ca_cert": "tenant-root.pem",
                    "admin_cert_provider": {
                        "provider": "step_ca",
                        "provider_config": {
                            "ca_url": "https://step-ca.example.com",
                            "provisioner": "nvflare-admin-oidc",
                        },
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    root_key, root_pub = generate_keys()
    root = generate_cert(
        Identity("root"),
        Identity("root"),
        root_key,
        root_pub,
        ca=root_extensions is None,
        extra_extensions=root_extensions,
    )
    (startup / "tenant-root.pem").write_bytes(serialize_cert(root))


def test_server_check_uses_non_interactive_reachability_for_admin_cert_provider(tmp_path):
    _write_admin_cert_provider_config(tmp_path)
    rule = CheckServerAvailable(name="Check server available", role=NVFlareRole.ADMIN)

    with patch(
        "nvflare.tool.package_checker.check_rule.check_socket_server_running", return_value=True
    ) as socket_check:
        with patch("nvflare.tool.package_checker.check_rule.check_grpc_server_running") as grpc_check:
            result = rule(str(tmp_path), data=None)

    assert result.problem == CHECK_PASSED
    socket_check.assert_called_once_with(
        startup=str(tmp_path / "startup"), host="localhost", port=8003, scheme="tcp", tcp_only=True
    )
    grpc_check.assert_not_called()


def test_console_check_skips_interactive_dry_run_for_admin_cert_provider(tmp_path):
    _write_admin_cert_provider_config(tmp_path)
    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))

    with (
        patch.object(PackageChecker, "check_dry_run") as inherited_check,
        patch.object(CheckServerAvailable, "__call__", return_value=CheckResult(CHECK_PASSED, "N/A")),
        patch(
            "nvflare.tool.package_checker.nvflare_console_package_checker.shutil.which", return_value="/usr/bin/step"
        ),
    ):
        status = checker.check()

    assert status == CheckStatus.PASS
    assert checker.report[str(tmp_path.resolve())][-1][0:2] == ("Check dry run", "SKIPPED")
    assert checker.diagnostics[0]["code"] == "CERTIFICATE_ISSUANCE_NOT_CHECKED"
    inherited_check.assert_not_called()


def test_console_check_rejects_invalid_admin_cert_provider_config(tmp_path):
    _write_admin_cert_provider_config(tmp_path)
    config_path = tmp_path / "startup" / "fed_admin.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["admin"]["admin_cert_provider"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")
    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))

    assert checker.check(credentials_only=True) == CheckStatus.FAIL
    assert "must be a mapping" in checker.report[str(tmp_path.resolve())][-1][1]


def test_console_check_rejects_missing_root_ca(tmp_path):
    _write_admin_cert_provider_config(tmp_path)
    (tmp_path / "startup" / "tenant-root.pem").unlink()
    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))

    with patch(
        "nvflare.tool.package_checker.nvflare_console_package_checker.shutil.which", return_value="/usr/bin/step"
    ):
        assert checker.check(credentials_only=True) == CheckStatus.FAIL
    assert "startup/tenant-root.pem: No such file" in checker.report[str(tmp_path.resolve())][-1][1]
    assert checker.diagnostics[0]["code"] == "CREDENTIAL_FILE_MISSING"


@pytest.mark.parametrize("credentials_only", [False, True], ids=["preflight", "doctor"])
@pytest.mark.parametrize(
    "root_extensions",
    [[], [(x509.BasicConstraints(ca=True, path_length=None), True)]],
    ids=["end-entity", "missing-signing-usage"],
)
def test_console_rejects_trust_file_without_ca_authority(tmp_path, credentials_only, root_extensions):
    _write_admin_cert_provider_config(tmp_path, root_extensions=root_extensions)
    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))

    with (
        patch.object(CheckServerAvailable, "__call__", return_value=CheckResult(CHECK_PASSED, "N/A")) as probe,
        patch.object(checker, "check_dry_run", return_value=CheckStatus.PASS) as dry_run,
        patch(
            "nvflare.tool.package_checker.nvflare_console_package_checker.shutil.which", return_value="/usr/bin/step"
        ),
    ):
        assert checker.check(credentials_only=credentials_only) == CheckStatus.FAIL
    diagnostic = checker.diagnostics[0]
    assert diagnostic["code"] == "CERTIFICATE_CA_INVALID"
    assert "startup/tenant-root.pem" in diagnostic["message"]
    assert "keyCertSign" in diagnostic["hint"]
    probe.assert_not_called()
    dry_run.assert_not_called()


def test_console_check_rejects_missing_step_cli(tmp_path):
    _write_admin_cert_provider_config(tmp_path)
    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))

    with patch("nvflare.tool.package_checker.nvflare_console_package_checker.shutil.which", return_value=None):
        assert checker.check(credentials_only=True) == CheckStatus.FAIL
    assert "step CLI is not available" in checker.report[str(tmp_path.resolve())][-1][1]


def test_console_checks_provider_config_offline(tmp_path):
    _write_admin_cert_provider_config(tmp_path)
    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))

    with (
        patch.object(CheckServerAvailable, "__call__") as probe,
        patch.object(checker, "check_dry_run") as dry_run,
        patch(
            "nvflare.tool.package_checker.nvflare_console_package_checker.shutil.which", return_value="/usr/bin/step"
        ),
    ):
        assert checker.check(credentials_only=True) == CheckStatus.PASS
    probe.assert_not_called()
    dry_run.assert_not_called()
    assert checker.diagnostics[0]["code"] == "CERTIFICATE_ISSUANCE_NOT_CHECKED"


@pytest.mark.parametrize(
    "suffixes, reason",
    [
        (["project/study/example"] * 2, "duplicate study name"),
        ([f"project/study/study-{i}" for i in range(MAX_ADMIN_STUDIES + 1)], "too many studies"),
        (["project/study/invalid/name"], "malformed study URI"),
    ],
)
def test_console_uses_runtime_study_san_validation(tmp_path, suffixes, reason):
    startup = tmp_path / "startup"
    startup.mkdir()
    admin = {"ca_cert": "rootCA.pem", "client_cert": "admin.crt", "client_key": "admin.key"}
    (startup / "fed_admin.json").write_text(json.dumps({"admin": admin}))

    root_key, root_pub = generate_keys()
    root = generate_cert(Identity("root"), Identity("root"), root_key, root_pub, ca=True)
    key, pub = generate_keys()
    cert = generate_cert(
        Identity("alice"), root.subject, root_key, pub, uri_names=[ADMIN_STUDY_URI_PREFIX + v for v in suffixes]
    )
    (startup / "rootCA.pem").write_bytes(serialize_cert(root))
    (startup / "admin.crt").write_bytes(serialize_cert(cert))
    (startup / "admin.key").write_bytes(serialize_pri_key(key))

    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))
    assert checker.check(credentials_only=True) == CheckStatus.FAIL
    diagnostic = checker.diagnostics[0]
    assert diagnostic["code"] == "INVALID_SAN"
    assert "startup/admin.crt" in diagnostic["message"]
    assert reason in diagnostic["message"]
    assert ADMIN_STUDY_URI_PREFIX not in diagnostic["message"]


def test_server_check_rejects_unsupported_scheme_before_admin_cert_provider_probe(tmp_path):
    _write_admin_cert_provider_config(tmp_path)
    config_path = tmp_path / "startup" / "fed_admin.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["admin"]["scheme"] = "ws"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    rule = CheckServerAvailable(name="Check server available", role=NVFlareRole.ADMIN)

    with patch("nvflare.tool.package_checker.check_rule.check_socket_server_running") as socket_check:
        result = rule(str(tmp_path), data=None)

    assert result.problem == "Unsupported communication scheme: ws"
    socket_check.assert_not_called()


def test_console_check_rejects_invalid_config_before_network_or_dry_run(tmp_path):
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "fed_admin.json").write_text("{", encoding="utf-8")
    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))

    with (
        patch.object(CheckServerAvailable, "__call__") as probe,
        patch.object(checker, "check_dry_run") as dry_run,
    ):
        status = checker.check()

    assert status == CheckStatus.FAIL
    assert checker.diagnostics[0]["code"] == "PKI_CONFIG_INVALID"
    probe.assert_not_called()
    dry_run.assert_not_called()
