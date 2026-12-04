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
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID

from nvflare.fuel.sec.cert_uri import job_ca_marker_uri
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key
from nvflare.private.fed.utils.identity_utils import IdentityAsserter
from nvflare.tool.package_checker import ClientPackageChecker, NVFlareConsolePackageChecker, ServerPackageChecker
from nvflare.tool.package_checker.check_rule import (
    CHECK_PASSED,
    CheckEndpointCredentials,
    CheckResult,
    CheckServerAvailable,
)
from nvflare.tool.package_checker.package_checker import CheckStatus


@pytest.fixture(scope="module")
def issuer():
    root_key, root_pub = generate_keys()
    root = generate_cert(Identity("root"), Identity("root"), root_key, root_pub, ca=True)
    key, pub = generate_keys()
    intermediate = generate_cert(Identity("issuer"), root.subject, root_key, pub, ca=True)
    return root, intermediate, key


@pytest.mark.parametrize(
    "role,condition,expected",
    [
        ("server", "good", CHECK_PASSED),
        ("client", "good", CHECK_PASSED),
        ("server", "EC key", "must use RSA"),
        ("client", "EC key", "must use RSA"),
        ("client", "no EKU", CHECK_PASSED),
        ("client", "missing cert", "startup/identity.pem: No such file"),
        ("server", "missing key", "startup/identity.key: No such file"),
        ("server", "malformed cert", "startup/identity.pem:"),
        ("client", "malformed key", "startup/identity.key:"),
        ("server", "wrong key", "startup/identity.key does not match"),
        ("client", "expired", "startup/identity.pem expired"),
        ("server", "future", "startup/identity.pem is not valid until"),
        ("client", "wrong root", "failed chain validation against startup/trust.pem"),
        ("server", "wrong EKU", "cannot be used for serverAuth"),
        ("client", "wrong EKU", "cannot be used for clientAuth"),
    ],
)
def test_endpoint_credentials(tmp_path, issuer, role, condition, expected):
    root, intermediate, signing_key = issuer
    if condition == "EC key":
        key = ec.generate_private_key(ec.SECP256R1())
        pub = key.public_key()
    else:
        key, pub = generate_keys()
    now = datetime.now(timezone.utc)
    day = timedelta(days=1)
    server_usage = (role == "server") != (condition == "wrong EKU")
    eku = ExtendedKeyUsageOID.SERVER_AUTH if server_usage else ExtendedKeyUsageOID.CLIENT_AUTH
    leaf = generate_cert(
        Identity("endpoint"),
        intermediate.subject,
        signing_key,
        pub,
        not_valid_before=now + day if condition == "future" else now - 2 * day,
        not_valid_after=now - day if condition == "expired" else now + 2 * day,
        extra_extensions=[] if condition == "no EKU" else [(x509.ExtendedKeyUsage([eku]), False)],
    )
    startup = tmp_path / "startup"
    startup.mkdir()
    config = {"ssl_cert": "identity.pem", "ssl_private_key": "identity.key", "ssl_root_cert": "trust.pem"}
    fed_config = {"servers": [config]} if role == "server" else {"client": config}
    (startup / f"fed_{role}.json").write_text(json.dumps(fed_config))
    trust = (
        generate_cert(Identity("other"), Identity("other"), key, pub, ca=True) if condition == "wrong root" else root
    )
    (startup / "trust.pem").write_bytes(serialize_cert(trust))
    if condition != "missing cert":
        chain = serialize_cert(leaf) + serialize_cert(intermediate)
        (startup / "identity.pem").write_bytes(b"bad PEM" if condition == "malformed cert" else chain)
    if condition != "missing key":
        pem = serialize_pri_key(signing_key if condition == "wrong key" else key)
        (startup / "identity.key").write_bytes(b"bad PEM" if condition == "malformed key" else pem)

    result = CheckEndpointCredentials(role)(str(tmp_path))
    if condition == "EC key":
        asserter = IdentityAsserter(str(startup / "identity.key"), str(startup / "identity.pem"))
        with pytest.raises(TypeError):
            asserter.sign_common_name("registration-nonce")
        assert result.code == "CREDENTIAL_KEY_TYPE_UNSUPPORTED"
    assert expected in result.problem


@pytest.mark.parametrize("credentials_only", [False, True], ids=["preflight", "doctor"])
def test_static_admin_rejects_matching_ec_credential_before_network(tmp_path, issuer, credentials_only):
    root, intermediate, signing_key = issuer
    key = ec.generate_private_key(ec.SECP256R1())
    cert = generate_cert(Identity("alice"), intermediate.subject, signing_key, key.public_key())
    startup = tmp_path / "startup"
    startup.mkdir()
    admin = {"ca_cert": "rootCA.pem", "client_cert": "admin.crt", "client_key": "admin.key"}
    (startup / "fed_admin.json").write_text(json.dumps({"admin": admin}))
    (startup / "rootCA.pem").write_bytes(serialize_cert(root))
    (startup / "admin.crt").write_bytes(serialize_cert(cert) + serialize_cert(intermediate))
    (startup / "admin.key").write_bytes(serialize_pri_key(key))

    checker = NVFlareConsolePackageChecker()
    checker.init(str(tmp_path))
    with (
        patch.object(CheckServerAvailable, "__call__", return_value=CheckResult(CHECK_PASSED, "N/A")) as probe,
        patch.object(checker, "check_dry_run", return_value=CheckStatus.PASS) as dry_run,
    ):
        assert checker.check(credentials_only=credentials_only) == CheckStatus.FAIL
    diagnostic = checker.diagnostics[0]
    assert diagnostic["code"] == "CREDENTIAL_KEY_TYPE_UNSUPPORTED"
    assert "startup/admin.key" in diagnostic["message"]
    assert "RSA" in diagnostic["hint"]
    probe.assert_not_called()
    dry_run.assert_not_called()


@pytest.mark.parametrize("security", ["clear", "tls", "mtls"])
def test_missing_client_identity_stops_before_connectivity_and_dry_run(tmp_path, issuer, security):
    startup = tmp_path / "startup"
    startup.mkdir()
    config = {"ssl_cert": "client.crt", "ssl_private_key": "client.key", "ssl_root_cert": "rootCA.pem"}
    (startup / "rootCA.pem").write_bytes(serialize_cert(issuer[0]))
    (startup / "fed_client.json").write_text(json.dumps({"client": dict(config, connection_security=security)}))
    checker = ClientPackageChecker()
    checker.init(str(tmp_path))
    with patch.object(CheckServerAvailable, "__call__") as probe, patch.object(checker, "check_dry_run") as dry_run:
        assert checker.check() == CheckStatus.FAIL
    assert "startup/client.crt" in checker.report[str(tmp_path)][0][1]
    probe.assert_not_called()
    dry_run.assert_not_called()


@pytest.mark.parametrize("scheme", ["atcp", "satcp"])
def test_server_accepts_async_scheme_and_checks_credentials(tmp_path, scheme):
    startup = tmp_path / "startup"
    startup.mkdir()
    server = {
        "service": {"scheme": scheme, "target": "localhost:8002"},
        "admin_port": 8003,
        "ssl_root_cert": "missing.pem",
    }
    (startup / "fed_server.json").write_text(json.dumps({"servers": [server]}))
    checker = ServerPackageChecker()
    checker.init(str(tmp_path))
    with (
        patch("nvflare.tool.package_checker.check_rule.try_bind_address", return_value=None),
        patch.object(checker, "check_dry_run") as dry_run,
    ):
        assert checker.check() == CheckStatus.FAIL
    assert "startup/missing.pem" in checker.report[str(tmp_path)][0][1]
    dry_run.assert_not_called()


@pytest.mark.parametrize("has_job_ca", [False, True])
def test_job_ca_readiness_is_advisory_to_server_credentials(tmp_path, has_job_ca):
    startup = tmp_path / "startup"
    startup.mkdir()
    config = {"ssl_root_cert": "rootCA.pem", "ssl_cert": "server.crt", "ssl_private_key": "server.key"}
    (startup / "fed_server.json").write_text(json.dumps({"servers": [config]}))
    root_key, root_pub = generate_keys()
    root = generate_cert(Identity("root"), Identity("root"), root_key, root_pub, ca=True)
    server_key, server_pub = generate_keys()
    server = generate_cert(Identity("server"), root.subject, root_key, server_pub)
    (startup / "rootCA.pem").write_bytes(serialize_cert(root))
    (startup / "server.crt").write_bytes(serialize_cert(server))
    (startup / "server.key").write_bytes(serialize_pri_key(server_key))
    if has_job_ca:
        job_key, job_pub = generate_keys()
        job_ca = generate_cert(
            Identity("job_ca.test"),
            root.subject,
            root_key,
            job_pub,
            ca=True,
            ca_path_length=0,
            uri_names=[job_ca_marker_uri()],
        )
        (startup / "job_ca.crt").write_bytes(serialize_cert(job_ca))
        (startup / "job_ca.key").write_bytes(serialize_pri_key(job_key))

    checker = ServerPackageChecker()
    checker.init(str(tmp_path))
    assert checker.check(credentials_only=True) == CheckStatus.PASS
    diagnostic = checker.diagnostics[0]
    if has_job_ca:
        assert diagnostic["code"] == "JOB_CA_READY"
        assert diagnostic["severity"] == "info"
    else:
        assert diagnostic["code"] == "JOB_CA_UNAVAILABLE"
        assert diagnostic["severity"] == "warning"
        assert "job_ca.crt / job_ca.key" in diagnostic["message"]
