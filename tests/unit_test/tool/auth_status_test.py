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
import sys
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.x509.oid import NameOID

from nvflare.fuel.sec.admin_cert_provider import AdminCertFiles, AdminCertProviderError, obtain_admin_cert_files
from nvflare.fuel.sec.cert_uri import ADMIN_STUDY_URI_PREFIX
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, serialize_cert, serialize_pri_key, x509_name
from nvflare.private.fed.utils.identity_utils import IdentityAsserter
from nvflare.tool.auth_status import AuthCacheClearError, clear_auth_cache, inspect_auth_status
from nvflare.tool.cli_session import resolve_startup_kit_info_for_args
from nvflare.tool.kit.kit_config import StartupKitConfigError, save_cli_config


@pytest.fixture
def kit(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    startup = tmp_path / "admin" / "startup"
    startup.mkdir(parents=True)
    root_key, root_public_key = generate_keys()
    root = Identity("root")
    root_cert = generate_cert(root, root, root_key, root_public_key, ca=True)
    (startup / "rootCA.pem").write_bytes(serialize_cert(root_cert))
    return startup, root, root_key


def _write_config(startup, **config):
    (startup / "fed_admin.json").write_text(json.dumps({"admin": {"ca_cert": "rootCA.pem", **config}}))


def _write_admin_material(
    dest, root, root_key, *, organization="example", role="lead", lifetime=timedelta(hours=2), studies=()
):
    admin_key, public_key = generate_keys()
    now = datetime.now(timezone.utc)
    cert = generate_cert(
        Identity("alice@example.org", organization, role),
        root,
        root_key,
        public_key,
        not_valid_before=now - timedelta(hours=3),
        not_valid_after=now + lifetime,
        uri_names=[f"{ADMIN_STUDY_URI_PREFIX}example/study/{name}" for name in studies],
    )
    (dest / "client.key").write_bytes(serialize_pri_key(admin_key))
    (dest / "client.crt").write_bytes(serialize_cert(cert))
    return cert


def _reject_provider_invocation(monkeypatch):
    def unexpected_provider(_name):
        pytest.fail("status invoked the certificate provider")

    monkeypatch.setattr("nvflare.fuel.sec.admin_cert_provider._load_provider", unexpected_provider)


@pytest.mark.parametrize("source", ["startup_kit", "kit_id", "env", "active"])
def test_auth_status_inspects_configured_ca_without_relaxing_online_selection(kit, monkeypatch, source):
    startup, root, root_key = kit
    _write_admin_material(startup, root, root_key)
    configured_ca = startup / "enterprise-root.pem"
    (startup / "rootCA.pem").rename(configured_ca)
    _write_config(startup, ca_cert=configured_ca.name, client_cert="client.crt", client_key="client.key")
    monkeypatch.delenv("NVFLARE_STARTUP_KIT_DIR", raising=False)
    args = Namespace()
    if source == "startup_kit":
        args.startup_kit = str(startup)
    elif source == "env":
        monkeypatch.setenv("NVFLARE_STARTUP_KIT_DIR", str(startup.parent))
    else:
        save_cli_config({"startup_kits": {"active": "enterprise", "entries": {"enterprise": str(startup.parent)}}})
        if source == "kit_id":
            args.kit_id = "enterprise"

    with pytest.raises(StartupKitConfigError):
        resolve_startup_kit_info_for_args(args)

    result = inspect_auth_status(args)
    assert result["startup_kit"]["source"] == source
    assert result["startup_kit"]["path"] == str(startup.parent)
    assert result["certificate"]["state"] == "ready"

    configured_ca.unlink()
    result = inspect_auth_status(args)
    assert result["certificate"]["state"] == "missing"
    assert result["certificate"]["issue"]["code"] == "root_ca_missing"


def test_auth_status_defers_missing_provider_ca_to_credential_inspection(kit, monkeypatch):
    startup, _, _ = kit
    (startup / "rootCA.pem").unlink()
    _write_config(startup, ca_cert="enterprise-root.pem", admin_cert_provider={"provider": "step_ca"})
    _reject_provider_invocation(monkeypatch)

    result = inspect_auth_status(Namespace(startup_kit=str(startup)))

    assert result["certificate"]["issue"]["code"] == "root_ca_missing"
    assert result["cache"]["state"] == "not_checked"
    assert not (Path.home() / ".nvflare").exists()


def test_auth_status_rejects_malformed_admin_configuration(kit):
    startup, _, _ = kit
    (startup / "rootCA.pem").unlink()
    (startup / "fed_admin.json").write_text('{"admin": []}')

    with pytest.raises(StartupKitConfigError, match="Expected an admin configuration"):
        inspect_auth_status(Namespace(startup_kit=str(startup)))


def test_auth_status_empty_provider_does_not_create_cache_or_expose_config(kit, monkeypatch):
    startup, _, _ = kit
    _write_config(
        startup,
        username="generic-kit",
        admin_cert_provider={
            "provider": "step_ca",
            "provider_config": {"ca_url": "invalid-private-url", "client_secret": "hidden-client-secret"},
        },
    )
    _reject_provider_invocation(monkeypatch)

    result = inspect_auth_status(Namespace(startup_kit=str(startup), study="research"))

    assert result["identity"]["username"] is None
    assert result["provider"]["name"] == "step_ca"
    assert result["provider"]["configuration_issue"]["code"] == "step_ca_config_invalid"
    assert result["cache"]["state"] == "empty"
    assert result["study"]["selected"] == "research"
    assert result["study"]["server_authorization"] == "not_checked"
    assert result["session"]["state"] == "not_tracked_by_cli"
    assert result["session"]["expires_at"] is None
    assert result["job_ca"]["state"] == "not_available_from_admin_kit"
    assert not (Path.home() / ".nvflare").exists()
    output = json.dumps(result)
    for value in ("hidden-client-secret", "invalid-private-url", "generic-kit"):
        assert value not in output


def test_auth_status_uses_reusable_cache_then_shows_renewal_separately(kit, monkeypatch, tmp_path):
    startup, root, root_key = kit
    issued = tmp_path / "issued"
    issued.mkdir()
    cert = _write_admin_material(issued, root, root_key, studies=("research",))
    provider = {
        "provider": "step_ca",
        "renewal_window": 3600,
        "provider_config": {"ca_url": "https://step.example.org", "provisioner": "oidc"},
    }
    _write_config(startup, admin_cert_provider=provider)

    def issue_cert(config, root_ca_file):
        return AdminCertFiles(client_key=str(issued / "client.key"), client_cert=str(issued / "client.crt"))

    monkeypatch.setattr("nvflare.fuel.sec.admin_cert_provider._load_provider", lambda _name: issue_cert)
    files = obtain_admin_cert_files(provider, str(startup / "rootCA.pem"))
    cache_dir = Path(files.client_cert).parent.parent
    (cache_dir / ".lock").unlink()
    (cache_dir / ".new-staging").mkdir()
    incomplete = cache_dir / "99999999999999999999"
    incomplete.mkdir()
    (incomplete / "client.crt").write_text("invalid")
    entries = set(cache_dir.iterdir())

    _reject_provider_invocation(monkeypatch)
    args = Namespace(startup_kit=str(startup), study="research")
    result = inspect_auth_status(args)
    assert result["identity"] == {"username": "alice@example.org", "organization": "example", "role": "lead"}
    assert result["study"]["certificate_entitlements"] == ["research"]
    assert result["cache"]["state"] == "ready"
    assert result["certificate"]["serial"] == hex(cert.serial_number)
    assert result["certificate"]["renew_after"] < result["certificate"]["not_after"]

    _write_config(startup, admin_cert_provider={**provider, "renewal_window": 10800})
    renewed = inspect_auth_status(args)
    assert renewed["cache"]["state"] == "renewal_due"
    assert renewed["certificate"]["serial"] == result["certificate"]["serial"]
    assert renewed["certificate"]["renewal_window_seconds"] == 10800
    assert renewed["session"] == result["session"]
    assert set(cache_dir.iterdir()) == entries


def test_auth_status_static_legacy_identity_and_key_mismatch(kit):
    startup, root, root_key = kit
    _write_admin_material(startup, root, root_key, organization=None, role=None)
    _write_config(startup, client_cert="client.crt", client_key="client.key")
    args = Namespace(startup_kit=str(startup))

    result = inspect_auth_status(args)
    assert result["certificate"]["state"] == "ready"
    assert result["identity"]["username"] == "alice@example.org"
    assert result["identity"]["role"] is None
    assert result["cache"]["state"] == "not_applicable"
    assert result["certificate"]["renew_after"] is None

    other_key, _ = generate_keys()
    (startup / "client.key").write_bytes(serialize_pri_key(other_key))
    mismatch = inspect_auth_status(args)
    assert mismatch["certificate"]["issue"]["code"] == "key_mismatch"
    assert mismatch["identity"]["username"] is None
    assert "PRIVATE KEY" not in json.dumps(mismatch)

    (startup / "client.key").unlink()
    assert inspect_auth_status(args)["certificate"]["issue"]["code"] == "key_missing"

    (startup / "client.crt").write_text("invalid certificate")
    assert inspect_auth_status(args)["certificate"]["issue"]["code"] == "certificate_unreadable"


def test_auth_status_uses_the_same_common_name_as_the_runtime_identity(kit, monkeypatch):
    startup, root, root_key = kit

    def admin_name_with_two_common_names(name, organization, role):
        subject = x509_name(name, organization, role)
        if name == "alice@example.org":
            subject = x509.Name([*subject, x509.NameAttribute(NameOID.COMMON_NAME, "other@example.org")])
        return subject

    with monkeypatch.context() as cert_setup:
        cert_setup.setattr("nvflare.lighter.utils.x509_name", admin_name_with_two_common_names)
        _write_admin_material(startup, root, root_key)

    _write_config(startup, client_cert="client.crt", client_key="client.key")
    asserter = IdentityAsserter(str(startup / "client.key"), str(startup / "client.crt"))

    result = inspect_auth_status(Namespace(startup_kit=str(startup)))

    assert result["certificate"]["state"] == "ready"
    assert result["identity"]["username"] == asserter.cn == "alice@example.org"


@pytest.mark.parametrize(
    ("lifetime", "studies", "expected_code"),
    [
        (timedelta(hours=-1), (), "certificate_expired"),
        (timedelta(hours=2), ("research", "research"), "invalid_san"),
    ],
)
def test_auth_status_rejects_invalid_certificate_claims(kit, lifetime, studies, expected_code):
    startup, root, root_key = kit
    _write_admin_material(startup, root, root_key, lifetime=lifetime, studies=studies)
    _write_config(startup, client_cert="client.crt", client_key="client.key")

    result = inspect_auth_status(Namespace(startup_kit=str(startup)))

    assert result["certificate"]["issue"]["code"] == expected_code
    assert result["identity"]["username"] is None
    assert result["study"]["certificate_entitlements"] is None
    if expected_code == "invalid_san":
        assert "duplicate study name" in result["certificate"]["issue"]["detail"]


def test_provider_rejects_invalid_study_sans_before_caching(kit, monkeypatch, tmp_path):
    startup, root, root_key = kit
    issued = tmp_path / "issued"
    issued.mkdir()
    _write_admin_material(issued, root, root_key, studies=("research", "research"))
    provider = {
        "provider": "step_ca",
        "renewal_window": 3600,
        "provider_config": {"ca_url": "https://step.example.org", "provisioner": "oidc"},
    }
    _write_config(startup, admin_cert_provider=provider)

    def issue_cert(config, root_ca_file):
        return AdminCertFiles(client_key=str(issued / "client.key"), client_cert=str(issued / "client.crt"))

    monkeypatch.setattr("nvflare.fuel.sec.admin_cert_provider._load_provider", lambda _name: issue_cert)
    with pytest.raises(AdminCertProviderError, match="duplicate study name") as caught:
        obtain_admin_cert_files(provider, str(startup / "rootCA.pem"))

    assert caught.value.code == "invalid_san"
    assert inspect_auth_status(Namespace(startup_kit=str(startup)))["cache"]["state"] == "empty"


def test_clear_auth_cache_uses_runtime_settings_and_clears_only_the_selected_bucket(kit, monkeypatch, tmp_path):
    startup, root, root_key = kit
    issued = tmp_path / "issued"
    issued.mkdir()
    _write_admin_material(issued, root, root_key)
    provider_config = {"ca_url": "https://step.example.org", "provisioner": "oidc"}
    provider = {"provider": "step_ca", "renewal_window": 3600, "provider_config": provider_config}
    other_provider = {**provider, "provider_config": {**provider_config, "provisioner": "separate"}}
    (startup / "fed_admin.json").write_text(
        json.dumps(
            {
                "admin": {
                    "ca_cert": "{project_root}",
                    "admin_cert_provider": {**provider, "provider_config": {**provider_config, "ca_url": "{step_url}"}},
                },
                "handlers": [{"path": "unavailable.custom.AdminHandler"}],
            }
        )
    )
    local = startup.parent / "local"
    custom = local / "custom"
    custom.mkdir(parents=True)
    (local / "resources.json").write_text(
        json.dumps({"project_root": "rootCA.pem", "step_url": provider_config["ca_url"]})
    )
    output_dir = tmp_path / "uncreated-output"
    monkeypatch.setenv("NVFL_RESULT_ROOT", str(output_dir))

    def issue_cert(config, root_ca_file):
        return AdminCertFiles(client_key=str(issued / "client.key"), client_cert=str(issued / "client.crt"))

    monkeypatch.setattr("nvflare.fuel.sec.admin_cert_provider._load_provider", lambda _name: issue_cert)
    files = obtain_admin_cert_files(provider, str(startup / "rootCA.pem"))
    other_files = obtain_admin_cert_files(other_provider, str(startup / "rootCA.pem"))
    cache_dir = Path(files.client_cert).parent.parent
    lock = cache_dir / ".lock"
    lock_inode = lock.stat().st_ino
    (cache_dir / ".new-orphan").mkdir()
    (cache_dir / "99999999999999999999").symlink_to(issued, target_is_directory=True)
    (cache_dir / "notes").mkdir()
    (cache_dir / "123").write_text("unrelated regular file")
    _reject_provider_invocation(monkeypatch)

    args = Namespace(startup_kit=str(startup))
    assert inspect_auth_status(args)["cache"]["state"] == "ready"
    result = clear_auth_cache(args)

    assert result["startup_kit"]["path"] == str(startup.parent)
    assert result["cache"]["state"] == "cleared"
    assert result["cache"]["removed_entries"] == 3
    assert {entry.name for entry in cache_dir.iterdir()} == {".lock", "notes", "123"}
    assert lock.stat().st_ino == lock_inode
    assert Path(other_files.client_key).is_file()
    assert (issued / "client.key").is_file()
    assert not output_dir.exists()
    assert str(custom) not in sys.path
    assert inspect_auth_status(args)["cache"]["state"] == "empty"
    assert clear_auth_cache(args)["cache"]["state"] == "absent"


def test_clear_auth_cache_static_and_absent_provider_are_noops(kit, monkeypatch):
    startup, root, root_key = kit
    args = Namespace(startup_kit=str(startup))
    _write_config(startup, admin_cert_provider={"provider": "step_ca"})
    _reject_provider_invocation(monkeypatch)

    result = clear_auth_cache(args)
    assert result["cache"]["state"] == "absent"
    assert result["cache"]["removed_entries"] == 0
    assert not (Path.home() / ".nvflare").exists()

    _write_admin_material(startup, root, root_key)
    key_path = startup / "client.key"
    original_key = key_path.read_bytes()
    _write_config(startup, client_cert="client.crt", client_key="client.key")
    result = clear_auth_cache(args)
    assert result["cache"]["state"] == "not_applicable"
    assert result["cache"]["removed_entries"] == 0
    assert key_path.read_bytes() == original_key
    assert not (Path.home() / ".nvflare").exists()


@pytest.mark.parametrize("static_setting", ["client_cert", "client_key"])
def test_clear_auth_cache_rejects_mixed_credentials_and_preserves_shared_cache(kit, monkeypatch, static_setting):
    startup, root, root_key = kit
    _write_admin_material(startup, root, root_key)
    provider = {
        "provider": "step_ca",
        "renewal_window": 3600,
        "provider_config": {"ca_url": "https://step.example.org", "provisioner": "oidc"},
    }

    def issue_cert(config, root_ca_file):
        return AdminCertFiles(client_key=str(startup / "client.key"), client_cert=str(startup / "client.crt"))

    monkeypatch.setattr("nvflare.fuel.sec.admin_cert_provider._load_provider", lambda _name: issue_cert)
    files = obtain_admin_cert_files(provider, str(startup / "rootCA.pem"))
    _write_config(startup, admin_cert_provider=provider, **{static_setting: "static-file"})
    _reject_provider_invocation(monkeypatch)

    with pytest.raises(AuthCacheClearError, match="both a certificate provider and static credentials") as caught:
        clear_auth_cache(Namespace(startup_kit=str(startup)))

    assert "Remove client_cert and client_key" in caught.value.hint
    assert Path(files.client_key).is_file()
    assert Path(files.client_cert).is_file()


def test_clear_auth_cache_rejects_invalid_provider_without_config_details(kit, monkeypatch):
    startup, _, _ = kit
    _write_config(startup, admin_cert_provider={"provider": "private-value"})
    _reject_provider_invocation(monkeypatch)

    with pytest.raises(AuthCacheClearError, match="Unable to clear") as caught:
        clear_auth_cache(Namespace(startup_kit=str(startup)))

    assert "admin_cert_provider" in caught.value.hint
    assert "private-value" not in str(caught.value)
    assert not (Path.home() / ".nvflare").exists()


def test_clear_auth_cache_rejects_malformed_local_resources(kit, monkeypatch):
    startup, _, _ = kit
    _write_config(startup, admin_cert_provider={"provider": "step_ca"})
    local = startup.parent / "local"
    local.mkdir()
    (local / "resources.json").write_text('{"provider": "private-value"')
    _reject_provider_invocation(monkeypatch)

    with pytest.raises(StartupKitConfigError, match="Unable to load") as caught:
        clear_auth_cache(Namespace(startup_kit=str(startup)))

    assert "local resources configuration" in caught.value.hint
    assert "private-value" not in str(caught.value)
    assert not (Path.home() / ".nvflare").exists()
