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

"""Read-only inspection of an operator's local admin credentials."""

from datetime import datetime, timezone
from pathlib import Path

from nvflare.apis.fl_constant import WorkspaceConstants
from nvflare.apis.job_def import DEFAULT_STUDY
from nvflare.apis.workspace import Workspace
from nvflare.fuel.hci.client.api_spec import AdminConfigKey
from nvflare.fuel.hci.client.config import secure_load_admin_config
from nvflare.fuel.hci.security import IdentityKey, get_identity_info
from nvflare.fuel.sec.admin_cert import get_admin_study_entitlements
from nvflare.fuel.sec.admin_cert_provider import (
    BUILTIN_ADMIN_CERT_PROVIDERS,
    PROVIDER_CONFIG_KEY,
    PROVIDER_KEY,
    AdminCertInspection,
    AdminCertProviderError,
    cert_time,
    clear_cached_admin_cert_files,
    get_admin_cert_renewal_window,
    inspect_admin_cert_files,
    inspect_cached_admin_cert,
    validate_admin_cert_provider_config,
)
from nvflare.fuel.sec.step_ca_admin_cert import validate_step_ca_admin_cert_config
from nvflare.lighter.utils import cert_to_dict
from nvflare.private.fed.utils.identity_utils import get_cn_from_cert
from nvflare.tool.cli_session import resolve_startup_kit_info_for_args
from nvflare.tool.kit.kit_config import StartupKitConfigError

_CREDENTIAL_HINTS = {
    "cache_unreadable": "Check ownership and access to the local admin certificate cache.",
    "certificate_expired": "Renew the admin certificate or replace the static startup kit.",
    "certificate_missing": "Restore the admin certificate configured as client_cert in fed_admin.json.",
    "certificate_not_yet_valid": "Check the system clock and the certificate validity period.",
    "certificate_unreadable": "Use a PEM certificate chain for the admin client certificate.",
    "invalid_chain": "Check the project root CA, intermediate CA certificates, and their validity.",
    "invalid_identity": "Reissue the admin certificate for an admin identity with permitted usage.",
    "invalid_san": "Check the admin certificate for malformed, duplicate, or excess NVFlare study URI SANs.",
    "key_mismatch": "Use the admin client certificate with its matching private key.",
    "key_missing": "Restore the admin key configured as client_key in fed_admin.json.",
    "key_unreadable": "Use an unencrypted PEM private key for the admin client.",
    "provider_config_invalid": "Check admin_cert_provider and its renewal settings in fed_admin.json.",
    "provider_static_conflict": "Remove client_cert and client_key from the provider-backed fed_admin.json.",
    "root_ca_missing": "Restore the project root certificate configured as ca_cert in fed_admin.json.",
    "root_ca_unreadable": "Use a readable PEM certificate for the project root CA.",
    "step_ca_config_invalid": "Check the step_ca CA URL, provisioner, and command timeout in fed_admin.json.",
    "unsupported_key_type": "Use an RSA admin certificate and private key.",
}
_CACHE_PREREQUISITE_ISSUES = {
    "provider_config_invalid",
    "provider_static_conflict",
    "root_ca_missing",
    "root_ca_unreadable",
}
_CACHE_CLEAR_HINTS = {
    "cache_clear_failed": "Check cache directory ownership and permissions, then retry.",
    "cache_unsafe": "Use a regular local cache directory and lock file without symbolic or hard links.",
    "cache_unsupported": "Clear the cache on the POSIX system that obtained the certificate.",
    "provider_config_invalid": _CREDENTIAL_HINTS["provider_config_invalid"],
    "root_ca_unreadable": _CREDENTIAL_HINTS["root_ca_missing"],
}


class AuthCacheClearError(StartupKitConfigError):
    """The selected admin cache could not be cleared safely."""


def inspect_auth_status(args) -> dict:
    """Build a status report without starting an admin session or invoking a provider."""
    kit = resolve_startup_kit_info_for_args(args, for_inspection=True)
    config = _read_admin_config(kit["path"])
    renewal_window = None
    provider_config = config.get(AdminConfigKey.ADMIN_CERT_PROVIDER)
    provider = {"source": "static", "name": None, "configuration_issue": None}
    cert_path = config.get(AdminConfigKey.CLIENT_CERT) or None
    key_path = config.get(AdminConfigKey.CLIENT_KEY) or None
    root_path = config.get(AdminConfigKey.CA_CERT) or None

    if provider_config:
        provider, inspection, renewal_window = _inspect_provider(
            provider_config,
            root_path,
            bool(config.get(AdminConfigKey.CLIENT_CERT) or config.get(AdminConfigKey.CLIENT_KEY)),
        )
        cache = {"state": "not_checked" if inspection.issue in _CACHE_PREREQUISITE_ISSUES else inspection.state}
    else:
        cache = {"state": "not_applicable"}
        if cert_path and key_path and root_path:
            inspection = inspect_admin_cert_files(cert_path, key_path, root_path, require_provider_subject=False)
        else:
            issue = next(
                issue
                for path, issue in (
                    (cert_path, "certificate_missing"),
                    (key_path, "key_missing"),
                    (root_path, "root_ca_missing"),
                )
                if path is None
            )
            inspection = AdminCertInspection(state="missing", issue=issue)

    identity = {"username": None, "organization": None, "role": None}
    entitlements = None
    cert = inspection.cert
    if cert is not None and inspection.state in {"ready", "renewal_due"}:
        cert_identity = get_identity_info(cert_to_dict(cert))
        identity = {
            "username": get_cn_from_cert(cert),
            "organization": cert_identity[IdentityKey.ORG],
            "role": cert_identity[IdentityKey.ROLE],
        }
        entitlements = list(get_admin_study_entitlements(cert))

    return {
        "startup_kit": kit,
        "identity": identity,
        "study": {
            "selected": getattr(args, "study", None) or DEFAULT_STUDY,
            "certificate_entitlements": entitlements,
            "server_authorization": "not_checked",
        },
        "provider": provider,
        "certificate": _certificate_status(inspection, renewal_window),
        "cache": cache,
        "session": {
            "state": "not_tracked_by_cli",
            "expires_at": None,
            "detail": "Server session expiry is separate from certificate renewal and depends on session activity.",
        },
        "job_ca": {
            "state": "not_available_from_admin_kit",
            "detail": "Job CA validity requires access to the server startup kit.",
        },
        "revocation": {
            "idp_access": "not_checked" if provider_config else "not_applicable",
            "new_issuance": "IdP grant removal can block further issuance by the configured provider.",
            "existing_certificate": "IdP grant removal can leave a previously issued certificate usable until expiry.",
            "existing_session": "A session keeps its own certificate deadline and idle timeout.",
            "running_jobs": "Running jobs continue until completion, failure, or explicit abort.",
        },
    }


def clear_auth_cache(args) -> dict:
    """Clear credentials cached for the selected admin kit's provider configuration."""
    kit = resolve_startup_kit_info_for_args(args)
    config = _read_admin_config(kit["path"])
    provider_config = config.get(AdminConfigKey.ADMIN_CERT_PROVIDER)
    removed = 0
    state = "not_applicable"
    if provider_config:
        if config.get(AdminConfigKey.CLIENT_CERT) or config.get(AdminConfigKey.CLIENT_KEY):
            raise AuthCacheClearError(
                "The selected kit configures both a certificate provider and static credentials.",
                hint=_CREDENTIAL_HINTS["provider_static_conflict"],
            )
        root_path = config.get(AdminConfigKey.CA_CERT)
        if not root_path:
            raise AuthCacheClearError(
                "The selected provider kit has no configured project root certificate.",
                hint=_CREDENTIAL_HINTS["root_ca_missing"],
            )
        try:
            removed = clear_cached_admin_cert_files(provider_config, root_path)
        except AdminCertProviderError as ex:
            raise AuthCacheClearError(
                "Unable to clear the selected administrator credential cache.",
                hint=_CACHE_CLEAR_HINTS.get(ex.code, _CACHE_CLEAR_HINTS["cache_clear_failed"]),
            ) from None
        state = "cleared" if removed else "absent"

    return {
        "startup_kit": kit,
        "cache": {
            "state": state,
            "removed_entries": removed,
            "detail": (
                "Kits with the same provider configuration and project CA share this local cache."
                if provider_config
                else "The selected kit uses static admin credentials."
            ),
        },
        "lifecycle": {
            "detail": "Issued certificates, server sessions, running jobs, and IdP sessions follow their own lifecycles."
        },
    }


def _read_admin_config(kit_path: str) -> dict:
    config_file = Path(kit_path) / WorkspaceConstants.STARTUP_FOLDER_NAME / WorkspaceConstants.ADMIN_STARTUP_CONFIG
    try:
        workspace = Workspace(root_dir=kit_path, read_only=True)
        admin = secure_load_admin_config(workspace, load_handlers=False).get_admin_config()
    except Exception:
        raise StartupKitConfigError(
            f"Unable to load admin startup kit configuration: {config_file}",
            hint="Check the kit configuration, its signature, and any local resources configuration.",
        ) from None
    if not isinstance(admin, dict):
        raise StartupKitConfigError(f"Expected an admin configuration in {config_file}")
    return admin


def _inspect_provider(config, root_path: str | None, static_files_configured: bool) -> tuple:
    provider = {"source": "provider", "name": None, "configuration_issue": None}
    try:
        config = validate_admin_cert_provider_config(config)
    except ValueError:
        provider["configuration_issue"] = _issue("provider_config_invalid")
        return provider, AdminCertInspection(state="invalid", issue="provider_config_invalid"), None

    name = config[PROVIDER_KEY]
    provider["name"] = name if name in BUILTIN_ADMIN_CERT_PROVIDERS else "custom"
    renewal_window = get_admin_cert_renewal_window(config)
    if static_files_configured:
        provider["configuration_issue"] = _issue("provider_static_conflict")
        inspection = AdminCertInspection(state="invalid", issue="provider_static_conflict")
    elif not root_path:
        inspection = AdminCertInspection(state="missing", issue="root_ca_missing")
    else:
        inspection = inspect_cached_admin_cert(config, root_path)

    if name == "step_ca" and not provider["configuration_issue"]:
        try:
            validate_step_ca_admin_cert_config(config[PROVIDER_CONFIG_KEY])
        except ValueError:
            provider["configuration_issue"] = _issue("step_ca_config_invalid")
    return provider, inspection, renewal_window


def _certificate_status(inspection: AdminCertInspection, renewal_window: float | None) -> dict:
    cert = inspection.cert
    not_after = cert_time(cert, "not_valid_after") if cert is not None else None
    renew_after = None
    if cert is not None and renewal_window is not None:
        not_before = cert_time(cert, "not_valid_before")
        renew_after = datetime.fromtimestamp(
            max(not_before.timestamp(), not_after.timestamp() - renewal_window), timezone.utc
        )
    return {
        "state": inspection.state,
        "serial": hex(cert.serial_number) if cert is not None else None,
        "not_after": _format_time(not_after),
        "renew_after": _format_time(renew_after),
        "renewal_window_seconds": renewal_window,
        "issue": _issue(inspection.issue, inspection.detail),
    }


def _format_time(value: datetime | None) -> str | None:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z") if value is not None else None


def _issue(code: str | None, detail: str | None = None) -> dict | None:
    if code is None:
        return None
    issue = {"code": code, "hint": _CREDENTIAL_HINTS[code]}
    if detail:
        issue["detail"] = detail
    return issue
