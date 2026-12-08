# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from cryptography import x509

from nvflare.fuel.sec.admin_cert_provider import validate_admin_cert_provider_config
from nvflare.fuel.sec.step_ca_admin_cert import validate_step_ca_admin_cert_config
from nvflare.lighter.utils import load_crt

from .check_rule import CHECK_PASSED, CheckResult, CheckRule, check_credential_file, check_identity_files
from .client_package_checker import ClientPackageChecker
from .package_checker import CheckStatus
from .utils import NVFlareConfig, NVFlareRole


class CheckAdminCredentials(CheckRule):
    def __init__(self):
        super().__init__("Check administrator credentials", credential_check=True)

    def __call__(self, package_path, data=None):
        kit = Path(package_path)
        startup = Path("startup")
        config_file = startup / NVFlareConfig.ADMIN
        solution = "Correct the administrator credential configuration in the startup kit."
        try:
            admin = json.loads((kit / config_file).read_text())["admin"]
        except (OSError, ValueError, KeyError, TypeError):
            admin = None
        if not isinstance(admin, dict):
            return CheckResult(f"{config_file}: cannot read admin configuration", solution, code="PKI_CONFIG_INVALID")

        provider_config = admin.get("admin_cert_provider")
        if not provider_config:
            fields = ("ca_cert", "client_cert", "client_key")
            return check_identity_files(kit, config_file, admin, fields, NVFlareRole.ADMIN, solution)

        root_name = admin.get("ca_cert")
        if not isinstance(root_name, str) or not root_name:
            return CheckResult(f"{config_file} needs a path for ca_cert", solution, code="PKI_CONFIG_INVALID")
        root_path = startup / root_name

        if admin.get("client_cert") or admin.get("client_key"):
            return CheckResult(
                f"{config_file}: omit client_cert and client_key when admin_cert_provider is configured",
                solution,
                code="PKI_CONFIG_INVALID",
            )
        try:
            provider_config = validate_admin_cert_provider_config(provider_config)
            if provider_config["provider"] == "step_ca":
                step_ca_config = validate_step_ca_admin_cert_config(provider_config["provider_config"])
                step_bin = str(step_ca_config.get("step_bin") or "step")
                if not shutil.which(step_bin):
                    return CheckResult(
                        f"{config_file}: step CLI is not available",
                        "Install step or correct admin_cert_provider.provider_config.step_bin.",
                        code="CERTIFICATE_PROVIDER_UNAVAILABLE",
                    )
        except ValueError as e:
            reason = str(e)
            if "must be a built-in provider name or module:function path" in reason:
                reason = "admin_cert_provider.provider must be a built-in name or module:function path"
            return CheckResult(f"{config_file}: {reason}", solution, code="PKI_CONFIG_INVALID")

        result = check_credential_file(kit, root_path, load_crt, "Install the configured project root CA certificate.")
        if result.code:
            return result
        root_cert = result.data
        now = datetime.now(timezone.utc)
        if now > root_cert.not_valid_after_utc:
            return CheckResult(
                f"{root_path} expired at {root_cert.not_valid_after_utc}",
                "Install the current project root CA certificate.",
                code="CERTIFICATE_EXPIRED",
            )
        if now < root_cert.not_valid_before_utc:
            return CheckResult(
                f"{root_path} is not valid until {root_cert.not_valid_before_utc}",
                "Check the system clock and install the current project root CA certificate.",
                code="CERTIFICATE_NOT_YET_VALID",
            )
        try:
            constraints = root_cert.extensions.get_extension_for_class(x509.BasicConstraints)
            usage = root_cert.extensions.get_extension_for_class(x509.KeyUsage)
            is_signing_ca = constraints.critical and constraints.value.ca and usage.value.key_cert_sign
        except (ValueError, x509.ExtensionNotFound, x509.DuplicateExtension):
            is_signing_ca = False
        if not is_signing_ca:
            return CheckResult(
                f"{root_path}: project trust certificate requires CA signing authority",
                "Install a project CA certificate with critical CA BasicConstraints and keyCertSign.",
                code="CERTIFICATE_CA_INVALID",
            )
        return CheckResult(
            CHECK_PASSED,
            "Run an interactive login to verify certificate issuance.",
            code="CERTIFICATE_ISSUANCE_NOT_CHECKED",
        )


class NVFlareConsolePackageChecker(ClientPackageChecker):
    NVF_CONFIG = NVFlareConfig.ADMIN
    NVF_ROLE = NVFlareRole.ADMIN

    def init_rules(self, package_path):
        super().init_rules(package_path)
        self.rules = [[CheckAdminCredentials(), *self.rules]]

    def get_dry_run_command(self) -> str:
        return os.path.join(self.package_path, "startup", "fl_admin.sh")

    def get_dry_run_inputs(self):
        return os.path.basename(os.path.normpath(self.package_path))

    def check_dry_run(self) -> CheckStatus:
        startup = os.path.join(self.package_path, "startup")
        try:
            with open(os.path.join(startup, NVFlareConfig.ADMIN), "r") as f:
                config = json.load(f)
        except (OSError, json.JSONDecodeError):
            return super().check_dry_run()
        if config.get("admin", {}).get("admin_cert_provider"):
            self.add_report(
                "Check dry run",
                "SKIPPED",
                "Certificate acquisition requires interactive login; run an NVFlare command to test it.",
            )
            return CheckStatus.PASS
        return super().check_dry_run()
