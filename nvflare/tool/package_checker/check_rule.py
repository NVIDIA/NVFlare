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
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID
from cryptography.x509.verification import VerificationError

from nvflare.apis.fl_constant import SecureTrainConst
from nvflare.fuel.sec.admin_cert import AdminCertValidationError, get_admin_study_entitlements, validate_admin_leaf_cert
from nvflare.fuel.sec.cert_uri import CertURIValidationError
from nvflare.lighter.utils import load_crt, load_crt_chain, load_private_key_file, verify_cert_chain
from nvflare.private.fed.utils.identity_utils import validate_identity_cert_usage
from nvflare.private.fed.utils.job_cert_utils import JobCertError, load_job_cert_issuer
from nvflare.tool.package_checker.utils import (
    SUPPORTED_SCHEMES,
    NVFlareConfig,
    NVFlareRole,
    check_grpc_server_running,
    check_socket_server_running,
    get_communication_scheme,
    try_bind_address,
    try_write_dir,
)

CHECK_PASSED = "PASSED"


class CheckResult:
    def __init__(self, problem="", solution="", data=None, code=None):
        self.problem = problem
        self.solution = solution
        self.data = data
        self.code = code


class CheckRule(ABC):
    def __init__(self, name: str, required: bool = True, credential_check: bool = False):
        """Creates a CheckRule.

        Args:
            name (str): name of the rule
            required (bool): whether this rule is required to pass.
            credential_check (bool): whether this is a local check for PKI doctor.
        """
        self.name = name
        self.required = required
        self.credential_check = credential_check

    @abstractmethod
    def __call__(self, package_path: str, data) -> CheckResult:
        """Returns problem and solution.

        Returns:
            A "CheckResult".
        """
        pass


def check_credential_file(kit, path, loader, solution):
    try:
        return CheckResult(CHECK_PASSED, "N/A", data=loader(kit / path))
    except FileNotFoundError:
        return CheckResult(f"{path}: No such file", solution, code="CREDENTIAL_FILE_MISSING")
    except OSError as e:
        return CheckResult(f"{path}: {e.strerror}", solution, code="CREDENTIAL_FILE_UNREADABLE")
    except (TypeError, ValueError, UnsupportedAlgorithm):
        return CheckResult(f"{path}: cannot load PEM material", solution, code="CREDENTIAL_FILE_INVALID")


def check_identity_files(kit, config_file, config, fields, role, solution):
    material = []
    for field, loader in zip(fields, (load_crt, load_crt_chain, load_private_key_file)):
        filename = config.get(field)
        if not isinstance(filename, str) or not filename:
            return CheckResult(f"{config_file} needs a path for {field}", solution, code="PKI_CONFIG_INVALID")
        path = config_file.parent / filename
        result = check_credential_file(kit, path, loader, solution)
        if result.code:
            return result
        material.append((path, result.data))
    (ca_path, root), (cert_path, chain), (key_path, key) = material
    leaf, *intermediates = chain
    public_key = leaf.public_key()
    # Startup-kit identities use RSA-PSS challenges independently of transport security.
    if not (isinstance(key, rsa.RSAPrivateKey) and isinstance(public_key, rsa.RSAPublicKey)):
        return CheckResult(
            f"{cert_path} and {key_path} must use RSA for {role} authentication",
            "Install an RSA identity certificate and its matching private key.",
            code="CREDENTIAL_KEY_TYPE_UNSUPPORTED",
        )
    if key.public_key() != public_key:
        return CheckResult(
            f"{key_path} does not match the public key in {cert_path}", solution, code="CREDENTIAL_KEY_MISMATCH"
        )

    now = datetime.now(timezone.utc)
    if now > leaf.not_valid_after_utc:
        return CheckResult(f"{cert_path} expired at {leaf.not_valid_after_utc}", solution, code="CERTIFICATE_EXPIRED")
    if now < leaf.not_valid_before_utc:
        return CheckResult(
            f"{cert_path} is not valid until {leaf.not_valid_before_utc}", solution, code="CERTIFICATE_NOT_YET_VALID"
        )
    try:
        verify_cert_chain(leaf, intermediates, root, now)
    except (VerificationError, ValueError):
        return CheckResult(
            f"{cert_path} failed chain validation against {ca_path}", solution, code="CERTIFICATE_CHAIN_INVALID"
        )

    if role == NVFlareRole.ADMIN:
        try:
            validate_admin_leaf_cert(leaf)
        except AdminCertValidationError as e:
            return CheckResult(f"{cert_path}: {e}", solution, code="ADMIN_CERTIFICATE_IDENTITY_INVALID")
        try:
            get_admin_study_entitlements(leaf)
        except AdminCertValidationError as e:
            return CheckResult(
                f"{cert_path}: {e}", "Correct the study URI SANs and reissue the certificate.", code="INVALID_SAN"
            )

    usage = "serverAuth" if role == NVFlareRole.SERVER else "clientAuth"
    purpose = ExtendedKeyUsageOID.SERVER_AUTH if role == NVFlareRole.SERVER else ExtendedKeyUsageOID.CLIENT_AUTH
    try:
        validate_identity_cert_usage(leaf, purpose, intermediates)
    except CertURIValidationError as e:
        return CheckResult(f"{cert_path}: {e}", solution, code="INVALID_SAN")
    except ValueError as e:
        return CheckResult(f"{cert_path} cannot be used for {usage}: {e}", solution, code="CERTIFICATE_USAGE_INVALID")
    return CheckResult(CHECK_PASSED, "N/A")


class CheckEndpointCredentials(CheckRule):
    def __init__(self, role: str):
        super().__init__("Check endpoint credentials", credential_check=True)
        self.role = role

    def __call__(self, package_path, data=None):
        startup = Path("startup")
        kit = Path(package_path)
        is_server = self.role == NVFlareRole.SERVER
        config_file = startup / (NVFlareConfig.SERVER if is_server else NVFlareConfig.CLIENT)
        solution = "Install the configured endpoint certificate chain, matching key, and project root CA."

        try:
            config = json.loads((kit / config_file).read_text())
            config = config["servers"][0] if is_server else config["client"]
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            config = None
        if not isinstance(config, dict):
            return CheckResult(
                f"{config_file}: cannot read {self.role} configuration",
                "Correct the startup configuration or re-provision the package.",
                code="PKI_CONFIG_INVALID",
            )

        fields = (SecureTrainConst.SSL_ROOT_CERT, SecureTrainConst.SSL_CERT, SecureTrainConst.PRIVATE_KEY)
        return check_identity_files(kit, config_file, config, fields, self.role, solution)


class CheckJobCA(CheckRule):
    def __init__(self):
        super().__init__("Check job CA for secure job signing", required=False, credential_check=True)

    def __call__(self, package_path, data=None):
        startup = Path(package_path) / "startup"
        try:
            load_job_cert_issuer(str(startup))
        except JobCertError as e:
            return CheckResult(
                f"{startup}: {e}",
                "Install an approved job CA and matching key before deploying secure jobs.",
                code="JOB_CA_UNAVAILABLE",
            )
        return CheckResult(CHECK_PASSED, "N/A", code="JOB_CA_READY")


class CheckAddressBinding(CheckRule):
    def __init__(self, name: str, get_host_and_port_from_package):
        super().__init__(name)
        self.get_host_and_port_from_package = get_host_and_port_from_package

    def __call__(self, package_path, data=None):
        host, port = self.get_host_and_port_from_package(package_path)
        e = try_bind_address(host, port)
        if e:
            return CheckResult(
                f"Can't bind to address ({host}:{port}): {e}",
                "Please check the DNS and port.",
            )
        return CheckResult(CHECK_PASSED, "N/A")


class CheckWriting(CheckRule):
    def __init__(self, name: str, get_filename_from_package):
        super().__init__(name)
        self.get_filename_from_package = get_filename_from_package

    def __call__(self, package_path, data=None):
        path_to_write = self.get_filename_from_package(package_path)
        e = None
        if path_to_write:
            e = try_write_dir(path_to_write)
        if e:
            return CheckResult(
                f"Can't write to {path_to_write}: {e}.",
                "Please check the user permission.",
            )
        return CheckResult(CHECK_PASSED, "N/A")


class CheckServerAvailable(CheckRule):
    def __init__(self, name: str, role: str):
        """Initialize server availability checker.

        This rule automatically detects the communication scheme (GRPC, HTTP, etc.)
        and uses the appropriate method to check server connectivity.

        Args:
            name: Name of the check rule
            role: Role of the entity performing the check (server/client/admin)
        """
        super().__init__(name)
        if role not in [NVFlareRole.SERVER, NVFlareRole.CLIENT, NVFlareRole.ADMIN]:
            raise RuntimeError(f"role {role} is not supported.")
        self.role = role

    def __call__(self, package_path, data):
        """Check if server is available and accessible.

        Args:
            package_path: Path to the package directory
            data: Additional data (unused)

        Returns:
            CheckResult indicating success or failure
        """
        startup = os.path.join(package_path, "startup")
        if self.role == NVFlareRole.SERVER:
            nvf_config = NVFlareConfig.SERVER
        elif self.role == NVFlareRole.CLIENT:
            nvf_config = NVFlareConfig.CLIENT
        else:
            nvf_config = NVFlareConfig.ADMIN

        fed_config_file = os.path.join(startup, nvf_config)
        with open(fed_config_file, "r") as f:
            fed_config = json.load(f)

        # Admin has a different config structure - handle separately
        if self.role == NVFlareRole.ADMIN:
            admin = fed_config["admin"]
            host = admin["host"]
            port = admin["port"]
            scheme = admin.get("scheme", "grpc")
            uses_admin_cert_provider = bool(admin.get("admin_cert_provider"))
        else:
            # For client/server, the FL server endpoint is in servers[0].service.target
            servers = fed_config.get("servers", [])
            if not servers:
                return CheckResult(
                    f"No servers defined in {nvf_config}",
                    "Please re-provision the package.",
                )
            service = servers[0].get("service", {})
            target = service.get("target")
            if not target:
                return CheckResult(
                    f"Missing servers[0].service.target in {nvf_config}",
                    "Please re-provision the package.",
                )
            host, port = target.split(":")[0], int(target.split(":")[1])
            scheme = get_communication_scheme(package_path, nvf_config, default_scheme="grpc")
            uses_admin_cert_provider = False

        if scheme not in SUPPORTED_SCHEMES:
            return CheckResult(
                f"Unsupported communication scheme: {scheme}",
                f"Scheme '{scheme}' is not supported for connectivity check.",
            )

        # Check connectivity based on the communication scheme
        if uses_admin_cert_provider:
            # Preflight must not trigger interactive SSO. A TCP connection proves
            # endpoint reachability; the real command validates mTLS after login.
            server_running = check_socket_server_running(
                startup=startup, host=host, port=int(port), scheme="tcp", tcp_only=True
            )
        elif scheme in ["grpc", "agrpc"]:
            server_running = check_grpc_server_running(startup=startup, host=host, port=int(port))
        else:
            server_running = check_socket_server_running(startup=startup, host=host, port=int(port), scheme=scheme)

        if not server_running:
            probe = "TCP reachability" if uses_admin_cert_provider else scheme
            return CheckResult(
                f"Can't connect to {scheme} server ({host}:{port}) using {probe}",
                "Please check if server is up.",
            )

        return CheckResult(CHECK_PASSED, "N/A")
