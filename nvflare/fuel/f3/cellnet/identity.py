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

import os
from typing import List, Optional

from cryptography import x509
from cryptography.x509.oid import NameOID

from nvflare.apis.fl_constant import ConnectionSecurity
from nvflare.apis.job_def import is_valid_job_id
from nvflare.fuel.f3.cellnet.fqcn import CLIENT_API_ATTACH_LEAF_PREFIX, FQCN
from nvflare.fuel.f3.drivers.connector_info import Mode
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import SECURE_SCHEMES
from nvflare.fuel.sec.admin_cert import check_enrolled_credential
from nvflare.fuel.sec.cert_uri import CELL_URI_KIND, JOB_URI_KIND, cert_uri_values
from nvflare.fuel.utils.admin_name_utils import is_valid_admin_client_name
from nvflare.fuel.utils.argument_utils import str2bool
from nvflare.lighter.constants import ProvFileName
from nvflare.lighter.utils import load_crt_chain
from nvflare.private.fed.utils.job_cert_utils import job_cell_scopes

ADMIN_LISTENER_KEY = "admin_listener"


def get_param(params: dict, key: DriverParams, default=None):
    if not params:
        return default

    value = params.get(key.value, None)
    if value is None:
        value = params.get(key, default)
    return value


def cell_scopes(cert: x509.Certificate) -> List[str]:
    """FQCNs a certificate is restricted to, each with its descendants; empty means unrestricted."""
    return cert_uri_values(cert, CELL_URI_KIND)


def _ca_name(name: x509.Name):
    """Conservative issuer-role comparison for TLS-validated certificates, not a trust check."""
    result = []
    for rdn in name.rdns:
        attributes = []
        for attr in rdn:
            value = attr.value
            if isinstance(value, str):
                # OpenSSL interprets these legacy ASN.1 strings as Latin-1; PyCA exposes UTF-8.
                if attr._type.name in ("T61String", "IA5String", "VisibleString"):
                    value = value.encode("utf-8").decode("latin1")
                value = b" ".join(value.encode("utf-8").lower().split())
            attributes.append((attr.oid.dotted_string, value))
        result.append(tuple(sorted(attributes)))
    return tuple(result)


def is_job_scoped_cert(cert: x509.Certificate, scopes: List[str]) -> bool:
    """True if the cert names exactly one valid job and every scope is one of that job's cells."""
    job_ids = cert_uri_values(cert, JOB_URI_KIND)
    if len(job_ids) != 1 or not is_valid_job_id(job_ids[0]) or not scopes:
        return False

    for scope in scopes:
        scope = FQCN.normalize(scope)
        parts = FQCN.split(scope)
        if len(parts) < 2 or scope not in job_cell_scopes(FQCN.join(parts[:-1]), job_ids[0]):
            return False
    return True


def load_job_ca_cert(root_cert_path: str) -> Optional[x509.Certificate]:
    """The job CA certificate provisioned next to the root CA, if this site has one (the server does)."""
    if not root_cert_path:
        return None

    path = os.path.join(os.path.dirname(root_cert_path), ProvFileName.JOB_CA_CERT)
    if not os.path.isfile(path):
        return None

    try:
        cert = load_crt_chain(path)[0]
        basic_constraints = cert.extensions.get_extension_for_class(x509.BasicConstraints)
        if not basic_constraints.critical or not basic_constraints.value.ca or basic_constraints.value.path_length != 0:
            raise ValueError("job CA requires critical CA:TRUE/pathlen:0")
        return cert
    except (ValueError, x509.ExtensionNotFound) as ex:
        raise ValueError(f"invalid job CA certificate {path}: {ex}") from ex


def fqcn_in_scopes(fqcn: str, scopes: List[str]) -> bool:
    fqcn = FQCN.normalize(fqcn)
    return any(fqcn == scope or FQCN.is_ancestor(scope, fqcn) for scope in scopes)


def is_mtls_connection(params: dict) -> bool:
    if not params:
        return False

    scheme = get_param(params, DriverParams.SCHEME)
    secure = str2bool(get_param(params, DriverParams.SECURE, False))
    if scheme not in SECURE_SCHEMES and not secure:
        return False

    conn_security = get_param(params, DriverParams.CONNECTION_SECURITY, ConnectionSecurity.MTLS)
    return conn_security == ConnectionSecurity.MTLS


def is_passive_mtls_connection(connection) -> bool:
    return connection.connector.mode == Mode.PASSIVE and is_mtls_connection(connection.connector.params)


def is_mtls_config(credentials: dict, secure: bool) -> bool:
    if not secure:
        return False

    conn_security = get_param(credentials, DriverParams.CONNECTION_SECURITY, ConnectionSecurity.MTLS)
    return conn_security == ConnectionSecurity.MTLS


def is_unverified_inbound_connection(connection) -> bool:
    """Whether a listener accepted a connection without authenticating its peer."""
    return bool(
        connection and connection.connector.mode == Mode.PASSIVE and not is_mtls_connection(connection.connector.params)
    )


def is_admin_listener(params: dict) -> bool:
    if not params:
        return False

    return str2bool(params.get(ADMIN_LISTENER_KEY, False))


def get_cert_common_name(cert: x509.Certificate) -> Optional[str]:
    attrs = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    return attrs[0].value if attrs else None


def get_cert_common_name_from_pem(cert_bytes: bytes) -> Optional[str]:
    if not cert_bytes:
        return None

    cert = x509.load_pem_x509_certificate(cert_bytes)
    return get_cert_common_name(cert)


def get_cert_common_name_from_file(cert_path: str) -> Optional[str]:
    if not cert_path:
        return None

    with open(cert_path, "rb") as f:
        return get_cert_common_name_from_pem(f.read())


class CellIdentityResolver:
    def __init__(
        self,
        local_fqcn: str = "",
        prefix_identity_map: dict = None,
        exact_identity_map: dict = None,
        job_ca_cert: Optional[x509.Certificate] = None,
    ):
        self.local_fqcn = FQCN.normalize(local_fqcn) if local_fqcn else ""
        self.prefix_identity_map = self._normalize_map(prefix_identity_map)
        self.exact_identity_map = self._normalize_map(exact_identity_map)
        self.job_ca_cert = job_ca_cert

    @staticmethod
    def _normalize_map(identity_map: dict = None):
        result = {}
        if not identity_map:
            return result

        for fqcn, identity in identity_map.items():
            if fqcn and identity:
                result[FQCN.normalize(fqcn)] = identity
        return result

    @staticmethod
    def _is_descendant(fqcn: str, prefix: str) -> bool:
        return fqcn.startswith(prefix + ".")

    def _is_local_descendant_with_ancestor_prefix(self, fqcn: str, prefix: str) -> bool:
        return (
            self.local_fqcn
            and self._is_descendant(fqcn, self.local_fqcn)
            and self._is_descendant(self.local_fqcn, prefix)
        )

    def _resolve_local_child_identity(self, fqcn: str) -> Optional[str]:
        if not self.local_fqcn or not self._is_descendant(fqcn, self.local_fqcn):
            return None

        # A child connected through this local cell normally authenticates with
        # the next FQCN segment's certificate. Example: relay-a.site-1 -> site-1.
        child_suffix = fqcn[len(self.local_fqcn) + 1 :]
        parts = FQCN.split(child_suffix)
        return parts[0] if parts else None

    def resolve(self, fqcn: str) -> Optional[str]:
        if not fqcn:
            return None

        fqcn = FQCN.normalize(fqcn)
        identity = self.exact_identity_map.get(fqcn)
        if identity:
            return identity

        parts = FQCN.split(fqcn)
        leaf = parts[-1]
        for i in range(len(parts), 0, -1):
            prefix = FQCN.join(parts[:i])
            if self._is_local_descendant_with_ancestor_prefix(fqcn, prefix):
                continue

            identity = self.prefix_identity_map.get(prefix)
            if identity:
                return identity

        # Network Attach trainers are children of the stable site CP and use
        # that site's provisioned certificate. The dynamic CJ is a sibling and
        # remains the application-level task/result boundary.
        if len(parts) > 1 and leaf.startswith(CLIENT_API_ATTACH_LEAF_PREFIX):
            return self.resolve(FQCN.join(parts[:-1]))

        identity = self._resolve_local_child_identity(fqcn)
        if identity:
            return identity

        return parts[0] if parts else fqcn

    def require_match(self, fqcn: str, peer_cn: str, peer_desc: str, peer_cert: Optional[x509.Certificate] = None):
        expected_cn = self.resolve(fqcn)
        if not expected_cn:
            raise ValueError(f"{peer_desc} claimed endpoint '{fqcn}' does not resolve to an expected identity")

        if not peer_cn or peer_cn == "N/A":
            raise ValueError(f"{peer_desc} does not have an authenticated mTLS peer common name")

        # A certificate may restrict which cells it can claim (see cell_scopes).
        if peer_cert is not None:
            check_enrolled_credential(peer_cert)
            scopes = cell_scopes(peer_cert)
            # pathlen:0 permits only self-issued intermediates, which retain the job CA's name.
            # Match the issuer role rather than the signing key so key rollover cannot bypass it.
            if (
                self.job_ca_cert is not None
                and _ca_name(peer_cert.issuer) == _ca_name(self.job_ca_cert.subject)
                and (
                    not is_job_scoped_cert(peer_cert, scopes)
                    or any(self.resolve(FQCN.get_parent(scope)) != peer_cn for scope in scopes)
                )
            ):
                raise ValueError(f"{peer_desc} authenticated with a job-CA-issued certificate without job cell scopes")
            if scopes and not fqcn_in_scopes(fqcn, scopes):
                raise ValueError(
                    f"{peer_desc} authenticated with a certificate restricted to cells {scopes} "
                    f"but claimed endpoint '{fqcn}' is outside that scope"
                )

        # Admin client cell names are per-session random IDs; the authenticated user is the cert CN.
        if is_valid_admin_client_name(fqcn):
            return

        if peer_cn != expected_cn:
            raise ValueError(
                f"{peer_desc} authenticated as '{peer_cn}' but claimed endpoint '{fqcn}' "
                f"requires identity '{expected_cn}'"
            )
