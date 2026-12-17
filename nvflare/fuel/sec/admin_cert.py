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

import re
from datetime import timezone

from cryptography import x509
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from nvflare.fuel.sec.cert_uri import (
    CA_URI_KIND,
    JOB_CA_URI_VALUE,
    JOB_URI_KIND,
    NVFLARE_CERT_URI_ROOT,
    cert_uri_values,
    parse_admin_study_uri,
)

ADMIN_CERT_PLACEHOLDER_CN = "nvflare-admin"
MAX_ADMIN_STUDIES = 64

ENROLLMENT_CA_NAME = "nvflare-enrollment-ca"
ENROLLED_ORG = "participants"
ENROLLED_ROLE = "lead"
ENROLLED_NAME_PATTERN = r"[a-z0-9_-]+@users\.noreply\.github\.com"


class AdminCertValidationError(ValueError):
    """Raised when an admin certificate is not acceptable to a FLARE relying party."""


def get_admin_study_entitlements(cert: x509.Certificate) -> tuple[str, ...]:
    """Return studies from FLARE URI SANs; project labels do not scope authorization."""
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return ()
    except Exception as ex:
        raise AdminCertValidationError("invalid admin study entitlements: unreadable subjectAltName") from ex

    studies = []
    for uri in san.get_values_for_type(x509.UniformResourceIdentifier):
        if not uri.startswith(NVFLARE_CERT_URI_ROOT):
            continue
        try:
            studies.append(parse_admin_study_uri(uri))
        except ValueError as ex:
            raise AdminCertValidationError(f"invalid admin study entitlements: {ex}") from ex

    if len(studies) > MAX_ADMIN_STUDIES:
        _invalid_entitlements("too many studies")
    if len(studies) != len(set(studies)):
        _invalid_entitlements("duplicate study name")
    return tuple(studies)


def _invalid_entitlements(reason: str):
    raise AdminCertValidationError(f"invalid admin study entitlements: {reason}")


def reject_job_credential(cert: x509.Certificate, intermediate_certs=None):
    """Reject runtime job credentials for site identity and job package signing."""
    if cert_uri_values(cert, JOB_URI_KIND):
        raise AdminCertValidationError("job-scoped certificate cannot be used to assert site identity or sign jobs")
    # A job CA key can mint a leaf without a job URI; its issuer-signed CA marker remains authoritative.
    for chain_cert in (cert, *(intermediate_certs or ())):
        if JOB_CA_URI_VALUE in cert_uri_values(chain_cert, CA_URI_KIND):
            raise AdminCertValidationError("certificate issued by the job CA cannot assert site identity or sign jobs")


def is_enrolled_credential(cert: x509.Certificate) -> bool:
    """True if the certificate was issued by the enrollment CA.

    Chain validation forces a leaf's issuer name to equal its signing CA's subject, and pathlen:0
    leaves the enrollment CA only self-issued intermediates, which keep that name. TLS stacks compare
    names ignoring case and whitespace runs, so the name is matched the same way.
    """
    return any(
        " ".join(str(attr.value).split()).lower() == ENROLLMENT_CA_NAME
        for attr in cert.issuer.get_attributes_for_oid(NameOID.COMMON_NAME)
    )


def check_enrolled_credential(cert: x509.Certificate):
    """Restrict the enrollment CA, whose key an external signer holds, to enrolled lead users."""
    if not is_enrolled_credential(cert):
        return
    names = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)
    name = names[0].value if len(names) == 1 else ""
    enrolled_subject = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, name or ADMIN_CERT_PLACEHOLDER_CN),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, ENROLLED_ORG),
            x509.NameAttribute(NameOID.UNSTRUCTURED_NAME, ENROLLED_ROLE),
        ]
    )
    try:
        cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
        has_alt_names = True
    except x509.ExtensionNotFound:
        has_alt_names = False
    if not re.fullmatch(ENROLLED_NAME_PATTERN, name) or cert.subject != enrolled_subject or has_alt_names:
        raise AdminCertValidationError(
            f"the enrollment CA may only issue {ENROLLED_ROLE} users in the {ENROLLED_ORG} organization"
        )
    _reject_ca_leaf(cert)


def admin_cert_expiry(cert: x509.Certificate) -> float:
    expiry = getattr(cert, "not_valid_after_utc", None)
    if expiry is None:
        expiry = cert.not_valid_after.replace(tzinfo=timezone.utc)
    return expiry.timestamp()


def validate_admin_leaf_cert(cert: x509.Certificate, reject_placeholder_cn: bool = True):
    """Validate the security-sensitive properties of a FLARE admin leaf certificate.

    Legacy FLARE leaf certs may omit KeyUsage and EKU. Treat absent extensions
    as unrestricted for compatibility, but enforce admin-client usage
    constraints when the issuer includes them. Organization and role are
    optional authorization attributes: authentication must not require them or
    constrain roles to a built-in list because authorization policy supports
    custom roles.
    """
    common_name = _require_subject_attr(cert, NameOID.COMMON_NAME, "commonName")
    if reject_placeholder_cn and common_name == ADMIN_CERT_PLACEHOLDER_CN:
        raise AdminCertValidationError("admin certificate commonName must be a real admin identity")

    _reject_ca_leaf(cert)
    _validate_key_usage(cert)
    _validate_extended_key_usage(cert)
    check_enrolled_credential(cert)


def _require_subject_attr(cert: x509.Certificate, oid, field_name: str) -> str:
    attrs = cert.subject.get_attributes_for_oid(oid)
    value = attrs[0].value if attrs else ""
    if not value:
        raise AdminCertValidationError(f"admin certificate missing subject {field_name}")
    return value


def _reject_ca_leaf(cert: x509.Certificate):
    try:
        basic_constraints = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
    except x509.ExtensionNotFound:
        return
    if basic_constraints.ca:
        raise AdminCertValidationError("admin certificate must not be a CA certificate")


def _validate_key_usage(cert: x509.Certificate):
    try:
        key_usage = cert.extensions.get_extension_for_class(x509.KeyUsage).value
    except x509.ExtensionNotFound:
        return
    if not key_usage.digital_signature:
        raise AdminCertValidationError("admin certificate keyUsage must allow digitalSignature")


def _validate_extended_key_usage(cert: x509.Certificate):
    try:
        extended_key_usage = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    except x509.ExtensionNotFound:
        return
    if ExtendedKeyUsageOID.CLIENT_AUTH not in extended_key_usage:
        raise AdminCertValidationError("admin certificate extendedKeyUsage must allow clientAuth")
