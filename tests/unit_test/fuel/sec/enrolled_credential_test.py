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

"""What a holder of the enrollment CA key can and cannot make FLARE accept."""

import datetime

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import ExtendedKeyUsageOID

from nvflare.fuel.f3.cellnet.identity import CellIdentityResolver
from nvflare.fuel.sec.admin_cert import ENROLLMENT_CA_NAME, is_enrolled_credential, validate_admin_leaf_cert
from nvflare.fuel.sec.cert_uri import ADMIN_STUDY_URI_PREFIX
from nvflare.fuel.utils.admin_name_utils import new_admin_client_name
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, verify_cert_chain, x509_name
from nvflare.private.fed.utils.identity_utils import validate_identity_cert_usage
from nvflare.tool.github_enrollment.invite import _enrollment_ca

ALICE = "alice@users.noreply.github.com"


@pytest.fixture(scope="module")
def event():
    root_key, root_public = generate_keys()
    root = generate_cert(Identity("demo"), Identity("demo"), root_key, root_public, ca=True, valid_days=7)
    ca, ca_key = _enrollment_ca(root, root_key)
    return root, root_key, ca, ca_key


def _mint(issuer, issuer_key, name=ALICE, org="participants", role="lead", alt_name=None, ca=False, issuer_name=None):
    _, public_key = generate_keys()
    now = datetime.datetime.now(datetime.timezone.utc)
    builder = (
        x509.CertificateBuilder()
        .subject_name(x509_name(name, org, role))
        .issuer_name(x509_name(issuer_name) if issuer_name else issuer.subject)
        .public_key(public_key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(issuer.not_valid_after_utc)
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
    )
    if alt_name:
        builder = builder.add_extension(x509.SubjectAlternativeName([alt_name]), critical=False)
    return builder.sign(issuer_key, hashes.SHA256())


def _accepted_anywhere(cert, fqcn):
    """Run every identity gate; return the names of those that accept the certificate."""
    name = cert.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME)[0].value
    gates = {
        "admin": lambda: validate_admin_leaf_cert(cert),
        "challenge": lambda: validate_identity_cert_usage(cert, ExtendedKeyUsageOID.CLIENT_AUTH),
        "transport": lambda: CellIdentityResolver(local_fqcn="server").require_match(fqcn, name, "peer", cert),
    }
    accepted = []
    for gate, check in gates.items():
        try:
            check()
            accepted.append(gate)
        except ValueError:
            pass
    return accepted


def test_enrolled_lead_is_accepted_as_an_admin_session(event):
    root, _, ca, ca_key = event
    leaf = _mint(ca, ca_key)
    verify_cert_chain(leaf, [ca], root)
    assert is_enrolled_credential(leaf)
    assert _accepted_anywhere(leaf, new_admin_client_name()) == ["admin", "challenge", "transport"]


@pytest.mark.parametrize(
    "forged",
    [
        {"role": "project_admin"},
        {"role": "org_admin"},
        {"org": "hosts"},
        {"name": "organizer@example.org"},
        {"name": "site-1", "org": "hosts", "role": None},
        {"name": "server.example.org", "org": "hosts", "role": None},
        {"alt_name": x509.UniformResourceIdentifier(ADMIN_STUDY_URI_PREFIX + "demo/study/cancer")},
        {"ca": True},
    ],
)
def test_stolen_enrollment_key_cannot_mint_any_other_identity(event, forged):
    root, _, ca, ca_key = event
    leaf = _mint(ca, ca_key, **forged)
    verify_cert_chain(leaf, [ca], root)
    name = forged.get("name", ALICE)
    fqcn = new_admin_client_name() if "@" in name else name
    assert _accepted_anywhere(leaf, fqcn) == []


@pytest.mark.parametrize("issuer_name", ["NVFlare-Enrollment-CA", "  nvflare-enrollment-ca ", "NVFLARE-ENROLLMENT-CA"])
def test_issuer_name_variants_a_tls_stack_accepts_stay_restricted(event, issuer_name):
    _, _, ca, ca_key = event
    leaf = _mint(ca, ca_key, name="site-1", org="hosts", role=None, issuer_name=issuer_name)
    assert is_enrolled_credential(leaf)
    assert _accepted_anywhere(leaf, "site-1") == []


def test_enrolled_lead_cannot_claim_a_site_cell(event):
    _, _, ca, ca_key = event
    leaf = _mint(ca, ca_key)
    with pytest.raises(ValueError, match="requires identity 'site-1'"):
        CellIdentityResolver(local_fqcn="server").require_match("site-1", ALICE, "peer", leaf)


def test_self_issued_intermediate_inherits_the_restriction(event):
    root, _, ca, ca_key = event
    rogue_key, rogue_public = generate_keys()
    rogue_ca = generate_cert(Identity(ENROLLMENT_CA_NAME), ca.subject, ca_key, rogue_public, ca=True)
    leaf = _mint(rogue_ca, rogue_key, role="project_admin")
    assert _accepted_anywhere(leaf, new_admin_client_name()) == []


def test_root_issued_identities_are_unaffected(event):
    root, root_key, _, _ = event
    admin = _mint(root, root_key, name="organizer@example.org", org="hosts", role="project_admin")
    assert not is_enrolled_credential(admin)
    assert _accepted_anywhere(admin, new_admin_client_name()) == ["admin", "challenge", "transport"]
