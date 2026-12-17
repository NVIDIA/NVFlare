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

import base64

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.serialization import Encoding

from nvflare.fuel.sec import admin_cert
from nvflare.lighter.utils import (
    Identity,
    generate_cert,
    generate_keys,
    serialize_cert,
    serialize_pri_key,
    verify_cert_chain,
    x509_name,
)
from nvflare.tool.github_enrollment import signer
from nvflare.tool.github_enrollment.invite import _enrollment_ca

ALICE = "alice@users.noreply.github.com"
PROFILE = {"protocol": signer.PROTOCOL, "repository_id": 1}


def _request(name=ALICE, org="participants", role="lead", extension=False):
    key, _ = generate_keys()
    builder = x509.CertificateSigningRequestBuilder().subject_name(x509_name(name, org, role))
    if extension:
        builder = builder.add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
    return builder.sign(key, hashes.SHA256()).public_bytes(Encoding.DER)


@pytest.fixture
def event():
    return {
        "action": "opened",
        "repository": {"id": 1},
        "sender": {"id": 42},
        "issue": {"user": {"id": 42, "login": "Alice", "type": "User"}, "title": "NVFlare enrollment", "body": ""},
    }


def test_signer_and_runtime_agree_on_the_enrolled_identity():
    assert (signer.CA_NAME, signer.ORG, signer.ROLE) == (
        admin_cert.ENROLLMENT_CA_NAME,
        admin_cert.ENROLLED_ORG,
        admin_cert.ENROLLED_ROLE,
    )


def test_issues_a_chain_the_runtime_accepts_as_an_enrolled_lead(event):
    root_key, root_public = generate_keys()
    root = generate_cert(Identity("demo"), Identity("demo"), root_key, root_public, ca=True, valid_days=7)
    ca, ca_key = _enrollment_ca(root, root_key)
    profile = dict(PROFILE, enrollment_ca=serialize_cert(ca).decode())
    event["issue"]["body"] = base64.b64encode(_request()).decode()

    leaf, issuer = x509.load_pem_x509_certificates(signer.sign(event, profile, "- alice", serialize_pri_key(ca_key)))

    assert issuer == ca
    assert leaf.subject == signer.subject(ALICE)
    assert leaf.not_valid_after_utc == root.not_valid_after_utc
    verify_cert_chain(leaf, [issuer], root)
    assert admin_cert.is_enrolled_credential(leaf)
    admin_cert.validate_admin_leaf_cert(leaf)
    with pytest.raises(ValueError, match="does not match this project"):
        signer.sign(event, profile, "- alice", serialize_pri_key(root_key))


@pytest.mark.parametrize(
    "change",
    [
        {"name": "carol@users.noreply.github.com"},
        {"role": "org_admin"},
        {"role": "project_admin"},
        {"role": "server"},
        {"org": "hostorg"},
        {"extension": True},
    ],
)
def test_rejects_unauthorized_identity_before_loading_the_ca(event, change):
    event["issue"]["body"] = base64.b64encode(_request(**change)).decode()
    with pytest.raises(ValueError, match="Invalid participant"):
        signer.sign(event, PROFILE, "- alice", b"")


@pytest.mark.parametrize("change", [{"action": "edited"}, {"sender": {"id": 9}}, {"repository": {"id": 2}}])
def test_requires_original_issue_opened_by_the_account_in_this_repository(event, change):
    event.update(change)
    with pytest.raises(ValueError, match="Unexpected enrollment"):
        signer.authorize(event, PROFILE, "- alice")


def test_rejects_a_profile_published_for_another_protocol(event):
    with pytest.raises(ValueError, match="Unsupported enrollment protocol"):
        signer.authorize(event, dict(PROFILE, protocol=signer.PROTOCOL + 1), "- alice")


def test_unlisted_issue_author_cannot_submit_an_approved_users_request(event):
    event["issue"]["user"]["login"] = "mallory"
    event["issue"]["body"] = base64.b64encode(_request()).decode()
    with pytest.raises(ValueError, match="not on the roster"):
        signer.authorize(event, PROFILE, "- alice")


@pytest.mark.parametrize("roster", ["alice", "42: alice", "- alice\n- role: lead", "[alice"])
def test_requires_a_yaml_list_of_usernames(roster):
    with pytest.raises(ValueError, match="participants.yml"):
        signer.participant_name("alice", roster)


def test_yaml_preserves_usernames_that_look_like_booleans_or_numbers():
    roster = "- on\n- 007\n"
    assert signer.participant_name("On", roster) == "on@users.noreply.github.com"
    assert signer.participant_name("007", roster) == "007@users.noreply.github.com"
    with pytest.raises(ValueError, match="not on the roster"):
        signer.participant_name("7", roster)


def test_rejects_a_signature_from_the_wrong_key(event):
    der = _request()
    event["issue"]["body"] = base64.b64encode(der[:-1] + bytes([der[-1] ^ 1])).decode()
    with pytest.raises(ValueError, match="Invalid participant"):
        signer.authorize(event, PROFILE, "- alice")
