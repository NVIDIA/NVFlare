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

"""Standalone signer copied to the enrollment repository. No FLARE installation on runners."""

import base64
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

PROTOCOL = 1
TITLE = "NVFlare enrollment"
ROSTER = "participants.yml"
PROFILE = "project.json"
CA_NAME = "nvflare-enrollment-ca"
ORG = "participants"
ROLE = "lead"


def participant_name(login, roster):
    # BaseLoader keeps usernames like "on" and "007" as literal strings.
    try:
        users = yaml.load(roster, Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        raise ValueError(f"Invalid YAML in {ROSTER}") from None
    if not isinstance(users, list) or not all(
        isinstance(user, str) and re.fullmatch(r"[A-Za-z0-9_-]+", user) for user in users
    ):
        raise ValueError(f"Expected a list of GitHub usernames in {ROSTER}")
    login = login.lower()
    if login not in (user.lower() for user in users):
        raise ValueError("GitHub account is not on the roster")
    return f"{login}@users.noreply.github.com"


def subject(name):
    return x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, name),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, ORG),
            x509.NameAttribute(NameOID.UNSTRUCTURED_NAME, ROLE),
        ]
    )


def authorize(event, profile, roster):
    """Bind the original GitHub event to one exact, extension-free FLARE identity."""
    if profile.get("protocol") != PROTOCOL:
        raise ValueError("Unsupported enrollment protocol")
    issue = event["issue"]
    author = issue["user"]
    if (
        event["action"] != "opened"
        or "pull_request" in issue
        or issue["title"] != TITLE
        or event["repository"]["id"] != profile["repository_id"]
        or author["type"] != "User"
        or event["sender"]["id"] != author["id"]
    ):
        raise ValueError("Unexpected enrollment event")
    name = participant_name(author["login"], roster)
    body = issue["body"]
    if not isinstance(body, str) or len(body) > 4096:
        raise ValueError("Expected a base64 certificate request")
    csr = x509.load_der_x509_csr(base64.b64decode(body, validate=True))
    public_key = csr.public_key()
    expected = subject(name)
    if (
        not isinstance(public_key, rsa.RSAPublicKey)
        or public_key.key_size != 2048
        or not csr.is_signature_valid
        or csr.subject != expected
        or csr.extensions
    ):
        raise ValueError("Invalid participant key, identity or certificate request")
    return expected, public_key


def sign(event, profile, roster, key_bytes):
    identity, public_key = authorize(event, profile, roster)
    ca = x509.load_pem_x509_certificate(profile["enrollment_ca"].encode("ascii"))
    key = serialization.load_pem_private_key(key_bytes, password=None)
    if key.public_key().public_numbers() != ca.public_key().public_numbers():
        raise ValueError("Signing key does not match this project")
    now = datetime.now(timezone.utc)
    # Older Ubuntu cryptography packages predate the timezone-aware accessors.
    if hasattr(ca, "not_valid_after_utc"):
        start, end = ca.not_valid_before_utc, ca.not_valid_after_utc
    else:
        start = ca.not_valid_before.replace(tzinfo=timezone.utc)
        end = ca.not_valid_after.replace(tzinfo=timezone.utc)
    if not start <= now < end:
        raise ValueError("Enrollment CA is not currently valid")
    cert = (
        x509.CertificateBuilder()
        .subject_name(identity)
        .issuer_name(ca.subject)
        .public_key(public_key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(max(start, now - timedelta(minutes=5)))
        .not_valid_after(end)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=True,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(serialization.Encoding.PEM)


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
    profile = json.loads(Path(PROFILE).read_bytes())
    roster = Path(ROSTER).read_bytes()
    key_bytes = base64.b64decode(os.environ.pop("NVFLARE_ENROLLMENT_KEY"), validate=True)
    Path("client.crt").write_bytes(sign(event, profile, roster, key_bytes))


if __name__ == "__main__":
    main()
