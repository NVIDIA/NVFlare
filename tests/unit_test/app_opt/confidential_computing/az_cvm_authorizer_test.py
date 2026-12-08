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

from unittest.mock import Mock

import jwt
import pytest

from nvflare.app_opt.confidential_computing import az_cvm_authorizer
from nvflare.app_opt.confidential_computing.az_cvm_authorizer import AZCVMAuthorizer

ENDPOINT = "attestation.example"
HOST_DATA = "approved-reference"


@pytest.fixture
def cvm_claims():
    return {
        "iss": f"https://{ENDPOINT}",
        "x-ms-attestation-type": "azurevm",
        "x-ms-isolation-tee": {
            "x-ms-attestation-type": "sevsnpvm",
            "x-ms-compliance-status": "azure-compliant-cvm",
            "x-ms-sevsnpvm-is-debuggable": False,
            "x-ms-sevsnpvm-hostdata": HOST_DATA,
        },
    }


@pytest.fixture
def jwks_client(monkeypatch):
    client = Mock()
    monkeypatch.setattr(jwt, "PyJWKClient", Mock(return_value=client))
    return client


@pytest.mark.parametrize(
    "endpoint, header_algorithm, decode_error, expected",
    [
        pytest.param(ENDPOINT, "RS256", None, True, id="approved-algorithm"),
        pytest.param(ENDPOINT, "RS384", jwt.InvalidAlgorithmError, False, id="unapproved-algorithm"),
        pytest.param(f"{ENDPOINT.upper()}:443", "RS256", None, True, id="explicit-default-port"),
    ],
)
def test_verify_uses_fixed_issuer_algorithm(
    monkeypatch, jwks_client, cvm_claims, endpoint, header_algorithm, decode_error, expected
):
    authorizer = AZCVMAuthorizer(maa_endpoint=endpoint, expected_host_data=HOST_DATA)
    token = "test-attestation-token"
    signing_key = object()
    jwks_client.get_signing_key_from_jwt.return_value = Mock(key=signing_key)
    get_header = Mock(return_value={"alg": header_algorithm})
    decode = Mock(return_value=cvm_claims, side_effect=decode_error)
    monkeypatch.setattr(jwt, "get_unverified_header", get_header)
    monkeypatch.setattr(jwt, "decode", decode)

    assert authorizer.verify(token) is expected

    jwt.PyJWKClient.assert_called_once_with(f"https://{ENDPOINT}/certs")
    jwks_client.get_signing_key_from_jwt.assert_called_once_with(token)
    decode.assert_called_once_with(token, signing_key, algorithms=["RS256"], options={"require": ["exp"]})
    get_header.assert_not_called()


@pytest.mark.parametrize(
    "claim,value",
    [
        ("iss", None),
        ("iss", "https://different.example"),
        ("x-ms-attestation-type", "sevsnpvm"),
        ("x-ms-isolation-tee", None),
        ("x-ms-isolation-tee", []),
    ],
)
def test_verify_requires_azure_guest_evidence(monkeypatch, jwks_client, cvm_claims, claim, value):
    cvm_claims[claim] = value
    monkeypatch.setattr(jwt, "decode", Mock(return_value=cvm_claims))

    authorizer = AZCVMAuthorizer(maa_endpoint=ENDPOINT, expected_host_data=HOST_DATA)
    assert authorizer.verify("test-attestation-token") is False


@pytest.mark.parametrize(
    "claim,value",
    [
        ("x-ms-attestation-type", "tdxvm"),
        ("x-ms-compliance-status", "azure-compliant-uvm"),
        ("x-ms-sevsnpvm-is-debuggable", True),
        ("x-ms-sevsnpvm-is-debuggable", 0),
        ("x-ms-sevsnpvm-is-debuggable", "false"),
        ("x-ms-sevsnpvm-hostdata", "different-reference"),
        ("x-ms-sevsnpvm-hostdata", 123),
    ],
)
def test_verify_requires_expected_snp_claims(monkeypatch, jwks_client, cvm_claims, claim, value):
    monkeypatch.setattr(jwt, "decode", Mock(return_value=cvm_claims))
    authorizer = AZCVMAuthorizer(maa_endpoint=ENDPOINT, expected_host_data=HOST_DATA)
    isolation_tee = cvm_claims["x-ms-isolation-tee"]

    isolation_tee[claim] = value
    assert authorizer.verify("test-attestation-token") is False
    del isolation_tee[claim]
    assert authorizer.verify("test-attestation-token") is False


def test_unpinned_authorizer_can_generate_but_cannot_verify(monkeypatch, jwks_client):
    run = Mock(return_value=Mock(returncode=0, stdout=b"test-attestation-token\n"))
    monkeypatch.setattr(az_cvm_authorizer.subprocess, "run", run)
    authorizer = AZCVMAuthorizer(maa_endpoint=ENDPOINT)

    assert authorizer.generate() == "test-attestation-token"
    assert authorizer.verify("test-attestation-token") is False
    run.assert_called_once_with(
        ["sudo", "AttestationClient", "-a", f"https://{ENDPOINT}/", "-o", "token"],
        capture_output=True,
        check=False,
    )
    jwt.PyJWKClient.assert_not_called()
