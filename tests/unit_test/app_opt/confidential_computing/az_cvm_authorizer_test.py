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

from nvflare.app_opt.confidential_computing.az_cvm_authorizer import AZCVMAuthorizer


@pytest.mark.parametrize(
    "header_algorithm, decode_error, expected",
    [
        pytest.param("RS256", None, True, id="approved-algorithm"),
        pytest.param("RS384", jwt.InvalidAlgorithmError, False, id="unapproved-algorithm"),
    ],
)
def test_verify_uses_fixed_issuer_algorithm(monkeypatch, header_algorithm, decode_error, expected):
    authorizer = AZCVMAuthorizer(maa_endpoint="attestation.example")
    token = "test-attestation-token"
    signing_key = object()
    jwks_client = Mock()
    jwks_client.get_signing_key_from_jwt.return_value = Mock(key=signing_key)
    create_jwks_client = Mock(return_value=jwks_client)
    get_header = Mock(return_value={"alg": header_algorithm})
    decode = Mock(return_value={"iss": "https://attestation.example"}, side_effect=decode_error)
    monkeypatch.setattr(jwt, "PyJWKClient", create_jwks_client)
    monkeypatch.setattr(jwt, "get_unverified_header", get_header)
    monkeypatch.setattr(jwt, "decode", decode)

    assert authorizer.verify(token) is expected

    create_jwks_client.assert_called_once_with("https://attestation.example/certs")
    jwks_client.get_signing_key_from_jwt.assert_called_once_with(token)
    decode.assert_called_once_with(token, signing_key, algorithms=["RS256"])
    get_header.assert_not_called()
