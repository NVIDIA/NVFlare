# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import subprocess

import jwt

from nvflare.app_opt.confidential_computing.cc_authorizer import CCAuthorizer

AZ_CVM_NAMESPACE = "x-az-cvm"


def validate_expected_host_data(value):
    if not isinstance(value, str) or not value or not value.isprintable() or any(char.isspace() for char in value):
        raise ValueError("expected_host_data must be a non-empty string without whitespace or control characters")


class AZCVMAuthorizer(CCAuthorizer):
    def __init__(
        self,
        attester_binary="AttestationClient",
        maa_endpoint="sharedeus2.eus2.attest.azure.net",
        namespace=AZ_CVM_NAMESPACE,
        *,
        expected_host_data=None,
    ):
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("namespace must be a non-empty string")
        if expected_host_data is not None:
            validate_expected_host_data(expected_host_data)
        self.attester_binary = attester_binary
        self.maa_endpoint = maa_endpoint
        self.namespace = namespace
        self.expected_host_data = expected_host_data

    def generate(self):
        cmd = ["sudo", self.attester_binary, "-a", f"https://{self.maa_endpoint}/", "-o", "token"]
        result = subprocess.run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            return ""
        token = result.stdout.decode().strip()
        return token

    def verify(self, token):
        if self.expected_host_data is None:
            return False
        try:
            issuer = "https://" + self.maa_endpoint.lower().removesuffix(":443")
            jwks_client = jwt.PyJWKClient(f"{issuer}/certs")
            signing_key = jwks_client.get_signing_key_from_jwt(token)
            claims = jwt.decode(token, signing_key.key, algorithms=["RS256"], options={"require": ["exp"]})
        except Exception:
            return False

        isolation_tee = claims.get("x-ms-isolation-tee")
        return (
            claims.get("iss") == issuer
            and claims.get("x-ms-attestation-type") == "azurevm"
            and isinstance(isolation_tee, dict)
            and isolation_tee.get("x-ms-attestation-type") == "sevsnpvm"
            and isolation_tee.get("x-ms-compliance-status") == "azure-compliant-cvm"
            and isolation_tee.get("x-ms-sevsnpvm-is-debuggable") is False
            and isolation_tee.get("x-ms-sevsnpvm-hostdata") == self.expected_host_data
        )

    def get_namespace(self) -> str:
        return self.namespace
