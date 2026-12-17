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

"""Validate composite GPU claims in an authenticated attestation token."""

from ..common.errors import require
from ..common.gpu_claims import (
    NRAS_CLAIMS,
    NRAS_LEGACY_VERSION_CLAIM,
    NRAS_VERSION_CLAIM,
    NVREMOTE_CLAIMS_VERSION,
    REMOTE_CLAIMS_VERSION,
    VECTOR,
)


def validate_submods(submods, count, policy, *, draft04=False, claims_version=NVREMOTE_CLAIMS_VERSION):
    require(type(count) is int and 1 <= count <= 8, "Invalid GPU count")
    expected = {f"gpu{i}" for i in range(count)}
    require({name for name in submods if name.startswith("gpu")} == expected, "GPU appraisal count mismatch")
    identities = set()
    for name in sorted(expected):
        item = submods[name]
        if draft04:
            require(item["ear_appraisal_policy_ids"] == [policy], "Wrong GPU appraisal policy")
            require(item["ear_status"] == "affirming", "GPU appraisal denied")
            vector = item["ear_trustworthiness_vector"]
            attester = item["ear_attester_claims"]
            require(attester["tee"] == "nvidia", "Wrong GPU appraisal type")
            nvidia = attester["claims"]
            require(
                nvidia.get(NRAS_VERSION_CLAIM, REMOTE_CLAIMS_VERSION) == claims_version,
                "Wrong NRAS GPU claims version",
            )
            if claims_version == REMOTE_CLAIMS_VERSION:
                require(
                    nvidia.get(NRAS_LEGACY_VERSION_CLAIM, claims_version) == claims_version,
                    "Wrong NRAS GPU claims version",
                )
        else:
            require(item["ear.appraisal-policy-id"] == policy, "Wrong GPU appraisal policy")
            require(item["ear.status"] == "affirming", "GPU appraisal denied")
            vector = item["ear.trustworthiness-vector"]
            nvidia = item["ear.veraison.annotated-evidence"]["nvidia"]
        require(
            all(type(vector.get(k)) is int and vector[k] == v for k, v in VECTOR.items()), "GPU trust vector denied"
        )
        require(all(nvidia.get(name) is True for name in NRAS_CLAIMS), "Non-NVIDIA GPU appraisal")
        identity = nvidia["ueid"]
        require(isinstance(identity, str) and identity and identity not in identities, "Duplicate GPU identity")
        identities.add(identity)
