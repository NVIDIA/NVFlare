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

"""Shared NVIDIA appraisal claim names and trust-vector requirements."""

from .versions import TRUSTEE_NVREMOTE_COMMIT

VECTOR = {"executables": 3, "hardware": 2, "configuration": 2}
NRAS_VERSION_CLAIM = "x-nvidia-gpu-claims-version"
NRAS_LEGACY_VERSION_CLAIM = "x-nvidia-ver"
REMOTE_CLAIMS_VERSION = "3.0"
NVREMOTE_CLAIMS_VERSION = "4.0"


NRAS_CLAIMS = (
    "x-nvidia-overall-att-result",
    "x-nvidia-gpu-attestation-report-nonce-match",
    "x-nvidia-gpu-arch-check",
)


def nras_claims_version(profile):
    """Infer the version for profiles created before it became explicit."""
    default = (
        NVREMOTE_CLAIMS_VERSION if profile.get("trustee_commit") == TRUSTEE_NVREMOTE_COMMIT else REMOTE_CLAIMS_VERSION
    )
    return profile.get("nras_claims_version", default)
