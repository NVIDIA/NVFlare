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

"""Render NVIDIA appraisal policies and composite resource conditions."""

import json

from .errors import require
from .gpu_claims import (
    NRAS_CLAIMS,
    NRAS_LEGACY_VERSION_CLAIM,
    NRAS_VERSION_CLAIM,
    NVREMOTE_CLAIMS_VERSION,
    REMOTE_CLAIMS_VERSION,
    VECTOR,
)
from .references import reference_rego


def _version_conditions(claims, version):
    if version == NVREMOTE_CLAIMS_VERSION:
        return [f'    {claims}["{NRAS_VERSION_CLAIM}"] == "{version}"']
    require(version == REMOTE_CLAIMS_VERSION, "Invalid NRAS claims version")
    return [
        f'    object.get({claims}, "{name}", "{version}") == "{version}"'
        for name in (NRAS_VERSION_CLAIM, NRAS_LEGACY_VERSION_CLAIM)
    ]


def resource_conditions(count, policy, *, draft04=False, claims_version=NVREMOTE_CLAIMS_VERSION):
    require(type(count) is int and 1 <= count <= 8, "Invalid GPU count")
    lines = [f'    count({{name | input["submods"][name]; startswith(name, "gpu")}}) == {count}']
    claims_path = '["ear_attester_claims"]["claims"]' if draft04 else '["ear.veraison.annotated-evidence"]["nvidia"]'
    for i in range(count):
        item = f'input["submods"]["gpu{i}"]'
        nvidia = item + claims_path
        if draft04:
            lines += [
                f'    {item}["ear_appraisal_policy_ids"] == [{policy}]',
                f'    {item}["ear_status"] == "affirming"',
                f'    {item}["ear_attester_claims"]["tee"] == "nvidia"',
            ]
            lines += _version_conditions(nvidia, claims_version)
            vector = f'{item}["ear_trustworthiness_vector"]'
        else:
            lines += [
                f'    {item}["ear.appraisal-policy-id"] == {policy}',
                f'    {item}["ear.status"] == "affirming"',
            ]
            vector = f'{item}["ear.trustworthiness-vector"]'
        lines += [
            *[f'    {vector}["{key}"] == {value}' for key, value in VECTOR.items()],
            *[f'    {nvidia}["{name}"] == true' for name in NRAS_CLAIMS],
            f'    is_string({nvidia}["ueid"])',
            f'    {nvidia}["ueid"] != ""',
        ]
        for j in range(i):
            other = f'input["submods"]["gpu{j}"]{claims_path}["ueid"]'
            lines.append(f'    {nvidia}["ueid"] != {other}')
    return lines


def render(policy, reference_record, *, claims_version=REMOTE_CLAIMS_VERSION):
    """Only a completely matching, backend-verified NVIDIA claim set affirms."""

    lines = [
        "# Generated from the profile's strict gpu_policy.json. Do not edit.",
        "package policy",
        "import rego.v1",
        "",
        reference_rego(reference_record),
        "default approved := false",
        "default executables := 33",
        "default hardware := 97",
        "default configuration := 36",
        "executables := 3 if approved",
        "hardware := 2 if approved",
        "configuration := 2 if approved",
        'trust_claims := {"executables": executables, "hardware": hardware, "configuration": configuration}',
        "approved if {",
        "    n := input.nvidia",
        '    n["x-nvidia-overall-att-result"] == true',
        '    n["x-nvidia-gpu-driver-version"] in reference("gpu_driver_versions")',
        '    n["x-nvidia-gpu-vbios-version"] in reference("gpu_vbios_versions")',
    ]

    def constraints(values, path):
        for key, value in sorted(values.items()):
            child = path + "[" + json.dumps(key) + "]"
            if isinstance(value, dict):
                constraints(value, child)
            else:
                lines.append(f"    {child} == {json.dumps(value)}")

    lines += _version_conditions("n", claims_version)
    constraints(policy["required-claims"], "n")
    # An absent optional claim is permitted, but a supplied false value denies.
    for key, value in sorted(policy["claims-if-present"].items()):
        if key in (NRAS_VERSION_CLAIM, NRAS_LEGACY_VERSION_CLAIM):
            continue
        lines.append(f"    object.get(n, {json.dumps(key)}, {json.dumps(value)}) == {json.dumps(value)}")
    return "\n".join(lines + ["}", ""])
