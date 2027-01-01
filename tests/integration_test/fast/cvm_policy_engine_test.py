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

"""Evaluate generated GPU and draft-04 key-release rules with pinned Regorus."""

import copy
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from nvflare.lighter.cc.image_builder.cvm.common.contracts import resource_path
from nvflare.lighter.cc.image_builder.cvm.common.gpu_policy import render
from nvflare.lighter.cc.image_builder.cvm.common.policy import compose, merge
from nvflare.lighter.cc.image_builder.cvm.common.versions import TRUSTEE_NVREMOTE_COMMIT
from tests.process_test_utils import run_owned_process

ROOT = Path(__file__).resolve().parents[3]
BUILDER = ROOT / "nvflare/lighter/cc/image_builder"
FIXTURES = ROOT / "tests/unit_test/lighter/cc/image_builder/fixtures"


@pytest.fixture(scope="module")
def policy_engine(tmp_path_factory):
    configured = os.environ.get("CVM_POLICY_EVAL")
    if configured:
        engine = Path(configured).resolve()
        assert engine.is_file(), f"CVM_POLICY_EVAL does not exist: {engine}"
        return engine
    cargo = shutil.which("cargo")
    if not cargo:
        message = "Pinned Regorus tests require Cargo or CVM_POLICY_EVAL; see integration README"
        if os.environ.get("CVM_POLICY_EVAL_REQUIRED") == "1":
            pytest.fail(message)
        pytest.skip(message)
    target = tmp_path_factory.mktemp("cvm-policy-engine")
    result = run_owned_process(
        [
            cargo,
            "build",
            "--locked",
            "--release",
            "--manifest-path",
            str(Path(__file__).with_name("cvm_policy_engine") / "Cargo.toml"),
            "--target-dir",
            str(target),
        ],
        cwd=ROOT,
        env=dict(os.environ),
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return target / "release/cvm-policy-eval"


@pytest.fixture
def evaluate(policy_engine, tmp_path):
    def run(policy, claims, data, query):
        files = [tmp_path / name for name in ("policy.rego", "input.json", "data.json")]
        for path, value in zip(files, (policy, json.dumps(claims), json.dumps(data))):
            path.write_text(value)
        result = subprocess.run(
            [str(policy_engine), *map(str, files), query],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() in ("true", "false"), result.stdout
        return result.stdout.strip() == "true"

    return run


@pytest.fixture
def gpu_claims():
    # Synthetic, independent NRAS field layout; never used as hardware evidence.
    claims = json.loads((FIXTURES / "nras_gpu_v3.json").read_text())
    claims["x-nvidia-overall-att-result"] = True
    return claims


def appraisal(policy_version, claims, evaluate):
    policy = json.loads((BUILDER / "config/gpu_policy.json").read_text())
    refs = {"gpu_driver_versions": ["575.28"], "gpu_vbios_versions": ["96.00.AF.00.01"]}
    data = {
        "reference": {
            "profile": {
                "values": refs,
                "expirations": {key: time.time() + 300 for key in refs},
            }
        }
    }
    return evaluate(
        render(policy, "profile", claims_version=policy_version), {"nvidia": claims}, data, "data.policy.approved"
    )


@pytest.mark.parametrize("policy_version", ["3.0", "4.0"])
@pytest.mark.parametrize("claim_version", [None, "3.0", "4.0", "invalid"])
def test_gpu_appraisal_enforces_version(evaluate, gpu_claims, policy_version, claim_version):
    if claim_version is not None:
        gpu_claims["x-nvidia-gpu-claims-version"] = claim_version
    expected = claim_version == policy_version or (policy_version == "3.0" and claim_version is None)
    assert appraisal(policy_version, gpu_claims, evaluate) is expected


@pytest.mark.parametrize(("version", "expected"), [("3.0", False), ("4.0", True)])
def test_gpu_appraisal_with_legacy_version_field(evaluate, gpu_claims, version, expected):
    gpu_claims["x-nvidia-gpu-claims-version"] = version
    gpu_claims["x-nvidia-ver"] = "4.0"
    assert appraisal(version, gpu_claims, evaluate) is expected


@pytest.mark.parametrize("policy_version", ["3.0", "4.0"])
def test_complete_gpu_policy_enforces_required_claims_and_references(evaluate, gpu_claims, policy_version):
    gpu_claims["x-nvidia-gpu-claims-version"] = policy_version
    assert appraisal(policy_version, gpu_claims, evaluate)
    policy = json.loads((BUILDER / "config/gpu_policy.json").read_text())
    for name in policy["required-claims"]:
        bad = copy.deepcopy(gpu_claims)
        bad.pop(name)
        assert not appraisal(policy_version, bad, evaluate), name
    for field in (
        "x-nvidia-overall-att-result",
        "x-nvidia-gpu-arch-check",
        "x-nvidia-gpu-attestation-report-nonce-match",
    ):
        assert not appraisal(policy_version, dict(gpu_claims, **{field: False}), evaluate), field
    for field in ("x-nvidia-gpu-driver-version", "x-nvidia-gpu-vbios-version"):
        assert not appraisal(policy_version, dict(gpu_claims, **{field: "unapproved"}), evaluate), field


def draft04_fixture(platform, version):
    digest = bytes.fromhex("ab" * 32)
    measurements = (
        {"snp.measurement": "1" * 96}
        if platform == "amd_sev_snp"
        else {"mr_td": "1" * 96, "rtmr_0": "2" * 96, "rtmr_1": "3" * 96, "rtmr_2": "4" * 96}
    )
    binding = digest.hex() if platform == "amd_sev_snp" else (digest + bytes(16)).hex()
    evidence = (
        {"measurement": measurements["snp.measurement"], "policy_debug_allowed": False, "policy_migrate_ma": False}
        if platform == "amd_sev_snp"
        else {"quote": {"body": measurements.copy()}, "td_attributes": {"debug": False}}
    )

    def submod(tee, claims, **fields):
        return {
            "ear_appraisal_policy_ids": ["cvm-test"],
            "ear_status": "affirming",
            "ear_trustworthiness_vector": {"executables": 3, "hardware": 2, "configuration": 2},
            "ear_attester_claims": {"tee": tee, "claims": claims, **fields},
        }

    manifest = {
        "build_id": "bundle-1",
        "platform": platform,
        "measurements": measurements,
        "attestation_policy_id": "cvm-test",
        "contract": {
            "trustee_commit": TRUSTEE_NVREMOTE_COMMIT,
            "gpu": "nvidia_cc",
            "gpu_count": 2,
            "nras_claims_version": version,
        },
    }
    submods = {"cpu0": submod("snp" if platform == "amd_sev_snp" else "tdx", evidence, init_data=binding)}
    for index in range(2):
        submods[f"gpu{index}"] = submod(
            "nvidia",
            {
                "ueid": f"GPU-{index}",
                "x-nvidia-overall-att-result": True,
                "x-nvidia-gpu-arch-check": True,
                "x-nvidia-gpu-attestation-report-nonce-match": True,
                "x-nvidia-gpu-claims-version": version,
            },
        )
    claims = {"iat": int(time.time()), "exp": int(time.time()) + 120, "submods": submods}
    return manifest, claims, "resource/" + resource_path("bundle-1", platform, digest)


@pytest.mark.parametrize("platform", ["amd_sev_snp", "intel_tdx"])
@pytest.mark.parametrize("version", ["3.0", "4.0"])
@pytest.mark.parametrize("shared", [False, True])
def test_draft04_resource_policy_rejects_wrong_cpu_gpu_and_binding(evaluate, platform, version, shared):
    manifest, claims, path = draft04_fixture(platform, version)
    policy = (
        merge("package policy\nimport rego.v1\ndefault allow := false\n", [manifest]) if shared else compose([manifest])
    )
    data = {"plugin": "resource", "resource-path": path.split("/")[1:]}

    def approved(value, refs=data):
        return evaluate(policy, value, refs, "data.policy.allow")

    assert approved(claims)
    for claim_version in (None, "3.0", "4.0", "invalid"):
        bad = copy.deepcopy(claims)
        nvidia = bad["submods"]["gpu0"]["ear_attester_claims"]["claims"]
        if claim_version is None:
            nvidia.pop("x-nvidia-gpu-claims-version")
        else:
            nvidia["x-nvidia-gpu-claims-version"] = claim_version
        expected = claim_version == version or (version == "3.0" and claim_version is None)
        assert approved(bad) is expected
    for field, value in (
        ("ear_appraisal_policy_ids", ["other"]),
        ("ear_status", "contraindicated"),
        ("ear_trustworthiness_vector", {"executables": 0, "hardware": 2, "configuration": 2}),
    ):
        bad = copy.deepcopy(claims)
        bad["submods"]["cpu0"][field] = value
        assert not approved(bad), field
    for mutation in ("measurement", "debug", "binding", "tee", "missing-init", "gpu-count", "duplicate-gpu"):
        bad = copy.deepcopy(claims)
        attester = bad["submods"]["cpu0"]["ear_attester_claims"]
        evidence = attester["claims"]
        if mutation == "measurement":
            if platform == "amd_sev_snp":
                evidence["measurement"] = "f" * 96
            else:
                evidence["quote"]["body"]["rtmr_2"] = "f" * 96
        elif mutation == "debug":
            if platform == "amd_sev_snp":
                evidence["policy_debug_allowed"] = True
            else:
                evidence["td_attributes"]["debug"] = True
        elif mutation == "binding":
            attester["init_data"] = "0" * len(attester["init_data"])
        elif mutation == "tee":
            attester["tee"] = "sample"
        elif mutation == "missing-init":
            attester.pop("init_data")
        elif mutation == "gpu-count":
            bad["submods"].pop("gpu1")
        elif mutation == "duplicate-gpu":
            bad["submods"]["gpu1"] = copy.deepcopy(bad["submods"]["gpu0"])
        assert not approved(bad), mutation
    assert not approved(claims, {"plugin": "resource", "resource-path": ["keys", "another-bundle", "0" * 64]})
