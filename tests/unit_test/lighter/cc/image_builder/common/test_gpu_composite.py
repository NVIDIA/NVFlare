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

"""Composite GPU policy, guest EAR validation, and AS reference-value regressions."""

import copy
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import test_contracts
from cvm.build.config import SOURCE
from cvm.common.errors import BuildError
from cvm.common.gpu_policy import render
from cvm.common.versions import TRUSTEE_NVREMOTE_COMMIT
from cvm.runtime.attestation import validate_token

TESTS = Path(__file__).resolve().parents[1]
ENGINE = Path(os.environ.get("CVM_POLICY_EVAL", str(TESTS / "policy_engine/target/release/cvm-policy-eval")))


def gpu_submod(policy, index=0):
    return {
        "ear.appraisal-policy-id": policy,
        "ear.status": "affirming",
        "ear.trustworthiness-vector": {"executables": 3, "hardware": 2, "configuration": 2},
        "ear.veraison.annotated-evidence": {
            "nvidia": {
                "x-nvidia-overall-att-result": True,
                "x-nvidia-gpu-attestation-report-nonce-match": True,
                "x-nvidia-gpu-arch-check": True,
                "ueid": f"GPU-{index}",
            }
        },
    }


def invalid_submods(policy, count):
    good = {f"gpu{i}": gpu_submod(policy, i) for i in range(count)}
    yield {}
    yield {"gpu1": gpu_submod(policy)}
    yield dict(good, gpu_extra=gpu_submod(policy, 8))
    yield dict(good, **{f"gpu{count}": gpu_submod(policy, count)})
    for key, value in (
        ("ear.appraisal-policy-id", "other-profile"),
        ("ear.status", "contraindicated"),
        ("ear.trustworthiness-vector", {"executables": 3, "hardware": 2, "configuration": True}),
        ("ear.trustworthiness-vector", {"executables": 3, "hardware": 2}),
        ("ear.veraison.annotated-evidence", {"sample_device": {"verifier": "nras-v3"}}),
        (
            "ear.veraison.annotated-evidence",
            {"nvidia": {"verifier": "sample", "x-nvidia-device-type": "gpu", "ueid": "0"}},
        ),
    ):
        bad = copy.deepcopy(good)
        bad["gpu0"][key] = value
        yield bad
    if count > 1:
        bad = copy.deepcopy(good)
        bad["gpu1"] = copy.deepcopy(bad["gpu0"])
        yield bad


class GpuClaimsVersionPolicyTests(unittest.TestCase):
    def test_appraisal_policy_requires_the_profile_claims_version(self):
        policy = json.loads((SOURCE / "config/gpu_policy.json").read_text())
        remote = render(policy, "cvm_profile_test", claims_version="3.0")
        nvremote = render(policy, "cvm_profile_test", claims_version="4.0")

        legacy_version_check = 'object.get(n, "x-nvidia-gpu-claims-version", "3.0") == "3.0"'
        nvremote_version_check = 'n["x-nvidia-gpu-claims-version"] == "4.0"'
        self.assertIn(legacy_version_check, remote)
        self.assertNotIn(nvremote_version_check, remote)
        self.assertIn(nvremote_version_check, nvremote)
        self.assertNotIn(legacy_version_check, nvremote)


class CompositeGuestTests(unittest.TestCase):
    def test_nvremote_signed_ear_requires_cpu_binding_and_each_gpu_appraisal(self):
        fixture = test_contracts.TokenTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.config.update(gpu="nvidia_cc", gpu_count=2, trustee_commit=TRUSTEE_NVREMOTE_COMMIT)
        policy = fixture.config["attestation_policy_id"]
        vector = {"executables": 3, "hardware": 2, "configuration": 2}
        digest = bytes(range(32))

        def appraisal(tee, claims, **attester_fields):
            return {
                "ear_appraisal_policy_ids": [policy],
                "ear_status": "affirming",
                "ear_trustworthiness_vector": vector.copy(),
                "ear_attester_claims": {"tee": tee, "claims": claims, **attester_fields},
            }

        for platform, tee, hardware, binding in (
            ("intel_tdx", "tdx", {"td_attributes": {"debug": False}}, (digest + bytes(16)).hex()),
            ("amd_sev_snp", "snp", {"policy_debug_allowed": False, "policy_migrate_ma": False}, digest.hex()),
        ):
            fixture.config["platform"] = platform
            with self.subTest(platform=platform):
                submods = {"cpu0": appraisal(tee, hardware, init_data=binding)}
                for i in range(2):
                    gpu = gpu_submod(policy, i)["ear.veraison.annotated-evidence"]["nvidia"]
                    gpu["x-nvidia-gpu-claims-version"] = "4.0"
                    submods[f"gpu{i}"] = appraisal("nvidia", gpu)
                fixture.claims["submods"] = submods
                validate_token(fixture.token(), fixture.config, digest, now=1001)
                with self.assertRaisesRegex(BuildError, "binding mismatch"):
                    validate_token(fixture.token(), fixture.config, bytes(32), now=1001)
                for key, bad in (
                    ("ear_appraisal_policy_ids", [policy, "default"]),
                    ("ear_status", "contraindicated"),
                    ("ear_attester_claims", {"tee": "sample", "claims": gpu}),
                ):
                    fixture.claims["submods"] = dict(submods, gpu1=dict(submods["gpu1"], **{key: bad}))
                    with self.subTest(field=key), self.assertRaises(BuildError):
                        validate_token(fixture.token(), fixture.config, digest, now=1001)
                fixture.claims["submods"] = {"cpu0": submods["cpu0"], "gpu0": submods["gpu0"]}
                with self.assertRaisesRegex(BuildError, "GPU appraisal count mismatch"):
                    validate_token(fixture.token(), fixture.config, digest, now=1001)
                fixture.claims["submods"] = submods
                gpu.pop("x-nvidia-gpu-claims-version")
                with self.assertRaisesRegex(BuildError, "Wrong NRAS GPU claims version"):
                    validate_token(fixture.token(), fixture.config, digest, now=1001)

                version3_config = dict(fixture.config, nras_claims_version="3.0")
                with self.assertRaisesRegex(BuildError, "Wrong NRAS GPU claims version"):
                    validate_token(fixture.token(), version3_config, digest, now=1001)
                submods["gpu0"]["ear_attester_claims"]["claims"].pop("x-nvidia-gpu-claims-version")
                # NRAS 3.0 payloads can omit the version field.
                validate_token(fixture.token(), version3_config, digest, now=1001)
                gpu["x-nvidia-ver"] = "3.0"
                validate_token(fixture.token(), version3_config, digest, now=1001)
                gpu["x-nvidia-ver"] = "4.0"
                with self.assertRaisesRegex(BuildError, "Wrong NRAS GPU claims version"):
                    validate_token(fixture.token(), version3_config, digest, now=1001)

    def test_signed_ear_rejects_each_incomplete_gpu_appraisal(self):
        fixture = test_contracts.TokenTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.config.update(gpu="nvidia_cc", gpu_count=2)
        cpu = fixture.claims["submods"]["cpu0"]
        fixture.claims["submods"].update({f"gpu{i}": gpu_submod("cvm-test", i) for i in range(2)})
        validate_token(fixture.token(), fixture.config, bytes(32), now=1001)
        for submods in invalid_submods("cvm-test", 2):
            fixture.claims["submods"] = dict(submods, cpu0=cpu)
            with self.subTest(submods=submods), self.assertRaises(BuildError):
                validate_token(fixture.token(), fixture.config, bytes(32), now=1001)
            fixture.config["gpu"] = "none"
            validate_token(fixture.token(), fixture.config, bytes(32), now=1001)
            fixture.config["gpu"] = "nvidia_cc"


@unittest.skipUnless(ENGINE.is_file(), "Build the pinned Rego engine first")
class GpuAppraisalTests(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads((SOURCE / "config/gpu_policy.json").read_text())
        # Keep the NRAS wire fixture independent of the policy being tested.
        self.nvidia = json.loads((TESTS / "fixtures/nras_gpu_v3.json").read_text())
        self.nvidia.update(
            {
                "x-nvidia-overall-att-result": True,
            }
        )
        self.refs = {"gpu_driver_versions": ["575.28"], "gpu_vbios_versions": ["96.00.AF.00.01"]}

    def evaluate(self, claims, refs, *, expiry=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "policy.rego").write_text(render(self.policy, "cvm_profile_test"))
            (root / "input.json").write_text(json.dumps({"nvidia": claims}))
            expiry = {name: time.time() + 300 for name in refs} if expiry is None else expiry
            (root / "data.json").write_text(
                json.dumps(
                    {
                        "reference": {
                            "cvm_profile_test": {"values": refs, "expirations": expiry},
                        }
                    }
                )
            )
            result = subprocess.run(
                [
                    str(ENGINE),
                    str(root / "policy.rego"),
                    str(root / "input.json"),
                    str(root / "data.json"),
                    "data.policy.approved",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout.strip() == "true"

    def test_every_required_claim_is_enforced(self):
        self.assertTrue(self.evaluate(self.nvidia, self.refs))
        for name in self.policy["required-claims"]:
            bad = copy.deepcopy(self.nvidia)
            del bad[name]
            with self.subTest(name=name):
                self.assertFalse(self.evaluate(bad, self.refs))
        for name in self.policy["claims-if-present"]:
            for bad_value in (False, 1, "true", None):
                bad = dict(self.nvidia, **{name: bad_value})
                self.assertFalse(self.evaluate(bad, self.refs))
        for bad in (
            dict(self.nvidia, **{"x-nvidia-gpu-arch-check": False}),
            dict(self.nvidia, **{"x-nvidia-gpu-attestation-report-nonce-match": False}),
            dict(self.nvidia, **{"x-nvidia-overall-att-result": False}),
        ):
            self.assertFalse(self.evaluate(bad, self.refs))

    def test_unapproved_driver_or_vbios_is_denied(self):
        self.assertFalse(self.evaluate(self.nvidia, {}))
        for name in self.refs:
            bad = dict(self.refs, **{name: ["unapproved"]})
            self.assertFalse(self.evaluate(self.nvidia, bad))

    def test_missing_or_expired_reference_deadlines_deny_appraisal(self):
        self.assertFalse(self.evaluate(self.nvidia, self.refs, expiry={}))
        for name in self.refs:
            expires = {key: time.time() + 300 for key in self.refs}
            expires[name] = time.time() - 1
            self.assertFalse(self.evaluate(self.nvidia, self.refs, expiry=expires))
