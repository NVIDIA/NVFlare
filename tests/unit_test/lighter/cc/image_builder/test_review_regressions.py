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

"""Regressions for PR security boundaries and fresh-install failures."""

import datetime
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cvm.common.errors import BuildError
from cvm.common.io import read_json, write_json
from cvm.common.references import reference_record_name, validate_references
from cvm.common.services import validate_service
from cvm.host.launcher import find_bundle
from cvm.trustee.import_references import import_references
from cvm.trustee.references import check_profile, merge_records


class ReviewRegressionTests(unittest.TestCase):
    def test_gpu_receipt_requires_both_immutable_policy_digests(self):
        from cvm.common.io import digest_file
        from cvm.trustee.admin import install

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "kbs"
            binary.write_bytes(b"fixture binary")
            contract = {
                "gpu": "nvidia_cc",
                "trustee_commit": "a" * 40,
                "attestation_policy_selector": "gpu-r2",
            }
            manifest = {
                "build_id": "test-gpu",
                "profile_version": "gpu-2026.09-r2",
                "contract": contract,
                "attestation_policy_id": "gpu-r2",
                "reference_value_id": reference_record_name("gpu-2026.09-r2", contract),
                "sha256": {"attestation_policy.rego": "c" * 64, "gpu_attestation_policy.rego": "d" * 64},
            }
            cfg = {name: str(root / name) for name in ("state", "deployment_receipt", "trustee_build")}
            cfg["trustee_binary"] = str(binary)
            cfg["policy_lock"] = str(root / "shared-policy.lock")
            write_json(cfg["trustee_build"], dict(contract, source_clean=True, binary_sha256=digest_file(binary)))
            receipt = dict(
                contract,
                source_clean=True,
                policy_selection_tested=True,
                unauthorized_administration_denied=True,
                policy_id_map={"gpu-r2": ["gpu-r2"]},
                immutable_as_policies={"gpu-r2_cpu": "c" * 64, "gpu-r2_gpu": "d" * 64},
            )
            with (
                patch("cvm.trustee.admin.verify_bundle", return_value=manifest),
                patch("cvm.trustee.admin.api", side_effect=RuntimeError("validated receipt")) as request,
            ):
                for missing in ("gpu-r2_cpu", "gpu-r2_gpu"):
                    value = dict(
                        receipt,
                        immutable_as_policies={
                            key: digest for key, digest in receipt["immutable_as_policies"].items() if key != missing
                        },
                    )
                    write_json(cfg["deployment_receipt"], value)
                    with self.assertRaisesRegex(BuildError, "not installed immutably"):
                        install(cfg, root, candidate=True)
                    request.assert_not_called()
                write_json(cfg["deployment_receipt"], receipt)
                write_json(root / "reference_values.json", {"gpu_driver_versions": ["575.28"]})
                with self.assertRaisesRegex(RuntimeError, "validated receipt"):
                    install(cfg, root, candidate=True)
                binary.write_bytes(b"unreviewed binary")
                with self.assertRaisesRegex(BuildError, "binary differs"):
                    install(cfg, root, candidate=True)

    def test_path_traversal_and_systemd_expansion_are_denied(self):
        for executable in (
            "/vault/application/../../usr/bin/id",
            "/vault/application/%i",
            "/vault/application/$CMD",
            "/usr/bin/id",
        ):
            with self.subTest(executable=executable), self.assertRaises(BuildError):
                validate_service("app_test.service", "[Service]\nExecStart=" + executable)
        validate_service("app_test.service", '[Service]\nExecStart="/vault/application/run me" --argument')

    def test_unknown_tcb_keys_fail_before_build(self):
        with self.assertRaisesRegex(BuildError, "_comment_note"):
            validate_references({"_comment_note": "documentation"})
        with self.assertRaisesRegex(BuildError, "tcb_svn"):
            validate_references({"tcb_svn": ["invalid"]})

    def test_reference_import_cannot_union_or_extend_expiry(self):
        old = [{"name": "snp_bootloader", "value": [1], "version": "0.1.0", "expiration": "2020-01-01T00:00:00Z"}]
        expires = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1)).isoformat()
        self.assertEqual(merge_records(old, {"snp_bootloader": [1]}, expires), old)
        with self.assertRaisesRegex(BuildError, "Conflicting"):
            merge_records(old, {"snp_bootloader": [1, 2]}, expires)

    def test_reference_reimport_does_not_rewrite_record_expiration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle, store, state = root / "bundle", root / "rvps", root / "state"
            bundle.mkdir()
            write_json(bundle / "reference_values.json", {"snp_bootloader": [1]})
            manifest = {
                "profile_version": "cpu-r1",
                "contract": {"profile": "cpu"},
                "reference_value_id": "cvm-cpu-r1",
            }
            first = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1)
            later = first + datetime.timedelta(days=1)
            with patch("cvm.trustee.import_references.verify_bundle", return_value=manifest):
                import_references(bundle, store, state, first.isoformat())
                import_references(bundle, store, state, later.isoformat())
            record = read_json(store / manifest["reference_value_id"])
            self.assertEqual(record["expiration"], first.isoformat())
            self.assertEqual(record["value"]["expirations"]["snp_bootloader"], first.timestamp())

    def test_cpu_and_gpu_profiles_use_separate_rvps_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, state = root / "rvps", root / "state"
            expires = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1)).isoformat()
            manifests = []
            for name, value in (("cpu", [1]), ("gpu", [2])):
                bundle = root / name
                bundle.mkdir()
                write_json(bundle / "reference_values.json", {"snp_bootloader": value})
                contract = {"profile": name}
                manifest = {
                    "profile_version": name + "-r1",
                    "contract": contract,
                    "reference_value_id": reference_record_name(name + "-r1", contract),
                }
                manifests.append((bundle, manifest))
                with patch("cvm.trustee.import_references.verify_bundle", return_value=manifest):
                    import_references(bundle, store, state, expires)
            records = {path.name: read_json(path)["value"] for path in store.iterdir()}
            self.assertEqual(len(records), 2)
            for (_bundle, manifest), expected in zip(manifests, ([1], [2])):
                self.assertEqual(records[manifest["reference_value_id"]]["values"]["snp_bootloader"], expected)

    def test_profile_isolation_includes_version_and_contract(self):
        original = {"profile_version": "cpu-r1", "contract": {"reference_values_sha256": "aa"}}
        for updated in (
            dict(original, profile_version="cpu-r2"),
            dict(original, contract={"reference_values_sha256": "bb"}),
        ):
            with self.assertRaisesRegex(BuildError, "another security profile"):
                check_profile(original, updated)

    def test_embedded_bundle_wins_over_build_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            delivery = root / "vault_1" / "intel_tdx"
            embedded = delivery / "cvm_bundle"
            cached = root / "cvm_test-r1" / "intel_tdx"
            for directory in (embedded, cached):
                directory.mkdir(parents=True)
                write_json(directory / "cvm_manifest.json", {"build_id": "same"})
            manifest = {"profile_version": "test-r1", "platform": "intel_tdx", "cvm_build_id": "same"}
            self.assertEqual(find_bundle(delivery, manifest), embedded.resolve())
            write_json(embedded / "cvm_manifest.json", {"build_id": "wrong"})
            with self.assertRaisesRegex(BuildError, "identity mismatch"):
                find_bundle(delivery, manifest)

    def test_nfs_requires_vault_config_and_authenticated_transport(self):
        from cvm.common.validation import validate_nfs_mount
        from cvm.runtime.bootstrap import mount_user_data

        valid = {"server": "nfs.example.org", "export": "/data", "security": "krb5p"}
        validate_nfs_mount(valid)
        for invalid in (dict(valid, security="sys"), dict(valid, export="/../data")):
            with self.assertRaises(BuildError):
                validate_nfs_mount(invalid)
        with patch("cvm.runtime.bootstrap.Path.exists", return_value=True), patch("cvm.runtime.bootstrap.run") as mount:
            with self.assertRaisesRegex(BuildError, "ext_mount"):
                mount_user_data()
            mount.assert_not_called()


if __name__ == "__main__":
    unittest.main()
