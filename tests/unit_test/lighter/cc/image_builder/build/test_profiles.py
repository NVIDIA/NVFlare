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

"""Profile identity and fixed platform directories without redundant metadata."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cvm.artifacts.bundle import load_profile_set
from cvm.build import config
from cvm.build import cvm as builder
from cvm.common.errors import BuildError
from cvm.common.io import digest_file, read_json, write_json
from cvm.common.references import reference_record_name


class ProfileTests(unittest.TestCase):
    def test_kbs_port_must_be_reachable_before_attestation(self):
        for url, egress, diagnostic in (
            ("https://kbs.example:9443", [443, 8443], "bootstrap_egress must include"),
            ("https://kbs.example", [8443], "bootstrap_egress must include"),
            ("https://kbs.example:0", [443], "invalid port"),
            ("https://kbs.example:bad", [443], "invalid hostname or port"),
            ("https://private-user:private-password@kbs.example:9443", [9443], "must not contain credentials"),
            ("https://[private-invalid", [443], "invalid hostname or port"),
        ):
            with (
                self.subTest(url=url),
                patch.object(config, "load_yaml", return_value={"kbs_url": url, "bootstrap_egress": egress}),
                patch.object(config, "local_path") as local,
                self.assertRaisesRegex(BuildError, diagnostic) as error,
            ):
                config.profile("profile.yml")
            local.assert_not_called()
            self.assertNotIn("private-", str(error.exception))

    def test_default_and_custom_kbs_ports_are_accepted_when_allowed(self):
        for url, port in (("https://kbs.example", 443), ("https://kbs.example:9443", 9443)):
            with (
                self.subTest(url=url),
                patch.object(config, "load_yaml", return_value={"kbs_url": url, "bootstrap_egress": [port]}),
                patch.object(config, "local_path", side_effect=lambda path, value: value),
                patch.object(config, "read_json", return_value={"snp_single_socket": False}),
                patch.object(config, "validate_references"),
                patch.object(config, "validate_kbs_client_linkage"),
            ):
                self.assertEqual(config.profile("profile.yml")["bootstrap_egress"], [port])

    def test_bare_metal_profile_requires_nondefault_valid_selector_and_policy_id(self):
        for settings, message in (
            ({"attestation_policy_selector": "Bad Selector"}, "Invalid attestation_policy_selector"),
            ({"attestation_policy_id": "default"}, "must not replace the default CoCo"),
        ):
            with (
                self.subTest(settings=settings),
                patch.object(config, "load_yaml", return_value=settings),
                patch.object(config, "local_path", side_effect=lambda path, value: value),
                patch.object(config, "read_json", return_value={"snp_single_socket": False}),
                patch.object(config, "validate_references"),
                self.assertRaisesRegex(BuildError, message),
            ):
                config.profile("profile.yml")

    def test_gpu_profile_options_are_accepted_and_references_checked_once(self):
        settings = {
            "gpu": "nvidia_cc",
            "gpu_policy": "policy.json",
            "gpu_packages": ["nvidia-driver-580-open=version", "nvidia-container-toolkit=version"],
            "gpu_attestation_url": "https://nras.example.org",
            "gpu_attestation_library": "libnvat.so.1",
            "gpu_attestation_provenance": "nvat_build.json",
            "gpu_apt_repositories": [{"url": "https://packages.example.org"}],
            "acceptance_runner": "site_acceptance",
            "root_overlay_max_mib": 4096,
        }
        with (
            patch.object(config, "load_yaml", return_value=settings),
            patch.object(config, "local_path", side_effect=lambda path, value: value),
            patch.object(config, "read_json", return_value={"snp_single_socket": False}) as read,
            patch.object(config, "validate_references") as validate,
            patch.object(config, "validate_kbs_client_linkage") as linkage,
            patch.object(config, "gpu_inputs") as gpu_inputs,
            patch.object(config, "validate_gpu_policy"),
        ):
            profile = config.profile("profile.yml")
            self.assertEqual(profile["gpu_attestation_provenance"], "nvat_build.json")
            read.assert_called_once_with(profile["reference_values"])
            self.assertIs(profile["snp_single_socket"], False)
            validate.assert_called_once_with({"snp_single_socket": False}, ["amd_sev_snp", "intel_tdx"], gpu=True)
            self.assertEqual(linkage.call_count, 2)
            gpu_inputs.assert_called_once()

            settings["nras_claims_version"] = "3.0"
            explicit = config.profile("profile.yml")
            self.assertEqual(explicit.pop("nras_claims_version"), "3.0")
            self.assertEqual(explicit, profile)
            settings.update(nras_claims_version="4.0", gpu_attestation_url="https://nras.example.org/v4/attest/gpu")
            with self.assertRaisesRegex(BuildError, "NRAS claims 4.0 requires Trustee v0.23.0"):
                config.profile("profile.yml")
            settings["nras_claims_version"] = "5.0"
            with self.assertRaisesRegex(BuildError, "nras_claims_version must be"):
                config.profile("profile.yml")

    def test_snp_profile_and_approved_reference_must_match(self):
        with (
            patch.object(config, "load_yaml", return_value={"snp_single_socket": True}),
            patch.object(config, "local_path", side_effect=lambda path, value: value),
            patch.object(config, "read_json", return_value={"snp_single_socket": False}),
            patch.object(config, "validate_references"),
            patch.object(config, "validate_kbs_client_linkage"),
            self.assertRaisesRegex(BuildError, "snp_single_socket reference must match"),
        ):
            config.profile("profile.yml")

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def candidate(self, platform, version="dev-cpu-2026.09"):
        directory = self.root / platform
        directory.mkdir()
        for name in (
            "verity_root.qcow2",
            "OVMF.fd",
            "vmlinuz",
            "initrd.img",
            "attestation_policy.rego",
            "launch_cvm.sh.tmpl",
            "shutdown_cvm.sh.tmpl",
        ):
            (directory / name).write_text("fixture")
        write_json(directory / "reference_values.json", {})
        cmdline = builder.kernel_command_line("ab" * 32, 4096, 4096)
        contract = {"gpu": "none", "root_overlay_max_mib": 4096}
        manifest = {
            "schema_version": 2,
            "profile_version": version,
            "platform": platform,
            "build_id": "cvm-" + platform,
            "dev_mode": True,
            "contract": contract,
            "reference_value_id": reference_record_name(version, contract),
            "launch_shape": {},
            "cmdline": cmdline,
            "cmdline_sha256": hashlib.sha256(cmdline.encode()).hexdigest(),
            "sha256": {path.name: digest_file(path) for path in directory.iterdir()},
        }
        write_json(directory / "cvm_manifest.pending.json", manifest)
        return directory

    def test_contract_does_not_depend_on_profile_label(self):
        profile = dict(config.PROFILE_DEFAULTS, root_overlay_max_mib=4096)
        with patch("cvm.build.cvm.digest_file", return_value="ab" * 32):
            first = builder.contract(profile, self.root)
            second = builder.contract(dict(profile, profile_version="cpu-2026.10"), self.root)
        self.assertNotIn("profile_version", first)
        self.assertEqual(first, second)

    def test_finalize_and_load_use_platform_directory_without_path(self):
        for platform in ("amd_sev_snp", "intel_tdx"):
            builder.finalize(self.candidate(platform), package=False)
        path = self.root / "profile_set.json"
        profiles = read_json(path)
        self.assertEqual(profiles["profile_version"], "dev-cpu-2026.09")
        for entry in profiles["bundles"].values():
            self.assertEqual(set(entry), {"build_id", "manifest_sha256"})
        loaded = load_profile_set(path, approved=False)
        for platform, entry in loaded["bundles"].items():
            self.assertEqual(Path(entry["directory"]), self.root.resolve() / platform)

        for platform in ("../intel_tdx", "/intel_tdx", "custom"):
            profiles["bundles"] = {platform: {}}
            write_json(path, profiles)
            with self.subTest(platform=platform), self.assertRaisesRegex(BuildError, "Invalid platform"):
                load_profile_set(path, approved=False)

    def test_snp_finalize_checks_approved_tcb_before_writing_bundle(self):
        directory = self.candidate("amd_sev_snp")
        pending = directory / "cvm_manifest.pending.json"
        manifest = read_json(pending)
        manifest["dev_mode"] = False
        references = {"snp_bootloader": [1]}
        write_json(directory / "reference_values.json", references)
        manifest["sha256"]["reference_values.json"] = digest_file(directory / "reference_values.json")
        write_json(pending, manifest)
        evidence = self.root / "snp-evidence.json"
        report = {
            "platform": "amd_sev_snp",
            "measurements": {"snp.measurement": "0" * 96},
        }
        write_json(evidence, report)
        with (
            patch.object(builder, "verify_reference"),
            patch.object(builder, "require_approved_snp_tcb", side_effect=BuildError("unapproved SNP TCB")) as approved,
            patch.object(builder, "compose", return_value="package policy\n"),
            patch.object(builder, "verify_bundle"),
            self.assertRaisesRegex(BuildError, "unapproved SNP TCB"),
        ):
            builder.finalize(directory, evidence, package=False)
        approved.assert_called_once()
        self.assertEqual(approved.call_args.args[0], report)
        self.assertEqual(approved.call_args.args[1]["snp_bootloader"], [1])
        self.assertFalse((directory / "cvm_manifest.json").exists())

    def test_different_profile_versions_cannot_be_finalized_or_loaded_together(self):
        builder.finalize(self.candidate("amd_sev_snp"), package=False)
        path = self.root / "profile_set.json"
        original = path.read_bytes()
        other = self.candidate("intel_tdx", "dev-cpu-2026.10")
        with self.assertRaisesRegex(BuildError, "Profile version differs"):
            builder.finalize(other, package=False)
        self.assertEqual(path.read_bytes(), original)

        profiles = read_json(path)
        profiles["profile_version"] = "dev-cpu-2026.10"
        write_json(path, profiles)
        with self.assertRaisesRegex(BuildError, "Profile identity mismatch"):
            load_profile_set(path, approved=False)

    def test_build_rejects_output_directory_for_another_profile_version(self):
        builder.finalize(self.candidate("amd_sev_snp"), package=False)
        shared = read_json(self.root / "profile_set.json")["contract"]
        with (
            patch("cvm.build.cvm.linux_root"),
            patch("cvm.build.cvm.config.profile", return_value={"profile_version": "dev-cpu-2026.10"}),
            patch("cvm.build.cvm.select_platform", return_value="intel_tdx"),
            patch("cvm.build.cvm.contract", return_value=shared),
            patch("cvm.build.cvm.plain_build") as construct,
        ):
            with self.assertRaisesRegex(BuildError, "Profile version differs"):
                builder.build(None, output=self.root, dev=True)
            construct.assert_not_called()
        self.assertFalse((self.root / "intel_tdx").exists())
