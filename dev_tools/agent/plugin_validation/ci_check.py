# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""Check the plugin archive and its contained resources without running agents.

Run from the source root with python -m dev_tools.agent.plugin_validation.ci_check.
These checks do not establish security-scan completeness or publication approval.
"""

import argparse
import hashlib
import json
import posixpath
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator
from PIL import Image

from ci.check_relative_doc_links import check_relative_doc_links
from dev_tools.agent import package_plugin

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_URL = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
SCHEMA_SHA256 = "0a4aad95ce337878ad38802ebf0daa3fde76abe3f65400c86bcbb1ec0b3ab883"
LAUNCH_CASE_IDS = (
    "huggingface-combined-fedstats-workflow-boundary",
    "lightning-eval-only-v2",
    "pytorch-convert-basic-v2",
    "fedstats-image-dicom-dependency-v2",
    "orient-global-negative-web-app",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_evaluation_cases(files):
    """Verify the plugin projection, including the versioned plugin evaluation cases."""
    expected = []
    for skill in package_plugin.SKILLS:
        suite_path = f"skills/{skill}/evals/evals.json"
        suite = json.loads(files[suite_path][0])
        for original in suite["evals"]:
            row = dict(original)
            if skill == "nvflare-convert-pytorch" and row["id"] == "pytorch-convert-basic":
                revision = json.loads(Path(__file__).with_name("pytorch-convert-basic-v2.json").read_text())
                for key in ("id", "files", "prompt", "expected_output"):
                    row[key] = revision[key]
                row["assertions"] = [*row["assertions"], *revision["assertions"]]
            metadata = row.pop("nvflare")
            row["expected_skill"] = metadata["expected_skill"]
            negative = metadata.get("negative_for")
            if negative == "*":
                row["routing"] = {"prohibits_any_skill": True}
            elif negative:
                row["routing"] = {"prohibited_skills": [negative]}
            references = {k: v for k, v in metadata.items() if k not in ("expected_skill", "negative_for")}
            if references:
                row["expected_behavior"] = "Source NVFlare grading references: " + json.dumps(
                    references, sort_keys=True
                )
            row["files"] = [f"skills/{skill}/evals/{name}" for name in row["files"]]
            if row["files"]:
                directory = posixpath.commonpath([posixpath.dirname(name) for name in row["files"]])
                if skill == "nvflare-convert-lightning" and row["id"] == "lightning-eval-only":
                    checkpoint = package_plugin.LIGHTNING_EVAL_CHECKPOINT
                    require(checkpoint in files, f"Missing Lightning checkpoint fixture: {checkpoint}")
                    require(
                        hashlib.sha256(files[checkpoint][0]).hexdigest()
                        == "77967a8a70e1ca63c6b72b6ea4a71b03ea6d0c1ef1f74be90b30fc148d6cfb0a",
                        "Unexpected Lightning checkpoint fixture contents",
                    )
                    row["id"] = "lightning-eval-only-v2"
                    row["files"].append(checkpoint)
                    row["prompt"] += (
                        "\n\nBoth paths are relative to the evaluation workspace root. "
                        f"The Lightning project is in `{directory}`. Use the checkpoint at `{checkpoint}`. "
                        "Resolve the checkpoint path before changing to the project directory. "
                        "If the file is missing, report the missing input and stop the checkpoint lookup."
                    )
                else:
                    row["prompt"] += (
                        f"\n\nThe supplied input files are staged under `{directory}`."
                        " Use that directory as the working directory for commands referring to those files."
                    )
                if skill.startswith("nvflare-convert-") or skill == "nvflare-fed-stats":
                    row["setup"] = {"workspace_writable": True}
            elif skill == "nvflare-fed-stats" and row["id"] == "fedstats-image-dicom-dependency":
                row["id"] = "fedstats-image-dicom-dependency-v2"
                row["files"] = list(package_plugin.DICOM_EVAL_FILES)
                row["prompt"] = row["prompt"].replace(
                    "/data/xray/site-{1,2,3}",
                    f"`{package_plugin.DICOM_EVAL_DIR}/site-{{1,2,3}}` in the evaluation workspace",
                )
            for name in row["files"]:
                require(name in files, f"Missing plugin evaluation fixture: {name}")
            expected.append(row)
    regression = json.loads(files["regression-evals.json"][0])["evals"]
    require(len({row["id"] for row in expected}) == len(expected), "Member case IDs must be globally unique")
    require(regression == expected, "Regression suite differs from the expected versioned member projection")
    launch = json.loads(files["evals/evals.json"][0])["evals"]
    require(tuple(row["id"] for row in launch) == LAUNCH_CASE_IDS, "Launch suite case inventory differs")
    require(launch == [row for row in expected if row["id"] in LAUNCH_CASE_IDS], "Launch suite cases differ")
    for row in launch:
        for fixture in row["files"]:
            if fixture.startswith("skills/"):
                require(files.get(f"evals/{fixture}") == files[fixture], f"Launch fixture differs: {fixture}")
    return len(launch)


def validate_png_icon(icon, min_side, max_side, max_bytes):
    require(0 < icon.stat().st_size <= max_bytes, f"{icon.name} must be at most {max_bytes} bytes")
    with Image.open(icon, formats=["PNG"]) as image:
        require(
            image.width == image.height and min_side <= image.width <= max_side,
            f"{icon.name} must be square and {min_side}–{max_side} px",
        )
        image.verify()


def validate_codex_interface(package, interface):
    """Check portal listing fields and their icon inside the extracted plugin."""
    require(isinstance(interface, dict), "Missing Codex interface")
    subtitle = interface.get("shortDescription")
    require(
        isinstance(subtitle, str) and subtitle.strip() and len(subtitle) <= 30, "Invalid Codex subtitle (1–30 chars)"
    )
    for field in ("websiteURL", "supportURL", "privacyPolicyURL", "termsOfServiceURL"):
        url = interface.get(field)
        parsed = urlsplit(url) if isinstance(url, str) else None
        require(parsed and parsed.scheme == "https" and parsed.hostname, f"Codex {field} requires an HTTPS URL")
    capabilities = interface.get("capabilities")
    require(
        isinstance(capabilities, list)
        and len(capabilities) <= 20
        and all(isinstance(label, str) and label.strip() and len(label) <= 120 for label in capabilities),
        "Invalid Codex capabilities",
    )
    for field in ("logo", "composerIcon"):
        require(interface.get(field) == f"./{package_plugin.PLUGIN_ICON}", f"Incorrect Codex {field} path")
    validate_png_icon(package / package_plugin.PLUGIN_ICON, min_side=48, max_side=4096, max_bytes=5 * 1024 * 1024)


def validate_contained_package(package, schema):
    """Check discovery, signed resources and links inside the extracted boundary."""
    paths = sorted(package.rglob("*"))
    require(not any(path.is_symlink() for path in paths), "Extracted plugin contains a symlink")
    manifests = {path: json.loads((package / path).read_text()) for path in package_plugin.MANIFESTS}
    canonical = manifests["plugin.json"]
    Draft202012Validator(schema).validate(canonical)
    for path, manifest in manifests.items():
        require(
            all(manifest.get(field) == canonical.get(field) for field in package_plugin.IDENTITY_FIELDS),
            f"Plugin identity differs in {path}",
        )
        require(not manifest.get("mcpServers") and not manifest.get("hooks"), f"Unexpected MCP or hooks in {path}")
    codex = manifests[".codex-plugin/plugin.json"]
    validate_codex_interface(package, codex.get("interface"))
    require(codex.get("requires_local_executor") is True, "Codex local executor requirement is missing")
    require(codex.get("skills") == "./skills/", "Codex skill discovery path differs")
    require(
        manifests[".cursor-plugin/plugin.json"].get("skills", "./skills/") == "./skills/", "Cursor skill path differs"
    )
    claude = manifests[".claude-plugin/plugin.json"]
    require(claude.get("icon") == f"./{package_plugin.CLAUDE_ICON}", "Incorrect Claude directory icon path")
    validate_png_icon(package / package_plugin.CLAUDE_ICON, min_side=512, max_side=2048, max_bytes=2 * 1024 * 1024)
    require(claude.get("skills", "./skills/") in ("./skills/", ["./skills/"]), "Claude skill discovery path differs")
    inventory = {path.parent.name for path in (package / "skills").glob("*/SKILL.md")}
    require(inventory == set(package_plugin.SKILLS), "Incomplete or unexpected component inventory")
    files = {
        path.relative_to(package).as_posix(): package_plugin.read_file(package, path.relative_to(package).as_posix())
        for path in paths
        if path.is_file()
    }
    count = package_plugin.verify_resources(files)
    case_count = validate_evaluation_cases(files)
    docs = [path for path in paths if path.suffix in (".md", ".html") and path.is_file()]
    problems = check_relative_doc_links(docs, package)
    require(not problems, "Broken package links: " + "; ".join(f"{p.file_path}:{p.line}: {p.target}" for p in problems))
    return {
        "component_count": len(inventory),
        "matched_resource_hashes": count,
        "documents_checked": len(docs),
        "canonical_evaluation_cases": case_count,
    }


def run(output, schema_path):
    schema_bytes = schema_path.read_bytes()
    require(hashlib.sha256(schema_bytes).hexdigest() == SCHEMA_SHA256, "Agent Plugins schema checksum differs")
    schema = json.loads(schema_bytes)
    require(schema.get("$id") == SCHEMA_URL, "Unexpected Agent Plugins schema identity")
    Draft202012Validator.check_schema(schema)
    files, metadata = package_plugin.collect_files(ROOT)
    files = package_plugin.check_bundle(package_plugin.bundle_path(ROOT), files)
    archive = package_plugin.write_bundle(output / "candidate", files, metadata)
    second_files, second_metadata = package_plugin.collect_files(ROOT)
    second_files = package_plugin.check_bundle(package_plugin.bundle_path(ROOT), second_files)
    repeat = package_plugin.write_bundle(output / "repeat", second_files, second_metadata)
    require(archive.read_bytes() == repeat.read_bytes(), "Plugin archive is not reproducible")
    with zipfile.ZipFile(archive) as zipped:
        expected = {f"{metadata['plugin']}/{name}" for name in files}
        require(
            set(zipped.namelist()) == expected and len(zipped.namelist()) == len(expected), "Archive inventory differs"
        )
        for entry in zipped.infolist():
            name = entry.filename.removeprefix(metadata["plugin"] + "/")
            require(zipped.read(entry) == files[name][0], f"Archive bytes differ: {name}")
            mode = entry.external_attr >> 16
            require(stat.S_ISREG(mode) and stat.S_IMODE(mode) == files[name][1], f"Archive permissions differ: {name}")
        # Only extract this builder's archive after checking every entry name.
        zipped.extractall(output / "extracted")
    package = output / "extracted" / metadata["plugin"]
    details = validate_contained_package(package, schema)
    command = [sys.executable, "-m", "dev_tools.agent.skills.checks", "--skills-root", str(package / "skills")]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    (output / "skill-lint.log").write_text(result.stdout + result.stderr)
    require(result.returncode == 0, "Packaged skill lint failed; see skill-lint.log")
    return {
        "passed": True,
        **details,
        "archive_sha256": metadata["archive_sha256"],
        "source_commit": metadata["source_commit"],
        "source_skills_tree": metadata["source_skills_tree"],
        "packaging_matches_source_commit": metadata["packaging_matches_source_commit"],
        "schema_sha256": SCHEMA_SHA256,
        "reproducible_archive": True,
        "bundle_matches_source": True,
        "archive_bytes_and_modes_verified": True,
        "skill_lint": "passed",
        "publication_eligibility": "not assessed",
        "cryptographic_signature_trust": "not assessed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new output directory outside the checkout")
    parser.add_argument("--schema", type=Path, required=True, help="downloaded Agent Plugins 1.0.0 schema")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
        parser.error("Output must be outside the source checkout")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.exit(1, f"Cannot create check output: {exc}\n")
    try:
        status = run(output, args.schema)
    except Exception as exc:
        status = {"passed": False, "error": str(exc), "publication_eligibility": "not assessed"}
    (output / "results.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))
    return 0 if status["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
