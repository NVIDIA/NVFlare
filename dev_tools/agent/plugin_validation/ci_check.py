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
import io
import json
import mimetypes
import posixpath
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator
from PIL import Image, ImageFont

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
LIGHTNING_EVAL_CHECKPOINT = "evals/files/lightning-eval-only/litnet-eval.pt"
DICOM_EVAL_DIR = "evals/files/fedstats-image-dicom-dependency"
DICOM_EVAL_FILES = tuple(f"{DICOM_EVAL_DIR}/site-{site}/synthetic.dcm" for site in range(1, 4))
FIXTURE_HASHES = {
    LIGHTNING_EVAL_CHECKPOINT: "77967a8a70e1ca63c6b72b6ea4a71b03ea6d0c1ef1f74be90b30fc148d6cfb0a",
    DICOM_EVAL_FILES[0]: "7d180968d3c442651848926983aec8211505d2f011d20db0471fcc61628933b1",
    DICOM_EVAL_FILES[1]: "948151c13bcf64502a9228e74839b7c64cd2c7ce1ae7fd51ec1dc379def7f362",
    DICOM_EVAL_FILES[2]: "27009f31c8f7b5f22db5206eb7539f84b5f540f2db1655a4d41ca8af6a425dda",
}
TEXT_LIMIT = 256 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_benchmark_inputs(root, benchmark, launch):
    """Check the retained benchmark and its five-case inputs against the repository's release record."""
    record = json.loads(package_plugin.read_file(root, "evals/benchmark-inputs.json")[0])
    require(
        hashlib.sha256(benchmark).hexdigest() == record["benchmark_sha256"], "Benchmark differs from release record"
    )
    inputs = {"evals/launch-operator.json", "evals/config.json", "evals/evals.json"}
    for case in launch:
        for name in case["files"]:
            # The native evaluator accepts evals/files and evals/fixtures prefixes; other paths are suite-relative.
            inputs.add(name if name.startswith(("evals/files/", "evals/fixtures/")) else f"evals/{name}")
    hashes = record["inputs_sha256"]
    require(inputs == hashes.keys(), "Benchmark input inventory differs from release record")
    for name in sorted(inputs):
        data, _ = package_plugin.read_file(root, name)
        require(
            hashlib.sha256(data).hexdigest() == hashes[name], f"Benchmark input differs from release record: {name}"
        )


def validate_evaluation_cases(root, files):
    """Verify both externally selected suites against the shipped member skills and repository fixtures."""
    for suite, dataset in (("launch", "evals.json"), ("regression", "../regression-evals.json")):
        operator = json.loads(package_plugin.read_file(root, f"evals/{suite}-operator.json")[0])
        bindings = [{"target_relative_path": "../plugins/nvidia-nvflare", "dataset_path": dataset}]
        require(
            operator.get("schema_version") == 1 and operator.get("target_bindings") == bindings,
            f"Incorrect {suite} evaluation binding",
        )
        if suite == "launch":
            variants = operator.get("execution", {}).get("variants")
            require(
                variants in (["skill", "baseline"], ["baseline", "skill"]), "Launch requires skill and baseline arms"
            )
    for fixture, digest in FIXTURE_HASHES.items():
        data, _ = package_plugin.read_file(root, fixture)
        require(hashlib.sha256(data).hexdigest() == digest, f"Unexpected evaluation fixture contents: {fixture}")
    expected = []
    for skill in package_plugin.SKILLS:
        suite_path = f"skills/{skill}/evals/evals.json"
        suite = json.loads(files[suite_path][0])
        for original in suite["evals"]:
            row = dict(original)
            if skill == "nvflare-convert-pytorch" and row["id"] == "pytorch-convert-basic":
                revision = json.loads(
                    package_plugin.read_file(root, "dev_tools/agent/plugin_validation/pytorch-convert-basic-v2.json")[0]
                )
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
                    checkpoint = LIGHTNING_EVAL_CHECKPOINT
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
                row["files"] = list(DICOM_EVAL_FILES)
                row["prompt"] = row["prompt"].replace(
                    "/data/xray/site-{1,2,3}",
                    f"`{DICOM_EVAL_DIR}/site-{{1,2,3}}` in the evaluation workspace",
                )
            for name in row["files"]:
                if name.startswith("skills/"):
                    require(
                        package_plugin.read_file(root, name) == files.get(name), f"Regression fixture differs: {name}"
                    )
            expected.append(row)
    regression = json.loads(package_plugin.read_file(root, "regression-evals.json")[0])["evals"]
    require(len({row["id"] for row in expected}) == len(expected), "Member case IDs must be globally unique")
    require(regression == expected, "Regression suite differs from the expected versioned member projection")
    launch = json.loads(package_plugin.read_file(root, "evals/evals.json")[0])["evals"]
    require(tuple(row["id"] for row in launch) == LAUNCH_CASE_IDS, "Launch suite case inventory differs")
    require(launch == [row for row in expected if row["id"] in LAUNCH_CASE_IDS], "Launch suite cases differ")
    for row in launch:
        for fixture in row["files"]:
            if fixture.startswith("skills/"):
                require(
                    package_plugin.read_file(root, f"evals/{fixture}") == files[fixture],
                    f"Launch fixture differs: {fixture}",
                )
    if "BENCHMARK.md" in files:
        validate_benchmark_inputs(root, files["BENCHMARK.md"][0], launch)
    return len(launch)


def validate_marketplace_files(files):
    """Keep the install archive within the marketplace's file type and text size limits."""
    require(
        "evals.json" not in files
        and "regression-evals.json" not in files
        and {name for name in files if name.startswith("evals/")} == {"evals/config.json"},
        "Only the evaluator configuration belongs under the installable plugin's top-level evaluation paths",
    )
    for name, (data, _) in files.items():
        require(
            not data.startswith(b"%PDF-") and not zipfile.is_zipfile(io.BytesIO(data)),
            f"Unsupported marketplace file: {name}",
        )
        suffix = Path(name).suffix.lower()
        media_type = mimetypes.guess_type(name)[0] or ""
        if suffix in {".ttf", ".otf", ".ttc", ".woff", ".woff2"}:
            try:
                ImageFont.truetype(io.BytesIO(data), size=12)
            except OSError as exc:
                raise ValueError(f"Invalid font: {name}") from exc
        elif media_type.startswith("image/") and media_type != "image/svg+xml":
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
        else:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Unsupported marketplace file: {name}") from exc
            require(not any(b < 32 and b not in (9, 10, 12, 13) for b in data), f"Unsupported marketplace file: {name}")
            require(len(data) <= TEXT_LIMIT, f"Marketplace text exceeds 256 KiB: {name}")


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
    validate_marketplace_files(files)
    docs = [path for path in paths if path.suffix in (".md", ".html") and path.is_file()]
    problems = check_relative_doc_links(docs, package)
    require(not problems, "Broken package links: " + "; ".join(f"{p.file_path}:{p.line}: {p.target}" for p in problems))
    return {
        "component_count": len(inventory),
        "matched_resource_hashes": count,
        "documents_checked": len(docs),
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
    details["canonical_evaluation_cases"] = validate_evaluation_cases(ROOT, files)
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
