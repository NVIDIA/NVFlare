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

"""Build and check the development plugin archive without running agents."""

import argparse
import hashlib
import io
import json
import mimetypes
import zipfile
from email.errors import HeaderParseError
from email.headerregistry import Address
from pathlib import Path

from jsonschema import Draft202012Validator
from PIL import Image, ImageFont
from pydantic_core import SchemaValidator, core_schema

from ci.check_relative_doc_links import check_relative_doc_links
from dev_tools.agent import package_plugin
from dev_tools.agent.plugin_validation import benchmark_inputs, evaluation_suites
from dev_tools.agent.skills.checks.lints import run_v1_lints

ROOT = Path(__file__).resolve().parents[3]
TEXT_LIMIT = 256 * 1024
SCHEMA_URL = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
SCHEMA_SHA256 = "0a4aad95ce337878ad38802ebf0daa3fde76abe3f65400c86bcbb1ec0b3ab883"
LISTING_URL = SchemaValidator(core_schema.url_schema(strict=True, allowed_schemes=["https"], host_required=True))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_supported_fields(label, data, supported_fields):
    unsupported = sorted(data.keys() - supported_fields)
    require(not unsupported, f"Unsupported {label} fields: {', '.join(unsupported)}")


def require_listing_text(data, field, limit=None):
    value = data.get(field)
    require(isinstance(value, str) and value.strip(), f"Missing listing text: {field}")
    if limit is not None:
        require(len(value) <= limit, f"Listing {field} exceeds {limit} characters")


def require_listing_url(data, field, limit=None):
    require_listing_text(data, field, limit)
    try:
        url = LISTING_URL.validate_python(data[field])
    except ValueError:
        raise ValueError(f"Listing {field} requires a valid HTTPS URL") from None
    require(url.username is None and url.password is None, f"Listing {field} URL contains embedded credentials")


def validate_listing_identity(manifest):
    require_listing_text(manifest, "description", 4000)
    author = manifest.get("author")
    require(isinstance(author, dict), "Missing listing author")
    # Cursor's author object supports only name and email.
    require_supported_fields("author", author, {"name", "email"})
    require_listing_text(author, "name", 120)
    if "email" in author:
        require_listing_text(author, "email", 320)
        try:
            Address(addr_spec=author["email"])
        except (HeaderParseError, ValueError) as exc:
            raise ValueError("Listing author.email requires an email address") from exc
    require_listing_url(manifest, "homepage", 2048)
    # Claude's directory drops non-HTTPS source links from the listing.
    require_listing_url(manifest, "repository")
    require(len(manifest["keywords"]) <= 25, "Listing keywords must contain at most 25 entries")


def load_schema(schema_path):
    data = schema_path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SCHEMA_SHA256, "Agent Plugins schema checksum differs")
    schema = json.loads(data)
    require(schema["$id"] == SCHEMA_URL, "Unexpected Agent Plugins schema identity")
    Draft202012Validator.check_schema(schema)
    return schema


def validate_marketplace_files(files):
    """Keep the install archive within the marketplace's file type and text size limits."""
    require(
        "evals.json" not in files
        and "regression-evals.json" not in files
        and {name for name in files if name.startswith("evals/")} <= {"evals/config.json"},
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
            # Some formats verify headers without decoding pixels.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
        else:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Unsupported marketplace file: {name}") from exc
            require(not any(b < 32 and b not in (9, 10, 12, 13) for b in data), f"Unsupported marketplace file: {name}")
            require(len(data) <= TEXT_LIMIT, f"Marketplace text exceeds 256 KiB: {name}")


def validate_png_icon(icon, min_side, max_side, max_bytes):
    require(0 < icon.stat().st_size <= max_bytes, f"{icon.name} must be at most {max_bytes} bytes")
    with icon.open("rb") as stream, Image.open(stream, formats=["PNG"]) as image:
        require(
            image.width == image.height and min_side <= image.width <= max_side,
            f"{icon.name} must be square and {min_side}–{max_side} px",
        )
        image.verify()
        # Pillow stops after the IEND length and type. Check the terminal chunk, including its CRC.
        stream.seek(stream.tell() - 8)
        require(stream.read() == b"\0\0\0\0IEND\xae\x42\x60\x82", f"{icon.name} has an invalid PNG IEND chunk")
    # Pillow verifies chunk checksums without decoding the pixels; decoding requires a fresh image.
    with Image.open(icon, formats=["PNG"]) as image:
        image.load()


def validate_codex_interface(package, interface):
    """Check portal metadata and the referenced icon in the package."""
    require(isinstance(interface, dict), "Missing Codex interface")
    text_limits = {"longDescription": 4000, "developerName": 80, "category": None}
    url_fields = ("websiteURL", "supportURL", "privacyPolicyURL", "termsOfServiceURL")
    icon_fields = ("logo", "composerIcon")
    require_supported_fields(
        "Codex interface",
        interface,
        {"displayName", "shortDescription", "capabilities", *text_limits, *url_fields, *icon_fields},
    )
    require(interface.get("displayName") == "NVIDIA FLARE", "Incorrect Codex displayName")
    subtitle = interface.get("shortDescription")
    require(
        isinstance(subtitle, str) and subtitle.strip() and len(subtitle) <= 30, "Invalid Codex subtitle (1–30 chars)"
    )
    for field, limit in text_limits.items():
        require_listing_text(interface, field, limit)
    for field in url_fields:
        require_listing_url(interface, field, 1024)
    capabilities = interface.get("capabilities")
    require(
        isinstance(capabilities, list)
        and len(capabilities) <= 20
        and all(isinstance(label, str) and label.strip() and len(label) <= 120 for label in capabilities),
        "Invalid Codex capabilities",
    )
    for field in icon_fields:
        require(interface.get(field) == f"./{package_plugin.PLUGIN_ICON}", f"Incorrect Codex {field} path")
    validate_png_icon(package / package_plugin.PLUGIN_ICON, min_side=48, max_side=4096, max_bytes=5 * 1024 * 1024)


def validate_manifests(package, schema):
    manifests = {
        name: package_plugin.parse_manifest(name, (package / name).read_bytes()) for name in package_plugin.MANIFESTS
    }
    canonical = manifests["plugin.json"]
    Draft202012Validator(schema).validate(canonical)
    validate_listing_identity(canonical)
    for path, manifest in manifests.items():
        require(
            all(manifest.get(key) == canonical.get(key) for key in package_plugin.IDENTITY_FIELDS),
            f"Plugin identity differs in {path}",
        )
        require(
            not manifest.get("mcpServers") and not manifest.get("hooks"), f"Unexpected MCP server or hooks in {path}"
        )
    for path in (".mcp.json", "hooks/hooks.json"):
        require(not (package / path).exists(), f"Unexpected plugin configuration: {path}")

    # Codex prefers an inline extension over the companion manifest this package uses.
    require(
        "com.openai" not in canonical.get("extensions", {}),
        "Remove the inline com.openai extension from plugin.json and define Codex metadata in .codex-plugin/plugin.json",
    )
    codex = manifests[".codex-plugin/plugin.json"]
    require_supported_fields(
        "Codex manifest", codex, {*package_plugin.IDENTITY_FIELDS, "skills", "requires_local_executor", "interface"}
    )
    require(codex.get("requires_local_executor") is True, "Codex local executor requirement is missing")
    require(codex.get("skills") == "./skills/", "Codex skill discovery path differs")
    validate_codex_interface(package, codex.get("interface"))

    cursor = manifests[".cursor-plugin/plugin.json"]
    claude = manifests[".claude-plugin/plugin.json"]
    # This skills-only plugin declares shared metadata, branding and skill discovery.
    for client, manifest, icon_field in (("Cursor", cursor, "logo"), ("Claude", claude, "icon")):
        require_supported_fields(
            f"{client} manifest", manifest, {*package_plugin.IDENTITY_FIELDS, "displayName", "skills", icon_field}
        )

    require(cursor.get("skills") == "./skills/", "Cursor skill discovery path differs")
    require(cursor.get("displayName") == "NVIDIA FLARE", "Incorrect Cursor displayName")
    require(cursor.get("logo") == package_plugin.PLUGIN_ICON, "Incorrect Cursor logo path")

    require(claude.get("skills", "./skills/") in ("./skills/", ["./skills/"]), "Claude skill discovery path differs")
    require(claude.get("displayName") == "NVIDIA FLARE", "Incorrect Claude displayName")
    require(claude.get("icon") == f"./{package_plugin.CLAUDE_ICON}", "Incorrect Claude directory icon path")
    validate_png_icon(package / package_plugin.CLAUDE_ICON, min_side=512, max_side=2048, max_bytes=2 * 1024 * 1024)
    require(
        (package / package_plugin.CLAUDE_ICON).read_bytes() == (package / package_plugin.PLUGIN_ICON).read_bytes(),
        "Claude icon differs from the packaged NVIDIA artwork",
    )


def verify_archive(archive, files, destination):
    """Compare every entry with the source inventory before extracting the archive."""
    with zipfile.ZipFile(archive) as zipped:
        package_plugin.verify_archive_contents(zipped, files)
        zipped.extractall(destination)
    return destination / package_plugin.PLUGIN_NAME


def lint_packaged_skills(skills, report_path):
    lint = run_v1_lints(skills)
    report_path.write_text(json.dumps(lint, indent=2) + "\n")
    require(lint["status"] == "ok", f"Packaged skill lint failed; see {report_path.name}")
    return lint["summary"]["evaluation_case_count"]


def run(output, schema_path):
    schema = load_schema(schema_path)
    files, metadata = package_plugin.collect_files(ROOT)
    validate_marketplace_files(files)
    archive = package_plugin.write_bundle(output / "candidate", files, metadata)
    repeat_files, repeat_metadata = package_plugin.collect_files(ROOT)
    repeat = package_plugin.write_bundle(output / "repeat", repeat_files, repeat_metadata)
    require(archive.read_bytes() == repeat.read_bytes(), "Plugin archive is not reproducible")
    package = verify_archive(archive, files, output / "extracted")
    validate_manifests(package, schema)

    skills = package / "skills"
    require({p.parent.name for p in skills.glob("*/SKILL.md")} == set(package_plugin.SKILLS), "Skill inventory differs")
    cases = lint_packaged_skills(skills, output / "skill-lint.json")
    docs = [p for p in package.rglob("*") if p.is_file() and p.suffix in (".md", ".html")]
    problems = check_relative_doc_links(docs, package)
    require(not problems, "Broken package links: " + "; ".join(f"{p.file_path}:{p.line}: {p.target}" for p in problems))
    candidate = archive.parent
    eval_counts = evaluation_suites.prepare_evaluation_suites(ROOT, files, metadata, candidate)
    require(eval_counts["regression_cases"] == cases, "Regression suite must include every packaged member case")
    (candidate / "evals/launch-inputs.json").write_text(
        json.dumps(benchmark_inputs.snapshot(candidate), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "passed": True,
        "source_commit": metadata["source_commit"],
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "reproducible_archive": True,
        "archive_bytes_and_modes_verified": True,
        "component_count": len(package_plugin.SKILLS),
        "member_evaluation_cases": cases,
        **eval_counts,
        "documents_checked": len(docs),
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
        status = {"passed": False, "error": str(exc)}
    report = json.dumps(status, indent=2)
    (output / "results.json").write_text(report + "\n")
    print(report)
    return 0 if status["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
