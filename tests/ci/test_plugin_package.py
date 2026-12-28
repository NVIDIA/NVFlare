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

"""Check the marketplace manifests and archive boundary using CI's lightweight dependencies."""

import io
import json
import shutil
import stat
import zipfile

import pytest
from PIL import Image, PngImagePlugin, UnidentifiedImageError

from dev_tools.agent import package_plugin
from dev_tools.agent.plugin_validation import ci_check


@pytest.fixture
def package(tmp_path):
    for path in (*package_plugin.MANIFESTS, package_plugin.PLUGIN_ICON, package_plugin.CLAUDE_ICON):
        target = tmp_path / path
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(ci_check.ROOT / path, target)
    return tmp_path


@pytest.mark.parametrize(
    ("client", "field", "value", "error"),
    [
        ("claude", "displayName", "", "Claude displayName"),
        ("claude", "icon", "./assets/nvidia.png", "Claude directory icon"),
        ("claude", "agents", 42, "Unsupported Claude manifest fields: agents"),
        ("claude", "displayNmae", "NVIDIA FLARE", "Unsupported Claude manifest fields: displayNmae"),
        ("cursor", "displayName", None, "Cursor displayName"),
        ("cursor", "agents", 42, "Unsupported Cursor manifest fields: agents"),
        ("cursor", "icon", "./assets/nvidia.png", "Unsupported Cursor manifest fields: icon"),
        ("cursor", "logo", "../assets/nvidia.png", "Cursor logo"),
        ("cursor", "skills", "../skills", "Cursor skill discovery"),
        ("codex", "requires_local_executor", False, "Codex local executor"),
        ("codex", "apps", 42, "Unsupported Codex manifest fields: apps"),
        ("codex", "apps", "./apps.json", "Unsupported Codex manifest fields: apps"),
        ("claude", "version", "0.1.2", "Plugin identity"),
        ("cursor", "mcpServers", {"test": {}}, "Unexpected MCP server"),
        ("claude", "hooks", {"SessionStart": []}, "Unexpected MCP server or hooks"),
    ],
)
def test_invalid_client_manifest(package, client, field, value, error):
    path = package / f".{client}-plugin/plugin.json"
    manifest = json.loads(path.read_bytes())
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        ci_check.validate_manifests(package, {})


@pytest.mark.parametrize(
    "field",
    [
        "displayName",
        "longDescription",
        "developerName",
        "category",
        "websiteURL",
        "supportURL",
        "privacyPolicyURL",
        "termsOfServiceURL",
        "logo",
        "composerIcon",
    ],
)
def test_required_codex_fields(package, field):
    interface = json.loads((package / ".codex-plugin/plugin.json").read_bytes())["interface"]
    del interface[field]
    with pytest.raises(ValueError, match=field):
        ci_check.validate_codex_interface(package, interface)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("author", {"email": "team@example.org"}, "name"),
        ("author", {"name": "NVIDIA", "url": "https://example.org"}, "author fields: url"),
        ("author", {"name": "NVIDIA", "email": "invalid"}, "author.email"),
        ("author", {"name": "a" * 121}, "name"),
        ("description", "d" * 4001, "description"),
        ("homepage", "relative/path", "homepage"),
        ("repository", "https://no such host/repo", "repository"),
        ("repository", "ssh://git@example.org/team/repo.git", "repository"),
        ("keywords", ["skill"] * 26, "keywords"),
    ],
)
def test_shared_metadata_must_fit_all_client_listings(package, field, value, error):
    for manifest_path in package_plugin.MANIFESTS:
        path = package / manifest_path
        data = json.loads(path.read_bytes())
        data[field] = value
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        ci_check.validate_manifests(package, {})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("longDescription", None),
        ("longDescription", "d" * 4001),
        ("developerName", "n" * 81),
        ("category", " "),
        ("websiteURL", "https://example.org/" + "x" * 1024),
        ("supportURL", "https://example.org:invalid/"),
        ("supportURL", "https://user:password@example.org/support"),
        ("websiteURL", "https://example.org/%zz"),
        ("websiteURL", "https://example%2Forg"),
        ("supportURL", "https://127.0.0.999"),
        ("privacyPolicyURL", "https://exa\nmple.org/privacy"),
    ],
)
def test_codex_submission_rejects_invalid_listing_metadata(package, field, value):
    interface = json.loads((package / ".codex-plugin/plugin.json").read_bytes())["interface"]
    with pytest.raises(ValueError, match=field):
        ci_check.validate_codex_interface(package, {**interface, field: value})


def test_listing_allows_https_urls_with_ports_and_escaped_paths(package):
    iface = json.loads((package / ".codex-plugin/plugin.json").read_bytes())["interface"]
    url = "https://[2001:db8::1]:8443/tools%20and%20skills?q=a%2Fb#guide"
    ci_check.validate_codex_interface(package, {**iface, "websiteURL": url})


@pytest.mark.parametrize("value", [42, "#76B900"])
def test_codex_companion_rejects_unsupported_interface_field(package, value):
    path = package / ".codex-plugin/plugin.json"
    manifest = json.loads(path.read_bytes())
    manifest["interface"]["brandColor"] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsupported Codex interface fields: brandColor"):
        ci_check.validate_manifests(package, {})


@pytest.mark.parametrize("field", ["longDescription", "developerName", "category"])
def test_codex_companion_rejects_numeric_text_fields(package, field):
    path = package / ".codex-plugin/plugin.json"
    manifest = json.loads(path.read_bytes())
    manifest["interface"][field] = 42
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=field):
        ci_check.validate_manifests(package, {})


@pytest.mark.parametrize("override", [{}, {"interface": {"longDescription": 42}}])
def test_inline_codex_extension_cannot_override_companion(package, override):
    path = package / "plugin.json"
    manifest = json.loads(path.read_bytes())
    manifest["extensions"] = {"com.openai": override}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=r"com\.openai"):
        ci_check.validate_manifests(package, {})


def test_codex_accepts_other_plugin_extensions(package):
    path = package / "plugin.json"
    manifest = json.loads(path.read_bytes())
    manifest["extensions"] = {"org.example": {}}
    path.write_text(json.dumps(manifest))
    ci_check.validate_manifests(package, {})


def test_codex_subtitle_accepts_30_characters_and_rejects_31(package):
    interface = json.loads((package / ".codex-plugin/plugin.json").read_bytes())["interface"]
    ci_check.validate_codex_interface(package, {**interface, "shortDescription": "x" * 30})
    with pytest.raises(ValueError, match="subtitle"):
        ci_check.validate_codex_interface(package, {**interface, "shortDescription": "x" * 31})


def test_icons_are_opened_inside_the_package(package):
    icon = package / package_plugin.CLAUDE_ICON
    Image.new("RGB", (256, 256)).save(icon)
    with pytest.raises(ValueError, match="512–2048"):
        ci_check.validate_manifests(package, {})
    (package / package_plugin.PLUGIN_ICON).write_bytes(b"<svg/>")
    with pytest.raises(UnidentifiedImageError):
        ci_check.validate_manifests(package, {})


@pytest.mark.parametrize("name", ["evals.json", "regression-evals.json", "evals/evals.json", "evals/files/input.txt"])
def test_package_rejects_external_eval_inputs(name):
    files = {"evals/config.json": (b"{}", 0o644), name: (b"{}", 0o644)}
    with pytest.raises(ValueError, match="top-level evaluation paths"):
        ci_check.validate_marketplace_files(files)


def test_marketplace_counts_text_bytes_and_allows_images():
    data = "é".encode() * (256 * 1024 // 2)
    icon = io.BytesIO()
    Image.new("RGB", (8, 8)).save(icon, format="PNG")
    files = {"evals/config.json": (b"{}", 0o644), "notes.md": (data, 0o644), "logo.png": (icon.getvalue(), 0o644)}
    ci_check.validate_marketplace_files(files)
    files["notes.md"] = (data + b"\n", 0o644)
    with pytest.raises(ValueError, match=r"exceeds 256 KiB: notes.md"):
        ci_check.validate_marketplace_files(files)


def test_marketplace_rejects_zip_appended_to_valid_image():
    image = io.BytesIO()
    Image.new("RGB", (8, 8)).save(image, format="PNG")
    with zipfile.ZipFile(image, mode="a") as archive:
        archive.writestr("fixture.txt", "test data")
    files = {"evals/config.json": (b"{}", 0o644), "logo.png": (image.getvalue(), 0o644)}
    with pytest.raises(ValueError, match=r"Unsupported marketplace file: logo\.png"):
        ci_check.validate_marketplace_files(files)


@pytest.mark.parametrize("data", [b"\x00\x00DICM", b"%PDF-1.4\n", b"\xff\xfe", b"message\x03"])
def test_marketplace_rejects_nontext_even_with_text_suffix(data):
    with pytest.raises(ValueError, match=r"Unsupported marketplace file: fixture.txt"):
        ci_check.validate_marketplace_files({"evals/config.json": (b"{}", 0o644), "fixture.txt": (data, 0o644)})


def test_marketplace_requires_a_readable_font_to_exempt_it_from_the_text_limit():
    oversized_text = b"true" + b" " * (256 * 1024)
    with pytest.raises(ValueError, match=r"Invalid font: notes.ttf"):
        ci_check.validate_marketplace_files({"evals/config.json": (b"{}", 0o644), "notes.ttf": (oversized_text, 0o644)})


def test_marketplace_image_requires_decodable_pixels():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="BMP")
    bitmap = buffer.getvalue()
    pixel_offset = int.from_bytes(bitmap[10:14], "little")
    ci_check.validate_marketplace_files({"asset.bmp": (bitmap, 0o644)})
    with pytest.raises(OSError):
        ci_check.validate_marketplace_files({"asset.bmp": (bitmap[:pixel_offset], 0o644)})


def test_schema_is_pinned_before_reading_it(tmp_path):
    substitute = tmp_path / "schema.json"
    substitute.write_text("{}")
    with pytest.raises(ValueError, match="schema checksum"):
        ci_check.load_schema(substitute)


@pytest.mark.parametrize("wrapped", [True, False], ids=["evals-object", "top-level-list"])
def test_packaged_skill_case_count_uses_both_supported_suite_formats(tmp_path, wrapped):
    skills = tmp_path / "skills"
    member = skills / "nvflare-fed-stats"
    shutil.copytree(ci_check.ROOT / "skills" / member.name, member)
    suite = member / "evals" / "evals.json"
    source = json.loads(suite.read_bytes())
    cases = source["evals"] if isinstance(source, dict) else source
    suite.write_text(json.dumps({"evals": cases} if wrapped else cases))

    count = ci_check.lint_packaged_skills(skills, tmp_path / "skill-lint.json")

    assert count == len(cases) > 0


@pytest.mark.parametrize(
    ("archived", "mode", "name", "error"),
    [(b"changed", 0o644, "a", "bytes"), (b"ok", 0o755, "a", "permissions"), (b"ok", 0o644, "../a", "files")],
)
def test_archive_must_match_source_before_extraction(tmp_path, archived, mode, name, error):
    archive = tmp_path / "candidate.zip"
    entry = zipfile.ZipInfo(f"{package_plugin.PLUGIN_NAME}/{name}")
    entry.external_attr = (stat.S_IFREG | mode) << 16
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(entry, archived)

    extracted = tmp_path / "extracted"
    with pytest.raises(ValueError, match=error):
        ci_check.verify_archive(archive, {"a": (b"ok", 0o644)}, extracted)
    assert not extracted.exists()


def test_icon_with_valid_chunk_checksums_must_decode(package):
    icon = package / package_plugin.PLUGIN_ICON
    with icon.open("wb") as stream:
        stream.write(b"\x89PNG\r\n\x1a\n")
        for kind, data, _ in PngImagePlugin.getchunks(Image.new("RGB", (512, 512))):
            PngImagePlugin.putchunk(stream, kind, b"invalid compressed pixels" if kind == b"IDAT" else data)
    (package / package_plugin.CLAUDE_ICON).write_bytes(icon.read_bytes())
    with pytest.raises(OSError):
        ci_check.validate_manifests(package, {})


def test_icon_must_have_complete_iend_checksum(package):
    icon = package / package_plugin.PLUGIN_ICON
    icon.write_bytes(icon.read_bytes()[:-4])
    (package / package_plugin.CLAUDE_ICON).write_bytes(icon.read_bytes())
    with pytest.raises(ValueError, match="IEND"):
        ci_check.validate_manifests(package, {})
