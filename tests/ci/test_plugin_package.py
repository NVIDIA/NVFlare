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
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the committed plugin boundary without agents or optional SDK dependencies."""

import base64
import hashlib
import io
import json
import shutil
import stat
import zipfile

import pytest
from PIL import Image, UnidentifiedImageError

from dev_tools.agent import package_plugin
from dev_tools.agent.plugin_validation import ci_check


def test_root_suite_cannot_shadow_the_default(tmp_path):
    (tmp_path / "evals.json").write_text('{"evals": []}')
    with pytest.raises(ValueError, match="Ambiguous evaluation suite"):
        package_plugin.collect_files(tmp_path)


def test_codex_subtitle_accepts_30_characters_and_rejects_31():
    package = package_plugin.bundle_path(ci_check.ROOT)
    interface = json.loads((package / ".codex-plugin/plugin.json").read_text())["interface"]
    ci_check.validate_codex_interface(package, {**interface, "shortDescription": "x" * 30})
    with pytest.raises(ValueError, match="subtitle"):
        ci_check.validate_codex_interface(package, {**interface, "shortDescription": "x" * 31})


@pytest.mark.parametrize(
    "field",
    ["websiteURL", "supportURL", "privacyPolicyURL", "termsOfServiceURL", "logo", "composerIcon", "capabilities"],
)
def test_codex_listing_rejects_missing_required_fields(field):
    package = package_plugin.bundle_path(ci_check.ROOT)
    interface = json.loads((package / ".codex-plugin/plugin.json").read_text())["interface"]
    del interface[field]
    with pytest.raises(ValueError, match=field):
        ci_check.validate_codex_interface(package, interface)


def test_codex_icon_must_be_a_square_png(tmp_path):
    interface = json.loads((ci_check.ROOT / ".codex-plugin/plugin.json").read_text())["interface"]
    icon = tmp_path / package_plugin.PLUGIN_ICON
    icon.parent.mkdir()
    icon.write_bytes(b"<svg/>")
    with pytest.raises(UnidentifiedImageError):
        ci_check.validate_codex_interface(tmp_path, interface)
    Image.new("RGB", (48, 49)).save(icon)
    with pytest.raises(ValueError, match="square"):
        ci_check.validate_codex_interface(tmp_path, interface)


def test_claude_directory_requires_a_manifest_icon(tmp_path):
    package = shutil.copytree(package_plugin.bundle_path(ci_check.ROOT), tmp_path / "plugin")
    path = package / ".claude-plugin/plugin.json"
    manifest = json.loads(path.read_bytes())
    del manifest["icon"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Claude directory icon path"):
        ci_check.validate_contained_package(package, {})


def test_claude_directory_rejects_a_256_pixel_icon(tmp_path):
    package = shutil.copytree(package_plugin.bundle_path(ci_check.ROOT), tmp_path / "plugin")
    Image.new("RGB", (256, 256)).save(package / package_plugin.CLAUDE_ICON)
    with pytest.raises(ValueError, match="512–2048"):
        ci_check.validate_contained_package(package, {})


def test_release_evaluations_are_external_and_match_shipped_skills():
    files = package_plugin.read_bundle(package_plugin.bundle_path(ci_check.ROOT))
    ci_check.validate_marketplace_files(files)
    assert ci_check.validate_evaluation_cases(ci_check.ROOT, files) == 5


@pytest.fixture
def evaluation_root(tmp_path):
    for name in ("evals", "skills"):
        shutil.copytree(ci_check.ROOT / name, tmp_path / name)
    shutil.copyfile(ci_check.ROOT / "regression-evals.json", tmp_path / "regression-evals.json")
    override = "dev_tools/agent/plugin_validation/pytorch-convert-basic-v2.json"
    (tmp_path / override).parent.mkdir(parents=True)
    shutil.copyfile(ci_check.ROOT / override, tmp_path / override)
    return tmp_path


@pytest.fixture
def evaluated_files(evaluation_root):
    files = package_plugin.read_bundle(package_plugin.bundle_path(ci_check.ROOT))
    benchmark = b"Retained test benchmark\n"
    files["BENCHMARK.md"] = (benchmark, 0o644)
    path = evaluation_root / "evals/benchmark-inputs.json"
    record = json.loads(path.read_bytes())
    record["benchmark_sha256"] = hashlib.sha256(benchmark).hexdigest()
    path.write_text(json.dumps(record))
    return files


@pytest.mark.parametrize(
    "relative, message",
    [
        ("evals/skills/nvflare-convert-lightning/evals/files/hello-lightning/train.py", "Launch fixture differs"),
        ("skills/nvflare-convert-lightning/evals/files/hello-lightning/train.py", "Regression fixture differs"),
        (ci_check.LIGHTNING_EVAL_CHECKPOINT, "Unexpected evaluation fixture contents"),
        (ci_check.DICOM_EVAL_FILES[1], "Unexpected evaluation fixture contents"),
    ],
)
def test_external_evaluations_reject_fixture_drift(evaluation_root, relative, message):
    (evaluation_root / relative).write_bytes(b"changed fixture")
    files = package_plugin.read_bundle(package_plugin.bundle_path(ci_check.ROOT))
    with pytest.raises(ValueError, match=message):
        ci_check.validate_evaluation_cases(evaluation_root, files)


@pytest.mark.parametrize("suite", ["launch", "regression"])
def test_external_evaluations_require_correct_dataset_binding(evaluation_root, suite):
    path = evaluation_root / "evals" / f"{suite}-operator.json"
    operator = json.loads(path.read_bytes())
    operator["target_bindings"][0]["dataset_path"] = "wrong.json"
    path.write_text(json.dumps(operator))
    files = package_plugin.read_bundle(package_plugin.bundle_path(ci_check.ROOT))
    with pytest.raises(ValueError, match=f"Incorrect {suite} evaluation binding"):
        ci_check.validate_evaluation_cases(evaluation_root, files)


def test_launch_rejects_missing_baseline_even_before_signing(evaluation_root):
    path = evaluation_root / "evals/launch-operator.json"
    operator = json.loads(path.read_bytes())
    operator["execution"]["variants"] = ["skill"]
    path.write_text(json.dumps(operator))
    files = package_plugin.read_bundle(package_plugin.bundle_path(ci_check.ROOT))
    files.pop("BENCHMARK.md", None)
    with pytest.raises(ValueError, match="Launch requires skill and baseline arms"):
        ci_check.validate_evaluation_cases(evaluation_root, files)


def test_retained_benchmark_rejects_coordinated_case_edits(evaluation_root, evaluated_files):
    override = evaluation_root / "dev_tools/agent/plugin_validation/pytorch-convert-basic-v2.json"
    case = json.loads(override.read_bytes())
    case["expected_output"] += " Changed after the evaluation."
    override.write_text(json.dumps(case))
    for name in ("evals/evals.json", "regression-evals.json"):
        dataset = evaluation_root / name
        contents = json.loads(dataset.read_bytes())
        row = next(row for row in contents["evals"] if row["id"] == case["id"])
        row["expected_output"] = case["expected_output"]
        dataset.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="Benchmark input differs from release record: evals/evals.json"):
        ci_check.validate_evaluation_cases(evaluation_root, evaluated_files)


def test_benchmark_record_must_cover_all_staged_files(evaluation_root, evaluated_files):
    path = evaluation_root / "evals/benchmark-inputs.json"
    record = json.loads(path.read_bytes())
    del record["inputs_sha256"][ci_check.LIGHTNING_EVAL_CHECKPOINT]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Benchmark input inventory differs"):
        ci_check.validate_evaluation_cases(evaluation_root, evaluated_files)


def test_retained_benchmark_rejects_launch_config_edits_with_both_arms(evaluation_root, evaluated_files):
    path = evaluation_root / "evals/launch-operator.json"
    operator = json.loads(path.read_bytes())
    operator["execution"]["repetitions"] = 2
    path.write_text(json.dumps(operator))
    with pytest.raises(ValueError, match="Benchmark input differs from release record: evals/launch-operator.json"):
        ci_check.validate_evaluation_cases(evaluation_root, evaluated_files)


def test_benchmark_record_belongs_to_the_retained_report(evaluation_root, evaluated_files):
    evaluated_files["BENCHMARK.md"] = (b"Different report", 0o644)
    with pytest.raises(ValueError, match="Benchmark differs from release record"):
        ci_check.validate_evaluation_cases(evaluation_root, evaluated_files)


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


@pytest.fixture
def bundle(tmp_path):
    package = tmp_path / "plugin"
    expected = {"plugin.json": (b"{}\n", 0o644), "skills/demo/run.sh": (b"#!/bin/sh\n", 0o755)}
    package_plugin.sync_bundle(package, expected)
    return package, expected


def resource_statement(files):
    resources = [
        {"name": name, "algorithm": "sha256", "digest": hashlib.sha256(data).hexdigest()}
        for name, (data, _) in files.items()
    ]
    statement = json.dumps({"predicate": {"resources": resources}}).encode()
    payload = base64.b64encode(statement).decode("ascii")
    return json.dumps({"dsseEnvelope": {"payload": payload}}).encode()


@pytest.fixture
def signed_bundle(bundle):
    package, expected = bundle
    (package / "BENCHMARK.md").write_bytes(b"Checked benchmark\n")
    signature = resource_statement(package_plugin.read_bundle(package))
    (package / "plugin.oms.sig").write_bytes(signature)
    (package / "plugin.oms.sig").chmod(0o644)
    return package, expected, signature


@pytest.mark.parametrize("mutation", ["content", "mode", "missing", "extra", "symlink", "directory-symlink"])
def test_bundle_rejects_drift(bundle, tmp_path, mutation):
    package, expected = bundle
    target = package / "skills/demo/run.sh"
    if mutation == "content":
        target.write_bytes(b"changed\n")
    elif mutation == "mode":
        target.chmod(0o644)
    elif mutation == "missing":
        target.unlink()
    elif mutation == "extra":
        (package / "unexpected.txt").write_text("not a source input")
    elif mutation == "symlink":
        target.unlink()
        target.symlink_to(tmp_path / "missing")
    else:
        (package / "linked-directory").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="drift|Symlinks"):
        package_plugin.check_bundle(package, expected)


def test_source_change_requires_bundle_refresh(bundle):
    package, expected = bundle
    updated = {**expected, "plugin.json": (b'{"version":"2.0.0"}\n', 0o644)}
    with pytest.raises(ValueError, match="drift"):
        package_plugin.check_bundle(package, updated)
    package_plugin.sync_bundle(package, updated)
    assert package_plugin.check_bundle(package, updated) == updated


@pytest.mark.parametrize("evidence", sorted(package_plugin.VERIFICATION_FILES))
def test_evidence_retained_but_blocks_changed_inputs(bundle, evidence):
    package, expected = bundle
    payload = resource_statement(expected) if evidence == "plugin.oms.sig" else b"retained output bytes\n"
    (package / evidence).write_bytes(payload)
    package_plugin.sync_bundle(package, expected)
    actual = package_plugin.check_bundle(package, expected)
    assert actual[evidence][0] == payload
    updated = {**expected, "plugin.json": (b'{"version":"2.0.0"}\n', 0o644)}
    with pytest.raises(ValueError, match="fresh evaluation and signing required"):
        package_plugin.sync_bundle(package, updated)
    assert (package / "plugin.json").read_bytes() == expected["plugin.json"][0]
    assert (package / evidence).read_bytes() == payload


@pytest.mark.parametrize("path", ["skills/demo/eval-result.json", ".eval-results/eval-result.json", "plugin.sig.oms"])
def test_unrecognized_verification_paths_rejected(bundle, path):
    package, expected = bundle
    target = package / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("unexpected verification file")
    with pytest.raises(ValueError, match="drift"):
        package_plugin.check_bundle(package, expected)


def test_sync_refuses_to_delete_unexpected_files(bundle):
    package, expected = bundle
    target = package / "notes.txt"
    target.write_text("operator notes")
    with pytest.raises(ValueError, match="Review and remove"):
        package_plugin.sync_bundle(package, expected)
    assert target.read_text() == "operator notes"


def test_bundle_parent_cannot_be_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "plugins").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlinks"):
        package_plugin.bundle_path(tmp_path)
    assert not list(outside.iterdir())


@pytest.mark.parametrize(
    "path,error", [("BENCHMARK.md", "Signed resource hash mismatch"), ("handoff-manifest.json", "Files absent")]
)
def test_signed_bundle_rejects_modified_or_unlisted_verification_output(signed_bundle, path, error):
    package, expected, _ = signed_bundle
    (package / path).write_bytes(b"unverified content\n")
    with pytest.raises(ValueError, match=error):
        package_plugin.check_bundle(package, expected)


def test_signed_bundle_rejects_missing_verification_output(signed_bundle):
    package, expected, _ = signed_bundle
    (package / "BENCHMARK.md").unlink()
    with pytest.raises(ValueError, match="unexpected resource.*BENCHMARK"):
        package_plugin.check_bundle(package, expected)


def test_archive_preserves_verification_outputs_and_records_their_hashes(signed_bundle, tmp_path):
    package, expected, signature = signed_bundle
    files = package_plugin.check_bundle(package, expected)
    metadata = {"plugin": "demo", "version": "1.0.0", "plugin_signature_verified": False, "files": {}}
    output = tmp_path / "archive"
    archive = package_plugin.write_bundle(output, files, metadata)
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.read("demo/plugin.oms.sig") == signature
        assert stat.S_IMODE(zipped.getinfo("demo/plugin.oms.sig").external_attr >> 16) == 0o644
    assert (output / "demo/plugin.oms.sig").read_bytes() == signature
    recorded = json.loads((output / "build-metadata.json").read_text())
    assert recorded["files"]["plugin.oms.sig"] == hashlib.sha256(signature).hexdigest()
    assert set(recorded["files"]) == set(files)
    assert recorded["plugin_signature_present"] is True
    assert recorded["plugin_signature_verified"] is False
