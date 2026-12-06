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

import hashlib
import json
import stat
import zipfile

import pytest

from dev_tools.agent import package_plugin as builder


@pytest.fixture
def snapshot(monkeypatch):
    # Model a Git tree with existing member attestations from an earlier release.
    manifest = dict.fromkeys(builder.IDENTITY_FIELDS, "value")
    manifest.update(name=builder.PLUGIN_NAME, version="1.1.0-dev.0")
    entries = {path: (b"data", "100644") for path in builder.ROOT_INPUTS}
    entries.update({path: (json.dumps(manifest).encode(), "100644") for path in builder.MANIFESTS})
    entries.update({f"skills/{skill}/SKILL.md": (b"skill instructions", "100644") for skill in builder.SKILLS})
    entries["skills/nvflare-autofl/scripts/run.py"] = (b"print('test')", "100755")
    entries["skills/README.md"] = (b"repository index", "100644")
    for name in ("skill-card.md", "skill.oms.sig", "BENCHMARK.md", ".eval-results/report.json"):
        entries[f"skills/nvflare-autofl/{name}"] = (b"historical evidence", "100644")

    def read_git(root, *args):
        if args == ("rev-parse", "HEAD"):
            return b"fixture-commit\n"
        if args == ("rev-parse", "fixture-commit:skills"):
            return b"fixture-skills-tree\n"
        if args[:4] == ("ls-tree", "-rz", "--full-tree", "fixture-commit"):
            return b"".join(
                f"{mode} blob {index}\t{path}\0".encode() for index, (path, (_, mode)) in enumerate(entries.items())
            )
        if args[:2] == ("cat-file", "blob"):
            return list(entries.values())[int(args[2])][0]
        raise AssertionError(f"Unexpected Git command: {args}")

    monkeypatch.setattr(builder, "git", read_git)
    return entries


def test_package_uses_committed_inputs_and_omits_historical_evidence(snapshot, tmp_path):
    for name in ("SKILL.OMS.SIG", "benchmark.md", ".EVAL-RESULTS/report.json"):
        snapshot[f"skills/nvflare-autofl/{name}"] = (b"historical evidence", "100644")
    (tmp_path / "private-local-notes.txt").write_text("local content")
    (tmp_path / "PLUGIN.md").write_text("uncommitted edits")
    files, metadata = builder.collect_files(tmp_path)
    assert metadata["source_commit"] == "fixture-commit"
    assert files["README.md"] == (snapshot["PLUGIN.md"][0], 0o644)
    assert files["skills/nvflare-autofl/scripts/run.py"][1] == 0o755
    assert set(files) == (
        set(builder.ROOT_INPUTS) - {"PLUGIN.md"}
        | {"README.md", "skills/nvflare-autofl/scripts/run.py"}
        | {f"skills/{skill}/SKILL.md" for skill in builder.SKILLS}
    )


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("skills/nvflare-autofl/references/linked", "120000"),
        ("skills/nvflare-autofl/assets/submodule", "160000"),
        ("skills/nvflare-autofl/assets/bad\\name", "100644"),
    ],
)
def test_unsafe_git_member_cannot_enter_archive(snapshot, tmp_path, name, mode):
    snapshot[name] = (b"content", mode)
    with pytest.raises(ValueError, match="regular Git file"):
        builder.collect_files(tmp_path)


def test_missing_manifest_and_mismatched_icon_are_rejected(snapshot, tmp_path):
    snapshot[builder.CLAUDE_ICON] = (b"different icon", "100644")
    with pytest.raises(ValueError, match="must match"):
        builder.collect_files(tmp_path)
    del snapshot[builder.MANIFESTS[1]]
    with pytest.raises(ValueError, match="Missing committed plugin inputs"):
        builder.collect_files(tmp_path)


@pytest.mark.parametrize(
    ("path", "data", "error"),
    [
        ("plugin.json", b'{"extensions":{"org.example":{"score":NaN}}}', "JSON compliant"),
        ("plugin.json", b'{"extensions":{"org.example":{"score":1e400}}}', "JSON compliant"),
        (".codex-plugin/plugin.json", b'{"interface":{"category":42,"category":"Tools"}}', "duplicate key 'category'"),
        (".codex-plugin/plugin.json", rb'{"interface":{"longDescription":"\ud800"}}', "utf-8"),
        (".cursor-plugin/plugin.json", "{}".encode("utf-16"), "utf-8"),
        (".claude-plugin/plugin.json", b"[]", "JSON object"),
    ],
)
def test_manifest_reader_rejects_unportable_json(snapshot, tmp_path, path, data, error):
    snapshot[path] = (data, "100644")
    with pytest.raises(ValueError, match=error) as exc:
        builder.collect_files(tmp_path)
    assert path in str(exc.value)


@pytest.mark.parametrize("version", ["1.0.2", "1.2.3-..", "01.2.3-alpha", "1.2.3-beta.01"])
def test_stable_and_invalid_versions_cannot_label_a_development_artifact(snapshot, tmp_path, version):
    manifest = json.loads(snapshot["plugin.json"][0])
    manifest["version"] = version
    snapshot["plugin.json"] = (json.dumps(manifest).encode(), "100644")
    with pytest.raises(ValueError, match="SemVer prerelease"):
        builder.collect_files(tmp_path)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("ReviewCase.md", "reviewcase.md"),
        ("Refs/a.md", "refs/b.md"),
        ("Refs", "refs/b.md"),
        ("refs/b.md", "refs"),
        ("caf\u00e9.md", "cafe\u0301.md"),
        ("Stra\u00dfe.md", "STRASSE.md"),
    ],
)
def test_writer_rejects_colliding_paths_before_creating_output(snapshot, tmp_path, first, second):
    directory = "skills/nvflare-autofl/references/"
    first, second = directory + first, directory + second
    snapshot[first] = (b"first file", "100644")
    snapshot[second] = (b"second file", "100644")
    files, metadata = builder.collect_files(tmp_path)
    output = tmp_path / "builds" / "candidate"
    with pytest.raises(ValueError, match="Conflicting package paths") as error:
        builder.write_bundle(output, files, metadata)
    assert repr(first) in str(error.value)
    assert repr(second) in str(error.value)
    assert not output.parent.exists()


@pytest.mark.parametrize(
    "name",
    [
        "refs/readme.md.",
        "refs /a.md",
        "refs/a?.md",
        "refs/AUX.md",
        "refs/NUL/guide.md",
        "refs/lPt² .tar.gz",
        "refs/with\ttab.md",
        "refs/sub\x1fdir/guide.md",
    ],
)
def test_writer_rejects_nonportable_windows_names_before_creating_output(tmp_path, name):
    output = tmp_path / "builds" / "candidate"
    with pytest.raises(ValueError, match="cannot be extracted portably") as error:
        builder.write_bundle(output, {name: (b"content", 0o644)}, {"plugin": "demo", "version": "1.0.0-dev.0"})
    assert repr(name) in str(error.value)
    assert not output.parent.exists()


def test_writer_accepts_names_that_resemble_windows_devices(tmp_path):
    files = {"refs/auxiliary.md": (b"notes", 0o644), "refs/COM10/guide.md": (b"guide", 0o644)}
    archive = builder.write_bundle(tmp_path / "candidate", files, {"plugin": "demo", "version": "1.0.0-dev.0"})
    with zipfile.ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == {f"demo/{path}" for path in files}


def test_reproducible_archive_contains_git_modes_and_hashes(snapshot, tmp_path):
    files, metadata = builder.collect_files(tmp_path)
    first = builder.write_bundle(tmp_path / "first", files, metadata)
    second = builder.write_bundle(tmp_path / "second", dict(reversed(files.items())), metadata)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as archive:
        assert archive.namelist() == [f"{builder.PLUGIN_NAME}/{name}" for name in sorted(files)]
        for name, (data, mode) in files.items():
            info = archive.getinfo(f"{builder.PLUGIN_NAME}/{name}")
            assert stat.S_ISREG(info.external_attr >> 16)
            assert stat.S_IMODE(info.external_attr >> 16) == mode
            assert archive.read(info) == data
            assert (first.parent / info.filename).read_bytes() == data
    provenance = json.loads((first.parent / "build-metadata.json").read_text())
    assert provenance["archive_sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert provenance["files"] == {name: hashlib.sha256(data).hexdigest() for name, (data, _) in files.items()}
    with pytest.raises(FileExistsError, match="new output directory"):
        builder.write_bundle(first.parent, files, metadata)
