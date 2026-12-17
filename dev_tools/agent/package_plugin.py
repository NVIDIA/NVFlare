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

"""Build an unsigned NVIDIA FLARE development plugin from the committed Git HEAD."""

import argparse
import hashlib
import json
import re
import stat
import subprocess
import tempfile
import unicodedata
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

PLUGIN_NAME = "nvidia-nvflare"
SKILLS = (
    "nvflare-autofl",
    "nvflare-autofl-report",
    "nvflare-convert-huggingface",
    "nvflare-convert-lightning",
    "nvflare-convert-pytorch",
    "nvflare-diagnose-job",
    "nvflare-fed-stats",
    "nvflare-orient-first-if-framework-unknown",
    "nvflare-shared",
)
MANIFESTS = ("plugin.json", ".claude-plugin/plugin.json", ".codex-plugin/plugin.json", ".cursor-plugin/plugin.json")
IDENTITY_FIELDS = ("name", "version", "description", "author", "homepage", "repository", "license", "keywords")
PLUGIN_ICON = "assets/nvidia.png"
CLAUDE_ICON = ".claude-plugin/icon.png"
WINDOWS_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    prefix + digit for prefix in ("COM", "LPT") for digit in "123456789¹²³"
}
# A development build must have a SemVer prerelease label. Numeric core and
# prerelease identifiers cannot have leading zeroes (SemVer 2.0.0, §2 and §9).
NUMBER = r"(?:0|[1-9][0-9]*)"
PRERELEASE_ID = rf"(?:{NUMBER}|[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*)"
DEVELOPMENT_VERSION = re.compile(
    rf"{NUMBER}\.{NUMBER}\.{NUMBER}-{PRERELEASE_ID}(?:\.{PRERELEASE_ID})*(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
ROOT_INPUTS = (*MANIFESTS, PLUGIN_ICON, CLAUDE_ICON, "PLUGIN.md", "LICENSE", "LICENSE-CC-BY-4.0", "CONTRIBUTING.md")
# Exclude previous attestations under every spelling that case-folds to these names.
MEMBER_EVIDENCE = {
    ".eval-results",
    "benchmark.md",
    "skill.oms.sig",
    "skill-card.md",
    "skill-card.json",
    "eval-result.json",
    "eval-results.json",
    "handoff-manifest.json",
    "overall-score.json",
}


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def parse_manifest(name: str, content: bytes) -> dict:
    """Read the same unambiguous UTF-8 JSON object in the builder and package checker."""

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    try:
        manifest = json.loads(content.decode("utf-8"), object_pairs_hook=unique_keys)
        # Python accepts non-finite numbers and unpaired surrogate escapes that client JSON readers reject.
        json.dumps(manifest, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except ValueError as exc:
        raise ValueError(f"Invalid manifest {name}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Expected a JSON object in {name}")
    return manifest


def collect_files(root: Path) -> tuple[dict[str, tuple[bytes, int]], dict]:
    """Read one immutable tree, including its executable bits, independently of the working copy."""
    commit = git(root, "rev-parse", "HEAD").decode().strip()
    listing = git(root, "ls-tree", "-rz", "--full-tree", commit, "--", *ROOT_INPUTS, "skills")
    files = {}
    members = set()
    for entry in listing.split(b"\0"):
        if not entry:
            continue
        header, raw_name = entry.split(b"\t", 1)
        mode, _, oid = header.decode().split()
        name = raw_name.decode()
        parts = PurePosixPath(name).parts
        if name not in ROOT_INPUTS:
            if len(parts) == 3 and parts[0] == "skills" and parts[2] == "SKILL.md":
                members.add(parts[1])
            if (
                len(parts) < 3
                or parts[0] != "skills"
                or parts[1] not in SKILLS
                or parts[2].casefold() in MEMBER_EVIDENCE
            ):
                continue
        if "\\" in name or ".." in parts or mode not in {"100644", "100755"}:
            raise ValueError(f"Expected a regular Git file with a portable package path: {name} (mode {mode})")
        destination = "README.md" if name == "PLUGIN.md" else name
        files[destination] = git(root, "cat-file", "blob", oid), stat.S_IMODE(int(mode, 8))
    if members != set(SKILLS):
        raise ValueError(f"Expected the nine plugin skills; found {sorted(members)}")
    missing = {"README.md" if name == "PLUGIN.md" else name for name in ROOT_INPUTS} - files.keys()
    if missing:
        raise ValueError(f"Missing committed plugin inputs: {sorted(missing)}")
    if files[CLAUDE_ICON] != files[PLUGIN_ICON]:
        raise ValueError(f"{CLAUDE_ICON} must match {PLUGIN_ICON}")

    canonical = parse_manifest("plugin.json", files["plugin.json"][0])
    version = canonical["version"]
    if canonical["name"] != PLUGIN_NAME or not isinstance(version, str) or not DEVELOPMENT_VERSION.fullmatch(version):
        raise ValueError(f"Expected {PLUGIN_NAME} with a SemVer prerelease version")
    for path in MANIFESTS[1:]:
        manifest = parse_manifest(path, files[path][0])
        if any(manifest[field] != canonical[field] for field in IDENTITY_FIELDS):
            raise ValueError(f"Shared plugin metadata differs: {path}")
    metadata = {
        "plugin": PLUGIN_NAME,
        "version": version,
        "source_commit": commit,
        "source_skills_tree": git(root, "rev-parse", f"{commit}:skills").decode().strip(),
        "skill_directories": list(SKILLS),
        "plugin_signature_present": False,
    }
    return files, metadata


def check_path_collisions(names: Iterable[str]) -> None:
    """Reject aliases of files and directories on case-insensitive, normalizing filesystems."""
    seen = {}
    for name in names:
        parts = name.split("/")
        # Ordinary Windows path components cannot contain ASCII control characters or this punctuation.
        if any(ord(c) < 32 or c in '<>:"|?*' for c in name):
            raise ValueError(f"Package path cannot be extracted portably: {name!r}")
        for depth, part in enumerate(parts, start=1):
            # Windows resolves device names even with spaces before a file extension.
            stem = part.partition(".")[0].rstrip(" ").upper()
            if part.endswith((".", " ")) or stem in WINDOWS_DEVICE_NAMES:
                raise ValueError(f"Package path cannot be extracted portably: {name!r}")
            prefix = "/".join(parts[:depth])
            folded = unicodedata.normalize("NFD", prefix).casefold()
            key = unicodedata.normalize("NFD", folded)
            # Identically spelled directories can be shared by many files.
            entry = (prefix, prefix == name)
            previous_entry, previous_name = seen.setdefault(key, (entry, name))
            if previous_entry != entry:
                raise ValueError(f"Conflicting package paths: {previous_name!r} and {name!r}")


def verify_archive_contents(zipped: zipfile.ZipFile, files: dict[str, tuple[bytes, int]]) -> None:
    """Compare a development ZIP with the complete file inventory, including executable bits."""
    prefix = PLUGIN_NAME + "/"
    expected = {prefix + name for name in files}
    entries = zipped.infolist()
    if len(entries) != len(expected) or {entry.filename for entry in entries} != expected:
        raise ValueError("Archive files differ")
    for entry in entries:
        name = entry.filename.removeprefix(prefix)
        data, mode = files[name]
        if (entry.external_attr >> 16) != (stat.S_IFREG | mode):
            raise ValueError(f"Archive permissions differ: {name}")
        if zipped.read(entry) != data:
            raise ValueError(f"Archive bytes differ: {name}")


def write_bundle(output: Path, files: dict[str, tuple[bytes, int]], metadata: dict) -> Path:
    """Publish the complete directory and reproducible ZIP at a fresh output path."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    check_path_collisions(files)
    output.parent.mkdir(parents=True, exist_ok=True)
    archive_name = f"{metadata['plugin']}-{metadata['version']}.zip"
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        staging = Path(work)
        package = staging / metadata["plugin"]
        archive = staging / archive_name
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
            for relative, (data, mode) in sorted(files.items()):
                path = package / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                path.chmod(mode)
                info = zipfile.ZipInfo(f"{package.name}/{relative}", date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | mode) << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                bundle.writestr(info, data)
        archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
        build = {
            **metadata,
            "archive_sha256": archive_hash,
            "files": {path: hashlib.sha256(data).hexdigest() for path, (data, _) in files.items()},
        }
        (staging / "build-metadata.json").write_text(json.dumps(build, indent=2, sort_keys=True) + "\n")
        (staging / "SHA256SUMS").write_text(f"{archive_hash}  {archive.name}\n")
        staging.rename(output)
    return output / archive_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new output directory outside the source checkout")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.output.resolve().is_relative_to(root):
        parser.error("Choose an output directory outside the source checkout")
    try:
        files, metadata = collect_files(root)
        archive = write_bundle(args.output, files, metadata)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Plugin packaging failed: {exc}\n")
    print(f"Built {archive} from Git commit {metadata['source_commit']} ({len(files)} files)")


if __name__ == "__main__":
    main()
