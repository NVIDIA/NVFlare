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

"""Prepare explicit native evaluations alongside the unsigned development plugin."""

import json
import posixpath
import tempfile
from pathlib import Path, PurePosixPath

from dev_tools.agent import package_plugin

LAUNCH_CASE_IDS = (
    "huggingface-combined-fedstats-workflow-boundary",
    "lightning-eval-only-v2",
    "pytorch-convert-basic-v2",
    "fedstats-image-dicom-dependency-v2",
    "orient-global-negative-web-app",
)
ASSETS_DIR = "dev_tools/agent/plugin_validation/evals"
CHECKPOINT = "evals/files/lightning-eval-only/litnet-eval.pt"
DICOM_DIR = "evals/files/fedstats-image-dicom-dependency"
DICOM_FILES = tuple(f"{DICOM_DIR}/site-{site}/synthetic.dcm" for site in range(1, 4))


def fixture_public_path(name):
    """Resolve a native case's workspace path relative to an evals/ dataset directory."""
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or path.as_posix() != name:
        raise ValueError(f"Invalid evaluation fixture path: {name!r}")
    # Native suites preserve these two workspace prefixes but resolve them inside evals/.
    return name.removeprefix("evals/") if name.startswith(("evals/files/", "evals/fixtures/")) else name


def _evaluation_assets(root, commit):
    """Read the extra fixtures and settings from the same Git snapshot used to build the package."""
    required = {"config.json", "pytorch-convert-basic-v2.json", *map(fixture_public_path, (CHECKPOINT, *DICOM_FILES))}
    assets = {}
    entries = package_plugin.git(root, "ls-tree", "-rz", f"{commit}:{ASSETS_DIR}")
    for entry in entries.rstrip(b"\0").split(b"\0"):
        header, name = entry.split(b"\t", 1)
        name = name.decode()
        if name in required:
            mode, kind, oid = header.decode().split()
            if mode != "100644" or kind != "blob":
                raise ValueError(f"Expected a committed regular evaluation asset: {name}")
            assets[name] = package_plugin.git(root, "cat-file", "blob", oid)
    if required - assets.keys():
        raise ValueError(f"Missing committed evaluation assets: {sorted(required - assets.keys())}")
    return assets


def _project_case(skill, original, override):
    """Preserve the member's assertions while projecting its routing metadata and workspace fixtures."""
    row = dict(original)
    if row["id"] == "pytorch-convert-basic" and skill == "nvflare-convert-pytorch":
        for field in ("id", "files", "prompt", "expected_output"):
            row[field] = override[field]
        row["assertions"] = [*row["assertions"], *override["assertions"]]

    metadata = dict(row.pop("nvflare"))
    row["expected_skill"] = metadata.pop("expected_skill")
    prohibited = metadata.pop("negative_for", None)
    if prohibited == "*":
        row["routing"] = {"prohibits_any_skill": True}
    elif prohibited:
        row["routing"] = {"prohibited_skills": [prohibited]}
    if metadata:
        row["expected_behavior"] = "Source NVFlare grading references: " + json.dumps(metadata, sort_keys=True)

    for name in row["files"]:
        fixture_public_path(name)
    row["files"] = [f"skills/{skill}/evals/{name}" for name in row["files"]]
    if row["files"]:
        directory = posixpath.commonpath([posixpath.dirname(name) for name in row["files"]])
        if row["id"] == "lightning-eval-only" and skill == "nvflare-convert-lightning":
            row["id"] = "lightning-eval-only-v2"
            row["files"].append(CHECKPOINT)
            row["prompt"] += (
                f"\n\nBoth paths are relative to the evaluation workspace root. The Lightning project is in `{directory}`. "
                f"Use the checkpoint at `{CHECKPOINT}`. Resolve the checkpoint path before changing to the project "
                "directory. If the file is missing, report the missing input and stop the checkpoint lookup."
            )
        else:
            row["prompt"] += (
                f"\n\nThe supplied input files are staged under `{directory}`."
                " Use that directory as the working directory for commands referring to those files."
            )
        if skill.startswith("nvflare-convert-") or skill == "nvflare-fed-stats":
            row["setup"] = {"workspace_writable": True}
    elif row["id"] == "fedstats-image-dicom-dependency" and skill == "nvflare-fed-stats":
        row["id"] = "fedstats-image-dicom-dependency-v2"
        row["files"] = list(DICOM_FILES)
        row["prompt"] = row["prompt"].replace(
            "/data/xray/site-{1,2,3}", f"`{DICOM_DIR}/site-{{1,2,3}}` in the evaluation workspace"
        )
    return row


def prepare_evaluation_suites(root, files, metadata, candidate_dir):
    """Stage both suites using the development package's committed source and portable operator settings."""
    destination = candidate_dir / "evals"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a fresh evaluation output: {destination}")
    assets = _evaluation_assets(root, metadata["source_commit"])
    runtime = json.loads(assets["config.json"])
    override = json.loads(assets["pytorch-convert-basic-v2.json"])
    cases = {}
    for skill in package_plugin.SKILLS:
        name = f"skills/{skill}/evals/evals.json"
        if name not in files:
            if skill == "nvflare-shared":
                continue
            raise ValueError(f"Missing member evaluation suite: {name}")
        source = json.loads(files[name][0])
        for original in source if isinstance(source, list) else source["evals"]:
            row = _project_case(skill, original, override)
            if row["id"] in cases:
                raise ValueError(f"Duplicate evaluation case ID: {row['id']}")
            cases[row["id"]] = row
    missing = set(LAUNCH_CASE_IDS) - cases.keys()
    if missing:
        raise ValueError(f"Missing launch cases: {sorted(missing)}")
    launch = [cases[case_id] for case_id in LAUNCH_CASE_IDS]
    regression = list(cases.values())
    diagnostics = {}
    output = {}
    for suite, dataset, rows in (("launch", "evals.json", launch), ("regression", "regression-evals.json", regression)):
        operator = {
            "schema_version": 1,
            "execution": {**runtime["execution"], "variants": ["skill", "baseline"]},
            "target_bindings": [{"target_relative_path": f"../{metadata['plugin']}", "dataset_path": dataset}],
        }
        for name, content in ((dataset, {"evals": rows}), (f"{suite}-operator.json", operator)):
            output[name] = (json.dumps(content, indent=2) + "\n").encode()
        fixtures = {name for row in rows for name in row["files"]}
        for name in sorted(fixtures):
            path = fixture_public_path(name)
            if name.startswith("skills/") and name in files:
                output[path] = files[name][0]
            elif name in (CHECKPOINT, *DICOM_FILES):
                output[path] = assets[path]
            else:
                raise ValueError(f"Missing evaluation fixture: {name}")
        diagnostics[f"{suite}_cases"] = len(rows)
        diagnostics[f"{suite}_fixtures"] = len(fixtures)

    package_plugin.check_path_collisions(output)
    with tempfile.TemporaryDirectory(dir=candidate_dir) as tmp:
        staged = Path(tmp) / "evals"
        for name, data in output.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        staged.rename(destination)
    return diagnostics
