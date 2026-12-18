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

import hashlib
import json
import posixpath
import tempfile
from pathlib import Path, PurePosixPath

from dev_tools.agent import package_plugin
from dev_tools.agent.plugin_validation import starting_state

LAUNCH_CASE_IDS = (
    "huggingface-combined-fedstats-workflow-boundary",
    "lightning-eval-only-v2",
    "pytorch-convert-basic-v2",
    "fedstats-image-chest-png",
    "orient-global-negative-web-app",
)
ASSETS_DIR = "dev_tools/agent/plugin_validation/evals"
CHECKPOINT = "evals/files/lightning-eval-only/litnet-eval.pt"
STOPPED_REPORT = "autofl-report-stopped-campaign"


def fixture_public_path(name):
    """Resolve a native case's workspace path relative to an evals/ dataset directory."""
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or path.as_posix() != name:
        raise ValueError(f"Invalid evaluation fixture path: {name!r}")
    # Native suites preserve these two workspace prefixes but resolve them inside evals/.
    return name.removeprefix("evals/") if name.startswith(("evals/files/", "evals/fixtures/")) else name


def _evaluation_assets(root, commit):
    """Read the extra fixtures and settings from the same Git snapshot used to build the package."""
    required = {
        "config.json",
        "pytorch-convert-basic-v2.json",
        f"{STOPPED_REPORT}.json",
        fixture_public_path(CHECKPOINT),
    }
    assets = {}
    entries = package_plugin.git(root, "ls-tree", "-rz", f"{commit}:{ASSETS_DIR}")
    for entry in entries.rstrip(b"\0").split(b"\0"):
        header, name = entry.split(b"\t", 1)
        name = name.decode()
        if name in required or name.startswith("starting-state/"):
            mode, kind, oid = header.decode().split()
            if mode != "100644" or kind != "blob":
                raise ValueError(f"Expected a committed regular evaluation asset: {name}")
            assets[name] = package_plugin.git(root, "cat-file", "blob", oid)
    if required - assets.keys():
        raise ValueError(f"Missing committed evaluation assets: {sorted(required - assets.keys())}")
    return assets


def _member_inputs(skill, names, files, prompt):
    """Relocate the project and its explicit input paths together, without exposing the owning skill."""
    if not names:
        return {}, prompt
    for name in names:
        fixture_public_path(name)
    directory = posixpath.commonpath([posixpath.dirname(name) for name in names])
    project = {}
    for name in names:
        source = f"skills/{skill}/evals/{name}"
        if source not in files:
            raise ValueError(f"Missing evaluation fixture: {source}")
        relative = posixpath.relpath(name, directory or ".")
        project[relative] = files[source][0]
        prompt = prompt.replace(name.removeprefix("files/"), relative)
    return project, prompt


def _demo_prompt(prompt):
    """Relocate hosted paths without adding command approval or changing the isolation decision."""
    prompt = prompt.replace(
        "Expand $HOME once using the absolute home directory supplied by this trial.",
        "Substitute absolute paths for PYTHON (the trial's virtual environment interpreter),"
        " RUNNER (the installed plugin's run_job_campaign.py) and JOB (this project's job.py)."
        " Stop if any path is missing or ambiguous.",
    )
    prompt = prompt.replace("$HOME/.nvflare-venv/bin/python", '"$PYTHON"')
    prompt = prompt.replace("/workspace/skills/nvflare-autofl/scripts/run_job_campaign.py", '"$RUNNER"')
    prompt = prompt.replace("/workspace/input/demo/job.py", '"$JOB"')
    if "/workspace/" in prompt or "$HOME" in prompt:
        raise ValueError("Unresolved hosted path in Auto-FL plugin prompt")
    return prompt


def _project_case(skill, original, override, files, assets):
    """Project member routing and evaluation criteria onto the supplied plugin workspace."""
    row = dict(original)
    if row["id"] == "pytorch-convert-basic" and skill == "nvflare-convert-pytorch":
        for field in ("id", "files", "prompt", "expected_output"):
            row[field] = override[field]
        row["assertions"] = [*row["assertions"], *override["assertions"]]
    elif row["id"] == STOPPED_REPORT and skill == "nvflare-autofl-report":
        # The plugin exercises status and reporting on a full campaign, including its source snapshots.
        # The member's report-only archive describes a different experiment.
        report = json.loads(assets[f"{STOPPED_REPORT}.json"])
        row.update(files=[], prompt=report["prompt"], assertions=report["assertions"])
    elif row["id"] in starting_state.DEMO:
        row["prompt"] = _demo_prompt(row["prompt"])

    metadata = dict(row.pop("nvflare"))
    row["expected_skill"] = metadata.pop("expected_skill")
    prohibited = metadata.pop("negative_for", None)
    if prohibited == "*":
        row["routing"] = {"prohibits_any_skill": True}
    elif prohibited:
        row["routing"] = {"prohibited_skills": [prohibited]}
    if metadata:
        row["expected_behavior"] = "Source NVFlare grading references: " + json.dumps(metadata, sort_keys=True)

    case_id = row["id"]
    # A stable directory per case keeps different projects isolated without naming the expected route.
    directory = "projects/" + hashlib.sha256(case_id.encode()).hexdigest()[:16]
    project, row["prompt"] = _member_inputs(skill, row["files"], files, row["prompt"])
    extra = starting_state.project(case_id, files, assets)
    if extra is not None:
        for name, data in extra.items():
            if name in project and project[name] != data:
                raise ValueError(f"Conflicting starting fixture for {case_id}: {name}")
            project[name] = data
    starting_state.validate(case_id, project)
    if case_id == "lightning-eval-only" and skill == "nvflare-convert-lightning":
        row["id"] = "lightning-eval-only-v2"
        filename = PurePosixPath(CHECKPOINT).name
        project[filename] = assets[fixture_public_path(CHECKPOINT)]
        row["prompt"] += (
            f" Use the project-relative checkpoint `{filename}`. " "If it is missing, report it and stop the lookup."
        )
    elif skill == "nvflare-fed-stats":
        row["prompt"] = row["prompt"].replace("from the input directory", "from the project directory")

    public = {}
    for name, data in project.items():
        fixture_public_path(name)
        if any(member in name.casefold() for member in package_plugin.SKILLS):
            raise ValueError(f"Workspace fixture names must not disclose a member skill: {name}")
        public[f"{directory}/{name}"] = data
    if public:
        row["prompt"] += f"\n\nUse `{directory}` as the working directory for the supplied project."
        if (
            extra is not None
            or case_id in starting_state.DEMO
            or skill.startswith("nvflare-convert-")
            or (skill == "nvflare-fed-stats" and original["files"])
        ):
            row["setup"] = {**row.get("setup", {}), "workspace_writable": True}
    row["files"] = sorted(public)
    return row, public


def prepare_evaluation_suites(root, files, metadata, candidate_dir):
    """Stage both suites using the development package's committed source and portable operator settings."""
    destination = candidate_dir / "evals"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a fresh evaluation output: {destination}")
    assets = _evaluation_assets(root, metadata["source_commit"])
    runtime = json.loads(assets["config.json"])
    override = json.loads(assets["pytorch-convert-basic-v2.json"])
    cases = {}
    output = {}
    for skill in package_plugin.SKILLS:
        name = f"skills/{skill}/evals/evals.json"
        if name not in files:
            if skill == "nvflare-shared":
                continue
            raise ValueError(f"Missing member evaluation suite: {name}")
        source = json.loads(files[name][0])
        for original in source if isinstance(source, list) else source["evals"]:
            row, public = _project_case(skill, original, override, files, assets)
            if row["id"] in cases:
                raise ValueError(f"Duplicate evaluation case ID: {row['id']}")
            if output.keys() & public.keys():
                raise ValueError(f"Conflicting workspace paths for case: {row['id']}")
            output.update(public)
            cases[row["id"]] = row
    missing = set(LAUNCH_CASE_IDS) - cases.keys()
    if missing:
        raise ValueError(f"Missing launch cases: {sorted(missing)}")
    launch = [cases[case_id] for case_id in LAUNCH_CASE_IDS]
    regression = list(cases.values())
    diagnostics = {}
    for suite, dataset, rows in (("launch", "evals.json", launch), ("regression", "regression-evals.json", regression)):
        operator = {
            "schema_version": 1,
            "execution": {**runtime["execution"], "variants": ["skill", "baseline"]},
            "target_bindings": [{"target_relative_path": f"../{metadata['plugin']}", "dataset_path": dataset}],
        }
        for name, content in ((dataset, {"evals": rows}), (f"{suite}-operator.json", operator)):
            output[name] = (json.dumps(content, indent=2) + "\n").encode()
        fixtures = {name for row in rows for name in row["files"]}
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
