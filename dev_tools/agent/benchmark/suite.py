# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage the eight-case development benchmark alongside an unsigned plugin build."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from dev_tools.agent import package_plugin
from dev_tools.agent.benchmark.campaign_fixtures import stage_campaign

HISTORICAL_REF = "3e11c2f0e8f3738d14da33f1fb039fc3c16f591e"
HISTORICAL_CASES = (
    "huggingface-combined-fedstats-workflow-boundary",
    "lightning-eval-only-v2",
    "pytorch-convert-basic-v2",
    "fedstats-image-dicom-dependency-v2",
    "orient-global-negative-web-app",
)
POSITIVE_CASES = ("autofl-natural-phrasing-low-accuracy", "autofl-report-stopped-campaign")
ACTIVE_CASE = "autofl-report-active-negative"
CASE_IDS = (*HISTORICAL_CASES, *POSITIVE_CASES, ACTIVE_CASE)
FIXTURES = Path(__file__).parent / "fixtures"
REPOSITORY = Path(__file__).resolve().parents[3]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def historical_suite(repository, suite):
    tree = f"{HISTORICAL_REF}:plugins/nvidia-nvflare/evals"
    try:
        files = package_plugin.git(repository, "ls-tree", "-rz", tree)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Fetch NVFlare's 2.9 history to make {HISTORICAL_REF} available.") from exc
    for entry in files.split(b"\0"):
        if not entry:
            continue
        details, name = entry.split(b"\t", 1)
        mode, kind, oid = details.split()
        if kind != b"blob" or mode != b"100644":
            raise ValueError(f"Unexpected historical fixture type: {name!r}")
        path = suite / name.decode()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(package_plugin.git(repository, "cat-file", "blob", oid.decode()))
    data = json.loads((suite / "evals.json").read_bytes())
    if tuple(row["id"] for row in data["evals"]) != HISTORICAL_CASES:
        raise ValueError("Historical case selection changed")
    return data


def autofl_cases():
    rows = json.loads((Path(__file__).parent / "autofl_cases.json").read_bytes())
    if tuple(row["id"] for row in rows) != (*POSITIVE_CASES, ACTIVE_CASE):
        raise ValueError("Auto-FL case selection changed")
    for row in rows:
        (project,) = row["files"]
        row["setup"] = {
            "workspace_root_bindings": [{"name": "PROJECT_ROOT", "workspace_relative_path": project}],
            "workspace_writable": True,
        }
    return rows


def prepare(plugin_source, output):
    """Publish a fresh run directory only after collecting every benchmark input."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output path: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "benchmark"
        suite = staged / "workload/evals"
        data = historical_suite(REPOSITORY, suite)
        data["description"] = "Five released plugin workflows and three Auto-FL development workflows."
        data["evals"].extend(autofl_cases())
        job = suite / "fixtures/optimize/job"
        job.mkdir(parents=True)
        for filename in ("job.py", "client.py", "train.csv", "validation.csv"):
            shutil.copyfile(FIXTURES / "optimize" / filename, job / filename)
        for name in ("stopped", "active"):
            stage_campaign(suite / "fixtures" / name / "job", active=name == "active")
        for row in data["evals"]:
            for declared in row["files"]:
                path = suite / declared.removeprefix("evals/")
                if not path.exists():
                    raise ValueError(f"Missing fixture for {row['id']}: {declared}")
        write_json(suite / "evals.json", data)
        hashes = {
            p.relative_to(suite).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(suite.rglob("*"))
            if p.is_file()
        }
        files, metadata = package_plugin.collect_files(plugin_source)
        target = staged / "target"
        archive = package_plugin.write_bundle(target, files, metadata)
        config = target / metadata["plugin"] / "evals/config.json"
        if config.exists() or config.with_name("configs.json").exists():
            raise ValueError("The plugin already declares an evaluation configuration. Review it before staging.")
        config.parent.mkdir(exist_ok=True)
        shutil.copyfile(suite / "config.json", config)
        binding = {"target_relative_path": f"target/{metadata['plugin']}", "dataset_path": "workload/evals/evals.json"}
        write_json(staged / "operator.json", {"schema_version": 1, "target_bindings": [binding]})
        identity = {
            "plugin_commit": metadata["source_commit"],
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "historical_commit": HISTORICAL_REF,
            "suite_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
            "input_files": hashes,
        }
        write_json(staged / "inputs.json", identity)
        staged.rename(output)
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin-source", required=True, type=Path, help="NVFlare checkout at the commit to evaluate")
    parser.add_argument("--output", required=True, type=Path, help="new evaluation-only directory")
    args = parser.parse_args()
    manifest = prepare(args.plugin_source, args.output)
    print(json.dumps({k: v for k, v in manifest.items() if k != "input_files"}, indent=2))
