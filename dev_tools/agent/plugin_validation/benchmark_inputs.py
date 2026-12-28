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

"""Pair an evaluator's benchmark with the launch inputs captured before the run."""

import argparse
import hashlib
import json
import stat
import zipfile
from pathlib import Path

from dev_tools.agent import package_plugin
from dev_tools.agent.plugin_validation.evaluation_suites import LAUNCH_CASE_IDS, fixture_public_path


def _file(root, name):
    path = root / name
    if not path.is_relative_to(root) or path.resolve() != path or not path.is_file():
        raise ValueError(f"Expected a regular file inside the candidate: {name}")
    return path


def _package_hash(candidate, build):
    """Check that the evaluated directory still contains the archive's exact files and modes."""
    name = package_plugin.PLUGIN_NAME
    version = build["version"]
    if build["plugin"] != name or not package_plugin.DEVELOPMENT_VERSION.fullmatch(version):
        raise ValueError("Unexpected development package identity")
    archive = _file(candidate, f"{name}-{version}.zip")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != build["archive_sha256"]:
        raise ValueError("Archive differs from its build metadata")
    target = candidate / name
    if target.is_symlink() or not target.is_dir():
        raise ValueError("Expected an unpacked plugin directory")
    files = {}
    for path in target.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"Unexpected file type in the evaluated plugin: {path}")
        if path.is_file():
            files[path.relative_to(target).as_posix()] = (path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
    with zipfile.ZipFile(archive) as zipped:
        package_plugin.verify_archive_contents(zipped, files)
    return digest


def snapshot(candidate):
    """Capture the staged operator, release dataset, all declared fixtures and development package."""
    candidate = Path(candidate).resolve(strict=True)
    operator_name = "evals/launch-operator.json"
    dataset_name = "evals/evals.json"
    control = {name: _file(candidate, name).read_bytes() for name in (operator_name, dataset_name)}
    operator = package_plugin.parse_manifest(operator_name, control[operator_name])
    binding = [{"target_relative_path": "../nvidia-nvflare", "dataset_path": "evals.json"}]
    if operator.get("schema_version") != 1 or operator.get("target_bindings") != binding:
        raise ValueError("Incorrect launch operator binding")
    execution = operator.get("execution")
    if not isinstance(execution, dict) or execution.get("variants") not in (
        ["skill", "baseline"],
        ["baseline", "skill"],
    ):
        raise ValueError("Launch requires skill and baseline arms")
    cases = package_plugin.parse_manifest(dataset_name, control[dataset_name])["evals"]
    if tuple(case["id"] for case in cases) != LAUNCH_CASE_IDS:
        raise ValueError("Unexpected launch case selection")
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in control.items()}
    for case in cases:
        for declared in case["files"]:
            name = "evals/" + fixture_public_path(declared)
            hashes[name] = hashlib.sha256(_file(candidate, name).read_bytes()).hexdigest()
    build = package_plugin.parse_manifest("build-metadata.json", _file(candidate, "build-metadata.json").read_bytes())
    return {
        "source_commit": build["source_commit"],
        "archive_sha256": _package_hash(candidate, build),
        "inputs": hashes,
    }


def check_benchmark(operation, candidate, benchmark, record):
    inputs = snapshot(candidate)
    expected = {"benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(), "launch": inputs}
    if operation == "verify":
        if json.loads(record.read_bytes()) != expected:
            raise ValueError("Benchmark or evaluated inputs differ from the retained record")
        return
    original = _file(candidate.resolve(), "evals/launch-inputs.json")
    if json.loads(original.read_bytes()) != inputs:
        raise ValueError("Staged inputs differ from the pre-run snapshot")
    if record.resolve().is_relative_to((candidate / package_plugin.PLUGIN_NAME).resolve()):
        raise ValueError("Keep the benchmark record outside the plugin")
    with record.open("x", encoding="utf-8") as out:
        out.write(json.dumps(expected, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("record", "verify"))
    parser.add_argument("--candidate", type=Path, required=True, help="staged candidate directory")
    parser.add_argument("--benchmark", type=Path, required=True, help="benchmark produced by the evaluator")
    parser.add_argument("--record", type=Path, required=True, help="external benchmark input record")
    args = parser.parse_args()
    try:
        check_benchmark(args.operation, args.candidate, args.benchmark, args.record)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Benchmark input check failed: {exc}\n")
    print(f"Benchmark input record {'created' if args.operation == 'record' else 'verified'}: {args.record}")


if __name__ == "__main__":
    main()
