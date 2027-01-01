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

"""Check retained launch benchmark records using the same staged layout as package CI."""

import json

import pytest

from dev_tools.agent import package_plugin
from dev_tools.agent.plugin_validation import benchmark_inputs
from dev_tools.agent.plugin_validation.evaluation_suites import LAUNCH_CASE_IDS


@pytest.fixture
def candidate(tmp_path):
    root = tmp_path / "candidate"
    files = {"README.md": (b"plugin", 0o644), "run.py": (b"pass", 0o755)}
    metadata = {"plugin": package_plugin.PLUGIN_NAME, "version": "1.1.0-dev.0", "source_commit": "abc123"}
    package_plugin.write_bundle(root, files, metadata)
    suite = root / "evals"
    (suite / "files").mkdir(parents=True)
    (suite / "files/input.txt").write_bytes(b"example input")
    operator = {
        "schema_version": 1,
        "execution": {"variants": ["skill", "baseline"]},
        "target_bindings": [{"target_relative_path": "../nvidia-nvflare", "dataset_path": "evals.json"}],
    }
    cases = [{"id": name, "files": []} for name in LAUNCH_CASE_IDS]
    cases[0]["files"] = ["evals/files/input.txt"]
    (suite / "launch-operator.json").write_text(json.dumps(operator))
    (suite / "evals.json").write_text(json.dumps({"evals": cases}))
    (suite / "launch-inputs.json").write_text(json.dumps(benchmark_inputs.snapshot(root)))
    return root


def test_retain_and_verify_benchmark(candidate, tmp_path):
    benchmark = tmp_path / "BENCHMARK.md"
    benchmark.write_bytes(b"test report")
    record = tmp_path / "record.json"
    benchmark_inputs.check_benchmark("record", candidate, benchmark, record)
    benchmark_inputs.check_benchmark("verify", candidate, benchmark, record)
    with pytest.raises(FileExistsError):
        benchmark_inputs.check_benchmark("record", candidate, benchmark, record)
    benchmark.write_bytes(b"replaced report")
    with pytest.raises(ValueError, match="differ from the retained record"):
        benchmark_inputs.check_benchmark("verify", candidate, benchmark, record)


@pytest.mark.parametrize("mutation", ["fixture", "expected-output", "repetitions"])
def test_record_rejects_inputs_changed_since_staging(candidate, tmp_path, mutation):
    suite = candidate / "evals"
    if mutation == "fixture":
        (suite / "files/input.txt").write_bytes(b"changed fixture")
    elif mutation == "expected-output":
        dataset = json.loads((suite / "evals.json").read_bytes())
        dataset["evals"][0]["expected_output"] = "new criterion"
        (suite / "evals.json").write_text(json.dumps(dataset))
    else:
        operator = json.loads((suite / "launch-operator.json").read_bytes())
        operator["execution"]["repetitions"] = 2
        (suite / "launch-operator.json").write_text(json.dumps(operator))
    report = tmp_path / "BENCHMARK.md"
    report.write_bytes(b"report")
    destination = tmp_path / "record.json"
    with pytest.raises(ValueError, match="differ from the pre-run snapshot"):
        benchmark_inputs.check_benchmark("record", candidate, report, destination)
    assert not destination.exists()


@pytest.mark.parametrize("mutation, error", [("baseline", "baseline arms"), ("binding", "operator binding")])
def test_snapshot_requires_a_matched_launch_evaluation(candidate, mutation, error):
    path = candidate / "evals/launch-operator.json"
    operator = json.loads(path.read_bytes())
    if mutation == "baseline":
        operator["execution"]["variants"].remove("baseline")
    else:
        operator["target_bindings"][0]["dataset_path"] = "regression-evals.json"
    path.write_text(json.dumps(operator))
    with pytest.raises(ValueError, match=error):
        benchmark_inputs.snapshot(candidate)


def test_evaluated_target_must_match_archive(candidate):
    (candidate / package_plugin.PLUGIN_NAME / "run.py").write_bytes(b"changed source")
    with pytest.raises(ValueError, match="Archive bytes differ"):
        benchmark_inputs.snapshot(candidate)


def test_snapshot_rejects_fixture_symlink(candidate, tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(b"example input")
    staged = candidate / "evals/files/input.txt"
    staged.unlink()
    staged.symlink_to(outside)
    with pytest.raises(ValueError, match="regular file inside the candidate"):
        benchmark_inputs.snapshot(candidate)
