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

"""Check the development evaluation suites and every input staged for either evaluation arm."""

import hashlib
import json
import posixpath
from pathlib import PurePosixPath

import pytest

from dev_tools.agent import package_plugin

LAUNCH_IDS = [
    "huggingface-combined-fedstats-workflow-boundary",
    "lightning-eval-only-v2",
    "pytorch-convert-basic-v2",
    "fedstats-image-dicom-dependency-v2",
    "orient-global-negative-web-app",
]

# Synthetic fixtures retained with plugin 1.0.3 on NVFlare 2.9 at commit 866e9d8d.
BINARY_FIXTURE_DIGESTS = {
    "litnet-eval.pt": "77967a8a70e1ca63c6b72b6ea4a71b03ea6d0c1ef1f74be90b30fc148d6cfb0a",
    "site-1/synthetic.dcm": "7d180968d3c442651848926983aec8211505d2f011d20db0471fcc61628933b1",
    "site-2/synthetic.dcm": "948151c13bcf64502a9228e74839b7c64cd2c7ce1ae7fd51ec1dc379def7f362",
    "site-3/synthetic.dcm": "27009f31c8f7b5f22db5206eb7539f84b5f540f2db1655a4d41ca8af6a425dda",
}


def test_external_suites_match_all_member_cases_and_resolve_every_fixture(member_files, staged):
    stage, candidate, assets = staged
    summary = stage(member_files)

    evals = candidate / "evals"
    launch = json.loads((evals / "evals.json").read_bytes())["evals"]
    regression = json.loads((evals / "regression-evals.json").read_bytes())["evals"]
    assert [row["id"] for row in launch] == LAUNCH_IDS
    projected = {row["id"]: row for row in regression}
    assert launch == [projected[case_id] for case_id in LAUNCH_IDS]

    expected_ids = []
    for name, (data, _) in member_files.items():
        if name.endswith("/evals/evals.json"):
            suite = json.loads(data)
            for row in suite["evals"] if isinstance(suite, dict) else suite:
                source_id = row["id"]
                case_id = source_id + "-v2" if source_id + "-v2" in LAUNCH_IDS else source_id
                expected_ids.append(case_id)
                inputs = row["files"]
                if case_id == "pytorch-convert-basic-v2":
                    inputs = json.loads(assets["pytorch-convert-basic-v2.json"])["files"]
                if inputs:
                    source_dir = posixpath.commonpath([posixpath.dirname(path) for path in inputs])
                    public = projected[case_id]["files"]
                    project = PurePosixPath(*PurePosixPath(public[0]).parts[:2])
                    for path in inputs:
                        fixture = project / posixpath.relpath(path, source_dir or ".")
                        assert str(fixture) in public
                        assert (evals / fixture).read_bytes() == member_files[f"{posixpath.dirname(name)}/{path}"][0]
    assert sorted(row["id"] for row in regression) == sorted(expected_ids)
    assert summary["launch_cases"] == len(LAUNCH_IDS)
    assert summary["regression_cases"] == len(expected_ids)

    for filename, dataset in (
        ("launch-operator.json", "evals.json"),
        ("regression-operator.json", "regression-evals.json"),
    ):
        operator = json.loads((evals / filename).read_bytes())
        assert sorted(operator["execution"]["variants"]) == ["baseline", "skill"]
        (binding,) = operator["target_bindings"]
        assert (evals / binding["target_relative_path"]).resolve() == candidate / package_plugin.PLUGIN_NAME
        assert (evals / binding["dataset_path"]).resolve() == evals / dataset

    for case in regression:
        for name in case["files"]:
            assert (evals / name).is_file()
            assert name.startswith("projects/")
            assert all(
                skill not in name and f"skills/{skill}/" not in case["prompt"] for skill in package_plugin.SKILLS
            )
    assert summary["regression_fixtures"] == len({f for row in regression for f in row["files"]})

    lightning = projected["lightning-eval-only-v2"]
    pytorch = projected["pytorch-convert-basic-v2"]
    for row in (lightning, pytorch):
        (directory,) = {PurePosixPath(name).parent for name in row["files"]}
        assert f"`{directory}`" in row["prompt"]
    (checkpoint,) = (name for name in lightning["files"] if name.endswith(".pt"))
    assert PurePosixPath(checkpoint).name in lightning["prompt"]
    staged_binaries = [checkpoint, *projected["fedstats-image-dicom-dependency-v2"]["files"]]
    assert {
        str(PurePosixPath(*PurePosixPath(name).parts[2:])): hashlib.sha256((evals / name).read_bytes()).hexdigest()
        for name in staged_binaries
    } == BINARY_FIXTURE_DIGESTS
    assert not (candidate / package_plugin.PLUGIN_NAME / "evals/evals.json").exists()


def test_missing_member_workflow_suite_cannot_silently_reduce_regression_coverage(member_files, staged):
    stage, _, _ = staged
    del member_files["skills/nvflare-autofl-report/evals/evals.json"]
    with pytest.raises(ValueError, match="nvflare-autofl-report"):
        stage(member_files)


def test_missing_fixture_fails_without_partial_evaluation_directory(member_files, staged):
    stage, candidate, _ = staged
    name = "skills/nvflare-convert-lightning/evals/files/hello-lightning/train.py"
    del member_files[name]
    with pytest.raises(ValueError, match=name):
        stage(member_files)
    assert not (candidate / "evals").exists()
