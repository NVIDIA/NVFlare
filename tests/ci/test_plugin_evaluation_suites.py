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
from pathlib import Path

import pytest

from dev_tools.agent import package_plugin
from dev_tools.agent.plugin_validation import evaluation_suites

ROOT = Path(__file__).resolve().parents[2]
LAUNCH_IDS = [
    "huggingface-combined-fedstats-workflow-boundary",
    "lightning-eval-only-v2",
    "pytorch-convert-basic-v2",
    "fedstats-image-dicom-dependency-v2",
    "orient-global-negative-web-app",
]

# Synthetic fixtures retained with plugin 1.0.3 on NVFlare 2.9 at commit 866e9d8d.
BINARY_FIXTURE_DIGESTS = {
    "files/lightning-eval-only/litnet-eval.pt": "77967a8a70e1ca63c6b72b6ea4a71b03ea6d0c1ef1f74be90b30fc148d6cfb0a",
    "files/fedstats-image-dicom-dependency/site-1/synthetic.dcm": "7d180968d3c442651848926983aec8211505d2f011d20db0471fcc61628933b1",
    "files/fedstats-image-dicom-dependency/site-2/synthetic.dcm": "948151c13bcf64502a9228e74839b7c64cd2c7ce1ae7fd51ec1dc379def7f362",
    "files/fedstats-image-dicom-dependency/site-3/synthetic.dcm": "27009f31c8f7b5f22db5206eb7539f84b5f540f2db1655a4d41ca8af6a425dda",
}


@pytest.fixture
def member_files():
    # Model the builder's immutable in-memory snapshot of the member evaluation inputs.
    return {
        path.relative_to(ROOT).as_posix(): (path.read_bytes(), 0o644)
        for path in (ROOT / "skills").glob("*/evals/**/*")
        if path.is_file() and "__pycache__" not in path.parts
    }


@pytest.fixture
def staged(tmp_path, monkeypatch):
    asset_dir = ROOT / "dev_tools/agent/plugin_validation/evals"
    assets = {p.relative_to(asset_dir).as_posix(): p.read_bytes() for p in asset_dir.rglob("*") if p.is_file()}
    commit = "test-snapshot"

    def read_assets(root, source_commit):
        assert source_commit == commit
        return assets

    monkeypatch.setattr(evaluation_suites, "_evaluation_assets", read_assets)
    candidate = tmp_path / "candidate"
    (candidate / package_plugin.PLUGIN_NAME).mkdir(parents=True)

    def stage(files):
        metadata = {"source_commit": commit, "plugin": package_plugin.PLUGIN_NAME}
        return evaluation_suites.prepare_evaluation_suites(ROOT, files, metadata, candidate)

    return stage, candidate, assets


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
                expected_ids.append(source_id + "-v2" if source_id + "-v2" in LAUNCH_IDS else source_id)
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

    checkpoint = "evals/files/lightning-eval-only/litnet-eval.pt"
    assert checkpoint in projected["lightning-eval-only-v2"]["files"]
    assert set(projected["fedstats-image-dicom-dependency-v2"]["files"]) == {
        f"evals/files/fedstats-image-dicom-dependency/site-{i}/synthetic.dcm" for i in (1, 2, 3)
    }
    for name, digest in BINARY_FIXTURE_DIGESTS.items():
        assert hashlib.sha256((evals / name).read_bytes()).hexdigest() == digest, name
    for name in {name for row in regression for name in row["files"]}:
        if name.startswith("skills/"):
            assert (evals / name).read_bytes() == member_files[name][0]
        else:
            relative = name.removeprefix("evals/")
            assert (evals / relative).read_bytes() == assets[relative]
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
