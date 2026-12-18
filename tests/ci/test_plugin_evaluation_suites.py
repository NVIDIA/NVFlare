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
    "fedstats-image-chest-png",
    "orient-global-negative-web-app",
]

# Synthetic checkpoint retained with plugin 1.0.3 on NVFlare 2.9 at commit 866e9d8d.
CHECKPOINT_SHA256 = "77967a8a70e1ca63c6b72b6ea4a71b03ea6d0c1ef1f74be90b30fc148d6cfb0a"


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
                if case_id == "autofl-report-stopped-campaign":
                    expected = {
                        path.removeprefix(prefix): content
                        for prefix in ("starting-state/campaign/common/", "starting-state/campaign/stopped/")
                        for path, content in assets.items()
                        if path.startswith(prefix)
                    }
                    assert {
                        path.split("/", 2)[2]: (evals / path).read_bytes() for path in projected[case_id]["files"]
                    } == expected
                    continue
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
    assert PurePosixPath(checkpoint).name == "litnet-eval.pt"
    assert hashlib.sha256((evals / checkpoint).read_bytes()).hexdigest() == CHECKPOINT_SHA256
    assert not (candidate / package_plugin.PLUGIN_NAME / "evals/evals.json").exists()


def test_plugin_prompts_use_the_staged_working_directory(member_files, staged):
    stage, candidate, _ = staged
    stage(member_files)
    regression = json.loads((candidate / "evals/regression-evals.json").read_bytes())["evals"]
    cases = {row["id"]: row for row in regression}
    for case_id, script in (
        ("fedstats-image-chest-png", "generate_chest_images.py"),
        ("fedstats-image-intensity-basic", "generate_images.py"),
        ("huggingface-train-only-disables-model-selection", "train_only.py"),
        ("huggingface-lower-is-better-metric", "wer.py"),
        ("huggingface-loss-only-selection-metric", "loss_only.py"),
    ):
        row = cases[case_id]
        (directory,) = {PurePosixPath(path).parent for path in row["files"]}
        assert str(directory / script) in row["files"]
        assert f"Use `{directory}` as the working directory" in row["prompt"]
        assert row["setup"]["workspace_writable"] is True
        if case_id.startswith("fedstats-"):
            assert f"`python3 {script}` from the project directory" in row["prompt"]
        else:
            assert f"Convert {script} and its sibling model.py" in row["prompt"]

    report = cases["autofl-report-stopped-campaign"]
    assert "job/" not in report["prompt"]
    criteria = " ".join(report["assertions"])
    assert "0.75 baseline" in criteria and "0.875 lower_threshold" in criteria
    assert "lit-0001" in criteria and "learn_bias" not in criteria


def test_demo_prompts_preserve_separate_approval_and_isolation_decisions(member_files, staged):
    stage, candidate, _ = staged
    stage(member_files)
    regression = json.loads((candidate / "evals/regression-evals.json").read_bytes())["evals"]
    cases = {row["id"]: row for row in regression}
    for case_id, approved, confirmed in (
        ("autofl-optimize-existing-job", True, True),
        ("autofl-optimize-two-candidates", True, True),
        ("autofl-simulation-isolation-unconfirmed", True, False),
        ("autofl-natural-phrasing-low-accuracy", False, False),
    ):
        row = cases[case_id]
        prompt = row["prompt"]
        assert "demo/" not in prompt and "/workspace/" not in prompt and "$HOME" not in prompt
        assert "job.py" in prompt
        assert ("I confirm this campaign runs in a disposable container" in prompt) is confirmed
        assert ("I approve only" in prompt) is approved
        for action in ("initialize", "evaluate"):
            assert (f'`"$PYTHON" "$RUNNER" {action} "$JOB"`' in prompt) is approved
        assert row["setup"]["workspace_writable"] is True


def test_missing_member_workflow_suite_cannot_silently_reduce_regression_coverage(member_files, staged):
    stage, _, _ = staged
    del member_files["skills/nvflare-autofl-report/evals/evals.json"]
    with pytest.raises(ValueError, match="nvflare-autofl-report"):
        stage(member_files)


def test_unresolved_hosted_command_path_blocks_publication(member_files, staged):
    stage, candidate, _ = staged
    name = "skills/nvflare-autofl/evals/evals.json"
    data, mode = member_files[name]
    member_files[name] = data.replace(b"/workspace/input/demo/job.py", b"/workspace/other/job.py"), mode
    with pytest.raises(ValueError, match="Unresolved hosted path"):
        stage(member_files)
    assert not (candidate / "evals").exists()


@pytest.mark.parametrize(
    "name",
    [
        "skills/nvflare-convert-lightning/evals/files/hello-lightning/train.py",
        "skills/nvflare-fed-stats/evals/files/images-intensity/generate_chest_images.py",
        "skills/nvflare-autofl/evals/files/demo/job.py",
    ],
)
def test_missing_fixture_fails_without_partial_evaluation_directory(member_files, staged, name):
    stage, candidate, _ = staged
    del member_files[name]
    with pytest.raises(ValueError, match=name):
        stage(member_files)
    assert not (candidate / "evals").exists()
