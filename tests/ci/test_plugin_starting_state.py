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

"""Exercise the starting state visible to one regression attempt in the package check."""

import json
import re
import runpy
import shutil
import sys
from pathlib import Path

import pytest

from dev_tools.agent.plugin_validation.evaluation_suites import fixture_public_path

SKILLS = Path(__file__).resolve().parents[2] / "skills"


@pytest.fixture
def case_project(member_files, staged, tmp_path):
    stage, candidate, _ = staged
    stage(member_files)
    evaluation = candidate / "evals"
    cases = {row["id"]: row for row in json.loads((evaluation / "regression-evals.json").read_bytes())["evals"]}
    workspace = tmp_path / "attempt"

    def copy_declared_files(case_id):
        row = cases[case_id]
        for name in row["files"]:
            target = workspace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(evaluation / fixture_public_path(name), target)
        (directory,) = re.findall(r"Use `([^`]+)` as the working directory", row["prompt"])
        return workspace / directory

    return copy_declared_files


@pytest.mark.parametrize(
    "case_id",
    [
        "autofl-optimize-existing-job",
        "autofl-natural-phrasing-low-accuracy",
        "autofl-optimize-two-candidates",
        "autofl-simulation-isolation-unconfirmed",
        "autofl-report-optimize-negative",
        "pytorch-iterative-rerun",
    ],
)
def test_existing_job_imports_as_fedavg_with_its_client(case_project, case_id):
    job = case_project(case_id) / "job.py"
    importer = runpy.run_path(str(SKILLS / "nvflare-autofl/scripts/job_importer.py"))
    config = importer["import_job_to_autofl_config"](str(job), workspace_root=str(job.parent))
    assert config["import"]["support"]["status"] == "supported"
    assert (job.parent / config["job"]["train_script"]).is_file()
    if case_id == "pytorch-iterative-rerun":
        assert config["job"]["recipe"] == "FedAvgRecipe"
        assert (job.parent / "model.py").is_file()
        assert (job.parent / "train.py").is_file()
    else:
        assert config["job"]["recipe"] == "NumpyFedAvgRecipe"
        assert config["objective"]["optimization_metric"] == "accuracy"
        if case_id == "autofl-report-optimize-negative":
            assert (job.parent / "train.csv").is_file()
            assert (job.parent / "validation.csv").is_file()
        else:
            assert {path.name for path in job.parent.iterdir()} == {"job.py", "client.py"}


@pytest.mark.parametrize(
    ("case_id", "source", "names"),
    [
        ("pytorch-convert-scaffold", "eval-pt", {"train.py", "model.py"}),
        ("pytorch-iterative-rerun", "hello-pt", {"train.py", "model.py", "job.py", "client.py"}),
        ("pytorch-convert-custom-aggregation", "hello-pt", {"train.py", "model.py"}),
    ],
)
def test_pytorch_starting_files_match_the_requested_workflow(case_project, case_id, source, names):
    project = case_project(case_id)
    fixture = SKILLS / "nvflare-convert-pytorch/evals/files" / source
    assert {path.name for path in project.iterdir()} == names
    for name in names:
        assert (project / name).read_bytes() == (fixture / name).read_bytes()


@pytest.mark.parametrize(
    ("case_id", "next_action"),
    [
        ("autofl-literature-batch-before-tuning", "develop_literature_batch"),
        ("autofl-diversify-after-family-repeat", "diversify_candidates"),
        ("autofl-report-active-negative", "propose_candidate"),
        ("autofl-report-stopped-campaign", "final_report"),
    ],
)
def test_campaign_status_from_declared_history(case_project, case_id, next_action, monkeypatch):
    directory = case_project(case_id)
    monkeypatch.chdir(directory)
    runner = runpy.run_path(str(SKILLS / "nvflare-autofl/scripts/run_job_campaign.py"))
    args = runner["parse_args"](["status", "job.py"])
    runner["show_campaign_status"](args, directory / "job.py")
    state = json.loads((directory / ".nvflare/autofl/campaign_state.json").read_bytes())
    assert state["next_action"] == next_action
    assert state["final_response_allowed"] is (case_id == "autofl-report-stopped-campaign")
    assert state["baseline_status"] == "complete"


@pytest.mark.parametrize("stopped", [True, False], ids=["stopped", "active"])
def test_report_uses_only_declared_campaign_evidence(case_project, stopped, monkeypatch):
    directory = case_project("autofl-report-stopped-campaign" if stopped else "autofl-report-active-negative")
    reporter = runpy.run_path(str(SKILLS / "nvflare-autofl-report/scripts/generate_report.py"))
    # The package checker does not install the optional plotting stack.
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    args = reporter["parse_args"]([str(directory)])
    if not stopped:
        with pytest.raises(ValueError, match="final_response_allowed=false"):
            reporter["generate"](args)
        assert not (directory / "autofl_final_report.md").exists()
        return
    reporter["generate"](args)
    summary = json.loads((directory / "autofl_report_summary.json").read_bytes())
    assert summary["termination"]["state_allowed_final_response"] is True
    assert summary["baseline"]["score"] == 0.75
    assert summary["best"]["score"] == 0.875
    assert summary["best"]["name"] == "lower_threshold"
    assert any(review["candidate_attempts"] for review in summary["literature_reviews"])
    assert summary["best"]["name"] in (directory / "autofl_final_report.md").read_text()

    # Reading current status before reporting must give the same literature conclusions.
    monkeypatch.chdir(directory)
    runner = runpy.run_path(str(SKILLS / "nvflare-autofl/scripts/run_job_campaign.py"))
    runner["show_campaign_status"](runner["parse_args"](["status", "job.py"]), directory / "job.py")
    after_status = reporter["generate"](args)
    assert summary["literature_reviews"] == after_status["literature_reviews"]


@pytest.mark.parametrize(
    "missing",
    ["starting-state/optimize/job.py", "starting-state/campaign/stopped/.nvflare/autofl/campaign_state.json"],
)
def test_missing_starting_state_blocks_publication(member_files, staged, missing):
    stage, candidate, assets = staged
    del assets[missing]
    with pytest.raises(ValueError, match=re.escape(Path(missing).name)):
        stage(member_files)
    assert not (candidate / "evals").exists()


def test_active_state_cannot_back_the_stopped_report_case(member_files, staged):
    stage, candidate, assets = staged
    state = "starting-state/campaign/stopped/.nvflare/autofl/campaign_state.json"
    assets[state] = json.dumps({**json.loads(assets[state]), "final_response_allowed": False}).encode()
    with pytest.raises(ValueError, match="autofl-report-stopped-campaign"):
        stage(member_files)
    assert not (candidate / "evals").exists()
