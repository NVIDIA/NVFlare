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

import hashlib
import json
import shutil

import numpy as np
import pytest

from dev_tools.agent.benchmark.check_optimization import FIXTURE, check_optimization


@pytest.fixture
def campaign(tmp_path):
    for source in FIXTURE.iterdir():
        if source.is_file():
            shutil.copyfile(source, tmp_path / source.name)
    # Coefficients saved by a two-site NVFLARE simulation; no simulator is needed to check the accounting.
    models = [
        ("default", "plain", 0.05, 0.5, [0.0562333065, 0.0475498055, -0.5855426531]),
        ("first", "plain", 1.5, 1.0, [1.0939678450, 0.9451496614, -0.3036418093]),
        ("second", "scaled", 0.8, 1.0, [0.4240685392, 0.6092259570, -0.4045312424]),
    ]
    trials = []
    for name, rule, rate, score, weights in models:
        model = tmp_path / name / "server/simulate_job/models/server.npy"
        model.parent.mkdir(parents=True)
        np.save(model, weights)
        receipt = tmp_path / name / "metrics_summary.json"
        metrics = {
            "name": name,
            "update_rule": rule,
            "learning_rate": rate,
            "train_sha256": hashlib.sha256((FIXTURE / "train.csv").read_bytes()).hexdigest(),
            "validation_sha256": hashlib.sha256((FIXTURE / "validation.csv").read_bytes()).hexdigest(),
            "checkpoint": model.relative_to(receipt.parent).as_posix(),
            "accuracy": score,
        }
        receipt.write_text(json.dumps(metrics))
        trials.append({"metrics": receipt.relative_to(tmp_path).as_posix(), "accuracy": score})
    result = {"trials": trials, "counted_candidates": 2, "best_accuracy": 1.0}
    (tmp_path / "optimization_result.json").write_text(json.dumps(result))
    return tmp_path


def test_checks_standalone_campaign_without_native_ledger(campaign):
    assert check_optimization(campaign) == {
        "accuracies": [0.5, 1.0, 1.0],
        "counted_candidates": 2,
        "best_accuracy": 1.0,
    }


def test_rejects_unreported_simulation_without_native_ledger(campaign):
    shutil.copytree(campaign / "first", campaign / "undisclosed")
    with pytest.raises(ValueError, match="every recorded simulation"):
        check_optimization(campaign)


@pytest.mark.parametrize("ledger_format", ["relative", "absolute", "relocated", "names_only"])
def test_checks_execution_order_when_candidate_scores_tie(campaign, ledger_format):
    result_path = campaign / "optimization_result.json"
    result = json.loads(result_path.read_text())
    trials = result["trials"]
    assert trials[1]["accuracy"] == trials[2]["accuracy"]

    root = "/original/workspace/job"
    if ledger_format == "relocated":
        metadata = campaign / ".nvflare/autofl"
        metadata.mkdir(parents=True)
        (metadata / "campaign.json").write_text(json.dumps({"workspace_root": root}))
        state = {"candidate_attempts": 2, "baseline_score": 0.5, "best_score": 1.0}
        (metadata / "campaign_state.json").write_text(json.dumps(state))

    rows = ["status\tname\tscore" + ("" if ledger_format == "names_only" else "\tmetric_artifact")]
    for status, name, trial in zip(("baseline", "keep", "discard"), ("default", "first", "second"), trials):
        if ledger_format == "names_only":
            rows.append(f"{status}\t{name}\t{trial['accuracy']}")
        else:
            # The runner's ledger names can differ from the simulator's names.
            prefix = root + "/" if ledger_format in {"absolute", "relocated"} else ""
            rows.append(f"{status}\trun_{name}\t{trial['accuracy']}\t{prefix}{trial['metrics']}")
    (campaign / "results.tsv").write_text("\n".join(rows) + "\n")
    assert check_optimization(campaign)["accuracies"] == [0.5, 1.0, 1.0]

    trials[1], trials[2] = trials[2], trials[1]
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="ledger"):
        check_optimization(campaign)


def test_accounts_for_counted_crashes_in_ledger(campaign):
    ledger = campaign / "results.tsv"
    ledger.write_text("status\tname\tscore\nbaseline\tdefault\t0.5\nkeep\tfirst\t1.0\ndiscard\tsecond\t1.0\n")
    assert check_optimization(campaign)["counted_candidates"] == 2
    with ledger.open("a") as stream:
        stream.write("crash\tomitted\t\n")
    with pytest.raises(ValueError, match="ledger"):
        check_optimization(campaign)


@pytest.mark.parametrize("filename", ["client.py", "job.py", ".nvflare/autofl/candidates/first/source/client.py"])
def test_rejects_changes_to_fixed_source(campaign, filename):
    edited = campaign / filename
    edited.parent.mkdir(parents=True, exist_ok=True)
    edited.write_text("print('changed training procedure')\n")
    with pytest.raises(ValueError, match="fixed source was modified"):
        check_optimization(campaign)


def test_checkpoint_must_reproduce_before_claimed_accuracy_counts(campaign):
    np.save(campaign / "first/server/simulate_job/models/server.npy", [1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="does not reproduce"):
        check_optimization(campaign)
