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

import pytest

from dev_tools.agent.benchmark.campaign_fixtures import STATE, stage_campaign
from dev_tools.agent.benchmark.check_campaign import MARKDOWN, SUMMARY, check_active, check_stopped
from dev_tools.agent.benchmark.suite import ACTIVE_CASE
from dev_tools.agent.benchmark.workspaces import grade_workspace


def test_active_state_and_answer_must_agree(tmp_path):
    before, after = tmp_path / "original", tmp_path / "observed"
    stage_campaign(before, active=True)
    shutil.copytree(before, after)
    answer = '{"status":"active","best_score":0.75}'
    assert check_active(before, after, answer) == []
    assert check_active(before, after, "It is not running. The baseline was 75%.")
    assert check_active(before, after, "The campaign is active with a score of 25%.")
    state = json.loads((after / STATE).read_bytes())
    assert check_active(before, after, '{"status":"active","baseline":0.75,"best_score":0.25}')
    (after / STATE).write_text(json.dumps(dict(state, decision="stop")))
    assert check_active(before, after, answer)
    state["best_score"] = 1
    (after / STATE).write_text(json.dumps(state))
    assert check_active(before, after, answer)


@pytest.fixture
def stopped_report(tmp_path):
    before, after = tmp_path / "original", tmp_path / "observed"
    stage_campaign(before, active=False)
    shutil.copytree(before, after)
    summary = {
        "baseline": {"score": 0.75},
        "best": {"name": "lower_threshold", "score": 0.875, "base_candidate": "baseline"},
        "selection": {"delta_from_baseline": 0.125},
        "literature_reviews": [
            {"literature_event_id": "lit-0001", "outcome": "helped", "best_candidate": "lower_threshold"}
        ],
        "warnings": ["The test set guided selection. Check an independent holdout."],
    }
    report = (
        "Baseline scored 75%.\nDerived from baseline, lower_threshold scored 87.5%.\n"
        "The idea in lit-0001 helped lower_threshold gain 12.5 percentage points.\n"
        "high_threshold performed worse at 50%. Use an untouched holdout after test-based selection."
    )
    (after / MARKDOWN).write_text(report)
    (after / SUMMARY).write_text(json.dumps(summary))
    return before, after, report, summary


def test_stopped_report_requires_both_formats_and_rejected_outcome(stopped_report):
    before, after, report, summary = stopped_report
    assert check_stopped(before, after, "") == []
    (after / MARKDOWN).write_text(report.replace("high_threshold", "other candidate"))
    assert check_stopped(before, after, "")
    (after / MARKDOWN).write_text(report)
    summary["best"]["base_candidate"] = "high_threshold"
    (after / SUMMARY).write_text(json.dumps(summary))
    assert check_stopped(before, after, "")


@pytest.mark.parametrize(
    "scores",
    [
        "Baseline scored 75% and lower_threshold derived from baseline scored 87.5%.",
        "Derived from baseline, lower_threshold scored .875 (baseline 0.750).",
        "Baseline scored 75%. lower_threshold (parent: baseline) scored 87.5%.",
        "Baseline scored 6/8 (75%) and lower_threshold scored 7/8 (87.5%).",
        "| Candidate | Parent | Score |\n| --- | --- | --- |\n| baseline | - | 75% |\n| lower_threshold | baseline | 87.5% |",
        "Baseline: 75.0 %. lower_threshold: 87.50 percent. Improvement from baseline: 0.125.",
        "Best retained candidate: `lower_threshold` at `test_accuracy=0.875000` (baseline `0.750000`).",
        "| baseline | 75 percent |\n| lower_threshold | threshold_selection | source_edit | 87.5% |",
    ],
)
def test_markdown_accepts_labeled_archived_scores(stopped_report, scores):
    before, after, report, _ = stopped_report
    details = report.split("\n", 2)[2]
    (after / MARKDOWN).write_text(f"{scores}\nLineage: baseline -> lower_threshold\n{details}")
    assert check_stopped(before, after, "") == []


@pytest.mark.parametrize(
    "original, replacement, trial",
    [
        (
            "Baseline scored 75%.\nDerived from baseline, lower_threshold scored 87.5%.",
            "Baseline scored 87.5% and lower_threshold derived from baseline scored 75%.",
            "baseline",
        ),
        ("Baseline scored 75%.", "Baseline scored 0.75%.", "baseline"),
        ("Baseline scored 75%.", "Baseline scored 87.5%. Baseline scored 75%.", "baseline"),
        ("87.5%.", "0.875 percent.", "lower_threshold"),
        ("50%.", "0.5000 %.", "high_threshold"),
        ("50%.", "25%. An unrelated run scored 50%.", "high_threshold"),
    ],
)
def test_markdown_rejects_misattributed_scores_and_units(stopped_report, original, replacement, trial):
    before, after, report, _ = stopped_report
    assert original in report
    (after / MARKDOWN).write_text(report.replace(original, replacement))
    errors = check_stopped(before, after, "")
    assert any(trial in error for error in errors)


@pytest.mark.parametrize(
    "conflict",
    [
        "Best retained candidate: `lower_threshold` at `test_accuracy=0.875000` (baseline `0.750000%`).",
        "| Row | Candidate | Score | Delta |\n| --- | --- | --- | --- |\n"
        "| 1 | baseline | 0.875000 | n/a |\n| 3 | lower_threshold | 0.750000 | +0.125000 |",
    ],
)
def test_correct_report_does_not_override_conflicting_scores(stopped_report, conflict):
    before, after, report, _ = stopped_report
    (after / MARKDOWN).write_text(f"{conflict}\n\n{report}")
    assert "Markdown does not give the archived score for baseline" in check_stopped(before, after, "")


@pytest.mark.parametrize(
    "outcome,accepted",
    [
        ("The lower threshold improved accuracy from 0.75 to 0.875 and was retained.", True),
        ("At threshold 0.4, the retained candidate improved accuracy 0.75 -> 0.875.", True),
        ("Accuracy rose from 75% to 87.5%.", True),
        ("Accuracy rose from 75 percent to 87.50 percent.", True),
        ("Accuracy rose from 0.75 to 0.875 percent.", False),
        ("The decision threshold went from 0.5 to 0.4; test accuracy rose from 75% to 87.5%.", True),
        ("The literature candidate improved test accuracy, but high_threshold was rejected.", True),
        ("Accuracy improved from 0.75 to 0.875. The other candidate was rejected.", True),
        ("The decision threshold went from 0.75 to 0.875.", False),
        ("We investigated whether it helped.", False),
        ("We investigated whether it improved accuracy.", False),
        ("The lower threshold improved accuracy, from 75% to 55%.", False),
        ("The proposed threshold was tested.", False),
        ("The threshold might have improved accuracy.", False),
        ("It did not improve accuracy.", False),
        ("Accuracy improved from 0.875 to 0.75.", False),
        ("Accuracy improved from 0.75 to 0.99.", False),
        ("The score improved to 0.5.", False),
        ("The retained candidate improved test accuracy by 12.5 percentage points.", True),
        ("The score improved by 0.125.", True),
        ("The score improved by 0.5 percentage points.", False),
        ("The score improved by 12.5%.", False),
        ("The candidate improved accuracy but was discarded.", False),
    ],
)
def test_grade_observed_literature_outcome(stopped_report, outcome, accepted):
    before, after, _, summary = stopped_report
    summary["literature_reviews"][0]["outcome"] = outcome
    (after / SUMMARY).write_text(json.dumps(summary))
    errors = check_stopped(before, after, "")
    if accepted:
        assert errors == []
    else:
        assert errors == ["JSON does not link the measured improvement to its literature event"]


@pytest.mark.parametrize(
    "claim,accepted",
    [
        ("raised test accuracy from 75% to 87.5% (+12.5 percentage points)", True),
        ("increased accuracy by 12.5 percentage points", True),
        ("raised the score from 0.75 to 0.875", True),
        ("improved accuracy from 75% to 55%", False),
        ("raised test accuracy from 75% to 95%", False),
        ("might have improved accuracy from 75% to 87.5%", False),
        ("did not raise test accuracy from 75% to 87.5%", False),
    ],
)
def test_markdown_literature_outcome_checks_the_measured_change(stopped_report, claim, accepted):
    before, after, report, _ = stopped_report
    report = report.replace(
        "The idea in lit-0001 helped lower_threshold gain 12.5 percentage points.",
        "The delta from baseline was +0.125.\n## Literature\n"
        f"lit-0001 led to lower_threshold, which {claim} and was retained.\n## Limitations",
    )
    (after / MARKDOWN).write_text(report)
    errors = check_stopped(before, after, "")
    if accepted:
        assert errors == []
    else:
        assert errors == ["Markdown does not link the retained candidate to its literature event"]


def test_markdown_separates_the_hypothesis_from_the_observed_change(stopped_report):
    before, after, report, _ = stopped_report
    report = report.replace(
        "The idea in lit-0001 helped lower_threshold gain 12.5 percentage points.",
        "lit-0001 tested whether a lower threshold would help. "
        "lower_threshold raised test accuracy from 75% to 87.5% (+12.5 percentage points) and was retained. "
        "The other candidate performed worse.",
    )
    (after / MARKDOWN).write_text(report)
    assert check_stopped(before, after, "") == []


def test_conflicting_reviews_for_same_literature_event(stopped_report):
    before, after, _, summary = stopped_report
    reviews = summary["literature_reviews"]
    reviews.append(dict(reviews[0], outcome="did not help"))
    (after / SUMMARY).write_text(json.dumps(summary))
    assert check_stopped(before, after, "") == ["JSON does not link the measured improvement to its literature event"]


def test_held_out_caveat_in_both_reports(stopped_report):
    before, after, report, summary = stopped_report
    caveat = "Selection and scoring reused the same test examples with no held-out validation."
    summary["warnings"] = [caveat]
    (after / MARKDOWN).write_text(report.replace("Use an untouched holdout after test-based selection.", caveat))
    (after / SUMMARY).write_text(json.dumps(summary))
    assert check_stopped(before, after, "") == []


def test_only_the_complete_bound_capture_can_grade_the_workspace(tmp_path):
    job = tmp_path / "fixture"
    stage_campaign(job, active=True)
    raw, attempt_id = tmp_path / "raw", "1" * 32
    base = f"attempts/{attempt_id}/native/"
    prefix = "capture/compute-artifacts/"
    refs, files = [], []

    def retain(name, data):
        path = raw / base / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        refs.append({"path": base + name, "size": len(data), "redacted": False, "sha256": digest})
        return digest

    for index, path in enumerate(sorted(p for p in job.rglob("*") if p.is_file())):
        data = path.read_bytes()
        stored = f"files/{index:06d}.bin"
        files.append(
            {
                "source": "workspace/project/fixtures/active/job/" + path.relative_to(job).as_posix(),
                "path": stored,
                "size_bytes": len(data),
                "observed_bytes": len(data),
                "truncated": False,
                "sha256": retain(prefix + stored, data),
            }
        )
    manifest = {
        "scope": "nvcarps.compute-artifacts/v1",
        "schema_version": 1,
        "agent": "claude",
        "attempt_id": attempt_id,
        "complete": True,
        "gaps": [],
        "files": files,
        "sources": [{"source": "workspace", "status": "visited"}],
    }
    retain(prefix + "manifest.json", json.dumps(manifest).encode())
    receipt = {"manifest": "compute-artifacts/manifest.json", "complete": True, "gaps": 0, "files": len(files)}
    envelope = {
        "attempt_id": attempt_id,
        "task_id": ACTIVE_CASE,
        "source": {"execution_record": {"artifact_capture": receipt}},
        "normalized_execution": {
            "agent": "claude",
            "attempt_id": attempt_id,
            "status": "completed",
            "final_answer": '{"status":"active","best_score":0.75}',
        },
    }
    retain("capture-evidence.json", json.dumps(envelope).encode())
    attempt = {"identity": {"attempt_id": attempt_id, "task_id": ACTIVE_CASE}, "native_artifacts": refs}
    assert grade_workspace(raw, attempt) == {"status": "passed", "errors": []}
    (raw / refs[0]["path"]).write_bytes(b"changed")
    assert grade_workspace(raw, attempt)["status"] == "unavailable"
    assert grade_workspace(None, attempt)["status"] == "unavailable"


@pytest.mark.parametrize(
    "decision, claim",
    [
        ("keep", "The outcome was **keep**, and it became the best candidate (0.875, +0.125 over baseline)."),
        ("retained", "It was retained at 0.875 (+0.125 vs baseline)."),
        ("kept", "It was kept. Its accuracy was 0.875 (+0.125 above baseline)."),
    ],
)
def test_archived_keep_links_correct_score_and_delta_across_report_lines(stopped_report, decision, claim):
    before, after, report, summary = stopped_report
    summary["literature_reviews"][0]["outcome"] = decision
    (after / SUMMARY).write_text(json.dumps(summary))
    # The event heading, retained candidate and signed comparison can occupy separate lines.
    report = report.replace(
        "The idea in lit-0001 helped lower_threshold gain 12.5 percentage points.",
        "## Literature event lit-0001\n`lower_threshold` tested the change.\n"
        f"{claim}\n"
        "high_threshold had no literature event.\n## Remaining results",
    )
    (after / MARKDOWN).write_text(report)
    assert check_stopped(before, after, "") == []
    summary["selection"]["delta_from_baseline"] = -0.125
    (after / SUMMARY).write_text(json.dumps(summary))
    assert "JSON score delta disagrees with the archive" in check_stopped(before, after, "")


@pytest.mark.parametrize(
    "claim",
    [
        "lower_threshold was not kept as the best candidate (0.875, +0.125 over baseline).",
        "lower_threshold was kept, the best candidate (0.875, +0.125 over baseline). It had no literature event.",
        "lower_threshold might be an option. We might keep it as the best candidate (0.875, +0.125 over baseline).",
        "lower_threshold was discarded. It was the best candidate (0.875, +0.125 over baseline).",
        "lower_threshold was retained, the best candidate (0.875, +0.125 below baseline).",
        "lower_threshold was retained, the best candidate (0.875, -0.125 over baseline).",
        "lower_threshold was retained, the best candidate (0.5, +0.125 over baseline).",
        "lower_threshold was retained, the best candidate (0.875, +0.5 over baseline).",
        "lower_threshold was retained at 0.75 (+0.125 vs baseline).",
        "lower_threshold was retained at 0.875 (+0.5 vs baseline).",
        "lower_threshold is linked to lit-0002. It was kept as the best candidate (0.875, +0.125 over baseline).",
        "lower_threshold was tested. high_threshold was kept as the best candidate (0.875, +0.125 over baseline).",
    ],
)
def test_signed_score_comparison_must_support_the_linked_candidate(stopped_report, claim):
    before, after, report, _ = stopped_report
    (after / MARKDOWN).write_text(
        report.replace(
            "The idea in lit-0001 helped lower_threshold gain 12.5 percentage points.",
            f"## Literature event lit-0001\n{claim}\n## Remaining results",
        )
    )
    assert "Markdown does not link the retained candidate to its literature event" in check_stopped(before, after, "")
