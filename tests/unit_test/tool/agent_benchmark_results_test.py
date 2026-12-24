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

import itertools
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from dev_tools.agent.benchmark import probe_runner, results
from dev_tools.agent.benchmark.suite import ACTIVE_CASE, CASE_IDS, HISTORICAL_CASES, POSITIVE_CASES


def ready_grid(tmp_path):
    staged = tmp_path / "evals"
    staged.mkdir()
    data = staged / "fixtures" / "job" / "score"
    data.parent.mkdir(parents=True)
    data.write_text("1")
    rows = [{"id": case, "files": []} for case in CASE_IDS]
    rows[-1]["files"] = ["evals/fixtures/job"]
    suite = staged / "evals.json"
    suite.write_text(json.dumps({"evals": rows}))
    target = "target/nvidia-nvflare"
    ready = {
        "evaluation_executed": False,
        "ready": True,
        "exit_code": 0,
        "targets": [{"target_id": target}],
        "datasets": [
            {
                "target_id": target,
                "native_sources": [{"sha256": results.sha256(suite.read_bytes())}],
                "tasks": [{"task_id": case, "source_line": i} for i, case in enumerate(CASE_IDS, 1)],
                "task_input_assets": {
                    str(len(CASE_IDS)): {
                        "files": [
                            {
                                "path": "evals/fixtures/job/score",
                                "sha256": results.sha256(data.read_bytes()),
                                "executable": False,
                            }
                        ]
                    }
                },
            }
        ],
        "configuration": {
            "agents": [{"implementation": a, "instance_name": a} for a in results.AGENTS],
            "execution": {"concurrency": 4},
        },
        "expected_work": [
            {"task_id": c, "agent_id": a, "variant": v, "repetition": 1, "target_id": target}
            for c, a, v in itertools.product(CASE_IDS, results.AGENTS, results.ARMS)
        ],
    }
    return ready, suite


def test_readiness_checks_actual_file_identity_and_exact_32_slots(tmp_path):
    ready, suite = ready_grid(tmp_path)
    assert len(ready["expected_work"]) == 32
    results.check_grid(ready, CASE_IDS, suite)
    for field, value in (("task_id", CASE_IDS[0]), ("target_id", "other"), ("repetition", 2)):
        wrong = deepcopy(ready)
        wrong["expected_work"][-1][field] = value
        with pytest.raises(ValueError, match="exact"):
            results.check_grid(wrong, CASE_IDS, suite)
    (suite.parent / "fixtures/job/score").write_text("0")
    with pytest.raises(ValueError, match="input files differ"):
        results.check_grid(ready, CASE_IDS, suite)


def test_runner_probe_requires_isolation_before_launch(tmp_path, monkeypatch):
    def unexpected_run(*args, **kwargs):
        pytest.fail("The probe started the runner without isolation confirmation")

    monkeypatch.setattr(probe_runner.subprocess, "run", unexpected_run)
    with pytest.raises(ValueError, match="--confirm-isolation"):
        probe_runner.probe_runner(tmp_path / "runner.py", tmp_path)


@pytest.mark.parametrize("failure", [None, "initialize", "prepare", "missing_draft", "invalid_count"])
def test_runner_probe_uses_a_disposable_project_and_its_python(tmp_path, monkeypatch, failure):
    project = tmp_path / "job"
    project.mkdir()
    inputs = {"job.py", "client.py", "train.csv", "validation.csv"}
    for name in inputs:
        (project / name).write_text(name)
    runner = tmp_path / "run_job_campaign.py"
    runner.write_text("fixture")
    digest = results.sha256(runner.read_bytes())

    def run(argv, cwd, **options):
        if argv[2] == "prepare":
            assert argv[1:6] == [str(runner), "prepare", "./job.py", "--name", "preflight"]
            assert (cwd / "results.tsv").is_file()
            if failure == "prepare":
                return SimpleNamespace(returncode=1)
            if failure != "missing_draft":
                candidate = cwd / ".nvflare/autofl/candidates/preflight"
                (candidate / "source").mkdir(parents=True)
                (candidate / "source/job.py").write_text("job.py")
                (candidate / "candidate_manifest.json").write_text("{}")
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    dict(next_action="edit_candidate", candidate_attempts=False if failure == "invalid_count" else 0)
                ),
            )
        if failure == "initialize":
            return SimpleNamespace(returncode=2)

        assert argv[1:] == [
            str(runner),
            "initialize",
            "./job.py",
            "--env",
            "sim",
            "--confirm-isolation",
            "--max-candidates",
            "2",
            "--python",
            argv[0],
        ]
        assert cwd.parent == project and {p.name for p in cwd.iterdir()} == inputs
        (cwd / "results.tsv").write_text("baseline")
        data = dict(
            initialized=True,
            baseline_status="complete",
            baseline_score=0.5,
            candidate_attempts=0,
            next_action="propose_candidate",
        )
        return SimpleNamespace(returncode=0, stdout=json.dumps(data))

    monkeypatch.setattr(probe_runner.subprocess, "run", run)
    proof = probe_runner.probe_runner(runner, project, confirm_isolation=True)
    assert proof["runner_sha256"] == digest
    assert proof["phase"] == ("initialize" if failure == "initialize" else "prepare")
    assert proof["passed"] is (failure is None)
    if failure is None:
        assert proof["baseline_score"] == 0.5
        assert proof["draft_next_action"] == "edit_candidate"
    assert {p.name for p in project.iterdir()} == inputs


def test_fixture_preflight_checks_the_actual_runner_in_both_harnesses(tmp_path):
    ready, _ = ready_grid(tmp_path)
    digest = "1" * 64
    ready["targets"][0]["components"] = [
        {
            "relative_path": "skills/nvflare-autofl",
            "manifest": {"files": [{"path": "scripts/run_job_campaign.py", "sha256": digest}]},
        }
    ]
    image = "sha256:" + "f" * 64
    broker = {"profile": "test-profile", "binary_sha256": "2" * 64}
    ready["runtime"] = {"engine": "openshell", "openshell": {"public_read_broker": broker}}
    ready["plan_id"] = "3" * 64
    proof = dict(
        phase="prepare",
        draft_next_action="edit_candidate",
        passed=True,
        runner_sha256=digest,
        initialized=True,
        baseline_status="complete",
        baseline_score=0.5,
        candidate_attempts=0,
        next_action="propose_candidate",
    )
    records = []
    for case, harness, arm in itertools.product((*POSITIVE_CASES, ACTIVE_CASE), ("claude", "codex"), results.ARMS):
        observed = dict(case=case, variant=arm)
        if case == POSITIVE_CASES[0] and arm == "skill":
            observed["reference_runner"] = dict(proof)
        records.append(
            dict(
                case=case,
                harness=harness,
                arm=arm,
                observed=observed,
                passed=True,
                cleanup_complete=True,
                model_calls=0,
                image_id=image,
                workload_broker=dict(
                    broker, verified_before_release=True, workload_container_id=f"{len(records):064x}"
                ),
            )
        )
    report = dict(plan_only=False, model_calls=0, plan_id=ready["plan_id"], records=records)
    results.check_fixture_preflight(ready, report, image)
    claude_probe = next(r for r in records if r["harness"] == "claude" and "reference_runner" in r["observed"])
    replay = [
        dict(claude_probe, harness="codex") if r["harness"] == "codex" and "reference_runner" in r["observed"] else r
        for r in records
    ]
    with pytest.raises(ValueError, match="distinct workload containers"):
        results.check_fixture_preflight(ready, dict(report, records=replay), image)
    with pytest.raises(ValueError, match="readiness plan"):
        results.check_fixture_preflight(ready, dict(report, plan_id="another-plan"), image)
    with pytest.raises(ValueError, match="compute image"):
        results.check_fixture_preflight(ready, report, "sha256:" + "0" * 64)
    with pytest.raises(ValueError, match="broker"):
        results.check_fixture_preflight(
            ready, dict(report, records=[dict(records[0], workload_broker={}), *records[1:]]), image
        )
    for bad, reason in (
        ({}, "failed or missing"),
        (dict(proof, phase="initialize"), "failed or missing"),
        (dict(proof, draft_next_action="repair_baseline"), "failed or missing"),
        (dict(proof, runner_sha256="f" * 64), "differs"),
        (dict(proof, candidate_attempts=1), "no candidate"),
    ):
        records[0]["observed"]["reference_runner"] = bad
        with pytest.raises(ValueError, match=reason):
            results.check_fixture_preflight(ready, report, image)
    for record in records:
        if "reference_runner" in record["observed"]:
            record["observed"]["reference_runner"] = {"passed": False, "phase": "initialize", "diagnostic": "ENOSYS"}
    records[-2]["cleanup_complete"] = False
    with pytest.raises(ValueError) as error:
        results.check_fixture_preflight(ready, dict(report, records=records[:-1]), image)
    assert all(f"{harness}/skill/{POSITIVE_CASES[0]}" in str(error.value) for harness in ("claude", "codex"))
    assert "ENOSYS" in str(error.value) and "cleanup incomplete" in str(error.value)
    assert "missing preflight record" in str(error.value)


def test_trace_counts_are_bound_to_attempt_and_measure_only_explicit_reads(tmp_path):
    attempt_id = "2" * 32
    trace = tmp_path / "attempts" / attempt_id / "native/agent-execution.jsonl"
    trace.parent.mkdir(parents=True)
    for agent in results.AGENTS:
        calls = [
            {"name": "Read", "arguments": {"file_path": "/job/state.json"}},
            {"name": "functions.exec_command", "arguments": {"cmd": "cat ./state.json", "workdir": "/job"}},
            {"name": "Bash", "arguments": {"command": "cat *.json"}},
            {"name": "Write", "arguments": {"file_path": "/job/state.json"}},
        ]
        event = {"event": "final", "attempt_id": attempt_id}
        if agent == "codex_agent":
            event.update(paired_tools=calls, trace_complete=True)
        else:
            event["observations"] = {
                "source": "claude_code",
                "records": [
                    {
                        "kind": "agent_invocation",
                        "status": "completed",
                        "conversation": [
                            {"type": "function_call", "name": c["name"], "arguments": json.dumps(c["arguments"])}
                            for c in calls
                        ],
                    }
                ],
                "gaps": [],
            }
        trace.write_text(json.dumps(event) + "\n")
        data = trace.read_bytes()
        attempt = {
            "identity": {"attempt_id": attempt_id},
            "native_artifacts": [
                {
                    "path": trace.relative_to(tmp_path).as_posix(),
                    "size": len(data),
                    "sha256": results.sha256(data),
                    "redacted": False,
                }
            ],
        }
        assert results.trace_counts(tmp_path, attempt, agent) == {
            "observed_tool_calls": 4,
            "observed_repeated_file_reads": 1,
            "trace_status": "complete",
        }
        trace.write_text("{}")
        with pytest.raises(ValueError, match="Native artifact hash"):
            results.trace_counts(tmp_path, attempt, agent)
    assert results.trace_counts(None, None, results.AGENTS[0])["observed_tool_calls"] is None


def test_capture_diagnostic_uses_only_the_corresponding_receipt(tmp_path):
    attempt_id = "a" * 32
    identity = {"attempt_id": attempt_id, "work_id": "stopped-skill"}
    receipt_path = tmp_path / "attempts" / attempt_id / "native/host-execution.json"
    receipt_path.parent.mkdir(parents=True)
    gap = "process_history_incomplete"
    receipt = {"failure_kind": "invalid_value", "capture_stage": "protected_codex_finalize", "evidence_gap": gap}
    receipt_path.write_text(json.dumps({"attempt_id": attempt_id, "capture": {"capture_diagnostic": receipt}}))
    data = receipt_path.read_bytes()
    descriptor = {
        "path": receipt_path.relative_to(tmp_path).as_posix(),
        "size": len(data),
        "sha256": results.sha256(data),
        "redacted": False,
    }
    attempts = {attempt_id: {"identity": identity, "native_artifacts": [descriptor]}}
    producer = {
        "capture_failure_kind": "invalid_value",
        "capture_evidence_gap": {"code": gap, "transcript": "withheld"},
    }
    row = {"result_id": attempt_id, "identity": identity.copy(), "producer_record": producer}
    handoff = {"projection": {"records": [row]}}
    info = results.capture_diagnostics(handoff, attempts, None)[attempt_id]
    assert info == {
        "failure_kind": "invalid_value",
        "evidence_gap": gap,
        "transcript": "withheld",
        "capture_stage": None,
    }
    assert results.capture_diagnostics(handoff, attempts, tmp_path)[attempt_id] == dict(
        info, capture_stage="protected_codex_finalize"
    )
    producer["capture_failure_kind"] = "os_error"
    with pytest.raises(ValueError, match="differs from the exported attempt"):
        results.capture_diagnostics(handoff, attempts, tmp_path)
    producer["capture_failure_kind"] = "invalid_value"
    receipt_path.write_text("{}")
    with pytest.raises(ValueError, match="artifact hash"):
        results.capture_diagnostics(handoff, attempts, tmp_path)
    del producer["capture_evidence_gap"]
    assert results.capture_diagnostics(handoff, attempts, None)[attempt_id]["evidence_gap"] is None
    row["identity"]["work_id"] = "other"
    with pytest.raises(ValueError, match="unique attempt"):
        results.capture_diagnostics(handoff, attempts, None)


def test_verified_transcript_with_a_security_gap_does_not_become_a_capture_failure():
    identity = {"attempt_id": "b" * 32}
    attempts = {identity["attempt_id"]: {"identity": identity}}
    producer = {"capture_evidence_gap": {"code": "process_signal_relationship_unverified", "transcript": "verified"}}
    row = {"result_id": identity["attempt_id"], "identity": identity, "producer_record": producer}
    handoff = {"projection": {"records": [row]}}
    assert results.capture_diagnostics(handoff, attempts, None) == {
        identity["attempt_id"]: {
            "failure_kind": None,
            "evidence_gap": "process_signal_relationship_unverified",
            "transcript": "verified",
        }
    }


def test_subtotals_and_token_costs_compare_only_common_pairs():
    case1, case2, *_ = HISTORICAL_CASES
    agent = results.AGENTS[0]
    run = {
        "settings": {"grader": "pinned"},
        "provenance": {},
        "completion": {},
        "result_sha256": "a",
        "values": {},
        "telemetry": {},
    }
    for i, case in enumerate((case1, case2, *POSITIVE_CASES, ACTIVE_CASE)):
        for dim in ("efficiency", "correctness"):
            run["values"][agent, dim, case] = (100 - 10 * i, 100)
        for arm in results.ARMS:
            run["telemetry"][case, agent, arm] = {
                **dict.fromkeys(results.TOKEN_FIELDS, 10 * i),
                "finished_naturally": True,
                "deterministic_check": {"status": "passed"} if case not in HISTORICAL_CASES else None,
            }
    candidate = deepcopy(run)
    candidate["values"][agent, "efficiency", case2] = None
    candidate["telemetry"][case2, agent, "skill"]["cached_input_tokens"] = None
    candidate["telemetry"][POSITIVE_CASES[0], agent, "skill"]["deterministic_check"] = {"status": "failed"}
    doc = results.summarize(run, candidate)
    score = next(
        r for r in doc["rows"] if (r["group"], r["agent"], r["dimension"]) == ("historical_five", agent, "efficiency")
    )
    assert score["common_pairs"] == [case1] and score["reference"] == score["candidate"]
    assert case2 in score["missing_pairs"]["candidate"]
    assert {r["dimension"] for r in doc["rows"] if r["group"] == ACTIVE_CASE} == {"correctness"}
    usage = {(r["group"], r["agent"]): r for r in doc["matched_token_totals"]}
    assert usage["historical_five", agent]["candidate"]["skill"]["cached_input_tokens"] == 0
    assert usage[POSITIVE_CASES[0], agent]["candidate"]["skill"]["input_tokens"] is None
    assert (ACTIVE_CASE, agent) not in usage
    candidate["settings"]["grader"] = "changed"
    with pytest.raises(ValueError, match="grader"):
        results.summarize(run, candidate)


def test_cost_uses_only_observed_attempt_and_preserves_missing_fields():
    slot = POSITIVE_CASES[0], "codex_agent", "skill"
    record = dict(
        zip(("task_id", "harness", "evaluation_variant"), slot),
        repetition=1,
        target_id="t",
        model="m",
        execution_id="r",
        measurements=[
            {"measurement_id": "cached_tokens", "value": 0},
            {"measurement_id": "input_tokens", "value": 53},
            {"measurement_id": "judge_output_tokens", "value": 20},
            {"measurement_id": "finished_naturally", "boolean_value": True},
        ],
    )
    entry = results.attempt_metrics(slot, record, "attempt", None, None, "w", "t", "m", "r")
    assert (entry["input_tokens"], entry["cached_input_tokens"], entry["output_tokens"]) == (53, 0, None)
    assert entry["finished_naturally"] and entry["deterministic_check"]["status"] == "unavailable"
    record["evaluation_variant"] = "baseline"
    with pytest.raises(ValueError, match="metadata"):
        results.attempt_metrics(slot, record, "attempt", None, None, "w", "t", "m", "r")


def test_readiness_is_bound_to_executed_target_and_inputs():
    original = {"sha256": "suite"}
    assets = {"1": {"sha256": "fixture"}}
    dataset = {"sha256": "normalized", "native_sources": [original], "task_input_assets": assets}
    snapshot = {
        "dataset_sha256": "normalized",
        "dataset_sources": {"originals": [original]},
        "task_input_assets": assets,
    }
    handoff = {
        "target": {"manifest_sha256": "package"},
        "expected_work": [1],
        "source_manifest": {"snapshots": [snapshot]},
    }
    ready = {"targets": [handoff["target"]], "expected_work": [1], "datasets": [dataset]}
    results.verify_readiness(ready, handoff)
    for key, changed in (("targets", [{"manifest_sha256": "other"}]), ("expected_work", [2])):
        with pytest.raises(ValueError):
            results.verify_readiness(dict(ready, **{key: changed}), handoff)
    bad_dataset = dict(dataset, task_input_assets={"1": {"sha256": "other-fixture"}})
    with pytest.raises(ValueError, match="fixture"):
        results.verify_readiness(dict(ready, datasets=[bad_dataset]), handoff)


def test_native_codex_command_reads_resolve_within_cwd():
    def reads(cwd, path):
        return results.read_paths("exec_command", {"cwd": cwd, "cmd": "cat " + path})

    assert reads("/a", "score.json") == reads("/b", "/a/score.json")
    assert reads("/a", "score.json") != reads("/b", "score.json")
