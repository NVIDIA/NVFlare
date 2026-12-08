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

import pytest

from dev_tools.agent.benchmark import results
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
        with pytest.raises(ValueError, match="Trace hash"):
            results.trace_counts(tmp_path, attempt, agent)
    assert results.trace_counts(None, None, results.AGENTS[0])["observed_tool_calls"] is None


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
