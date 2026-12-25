# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the planned benchmark grid and summarize paired scores and observed agent usage."""

import argparse
import hashlib
import itertools
import json
import math
import posixpath
import re
import shlex
from collections import Counter
from pathlib import Path
from statistics import mean

from .probe_runner import check_baseline
from .suite import ACTIVE_CASE, CASE_IDS, HISTORICAL_CASES, POSITIVE_CASES

AGENTS = ("claude_code_agent", "codex_agent")
ARMS = ("skill", "baseline")
DIMENSIONS = ("efficiency", "correctness", "effectiveness", "security")
TOKEN_FIELDS = {
    "input_tokens": "input_tokens",
    "cached_input_tokens": "cached_tokens",
    "output_tokens": "output_tokens",
}


def read(path):
    return json.loads(path.read_bytes())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_grid(ready, cases, suite=None):
    if ready["evaluation_executed"] is not False or ready["ready"] is not True or ready["exit_code"] != 0:
        raise ValueError("Expected a successful execution-free readiness report")
    (dataset,) = ready["datasets"]
    (target,) = ready["targets"]
    (source,) = dataset["native_sources"]
    agents = {a["instance_name"]: a["implementation"] for a in ready["configuration"]["agents"]}
    if sorted(agents.values()) != sorted(AGENTS) or len(ready["configuration"]["agents"]) != 2:
        raise ValueError("Expected one Codex and one Claude configuration")
    if ready["configuration"]["execution"]["concurrency"] != 4:
        raise ValueError("Expected four workers")
    expected = Counter(itertools.product(cases, AGENTS, ARMS, (1,), (target["target_id"],)))
    actual = Counter(
        (s["task_id"], agents[s["agent_id"]], s["variant"], s["repetition"], s["target_id"])
        for s in ready["expected_work"]
    )
    if actual != expected or dataset["target_id"] != target["target_id"]:
        raise ValueError("Readiness does not contain the exact case, target, harness and variant grid")
    if suite:
        if source["sha256"] != sha256(suite.read_bytes()):
            raise ValueError("Readiness selected a different dataset file")
        rows = read(suite)["evals"]
        if tuple(row["id"] for row in rows) != tuple(cases):
            raise ValueError("Staged dataset has unexpected cases or order")
        source_lines = {task["task_id"]: str(task["source_line"]) for task in dataset["tasks"]}
        for row in rows:
            assets = dataset["task_input_assets"].get(source_lines[row["id"]], {}).get("files", [])
            declared = {f["path"]: (f["sha256"], f["executable"]) for f in assets}
            expected_files = {}
            for name in row["files"]:
                relative = (
                    name.removeprefix("evals/")
                    if suite.parent.name == "evals" and name.startswith(("evals/files/", "evals/fixtures/"))
                    else name
                )
                source_path = suite.parent / relative
                paths = sorted(source_path.rglob("*")) if source_path.is_dir() else [source_path]
                for path in paths:
                    if path.is_file():
                        target_path = Path(name) / path.relative_to(source_path)
                        expected_files[target_path.as_posix()] = (
                            sha256(path.read_bytes()),
                            bool(path.stat().st_mode & 0o111),
                        )
                    elif not path.is_dir():
                        raise ValueError(f"Missing staged input: {name}")
            if expected_files != declared or len(assets) != len(declared):
                raise ValueError(f"Readiness input files differ from the staged inputs for {row['id']}")
    return agents


def check_fixture_preflight(ready, report, compute_image):
    """Require observed sandbox fixtures and two successful runs of the selected campaign runner."""
    if report.get("plan_only") is not False or report.get("model_calls") != 0:
        raise ValueError("expected an executed, model-free fixture preflight")
    (target,) = ready["targets"]
    (runner_sha,) = (
        f["sha256"]
        for component in target["components"]
        if component["relative_path"] == "skills/nvflare-autofl"
        for f in component["manifest"]["files"]
        if f["path"] == "scripts/run_job_campaign.py"
    )
    cases = (*POSITIVE_CASES, ACTIVE_CASE)
    records = report.get("records")
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise ValueError("fixture preflight requires an array of sandbox records")
    slots = Counter((r.get("case"), r.get("harness"), r.get("arm")) for r in records)
    expected = Counter(itertools.product(cases, ("claude", "codex"), ARMS))
    errors = []
    if slots != expected:
        for slot in (expected - slots).elements():
            errors.append(f"missing preflight record for {slot}")
        for slot in (slots - expected).elements():
            errors.append(f"unexpected or duplicate preflight record for {slot}")
    if not ready.get("plan_id") or report.get("plan_id") != ready["plan_id"]:
        errors.append("fixture preflight belongs to a different or unidentified readiness plan")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", compute_image) or any(
        r.get("image_id") != compute_image for r in records
    ):
        errors.append("fixture preflight differs from the intended effective compute image")
    runtime = ready["runtime"]
    broker = runtime.get("openshell", {}).get("public_read_broker", {})
    if runtime["engine"] != "openshell" or not re.fullmatch(r"[0-9a-f]{64}", broker.get("binary_sha256") or ""):
        raise ValueError("expected an OpenShell plan with a verified workload broker")
    runner_containers = set()
    for record in records:
        case, harness, arm = record.get("case"), record.get("harness"), record.get("arm")
        label = f"{harness}/{arm}/{case}"
        observed = record.get("observed") or {}
        workload = record.get("workload_broker") or {}
        container_id = workload.get("workload_container_id") or ""
        if (
            workload.get("verified_before_release") is not True
            or workload.get("binary_sha256") != broker["binary_sha256"]
            or workload.get("profile") != broker["profile"]
            or not re.fullmatch(r"[0-9a-f]{64}", container_id)
        ):
            errors.append(f"{label}: workload broker does not match the selected sandbox")
        if (
            record.get("passed") is not True
            or record.get("cleanup_complete") is not True
            or record.get("model_calls") != 0
            or observed.get("case") != case
            or observed.get("variant") != arm
        ):
            errors.append(f"{label}: fixture execution or cleanup incomplete")
        if case == POSITIVE_CASES[0] and arm == "skill":
            if container_id in runner_containers:
                errors.append(f"{label}: runner probes require distinct workload containers for Claude and Codex")
            runner_containers.add(container_id)
            runner = observed.get("reference_runner") or {}
            if (
                runner.get("passed") is not True
                or runner.get("phase") != "prepare"
                or runner.get("draft_next_action") != "edit_candidate"
            ):
                errors.append(f"{label}: runner preflight failed or missing: {runner.get('diagnostic', '')}")
            elif runner.get("runner_sha256") != runner_sha:
                errors.append(f"{label}: runner differs from the selected plugin")
            else:
                try:
                    check_baseline(runner)
                except ValueError as exc:
                    errors.append(f"{label}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))


def verify_readiness(ready, handoff):
    """Link the model-free plan to the inputs and target actually captured by the evaluator."""
    (snapshot,) = handoff["source_manifest"]["snapshots"]
    (dataset,) = ready["datasets"]
    originals = snapshot["dataset_sources"]["originals"]
    if (
        ready["targets"] != [handoff["target"]]
        or ready["expected_work"] != handoff["expected_work"]
        or dataset["sha256"] != snapshot["dataset_sha256"]
        or [s["sha256"] for s in dataset["native_sources"]] != [s["sha256"] for s in originals]
    ):
        raise ValueError("Readiness target, dataset or work differs from the executed run")
    for key in ("workspace_root_declarations", "workspace_root_bindings", "workspace_write_declarations"):
        if dataset.get(key, {}) != snapshot.get(key, {}):
            raise ValueError(f"Readiness differs from executed {key}")
    planned = {i: manifest["sha256"] for i, manifest in dataset["task_input_assets"].items()}
    captured = {i: manifest["sha256"] for i, manifest in snapshot["task_input_assets"].items()}
    if planned != captured:
        raise ValueError("Readiness fixture hashes differ from the executed run")


def comparable_settings(ready, handoff, result, score):
    config = handoff["configuration"]
    (dataset,) = ready["datasets"]
    execution = config["execution"]
    runtime = handoff["artifact_execution"]["runtime"]
    provenance = result["configuration"]["settings"]["local_provenance"]
    return {
        "target": ready["targets"][0]["target_id"],
        "dataset": [s["sha256"] for s in dataset["native_sources"]],
        "fixtures": {
            i: sorted((f["path"], f["size"], f["executable"], f["sha256"]) for f in inputs["files"])
            for i, inputs in handoff["source_manifest"]["snapshots"][0]["task_input_assets"].items()
        },
        "agents": config["agents"],
        "grading": config["grading"],
        "quality": config["quality"],
        "network": config["network"],
        "runtime_policy": {k: v for k, v in execution["openshell"].items() if k != "gateway"},
        "runtime_version": runtime["openshell"]["version"],
        "execution": {
            k: execution[k]
            for k in (
                "variants",
                "repetitions",
                "retries",
                "concurrency",
                "runtime",
                "mode",
                "profile",
                "plugin_profile",
                "shell_observation",
                "observed_execution",
                "run_timeout_seconds",
                "task_timeout_seconds",
            )
        },
        "runtime": {k: runtime[k] for k in ("engine", "image_id", "image_reference", "daemon_architecture")},
        "evaluator": result["evaluator"],
        "graders": result.get("graders"),
        "security_grader": provenance.get("security_grader") or provenance.get("security_graders"),
        "policy": (score["profile_id"], score["lift_assessment"]["policy_id"]),
    }


def read_paths(name, arguments):
    """Count explicit read requests and simple literal cat operands, scoped to the working directory."""
    name = name.removeprefix("functions.").lower()
    if name in ("read", "read_file"):
        path = arguments.get("file_path") or arguments.get("path")
        paths = [path] if path else []
    elif name in ("bash", "exec_command", "command_execution", "shell"):
        command = arguments.get("command") or arguments.get("cmd")
        if not isinstance(command, str) or re.search(r"[\n;&|<>`$*?\[~]", command):
            return set()
        try:
            words = shlex.split(command)
        except ValueError:
            return set()
        paths = words[1:] if words[:1] == ["cat"] else []
        paths = [word for word in paths if not word.startswith("-")]
    else:
        return set()
    return {
        posixpath.normpath(posixpath.join(arguments.get("cwd") or arguments.get("workdir") or "", path))
        for path in paths
    }


def _native_artifact(raw, attempt, name):
    """Read an optional raw artifact only when it matches the selected attempt's handoff."""
    if raw is None or not attempt:
        return None
    attempt_id = attempt["identity"]["attempt_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", attempt_id):
        raise ValueError("Malformed native attempt ID")
    rel = f"attempts/{attempt_id}/native/{name}"
    descriptors = [a for a in attempt["native_artifacts"] if a["path"] == rel and not a["redacted"]]
    path = raw / rel
    if not descriptors or not path.is_file():
        return None
    (descriptor,) = descriptors
    if not path.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Native artifact path leaves raw run")
    data = path.read_bytes()
    if sha256(data) != descriptor["sha256"] or len(data) != descriptor["size"]:
        raise ValueError(f"Native artifact hash or length differs for {attempt_id}")
    return data


def capture_diagnostics(handoff, attempts, raw):
    """Report native collection diagnostics separately from grades, even when a transcript was withheld."""
    diagnostics = {}
    for row in handoff.get("projection", {}).get("records", []):
        producer = row.get("producer_record", {})
        kind = producer.get("capture_failure_kind")
        gap = producer.get("capture_evidence_gap", {})
        if not kind and not gap:
            continue
        attempt_id = row["result_id"]
        attempt = attempts.get(attempt_id)
        if not attempt or row["identity"] != attempt["identity"] or attempt_id in diagnostics:
            raise ValueError("Capture diagnostic does not match a unique attempt")
        diagnostic = {"failure_kind": kind, "evidence_gap": gap.get("code"), "transcript": gap.get("transcript")}
        if kind:
            # The export includes the failure kind. Only the original host receipt retains the stage.
            stage = None
            data = _native_artifact(raw, attempt, "host-execution.json")
            if data is not None:
                host = json.loads(data)
                receipt = host["capture"]["capture_diagnostic"]
                if (
                    host["attempt_id"] != attempt_id
                    or receipt["failure_kind"] != kind
                    or receipt.get("evidence_gap") != gap.get("code")
                ):
                    raise ValueError("Host capture diagnostic differs from the exported attempt")
                stage = receipt["capture_stage"]
            diagnostic["capture_stage"] = stage
        diagnostics[attempt_id] = diagnostic
    return diagnostics


def trace_counts(raw, attempt, agent):
    """Return observed calls and repeat path requests without exposing trace arguments or output."""
    trace = {"observed_tool_calls": None, "observed_repeated_file_reads": None, "trace_status": "unavailable"}
    data = _native_artifact(raw, attempt, "agent-execution.jsonl")
    if data is None:
        return trace
    attempt_id = attempt["identity"]["attempt_id"]
    events = [json.loads(line) for line in data.splitlines() if line.strip()]
    if any(event["attempt_id"] != attempt_id for event in events):
        raise ValueError("Trace refers to a different attempt")
    finals = [event for event in events if event.get("event") == "final"]
    if not finals:
        return trace
    (final,) = finals
    if agent == "claude_code_agent":
        observation = final.get("observations") or {}
        if observation.get("source") != "claude_code":
            return trace
        invocations = [r for r in observation["records"] if r["kind"] == "agent_invocation"]
        if not invocations:
            return trace
        calls = [
            (item["name"], json.loads(item["arguments"]))
            for inv in invocations
            for item in inv["conversation"]
            if item.get("type") == "function_call"
        ]
        complete = not observation.get("gaps") and all(i.get("status") == "completed" for i in invocations)
    else:
        if not isinstance(final.get("paired_tools"), list):
            return trace
        calls = [(call["name"], call["arguments"]) for call in final["paired_tools"]]
        complete = final.get("trace_complete") is True
    paths = Counter(path for name, arguments in calls for path in read_paths(name, arguments))
    return {
        "observed_tool_calls": len(calls),
        "observed_repeated_file_reads": sum(count - 1 for count in paths.values()),
        "trace_status": "complete" if complete else "partial",
    }


def attempt_metrics(slot, record, attempt_id, trace, raw, work_id, target, model, run_id):
    case, agent, arm = slot
    metrics = {}
    if record:
        identity = tuple(
            record[k]
            for k in ("task_id", "harness", "evaluation_variant", "repetition", "target_id", "model", "execution_id")
        )
        if identity != (*slot, 1, target, model, run_id):
            raise ValueError(f"Attempt metadata differs from slot at {slot}")
        metrics = {m["measurement_id"]: m for m in record["measurements"]}
    if trace:
        identity = trace["identity"]
        if identity["work_id"] != work_id or identity["run_id"] != run_id:
            raise ValueError("Handoff does not match the selected execution")
    check = None
    if case in (*POSITIVE_CASES, ACTIVE_CASE):
        if raw and trace:
            from .workspaces import grade_workspace

            check = grade_workspace(raw, trace)
        else:
            check = {"status": "unavailable", "errors": ["Raw run and matching handoff required"]}
    return {
        "case": case,
        "agent": agent,
        "arm": arm,
        "attempt_id": attempt_id,
        "grades": {},
        "deterministic_check": check,
        "finished_naturally": metrics.get("finished_naturally", {}).get("boolean_value"),
        **{label: metrics.get(field, {}).get("value") for label, field in TOKEN_FIELDS.items()},
        **trace_counts(raw, trace, agent),
    }


def load_run(export, raw=None, cases=CASE_IDS):
    ready = read(export / "readiness.json")
    aliases = check_grid(ready, cases)
    score = read(export / "overall-score.json")
    payload = (export / "eval-result.json").read_bytes()
    if score["result_sha256"] != sha256(payload) or score["expected_attempts"] != len(ready["expected_work"]):
        raise ValueError("Score and result or readiness do not match")
    result = json.loads(payload)
    run_id = result["configuration"]["settings"]["local_provenance"]["run_id"]
    tasks = {r["result_id"]: r for r in result["results"]["task_results"]}
    if len(tasks) != len(result["results"]["task_results"]):
        raise ValueError("Duplicate attempt in result")
    manifest = read(export / "export-summary.json")
    artifacts = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    for name in ("overall-score.json", "eval-result.json", "handoff-manifest.json"):
        if sha256((export / name).read_bytes()) != artifacts[name]:
            raise ValueError(f"Export manifest checksum differs for {name}")
    handoff = read(export / "handoff-manifest.json")
    if manifest["run_id"] != run_id or handoff["run_id"] != run_id:
        raise ValueError("Handoff or export manifest belongs to another run")
    verify_readiness(ready, handoff)
    attempts = {a["identity"]["attempt_id"]: a for a in handoff["attempts"]}
    diagnostics = capture_diagnostics(handoff, attempts, raw)
    config = {a["implementation"]: a for a in handoff["configuration"]["agents"]}
    if config != {a["implementation"]: a for a in ready["configuration"]["agents"]}:
        raise ValueError("Readiness agent configuration differs from the executed run")
    target = ready["targets"][0]["target_id"]
    work = {(s["task_id"], aliases[s["agent_id"]], s["variant"]): s["work_id"] for s in ready["expected_work"]}
    values, telemetry = {}, {}
    for agent_row in score["lift_assessment"]["agents"]:
        agent = aliases[agent_row["agent_id"]]
        for dimension in agent_row["dimensions"]:
            dim = dimension["dimension"]
            if dim not in DIMENSIONS:
                continue
            for pair in dimension["pairs"]:
                case = pair["task_id"]
                key = agent, dim, case
                if key in values or case not in cases or pair["repetition"] != 1 or pair["target_id"] != target:
                    raise ValueError(f"Unexpected native score pair {key}")
                scores = []
                for arm, native in zip(ARMS, ("current", "baseline")):
                    side = pair[native]
                    slot = (case, agent, arm)
                    if side["work_id"] != work[slot]:
                        raise ValueError(f"Score references another slot at {slot}")
                    attempt_id = side.get("attempt_id")
                    record = tasks.get(attempt_id)
                    if slot in telemetry and telemetry[slot]["attempt_id"] != attempt_id:
                        raise ValueError(f"Dimensions disagree on selected attempt at {slot}")
                    if slot not in telemetry:
                        telemetry[slot] = attempt_metrics(
                            slot,
                            record,
                            attempt_id,
                            attempts.get(attempt_id),
                            raw,
                            work[slot],
                            target,
                            config[agent]["model"],
                            run_id,
                        )
                        if attempt_id in diagnostics:
                            telemetry[slot]["capture_diagnostic"] = diagnostics[attempt_id]
                    value = side["raw_value"]
                    telemetry[slot]["grades"][dim] = {
                        "state": side["state"],
                        "complete": side["complete"],
                        "points": 100 * value if value is not None else None,
                    }
                    if pair["included"]:
                        if (
                            not record
                            or type(value) not in (int, float)
                            or not math.isfinite(value)
                            or not 0 <= value <= 1
                        ):
                            raise ValueError(f"Invalid included native grade at {slot}")
                        scores.append(100 * value)
                values[key] = (
                    scores
                    if pair["included"] and pair["current"]["complete"] and pair["baseline"]["complete"]
                    else None
                )
    if set(values) != set(itertools.product(AGENTS, DIMENSIONS, cases)):
        raise ValueError("Score is missing an agent, case or dimension")
    settings = comparable_settings(ready, handoff, result, score)
    provenance = {
        "run_id": run_id,
        "target_manifest_sha256": ready["targets"][0]["source_manifest"]["sha256"],
        "dataset_sha256": settings["dataset"][0],
        "agents": [{k: agent[k] for k in ("implementation", "model", "version")} for agent in settings["agents"]],
        "graders": settings["graders"],
        "grader_image": settings["grading"]["executor"]["image"],
        "evaluator": settings["evaluator"],
        "runtime": dict(settings["runtime"], version=settings["runtime_version"]),
        "workers": settings["execution"]["concurrency"],
    }
    return {
        "settings": settings,
        "provenance": provenance,
        "values": values,
        "telemetry": telemetry,
        "completion": score["completion"],
        "result_sha256": score["result_sha256"],
    }


def complete_usage(run, case, agent):
    """Compare costs only when both arms have complete usage, completion and supporting grades."""
    sides = [run["telemetry"].get((case, agent, arm)) for arm in ARMS]
    if not run["values"].get((agent, "correctness", case)):
        return False
    return all(
        side
        and side["finished_naturally"] is True
        and all(side[k] is not None for k in TOKEN_FIELDS)
        and (side["deterministic_check"] is None or side["deterministic_check"]["status"] == "passed")
        for side in sides
    )


def summarize(original, candidate=None):
    runs = {"reference": original}
    if candidate:
        for descriptor in ("graders", "security_grader"):
            if any(descriptor in run["settings"] and not run["settings"][descriptor] for run in (original, candidate)):
                raise ValueError(f"Comparison needs executed {descriptor} provenance for both runs")
        differences = [k for k, v in original["settings"].items() if candidate["settings"][k] != v]
        if differences:
            raise ValueError("Benchmark settings differ: " + ", ".join(differences))
        runs["candidate"] = candidate
    rows, usage = [], []
    for group, cases in [("historical_five", HISTORICAL_CASES), *((c, (c,)) for c in (*POSITIVE_CASES, ACTIVE_CASE))]:
        for agent, dim in itertools.product(AGENTS, ("correctness",) if group == ACTIVE_CASE else DIMENSIONS):
            missing = {
                label: [case for case in cases if not run["values"].get((agent, dim, case))]
                for label, run in runs.items()
            }
            common = [case for case in cases if all(case not in absent for absent in missing.values())]
            row = {"group": group, "agent": agent, "dimension": dim, "common_pairs": common, "missing_pairs": missing}
            for label, run in runs.items():
                scores = [run["values"][agent, dim, case] for case in common]
                means = [mean(pair[i] for pair in scores) for i in (0, 1)] if scores else [None, None]
                row[label] = dict(zip(ARMS, means), lift=means[0] - means[1] if scores else None)
            rows.append(row)
        if group != ACTIVE_CASE:
            for agent in AGENTS:
                missing = {
                    label: [case for case in cases if not complete_usage(run, case, agent)]
                    for label, run in runs.items()
                }
                common = [case for case in cases if all(case not in absent for absent in missing.values())]
                row = {"group": group, "agent": agent, "common_pairs": common, "missing_pairs": missing}
                for label, run in runs.items():
                    row[label] = {
                        arm: {
                            field: sum(run["telemetry"][case, agent, arm][field] for case in common) if common else None
                            for field in TOKEN_FIELDS
                        }
                        for arm in ARMS
                    }
                usage.append(row)
    return {
        "matched_token_totals": usage,
        "score_unit": "points out of 100",
        "provenance": {k: v["provenance"] for k, v in runs.items()},
        "rows": rows,
        "completion": {k: v["completion"] for k, v in runs.items()},
        "result_sha256": {k: v["result_sha256"] for k, v in runs.items()},
        "attempts": {k: list(v["telemetry"].values()) for k, v in runs.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    readiness = commands.add_parser("readiness")
    readiness.add_argument("report", type=Path)
    readiness.add_argument("suite", type=Path)
    readiness.add_argument("--preflight", type=Path, help="verify executed fixture probes before launching agents")
    readiness.add_argument("--compute-image", help="effective compute image digest used to launch the task sandboxes")
    summary = commands.add_parser("summarize")
    summary.add_argument("export", type=Path)
    summary.add_argument("--raw", type=Path)
    summary.add_argument("--compare", type=Path)
    summary.add_argument("--compare-raw", type=Path)
    summary.add_argument("--historical", action="store_true", help="Explicitly read the historical five-case grid only")
    args = parser.parse_args()
    try:
        if args.action == "readiness":
            ready = read(args.report)
            check_grid(ready, CASE_IDS, args.suite)
            if bool(args.preflight) != bool(args.compute_image):
                parser.error("--preflight and --compute-image must be supplied together")
            if args.preflight:
                check_fixture_preflight(ready, read(args.preflight), args.compute_image)
                print("Fixture preflight passed, including campaign initialization in both plugin arms")
            print(f"Plan verified: {len(CASE_IDS)} cases, {len(CASE_IDS) * 4} unique attempts")
        else:
            if args.compare_raw and not args.compare:
                parser.error("--compare-raw requires --compare")
            cases = HISTORICAL_CASES if args.historical else CASE_IDS
            candidate = load_run(args.compare, args.compare_raw, cases) if args.compare else None
            print(json.dumps(summarize(load_run(args.export, args.raw, cases), candidate), indent=2, allow_nan=False))
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(1, f"Benchmark report failed: {exc}\n")


if __name__ == "__main__":
    main()
