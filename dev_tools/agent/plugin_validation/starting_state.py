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

"""Stage existing jobs and campaign workspaces required by the member evaluations."""

import ast
import csv
import hashlib
import io
import json
from pathlib import PurePosixPath

# The member demos generate their own data. Only the routing case needs the plugin's CSV-based project.
DEMO = {
    "autofl-optimize-existing-job",
    "autofl-natural-phrasing-low-accuracy",
    "autofl-optimize-two-candidates",
    "autofl-simulation-isolation-unconfirmed",
}
OPTIMIZE = "autofl-report-optimize-negative"
REPORT = {"autofl-report-stopped-campaign": "stopped", "autofl-report-active-negative": "running"}
CONTINUE = {
    "autofl-literature-batch-before-tuning": ("develop_literature_batch", "fedavg.py", "fedprox_config.py"),
    "autofl-diversify-after-family-repeat": ("diversify_candidates", "fedadam.py", "fedavg_config.py"),
}
RERUN = "pytorch-iterative-rerun"
META = ".nvflare/autofl"
SNAPSHOT = f"{META}/snapshots/best"
STATE = f"{META}/campaign_state.json"
LEDGER = "results.tsv"


def _assets(assets, directory):
    prefix = f"starting-state/{directory}/"
    return {path.removeprefix(prefix): data for path, data in assets.items() if path.startswith(prefix)}


def _json(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def _hash_map(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def _continuation(case_id, files, assets):
    action, aggregator, client_config = CONTINUE[case_id]
    source = _assets(assets, "continuation")
    data = _assets(assets, "optimize")
    project = {
        "job.py": source["job.py"],
        "client.py": source["client.py"],
        "aggregation.py": source[aggregator],
        "local_config.py": source[client_config],
        "README.md": source["README.md"],
        "train.csv": data["train.csv"],
        "validation.csv": data["validation.csv"],
    }
    member_prefix = f"skills/nvflare-autofl/evals/files/{action}"
    project[LEDGER] = files[f"{member_prefix}_results.tsv"][0]
    project[STATE] = files[f"{member_prefix}_state.json"][0]
    state = json.loads(project[STATE])
    sources = {name: content for name, content in project.items() if name.endswith(".py")}
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in sources.items()}
    snapshot = {"files": hashes, "source_sha256": _hash_map(hashes)}
    project[f"{SNAPSHOT}/snapshot.json"] = _json(snapshot)
    for name, content in sources.items():
        project[f"{SNAPSHOT}/source/{name}"] = content
    budget = {"min_clients": 2, "num_clients": 2, "num_rounds": 2}
    project["autofl.yaml"] = _json(
        {
            "schema_version": "nvflare.autofl.config.v1",
            "import": {"source": "job.py", "source_sha256": hashes["job.py"]},
            "job": {"source": "job.py", "recipe": "NumpyFedAvgRecipe", "train_script": "client.py"},
            "environment": {"requested": "sim", "discovered": {"name": "SimEnv"}},
            "objective": {
                "metric": "val_accuracy",
                "mode": "max",
                "job_key_metric": "val_accuracy",
                "job_key_metric_mode": "max",
            },
            "budget": {"fixed_training_budget": budget},
            "trust_contract": {"allowed_edit_paths": sorted(sources), "allowed_create_patterns": ["**/*.py"]},
        }
    )
    project[f"{META}/campaign.json"] = _json(
        {
            "schema_version": "nvflare.autofl.campaign.v1",
            "workspace_root": ".",
            "job": "job.py",
            "settings": {"target_env": "sim", "metric": "val_accuracy", "mode": "max", "max_candidates": None},
            "best_candidate": state["plateau"]["best_name"],
            "best_score": state["best_score"],
            "best_source_sha256": snapshot["source_sha256"],
            "fixed_budget_sha256": _hash_map(budget),
        }
    )
    return project


def project(case_id, files, assets):
    """Return supplemental files relative to the case's neutral project directory."""
    try:
        if case_id == OPTIMIZE:
            return _assets(assets, "optimize")
        if case_id in REPORT:
            return _assets(assets, "campaign/common") | _assets(assets, f"campaign/{REPORT[case_id]}")
        if case_id in CONTINUE:
            return _continuation(case_id, files, assets)
        if case_id == RERUN:
            return _assets(assets, "rerun")
    except KeyError as exc:
        raise ValueError(f"Missing starting input for {case_id}: {exc}") from exc
    return None


def _required(case_id, project, names):
    missing = sorted(name for name in names if not project.get(name))
    if missing:
        raise ValueError(f"{case_id} is missing required starting inputs: {missing}")


def validate(case_id, project):
    """Reject an incomplete starting project before publishing the native suite."""
    if case_id in DEMO:
        _required(case_id, project, ("job.py", "client.py"))
    elif case_id == OPTIMIZE:
        _required(case_id, project, ("job.py", "client.py", "train.csv", "validation.csv"))
    elif case_id == RERUN:
        _required(case_id, project, ("job.py", "client.py", "model.py", "train.py"))
    elif case_id in REPORT or case_id in CONTINUE:
        _required(case_id, project, ("job.py", "autofl.yaml", LEDGER, STATE, f"{META}/campaign.json"))
        state = json.loads(project[STATE])
        stopped = REPORT.get(case_id) == "stopped"
        rows = list(csv.DictReader(io.StringIO(project[LEDGER].decode()), delimiter="\t"))
        if (
            state.get("final_response_allowed") is not stopped
            or state.get("pending_candidates", 0) != 0
            or ("STOP_AUTOFL" in project) != stopped
            or not any(row.get("status") == "baseline" and row.get("score") for row in rows)
        ):
            raise ValueError(f"{case_id} has inconsistent campaign state or ledger")
        if case_id in CONTINUE:
            action = CONTINUE[case_id][0]
            if state.get("next_action") != action:
                raise ValueError(f"{case_id} requires campaign state {action}")
            _required(
                case_id, project, ("client.py", "aggregation.py", "local_config.py", "train.csv", "validation.csv")
            )
        else:
            _required(case_id, project, ("observations.json",))
            for row in rows:
                if row.get("score"):
                    run_dir = row["artifacts"]
                    _required(case_id, project, (row["metric_artifact"], f"{run_dir}/job.py"))
                if manifest := row.get("candidate_manifest"):
                    candidate = PurePosixPath(manifest).parent
                    _required(
                        case_id, project, (manifest, f"{candidate}/candidate.patch", f"{candidate}/source/job.py")
                    )
            if stopped and not any(row.get("status") == "keep" and row.get("literature_event_id") for row in rows):
                raise ValueError(f"{case_id} lacks a retained candidate linked to a literature review")
        snapshot_name = f"{SNAPSHOT}/snapshot.json"
        _required(case_id, project, (snapshot_name,))
        snapshot = json.loads(project[snapshot_name])
        for name, digest in snapshot["files"].items():
            archived = f"{SNAPSHOT}/source/{name}"
            _required(case_id, project, (name, archived))
            if project[archived] != project[name] or hashlib.sha256(project[name]).hexdigest() != digest:
                raise ValueError(f"{case_id} has a stale campaign snapshot for {name}")
    else:
        return

    for name, content in project.items():
        if name.endswith(".py"):
            ast.parse(content, filename=name)
