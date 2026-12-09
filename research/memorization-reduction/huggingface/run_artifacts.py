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

"""Read the standard selector's artifacts; never perform model selection during training."""

import json
import math
from pathlib import Path

from dossier_data import SITES
from hf_model import sha256

from nvflare.app_common.app_constant import DefaultCheckpointFileName


def metric(metrics, name="ce"):
    values = [item["value"] for item in metrics if item["name"] == name]
    if len(values) != 1 or not math.isfinite(values[0]):
        raise ValueError(f"Missing or invalid {name} metric")
    return values[0]


def inspect_run(federation, workspace):
    """Validate native artifacts after successful simulation, without duplicating checkpoints."""
    federation, workspace = Path(federation).resolve(), Path(workspace).resolve()
    workspace.relative_to(federation)
    config = json.loads((federation / "run-config.json").read_text())
    rounds = config["rounds"]
    if config.get("selection") != "intime-ce-min" or not 2 <= rounds <= 40:
        raise ValueError("Expected fixed rounds with the standard CE selector")
    candidates = list((workspace / "server").rglob(DefaultCheckpointFileName.BEST_GLOBAL_MODEL))
    if len(candidates) != 1:
        raise ValueError("Expected exactly one standard best checkpoint; no final-checkpoint fallback")
    checkpoint = candidates[0]
    run_dir = checkpoint.parent.parent
    summary_path = run_dir / "metrics/metrics_summary.json"
    rounds_path = run_dir / "metrics/round_metrics.jsonl"
    summary = json.loads(summary_path.read_text())
    history = [json.loads(line) for line in rounds_path.read_text().splitlines() if line.strip()]
    if [row["round"] for row in history] != list(range(rounds)) or summary.get("final_round") != rounds - 1:
        raise ValueError("Incomplete standard round metrics")
    scores = []
    for row in history:
        sites = row["sites"]
        if len(sites) != len(SITES) or {site["name"] for site in sites} != set(SITES) or row["skipped_metrics"]:
            raise ValueError("Incomplete client validation metrics")
        values = [metric(site["metrics"]) for site in sites]
        # Both clients evaluate the same global weights on the same public cohort.
        score = sum(values) / len(values)
        if any(abs(value - score) > 1e-6 for value in values) or abs(metric(row["aggregated_metrics"]) - score) > 1e-6:
            raise ValueError("Client global-validation scores disagree")
        scores.append(score)
    # Round r evaluates the incoming model trained for r epochs. The selector
    # skips initialization (r=0); the final aggregate has no next training task.
    selected = min(range(1, rounds), key=lambda r: scores[r])
    if (
        summary.get("best_round") != selected
        or summary.get("best_metric_source") != "IntimeModelSelector"
        or summary.get("key_metric", {}).get("name") != "ce"
        or summary["key_metric"].get("mode") != "min"
        or abs(metric(summary.get("best_metrics", [])) - scores[selected]) > 1e-6
    ):
        raise ValueError("Standard best-model selection does not match validation metrics")
    files = {
        "checkpoint": checkpoint,
        "final_checkpoint": checkpoint.with_name(DefaultCheckpointFileName.GLOBAL_MODEL),
        "round_metrics": rounds_path,
        "metrics_summary": summary_path,
    }
    result = {
        "status": "completed",
        "workspace": str(workspace.relative_to(federation)),
        "completed_rounds": rounds,
        "selected_epoch": selected,
        "validation_ce": scores[selected],
        "selection": "intime-ce-min",
    }
    for name, path in files.items():
        result[name] = str(path.resolve().relative_to(federation))
        result[name + "_sha256"] = sha256(path)
    return result


def completed_run(federation):
    """Require an unchanged successful run receipt and its standard result files."""
    federation = Path(federation)
    receipt = json.loads((federation / "training.complete.json").read_text())
    actual = inspect_run(federation, federation / receipt["workspace"])
    if receipt != actual:
        raise ValueError("Completed run artifacts changed")
    return receipt
