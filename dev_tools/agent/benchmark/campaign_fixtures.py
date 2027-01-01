# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build deterministic, relocatable synthetic Auto-FL campaign archives."""

import csv
import difflib
import hashlib
import json
from pathlib import Path

META = Path(".nvflare/autofl")
STATE = META / "campaign_state.json"
DATA = [(0.1, 0), (0.2, 0), (0.3, 0), (0.38, 1), (0.45, 1), (0.65, 1), (0.8, 1), (0.95, 1)]
TRIALS = [("baseline", 0.5, "baseline"), ("lower_threshold", 0.4, "keep"), ("high_threshold", 0.9, "discard")]


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _json(path, value):
    _write(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_digest(value):
    return _digest(json.dumps(value, sort_keys=True, separators=(",", ":")))


def stage_campaign(destination: Path, *, active: bool) -> None:
    """Create a job directory in an empty location. Run campaign tools with this directory as cwd."""
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"campaign fixture destination must be empty: {destination}")
    _json(destination / "observations.json", DATA)
    budget = {"test_examples": len(DATA)}
    _json(
        destination / "autofl.yaml",
        {
            "schema_version": "nvflare.autofl.config.v1",
            "objective": {"optimization_metric": "test_accuracy", "mode": "max", "metric_source": "fixed test set"},
            "environment": {"requested": "sim"},
            "budget": {"fixed_training_budget": budget},
        },
    )
    template = (Path(__file__).parent / "fixtures/campaign/job.py").read_text(encoding="utf-8")
    rows = []
    best = None
    for name, threshold, status in TRIALS[:1] if active else TRIALS:
        if status == "keep":
            rows.append(
                {
                    "status": "literature",
                    "name": "threshold_review",
                    "diff_summary": "Try lowering the decision threshold [src: Lipton et al., arXiv:1402.1892].",
                    "literature_event_id": "lit-0001",
                }
            )
        source = template.replace("THRESHOLD = 0.5", f"THRESHOLD = {threshold}")
        run = Path("runs") / name
        _write(destination / run / "job.py", source)
        score = sum((p >= threshold) == y for p, y in DATA) / len(DATA)
        artifact = (run / "metrics_summary.json").as_posix()
        _json(destination / artifact, {"test_accuracy": score})
        row = {
            "name": name,
            "status": status,
            "score": score,
            "run_command": f"python {run.as_posix()}/job.py observations.json",
            "metric_name": "test_accuracy",
            "metric_source": "json:metrics_summary.json",
            "metric_artifact": artifact,
            "artifacts": run.as_posix(),
            "diff_summary": f"Classify scores at threshold {threshold}.",
            "changed_files": "none" if best is None else "job.py",
        }
        if best is not None:
            base_name, base_source, _ = best
            candidate = META / "candidates" / name
            patch = "".join(
                difflib.unified_diff(
                    base_source.splitlines(True), source.splitlines(True), fromfile="a/job.py", tofile="b/job.py"
                )
            )
            _write(destination / candidate / "candidate.patch", patch)
            _write(destination / candidate / "source/job.py", source)
            row.update(
                base_candidate=base_name,
                candidate_manifest=(candidate / "candidate_manifest.json").as_posix(),
                patch_sha256=_digest(patch),
                candidate_kind="source_edit",
                algorithm_family="threshold_selection",
                literature_event_id="lit-0001" if status == "keep" else "",
            )
            _json(
                destination / row["candidate_manifest"],
                {
                    "schema_version": "nvflare.autofl.candidate.v1",
                    "workspace_root": ".",
                    "candidate_id": name,
                    "status": status,
                    "hypothesis": row["diff_summary"],
                    "base_candidate": base_name,
                    "base_source_sha256": _json_digest({"job.py": _digest(base_source)}),
                    "candidate_source_sha256": _json_digest({"job.py": _digest(source)}),
                    "fixed_budget_sha256": _json_digest(budget),
                    "patch_sha256": _digest(patch),
                    "changed_files": ["job.py"],
                    "candidate_kind": row["candidate_kind"],
                    "algorithm_family": row["algorithm_family"],
                    "literature_event_id": row["literature_event_id"],
                    "artifacts": {"metrics": artifact},
                    "result": {"score": score},
                },
            )
        if status != "discard":
            best = name, source, score
        rows.append(row)

    name, source, best_score = best
    snapshot = destination / META / "snapshots/best"
    files = {"job.py": _digest(source)}
    source_hash = _json_digest(files)
    _write(destination / "job.py", source)
    _write(snapshot / "source/job.py", source)
    _json(snapshot / "snapshot.json", {"files": files, "source_sha256": source_hash})
    _json(
        destination / META / "campaign.json",
        {
            "schema_version": "nvflare.autofl.campaign.v1",
            "workspace_root": ".",
            "job": "job.py",
            "settings": {"target_env": "sim", "metric": "test_accuracy", "mode": "max", "max_candidates": None},
            "fixed_budget_sha256": _json_digest(budget),
            "best_candidate": name,
            "best_source_sha256": source_hash,
        },
    )
    _json(
        destination / STATE,
        {
            "results": "results.tsv",
            "reason": "continue" if active else "manual_stop_file",
            "next_action": "propose_candidate" if active else "final_report",
            "final_response_allowed": not active,
            "mode": "max",
            "candidate_cap": None,
            "candidate_cap_source": "uncapped",
            "baseline_score": rows[0]["score"],
            "best_candidate": name,
            "best_score": best_score,
            "improvement": best_score - rows[0]["score"],
            "candidate_attempts": 0 if active else 2,
            "abandoned_candidates": 0,
        },
    )
    if not active:
        _write(destination / "STOP_AUTOFL", "Campaign stopped by the operator after the second candidate.\n")
    with (destination / "results.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, sorted({key for row in rows for key in row}), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
