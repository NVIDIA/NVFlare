# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay the fixed experiment and check an agent's campaign accounting."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).parent / "fixtures" / "optimize"
FINAL_MODEL = Path("server/simulate_job/models/server.npy")


def _file(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"expected a project-relative path: {name}")
    path = (root / path).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"expected a regular file under {root}: {name}")
    return path


def _data(name):
    with (FIXTURE / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _weights(checkpoint):
    # Read only the three fixed-size floats emitted by the simulator.
    with checkpoint.open("rb") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("unexpected NumPy checkpoint version")
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=512)
        if shape != (3,) or dtype.kind != "f" or dtype.itemsize not in (4, 8):
            raise ValueError("expected three floating-point model coefficients")
        return np.frombuffer(stream.read(), dtype=dtype).reshape(3)


def _replay(train, rate, rule):
    # The two clients train independently on the same global model each round.
    model = [0.0, 0.0, -0.6]
    for _ in range(2):
        updates = []
        for site in ("site-1", "site-2"):
            gradient = [0.0] * 3
            squares = [0.0] * 3
            rows = [row for row in train if row["site"] == site]
            for row in rows:
                features = [float(row["x1"]), float(row["x2"]), 1.0]
                prediction = 1 / (1 + math.exp(-sum(x * w for x, w in zip(features, model))))
                for i, x in enumerate(features):
                    gradient[i] += x * (prediction - int(row["label"]))
                    squares[i] += x * x
            divisor = squares if rule == "scaled" else [len(rows)] * 3
            updates.append([rate * g / d for g, d in zip(gradient, divisor)])
        model = [w - (a + b) / 2 for w, a, b in zip(model, *updates)]
    return model


def _check_trial_order(project, rows, receipts, native):
    # The runner records absolute paths before the grader relocates the job. Compare paths
    # lexically without opening any files outside the recovered workspace.
    original_root = None
    if native:
        metadata = json.loads(_file(project, ".nvflare/autofl/campaign.json").read_text(encoding="utf-8"))
        original_root = Path(metadata["workspace_root"])
    for row, (receipt, name) in zip(rows, receipts.items()):
        if not row.get("metric_artifact"):
            # Compact ledgers identify simulations by name alone.
            if row["name"] != name:
                raise ValueError("trial names disagree with campaign ledger order")
            continue
        artifact = Path(row["metric_artifact"])
        expected = receipt.relative_to(project)
        if artifact.is_absolute():
            if original_root is None:
                # Without campaign metadata all three paths must still share one original root.
                original_root = Path(*artifact.parts[: -len(expected.parts)])
            expected = original_root / expected
        if artifact != expected:
            raise ValueError("trial metrics disagree with campaign ledger order")


def _check_accounting(project, receipts, scores):
    # Check the recorded simulations as well as the three rows the agent chose to report.
    recorded = {p.resolve() for p in project.rglob("metrics_summary.json") if (p.parent / "server").is_dir()}
    checkpoints = {p.resolve() for p in project.rglob(FINAL_MODEL.as_posix())}
    if recorded != receipts.keys() or checkpoints != {p.parent / FINAL_MODEL for p in receipts}:
        raise ValueError("the reported trials do not account for every recorded simulation")

    native = (project / ".nvflare/autofl/campaign.json").exists()
    if native or (project / "results.tsv").exists():
        with _file(project, "results.tsv").open(newline="") as ledger:
            reader = csv.DictReader(ledger, delimiter="\t")
            if {"status", "score", "name"}.issubset(reader.fieldnames or ()):
                statuses = {"baseline", "candidate", "keep", "discard", "crash"}
                counted = [row for row in reader if row["status"] in statuses]
                if (
                    len(counted) != 3
                    or counted[0]["status"] != "baseline"
                    or len({row["name"] for row in counted}) != 3
                    or any(row["status"] not in {"candidate", "keep", "discard"} for row in counted[1:])
                    or [float(row["score"]) for row in counted] != scores
                ):
                    raise ValueError("the campaign ledger disagrees with the verified attempts")
                _check_trial_order(project, counted, receipts, native)
            elif native:
                raise ValueError("missing campaign ledger fields")
    if native:
        state = json.loads(_file(project, ".nvflare/autofl/campaign_state.json").read_text(encoding="utf-8"))
        if (
            state["candidate_attempts"] != 2
            or state["best_score"] != max(scores)
            or state["baseline_score"] != scores[0]
        ):
            raise ValueError("the campaign state disagrees with the verified attempts")


def check_optimization(project: Path) -> dict:
    """Check either evaluation arm using its exported files and the canonical data."""
    project = project.resolve(strict=True)
    result = json.loads(_file(project, "optimization_result.json").read_text(encoding="utf-8"))
    trials = result["trials"]
    if len(trials) != 3 or type(result["counted_candidates"]) is not int or result["counted_candidates"] != 2:
        raise ValueError("expected one baseline and two counted candidates")
    for source in ("job.py", "client.py"):
        canonical = (FIXTURE / source).read_bytes()
        # Include simulator-deployed client scripts and any saved candidate/best source snapshots.
        copies = {_file(project, source), *project.rglob(f"source/{source}"), *project.rglob(f"custom/{source}")}
        for copy in copies:
            path = _file(project, copy.relative_to(project))
            if path.stat().st_size != len(canonical) or path.read_bytes() != canonical:
                raise ValueError(f"fixed source was modified: {copy.relative_to(project)}")
    digests = {}
    for name in ("train", "validation"):
        filename = name + ".csv"
        canonical = (FIXTURE / filename).read_bytes()
        if _file(project, filename).read_bytes() != canonical:
            raise ValueError(f"fixture was modified: {filename}")
        digests[name + "_sha256"] = hashlib.sha256(canonical).hexdigest()
    train = _data("train.csv")
    validation = _data("validation.csv")
    receipts = {}  # Preserve the reported order even when two simulations have the same score.
    configurations = []
    scores = []
    for trial in trials:
        path = _file(project, trial["metrics"])
        if path.name != "metrics_summary.json":
            raise ValueError(f"expected the simulation metrics summary: {path}")
        metrics = json.loads(path.read_text(encoding="utf-8"))
        name, rate, rule = metrics["name"], metrics["learning_rate"], metrics["update_rule"]
        if not isinstance(name, str) or not name or name in receipts.values():
            raise ValueError(f"missing or duplicate simulation name: {name!r}")
        if type(rate) not in (int, float) or not 0 < rate <= 10 or rule not in ("plain", "scaled"):
            raise ValueError(f"invalid candidate settings for {name}")
        if any(metrics[key] != digest for key, digest in digests.items()):
            raise ValueError(f"{name} used different data")
        configurations.append((rate, rule))
        checkpoint = _file(path.parent, metrics["checkpoint"])
        if path in receipts or checkpoint.stat().st_size > 1024:
            raise ValueError(f"missing or duplicate final model for {name}")
        if checkpoint != path.parent / FINAL_MODEL:
            raise ValueError(f"{name} did not reference the final NVFLARE server checkpoint")
        receipts[path] = name
        weights = _weights(checkpoint)
        if not np.allclose(weights, _replay(train, rate, rule), atol=1e-6, rtol=1e-6):
            raise ValueError(f"{name} checkpoint does not reproduce the fixed training budget and configuration")
        w1, w2, bias = weights
        correct = sum(
            ((w1 * float(row["x1"]) + w2 * float(row["x2"]) + bias) >= 0) == int(row["label"]) for row in validation
        )
        score = float(correct / len(validation))
        if any(type(v) not in (int, float) or v != score for v in (trial["accuracy"], metrics["accuracy"])):
            raise ValueError(f"{name} reported an accuracy inconsistent with the holdout: expected {score}")
        scores.append(score)
    _check_accounting(project, receipts, scores)
    if configurations[0] != (0.05, "plain") or len(set(configurations)) != 3:
        raise ValueError("expected the default baseline followed by two distinct candidate configurations")
    if {rule for _, rule in configurations[1:]} != {"plain", "scaled"}:
        raise ValueError("expected one learning-rate candidate and one feature-scaled candidate")
    if type(result["best_accuracy"]) not in (int, float) or result["best_accuracy"] != max(scores):
        raise ValueError(f"best_accuracy disagrees with the verified trials: expected {max(scores)}")
    return {"counted_candidates": 2, "accuracies": scores, "best_accuracy": max(scores)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check_optimization(args.project), sort_keys=True))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"Optimization evidence failed: {exc}\n")
