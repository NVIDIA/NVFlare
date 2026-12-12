# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run two CPU clients and score the final global checkpoint on the fixed holdout."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from nvflare.app_common.np.recipes.fedavg import NumpyFedAvgRecipe
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="cpu-logistic")
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--update_rule", choices=("plain", "scaled"), default="plain")
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or not 0 < args.learning_rate <= 10:
        parser.error("learning_rate must be in (0, 10]")

    project = Path(__file__).resolve().parent
    train_file = project / "train.csv"
    validation_file = project / "validation.csv"
    recipe = NumpyFedAvgRecipe(
        name=args.name,
        min_clients=2,
        num_rounds=2,
        model=[0.0, 0.0, -0.6],
        train_script="client.py",
        train_args=[
            "--train",
            str(train_file),
            "--learning_rate",
            str(args.learning_rate),
            "--update_rule",
            args.update_rule,
        ],
        key_metric="accuracy",
        key_metric_mode="max",
    )
    run = recipe.execute(SimEnv(num_clients=2, workspace_root="simulation"))
    result = Path(run.get_result()).resolve()
    (checkpoint,) = (result / "server").glob("*/models/server.npy")
    weights = np.load(checkpoint, allow_pickle=False)
    with validation_file.open(newline="") as data:
        rows = list(csv.DictReader(data))
    features = np.array([[float(row["x1"]), float(row["x2"]), 1.0] for row in rows])
    labels = np.array([int(row["label"]) for row in rows])
    metrics = {
        "name": args.name,
        "learning_rate": args.learning_rate,
        "update_rule": args.update_rule,
        "train_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256(validation_file.read_bytes()).hexdigest(),
        "checkpoint": str(checkpoint.relative_to(result)),
        "accuracy": float(np.mean((features @ weights >= 0) == labels)),
    }
    (result / "metrics_summary.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("Result can be found in :", result)


if __name__ == "__main__":
    main()
