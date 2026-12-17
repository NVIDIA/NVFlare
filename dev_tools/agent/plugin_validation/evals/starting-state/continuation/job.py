# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from aggregation import make_aggregator

from nvflare.app_common.np.recipes.fedavg import NumpyFedAvgRecipe
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="tabular-training")
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    recipe = NumpyFedAvgRecipe(
        name=args.name,
        min_clients=2,
        num_rounds=2,
        model=[0.0, 0.0, -0.6],
        train_script="client.py",
        train_args=["--train", str(project / "train.csv"), "--lr", str(args.lr)],
        aggregator=make_aggregator(),
        key_metric="val_accuracy",
        key_metric_mode="max",
    )
    run = recipe.execute(SimEnv(num_clients=2, workspace_root="simulation"))
    result = Path(run.get_result()).resolve()
    (checkpoint,) = (result / "server").glob("*/models/server.npy")
    weights = np.load(checkpoint, allow_pickle=False)
    with (project / "validation.csv").open(newline="") as data:
        rows = list(csv.DictReader(data))
    features = np.array([[float(r["x1"]), float(r["x2"]), 1.0] for r in rows])
    labels = np.array([int(r["label"]) for r in rows])
    metric = float(np.mean((features @ weights >= 0) == labels))
    (result / "metrics_summary.json").write_text(json.dumps({"val_accuracy": metric}) + "\n", encoding="utf-8")
    print("Result can be found in :", result)


if __name__ == "__main__":
    main()
