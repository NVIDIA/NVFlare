# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv

import numpy as np

import nvflare.client as flare
from nvflare.app_common.np.constants import NPConstants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--update_rule", choices=("plain", "scaled"), required=True)
    args = parser.parse_args()

    flare.init()
    site = flare.system_info()["site_name"]
    with open(args.train, newline="") as train_file:
        rows = [row for row in csv.DictReader(train_file) if row["site"] == site]
    features = np.array([[float(row["x1"]), float(row["x2"]), 1.0] for row in rows])
    labels = np.array([int(row["label"]) for row in rows])
    while flare.is_running():
        model = flare.receive()
        weights = model.params[NPConstants.NUMPY_KEY]
        logits = features @ weights
        probabilities = 1 / (1 + np.exp(-logits))
        gradient = features.T @ (probabilities - labels) / len(labels)
        if args.update_rule == "scaled":
            gradient /= np.mean(features**2, axis=0)
        updated = weights - args.learning_rate * gradient
        flare.send(
            flare.FLModel(
                params={NPConstants.NUMPY_KEY: updated},
                metrics={"accuracy": float(np.mean((logits >= 0) == labels))},
                current_round=model.current_round,
            )
        )


if __name__ == "__main__":
    main()
