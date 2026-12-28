# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import csv

import numpy as np
from local_config import PROXIMAL_WEIGHT

import nvflare.client as flare
from nvflare.app_common.np.constants import NPConstants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--lr", type=float, required=True)
    args = parser.parse_args()
    flare.init()
    site = flare.system_info()["site_name"]
    with open(args.train, newline="") as data:
        rows = [r for r in csv.DictReader(data) if r["site"] == site]
    features = np.array([[float(r["x1"]), float(r["x2"]), 1.0] for r in rows])
    labels = np.array([int(r["label"]) for r in rows])
    while flare.is_running():
        model = flare.receive()
        initial = model.params[NPConstants.NUMPY_KEY]
        weights = initial.copy()
        for _ in range(4):
            probabilities = 1 / (1 + np.exp(-(features @ weights)))
            gradient = features.T @ (probabilities - labels) / len(labels)
            weights -= args.lr * (gradient + PROXIMAL_WEIGHT * (weights - initial))
        flare.send(flare.FLModel(params={NPConstants.NUMPY_KEY: weights}, current_round=model.current_round))


if __name__ == "__main__":
    main()
