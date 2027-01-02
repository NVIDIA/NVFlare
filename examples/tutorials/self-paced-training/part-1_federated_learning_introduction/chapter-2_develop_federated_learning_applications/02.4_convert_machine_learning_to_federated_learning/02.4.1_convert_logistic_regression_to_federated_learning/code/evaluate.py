# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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


import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, precision_score
from train_centralized import DATA_ROOT, lr_solver, sigmoid

HOSPITALS = ("Cleveland", "Hungarian", "Switzerland", "VA")


def compare_models(data_root, model_path):
    """Evaluate the saved final model and the centralized baseline on identical held-out rows."""
    data_root = Path(data_root)
    train_x = np.concatenate([np.load(data_root / f"site-{site}.train.x.npy") for site in range(1, 5)])
    train_y = np.concatenate([np.load(data_root / f"site-{site}.train.y.npy") for site in range(1, 5)])
    models = {"final_federated": np.load(model_path), "centralized": lr_solver(train_x, train_y)}
    rows = []
    for site, hospital in enumerate(HOSPITALS, 1):
        x = np.load(data_root / f"site-{site}.test.x.npy")
        y = np.load(data_root / f"site-{site}.test.y.npy").reshape(-1)
        x = np.concatenate((np.ones((len(x), 1)), x), axis=1)
        row = {"site": f"site-{site}", "hospital": hospital, "samples": len(x)}
        for name, theta in models.items():
            predictions = sigmoid(x @ theta).round().reshape(-1)
            row[f"{name}_accuracy"] = accuracy_score(y, predictions)
            row[f"{name}_precision"] = precision_score(y, predictions, zero_division=0)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", default=DATA_ROOT)
    parser.add_argument("--model_path", required=True, help="Final saved models/weights.npy from the server run")
    args = parser.parse_args()
    print("Held-out evaluation of saved final weights:", args.model_path)
    print(
        f"{'Hospital':<14} {'Samples':>7} {'FL accuracy':>12} {'Central acc.':>12} {'FL precision':>13} {'Central prec.':>13}"
    )
    for row in compare_models(args.data_root, args.model_path):
        print(
            f"{row['hospital']:<14} {row['samples']:>7} "
            f"{row['final_federated_accuracy']:>12.4f} {row['centralized_accuracy']:>12.4f} "
            f"{row['final_federated_precision']:>13.4f} {row['centralized_precision']:>13.4f}"
        )


if __name__ == "__main__":
    main()
