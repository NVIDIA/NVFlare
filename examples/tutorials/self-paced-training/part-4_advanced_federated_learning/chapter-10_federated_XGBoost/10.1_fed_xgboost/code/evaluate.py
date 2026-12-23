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

import argparse
from pathlib import Path

import numpy as np
import xgboost as xgb
from client import SITES, load_csv, payments


def pooled_payments():
    batches = [payments(seed, 300) for seed in SITES.values()]
    features, labels = zip(*batches)
    return xgb.DMatrix(np.vstack(features), np.concatenate(labels))


def pooled_model(train, trees):
    params = {"objective": "binary:logistic", "max_depth": 3, "eta": 0.3, "tree_method": "hist", "nthread": 1}
    return xgb.train(params, train, num_boost_round=trees)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path, help="Workspace root containing both simulations")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--data-root", type=Path, help="Use the same prepared data as both training jobs")
    args = parser.parse_args()

    if args.data_root:
        train = load_csv(args.data_root / "base_xgb_data" / "train.csv")
        test = load_csv(args.data_root / "test.csv")
    else:
        train = pooled_payments()
        test = xgb.DMatrix(*payments(seed=42, size=500))
    positive = test.get_label() == 1
    models = {}
    for mode in ("bagging", "cyclic"):
        path = args.workspace / f"payments-{mode}" / "server/simulate_job/app_server/xgboost_model.json"
        model = xgb.Booster()
        model.load_model(path)
        models[mode] = model

    models["pooled"] = pooled_model(train, len(models["bagging"].get_dump()))
    label = "fraud" if args.data_root else "for review"
    print(f"Review threshold {args.threshold} on {len(positive)} payments, {positive.sum()} labeled {label}")
    for name, model in models.items():
        model.set_param({"eval_metric": "auc", "nthread": 1})
        scores = model.predict(test)
        flagged = scores >= args.threshold
        hits = np.sum(flagged & positive)
        auc = float(model.eval(test).rsplit(":", 1)[1])
        print(
            f"{name:8}  {len(model.get_dump())} trees  AUC {auc:.4f}  highest score {scores.max():.3f}  "
            f"flagged {flagged.sum()}  hits {hits}"
        )


if __name__ == "__main__":
    main()
