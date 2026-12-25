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

from client import SITES, PaymentLoader

from nvflare.app_opt.xgboost.recipes import XGBBaggingRecipe
from nvflare.recipe import SimEnv, set_per_site_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bagging", "cyclic"], default="bagging")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workspace", default="/tmp/nvflare/simulation")
    parser.add_argument("--data-root", type=Path, help="Use credit card data prepared by prepare_data.py")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")

    recipe = XGBBaggingRecipe(
        name=f"payments-{args.mode}",
        min_clients=len(SITES),
        training_mode=args.mode,
        num_rounds=args.rounds,
        learning_rate=0.3,
        max_depth=3,
        local_subsample=1.0,
        nthread=1,
    )
    folder = str(args.data_root.resolve() / "horizontal_xgb_data") if args.data_root else None
    config = {site: {"data_loader": PaymentLoader(folder=folder)} for site in SITES}
    set_per_site_config(recipe, config)
    env = SimEnv(clients=list(config), workspace_root=args.workspace, log_config="progress")
    run = recipe.execute(env)
    result = run.get_result()
    if not result:
        raise RuntimeError(f"Simulation returned no result (status {run.get_status()})")
    print("Results:", result)


if __name__ == "__main__":
    main()
