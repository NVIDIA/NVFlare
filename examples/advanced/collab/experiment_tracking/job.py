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
import os
from pathlib import Path

from workload import Coordinator, Trainer

from nvflare.collab import CollabRecipe
from nvflare.recipe import SimEnv, add_experiment_tracking


def main():
    parser = argparse.ArgumentParser(description="Compare two client losses with their mean over six rounds.")
    parser.add_argument(
        "--tracker",
        choices=["tensorboard", "mlflow", "wandb"],
        default="tensorboard",
        help="Use TensorBoard (default), local MLflow or offline W&B.",
    )
    parser.add_argument(
        "--placement",
        choices=["central", "clients", "server", "both"],
        default="central",
        help="central records all three series on the server (default). server records only the mean. "
        "clients keeps each loss at its site. both combines central and clients.",
    )
    args = parser.parse_args()

    recipe = CollabRecipe(
        job_name=f"collab_{args.tracker}_{args.placement}", client=Trainer(), server=Coordinator(), min_clients=2
    )
    # Each client measures squared error against its own synthetic training target.
    recipe.set_per_site_config({"site-1": {"target_value": 1.0}, "site-2": {"target_value": 5.0}})
    config = None
    if args.tracker == "wandb":
        config = {
            "mode": "offline",
            "wandb_args": {"project": "collab-tracking", "name": recipe.name, "job_type": "train"},
        }

    add_experiment_tracking(
        recipe,
        args.tracker,
        tracking_config=config,
        client_side=args.placement in ("clients", "both"),
        server_side=args.placement != "clients",
        forward_client_metrics=args.placement in ("central", "both"),
    )
    run = recipe.execute(SimEnv(clients=recipe.configured_sites()))
    result = run.get_result()
    if not result:
        raise RuntimeError(f"Simulation ended with status {run.get_status()}")

    sites = ["server", *recipe.configured_sites()]
    if args.tracker == "wandb":
        # Each simulator site runs in its own working directory by default.
        output = Path(os.environ.get("WANDB_DIR") or ".")
        folders = {Path(result) / site / output / "wandb" for site in sites}
        for folder in sorted(folders):
            if folder.is_dir():
                print(f"W&B files in {folder}")
        return

    for site in sites:
        folder = Path(result) / site / "simulate_job"
        if args.tracker == "tensorboard" and (folder / "tb_events").is_dir():
            print(f"tensorboard --logdir='{folder / 'tb_events'}'")
        if args.tracker == "mlflow" and (folder / "mlflow.db").is_file():
            print(f"mlflow ui --backend-store-uri 'sqlite:///{folder / 'mlflow.db'}'")


if __name__ == "__main__":
    main()
