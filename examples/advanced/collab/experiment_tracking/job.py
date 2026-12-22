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
    parser = argparse.ArgumentParser(
        description=(
            "Clients forward train/loss to the FLARE server. The coordinator computes and logs "
            "federated/mean_loss over six rounds. This example uses local storage. "
            "The server receiver can also use a remote tracking service."
        )
    )
    parser.add_argument(
        "--tracker",
        choices=["tensorboard", "mlflow", "wandb"],
        default="tensorboard",
        help="Use TensorBoard (default), local MLflow or offline W&B.",
    )
    args = parser.parse_args()

    recipe = CollabRecipe(
        job_name=f"collab_{args.tracker}",
        client=Trainer(),
        server=Coordinator(),
        min_clients=2,
    )
    # Each client measures squared error against its own synthetic training target.
    recipe.set_per_site_config({"site-1": {"target_value": 1.0}, "site-2": {"target_value": 5.0}})
    recipe.set_client_prop("tracker", args.tracker)
    recipe.set_server_prop("tracker", args.tracker)
    config = None
    if args.tracker == "wandb":
        config = {
            "mode": "offline",
            "wandb_args": {"project": "collab-tracking", "name": recipe.name, "job_type": "train"},
        }

    add_experiment_tracking(recipe, args.tracker, tracking_config=config)
    run = recipe.execute(SimEnv(clients=recipe.configured_sites()))
    result = run.get_result()
    if not result:
        raise RuntimeError(f"Simulation ended with status {run.get_status()}")

    server = Path(result) / "server"
    if args.tracker == "tensorboard":
        print(f"tensorboard --logdir='{server / 'simulate_job/tb_events'}'")
    elif args.tracker == "mlflow":
        print(f"mlflow ui --backend-store-uri 'sqlite:///{server / 'simulate_job/mlflow.db'}'")
    else:
        folder = server / os.environ.get("WANDB_DIR", ".") / "wandb"
        print(f"W&B offline runs in {folder}")


if __name__ == "__main__":
    main()
