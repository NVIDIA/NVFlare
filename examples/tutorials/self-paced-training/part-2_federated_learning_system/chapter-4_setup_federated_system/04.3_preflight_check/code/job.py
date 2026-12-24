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

from model import create_model

from nvflare.apis.job_def import RunStatus
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import ProdEnv, SimEnv, add_final_global_evaluation


def create_recipe(num_rounds=3):
    recipe = FedAvgRecipe(
        name="site-training",
        model=create_model(),
        min_clients=2,
        num_rounds=num_rounds,
        train_script="client.py",
    )
    add_final_global_evaluation(recipe)
    return recipe


def main():
    parser = argparse.ArgumentParser(epilog="Recipe options: --export --export-dir PATH")
    parser.add_argument("--num-rounds", type=int, default=3)
    parser.add_argument("--startup-kit", help="Administrator kit for an existing federation")
    parser.add_argument("--username", help="Administrator for --startup-kit (default: admin@nvidia.com)")
    args = parser.parse_args()
    if args.num_rounds < 1:
        parser.error("--num-rounds must be at least 1")
    if args.username is not None and not args.startup_kit:
        parser.error("--username requires --startup-kit")

    recipe = create_recipe(args.num_rounds)
    if args.startup_kit:
        env = ProdEnv(startup_kit_location=args.startup_kit, username=args.username or "admin@nvidia.com")
    else:
        env = SimEnv(num_clients=2, log_config="progress")

    run = recipe.execute(env)
    result = run.get_result(timeout=300, clean_up=False)
    status = run.get_status()
    if result is None or status != RunStatus.FINISHED_COMPLETED.value:
        raise RuntimeError(f"Job {run.get_job_id()} did not complete successfully ({status}). Results: {result}")


if __name__ == "__main__":
    main()
