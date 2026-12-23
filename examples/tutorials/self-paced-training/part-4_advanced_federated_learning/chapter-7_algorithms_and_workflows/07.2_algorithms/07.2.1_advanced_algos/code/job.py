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
from nvflare.app_opt.pt.recipes import FedAvgRecipe, FedOptRecipe, FedProxRecipe, ScaffoldRecipe
from nvflare.recipe import SimEnv, add_final_global_evaluation


def create_recipe(algorithm="fedavg", balanced=False):
    common = dict(
        name=f"{algorithm}-{'balanced' if balanced else 'skewed'}",
        model=create_model(),
        min_clients=2,
        num_rounds=3,
        train_script="client.py",
        train_args=f"--algorithm {algorithm}" + (" --balanced" if balanced else ""),
    )
    if algorithm == "fedavg":
        recipe = FedAvgRecipe(**common)
    elif algorithm == "fedprox":
        recipe = FedProxRecipe(fedprox_mu=0.1, **common)
    elif algorithm == "fedopt":
        optimizer = {"path": "torch.optim.SGD", "args": {"lr": 1.0, "momentum": 0.6}}
        recipe = FedOptRecipe(optimizer_args=optimizer, device="cpu", **common)
    elif algorithm == "scaffold":
        recipe = ScaffoldRecipe(**common)
    else:
        raise ValueError(algorithm)
    add_final_global_evaluation(recipe)
    return recipe


def main():
    parser = argparse.ArgumentParser(epilog="Recipe options: --export --export-dir PATH")
    parser.add_argument("--workspace-root", default="/tmp/nvflare/simulation")
    parser.add_argument("--algorithm", choices=["fedavg", "fedprox", "fedopt", "scaffold"], default="fedavg")
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    recipe = create_recipe(args.algorithm, args.balanced)
    env = SimEnv(num_clients=2, log_config="progress", workspace_root=args.workspace_root)
    run = recipe.execute(env)
    result = run.get_result(timeout=300)
    status = run.get_status()
    if result is None or status != RunStatus.FINISHED_COMPLETED.value:
        raise RuntimeError(f"Job {run.get_job_id()} failed ({status}). Results: {result}")
    print("Results:", result)


if __name__ == "__main__":
    main()
