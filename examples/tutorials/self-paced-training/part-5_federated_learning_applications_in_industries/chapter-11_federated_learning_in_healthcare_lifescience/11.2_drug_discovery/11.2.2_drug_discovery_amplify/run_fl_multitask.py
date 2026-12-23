# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""
Run FL for AMPLIFY sequence regression.
"""

import argparse
import os

from src.filters import ExcludeParamsFilter
from src.model import AmplifyRegressor

from nvflare.app_opt.pt.recipes import FedAvgRecipe
from nvflare.recipe import SimEnv, set_per_site_config

tasks = ["aggregation", "binding", "expression", "immunogenicity", "polyreactivity", "tm"]


def main(args):
    train_script = "src/finetune_seqclassification_fl.py"

    # Parse layer sizes from string to list of integers
    layer_sizes = [int(size) for size in args.layer_sizes.split(",")]

    # Define the initial global model on the server
    model = AmplifyRegressor(pretrained_model_name_or_path=args.pretrained_model, layer_sizes=layer_sizes)

    recipe = FedAvgRecipe(
        name=f"amplify_seqregression_{args.exp_name}",
        min_clients=len(tasks),
        num_rounds=args.num_rounds,
        model=model,
        train_script=train_script,
    )
    site_config = {}
    # Add clients using "task" as client_name
    for client_name in tasks:
        train_csv = os.path.join(args.data_root, client_name, "train_data.csv")
        test_csv = os.path.join(args.data_root, client_name, "test_data.csv")
        site_config[client_name] = {
            "train_args": [
                "--n_epochs",
                str(args.local_epochs),
                "--pretrained_model",
                args.pretrained_model,
                "--layer_sizes",
                args.layer_sizes,
                "--train_csv",
                train_csv,
                "--test_csv",
                test_csv,
            ]
        }

    set_per_site_config(recipe, site_config)
    # Each task keeps its personalized regression head.
    recipe.add_client_output_filter(ExcludeParamsFilter(exclude_vars="regressor"), tasks=["train", "validate"])
    recipe.export("./job_configs")
    env = SimEnv(
        clients=tasks, workspace_root="/tmp/nvflare/AMPLIFY/multitask", gpu_config=args.sim_gpus, log_config="full"
    )
    run = recipe.execute(env)
    print("Results:", run.get_result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_rounds", type=int, help="Number of rounds", required=False, default=30)
    parser.add_argument("--local_epochs", type=int, help="Number of local epochs", required=False, default=10)
    parser.add_argument("--exp_name", type=str, help="Job name prefix", required=False, default="fedavg")
    parser.add_argument(
        "--pretrained_model",
        choices=["chandar-lab/AMPLIFY_120M", "chandar-lab/AMPLIFY_350M"],
        help="AMPLIFY model",
        required=False,
        default="chandar-lab/AMPLIFY_120M",
    )
    parser.add_argument(
        "--sim_gpus",
        type=str,
        help="GPU indexes to simulate clients, e.g., '0,1,2,3' if you want to run 4 clients, each on a separate GPU. By default run all clients on the same GPU 0.",
        required=False,
        default="0",
    )
    parser.add_argument(
        "--layer_sizes",
        type=str,
        default="128,64,32",
        help="Comma-separated list of layer sizes for the regression MLP",
    )
    parser.add_argument(
        "--data_root", type=str, default=f"{os.getcwd()}/FLAb/data_fl", help="Root directory for training and test data"
    )
    args = parser.parse_args()

    main(args)
