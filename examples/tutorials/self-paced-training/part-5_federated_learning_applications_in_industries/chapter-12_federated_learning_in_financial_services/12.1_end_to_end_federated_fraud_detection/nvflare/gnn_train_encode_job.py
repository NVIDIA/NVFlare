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
import os

from torch_geometric.nn import GraphSAGE

from nvflare.app_opt.pt.recipes import FedAvgRecipe
from nvflare.recipe import SimEnv, set_per_site_config


def main():
    args = define_parser()

    site_names = args.sites
    n_clients = len(site_names)

    work_dir = args.work_dir
    task_script_path = args.task_script_path
    task_script_args = args.task_script_args

    # Define the model
    model = GraphSAGE(
        in_channels=10,
        hidden_channels=64,
        num_layers=2,
        out_channels=64,
    )
    recipe = FedAvgRecipe(
        name="gnn_train_encode_job",
        min_clients=n_clients,
        num_rounds=args.num_rounds,
        model=model,
        train_script=task_script_path,
        train_args=task_script_args,
        key_metric="",  # Local training loss does not measure the incoming global model.
    )

    set_per_site_config(recipe, {site: {} for site in site_names})

    if work_dir:
        recipe.export(work_dir)

    if not args.config_only:
        env = SimEnv(clients=site_names, workspace_root=os.path.join(work_dir, "simulation"))
        run = recipe.execute(env)
        print("Results:", run.get_result())


def define_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--sites",
        nargs="+",
        type=str,
        required=True,
        help="Space separated site names",
    )
    parser.add_argument(
        "-n",
        "--num_rounds",
        type=int,
        default=5,
        help="number of FL rounds",
    )
    parser.add_argument(
        "-w",
        "--work_dir",
        type=str,
        default="/tmp/nvflare/jobs/xgb/workdir",
        help="work directory, default to '/tmp/nvflare/jobs/xgb/workdir'",
    )

    parser.add_argument(
        "-p",
        "--task_script_path",
        type=str,
        required=True,
        help="task script",
    )

    parser.add_argument(
        "-a",
        "--task_script_args",
        type=str,
        nargs="?",
        default="",
        help="",
    )

    parser.add_argument("-co", "--config_only", action="store_true", help="config only mode, will not run simulator")

    return parser.parse_args()


if __name__ == "__main__":
    main()
