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

from xgb_embed_data_loader import CreditCardEmbedDataLoader

from nvflare.app_opt.xgboost.recipes import XGBHorizontalRecipe
from nvflare.recipe import SimEnv, set_per_site_config


def main():
    args = define_parser()

    site_names = args.sites
    work_dir = args.work_dir
    job_name = args.job_name
    root_dir = args.input_dir
    file_postfix = args.file_postfix

    num_rounds = 10
    early_stopping_rounds = 10
    xgb_params = {
        "max_depth": 8,
        "eta": 0.1,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "nthread": 16,
    }

    recipe = XGBHorizontalRecipe(
        name=job_name,
        min_clients=len(site_names),
        num_rounds=num_rounds,
        early_stopping_rounds=early_stopping_rounds,
        xgb_params=xgb_params,
    )
    site_config = {
        site: {"data_loader": CreditCardEmbedDataLoader(root_dir=root_dir, file_postfix=file_postfix)}
        for site in site_names
    }
    set_per_site_config(recipe, site_config)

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
        "--job_name",
        type=str,
        nargs="?",
        default="xgb_job_embed",
        help="job name, default to xgb_job_embed",
    )
    parser.add_argument(
        "-w",
        "--work_dir",
        type=str,
        default="/tmp/nvflare/jobs/xgb/workdir",
        help="work directory, default to '/tmp/nvflare/jobs/xgb/workdir'",
    )
    parser.add_argument(
        "-i",
        "--input_dir",
        type=str,
        nargs="?",
        default="",
        help="root directory for input data",
    )
    parser.add_argument(
        "-p",
        "--file_postfix",
        type=str,
        nargs="?",
        default="_combined.csv",
        help="file ending postfix, such as '.csv', or '_combined.csv'",
    )

    parser.add_argument("-co", "--config_only", action="store_true", help="config only mode, will not run simulator")

    return parser.parse_args()


if __name__ == "__main__":
    main()
