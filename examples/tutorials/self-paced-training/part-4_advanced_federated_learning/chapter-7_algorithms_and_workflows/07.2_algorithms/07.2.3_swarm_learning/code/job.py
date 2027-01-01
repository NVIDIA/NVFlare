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

"""Train a CIFAR-10 model with Swarm learning and evaluate it across sites."""

import argparse

from model import Net

from nvflare.app_opt.pt.recipes.swarm import SwarmLearningRecipe
from nvflare.recipe import SimEnv


def create_recipe(num_rounds, train_args):
    return SwarmLearningRecipe(
        name="cifar10_swarm",
        model=Net(),
        min_clients=2,
        num_rounds=num_rounds,
        train_script="client.py",
        train_args={"script_args": train_args},
        do_cross_site_eval=True,
        cross_site_eval_timeout=300,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--workspace", default="/tmp/nvflare/jobs")
    parser.add_argument("--gpu", default=None, help="Optional GPU assignment, e.g. 0")
    args = parser.parse_args()

    train_args = f"--batch_size {args.batch_size} --local_epochs {args.local_epochs}"
    recipe = create_recipe(args.num_rounds, train_args)
    env = SimEnv(num_clients=2, workspace_root=args.workspace, gpu_config=args.gpu, log_config="progress")
    run = recipe.execute(env)
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
