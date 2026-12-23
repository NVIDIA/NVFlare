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

"""Run the CIFAR-10 cyclic and Swarm workflows with the same Client API trainer."""

import argparse

from net import Net

from nvflare.app_common.ccwf.ccwf_job import CCWFJob, CyclicClientConfig, CyclicServerConfig
from nvflare.app_common.ccwf.comps.simple_model_shareable_generator import SimpleModelShareableGenerator
from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
from nvflare.app_opt.pt.recipes.cyclic import CyclicRecipe
from nvflare.app_opt.pt.recipes.swarm import SwarmLearningRecipe
from nvflare.job_config.script_runner import ScriptRunner
from nvflare.recipe import SimEnv
from nvflare.recipe.spec import Recipe


class ClientControlledCyclicRecipe(Recipe):
    """Coordinate the job on the server while the clients pass weights directly."""

    def __init__(self, num_rounds, train_args):
        job = CCWFJob(name="cifar10_client_cyclic", min_clients=2)
        job.add_cyclic(
            server_config=CyclicServerConfig(num_rounds=num_rounds, max_status_report_interval=300),
            client_config=CyclicClientConfig(
                executor=ScriptRunner(script="client.py", script_args=train_args),
                persistor=PTFileModelPersistor(model=Net()),
                shareable_generator=SimpleModelShareableGenerator(),
            ),
        )
        super().__init__(job)


def create_recipe(workflow, num_rounds, train_args):
    if workflow == "client-cyclic":
        return ClientControlledCyclicRecipe(num_rounds, train_args)
    if workflow == "swarm":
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
    return CyclicRecipe(
        name="cifar10_cyclic",
        model=Net(),
        min_clients=2,
        num_rounds=num_rounds,
        train_script="client.py",
        train_args=train_args,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", choices=("cyclic", "client-cyclic", "swarm"), default="cyclic")
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--local_epochs", type=int, default=2)
    parser.add_argument("--workspace", default="/tmp/nvflare/jobs")
    parser.add_argument("--gpu", default=None, help="Optional GPU assignment, e.g. 0")
    args = parser.parse_args()

    train_args = f"--batch_size {args.batch_size} --local_epochs {args.local_epochs}"
    recipe = create_recipe(args.workflow, args.num_rounds, train_args)
    run = recipe.execute(SimEnv(num_clients=2, workspace_root=args.workspace, gpu_config=args.gpu))
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
