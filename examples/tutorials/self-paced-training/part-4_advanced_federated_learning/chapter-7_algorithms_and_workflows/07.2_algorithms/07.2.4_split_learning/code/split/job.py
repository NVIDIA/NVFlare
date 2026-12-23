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

from client import SplitClient
from server import SplitServer

from nvflare.apis.job_def import RunStatus
from nvflare.collab import CollabRecipe
from nvflare.recipe import SimEnv


def create_recipe():
    recipe = CollabRecipe(job_name="split-model", server=SplitServer(), client=SplitClient(), min_clients=2)
    recipe.set_per_site_config({"site-1": {"role": "features"}, "site-2": {"role": "labels"}})
    recipe.add_client_file("model.py")
    recipe.add_client_file("prepare_data.py")
    return recipe


def main():
    parser = argparse.ArgumentParser(epilog="Recipe options: --export --export-dir PATH")
    parser.add_argument("--workspace-root", default="/tmp/nvflare/simulation")
    args = parser.parse_args()
    recipe = create_recipe()
    env = SimEnv(clients=recipe.configured_sites(), log_config="progress", workspace_root=args.workspace_root)
    run = recipe.execute(env)
    result = run.get_result(timeout=300)
    status = run.get_status()
    if result is None or status != RunStatus.FINISHED_COMPLETED.value:
        raise RuntimeError(f"Job {run.get_job_id()} failed ({status}). Results: {result}")
    print("Results:", result)


if __name__ == "__main__":
    main()
