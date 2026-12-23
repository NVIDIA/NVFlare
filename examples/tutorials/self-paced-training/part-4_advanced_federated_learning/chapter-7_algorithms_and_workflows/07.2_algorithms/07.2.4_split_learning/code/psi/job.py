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

from client import LocalIDs

from nvflare.apis.job_def import RunStatus
from nvflare.app_common.psi.recipes.dh_psi import DhPSIRecipe
from nvflare.recipe import SimEnv


def create_recipe():
    return DhPSIRecipe(name="match-ids", min_clients=2, local_psi=LocalIDs(), output_path="psi/intersection.txt")


def main():
    parser = argparse.ArgumentParser(epilog="Recipe options: --export --export-dir PATH")
    parser.add_argument("--workspace-root", default="/tmp/nvflare/simulation")
    args = parser.parse_args()
    recipe = create_recipe()
    env = SimEnv(num_clients=2, log_config="progress", workspace_root=args.workspace_root)
    run = recipe.execute(env)
    result = run.get_result(timeout=300)
    status = run.get_status()
    if result is None or status != RunStatus.FINISHED_COMPLETED.value:
        raise RuntimeError(f"Job {run.get_job_id()} failed ({status}). Results: {result}")
    print("Results:", result)


if __name__ == "__main__":
    main()
