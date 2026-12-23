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

from nvflare.apis.job_def import JobMetaKey
from nvflare.app_common.np.recipes.fedavg import NumpyFedAvgRecipe
from nvflare.recipe import SimEnv, set_recipe_meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=["public", "test", "private", "foo"])
    args = parser.parse_args()
    recipe = NumpyFedAvgRecipe(
        name=f"policy-{args.scope or 'default'}",
        model=[[1.0, 2.0]],
        min_clients=1,
        num_rounds=1,
        train_script="client.py",
    )
    if args.scope:
        set_recipe_meta(recipe, JobMetaKey.SCOPE, args.scope)
    run = recipe.execute(SimEnv(clients=["site_a", "site_b"], log_config="progress"))
    result = run.get_result()
    if not result:
        raise RuntimeError(f"Simulation returned no result (status {run.get_status()})")
    print("Simulation results:", result)


if __name__ == "__main__":
    main()
