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

import os

from nvflare.app_common.filters import ExcludeVars
from nvflare.app_common.np.recipes.fedavg import NumpyFedAvgRecipe
from nvflare.recipe import SimEnv


def main():
    recipe = NumpyFedAvgRecipe(
        name="privacy-filter", model=[[0.0, 0.0]], min_clients=2, num_rounds=1, train_script="client.py"
    )
    recipe.add_client_output_filter(ExcludeVars(exclude_vars=["local_only"]), tasks=["train"])
    run = recipe.execute(
        SimEnv(
            num_clients=2,
            log_config="progress",
            workspace_root=os.environ.get("NVFLARE_SIMULATOR_WORKSPACE_ROOT", "/tmp/nvflare/simulation"),
        )
    )
    result = run.get_result()
    if not result:
        raise RuntimeError(f"Simulation returned no result (status {run.get_status()})")
    print("Results:", result)


if __name__ == "__main__":
    main()
