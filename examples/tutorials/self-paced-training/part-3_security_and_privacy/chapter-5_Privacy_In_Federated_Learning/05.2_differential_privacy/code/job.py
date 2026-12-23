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
import os

from model import Classifier

from nvflare.apis.dxo import DataKind
from nvflare.app_common.filters import SVTPrivacy
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.client.config import TransferType
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "svt", "opacus"], default="baseline")
    mode = parser.parse_args().mode
    recipe = FedAvgRecipe(
        name=f"privacy-{mode}",
        model=Classifier(),
        min_clients=2,
        num_rounds=2,
        train_script="client.py",
        train_args="--private" if mode == "opacus" else "",
        params_transfer_type=TransferType.DIFF,
        aggregator_data_kind=DataKind.WEIGHT_DIFF,
    )
    if mode == "svt":
        recipe.add_client_output_filter(
            SVTPrivacy(fraction=0.2, epsilon=1.0, epsilon_release=1.0, replace=False), tasks=["train"]
        )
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
