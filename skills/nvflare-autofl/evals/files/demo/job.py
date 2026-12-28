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

from nvflare.app_common.np.recipes.fedavg import NumpyFedAvgRecipe
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="autofl-demo")
    parser.add_argument("--n_clients", type=int, default=2)
    parser.add_argument("--num_rounds", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.02)
    args = parser.parse_args()

    recipe = NumpyFedAvgRecipe(
        name=args.name,
        min_clients=args.n_clients,
        num_rounds=args.num_rounds,
        model=[0.0, 0.0],
        train_script="client.py",
        train_args=f"--lr {args.lr}",
        key_metric="accuracy",
    )
    run = recipe.execute(SimEnv(num_clients=args.n_clients))
    print("Result can be found in :", run.get_result())


if __name__ == "__main__":
    main()
