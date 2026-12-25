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

"""Find the shared CIFAR-10 training indices at two sites."""

import argparse

from src.psi.cifar10_local_psi import Cifar10LocalPSI

from nvflare.app_common.psi.recipes.dh_psi import DhPSIRecipe
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split_dir", default="/tmp/nvflare/data/cifar10_vert_splits")
    parser.add_argument("--workspace", default="/tmp/nvflare")
    args = parser.parse_args()

    recipe = DhPSIRecipe(
        name="cifar10_psi",
        min_clients=2,
        local_psi=Cifar10LocalPSI(split_dir=args.split_dir),
        output_path="psi/intersection.txt",
    )
    run = recipe.execute(SimEnv(num_clients=2, workspace_root=args.workspace))
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
