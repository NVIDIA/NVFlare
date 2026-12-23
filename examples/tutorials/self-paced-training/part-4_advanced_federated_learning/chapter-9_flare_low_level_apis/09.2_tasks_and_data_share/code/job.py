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

from recipe import CountRecipe, HelloRecipe

from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/tmp/nvflare/simulation")
    parser.add_argument("--threshold", type=int, default=100)
    parser.add_argument("--hello", action="store_true", help="Run the three introductory message exchanges")
    args = parser.parse_args()
    if args.hello:
        recipe = HelloRecipe()
    else:
        recipe = CountRecipe(threshold=args.threshold)
    env = SimEnv(num_clients=3, workspace_root=args.workspace, log_config="progress")
    run = recipe.execute(env)
    result = run.get_result()
    if not result:
        raise RuntimeError(f"Simulation returned no result (status {run.get_status()})")
    print("Results:", result)


if __name__ == "__main__":
    main()
