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

"""Reproducible NumPy FedBuff simulation: a plain FedBuffRecipe replayed with FedBuffSimEnv."""

import argparse
import sys
from pathlib import Path

# `python job.py` puts only this folder on sys.path. Import the example as a package so its
# components keep package-qualified names in the job config, which a working folder with its
# own job.py or model.py cannot shadow.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from numpy_async_reproducible.components import FinalWeightsObserver, NumpyModelLoader, SeededNumpyClient  # noqa: E402
from numpy_async_reproducible.model import NumpyModelOps  # noqa: E402
from numpy_async_reproducible.seed_policy import SeedPolicy  # noqa: E402

from nvflare.collab import FedBuffRecipe, FedBuffSimEnv  # noqa: E402


def make_recipe(run_seed=10):
    recipe = FedBuffRecipe(
        name="collab_numpy_async_reproducible",
        client=SeededNumpyClient(),
        model_loader=NumpyModelLoader(),
        observer=FinalWeightsObserver(),
        model_ops=NumpyModelOps(),
        num_rounds=4,
        concurrency=2,
        buffer_size=1,
        min_open_slots=1,
        call_timeout=30,
    )
    recipe.set_client_prop("run_seed", run_seed)
    return recipe


def make_plan(run_seed=10, mode="fixed"):
    logical = ["alice", "bob", "bob", "alice"]
    policy = SeedPolicy(run_seed)
    execution = {
        "logical_sequence": logical,
        "train_seeds": [
            policy.seed("train", assignment_id=identity, logical_name=name) for identity, name in enumerate(logical)
        ],
    }
    if mode == "fixed":
        # After accepting bob's first assignment, bob is eligible again.
        execution["arrival_sequence"] = [1, 0, 2, 3]
    elif mode == "timed":
        constant = {"distribution": "constant", "value": 1}
        profile = {phase: constant for phase in ("download", "train", "upload")}
        execution["timing"] = {
            "starts": [0, 0, 4, 4],
            "seed": policy.seed("delays"),
            "profiles": {name: profile for name in sorted(set(logical))},
            "horizon": 8,
        }
    else:
        raise ValueError(f"unknown plan mode: {mode}")
    return {"format_version": 1, "async_execution": execution}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-clients", type=int, default=2)
    parser.add_argument("--run-seed", type=int, default=10)
    parser.add_argument("--plan-mode", choices=("fixed", "timed"), default="fixed")
    parser.add_argument("--workspace-root", default="/tmp/nvflare/collab")
    args = parser.parse_args()
    env = FedBuffSimEnv(
        num_clients=args.num_clients,
        workspace_root=args.workspace_root,
        simulation_plan=make_plan(args.run_seed, args.plan_mode),
    )
    run = make_recipe(args.run_seed).execute(env)
    print("Job status:", run.get_status())
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
