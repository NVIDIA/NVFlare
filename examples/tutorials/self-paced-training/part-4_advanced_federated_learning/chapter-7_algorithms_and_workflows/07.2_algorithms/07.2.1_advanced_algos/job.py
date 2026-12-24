# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Compare TensorFlow algorithms using the same CIFAR-10 partition at each site."""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

from src.cifar10_data_split import cifar10_split
from src.tf_net import ModerateTFNet

from nvflare.app_opt.tf.recipes import FedAvgRecipe, FedOptRecipe, ScaffoldRecipe
from nvflare.recipe import SimEnv, is_export_requested

RECIPES = {
    "fedavg": FedAvgRecipe,
    "fedopt": FedOptRecipe,
    "scaffold": ScaffoldRecipe,
    "fedprox": FedAvgRecipe,  # FedProx changes the client's loss.
    "centralized": FedAvgRecipe,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=RECIPES, default="fedavg")
    parser.add_argument("--fedprox_mu", type=float, default=0.01, help="FedProx penalty coefficient (default: 0.01)")
    parser.add_argument("--n_clients", type=int, default=8)
    parser.add_argument("--num_rounds", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--workspace", default="/tmp")
    parser.add_argument("--gpu", default=None)
    args = parser.parse_args()
    if args.algo == "fedprox" and (not math.isfinite(args.fedprox_mu) or args.fedprox_mu <= 0):
        parser.error("--fedprox_mu must be finite and positive for FedProx")

    workspace = Path(args.workspace).resolve()
    clients = 1 if args.algo == "centralized" else args.n_clients
    train_args = f"--batch_size {args.batch_size} --epochs {args.epochs}"
    if args.algo != "centralized":
        split_dir = workspace / "cifar10_splits" / f"clients{clients}_alpha{args.alpha}"
        if not is_export_requested():
            cifar10_split(num_sites=clients, alpha=args.alpha, split_dir=str(split_dir))
        train_args += f" --train_idx_root {split_dir}"
    if args.algo == "fedprox":
        train_args += f" --fedprox_mu {args.fedprox_mu}"

    recipe = RECIPES[args.algo](
        name=f"cifar10_tf_{args.algo}_alpha{args.alpha}",
        model=ModerateTFNet(input_shape=(None, 32, 32, 3)),
        min_clients=clients,
        num_rounds=args.num_rounds,
        train_script="client_scaffold.py" if args.algo == "scaffold" else "client.py",
        train_args=train_args,
    )
    env = SimEnv(num_clients=clients, workspace_root=str(workspace / "nvflare/jobs"), gpu_config=args.gpu)
    run = recipe.execute(env)
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
