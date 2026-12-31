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

from model import LitNet

from nvflare.app_opt.pt.recipes import FedAvgRecipe
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "train"], default="quick")
    parser.add_argument("--num_clients", type=int, default=2)
    parser.add_argument("--num_rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None, help="Examples per site before splitting; 0 uses all")
    parser.add_argument("--workspace_dir", default="/tmp/nvflare/chapter2/lightning")
    args = parser.parse_args()
    num_rounds = args.num_rounds if args.num_rounds is not None else (2 if args.mode == "quick" else 10)
    local_epochs = args.local_epochs if args.local_epochs is not None else (1 if args.mode == "quick" else 3)
    max_samples = args.max_samples if args.max_samples is not None else (1000 if args.mode == "quick" else 0)
    if args.num_clients <= 0 or num_rounds <= 0 or local_epochs <= 0 or max_samples < 0 or 0 < max_samples < 5:
        parser.error("Use positive client/round/epoch counts and max_samples of at least 5, or 0 for all examples")
    label = "Quick communication check" if args.mode == "quick" else "Longer training experiment"
    print(f"{label}: {num_rounds} rounds, {local_epochs} local epochs, samples per site: {max_samples or 'all'}")
    recipe = FedAvgRecipe(
        name="lightning_fedavg",
        min_clients=args.num_clients,
        num_rounds=num_rounds,
        model=LitNet(),
        train_script="client.py",
        train_args=f"--num_clients {args.num_clients} --local_epochs {local_epochs} --max_samples {max_samples}",
        key_metric="val_acc",
    )
    run = recipe.execute(SimEnv(num_clients=args.num_clients, workspace_root=args.workspace_dir, log_config="progress"))
    print("Results at:", run.get_result())


if __name__ == "__main__":
    main()
