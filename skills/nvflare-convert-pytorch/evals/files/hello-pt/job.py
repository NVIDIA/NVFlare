# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse

from model import SimpleNetwork

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-rounds", type=int, default=3)
    args = parser.parse_args()
    recipe = FedAvgRecipe(
        name="tabular-training",
        min_clients=2,
        num_rounds=args.num_rounds,
        model=SimpleNetwork(),
        train_script="client.py",
        train_args=["--batch-size", str(args.batch_size)],
        key_metric="",
    )
    recipe.add_server_file("model.py")
    recipe.execute(SimEnv(num_clients=2))


if __name__ == "__main__":
    main()
