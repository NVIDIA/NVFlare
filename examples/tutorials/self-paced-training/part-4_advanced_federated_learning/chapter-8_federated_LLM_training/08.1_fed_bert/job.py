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

import argparse

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv


def main():
    parser = argparse.ArgumentParser(description="Federated named entity recognition on the NCBI disease corpus")
    parser.add_argument("--model_name", type=str.lower, choices=("bert", "gpt"), default="bert")
    parser.add_argument("--num_rounds", type=int, default=5)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    if args.model_name == "bert":
        name, model_name, num_clients = "Bert", "bert-base-uncased", 4
    else:
        name, model_name, num_clients = "GPT", "gpt2", 2

    dataset_path = f"/tmp/nvflare/dataset/nlp_ner/{num_clients}_split"
    recipe = FedAvgRecipe(
        name=name,
        model={"class_path": f"model.{name}Model", "args": {"model_name": model_name, "num_labels": 3}},
        min_clients=num_clients,
        num_rounds=args.num_rounds,
        train_script="client.py",
        train_args=f"--dataset_path {dataset_path} --model_name {model_name}",
        key_metric="eval_f1",
    )
    recipe.add_server_file("model.py")
    env = SimEnv(num_clients=num_clients, gpu_config=args.gpu, workspace_root="/tmp/nvflare/workspace/works")
    run = recipe.execute(env)
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
