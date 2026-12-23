# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
from pathlib import Path

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv, set_per_site_config


def main():
    parser = argparse.ArgumentParser(description="Federated GPT-Neo fine-tuning")
    parser.add_argument("--client_ids", nargs="+", default=["dolly", "oasst1"])
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--workspace_dir", default="/tmp/nvflare/workspace/llm/all_fl_peft")
    parser.add_argument("--model_name_or_path", default="EleutherAI/gpt-neo-1.3B")
    parser.add_argument("--data_path", type=Path, default=Path("/tmp/nvflare/dataset/llm"))
    parser.add_argument("--train_mode", type=str.upper, choices=["PEFT"], default="PEFT")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    recipe = FedAvgRecipe(
        name="llm_hf_peft",
        model={"class_path": "model.CausalLMPEFTModel", "args": {"model_name_or_path": args.model_name_or_path}},
        min_clients=len(args.client_ids),
        num_rounds=args.num_rounds,
        train_script="client.py",
        launch_external_process=True,
        key_metric="eval_loss",
        key_metric_mode="min",
    )
    # Keep each client's training data and Trainer checkpoints separate.
    sites = {}
    for client_id in args.client_ids:
        data = args.data_path.resolve() / client_id
        sites[f"site-{client_id}"] = {
            "train_args": (
                f"--model_name_or_path {args.model_name_or_path} --train_mode {args.train_mode} "
                f"--data_path_train {data / 'training.jsonl'} --data_path_valid {data / 'validation.jsonl'} "
                f"--output_path {args.train_mode.lower()}"
            )
        }
    set_per_site_config(recipe, sites)
    recipe.add_server_file("model.py")

    env = SimEnv(
        clients=list(sites),
        num_threads=args.threads,
        gpu_config=args.gpu,
        workspace_root=args.workspace_dir,
    )
    run = recipe.execute(env)
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
