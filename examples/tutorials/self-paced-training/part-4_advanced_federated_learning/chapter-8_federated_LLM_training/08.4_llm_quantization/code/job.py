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

import torch
from model import Translator

from nvflare.apis.job_def import RunStatus
from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer
from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.client.config import ExchangeFormat
from nvflare.recipe import SimEnv, add_final_global_evaluation


def create_recipe(quantize=True):
    torch.set_num_threads(1)
    recipe = FedAvgRecipe(
        name="quant",
        model=Translator(),
        min_clients=2,
        num_rounds=3,
        train_script="client.py",
        server_expected_format=ExchangeFormat.PYTORCH,
        key_metric="loss",
        key_metric_mode="min",
    )
    if quantize:
        recipe.add_server_output_filter(ModelQuantizer(quantization_type="float16"), tasks=["train"])
        recipe.add_client_input_filter(ModelDequantizer(), tasks=["train"])
        recipe.add_client_output_filter(ModelQuantizer(quantization_type="float16"), tasks=["train"])
        recipe.add_server_input_filter(ModelDequantizer(), tasks=["train"])
    add_final_global_evaluation(recipe)
    return recipe


def main():
    parser = argparse.ArgumentParser(epilog="Recipe options: --export --export-dir PATH")
    parser.add_argument("--workspace-root", default="/tmp/nvflare/simulation")
    parser.add_argument("--full-precision", action="store_true")
    args = parser.parse_args()
    recipe = create_recipe(not args.full_precision)
    env = SimEnv(num_clients=2, log_config="progress", workspace_root=args.workspace_root)
    run = recipe.execute(env)
    result = run.get_result(timeout=300)
    status = run.get_status()
    if result is None or status != RunStatus.FINISHED_COMPLETED.value:
        raise RuntimeError(f"Job {run.get_job_id()} failed ({status}). Results: {result}")
    print("Results:", result)


if __name__ == "__main__":
    main()
