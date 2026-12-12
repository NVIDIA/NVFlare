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

"""
FedAvgRecipe-based job for federated BLIP-VQA fine-tuning.

Run with the NVFlare simulator (single machine):
    python job.py
"""

import argparse

from src.shared_a_lora_aggregator import SharedALoRAFedAvgAggregator

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv, set_per_site_config


def _parse_args():
    p = argparse.ArgumentParser(description="Run a FedUMM simulation")
    # --- FL ---
    p.add_argument("--num_clients", type=int, default=2)
    p.add_argument("--num_rounds", type=int, default=3)
    p.add_argument("--local_epochs", type=int, default=1)
    # --- training ---
    p.add_argument("--model_name_or_path", type=str, default="", help="HF model id (uses backend default if empty).")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--max_train_samples", type=int, default=-1)
    p.add_argument("--max_eval_samples", type=int, default=-1)
    p.add_argument("--data_path", type=str, default="")
    p.add_argument(
        "--dirichlet_alpha",
        type=float,
        default=0.0,
        help="Dirichlet concentration for non-IID data partition. 0 = IID, 0.1/0.5/1.0 = non-IID levels from paper.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=str, default="0", help="GPU IDs for simulator clients, comma-separated.")
    p.add_argument(
        "--workspace",
        type=str,
        default="/tmp/nvflare/workspaces/fedumm",
        help="SimEnv workspace root. The recipe name (K{n}_alpha{a}) is used as the job subfolder.",
    )
    # --- Shared-LoRA-A aggregation (opt-in; default preserves upstream FedAvg behavior) ---
    p.add_argument(
        "--shared_lora_a",
        action="store_true",
        help="Enable exact Shared-LoRA-A aggregation (50%% LoRA comm reduction + alignment-aware scaling).",
    )
    p.add_argument(
        "--shared_lora_a_init",
        type=str,
        default="ortho_random",
        choices=["ortho_random", "pretrained_svd", "kaiming"],
        help="Deterministic initialization mode for shared frozen lora_A.",
    )
    p.add_argument("--shared_lora_a_scale", type=float, default=1.0, help="Row-norm scale for shared lora_A basis.")
    p.add_argument(
        "--scale_mode",
        type=str,
        default="sqrt_k",
        choices=["none", "sqrt_k", "fixed"],
        help="Non-IID alignment-aware delta scaling mode for SharedALoRAFedAvgAggregator.",
    )
    p.add_argument("--scale_power", type=float, default=0.75, help="Exponent on alignment ratio in sqrt_k scaling.")
    p.add_argument("--scale_cap", type=float, default=2.5, help="Upper cap on per-tensor alignment scale factor.")
    p.add_argument("--outer_lr", type=float, default=1.15, help="Server-side outer learning rate.")
    p.add_argument(
        "--outer_lr_schedule",
        type=str,
        default="cosine",
        choices=["constant", "cosine"],
        help="Server-side outer learning rate schedule.",
    )
    p.add_argument("--outer_lr_min", type=float, default=0.45, help="Minimum outer LR for cosine schedule.")
    p.add_argument("--outer_momentum", type=float, default=0.6, help="Server-side Polyak outer momentum.")
    p.add_argument("--use_swa", action="store_true", help="Emit merge-endpoint SWA weights on the final round.")
    p.add_argument("--swa_start_round", type=int, default=7, help="First round included in merge-endpoint SWA.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    client_names = [f"site-{i + 1}" for i in range(args.num_clients)]

    # Build script args (same for all clients; site-specific sharding is handled
    # inside client.py via flare.get_site_name())
    script_args = (
        f"--num_clients {args.num_clients}"
        f" --local_epochs {args.local_epochs}"
        f" --batch_size {args.batch_size}"
        f" --grad_accum {args.grad_accum}"
        f" --lr {args.lr}"
        f" --lora_r {args.lora_r}"
        f" --lora_alpha {args.lora_alpha}"
        f" --lora_dropout {args.lora_dropout}"
        f" --max_train_samples {args.max_train_samples}"
        f" --max_eval_samples {args.max_eval_samples}"
        f" --dirichlet_alpha {args.dirichlet_alpha}"
        f" --seed {args.seed}"
    )
    if args.model_name_or_path:
        script_args += f" --model_name_or_path {args.model_name_or_path}"
    if args.data_path:
        script_args += f" --data_path {args.data_path}"
    if args.shared_lora_a:
        script_args += (
            f" --shared_lora_a"
            f" --shared_lora_a_init {args.shared_lora_a_init}"
            f" --shared_lora_a_scale {args.shared_lora_a_scale}"
        )

    per_site_config = {site: {"train_args": script_args} for site in client_names}

    model_args = {
        "model_name_or_path": args.model_name_or_path,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
    }
    if args.shared_lora_a:
        model_args["lora_only"] = True
        model_args["include_lora_a"] = False

    model = {
        "class_path": "src.blip_backend.BLIPLoRAModel",
        "args": model_args,
    }

    recipe_kwargs = {}
    if args.shared_lora_a:
        recipe_kwargs["aggregator"] = SharedALoRAFedAvgAggregator(
            shared_lora_a=True,
            scale_mode=args.scale_mode,
            scale_power=args.scale_power,
            scale_cap=args.scale_cap,
            outer_lr=args.outer_lr,
            outer_lr_schedule=args.outer_lr_schedule,
            outer_lr_min=args.outer_lr_min,
            outer_momentum=args.outer_momentum,
            use_swa=args.use_swa,
            swa_start_round=args.swa_start_round,
            total_rounds=args.num_rounds,
        )

    recipe = FedAvgRecipe(
        name=f"K{args.num_clients}_alpha{args.dirichlet_alpha}",
        model=model,
        min_clients=args.num_clients,
        num_rounds=args.num_rounds,
        train_script="client.py",
        launch_external_process=False,
        key_metric="val_accuracy",
        **recipe_kwargs,
    )
    set_per_site_config(recipe, per_site_config)

    env = SimEnv(
        clients=client_names,
        num_threads=args.num_clients,
        gpu_config=args.gpu,
        workspace_root=args.workspace,
    )
    run = recipe.execute(env)
    print()
    print("Job status:", run.get_status())
    print("Results in:", run.get_result())


if __name__ == "__main__":
    main()
