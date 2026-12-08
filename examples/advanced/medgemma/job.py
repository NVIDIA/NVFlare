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
NVFlare job recipe for federated MedGemma LoRA fine-tuning with optional HLoRA aggregation.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex

from custom_aggregators import HLoRAMaxRankAggregator, NaiveMaxRankAggregator
from data_utils import DEFAULT_MODEL_NAME_OR_PATH
from lora_utils import normalize_modules_to_save

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv, add_experiment_tracking, set_per_site_config


def define_parser(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Federated MedGemma QLoRA fine-tuning with FedAvg.")
    parser.add_argument("--n_clients", type=int, default=3, help="Number of federated clients (default: 3).")
    parser.add_argument("--num_rounds", type=int, default=3, help="Federated rounds (default: 3).")
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help='GPU IDs per client, e.g. "[0],[1],[2]". When omitted, one GPU is assigned per client automatically.',
    )
    parser.add_argument("--data_dir", type=str, default="./data", help="Root directory containing site-1, site-2, ...")
    parser.add_argument(
        "--image_root",
        type=str,
        default="./NCT-CRC-HE-100K",
        help="Dataset root used to resolve image paths (default: ./NCT-CRC-HE-100K).",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=DEFAULT_MODEL_NAME_OR_PATH,
        help="MedGemma Hugging Face model ID or local path.",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Optional max steps per client round. If omitted, each round trains one local epoch.",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=1,
        help="Local epochs per client round when --max_steps is not set (default: 1).",
    )
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="Peak learning rate (default: 2e-4).")
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=4,
        help="Training batch size per device (default: 4).",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=4,
        help="Evaluation batch size per device (default: 4).",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4).",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable optional Weights & Biases tracking.",
    )
    parser.add_argument(
        "--lora_aggregation",
        type=str,
        choices=("naive", "hlora"),
        default="naive",
        help=(
            "LoRA aggregation strategy: 'naive' separately averages LoRA A/B factors in a fixed global rank bank, "
            "while 'hlora' reconstructs B@A updates on the server before projecting back to that rank bank."
        ),
    )
    parser.add_argument(
        "--global_lora_rank",
        type=int,
        default=16,
        help="Server-side LoRA bank rank for all layers (default: 16).",
    )
    parser.add_argument(
        "--site_lora_ranks",
        type=str,
        default=None,
        help=(
            "Optional comma-separated local LoRA ranks per site in client order, e.g. '4,8,16'. "
            "If omitted, distinct ranks are assigned automatically up to --global_lora_rank."
        ),
    )
    parser.add_argument(
        "--modules_to_save",
        nargs="*",
        default=None,
        help=(
            "Optional base modules to train and exchange in full alongside LoRA adapters "
            "(e.g. --modules_to_save lm_head embed_tokens). Defaults to LoRA-only (empty) to avoid "
            "exchanging dense embedding/head weights every round. Note: lm_head requires embed_tokens "
            "because MedGemma ties their weights (passing lm_head alone fails in PEFT get_peft_model)."
        ),
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default="/tmp/nvflare/simulation",
        help="Simulation workspace root (default: /tmp/nvflare/simulation).",
    )
    return parser.parse_args(argv)


def _parse_gpu_string(gpu_str: str) -> list[str]:
    if not gpu_str or not gpu_str.strip():
        return []
    return re.findall(r"\[[^\]]*\]", gpu_str.strip())


def _configure_timeouts(recipe, client_names, task_timeout: int = 1200, tensor_timeout: int = 600):
    """Add client and server timeouts for large model / tensor streaming.

    Ensures tensor_min_download_timeout >= tensor_streaming_per_request_timeout
    so transactions are not killed mid-download.
    """
    recipe.add_client_config(
        {
            "get_task_timeout": task_timeout,
            "submit_task_result_timeout": task_timeout,
            "tensor_min_download_timeout": tensor_timeout,
        },
        clients=client_names,
    )
    recipe.add_server_config(
        {
            "streaming_per_request_timeout": tensor_timeout,
            "tensor_min_download_timeout": tensor_timeout,
        }
    )


def _build_default_site_lora_ranks(n_clients: int, global_lora_rank: int) -> list[int]:
    if global_lora_rank <= 0:
        raise ValueError(f"--global_lora_rank must be positive, got {global_lora_rank}.")
    if n_clients > global_lora_rank:
        raise ValueError(
            f"Cannot auto-assign distinct client LoRA ranks for --n_clients={n_clients} "
            f"when --global_lora_rank={global_lora_rank}. Specify --site_lora_ranks explicitly "
            "or increase --global_lora_rank."
        )

    ranks = []
    max_exponent = n_clients - 1
    for exponent in range(max_exponent, -1, -1):
        rank = max(1, round(global_lora_rank / (2**exponent)))
        ranks.append(rank)

    for idx in range(1, len(ranks)):
        ranks[idx] = max(ranks[idx], ranks[idx - 1] + 1)

    if ranks[-1] > global_lora_rank:
        start_rank = global_lora_rank - n_clients + 1
        if start_rank <= 0:
            raise ValueError(
                f"Cannot auto-assign distinct client LoRA ranks for --n_clients={n_clients} "
                f"when --global_lora_rank={global_lora_rank}. Specify --site_lora_ranks explicitly."
            )
        ranks = list(range(start_rank, global_lora_rank + 1))

    return ranks


def _parse_site_lora_ranks(site_lora_ranks: str | None, n_clients: int, global_lora_rank: int) -> list[int]:
    if site_lora_ranks is None:
        return _build_default_site_lora_ranks(n_clients, global_lora_rank)

    ranks = [int(part.strip()) for part in site_lora_ranks.split(",") if part.strip()]
    if not ranks:
        raise ValueError("--site_lora_ranks must contain at least one positive integer.")
    if len(ranks) != n_clients:
        raise ValueError(
            f"--site_lora_ranks has {len(ranks)} value(s) but --n_clients={n_clients}. "
            "Expected one rank per client, e.g. '4,8,16'."
        )
    for rank in ranks:
        if rank <= 0:
            raise ValueError(f"Local LoRA ranks must be positive, got {rank}.")
        if rank > global_lora_rank:
            raise ValueError(
                f"Local LoRA rank {rank} exceeds --global_lora_rank {global_lora_rank}. "
                "The server rank bank must be at least as large as every client rank."
            )
    return ranks


def _build_train_args(
    args,
    site_data_path: str,
    image_root: str,
    report_to: str,
    local_lora_rank: int,
    modules_to_save: list[str] | None = None,
) -> str:
    train_args = [
        "--data_path",
        site_data_path,
        "--image_root",
        image_root,
        "--model_name_or_path",
        args.model_name_or_path,
        "--lora_rank",
        str(local_lora_rank),
    ]
    if modules_to_save:
        train_args.extend(["--modules_to_save", *modules_to_save])
    if args.max_steps is not None:
        train_args.extend(["--max_steps", str(args.max_steps)])
    else:
        train_args.extend(["--num_train_epochs", str(args.num_train_epochs)])
    train_args.extend(
        [
            "--learning_rate",
            str(args.learning_rate),
            "--per_device_train_batch_size",
            str(args.per_device_train_batch_size),
            "--per_device_eval_batch_size",
            str(args.per_device_eval_batch_size),
            "--gradient_accumulation_steps",
            str(args.gradient_accumulation_steps),
            "--report_to",
            report_to,
        ]
    )
    return shlex.join(train_args)


def main():
    args = define_parser()
    n_clients = args.n_clients
    client_names = [f"site-{idx}" for idx in range(1, n_clients + 1)]
    data_dir = os.path.abspath(args.data_dir)
    image_root = os.path.abspath(args.image_root)
    site_lora_ranks = _parse_site_lora_ranks(args.site_lora_ranks, n_clients, args.global_lora_rank)
    modules_to_save = normalize_modules_to_save(args.modules_to_save)
    job_name = "medgemma" if args.lora_aggregation == "naive" else "medgemma-hlora"
    rank_summary = ", ".join(f"{site_name}={rank}" for site_name, rank in zip(client_names, site_lora_ranks))
    print(f"Client LoRA ranks: {rank_summary}")
    print(f"Modules to save: {', '.join(modules_to_save) if modules_to_save else 'none (LoRA-only)'}")

    per_site_config = {}
    report_to = "wandb" if args.wandb else "none"
    for site_name, local_lora_rank in zip(client_names, site_lora_ranks):
        site_data_path = os.path.join(data_dir, site_name)
        train_args = _build_train_args(
            args,
            site_data_path=site_data_path,
            image_root=image_root,
            report_to=report_to,
            local_lora_rank=local_lora_rank,
            modules_to_save=modules_to_save,
        )
        per_site_config[site_name] = {"train_args": train_args}

    model_args = {"model_name_or_path": args.model_name_or_path, "lora_rank": args.global_lora_rank}
    if modules_to_save:
        model_args["modules_to_save"] = modules_to_save
    model = {
        "class_path": "model.MedGemmaLoRAModel",
        "args": model_args,
    }

    recipe = FedAvgRecipe(
        name=job_name,
        min_clients=n_clients,
        num_rounds=args.num_rounds,
        model=model,
        train_script="client.py",
        aggregator=(
            HLoRAMaxRankAggregator(global_lora_rank=args.global_lora_rank)
            if args.lora_aggregation == "hlora"
            else NaiveMaxRankAggregator(global_lora_rank=args.global_lora_rank)
        ),
        launch_external_process=True,
        server_expected_format="pytorch",
        key_metric="",
    )
    set_per_site_config(recipe, per_site_config)
    _configure_timeouts(recipe, client_names)

    if args.wandb:
        add_experiment_tracking(
            recipe,
            tracking_type="wandb",
            tracking_config={
                "wandb_args": {
                    "name": f"{job_name}-fedavg",
                    "project": "nvflare",
                    "group": "nvidia",
                    "job_type": "training",
                },
                "mode": "online",
            },
        )

    if args.gpu is not None:
        gpu_groups = _parse_gpu_string(args.gpu)
        if len(gpu_groups) != n_clients:
            raise ValueError(
                f"--gpu has {len(gpu_groups)} group(s) but --n_clients={n_clients}. "
                f'Expected one group per client, e.g. "[0],[1],[2]".'
            )
        gpu_config = args.gpu
    else:
        gpu_config = ",".join(f"[{idx}]" for idx in range(n_clients))

    env = SimEnv(
        clients=client_names,
        num_threads=n_clients,
        gpu_config=gpu_config,
        workspace_root=os.path.abspath(args.workspace),
    )
    run = recipe.execute(env)
    print()
    print("Job Status is:", run.get_status())
    print("Result can be found in:", run.get_result())
    print()


if __name__ == "__main__":
    main()
