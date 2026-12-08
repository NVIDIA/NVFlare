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
Client script for federated MedGemma fine-tuning with TRL SFTTrainer and LoRA-only exchange.

Adapted from the Google Health MedGemma Hugging Face fine-tuning notebook:
https://github.com/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import sys
import time

from data_utils import DEFAULT_MODEL_NAME_OR_PATH, format_training_example, resolve_image_path
from datasets import Image, load_dataset
from lora_utils import build_uniform_lora_rank_map, normalize_modules_to_save, truncate_global_bank_for_site
from model import MEDGEMMA_IMAGE_TOKEN_ID, apply_adapter_state, create_peft_medgemma_model, get_adapter_state_dict
from transformers import AutoProcessor
from trl import SFTConfig, SFTTrainer
from utils import (
    abs_path,
    free_memory,
    get_cuda_memory_usage_mb,
    get_peak_cuda_memory_usage_mb,
    params_size_mb,
    require_supported_gpu,
    reset_peak_cuda_memory_stats,
    sync_cuda,
)

import nvflare.client as flare
from nvflare.apis.fl_constant import FLMetaKey


def _load_site_split(json_path: str, image_root: str):
    dataset = load_dataset("json", data_files=json_path, split="train")
    dataset = dataset.map(lambda example: {"image": resolve_image_path(example["image"], image_root)})
    dataset = dataset.cast_column("image", Image())
    return dataset.map(format_training_example)


def _build_collate_fn(processor):
    tokenizer = processor.tokenizer
    pad_token_id = tokenizer.pad_token_id
    boi_token = tokenizer.special_tokens_map.get("boi_token")
    boi_token_id = tokenizer.convert_tokens_to_ids(boi_token) if boi_token else None

    def collate_fn(examples):
        texts = []
        images = []
        for example in examples:
            images.append([example["image"].convert("RGB")])
            texts.append(
                processor.apply_chat_template(example["messages"], add_generation_prompt=False, tokenize=False).strip()
            )

        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100
        if boi_token_id is not None:
            labels[labels == boi_token_id] = -100
        labels[labels == MEDGEMMA_IMAGE_TOKEN_ID] = -100
        batch["labels"] = labels
        return batch

    return collate_fn


def _build_training_args(args, output_dir: str, do_eval: bool) -> SFTConfig:
    training_args = dict(
        output_dir=output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        logging_steps=args.logging_steps,
        save_strategy="no",
        learning_rate=args.learning_rate,
        bf16=True,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="linear",
        report_to=args.report_to,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        label_names=["labels"],
    )
    if args.max_steps is not None:
        training_args["max_steps"] = args.max_steps
    if do_eval:
        training_args["eval_strategy"] = "steps"
        training_args["eval_steps"] = args.eval_steps
    else:
        training_args["eval_strategy"] = "no"
    return SFTConfig(**training_args)


def define_parser(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Federated MedGemma client with QLoRA-based local training.")
    parser.add_argument(
        "--data_path", type=str, default="./data/site-1", help="Site data directory containing train.json."
    )
    parser.add_argument(
        "--image_root",
        type=str,
        default="./NCT-CRC-HE-100K",
        help="Root directory used to resolve image paths stored in train.json and validation.json.",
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
        help="Optional max steps per round. If omitted, one local epoch is used.",
    )
    parser.add_argument(
        "--num_train_epochs", type=int, default=1, help="Local epochs per round when max_steps is not set."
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
    parser.add_argument("--logging_steps", type=int, default=25, help="Logging interval for trainer.train().")
    parser.add_argument("--eval_steps", type=int, default=50, help="Evaluation interval when validation data exists.")
    parser.add_argument(
        "--eval_subset_size",
        type=int,
        default=200,
        help="Maximum number of validation samples evaluated per round (default: 200). Use 0 for full validation.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help='Trainer reporting backend, e.g. "none", "tensorboard", or "wandb".',
    )
    parser.add_argument(
        "--work_dir",
        type=str,
        default=None,
        help="Working directory for round-specific trainer outputs (default: ./medgemma_checkpoints under the client workspace).",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=16,
        help="Local site LoRA rank. Incoming global banks are truncated to this rank before loading.",
    )
    parser.add_argument(
        "--modules_to_save",
        nargs="*",
        default=None,
        help=(
            "Optional base modules to train and exchange in full alongside LoRA adapters "
            "(e.g. --modules_to_save lm_head embed_tokens). Defaults to LoRA-only (empty). "
            "Note: lm_head requires embed_tokens because MedGemma ties their weights "
            "(passing lm_head alone fails in PEFT get_peft_model)."
        ),
    )
    return parser.parse_args(argv)


def main():
    args = define_parser()
    modules_to_save = normalize_modules_to_save(args.modules_to_save)

    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(0))

    example_dir = os.path.dirname(os.path.abspath(__file__))
    if example_dir not in sys.path:
        sys.path.insert(0, example_dir)

    data_path = abs_path(args.data_path)
    image_root = abs_path(args.image_root)
    train_json = os.path.join(data_path, "train.json")
    validation_json = os.path.join(data_path, "validation.json")
    if not os.path.isfile(train_json):
        raise FileNotFoundError(f"Expected train.json at {train_json}. Run prepare_data.py first.")

    require_supported_gpu()
    flare.init()
    client_name = flare.system_info().get("site_name", "unknown")

    processor = AutoProcessor.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=False)
    processor.tokenizer.padding_side = "right"
    collate_fn = _build_collate_fn(processor)

    train_dataset = _load_site_split(train_json, image_root)
    if len(train_dataset) == 0:
        raise ValueError(
            f"No training samples found in {train_json}. Re-run prepare_data.py with a non-empty site split."
        )
    eval_dataset = _load_site_split(validation_json, image_root) if os.path.isfile(validation_json) else None

    print(
        f"site={client_name}, train_samples={len(train_dataset)}, validation_samples={len(eval_dataset or [])}, "
        f"local_lora_rank={args.lora_rank}, modules_to_save={modules_to_save or []}"
    )
    model = create_peft_medgemma_model(
        model_name_or_path=args.model_name_or_path,
        quantized=True,
        device_map={"": 0},
        lora_rank=args.lora_rank,
        modules_to_save=modules_to_save,
    )
    print(f"site={client_name}")
    model.print_trainable_parameters()

    if args.work_dir is None:
        work_dir = os.path.join(os.getcwd(), "medgemma_checkpoints")
    else:
        work_dir = abs_path(args.work_dir)
    os.makedirs(work_dir, exist_ok=True)

    while flare.is_running():
        input_model = flare.receive()
        if input_model is None:
            break

        current_round = input_model.current_round
        received_mb = params_size_mb(input_model.params)
        print(f"site={client_name}, round={current_round}, received adapter size: {received_mb:.2f} MB")
        site_rank_map = build_uniform_lora_rank_map(input_model.params.keys(), args.lora_rank)
        local_adapter_state = truncate_global_bank_for_site(input_model.params, site_rank_map)
        apply_adapter_state(model, local_adapter_state)
        model.train()

        if eval_dataset is not None and args.eval_subset_size > 0 and len(eval_dataset) > args.eval_subset_size:
            round_eval_dataset = eval_dataset.shuffle(seed=42 + current_round).select(range(args.eval_subset_size))
        else:
            round_eval_dataset = eval_dataset

        round_output_dir = os.path.join(work_dir, f"round-{current_round}")
        if os.path.isdir(round_output_dir):
            shutil.rmtree(round_output_dir)

        sync_cuda()
        round_start_time = time.perf_counter()
        reset_peak_cuda_memory_stats()
        round_start_allocated_mb, round_start_reserved_mb = get_cuda_memory_usage_mb()

        trainer = SFTTrainer(
            model=model,
            args=_build_training_args(args, round_output_dir, round_eval_dataset is not None),
            train_dataset=train_dataset,
            eval_dataset=round_eval_dataset,
            processing_class=processor,
            data_collator=collate_fn,
        )

        sync_cuda()
        train_start_time = time.perf_counter()
        train_result = trainer.train()
        sync_cuda()
        train_runtime_sec = time.perf_counter() - train_start_time
        train_loss = float(getattr(train_result, "training_loss", float("nan")))
        metrics = {"loss": train_loss}
        eval_runtime_sec = 0.0
        if round_eval_dataset is not None:
            sync_cuda()
            eval_start_time = time.perf_counter()
            eval_metrics = trainer.evaluate()
            sync_cuda()
            eval_runtime_sec = time.perf_counter() - eval_start_time
            eval_loss = float(eval_metrics["eval_loss"])
            metrics["eval_loss"] = eval_loss
            metrics["neg_eval_loss"] = -eval_loss

        params = {"model." + key: value for key, value in get_adapter_state_dict(model).items()}
        sent_mb = params_size_mb(params)
        sync_cuda()
        round_runtime_sec = time.perf_counter() - round_start_time
        peak_allocated_mb, peak_reserved_mb = get_peak_cuda_memory_usage_mb()
        peak_allocated_delta_mb = max(0.0, peak_allocated_mb - round_start_allocated_mb)
        peak_reserved_delta_mb = max(0.0, peak_reserved_mb - round_start_reserved_mb)
        meta = {"num_examples": len(train_dataset)}
        if args.max_steps is not None:
            meta[FLMetaKey.NUM_STEPS_CURRENT_ROUND] = trainer.state.global_step
        else:
            meta["NUM_TRAIN_EPOCHS_CURRENT_ROUND"] = args.num_train_epochs
        flare.send(flare.FLModel(params_type=flare.ParamsType.FULL, params=params, metrics=metrics, meta=meta))
        print(
            f"site={client_name}, round={current_round}, local_lora_rank={args.lora_rank}, "
            f"train_runtime_sec={train_runtime_sec:.2f}, eval_runtime_sec={eval_runtime_sec:.2f}, "
            f"round_runtime_sec={round_runtime_sec:.2f}, "
            f"cuda_allocated_start_mb={round_start_allocated_mb:.2f}, "
            f"cuda_reserved_start_mb={round_start_reserved_mb:.2f}, "
            f"cuda_peak_allocated_mb={peak_allocated_mb:.2f}, "
            f"cuda_peak_reserved_mb={peak_reserved_mb:.2f}, "
            f"cuda_peak_allocated_delta_mb={peak_allocated_delta_mb:.2f}, "
            f"cuda_peak_reserved_delta_mb={peak_reserved_delta_mb:.2f}"
        )
        print(f"site={client_name}, round={current_round}, sent updated adapter size: {sent_mb:.2f} MB")

        del trainer, params, input_model, local_adapter_state
        free_memory()


if __name__ == "__main__":
    main()
