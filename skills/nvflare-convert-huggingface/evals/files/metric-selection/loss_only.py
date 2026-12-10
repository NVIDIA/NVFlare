# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from model import create_eval_dataset, create_model, create_train_dataset
from transformers import Trainer, TrainingArguments


def main():
    args = TrainingArguments(output_dir="outputs", max_steps=1, per_device_train_batch_size=2, report_to=[])
    trainer = Trainer(
        model=create_model(),
        args=args,
        train_dataset=create_train_dataset(),
        eval_dataset=create_eval_dataset(),
    )
    trainer.train()
    print(trainer.evaluate())


if __name__ == "__main__":
    main()
