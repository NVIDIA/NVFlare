# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train from a configured Hub checkpoint using only locally cached artifacts."""

from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

MODEL_NAME = "distilbert/distilbert-base-uncased"


def create_model():
    return AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, local_files_only=True)


def main():
    dataset = Dataset.from_dict(
        {
            "text": ["bright calm day", "warm clear sky", "cold dark night", "dark storm sky"],
            "label": [1, 1, 0, 0],
        }
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    tokenized = dataset.map(
        lambda batch: tokenizer(batch["text"], padding="max_length", max_length=16, truncation=True),
        batched=True,
    )
    trainer = Trainer(
        model=create_model(),
        args=TrainingArguments(output_dir="outputs", num_train_epochs=1, report_to=[]),
        train_dataset=tokenized.select([0, 2]),
        eval_dataset=tokenized.select([1, 3]),
    )
    trainer.evaluate()
    trainer.train()


if __name__ == "__main__":
    main()
