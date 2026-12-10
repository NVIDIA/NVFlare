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

from pathlib import Path

import numpy as np
from datasets import load_dataset
from model import MAX_LENGTH, create_model, create_tokenizer
from transformers import Trainer, TrainingArguments, set_seed


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": float((predictions == labels).mean())}


def main():
    set_seed(42)
    tokenizer = create_tokenizer()
    source_dir = Path(__file__).resolve().parent
    dataset = load_dataset(
        "json",
        data_files={"train": str(source_dir / "train.jsonl"), "validation": str(source_dir / "valid.jsonl")},
    )
    tokenized = dataset.map(
        lambda batch: tokenizer(batch["text"], padding="max_length", max_length=MAX_LENGTH, truncation=True),
        batched=True,
    )
    model = create_model()
    args = TrainingArguments(
        output_dir="outputs",
        num_train_epochs=1,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        save_strategy="no",
        report_to=[],
        use_cpu=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
    )
    print(trainer.evaluate())
    trainer.train()


if __name__ == "__main__":
    main()
