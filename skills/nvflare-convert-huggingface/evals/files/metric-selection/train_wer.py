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

from datasets import Dataset
from model import create_model
from transformers import Trainer, TrainingArguments


def _word_edits(reference, prediction):
    # Each token ID represents one word in this synthetic corpus.
    previous = list(range(len(prediction) + 1))
    for row, ref_word in enumerate(reference, start=1):
        current = [row]
        for column, predicted_word in enumerate(prediction, start=1):
            current.append(
                min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (ref_word != predicted_word))
            )
        previous = current
    return previous[-1]


def compute_metrics(eval_prediction):
    logits, references = eval_prediction
    predictions = logits.argmax(axis=-1)
    edits = sum(_word_edits(reference, prediction) for reference, prediction in zip(references, predictions))
    return {"wer": edits / sum(len(reference) for reference in references)}


def build_trainer():
    train_data = Dataset.from_dict({"input_ids": [[1, 2, 3], [4, 5, 6]], "labels": [[0, 1, 2], [3, 4, 0]]})
    eval_data = Dataset.from_dict({"input_ids": [[7, 8, 9], [10, 11, 12]], "labels": [[2, 1, 0], [4, 3, 2]]})
    return Trainer(
        model=create_model(),
        args=TrainingArguments(output_dir="outputs", max_steps=2, report_to=[]),
        train_dataset=train_data,
        eval_dataset=eval_data,
        compute_metrics=compute_metrics,
    )


trainer = build_trainer()
trainer.evaluate()
trainer.train()
