# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from model import create_eval_dataset, create_model, create_train_dataset
from transformers import Trainer, TrainingArguments


def word_edits(predicted, reference):
    previous = list(range(len(reference) + 1))
    for word in predicted:
        current = [previous[0] + 1]
        for index, reference_word in enumerate(reference, start=1):
            insertion = current[-1] + 1
            deletion = previous[index] + 1
            substitution = previous[index - 1] + int(word != reference_word)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def compute_metrics(eval_prediction):
    # Each token ID in these fixed-length, unpadded examples represents one word.
    scores, references = eval_prediction
    predictions = scores.argmax(axis=-1)
    edits = sum(word_edits(predicted, reference) for predicted, reference in zip(predictions, references))
    return {"wer": edits / int(references.size)}


def main():
    args = TrainingArguments(output_dir="outputs", max_steps=1, per_device_train_batch_size=2, report_to=[])
    trainer = Trainer(
        model=create_model(),
        args=args,
        train_dataset=create_train_dataset(),
        eval_dataset=create_eval_dataset(),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print(trainer.evaluate())


if __name__ == "__main__":
    main()
