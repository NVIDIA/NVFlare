# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datasets import Dataset
from transformers import BertConfig, BertForTokenClassification


def create_model():
    config = BertConfig(
        vocab_size=16,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        num_labels=16,
    )
    return BertForTokenClassification(config)


def create_train_dataset():
    rows = [[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6, 7], [6, 7, 8]]
    return Dataset.from_dict({"input_ids": rows, "labels": rows})


def create_eval_dataset():
    rows = [[3, 2, 1], [6, 5, 4]]
    return Dataset.from_dict({"input_ids": rows, "labels": rows})
