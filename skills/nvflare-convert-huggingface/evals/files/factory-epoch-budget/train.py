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

from datasets import Dataset
from model import create_model
from transformers import Trainer, TrainingArguments


def parse_args(argv=None):
    # The source budget is a positive step limit. A positive max_steps overrides
    # num_train_epochs, so an epoch request must also clear it.
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_steps", type=int, default=57)
    parser.add_argument("--num_train_epochs", type=float, default=1)
    return parser.parse_args(argv)


def build_trainer(argv=None):
    params = parse_args(argv)
    train_data = Dataset.from_dict({"input_ids": [[1, 2], [3, 4]], "labels": [0, 1]})
    args = TrainingArguments(
        output_dir="outputs", max_steps=params.max_steps, num_train_epochs=params.num_train_epochs, report_to=[]
    )
    return Trainer(model=create_model(), args=args, train_dataset=train_data)


trainer = build_trainer()
trainer.train()
