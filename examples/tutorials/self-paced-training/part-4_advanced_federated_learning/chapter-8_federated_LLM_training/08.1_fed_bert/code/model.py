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

import torch
from prepare_data import TAGS, VOCAB
from transformers import BertConfig, BertForTokenClassification


class Tagger(torch.nn.Module):
    """A small BERT architecture with a classifier at every token."""

    def __init__(self):
        super().__init__()
        config = BertConfig(
            vocab_size=len(VOCAB),
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=1,
            max_position_embeddings=16,
            num_labels=len(TAGS),
            pad_token_id=None,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            self.network = BertForTokenClassification(config)

    def forward(self, ids, labels):
        return self.network(input_ids=ids, labels=labels)
