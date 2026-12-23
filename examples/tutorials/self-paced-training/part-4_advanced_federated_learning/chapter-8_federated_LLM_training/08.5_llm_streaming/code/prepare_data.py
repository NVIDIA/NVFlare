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

PAIRS = [("red", "rouge"), ("blue", "bleu"), ("green", "vert"), ("black", "noir")]
VOCAB = ["translate", "please", "to", "French"] + [word for pair in PAIRS for word in pair]


def encode(words):
    return [VOCAB.index(word) for word in words]


def base_text():
    # All participants start from the same small public bilingual corpus.
    return torch.tensor([encode(pair) for pair in PAIRS])


def batch(site, evaluation=False):
    pairs = {"site-1": PAIRS[:2], "site-2": PAIRS[2:]}[site]
    prefix = ["please", "translate"] if evaluation else ["translate"]
    rows = [encode([*prefix, source, "to", "French", answer]) for source, answer in pairs]
    ids = torch.tensor(rows)
    labels = ids.clone()
    labels[:, :-1] = -100  # Only the answer contributes to the causal language modeling loss.
    return ids, labels
