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

from transformers import DistilBertConfig, DistilBertForSequenceClassification


def create_model():
    # A tiny DistilBERT built from an inline config, so the fixture needs no Hub download.
    config = DistilBertConfig(
        vocab_size=8, dim=8, n_layers=1, n_heads=1, hidden_dim=16, max_position_embeddings=8, num_labels=2
    )
    return DistilBertForSequenceClassification(config)
