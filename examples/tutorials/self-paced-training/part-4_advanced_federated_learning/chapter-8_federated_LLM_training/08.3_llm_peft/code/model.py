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
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from prepare_data import VOCAB, base_text
from transformers import LlamaConfig, LlamaForCausalLM


def make_base():
    config = LlamaConfig(
        vocab_size=len(VOCAB),
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=1,
        num_key_value_heads=2,
        max_position_embeddings=16,
        bos_token_id=None,
        eos_token_id=None,
        use_cache=False,
    )
    net = LlamaForCausalLM(config)
    # A tiny common warm-up replaces a remote pretrained checkpoint for the exercise.
    ids = base_text()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(12):
        optimizer.zero_grad()
        net(input_ids=ids, labels=ids).loss.backward()
        optimizer.step()
    optimizer.zero_grad()
    return net


class Translator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            config = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
            self.network = get_peft_model(make_base(), config)

    def forward(self, ids, labels):
        return self.network(input_ids=ids, labels=labels)

    # FLARE persists and exchanges only the adapter. The frozen base stays local.
    def state_dict(self, *, destination=None, prefix="", keep_vars=False):
        if destination is None:
            destination = {}
        for name, value in get_peft_model_state_dict(self.network).items():
            destination[prefix + name] = value if keep_vars else value.detach()
        return destination

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if strict and state_dict.keys() != self.state_dict().keys():
            raise ValueError("Expected the complete LoRA adapter for this base model")
        return set_peft_model_state_dict(self.network, state_dict)
