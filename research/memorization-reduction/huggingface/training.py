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

"""Persistent optimizer and global validation for the fixed research configuration."""

import math
import time

import torch
from hf_model import BATCH_SIZE, ROUNDS, batch, logits

from nvflare.app_opt.pt.trap_loss import PTTRAPLoss, causal_token_log_probs


@torch.no_grad()
def evaluate_ce(module, rows, tokenizer, device):
    module.eval()
    loss, correct, count = 0.0, 0, 0
    for start in range(0, len(rows), BATCH_SIZE):
        tokens = batch(tokenizer, rows[start : start + BATCH_SIZE], device)
        output = logits(module, tokens)
        scores, mask = causal_token_log_probs(output, tokens["labels"])
        loss -= scores[mask].sum().item()
        correct += ((output[:, :-1].argmax(-1) == tokens["labels"][:, 1:]) & mask).sum().item()
        count += mask.sum().item()
    value = {"ce": loss / count, "token_accuracy": correct / count, "tokens": count}
    if not math.isfinite(value["ce"]):
        raise ValueError("Nonfinite validation CE")
    return value


class TrainingSession:
    """One local epoch per round; optimizer/schedule survive global weight replacement."""

    def __init__(self, module, rows, tokenizer, device, seed, lr=2e-5, weight=0.0, reference=None):
        self.module, self.rows, self.tokenizer, self.device = module, rows, tokenizer, device
        self.reference = reference
        self.penalty = PTTRAPLoss(weight=weight, threshold=0.0)
        self.optimizer = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=0)
        self.steps = 0
        self.generator = torch.Generator().manual_seed(seed)
        # Preserve the benchmark's zero-start warmup and 40-epoch schedule.
        # Short runs truncate execution; they do not compress this schedule.
        horizon = ROUNDS * math.ceil(len(rows) / BATCH_SIZE)
        warmup = math.ceil(horizon * 0.03)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: step / warmup if step < warmup else max(0, horizon - step) / (horizon - warmup)
        )

    def epoch(self):
        self.module.train()
        self.reference_seconds = 0.0
        indices = torch.randperm(len(self.rows), generator=self.generator).tolist()
        for start in range(0, len(indices), BATCH_SIZE):
            tokens = batch(self.tokenizer, [self.rows[i] for i in indices[start : start + BATCH_SIZE]], self.device)
            self.optimizer.zero_grad(set_to_none=True)
            if self.reference is not None:
                if str(self.device).startswith("cuda"):
                    torch.cuda.synchronize(self.device)
                started = time.perf_counter()
                ref, ref_mask = self.reference.score(
                    tokens["input_ids"], tokens["labels"], attention_mask=tokens["attention_mask"], use_cache=False
                )
                if str(self.device).startswith("cuda"):
                    torch.cuda.synchronize(self.device)
                self.reference_seconds += time.perf_counter() - started
            target, mask = causal_token_log_probs(logits(self.module, tokens), tokens["labels"])
            loss = -target[mask].mean()
            if self.reference is not None:
                if not torch.equal(mask, ref_mask):
                    raise ValueError("Reference mask changed")
                loss = loss + self.penalty(target, ref, mask)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            self.scheduler.step()
            self.steps += 1
        return math.ceil(len(self.rows) / BATCH_SIZE)
